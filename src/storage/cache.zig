//! Wired cold-expert slot pool and LFU-decay residency cache (status row C5,
//! ADR-0003, ADR-0006, docs/architecture/experts-and-storage.md).
//!
//! - `ExpertSlotPool`: carved once at startup from a `WiredArena` so all
//!   `num_slots` 16 KiB-aligned cold-expert slots live contiguously inside a
//!   single resident `metal.Buffer` (zero `MTLResidencySet` churn on the hot
//!   path). Each slot holds a complete `[gate_proj, up_proj, down_proj]` triple
//!   at deterministic 16 KiB-aligned sub-offsets.
//! - `ExpertCache`: O(1) flat `(layer, expert)` residency table with zero
//!   dynamic heap allocation on the steady-state `prefetch` / `acquirePinned` /
//!   `pollCompletions` / `releasePins` hot path. Hot experts
//!   (`local_wired_ram`) resolve directly with zero slot overhead; cold experts
//!   (`local_nvme_ssd`) stream asynchronously via `AsyncExpertReader`, coalesce
//!   in-flight prefetches, pin active verification-pass experts against
//!   eviction, and evict unpinned slots using LFU with periodic halving decay.

const std = @import("std");
const page = @import("../mem/page.zig");
const arena_mod = @import("../mem/arena.zig");
const budget_mod = @import("../mem/budget.zig");
const metal = @import("../bridge/metal.zig");
const expert = @import("../expert/source.zig");
const amf = @import("../format/amf.zig");
const quant = @import("../quant/spec.zig");
const moe = @import("../gpu/moe.zig");
const vmstat = @import("../platform/vmstat.zig");
const paths = @import("../platform/paths.zig");
const aio = @import("aio.zig");

const INVALID_SLOT: u32 = std.math.maxInt(u32);
const BLOBS_PER_EXPERT: u8 = 3;
const MAX_LFU_SCORE: u32 = std.math.maxInt(u32) / 2;

/// Unique `(layer, expert)` identifier inside an MoE model.
pub const ExpertKey = struct {
    layer: u16,
    expert: u16,

    pub fn eql(a: ExpertKey, b: ExpertKey) bool {
        return a.layer == b.layer and a.expert == b.expert;
    }
};

/// Physical layout of a cold expert whose `[gate, up, down]` projections sit
/// contiguously in arbitrary permutation on one `.amf` file descriptor (`P1.1`).
pub const ContiguousLayout = struct {
    fd: std.posix.fd_t,
    file_offset: u64,
    total_bytes: usize,
    gate_sub_off: u64,
    up_sub_off: u64,
    down_sub_off: u64,
};

/// A complete MoE expert's three projection blobs (`gate`, `up`, `down`) on NVMe.
pub const ColdExpertTriple = struct {
    /// Open `F_NOCACHE` file descriptor backing the `.amf` pack.
    fd: std.c.fd_t,
    gate: expert.NvmeExpert,
    up: expert.NvmeExpert,
    down: expert.NvmeExpert,
    /// Byte offset of `scale_bias` within each blob (`0` for unquantized FP16/BF16).
    gate_params_offset: u64 = 0,
    up_params_offset: u64 = 0,
    down_params_offset: u64 = 0,

    pub fn totalBlobBytes(self: ColdExpertTriple) u64 {
        return self.gate.len + self.up.len + self.down.len;
    }

    /// Detects whether `(gate, up, down)` lie contiguously on the same `fd` in
    /// any of the 6 permutations (including `.amf`'s alphabetical `[down|gate|up]`).
    pub fn contiguousLayout(self: ColdExpertTriple) ?ContiguousLayout {
        if (self.fd < 0) return null;
        if (self.gate.file != self.up.file or self.up.file != self.down.file) return null;

        const blobs = [3]struct { off: u64, len: u64 }{
            .{ .off = self.gate.offset, .len = self.gate.len },
            .{ .off = self.up.offset, .len = self.up.len },
            .{ .off = self.down.offset, .len = self.down.len },
        };
        const perms = [6][3]u8{
            .{ 0, 1, 2 },
            .{ 0, 2, 1 },
            .{ 1, 0, 2 },
            .{ 1, 2, 0 },
            .{ 2, 0, 1 },
            .{ 2, 1, 0 },
        };
        for (perms) |p| {
            const b0 = blobs[p[0]];
            const b1 = blobs[p[1]];
            const b2 = blobs[p[2]];
            const end0 = std.math.add(u64, b0.off, b0.len) catch continue;
            if (b1.off != end0) continue;
            const end1 = std.math.add(u64, b1.off, b1.len) catch continue;
            if (b2.off != end1) continue;
            const sum01 = std.math.add(u64, b0.len, b1.len) catch continue;
            const sum_all = std.math.add(u64, sum01, b2.len) catch continue;
            const total_bytes = std.math.cast(usize, sum_all) orelse continue;

            var sub_offs: [3]u64 = undefined;
            sub_offs[p[0]] = 0;
            sub_offs[p[1]] = b0.len;
            sub_offs[p[2]] = sum01;
            return .{
                .fd = self.fd,
                .file_offset = b0.off,
                .total_bytes = total_bytes,
                .gate_sub_off = sub_offs[0],
                .up_sub_off = sub_offs[1],
                .down_sub_off = sub_offs[2],
            };
        }
        return null;
    }

    /// Constructs a validated `ColdExpertTriple` directly from `.amf` directory entries.
    pub fn fromAmfEntries(
        fd: std.c.fd_t,
        file_index: u16,
        gate_entry: *const amf.TensorEntry,
        up_entry: *const amf.TensorEntry,
        down_entry: *const amf.TensorEntry,
    ) expert.NvmeExpert.InitError!ColdExpertTriple {
        return .{
            .fd = fd,
            .gate = try expert.NvmeExpert.init(file_index, gate_entry.blob_offset, gate_entry.blob_bytes),
            .up = try expert.NvmeExpert.init(file_index, up_entry.blob_offset, up_entry.blob_bytes),
            .down = try expert.NvmeExpert.init(file_index, down_entry.blob_offset, down_entry.blob_bytes),
            .gate_params_offset = gate_entry.params_offset,
            .up_params_offset = up_entry.params_offset,
            .down_params_offset = down_entry.params_offset,
        };
    }
};

/// A complete MoE expert permanently resident in wired RAM (`local_wired_ram`).
pub const HotExpertTriple = struct {
    gate: expert.WiredExpert,
    up: expert.WiredExpert,
    down: expert.WiredExpert,
    /// Precomputed 64-bit byte offsets inside the owning hot weight `metal.Buffer`.
    weights: moe.ExpertWeights,
    /// Optional owning `metal.Buffer` for zero-copy Metal 4 argument-table binding.
    metal_buffer: ?metal.Buffer = null,
};

/// Static startup placement for one `(layer, expert)` mirroring `ExpertSource` (ADR-0003).
pub const ExpertPlacement = union(enum) {
    local_wired_ram: HotExpertTriple,
    local_nvme_ssd: ColdExpertTriple,
    thunderbolt_peer: expert.PeerExpert,

    pub fn sourceKind(self: ExpertPlacement) std.meta.Tag(expert.ExpertSource) {
        return switch (self) {
            .local_wired_ram => .local_wired_ram,
            .local_nvme_ssd => .local_nvme_ssd,
            .thunderbolt_peer => .thunderbolt_peer,
        };
    }
};

// ---------------------------------------------------------------------------
// ExpertSlotPool: 16 KiB-aligned wired slots over a single resident MTLBuffer
// ---------------------------------------------------------------------------

pub const MAX_SLOT_CLASSES: usize = 3;

pub const PoolError = error{
    ZeroSlots,
    ZeroLength,
    MisalignedLength,
    Overflow,
    InvalidConfig,
} || arena_mod.WiredArena.AllocError;

pub const SlotClassSpec = struct {
    num_slots: u32,
    /// 16 KiB-aligned byte capacity for each slot in this size class.
    slot_bytes: usize,
};

pub const MultiClassPoolSpec = struct {
    class_count: u8,
    classes: [MAX_SLOT_CLASSES]SlotClassSpec = @splat(.{ .num_slots = 0, .slot_bytes = 0 }),

    pub fn validate(self: MultiClassPoolSpec) PoolError!void {
        if (self.class_count == 0 or self.class_count > MAX_SLOT_CLASSES) return error.InvalidConfig;
        var prev_bytes: usize = 0;
        var total_slots: u64 = 0;
        for (0..self.class_count) |ci| {
            const cls = self.classes[ci];
            if (cls.num_slots == 0) return error.ZeroSlots;
            if (cls.slot_bytes == 0) return error.ZeroLength;
            if (cls.slot_bytes % page.APPLE_PAGE_SIZE != 0) return error.MisalignedLength;
            if (ci > 0 and cls.slot_bytes <= prev_bytes) return error.InvalidConfig;
            prev_bytes = cls.slot_bytes;
            total_slots += cls.num_slots;
        }
        if (total_slots > std.math.maxInt(u32)) return error.Overflow;
    }

    pub fn numSlots(self: MultiClassPoolSpec) u32 {
        var total: u32 = 0;
        for (0..self.class_count) |ci| {
            total += self.classes[ci].num_slots;
        }
        return total;
    }

    pub fn totalBytes(self: MultiClassPoolSpec) PoolError!usize {
        try self.validate();
        var total: usize = 0;
        for (0..self.class_count) |ci| {
            const cls = self.classes[ci];
            const cls_bytes = std.math.mul(usize, cls.num_slots, cls.slot_bytes) catch return error.Overflow;
            total = std.math.add(usize, total, cls_bytes) catch return error.Overflow;
        }
        return total;
    }
};

pub const PoolSpec = struct {
    num_slots: u32,
    /// 16 KiB-aligned byte capacity for `gate_proj` in each slot.
    gate_blob_bytes: usize,
    /// 16 KiB-aligned byte capacity for `up_proj` in each slot.
    up_blob_bytes: usize,
    /// 16 KiB-aligned byte capacity for `down_proj` in each slot.
    down_blob_bytes: usize,

    pub fn validate(self: PoolSpec) PoolError!void {
        if (self.num_slots == 0) return error.ZeroSlots;
        if (self.gate_blob_bytes == 0 or self.up_blob_bytes == 0 or self.down_blob_bytes == 0) {
            return error.ZeroLength;
        }
        if (self.gate_blob_bytes % page.APPLE_PAGE_SIZE != 0 or
            self.up_blob_bytes % page.APPLE_PAGE_SIZE != 0 or
            self.down_blob_bytes % page.APPLE_PAGE_SIZE != 0)
        {
            return error.MisalignedLength;
        }
    }

    pub fn slotBytes(self: PoolSpec) PoolError!usize {
        const gu = std.math.add(usize, self.gate_blob_bytes, self.up_blob_bytes) catch return error.Overflow;
        return std.math.add(usize, gu, self.down_blob_bytes) catch return error.Overflow;
    }

    pub fn totalBytes(self: PoolSpec) PoolError!usize {
        const sb = try self.slotBytes();
        return std.math.mul(usize, self.num_slots, sb) catch return error.Overflow;
    }

    pub fn gateSubOffset(self: PoolSpec) usize {
        _ = self;
        return 0;
    }

    pub fn upSubOffset(self: PoolSpec) usize {
        return self.gate_blob_bytes;
    }

    pub fn downSubOffset(self: PoolSpec) usize {
        return self.gate_blob_bytes + self.up_blob_bytes;
    }
};

/// Contiguous pool of `num_slots` 16 KiB-aligned cold-expert slots carved once
/// at startup from a `WiredArena`. Supports both uniform single-class (`PoolSpec`)
/// and upward-spillover multi-size-class (`MultiClassPoolSpec`, `P2.1`) layouts.
/// When paired with a `metal.Buffer`, all slots share that single resident
/// buffer with zero `MTLResidencySet` churn.
pub const ExpertSlotPool = struct {
    spec: PoolSpec,
    slot_bytes: usize,
    is_multi_class: bool = false,
    class_count: u8 = 1,
    class_specs: [MAX_SLOT_CLASSES]SlotClassSpec = @splat(.{ .num_slots = 0, .slot_bytes = 0 }),
    class_slot_starts: [MAX_SLOT_CLASSES + 1]u32 = @splat(0),
    class_byte_starts: [MAX_SLOT_CLASSES]usize = @splat(0),
    owned_arena: ?arena_mod.WiredArena,
    owns_metal_buffer: bool,
    metal_buffer: ?metal.Buffer,
    backing: []align(page.APPLE_PAGE_SIZE) u8,
    /// Byte offset of `backing.ptr` inside the owning `WiredArena` / `metal_buffer`.
    arena_base_offset: u64,

    fn initSingleCommon(
        spec: PoolSpec,
        slot_bytes: usize,
        owned_arena: ?arena_mod.WiredArena,
        owns_metal_buffer: bool,
        metal_buffer: ?metal.Buffer,
        backing: []align(page.APPLE_PAGE_SIZE) u8,
        arena_base_offset: u64,
    ) ExpertSlotPool {
        return .{
            .spec = spec,
            .slot_bytes = slot_bytes,
            .is_multi_class = false,
            .class_count = 1,
            .class_specs = .{
                .{ .num_slots = spec.num_slots, .slot_bytes = slot_bytes },
                .{ .num_slots = 0, .slot_bytes = 0 },
                .{ .num_slots = 0, .slot_bytes = 0 },
            },
            .class_slot_starts = .{ 0, spec.num_slots, spec.num_slots, spec.num_slots },
            .class_byte_starts = .{ 0, 0, 0 },
            .owned_arena = owned_arena,
            .owns_metal_buffer = owns_metal_buffer,
            .metal_buffer = metal_buffer,
            .backing = backing,
            .arena_base_offset = arena_base_offset,
        };
    }

    fn initMultiCommon(
        multi_spec: MultiClassPoolSpec,
        owned_arena: ?arena_mod.WiredArena,
        owns_metal_buffer: bool,
        metal_buffer: ?metal.Buffer,
        backing: []align(page.APPLE_PAGE_SIZE) u8,
        arena_base_offset: u64,
    ) ExpertSlotPool {
        var class_slot_starts: [MAX_SLOT_CLASSES + 1]u32 = @splat(0);
        var class_byte_starts: [MAX_SLOT_CLASSES]usize = @splat(0);
        var slot_cursor: u32 = 0;
        var byte_cursor: usize = 0;
        for (0..multi_spec.class_count) |ci| {
            class_slot_starts[ci] = slot_cursor;
            class_byte_starts[ci] = byte_cursor;
            const cls = multi_spec.classes[ci];
            slot_cursor += cls.num_slots;
            byte_cursor += @as(usize, cls.num_slots) * cls.slot_bytes;
        }
        var ci_rem: usize = multi_spec.class_count;
        while (ci_rem <= MAX_SLOT_CLASSES) : (ci_rem += 1) {
            class_slot_starts[ci_rem] = slot_cursor;
        }
        const max_sb = multi_spec.classes[multi_spec.class_count - 1].slot_bytes;
        return .{
            .spec = .{
                .num_slots = slot_cursor,
                .gate_blob_bytes = page.APPLE_PAGE_SIZE,
                .up_blob_bytes = page.APPLE_PAGE_SIZE,
                .down_blob_bytes = page.APPLE_PAGE_SIZE,
            },
            .slot_bytes = max_sb,
            .is_multi_class = true,
            .class_count = multi_spec.class_count,
            .class_specs = multi_spec.classes,
            .class_slot_starts = class_slot_starts,
            .class_byte_starts = class_byte_starts,
            .owned_arena = owned_arena,
            .owns_metal_buffer = owns_metal_buffer,
            .metal_buffer = metal_buffer,
            .backing = backing,
            .arena_base_offset = arena_base_offset,
        };
    }

    /// Carves `spec.num_slots` contiguous 16 KiB-aligned slots from an existing
    /// `WiredArena` (e.g. a model weight shard so hot experts and cold slots can
    /// live inside one `metal.Buffer` and run in a single `encodeMoELayer` dispatch).
    pub fn initFromArena(
        arena: *arena_mod.WiredArena,
        metal_buffer: ?metal.Buffer,
        spec: PoolSpec,
    ) PoolError!ExpertSlotPool {
        try spec.validate();
        const sb = try spec.slotBytes();
        const total = try spec.totalBytes();
        const backing = try arena.allocPages(total);
        return initSingleCommon(spec, sb, null, false, metal_buffer, backing, arena.offsetOf(backing.ptr));
    }

    /// Carves `multi_spec` ascending size classes of contiguous 16 KiB-aligned
    /// slots from an existing `WiredArena` (`P2.1`).
    pub fn initMultiClassFromArena(
        arena: *arena_mod.WiredArena,
        metal_buffer: ?metal.Buffer,
        multi_spec: MultiClassPoolSpec,
    ) PoolError!ExpertSlotPool {
        const total = try multi_spec.totalBytes();
        const backing = try arena.allocPages(total);
        return initMultiCommon(multi_spec, null, false, metal_buffer, backing, arena.offsetOf(backing.ptr));
    }

    /// Allocates a dedicated `Budget`-checked `WiredArena` for the cold-expert
    /// slot pool and optionally wraps it once into a zero-copy `metal.Buffer`.
    pub fn initOwned(
        budget: budget_mod.Budget,
        device: ?metal.Device,
        spec: PoolSpec,
    ) (PoolError || arena_mod.WiredArena.InitError || metal.WrapError)!ExpertSlotPool {
        try spec.validate();
        const sb = try spec.slotBytes();
        const total = try spec.totalBytes();

        var arena = try arena_mod.WiredArena.init(total, budget);
        errdefer arena.deinit();

        const backing = try arena.allocPages(total);
        const metal_buf: ?metal.Buffer = if (device) |dev|
            try metal.Buffer.wrap(dev, arena.bytes())
        else
            null;

        return initSingleCommon(spec, sb, arena, metal_buf != null, metal_buf, backing, 0);
    }

    /// Allocates a dedicated `Budget`-checked `WiredArena` for a multi-class
    /// cold-expert slot pool (`P2.1`).
    pub fn initMultiClassOwned(
        budget: budget_mod.Budget,
        device: ?metal.Device,
        multi_spec: MultiClassPoolSpec,
    ) (PoolError || arena_mod.WiredArena.InitError || metal.WrapError)!ExpertSlotPool {
        const total = try multi_spec.totalBytes();

        var arena = try arena_mod.WiredArena.init(total, budget);
        errdefer arena.deinit();

        const backing = try arena.allocPages(total);
        const metal_buf: ?metal.Buffer = if (device) |dev|
            try metal.Buffer.wrap(dev, arena.bytes())
        else
            null;

        return initMultiCommon(multi_spec, arena, metal_buf != null, metal_buf, backing, 0);
    }

    pub fn deinit(self: *ExpertSlotPool) void {
        if (self.owns_metal_buffer) {
            if (self.metal_buffer) |buf| buf.close();
        }
        self.metal_buffer = null;
        self.owns_metal_buffer = false;
        if (self.owned_arena) |*a| {
            a.deinit();
            self.owned_arena = null;
        }
        self.backing = &.{};
    }

    pub fn numSlots(self: *const ExpertSlotPool) u32 {
        return self.class_slot_starts[self.class_count];
    }

    pub fn totalBytes(self: *const ExpertSlotPool) usize {
        return self.backing.len;
    }

    /// Returns the size-class index (`0..class_count-1`) owning `slot_idx`.
    pub fn classOfSlot(self: *const ExpertSlotPool, slot_idx: u32) u8 {
        std.debug.assert(slot_idx < self.numSlots());
        var ci: u8 = 0;
        while (ci + 1 < self.class_count) : (ci += 1) {
            if (slot_idx < self.class_slot_starts[ci + 1]) break;
        }
        return ci;
    }

    /// Returns the minimum class index (`0..class_count-1`) whose `slot_bytes >= needed_bytes`,
    /// or `null` if no class in this pool can hold `needed_bytes`.
    pub fn classForBytes(self: *const ExpertSlotPool, needed_bytes: usize) ?u8 {
        for (0..self.class_count) |ci| {
            if (self.class_specs[ci].slot_bytes >= needed_bytes) return @intCast(ci);
        }
        return null;
    }

    /// Exact byte capacity of `slot_idx`.
    pub fn slotBytesFor(self: *const ExpertSlotPool, slot_idx: u32) usize {
        const ci = self.classOfSlot(slot_idx);
        return self.class_specs[ci].slot_bytes;
    }

    /// Full 16 KiB-aligned byte slice for slot `slot_idx` (single-class or multi-class).
    pub fn slotSliceFor(self: *const ExpertSlotPool, slot_idx: u32) []align(page.APPLE_PAGE_SIZE) u8 {
        const ci = self.classOfSlot(slot_idx);
        const local_idx: usize = slot_idx - self.class_slot_starts[ci];
        const sb = self.class_specs[ci].slot_bytes;
        const start = self.class_byte_starts[ci] + local_idx * sb;
        return @alignCast(self.backing[start .. start + sb]);
    }

    /// Full 16 KiB-aligned byte slice for slot `slot_idx`.
    pub fn slotSlice(self: *const ExpertSlotPool, slot_idx: u32) []align(page.APPLE_PAGE_SIZE) u8 {
        return self.slotSliceFor(slot_idx);
    }

    pub fn gateSlice(self: *const ExpertSlotPool, slot_idx: u32) []align(page.APPLE_PAGE_SIZE) u8 {
        const s = self.slotSliceFor(slot_idx);
        const off = self.spec.gateSubOffset();
        return @alignCast(s[off .. off + self.spec.gate_blob_bytes]);
    }

    pub fn upSlice(self: *const ExpertSlotPool, slot_idx: u32) []align(page.APPLE_PAGE_SIZE) u8 {
        const s = self.slotSliceFor(slot_idx);
        const off = self.spec.upSubOffset();
        return @alignCast(s[off .. off + self.spec.up_blob_bytes]);
    }

    pub fn downSlice(self: *const ExpertSlotPool, slot_idx: u32) []align(page.APPLE_PAGE_SIZE) u8 {
        const s = self.slotSliceFor(slot_idx);
        const off = self.spec.downSubOffset();
        return @alignCast(s[off .. off + self.spec.down_blob_bytes]);
    }

    /// Byte offset of `slot_idx` inside the owning `WiredArena` / `metal_buffer`.
    pub fn slotArenaOffset(self: *const ExpertSlotPool, slot_idx: u32) u64 {
        const ci = self.classOfSlot(slot_idx);
        const local_idx: u64 = slot_idx - self.class_slot_starts[ci];
        const sb: u64 = self.class_specs[ci].slot_bytes;
        return self.arena_base_offset + @as(u64, self.class_byte_starts[ci]) + local_idx * sb;
    }

    /// Computes ready-to-bind 64-bit `moe.ExpertWeights` offsets into the pool's
    /// `metal_buffer` for `slot_idx`. Unquantized FP16/BF16 experts have
    /// `*_params_offset == 0`, which maps `*_sb_offset = 0` matching `qwen3.zig`.
    pub fn slotExpertWeights(
        self: *const ExpertSlotPool,
        slot_idx: u32,
        gate_params_offset: u64,
        up_params_offset: u64,
        down_params_offset: u64,
    ) moe.ExpertWeights {
        const base = self.slotArenaOffset(slot_idx);
        const g_off = base + self.spec.gateSubOffset();
        const u_off = base + self.spec.upSubOffset();
        const d_off = base + self.spec.downSubOffset();
        return .{
            .gate_qweight_offset = g_off,
            .gate_sb_offset = if (gate_params_offset == 0) 0 else g_off + gate_params_offset,
            .up_qweight_offset = u_off,
            .up_sb_offset = if (up_params_offset == 0) 0 else u_off + up_params_offset,
            .down_qweight_offset = d_off,
            .down_sb_offset = if (down_params_offset == 0) 0 else d_off + down_params_offset,
        };
    }

    /// Returns 16 KiB-aligned `WiredExpert` views over `[gate, up, down]` for `slot_idx`.
    pub fn wiredSources(self: *const ExpertSlotPool, slot_idx: u32) page.ShareError![3]expert.WiredExpert {
        return .{
            try expert.WiredExpert.init(self.gateSlice(slot_idx)),
            try expert.WiredExpert.init(self.upSlice(slot_idx)),
            try expert.WiredExpert.init(self.downSlice(slot_idx)),
        };
    }
};

// ---------------------------------------------------------------------------
// ExpertCache: LFU-decay residency manager, async prefetch, pass pinning
// ---------------------------------------------------------------------------

pub const CacheError = error{
    InvalidDimensions,
    InvalidConfig,
    ExpertOutOfRange,
    ExpertNotRegistered,
    BlobExceedsSlotCapacity,
    InvalidParamsOffset,
    NoEvictableSlot,
    TransportUnavailable,
    OutOfMemory,
} || aio.EngineError;

pub const CacheConfig = struct {
    num_layers: u16,
    num_experts: u16,
    /// Number of cache accesses between periodic LFU & session-frequency halvings (`0` disables decay).
    decay_interval: u64 = 1024,
    /// Fixed-point LFU score increment per access (`LFU_SCALE = 256` for smooth halving).
    lfu_increment: u32 = 256,
    /// Maximum time to wait for an in-flight or synchronous cold-expert read.
    io_timeout_ms: u64 = 10_000,
    /// Target percentage (`0..95`) of wired `ExpertSlotPool` slots reserved for the
    /// `C27` mutable Session LFU Working-Set Tier (`0` disables two-tier partitioning).
    working_set_ratio_pct: u8 = 70,
    /// Minimum number of slots kept in the Streaming Probation / LRU Tier (`0` auto-sizes
    /// to `max(1, min(8, num_slots / 3))`; callers with known `max_topk` should pass `max_topk`
    /// so a single step's uncached misses never evict promoted hot working-set slots).
    min_probation_slots: u32 = 0,
};

/// Logical residency tier of a wired `ExpertSlotPool` slot (`C27`).
/// Promotion/demotion between tiers is strictly O(1) metadata (`0` `memcpy` of `16 KiB` pages).
pub const SlotTier = enum(u8) {
    probation,
    lfu_working_set,
};

pub const PrefetchOutcome = enum {
    /// Expert is permanently wired (`local_wired_ram`); zero cache or I/O work.
    already_hot,
    /// Cold expert is already resident (`.ready`) in the slot pool; LFU score updated.
    already_resident,
    /// Cold expert already has an in-flight read; coalesced with zero duplicate I/O.
    coalesced_inflight,
    /// Cold expert was assigned a slot and its 3 async `.amf` reads were submitted.
    submitted,
};

pub const ResidencyState = enum {
    unregistered,
    hot,
    cached_ready,
    cached_inflight,
    cold_nvme,
    remote_peer,
};

/// Pinned resident view returned by `ExpertCache.acquirePinned`. Remains pinned
/// and guaranteed immune to eviction until `ExpertCache.releasePins()` (or
/// `ExpertCache.releasePin`).
pub const PinnedSlot = struct {
    key: ExpertKey,
    /// `null` for hot experts (`local_wired_ram`); `0..num_slots-1` for cold slots.
    slot_index: ?u32,
    /// Ready-to-write `moe.ExpertWeights` for `layer.expert_table[e]`.
    weights: moe.ExpertWeights,
    /// Owning `metal.Buffer` (hot weight shard or cold slot pool buffer).
    metal_buffer: ?metal.Buffer,
    gate_bytes: []align(page.APPLE_PAGE_SIZE) const u8,
    up_bytes: []align(page.APPLE_PAGE_SIZE) const u8,
    down_bytes: []align(page.APPLE_PAGE_SIZE) const u8,
    is_hot: bool,
};

pub const Telemetry = struct {
    hot_hits: u64 = 0,
    cache_hits: u64 = 0,
    prefetch_hits: u64 = 0,
    sync_misses: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
    unused_prefetched_experts: u64 = 0,
    prefetch_submitted: u64 = 0,
    prefetch_coalesced: u64 = 0,
    prefetch_wait_ns: u64 = 0,
    sync_miss_wait_ns: u64 = 0,
    /// `M9.13`: per-layer wall-clock elapsed time spent waiting on inflight
    /// prefetches or sync misses (`0` for layers/acquires with zero waits).
    acquire_wall_ns: u64 = 0,
    /// `M9.13`: live snapshot of currently resident slots that were prefetched
    /// and have not yet been consumed (`countCurrentlyUnusedPrefetched()`).
    unused_prefetched_resident: u64 = 0,
    io_errors: u64 = 0,
    /// `C27`: O(1) zero-copy metadata promotions from Streaming Probation into Session LFU Working-Set.
    session_promotions: u64 = 0,
    /// `C27`: zero-I/O wired RAM hits served directly from the promoted Session LFU Working-Set Tier.
    promoted_hits: u64 = 0,
    /// `C27`: evictions absorbed by the Streaming Probation / LRU Tier without touching the Working-Set Tier.
    probation_evictions: u64 = 0,
    /// `C27`: opt-in low-weight uncached cold tail misses skipped (`cold_expert_min_weight > 0.0`).
    cold_skipped_min_weight: u64 = 0,

    pub fn prefetchWaitUs(self: Telemetry) f64 {
        return @as(f64, @floatFromInt(self.prefetch_wait_ns)) / 1000.0;
    }

    pub fn syncMissWaitUs(self: Telemetry) f64 {
        return @as(f64, @floatFromInt(self.sync_miss_wait_ns)) / 1000.0;
    }

    pub fn acquireWallUs(self: Telemetry) f64 {
        return @as(f64, @floatFromInt(self.acquire_wall_ns)) / 1000.0;
    }

    pub fn totalColdAcquires(self: Telemetry) u64 {
        return self.cache_hits + self.prefetch_hits + self.sync_misses;
    }

    pub fn coldHitRate(self: Telemetry) f64 {
        const total = self.totalColdAcquires();
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.cache_hits + self.prefetch_hits)) / @as(f64, @floatFromInt(total));
    }

    pub fn prefetchHitRate(self: Telemetry) f64 {
        const total = self.totalColdAcquires();
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.prefetch_hits)) / @as(f64, @floatFromInt(total));
    }
};

const SlotState = enum(u8) {
    empty,
    inflight,
    ready,
    failed,
    quarantined,
};

const SlotMeta = struct {
    state: SlotState = .empty,
    tier: SlotTier = .probation,
    key: ExpertKey = .{ .layer = 0, .expert = 0 },
    pin_count: u32 = 0,
    lfu_score: u32 = 0,
    last_access_tick: u64 = 0,
    pending_blobs: u8 = 0,
    io_err_code: i32 = 0,
    io_short_read: bool = false,
    prefetched_unused: bool = false,
    generation: u32 = 1,
};

const ExpertRecord = struct {
    placement: ?ExpertPlacement = null,
    /// Slot index in `ExpertSlotPool`, or `INVALID_SLOT` when not resident/in-flight.
    slot: u32 = INVALID_SLOT,
    /// Preallocated per-`(layer, expert)` session access frequency counter (`C27`),
    /// periodically halved (`>>= 1`) every `decay_interval` accesses (`0` hot-path allocs).
    session_freq: u32 = 0,
};

pub fn computeWorkingSetCap(num_slots: u32, ratio_pct: u8, min_probation_slots: u32) u32 {
    if (ratio_pct == 0 or num_slots <= 1) return 0;
    const eff_min_prob: u32 = if (min_probation_slots > 0)
        min_probation_slots
    else
        @max(@as(u32, 1), @min(@as(u32, 8), num_slots / 3));
    if (num_slots <= eff_min_prob) return 0;
    const max_ws: u32 = num_slots - eff_min_prob;
    const clamped_pct: u32 = @min(@as(u32, ratio_pct), 95);
    const desired: u32 = (num_slots * clamped_pct) / 100;
    return @max(@as(u32, 1), @min(max_ws, desired));
}

/// Stack-allocated handle for two-stage async MoE cold-expert acquisition
/// (`M9.15` `G31`, `C5`). Zero dynamic heap allocation.
///
/// Returned by `ExpertCache.beginAcquireLayerBatch` after Pass 1 pins all
/// resident (`.hot` / `.ready`) experts and Pass 2 submits LBA-sorted cold
/// misses up to available I/O & slot capacity, populating `out_weights[eid]`
/// for every resident, in-flight, and submitted expert before returning.
///
/// When `allSubmitted()` is `true`, `ExpertCache.finishAcquireLayerBatch` never
/// mutates `out_weights`, allowing Stage 1 GPU kernels to read `expert_table`
/// and resident cold slots concurrently while Stage 2 NVMe I/O completes.
pub const PendingLayerBatch = struct {
    pub const MAX_STACK_ITEMS: usize = 512;

    const InflightHit = struct {
        t0: u64,
        rec_idx: u32,
        slot_idx: u32,
        mult: u32,
        eid: u16,
        done: bool = false,
    };

    const BatchMiss = struct {
        file_offset: u64,
        submit_ns: u64 = 0,
        total_bytes: usize,
        rec_idx: u32,
        slot_idx: u32 = INVALID_SLOT,
        mult: u32,
        eid: u16,
        needed_io_blobs: u8,
        done: bool = false,
    };

    layer: u16 = 0,
    /// Per-expert residency bitmap (`true` iff expert was `.local_wired_ram` hot
    /// or `.ready` in cache during Pass 1 and is immediately readable by Stage 1).
    resident_mask: [moe.MAX_EXPERTS]bool = @splat(false),
    /// Number of distinct resident experts (`.hot` + Pass-1 `.ready` cold hits).
    resident_count: u32 = 0,
    /// Number of distinct pending experts (Pass-1 `.inflight` hits + cold misses).
    pending_count: u32 = 0,

    // Internal bookkeeping consumed by `finishAcquireLayerBatch` / `rollbackBatchPins`.
    inflight_hits: [MAX_STACK_ITEMS]InflightHit = undefined,
    inflight_count: usize = 0,
    inflight_finalized: usize = 0,

    misses: [MAX_STACK_ITEMS]BatchMiss = undefined,
    miss_count: usize = 0,
    next_to_submit: usize = 0,
    misses_finalized: usize = 0,

    call_pins: [moe.MAX_EXPERTS]u32 = undefined,
    call_pins_len: usize = 0,

    wait_t0: ?u64 = null,
    wait_t1: u64 = 0,
    item_wait_ns: u64 = 0,

    /// Returns `true` iff any `.inflight` hits or cold misses require
    /// `finishAcquireLayerBatch` before Stage 2 GPU dispatch.
    pub inline fn hasPending(self: *const PendingLayerBatch) bool {
        return self.inflight_count > 0 or self.miss_count > 0;
    }

    /// Returns `true` iff every cold miss in this batch was already assigned a
    /// pinned slot and submitted to the async reader during `beginAcquireLayerBatch`.
    /// When `true`, `out_weights` is already populated for all experts and
    /// `finishAcquireLayerBatch` will never mutate `out_weights`.
    pub inline fn allSubmitted(self: *const PendingLayerBatch) bool {
        return self.next_to_submit == self.miss_count;
    }

    /// Returns `true` iff `eid` is resident (`.hot` or Pass-1 pinned `.ready`)
    /// and safe for Stage 1 GPU execution immediately after `beginAcquireLayerBatch`.
    pub inline fn isResident(self: *const PendingLayerBatch, eid: u32) bool {
        return eid < self.resident_mask.len and self.resident_mask[eid];
    }

    fn pushCallPin(self: *PendingLayerBatch, slot_idx: u32) void {
        if (self.call_pins_len < self.call_pins.len) {
            self.call_pins[self.call_pins_len] = slot_idx;
            self.call_pins_len += 1;
        }
    }

    fn removeCallPin(self: *PendingLayerBatch, slot_idx: u32) void {
        var i: usize = self.call_pins_len;
        while (i > 0) {
            i -= 1;
            if (self.call_pins[i] == slot_idx) {
                self.call_pins_len -= 1;
                self.call_pins[i] = self.call_pins[self.call_pins_len];
                return;
            }
        }
    }
};

/// Wired cold-expert cache and async prefetch coordinator.
///
/// Startup allocates the flat `[num_layers * num_experts]` residency table and
/// per-slot metadata once; every hot-path method (`prefetch`, `acquirePinned`,
/// `pollCompletions`, `releasePins`) performs zero dynamic heap allocation.
pub const ExpertCache = struct {
    num_layers: u16,
    num_experts: u16,
    decay_interval: u64,
    lfu_increment: u32,
    io_timeout_ms: u64,
    working_set_cap: u32,
    working_set_count: u32,
    class_ws_cap: [MAX_SLOT_CLASSES]u32,
    class_ws_count: [MAX_SLOT_CLASSES]u32,

    pool: *ExpertSlotPool,
    reader: *aio.AsyncExpertReader,

    /// Flat `[num_layers * num_experts]` table indexed by `layer * num_experts + expert`.
    records: []ExpertRecord,
    /// Per-slot metadata indexed by `0..pool.numSlots()-1`.
    slots: []SlotMeta,
    /// Preallocated list of currently pinned slot indices for O(P) `releasePins()`.
    pinned_slots: []u32,
    pinned_slot_count: usize,

    access_tick: u64,
    stats: Telemetry,

    pub fn init(
        allocator: std.mem.Allocator,
        pool: *ExpertSlotPool,
        reader: *aio.AsyncExpertReader,
        config: CacheConfig,
    ) CacheError!ExpertCache {
        if (config.num_layers == 0 or config.num_experts == 0) return error.InvalidDimensions;
        if (config.lfu_increment == 0 or config.lfu_increment > MAX_LFU_SCORE) return error.InvalidConfig;
        if (reader.maxInflight() < BLOBS_PER_EXPERT) return error.InvalidConfig;

        const total_experts = std.math.mul(usize, config.num_layers, config.num_experts) catch return error.InvalidDimensions;
        const num_slots: usize = pool.numSlots();

        var class_ws_cap: [MAX_SLOT_CLASSES]u32 = @splat(0);
        var total_ws_cap: u32 = 0;
        for (0..pool.class_count) |ci| {
            const c_cap = computeWorkingSetCap(
                pool.class_specs[ci].num_slots,
                config.working_set_ratio_pct,
                config.min_probation_slots,
            );
            class_ws_cap[ci] = c_cap;
            total_ws_cap += c_cap;
        }

        const records = try allocator.alloc(ExpertRecord, total_experts);
        errdefer allocator.free(records);
        @memset(records, .{});

        const slots = try allocator.alloc(SlotMeta, num_slots);
        errdefer allocator.free(slots);
        @memset(slots, .{});

        const pinned_slots = try allocator.alloc(u32, num_slots);
        errdefer allocator.free(pinned_slots);

        return .{
            .num_layers = config.num_layers,
            .num_experts = config.num_experts,
            .decay_interval = config.decay_interval,
            .lfu_increment = config.lfu_increment,
            .io_timeout_ms = config.io_timeout_ms,
            .working_set_cap = total_ws_cap,
            .working_set_count = 0,
            .class_ws_cap = class_ws_cap,
            .class_ws_count = @splat(0),
            .pool = pool,
            .reader = reader,
            .records = records,
            .slots = slots,
            .pinned_slots = pinned_slots,
            .pinned_slot_count = 0,
            .access_tick = 0,
            .stats = .{},
        };
    }

    /// Drains any in-flight reads targeting `pool` before releasing startup
    /// metadata so no background DMA can outlive the slot pool.
    pub fn deinit(self: *ExpertCache, allocator: std.mem.Allocator) void {
        self.drainInflightBestEffort();
        allocator.free(self.pinned_slots);
        allocator.free(self.slots);
        allocator.free(self.records);
        self.pinned_slots = &.{};
        self.slots = &.{};
        self.records = &.{};
        self.pinned_slot_count = 0;
    }

    /// Registers a hot expert (`local_wired_ram`) at startup.
    pub fn registerHot(self: *ExpertCache, layer: u16, expert_idx: u16, hot: HotExpertTriple) CacheError!void {
        const idx = try self.flatIndex(layer, expert_idx);
        self.records[idx] = .{
            .placement = .{ .local_wired_ram = hot },
            .slot = INVALID_SLOT,
        };
    }

    /// Registers a cold expert (`local_nvme_ssd`) at startup, validating its
    /// three blob sizes fit inside the `ExpertSlotPool` sub-regions / classes.
    pub fn registerCold(self: *ExpertCache, layer: u16, expert_idx: u16, cold: ColdExpertTriple) CacheError!void {
        const idx = try self.flatIndex(layer, expert_idx);
        if (cold.fd < 0) return error.InvalidArgument;
        if (self.pool.is_multi_class) {
            const total_bytes = std.math.cast(usize, cold.totalBlobBytes()) orelse return error.BlobExceedsSlotCapacity;
            if (self.pool.classForBytes(total_bytes) == null) return error.BlobExceedsSlotCapacity;
        } else {
            if (cold.gate.len > self.pool.spec.gate_blob_bytes or
                cold.up.len > self.pool.spec.up_blob_bytes or
                cold.down.len > self.pool.spec.down_blob_bytes)
            {
                return error.BlobExceedsSlotCapacity;
            }
        }
        if ((cold.gate_params_offset != 0 and cold.gate_params_offset >= cold.gate.len) or
            (cold.up_params_offset != 0 and cold.up_params_offset >= cold.up.len) or
            (cold.down_params_offset != 0 and cold.down_params_offset >= cold.down.len))
        {
            return error.InvalidParamsOffset;
        }
        self.records[idx] = .{
            .placement = .{ .local_nvme_ssd = cold },
            .slot = INVALID_SLOT,
        };
    }

    /// Registers a reserved Thunderbolt peer expert (`thunderbolt_peer`).
    pub fn registerPeer(self: *ExpertCache, layer: u16, expert_idx: u16, peer: expert.PeerExpert) CacheError!void {
        const idx = try self.flatIndex(layer, expert_idx);
        self.records[idx] = .{
            .placement = .{ .thunderbolt_peer = peer },
            .slot = INVALID_SLOT,
        };
    }

    /// Queries the current residency state of `(layer, expert_idx)` without mutating state.
    pub fn residencyState(self: *const ExpertCache, layer: u16, expert_idx: u16) ResidencyState {
        if (layer >= self.num_layers or expert_idx >= self.num_experts) return .unregistered;
        const rec = self.records[@as(usize, layer) * self.num_experts + expert_idx];
        const placement = rec.placement orelse return .unregistered;
        return switch (placement) {
            .local_wired_ram => .hot,
            .thunderbolt_peer => .remote_peer,
            .local_nvme_ssd => blk: {
                if (rec.slot == INVALID_SLOT) break :blk .cold_nvme;
                break :blk switch (self.slots[rec.slot].state) {
                    .ready => .cached_ready,
                    .inflight => .cached_inflight,
                    .empty, .failed, .quarantined => .cold_nvme,
                };
            },
        };
    }

    /// Returns `true` if `(layer, expert_idx)` is immediately resident (hot or cached `.ready`).
    pub fn isResident(self: *const ExpertCache, layer: u16, expert_idx: u16) bool {
        return switch (self.residencyState(layer, expert_idx)) {
            .hot, .cached_ready => true,
            else => false,
        };
    }

    /// Returns `true` if `(layer, expert_idx)` is hot, cached `.ready`, or `.inflight`.
    pub fn isResidentOrInflight(self: *const ExpertCache, layer: u16, expert_idx: u16) bool {
        return switch (self.residencyState(layer, expert_idx)) {
            .hot, .cached_ready, .cached_inflight => true,
            else => false,
        };
    }

    pub fn telemetry(self: *const ExpertCache) Telemetry {
        var t = self.stats;
        t.unused_prefetched_resident = self.countCurrentlyUnusedPrefetched();
        return t;
    }

    pub fn resetTelemetry(self: *ExpertCache) void {
        self.stats = .{};
    }

    pub fn pinnedCount(self: *const ExpertCache) usize {
        return self.pinned_slot_count;
    }

    pub fn slotCount(self: *const ExpertCache) u32 {
        return @intCast(self.slots.len);
    }

    pub fn workingSetCap(self: *const ExpertCache) u32 {
        return self.working_set_cap;
    }

    pub fn workingSetCount(self: *const ExpertCache) u32 {
        return self.working_set_count;
    }

    pub fn slotTier(self: *const ExpertCache, layer: u16, expert_idx: u16) ?SlotTier {
        if (layer >= self.num_layers or expert_idx >= self.num_experts) return null;
        const rec = self.records[@as(usize, layer) * self.num_experts + expert_idx];
        if (rec.slot == INVALID_SLOT) return null;
        const slot = self.slots[rec.slot];
        if (slot.state != .ready and slot.state != .inflight) return null;
        return slot.tier;
    }

    pub fn sessionFreq(self: *const ExpertCache, layer: u16, expert_idx: u16) u32 {
        if (layer >= self.num_layers or expert_idx >= self.num_experts) return 0;
        return self.records[@as(usize, layer) * self.num_experts + expert_idx].session_freq;
    }

    pub fn recordColdSkipped(self: *ExpertCache, skipped: u64) void {
        self.stats.cold_skipped_min_weight += skipped;
    }

    /// Opt-in `C27` approximate cold-tail skipping (`min_weight > 0.0`) directly
    /// over a populated `moe.MoeWorkspace` CSR schedule (`0` heap allocations!).
    ///
    /// - Default `min_weight <= 0.0`: strictly `0` experts skipped (`100%` lossless).
    /// - Keeps ALL wired `.hot` experts AND ALL currently resident/in-flight cold
    ///   experts (`.cached_ready`, `.cached_inflight`) unconditionally.
    /// - Skips ONLY uncached NVMe-miss cold tail experts (`.cold_nvme`) whose
    ///   normalized per-token routing weight `< min_weight` (never skipping the
    ///   top-1 expert if every selected expert for a token was an uncached miss).
    /// - Renormalizes remaining per-token routing weights when `norm_topk_prob` is
    ///   active, rebuilds the CSR schedule (+ optional heterogeneous buckets), and
    ///   zeroes `ws.down_out` for every skipped `(tok, k)` slot so `ami_moe_reduce_f16`
    ///   adds exact `0.0f`.
    pub fn filterColdTailWorkspace(
        self: *ExpertCache,
        layer: u16,
        ws: *moe.MoeWorkspace,
        m: u32,
        top_k: u32,
        hidden_size: u32,
        norm_topk_prob: bool,
        min_weight: f32,
        expert_dtypes: ?[]const quant.WeightDType,
    ) u64 {
        if (min_weight <= 0.0 or m == 0 or top_k == 0) return 0;
        const m_u: usize = m;
        const tk_u: usize = @min(@as(usize, top_k), moe.MAX_TOP_K);
        const h_u: usize = hidden_size;
        const n_exp: usize = @min(@as(usize, self.num_experts), moe.MAX_EXPERTS);

        var counts: [moe.MAX_EXPERTS]u32 = @splat(0);
        var cursors: [moe.MAX_EXPERTS]u32 = @splat(0);
        var total_skipped: u64 = 0;

        // Pass 1: evaluate per-token skip decisions, keep hot + resident unconditionally,
        // guard top-1, renormalize kept weights, zero skipped `down_out` rows, and mark
        // skipped entries with temporary sentinel `-1.0` in `scratch_topk_weights`.
        for (0..m_u) |tok| {
            const base = tok * tk_u;
            const e_row = ws.scratch_topk_experts[base .. base + tk_u];
            const w_row = ws.scratch_topk_weights[base .. base + tk_u];

            var orig_sum: f32 = 0.0;
            var best_k: usize = 0;
            var best_w: f32 = -std.math.inf(f32);
            for (0..tk_u) |k| {
                const wk = w_row[k];
                orig_sum += wk;
                if (wk > best_w) {
                    best_w = wk;
                    best_k = k;
                }
            }

            var keep: [moe.MAX_TOP_K]bool = @splat(true);
            var kept_cnt: usize = 0;
            var tok_skipped: u64 = 0;
            for (0..tk_u) |k| {
                const eid = e_row[k];
                const keep_uncond = if (eid < n_exp) switch (self.residencyState(layer, @intCast(eid))) {
                    .hot, .cached_ready, .cached_inflight => true,
                    else => false,
                } else true;
                const w_norm: f32 = if (orig_sum > 0.0) (w_row[k] / orig_sum) else 0.0;
                if (!keep_uncond and w_norm < min_weight) {
                    keep[k] = false;
                    tok_skipped += 1;
                } else {
                    kept_cnt += 1;
                }
            }

            // Safety guard: never skip all `top_k` experts for a token.
            if (kept_cnt == 0) {
                keep[best_k] = true;
                kept_cnt = 1;
                tok_skipped -|= 1;
            }

            if (tok_skipped > 0) {
                total_skipped += tok_skipped;
                var kept_sum: f32 = 0.0;
                for (0..tk_u) |k| {
                    if (keep[k]) kept_sum += w_row[k];
                }
                const renorm: f32 = if (norm_topk_prob and kept_sum > 0.0 and orig_sum > 0.0)
                    (orig_sum / kept_sum)
                else
                    1.0;
                for (0..tk_u) |k| {
                    if (keep[k]) {
                        w_row[k] *= renorm;
                        if (e_row[k] < n_exp) counts[e_row[k]] += 1;
                    } else {
                        w_row[k] = -1.0; // Temporary sentinel cleared in Pass 2.
                        const d_base = (base + k) * h_u;
                        if (d_base + h_u <= ws.down_out.len) {
                            @memset(ws.down_out[d_base .. d_base + h_u], 0.0);
                        }
                    }
                }
            } else {
                for (0..tk_u) |k| {
                    if (e_row[k] < n_exp) counts[e_row[k]] += 1;
                }
            }
        }

        if (total_skipped == 0) return 0;

        // Pass 2: rebuild dense CSR arrays with only kept assignments.
        var num_u: u32 = 0;
        var total_a: u32 = 0;
        for (0..n_exp) |e| {
            const c = counts[e];
            if (c == 0) continue;
            ws.unique_experts[num_u] = @intCast(e);
            ws.expert_token_offsets[num_u] = total_a;
            cursors[e] = total_a;
            total_a += c;
            num_u += 1;
        }
        ws.expert_token_offsets[num_u] = total_a;

        for (0..m_u) |tok| {
            const base = tok * tk_u;
            const e_row = ws.scratch_topk_experts[base .. base + tk_u];
            const w_row = ws.scratch_topk_weights[base .. base + tk_u];
            for (0..tk_u) |k| {
                const wk = w_row[k];
                if (wk < 0.0) {
                    w_row[k] = 0.0;
                    continue;
                }
                const eid = e_row[k];
                if (eid >= n_exp) continue;
                const pos = cursors[eid];
                cursors[eid] = pos + 1;
                ws.token_indices[pos] = @intCast(tok);
                ws.routing_weights[pos] = wk;
                ws.slot_k_indices[pos] = @intCast(k);
            }
        }

        ws.schedule_header.num_unique_experts = num_u;
        ws.schedule_header.total_assignments = total_a;
        ws.schedule_header.m = m;
        ws.schedule_header.top_k = top_k;
        if (expert_dtypes) |ed| {
            ws.rebuildSchemeBucketsCpu(ed);
        }
        self.stats.cold_skipped_min_weight += total_skipped;
        return total_skipped;
    }

    pub fn residentColdCount(self: *const ExpertCache) usize {
        var count: usize = 0;
        for (self.slots) |slot| {
            if (slot.state == .ready) count += 1;
        }
        return count;
    }

    pub fn inflightColdCount(self: *const ExpertCache) usize {
        var count: usize = 0;
        for (self.slots) |slot| {
            if (slot.state == .inflight) count += 1;
        }
        return count;
    }

    pub fn quarantinedSlotCount(self: *const ExpertCache) usize {
        var count: usize = 0;
        for (self.slots) |slot| {
            if (slot.state == .quarantined) count += 1;
        }
        return count;
    }

    /// Returns the current decayed LFU score of a resident/in-flight cold expert,
    /// or `null` if it is hot, unregistered, or not currently in the slot pool.
    pub fn slotLfuScore(self: *const ExpertCache, layer: u16, expert_idx: u16) ?u32 {
        if (layer >= self.num_layers or expert_idx >= self.num_experts) return null;
        const rec = self.records[@as(usize, layer) * self.num_experts + expert_idx];
        if (rec.slot == INVALID_SLOT) return null;
        const slot = self.slots[rec.slot];
        if (slot.state != .ready and slot.state != .inflight) return null;
        return slot.lfu_score;
    }

    /// Populates `out_cold_nonresident[0..num_experts]` for `layer`: `true` if
    /// expert `e` is cold on NVMe and not currently `.ready` in the wired pool
    /// (used by D7 byte-budget tree pruning `cold_penalty_bytes`). Zero alloc.
    pub fn layerColdMask(self: *const ExpertCache, layer: u16, out_cold_nonresident: []bool) CacheError!void {
        if (layer >= self.num_layers) return error.ExpertOutOfRange;
        if (out_cold_nonresident.len < self.num_experts) return error.InvalidArgument;
        const base = @as(usize, layer) * @as(usize, self.num_experts);
        for (0..self.num_experts) |e| {
            const rec = self.records[base + e];
            out_cold_nonresident[e] = if (rec.placement) |p| switch (p) {
                .local_wired_ram => false,
                .thunderbolt_peer => true,
                .local_nvme_ssd => rec.slot == INVALID_SLOT or self.slots[rec.slot].state != .ready,
            } else false;
        }
    }

    /// Counts slots currently resident in the pool that were prefetched and have
    /// not yet been consumed by `acquirePinned`.
    pub fn countCurrentlyUnusedPrefetched(self: *const ExpertCache) u64 {
        var count: u64 = 0;
        for (self.slots) |slot| {
            if (slot.state == .ready and slot.prefetched_unused) count += 1;
        }
        return count;
    }

    /// Explicitly halves every non-empty slot's LFU score and every `(layer, expert)`
    /// session frequency counter (also triggered automatically every `decay_interval` accesses).
    pub fn decayAll(self: *ExpertCache) void {
        for (self.slots) |*slot| {
            if (slot.state != .empty) {
                slot.lfu_score >>= 1;
            }
        }
        for (self.records) |*rec| {
            rec.session_freq >>= 1;
        }
    }

    /// Non-blocking poll absorbing completed async I/O sub-blobs from `reader`.
    /// Zero dynamic heap allocation.
    pub fn pollCompletions(self: *ExpertCache) aio.EngineError!usize {
        var comps: [aio.MAX_INFLIGHT]aio.Completion = undefined;
        var total: usize = 0;
        while (self.reader.inflightCount() > 0) {
            const n = try self.reader.poll(&comps);
            if (n == 0) break;
            for (comps[0..n]) |c| {
                self.handleCompletion(c);
            }
            total += n;
        }
        return total;
    }

    /// Waits for at least one async I/O completion from `reader` (up to `timeout_ms`).
    pub fn waitCompletions(self: *ExpertCache, timeout_ms: ?u64) aio.EngineError!usize {
        if (self.reader.inflightCount() == 0) return 0;
        var comps: [aio.MAX_INFLIGHT]aio.Completion = undefined;
        const n = try self.reader.wait(&comps, timeout_ms);
        for (comps[0..n]) |c| {
            self.handleCompletion(c);
        }
        return n;
    }

    /// Waits until all in-flight cold-expert reads have completed.
    pub fn drainInflight(self: *ExpertCache) CacheError!void {
        while (self.reader.inflightCount() > 0) {
            const n = try self.waitCompletions(self.io_timeout_ms);
            if (n == 0 and self.reader.inflightCount() > 0) return error.Timeout;
        }
    }

    /// Asynchronously prefetches `(layer, expert_idx)` into the wired slot pool.
    ///
    /// - Hot experts return `.already_hot` immediately.
    /// - Already resident cold experts update LFU + recency and return `.already_resident`.
    /// - Already in-flight cold experts coalesce without duplicate I/O (`.coalesced_inflight`).
    /// - Missing cold experts evict the lowest-score unpinned `.ready` slot of
    ///   compatible size class (with upward spillover) and submit either 1 single-extent
    ///   contiguous read (`P1.1`) or 3 fallback reads with zero heap allocation.
    pub fn prefetch(self: *ExpertCache, layer: u16, expert_idx: u16) CacheError!PrefetchOutcome {
        const idx = try self.flatIndex(layer, expert_idx);
        _ = try self.pollCompletions();

        const rec = &self.records[idx];
        const placement = rec.placement orelse return error.ExpertNotRegistered;
        const cold = switch (placement) {
            .local_wired_ram => return .already_hot,
            .thunderbolt_peer => return error.TransportUnavailable,
            .local_nvme_ssd => |c| c,
        };

        if (rec.slot != INVALID_SLOT) {
            const s = rec.slot;
            const slot = &self.slots[s];
            switch (slot.state) {
                .ready => {
                    self.touchSlot(s);
                    return .already_resident;
                },
                .inflight => {
                    self.stats.prefetch_coalesced += 1;
                    return .coalesced_inflight;
                },
                .empty, .failed, .quarantined => {
                    rec.slot = INVALID_SLOT;
                },
            }
        }

        const needed_io_blobs = requiredIoBlobs(cold);
        // Check I/O queue headroom before evicting any resident victim slot.
        if (self.reader.availableSlots() < needed_io_blobs) {
            return error.QueueFull;
        }

        const needed_bytes: usize = @intCast(cold.totalBlobBytes());
        const victim_idx = self.selectEvictionVictimForBytes(needed_bytes) orelse return error.NoEvictableSlot;
        self.evictIfReady(victim_idx);

        try self.startSlotLoad(victim_idx, .{ .layer = layer, .expert = expert_idx }, idx, cold, true, false);
        self.stats.prefetch_submitted += 1;
        return .submitted;
    }

    /// Acquires `(layer, expert_idx)` and pins its slot (`pin_count += 1`) for
    /// the current verification pass so it can never be evicted mid-pass.
    ///
    /// - Hot experts increment `hot_hits` with zero slot consumption.
    /// - Ready cold slots record `prefetch_hits` (first use after prefetch) or `cache_hits`.
    /// - In-flight cold slots wait only for that slot's completion (`prefetch_wait_ns`).
    /// - Missing cold slots evict an unpinned victim of compatible size class
    ///   (or return `error.NoEvictableSlot` if all eligible slots are pinned) and
    ///   issue a synchronous read (`sync_misses`).
    pub fn acquirePinned(self: *ExpertCache, layer: u16, expert_idx: u16) CacheError!PinnedSlot {
        const idx = try self.flatIndex(layer, expert_idx);
        _ = try self.pollCompletions();

        const rec = &self.records[idx];
        const placement = rec.placement orelse return error.ExpertNotRegistered;
        const key: ExpertKey = .{ .layer = layer, .expert = expert_idx };

        switch (placement) {
            .local_wired_ram => |hot| {
                self.stats.hot_hits += 1;
                return .{
                    .key = key,
                    .slot_index = null,
                    .weights = hot.weights,
                    .metal_buffer = hot.metal_buffer,
                    .gate_bytes = hot.gate.bytes,
                    .up_bytes = hot.up.bytes,
                    .down_bytes = hot.down.bytes,
                    .is_hot = true,
                };
            },
            .thunderbolt_peer => return error.TransportUnavailable,
            .local_nvme_ssd => |cold| {
                if (rec.slot != INVALID_SLOT) {
                    const s = rec.slot;
                    const slot = &self.slots[s];
                    switch (slot.state) {
                        .ready => {
                            self.pinSlot(s);
                            const was_promoted = (slot.tier == .lfu_working_set);
                            self.touchSlot(s);
                            self.bumpSessionFreq(idx);
                            if (slot.prefetched_unused) {
                                slot.prefetched_unused = false;
                                self.stats.prefetch_hits += 1;
                            } else {
                                self.stats.cache_hits += 1;
                            }
                            if (was_promoted) {
                                self.stats.promoted_hits += 1;
                            } else {
                                self.maybePromoteSlot(s, idx);
                            }
                            return self.buildColdPinnedSlot(key, s, cold);
                        },
                        .inflight => {
                            // Pin immediately so completion cannot be evicted before we return.
                            self.pinSlot(s);
                            const t0 = monotonicNowNs();
                            self.waitSlotDone(s) catch |err| {
                                self.unpinSlot(s);
                                return err;
                            };
                            const t1 = monotonicNowNs();
                            const wait_ns = t1 -| t0;
                            self.stats.prefetch_wait_ns += wait_ns;
                            self.stats.acquire_wall_ns += wait_ns;

                            if (slot.state == .failed) {
                                const err = mapSlotFailure(slot);
                                self.clearFailedPinnedSlot(s, idx);
                                return err;
                            }
                            self.touchSlot(s);
                            self.bumpSessionFreq(idx);
                            if (slot.prefetched_unused) {
                                slot.prefetched_unused = false;
                                self.stats.prefetch_hits += 1;
                            } else {
                                self.stats.cache_hits += 1;
                            }
                            self.maybePromoteSlot(s, idx);
                            return self.buildColdPinnedSlot(key, s, cold);
                        },
                        .failed => {
                            self.clearFailedUnpinnedSlot(s, idx);
                        },
                        .empty, .quarantined => {
                            rec.slot = INVALID_SLOT;
                        },
                    }
                }

                const needed_bytes: usize = @intCast(cold.totalBlobBytes());
                const needed_io_blobs = requiredIoBlobs(cold);

                // Cold miss: if every slot of compatible class is actively pinned or quarantined, refuse immediately.
                if (self.countUnpinnedEligibleSlots(needed_bytes) == 0) {
                    return error.NoEvictableSlot;
                }

                const miss_t0 = monotonicNowNs();

                // Acquire an empty or unpinned ready slot of compatible class; if all eligible
                // unpinned slots are currently in-flight prefetches, wait cleanly for one DMA to finish.
                var victim_idx: ?u32 = self.selectEvictionVictimForBytes(needed_bytes);
                while (victim_idx == null) {
                    if (self.countUnpinnedEligibleSlots(needed_bytes) == 0) return error.NoEvictableSlot;
                    if (self.reader.inflightCount() == 0) return error.NoEvictableSlot;
                    const got = try self.waitCompletions(self.io_timeout_ms);
                    if (got == 0) return error.Timeout;
                    victim_idx = self.selectEvictionVictimForBytes(needed_bytes);
                }

                // Ensure I/O engine has room for `needed_io_blobs` (1 contiguous or 3 fallback) before evicting victim.
                while (self.reader.availableSlots() < needed_io_blobs) {
                    const got = try self.waitCompletions(self.io_timeout_ms);
                    if (got == 0 and self.reader.availableSlots() < needed_io_blobs) {
                        return error.Timeout;
                    }
                }

                const s = victim_idx.?;
                self.evictIfReady(s);

                try self.startSlotLoad(s, key, idx, cold, false, true);
                self.waitSlotDone(s) catch |err| {
                    self.unpinSlot(s);
                    return err;
                };

                const miss_t1 = monotonicNowNs();
                const wait_ns = miss_t1 -| miss_t0;
                self.stats.sync_miss_wait_ns += wait_ns;
                self.stats.acquire_wall_ns += wait_ns;

                const slot = &self.slots[s];
                if (slot.state == .failed) {
                    const err = mapSlotFailure(slot);
                    self.clearFailedPinnedSlot(s, idx);
                    return err;
                }

                self.touchSlot(s);
                self.bumpSessionFreq(idx);
                self.stats.sync_misses += 1;
                self.maybePromoteSlot(s, idx);
                return self.buildColdPinnedSlot(key, s, cold);
            },
        }
    }

    /// Bumps `(layer, expert)` session frequency by `@min(@max(count, 1), 4)`
    /// (`P2.2` CSR multiplicity promotion).
    pub fn bumpSessionFreqBy(self: *ExpertCache, flat_idx: usize, count: u32) void {
        if (flat_idx >= self.records.len) return;
        const inc: u32 = @min(@max(count, 1), 4);
        const cur = self.records[flat_idx].session_freq;
        self.records[flat_idx].session_freq = @min(cur +| inc, MAX_LFU_SCORE);
    }

    /// Counts unpinned, non-quarantined slots whose byte capacity is `>= needed_bytes`
    /// (for Wave 2 wide-prefill sub-windowing).
    pub fn countUnpinnedEligibleSlots(self: *const ExpertCache, needed_bytes: usize) u32 {
        const c0 = self.pool.classForBytes(needed_bytes) orelse return 0;
        return self.countUnpinnedEligibleAtOrAboveClass(c0);
    }

    fn countUnpinnedEligibleAtOrAboveClass(self: *const ExpertCache, min_class: u8) u32 {
        if (min_class >= self.pool.class_count) return 0;
        const start_slot = self.pool.class_slot_starts[min_class];
        const end_slot = self.pool.class_slot_starts[self.pool.class_count];
        var count: u32 = 0;
        for (self.slots[start_slot..end_slot]) |slot| {
            if (slot.pin_count == 0 and slot.state != .quarantined) {
                count += 1;
            }
        }
        return count;
    }

    /// Zero-allocation LBA-sorted layer batch acquire with CSR multiplicity promotion
    /// (`P1.3`, `P2.2`).
    ///
    /// Pass 1 immediately handles `.local_wired_ram` (`hot_hits += 1`) and
    /// already-`.ready`/`.inflight` cold slots, pinning them FIRST so Pass 2
    /// cannot evict a same-layer hit, and bumping `session_freq` from `csr_offsets`.
    /// Pass 2 collects remaining cold misses on the stack (`<= 512`), insertion-sorts
    /// by ascending `file_offset`, pumps async loads up to
    /// `min(remaining, unpinned_eligible, reader.availableSlots())`, and waits/pins
    /// completions until every `eid` in `unique_experts` is pinned and `out_weights[eid]`
    /// is populated.
    /// Begins a zero-allocation LBA-sorted layer batch acquire (`M9.15` `G31`, `C5`).
    ///
    /// Pass 1 calls `pollCompletions()`, records `.local_wired_ram` hot hits and
    /// already-`.ready` cold hits as `resident` (pinning `.ready` slots immediately
    /// so Pass 2 cannot evict a same-layer hit), pins `.inflight` cold hits as
    /// `pending`, and collects cold misses.
    ///
    /// On the fast path (`!batch.hasPending()`), returns immediately with zero
    /// Pass-2 work. Otherwise Pass 2 insertion-sorts misses by ascending
    /// `file_offset`, runs the upfront per-class suffix pigeonhole check, submits
    /// misses up to available slot and I/O capacity via `startSlotLoad(..., true)`,
    /// and immediately writes deterministic `out_weights[eid]` offsets for BOTH
    /// `resident` AND all `.inflight`/submitted `pending` experts before returning.
    ///
    /// If `beginAcquireLayerBatch` itself fails, its internal `errdefer` rolls
    /// back every pin acquired during the call (before Stage 1 GPU work exists).
    pub fn beginAcquireLayerBatch(
        self: *ExpertCache,
        layer: u16,
        unique_experts: []const u32,
        csr_offsets: ?[]const u32,
        out_weights: []moe.ExpertWeights,
    ) CacheError!PendingLayerBatch {
        if (layer >= self.num_layers) return error.ExpertOutOfRange;
        if (unique_experts.len == 0) return .{ .layer = layer };
        if (csr_offsets) |offs| {
            if (offs.len < unique_experts.len + 1) return error.InvalidArgument;
        }
        for (unique_experts) |eid_u32| {
            if (eid_u32 >= self.num_experts) return error.ExpertOutOfRange;
            if (eid_u32 >= out_weights.len) return error.InvalidArgument;
            const idx = @as(usize, layer) * @as(usize, self.num_experts) + @as(usize, eid_u32);
            const placement = self.records[idx].placement orelse return error.ExpertNotRegistered;
            if (placement == .thunderbolt_peer) return error.TransportUnavailable;
        }

        _ = try self.pollCompletions();

        var batch: PendingLayerBatch = .{ .layer = layer };
        var rollback_active = true;
        errdefer if (rollback_active) {
            self.rollbackBatchPins(&batch);
        };

        var seen_miss: [moe.MAX_EXPERTS]bool = @splat(false);
        var seen_inflight: [moe.MAX_EXPERTS]bool = @splat(false);

        // Pass 1: resolve hot experts and pin already-ready / inflight cold hits first.
        for (unique_experts, 0..) |eid_u32, u| {
            const eid: u16 = @intCast(eid_u32);
            const idx = @as(usize, layer) * @as(usize, self.num_experts) + @as(usize, eid);
            const rec = &self.records[idx];
            const mult: u32 = if (csr_offsets) |offs| @min(@max(offs[u + 1] -| offs[u], 1), 4) else 1;
            switch (rec.placement.?) {
                .local_wired_ram => |hot| {
                    self.stats.hot_hits += 1;
                    out_weights[eid_u32] = hot.weights;
                    if (eid < batch.resident_mask.len and !batch.resident_mask[eid]) {
                        batch.resident_mask[eid] = true;
                        batch.resident_count += 1;
                    }
                },
                .thunderbolt_peer => return error.TransportUnavailable,
                .local_nvme_ssd => |cold| {
                    if (rec.slot != INVALID_SLOT) {
                        const s = rec.slot;
                        const slot = &self.slots[s];
                        switch (slot.state) {
                            .ready => {
                                self.pinSlot(s);
                                batch.pushCallPin(s);
                                const was_promoted = (slot.tier == .lfu_working_set);
                                self.touchSlot(s);
                                self.bumpSessionFreqBy(idx, mult);
                                if (slot.prefetched_unused) {
                                    slot.prefetched_unused = false;
                                    self.stats.prefetch_hits += 1;
                                } else {
                                    self.stats.cache_hits += 1;
                                }
                                if (was_promoted) {
                                    self.stats.promoted_hits += 1;
                                } else {
                                    self.maybePromoteSlot(s, idx);
                                }
                                out_weights[eid_u32] = self.buildColdPinnedSlot(.{ .layer = layer, .expert = eid }, s, cold).weights;
                                if (eid < batch.resident_mask.len and !batch.resident_mask[eid]) {
                                    batch.resident_mask[eid] = true;
                                    batch.resident_count += 1;
                                }
                                continue;
                            },
                            .inflight => {
                                if (eid < seen_inflight.len) {
                                    if (seen_inflight[eid]) continue;
                                    seen_inflight[eid] = true;
                                }
                                self.pinSlot(s);
                                batch.pushCallPin(s);
                                // `resolveSlotSubOffsets` is deterministic before DMA finishes;
                                // populate `out_weights[eid]` now so `finishAcquireLayerBatch`
                                // never mutates `out_weights` while Stage 1 GPU executes.
                                out_weights[eid_u32] = self.buildColdPinnedSlot(.{ .layer = layer, .expert = eid }, s, cold).weights;
                                if (batch.inflight_count == batch.inflight_hits.len) {
                                    // Flush overflow inflight hits safely while keeping all pinned.
                                    for (batch.inflight_hits[0..batch.inflight_count]) |*ih| {
                                        self.waitSlotDone(ih.slot_idx) catch |err| {
                                            batch.removeCallPin(ih.slot_idx);
                                            self.unpinSlot(ih.slot_idx);
                                            return err;
                                        };
                                        const fin_ns = monotonicNowNs();
                                        const w_ns = fin_ns -| ih.t0;
                                        self.stats.prefetch_wait_ns += w_ns;
                                        batch.item_wait_ns += w_ns;
                                        if (fin_ns > batch.wait_t1) batch.wait_t1 = fin_ns;
                                        const ih_slot = &self.slots[ih.slot_idx];
                                        if (ih_slot.state == .failed) {
                                            const err = mapSlotFailure(ih_slot);
                                            batch.removeCallPin(ih.slot_idx);
                                            self.clearFailedPinnedSlot(ih.slot_idx, ih.rec_idx);
                                            return err;
                                        }
                                        self.touchSlot(ih.slot_idx);
                                        self.bumpSessionFreqBy(ih.rec_idx, ih.mult);
                                        if (ih_slot.prefetched_unused) {
                                            ih_slot.prefetched_unused = false;
                                            self.stats.prefetch_hits += 1;
                                        } else {
                                            self.stats.cache_hits += 1;
                                        }
                                        self.maybePromoteSlot(ih.slot_idx, ih.rec_idx);
                                        if (ih.eid < batch.resident_mask.len and !batch.resident_mask[ih.eid]) {
                                            batch.resident_mask[ih.eid] = true;
                                            batch.resident_count += 1;
                                        }
                                        batch.pending_count -|= 1;
                                    }
                                    batch.inflight_count = 0;
                                }
                                const ih_t0 = monotonicNowNs();
                                if (batch.wait_t0 == null or ih_t0 < batch.wait_t0.?) batch.wait_t0 = ih_t0;
                                batch.inflight_hits[batch.inflight_count] = .{
                                    .t0 = ih_t0,
                                    .rec_idx = @intCast(idx),
                                    .slot_idx = s,
                                    .mult = mult,
                                    .eid = eid,
                                };
                                batch.inflight_count += 1;
                                batch.pending_count += 1;
                                continue;
                            },
                            .failed => {
                                self.clearFailedUnpinnedSlot(s, idx);
                            },
                            .empty, .quarantined => {
                                rec.slot = INVALID_SLOT;
                            },
                        }
                    }

                    if (eid < seen_miss.len) {
                        if (seen_miss[eid]) continue;
                        seen_miss[eid] = true;
                    }
                    if (batch.miss_count == batch.misses.len) return error.InvalidConfig;
                    const total_bytes: usize = @intCast(cold.totalBlobBytes());
                    const cl_opt = cold.contiguousLayout();
                    const file_off: u64 = if (cl_opt) |cl|
                        cl.file_offset
                    else
                        @min(cold.gate.offset, @min(cold.up.offset, cold.down.offset));
                    const io_blobs: u8 = if (cl_opt != null) 1 else BLOBS_PER_EXPERT;
                    batch.misses[batch.miss_count] = .{
                        .file_offset = file_off,
                        .total_bytes = total_bytes,
                        .rec_idx = @intCast(idx),
                        .mult = mult,
                        .eid = eid,
                        .needed_io_blobs = io_blobs,
                    };
                    batch.miss_count += 1;
                    batch.pending_count += 1;
                },
            }
        }

        // Fast path: all experts are already resident (.hot or .ready) — zero Pass-2 work.
        if (!batch.hasPending()) {
            self.flushBatchAcquireWallNs(&batch);
            rollback_active = false;
            return batch;
        }

        // Pass 2: insertion-sort misses by ascending `file_offset` (monotonic LBA sweep),
        // run per-class suffix pigeonhole check, and submit up to available capacity.
        if (batch.miss_count > 1) {
            for (1..batch.miss_count) |i| {
                const key_item = batch.misses[i];
                var j: usize = i;
                while (j > 0 and (batch.misses[j - 1].file_offset > key_item.file_offset or
                    (batch.misses[j - 1].file_offset == key_item.file_offset and batch.misses[j - 1].eid > key_item.eid)))
                {
                    batch.misses[j] = batch.misses[j - 1];
                    j -= 1;
                }
                batch.misses[j] = key_item;
            }
        }

        if (batch.miss_count > 0) {
            // Fast pigeonhole check across ascending size classes before issuing any I/O.
            for (0..self.pool.class_count) |ci| {
                const c_u8: u8 = @intCast(ci);
                const c_bytes = self.pool.class_specs[ci].slot_bytes;
                var need_ge: u32 = 0;
                for (batch.misses[0..batch.miss_count]) |m| {
                    const mc = self.pool.classForBytes(m.total_bytes) orelse return error.BlobExceedsSlotCapacity;
                    if (mc >= c_u8) need_ge += 1;
                }
                if (need_ge > self.countUnpinnedEligibleSlots(c_bytes)) {
                    return error.NoEvictableSlot;
                }
            }

            // Submit misses immediately and populate deterministic `out_weights[m.eid]`.
            try self.pumpPendingBatchMisses(&batch, out_weights);
        }

        rollback_active = false;
        return batch;
    }

    /// Completes an in-flight `PendingLayerBatch` started by `beginAcquireLayerBatch`.
    ///
    /// Pumps any deferred misses (only when `!batch.allSubmitted()`, in which case
    /// no Stage 1 GPU dispatch may be reading `out_weights`), awaits all remaining
    /// async reads, updates `prefetch_wait_ns`, `sync_miss_wait_ns`, `acquire_wall_ns`
    /// (preserving `acquire_wall_ns <= sync_miss_wait_ns + prefetch_wait_ns`), and
    /// applies slot touch / LFU / promotion bookkeeping.
    ///
    /// **CRITICAL ERROR-ROLLBACK SAFETY**: On I/O error, Stage-1 `resident` slots
    /// are intentionally left PINNED (Stage-1 GPU may still be reading them). Only
    /// the failed Stage-2 slot is cleared via `clearFailedPinnedSlot` (swap-removed
    /// from `pinned_slots` and `batch.call_pins` so no double-unpin occurs). Two-stage
    /// callers must wait GPU idle before calling `releasePins()`.
    pub fn finishAcquireLayerBatch(
        self: *ExpertCache,
        batch: *PendingLayerBatch,
        out_weights: []moe.ExpertWeights,
    ) CacheError!void {
        if (!batch.hasPending() or
            (batch.inflight_finalized == batch.inflight_count and batch.misses_finalized == batch.miss_count))
        {
            return;
        }

        defer self.flushBatchAcquireWallNs(batch);

        const deadline_ns = monotonicNowNs() +| (self.io_timeout_ms *| std.time.ns_per_ms);

        while (batch.inflight_finalized < batch.inflight_count or batch.misses_finalized < batch.miss_count) {
            // Submit any deferred misses only when `!batch.allSubmitted()`.
            // When `batch.allSubmitted()` is already true, this loop executes 0 times
            // and `out_weights` is never read or written during Stage 1 GPU execution.
            if (batch.next_to_submit < batch.miss_count) {
                try self.pumpPendingBatchMisses(batch, out_weights);
            }

            if (self.reader.inflightCount() > 0) {
                _ = try self.pollCompletions();
            }

            // Finalize completed Pass 1 inflight hits.
            for (batch.inflight_hits[0..batch.inflight_count]) |*ih| {
                if (ih.done) continue;
                const slot = &self.slots[ih.slot_idx];
                if (slot.state == .inflight) continue;
                if (slot.state == .failed) {
                    const err = mapSlotFailure(slot);
                    batch.removeCallPin(ih.slot_idx);
                    self.clearFailedPinnedSlot(ih.slot_idx, ih.rec_idx);
                    return err;
                }
                const fin_ns = monotonicNowNs();
                const w_ns = fin_ns -| ih.t0;
                self.stats.prefetch_wait_ns += w_ns;
                batch.item_wait_ns += w_ns;
                if (fin_ns > batch.wait_t1) batch.wait_t1 = fin_ns;
                self.touchSlot(ih.slot_idx);
                self.bumpSessionFreqBy(ih.rec_idx, ih.mult);
                if (slot.prefetched_unused) {
                    slot.prefetched_unused = false;
                    self.stats.prefetch_hits += 1;
                } else {
                    self.stats.cache_hits += 1;
                }
                self.maybePromoteSlot(ih.slot_idx, ih.rec_idx);
                ih.done = true;
                batch.inflight_finalized += 1;
            }

            // Finalize completed Pass 2 misses.
            for (batch.misses[0..batch.next_to_submit]) |*m| {
                if (m.done) continue;
                const slot = &self.slots[m.slot_idx];
                if (slot.state == .inflight) continue;
                if (slot.state == .failed) {
                    const err = mapSlotFailure(slot);
                    batch.removeCallPin(m.slot_idx);
                    self.clearFailedPinnedSlot(m.slot_idx, m.rec_idx);
                    return err;
                }
                const fin_ns = monotonicNowNs();
                const w_ns = fin_ns -| m.submit_ns;
                self.stats.sync_miss_wait_ns += w_ns;
                batch.item_wait_ns += w_ns;
                if (fin_ns > batch.wait_t1) batch.wait_t1 = fin_ns;
                self.touchSlot(m.slot_idx);
                self.bumpSessionFreqBy(m.rec_idx, m.mult);
                self.stats.sync_misses += 1;
                self.maybePromoteSlot(m.slot_idx, m.rec_idx);
                m.done = true;
                batch.misses_finalized += 1;
            }

            if (batch.inflight_finalized == batch.inflight_count and batch.misses_finalized == batch.miss_count) break;

            if (batch.next_to_submit < batch.miss_count) {
                const nm = batch.misses[batch.next_to_submit];
                if (self.reader.availableSlots() >= nm.needed_io_blobs and
                    self.selectBatchVictim(nm.total_bytes) != null)
                {
                    continue;
                }
            }

            if (self.reader.inflightCount() == 0) return error.NoEvictableSlot;
            const now = monotonicNowNs();
            if (now >= deadline_ns) return error.Timeout;
            const rem_ms = @max(@as(u64, 1), (deadline_ns - now) / std.time.ns_per_ms);
            const got = try self.waitCompletions(rem_ms);
            if (got == 0 and self.reader.inflightCount() > 0) return error.Timeout;
        }
    }

    fn pumpPendingBatchMisses(
        self: *ExpertCache,
        batch: *PendingLayerBatch,
        out_weights: []moe.ExpertWeights,
    ) CacheError!void {
        while (batch.next_to_submit < batch.miss_count) {
            const m = &batch.misses[batch.next_to_submit];
            if (m.eid >= out_weights.len) return error.InvalidArgument;
            const eligible = self.countUnpinnedEligibleSlots(m.total_bytes);
            if (eligible == 0) return error.NoEvictableSlot;
            const remaining = batch.miss_count - batch.next_to_submit;
            const avail_io = self.reader.availableSlots();
            const pump_budget = @min(remaining, @min(@as(usize, eligible), avail_io));
            if (pump_budget == 0 or avail_io < m.needed_io_blobs) break;

            const victim_idx = self.selectBatchVictim(m.total_bytes) orelse break;

            self.evictIfReady(victim_idx);
            const sub_ns = monotonicNowNs();
            m.submit_ns = sub_ns;
            if (batch.wait_t0 == null or sub_ns < batch.wait_t0.?) batch.wait_t0 = sub_ns;
            const cold = self.records[m.rec_idx].placement.?.local_nvme_ssd;
            try self.startSlotLoad(
                victim_idx,
                .{ .layer = batch.layer, .expert = m.eid },
                m.rec_idx,
                cold,
                false,
                true,
            );
            m.slot_idx = victim_idx;
            out_weights[m.eid] = self.buildColdPinnedSlot(.{ .layer = batch.layer, .expert = m.eid }, victim_idx, cold).weights;
            batch.pushCallPin(victim_idx);
            batch.next_to_submit += 1;
        }
    }

    fn flushBatchAcquireWallNs(self: *ExpertCache, batch: *PendingLayerBatch) void {
        if (batch.wait_t0) |t0| {
            if (batch.wait_t1 >= t0 and batch.item_wait_ns > 0) {
                self.stats.acquire_wall_ns += @min(batch.wait_t1 -| t0, batch.item_wait_ns);
            }
            batch.wait_t0 = null;
        }
    }

    fn rollbackBatchPins(self: *ExpertCache, batch: *PendingLayerBatch) void {
        var ri: usize = batch.call_pins_len;
        while (ri > 0) {
            ri -= 1;
            self.unpinSlot(batch.call_pins[ri]);
        }
        batch.call_pins_len = 0;
    }

    /// Zero-allocation LBA-sorted layer batch acquire with CSR multiplicity promotion
    /// (`P1.3`, `P2.2`). Thin single-stage wrapper over `beginAcquireLayerBatch` +
    /// `finishAcquireLayerBatch` with full pin rollback on error (since no Stage-1
    /// GPU work is in flight).
    pub fn acquireLayerBatchPinned(
        self: *ExpertCache,
        layer: u16,
        unique_experts: []const u32,
        csr_offsets: ?[]const u32,
        out_weights: []moe.ExpertWeights,
    ) CacheError!void {
        var batch = try self.beginAcquireLayerBatch(layer, unique_experts, csr_offsets, out_weights);
        if (!batch.hasPending()) return;
        errdefer self.rollbackBatchPins(&batch);
        try self.finishAcquireLayerBatch(&batch, out_weights);
    }

    /// Releases all active verification-pass pins (`pin_count = 0`). Zero heap allocation.
    pub fn releasePins(self: *ExpertCache) void {
        for (self.pinned_slots[0..self.pinned_slot_count]) |slot_idx| {
            self.slots[slot_idx].pin_count = 0;
        }
        self.pinned_slot_count = 0;
    }

    /// Decrements a single slot's pin count (no-op if `slot_index` is invalid or unpinned).
    pub fn releasePin(self: *ExpertCache, slot_index: u32) void {
        if (slot_index >= self.slots.len) return;
        self.unpinSlot(slot_index);
    }

    // -----------------------------------------------------------------------
    // Internal helpers (zero heap allocation)
    // -----------------------------------------------------------------------

    fn flatIndex(self: *const ExpertCache, layer: u16, expert_idx: u16) CacheError!usize {
        if (layer >= self.num_layers or expert_idx >= self.num_experts) {
            return error.ExpertOutOfRange;
        }
        return @as(usize, layer) * @as(usize, self.num_experts) + @as(usize, expert_idx);
    }

    fn nextTick(self: *ExpertCache) u64 {
        self.access_tick += 1;
        if (self.decay_interval > 0 and (self.access_tick % self.decay_interval) == 0) {
            self.decayAll();
        }
        return self.access_tick;
    }

    fn touchSlot(self: *ExpertCache, slot_idx: u32) void {
        const tick = self.nextTick();
        const slot = &self.slots[slot_idx];
        slot.lfu_score = @min(slot.lfu_score +| self.lfu_increment, MAX_LFU_SCORE);
        slot.last_access_tick = tick;
    }

    fn bumpSessionFreq(self: *ExpertCache, rec_idx: usize) void {
        self.bumpSessionFreqBy(rec_idx, 1);
    }

    fn requiredIoBlobs(cold: ColdExpertTriple) usize {
        return if (cold.contiguousLayout() != null) 1 else BLOBS_PER_EXPERT;
    }

    /// O(1) metadata-only promotion (`0` `memcpy` of `16 KiB` pages!) from
    /// `.probation` into `.lfu_working_set` whenever an expert reaches `>= 2`
    /// session hits with free per-class working-set capacity, or exceeds the
    /// coldest working-set resident's session frequency in the same size class.
    fn maybePromoteSlot(self: *ExpertCache, slot_idx: u32, rec_idx: usize) void {
        const c = self.pool.classOfSlot(slot_idx);
        const cap = self.class_ws_cap[c];
        if (cap == 0) return;
        const slot = &self.slots[slot_idx];
        if (slot.tier == .lfu_working_set) return;
        const freq = self.records[rec_idx].session_freq;
        if (freq < 2) return;

        if (self.class_ws_count[c] < cap) {
            slot.tier = .lfu_working_set;
            self.class_ws_count[c] += 1;
            self.working_set_count += 1;
            self.stats.session_promotions += 1;
            return;
        }

        // Working-set of class `c` is full: find lowest-frequency unpinned `.ready`
        // working-set member within class `c`.
        const c_start = self.pool.class_slot_starts[c];
        const c_end = self.pool.class_slot_starts[c + 1];
        var min_idx: ?u32 = null;
        var min_freq: u32 = std.math.maxInt(u32);
        var min_lfu: u32 = std.math.maxInt(u32);
        var min_tick: u64 = std.math.maxInt(u64);
        var ci: u32 = c_start;
        while (ci < c_end) : (ci += 1) {
            const cand = self.slots[ci];
            if (cand.state != .ready or cand.tier != .lfu_working_set or cand.pin_count > 0) continue;
            const c_rec = @as(usize, cand.key.layer) * @as(usize, self.num_experts) + @as(usize, cand.key.expert);
            const c_freq = self.records[c_rec].session_freq;
            if (min_idx == null or
                c_freq < min_freq or
                (c_freq == min_freq and cand.lfu_score < min_lfu) or
                (c_freq == min_freq and cand.lfu_score == min_lfu and cand.last_access_tick < min_tick))
            {
                min_idx = ci;
                min_freq = c_freq;
                min_lfu = cand.lfu_score;
                min_tick = cand.last_access_tick;
            }
        }
        if (min_idx) |demote_idx| {
            if (freq > min_freq or (freq == min_freq and slot.lfu_score > min_lfu)) {
                self.slots[demote_idx].tier = .probation;
                slot.tier = .lfu_working_set;
                self.stats.session_promotions += 1;
            }
        }
    }

    fn pinSlot(self: *ExpertCache, slot_idx: u32) void {
        const slot = &self.slots[slot_idx];
        if (slot.pin_count == 0) {
            std.debug.assert(self.pinned_slot_count < self.pinned_slots.len);
            self.pinned_slots[self.pinned_slot_count] = slot_idx;
            self.pinned_slot_count += 1;
        }
        slot.pin_count += 1;
    }

    fn unpinSlot(self: *ExpertCache, slot_idx: u32) void {
        const slot = &self.slots[slot_idx];
        if (slot.pin_count == 0) return;
        slot.pin_count -= 1;
        if (slot.pin_count == 0) {
            for (0..self.pinned_slot_count) |i| {
                if (self.pinned_slots[i] == slot_idx) {
                    self.pinned_slot_count -= 1;
                    self.pinned_slots[i] = self.pinned_slots[self.pinned_slot_count];
                    break;
                }
            }
        }
    }

    fn findEmptyOrProbationInClass(self: *const ExpertCache, c: u8) ?u32 {
        const c_start = self.pool.class_slot_starts[c];
        const c_end = self.pool.class_slot_starts[c + 1];

        var i: u32 = c_start;
        while (i < c_end) : (i += 1) {
            const slot = self.slots[i];
            if (slot.state == .empty or (slot.state == .failed and slot.pin_count == 0)) return i;
        }

        if (self.class_ws_cap[c] > 0) {
            var prob_best: ?u32 = null;
            var prob_tick: u64 = std.math.maxInt(u64);
            var prob_score: u32 = std.math.maxInt(u32);
            i = c_start;
            while (i < c_end) : (i += 1) {
                const slot = self.slots[i];
                if (slot.state != .ready or slot.pin_count > 0 or slot.tier != .probation) continue;
                if (prob_best == null or
                    slot.last_access_tick < prob_tick or
                    (slot.last_access_tick == prob_tick and slot.lfu_score < prob_score))
                {
                    prob_best = i;
                    prob_tick = slot.last_access_tick;
                    prob_score = slot.lfu_score;
                }
            }
            return prob_best;
        }

        var best: ?u32 = null;
        var best_score: u32 = std.math.maxInt(u32);
        var best_tick: u64 = std.math.maxInt(u64);
        i = c_start;
        while (i < c_end) : (i += 1) {
            const slot = self.slots[i];
            if (slot.state != .ready or slot.pin_count > 0) continue;
            if (best == null or
                slot.lfu_score < best_score or
                (slot.lfu_score == best_score and slot.last_access_tick < best_tick))
            {
                best = i;
                best_score = slot.lfu_score;
                best_tick = slot.last_access_tick;
            }
        }
        return best;
    }

    fn findWorkingSetVictimInClass(self: *const ExpertCache, c: u8) ?u32 {
        if (self.class_ws_cap[c] == 0) return null;
        const c_start = self.pool.class_slot_starts[c];
        const c_end = self.pool.class_slot_starts[c + 1];
        var ws_best: ?u32 = null;
        var ws_freq: u32 = std.math.maxInt(u32);
        var ws_score: u32 = std.math.maxInt(u32);
        var ws_tick: u64 = std.math.maxInt(u64);
        var i: u32 = c_start;
        while (i < c_end) : (i += 1) {
            const slot = self.slots[i];
            if (slot.state != .ready or slot.pin_count > 0) continue;
            const rec_idx = @as(usize, slot.key.layer) * @as(usize, self.num_experts) + @as(usize, slot.key.expert);
            const freq = self.records[rec_idx].session_freq;
            if (ws_best == null or
                freq < ws_freq or
                (freq == ws_freq and slot.lfu_score < ws_score) or
                (freq == ws_freq and slot.lfu_score == ws_score and slot.last_access_tick < ws_tick))
            {
                ws_best = i;
                ws_freq = freq;
                ws_score = slot.lfu_score;
                ws_tick = slot.last_access_tick;
            }
        }
        return ws_best;
    }

    fn selectEvictionVictimForBytes(self: *const ExpertCache, needed_bytes: usize) ?u32 {
        const c0 = self.pool.classForBytes(needed_bytes) orelse return null;

        // 1. Prefer empty / unpinned probation victim in `c0`, then spill upward across
        //    `c0 + 1 .. class_count - 1` so promoted working-set slots are protected.
        var c: u8 = c0;
        while (c < self.pool.class_count) : (c += 1) {
            if (self.findEmptyOrProbationInClass(c)) |v| return v;
        }

        // 2. Fallback: evict lowest session-frequency working-set slot starting from `c0`.
        c = c0;
        while (c < self.pool.class_count) : (c += 1) {
            if (self.findWorkingSetVictimInClass(c)) |v| return v;
        }
        return null;
    }

    /// Provably deadlock-free multi-class batch victim selection: picks an
    /// unpinned slot from the smallest class `c >= c0` that has any unpinned
    /// slot (preferring empty/probation over working-set within class `c`).
    /// Once the upfront per-class suffix pigeonhole check passes, choosing the
    /// smallest non-empty class `c >= c0` preserves the Hall/suffix-sum
    /// invariant for every remaining larger miss in the batch.
    fn selectBatchVictim(self: *const ExpertCache, needed_bytes: usize) ?u32 {
        const c0 = self.pool.classForBytes(needed_bytes) orelse return null;
        var c: u8 = c0;
        while (c < self.pool.class_count) : (c += 1) {
            if (self.findEmptyOrProbationInClass(c)) |v| return v;
            if (self.findWorkingSetVictimInClass(c)) |v| return v;
        }
        return null;
    }

    fn selectEvictionVictim(self: *const ExpertCache) ?u32 {
        return self.selectEvictionVictimForBytes(0);
    }

    fn evictIfReady(self: *ExpertCache, slot_idx: u32) void {
        const slot = &self.slots[slot_idx];
        std.debug.assert(slot.pin_count == 0);
        if (slot.state == .ready) {
            const old_idx = @as(usize, slot.key.layer) * @as(usize, self.num_experts) + @as(usize, slot.key.expert);
            if (self.records[old_idx].slot == slot_idx) {
                self.records[old_idx].slot = INVALID_SLOT;
            }
            const c = self.pool.classOfSlot(slot_idx);
            if (slot.tier == .lfu_working_set) {
                self.class_ws_count[c] -|= 1;
                self.working_set_count -|= 1;
            } else {
                self.stats.probation_evictions += 1;
            }
            self.stats.evictions += 1;
            if (slot.prefetched_unused) {
                self.stats.unused_prefetched_experts += 1;
            }
            slot.state = .empty;
            slot.tier = .probation;
            slot.prefetched_unused = false;
        } else if (slot.state == .failed) {
            const old_idx = @as(usize, slot.key.layer) * @as(usize, self.num_experts) + @as(usize, slot.key.expert);
            self.clearFailedUnpinnedSlot(slot_idx, old_idx);
        }
    }

    fn packTag(generation: u32, slot_idx: u32, blob_kind: u8) u64 {
        return (@as(u64, generation) << 32) | (@as(u64, slot_idx) << 8) | @as(u64, blob_kind);
    }

    fn finalizePartialSubmitRollback(
        self: *ExpertCache,
        slot_idx: u32,
        record_idx: usize,
        submitted: u8,
        pin_immediately: bool,
    ) void {
        const slot = &self.slots[slot_idx];
        if (submitted == 0) {
            if (pin_immediately) self.unpinSlot(slot_idx);
            self.records[record_idx].slot = INVALID_SLOT;
            slot.state = .empty;
            slot.pending_blobs = 0;
            slot.prefetched_unused = false;
        } else {
            slot.pending_blobs = submitted;
            slot.io_err_code = @backingInt(std.c.E.IO);
            self.waitSlotDoneBestEffort(slot_idx);
            if (pin_immediately) self.unpinSlot(slot_idx);
            if (self.records[record_idx].slot == slot_idx) {
                self.records[record_idx].slot = INVALID_SLOT;
            }
            if (slot.pending_blobs != 0 or slot.state == .inflight) {
                slot.state = .quarantined;
                slot.prefetched_unused = false;
            } else {
                slot.state = .empty;
                slot.pending_blobs = 0;
                slot.prefetched_unused = false;
                slot.io_err_code = 0;
                slot.io_short_read = false;
            }
        }
    }

    const SlotSubOffsets = struct {
        g: usize,
        u: usize,
        d: usize,
        contiguous: ?ContiguousLayout,
    };

    fn resolveSlotSubOffsets(self: *const ExpertCache, slot_idx: u32, cold: ColdExpertTriple) SlotSubOffsets {
        if (cold.contiguousLayout()) |cl| {
            if (cl.total_bytes <= self.pool.slotBytesFor(slot_idx)) {
                return .{
                    .g = @intCast(cl.gate_sub_off),
                    .u = @intCast(cl.up_sub_off),
                    .d = @intCast(cl.down_sub_off),
                    .contiguous = cl,
                };
            }
        }
        if (!self.pool.is_multi_class) {
            return .{
                .g = self.pool.spec.gateSubOffset(),
                .u = self.pool.spec.upSubOffset(),
                .d = self.pool.spec.downSubOffset(),
                .contiguous = null,
            };
        }
        const gate_len: usize = @intCast(cold.gate.len);
        const up_len: usize = @intCast(cold.up.len);
        return .{
            .g = 0,
            .u = gate_len,
            .d = gate_len + up_len,
            .contiguous = null,
        };
    }

    fn startSlotLoad(
        self: *ExpertCache,
        slot_idx: u32,
        key: ExpertKey,
        record_idx: usize,
        cold: ColdExpertTriple,
        from_prefetch: bool,
        pin_immediately: bool,
    ) CacheError!void {
        const slot = &self.slots[slot_idx];
        std.debug.assert(slot.state == .empty and slot.pin_count == 0);

        const sub = self.resolveSlotSubOffsets(slot_idx, cold);
        const slot_slice = self.pool.slotSliceFor(slot_idx);

        slot.generation +%= 1;
        if (slot.generation == 0) slot.generation = 1;
        const gen = slot.generation;

        slot.state = .inflight;
        slot.tier = .probation;
        slot.key = key;
        slot.pending_blobs = if (sub.contiguous != null) 1 else BLOBS_PER_EXPERT;
        slot.io_err_code = 0;
        slot.io_short_read = false;
        slot.prefetched_unused = from_prefetch;
        slot.lfu_score = if (from_prefetch) self.lfu_increment else 0;
        slot.last_access_tick = self.access_tick;

        if (pin_immediately) {
            self.pinSlot(slot_idx);
        }
        self.records[record_idx].slot = slot_idx;

        if (sub.contiguous) |cl| {
            const req: aio.ReadRequest = .{
                .fd = cl.fd,
                .offset = cl.file_offset,
                .dst = @alignCast(slot_slice[0..cl.total_bytes]),
                .user_data = packTag(gen, slot_idx, 0),
            };
            self.reader.submit(req) catch |err| {
                self.finalizePartialSubmitRollback(slot_idx, record_idx, 0, pin_immediately);
                return err;
            };
            return;
        }

        const gate_len: usize = @intCast(cold.gate.len);
        const up_len: usize = @intCast(cold.up.len);
        const down_len: usize = @intCast(cold.down.len);

        const reqs = [BLOBS_PER_EXPERT]aio.ReadRequest{
            .{
                .fd = cold.fd,
                .offset = cold.gate.offset,
                .dst = @alignCast(slot_slice[sub.g .. sub.g + gate_len]),
                .user_data = packTag(gen, slot_idx, 0),
            },
            .{
                .fd = cold.fd,
                .offset = cold.up.offset,
                .dst = @alignCast(slot_slice[sub.u .. sub.u + up_len]),
                .user_data = packTag(gen, slot_idx, 1),
            },
            .{
                .fd = cold.fd,
                .offset = cold.down.offset,
                .dst = @alignCast(slot_slice[sub.d .. sub.d + down_len]),
                .user_data = packTag(gen, slot_idx, 2),
            },
        };

        var submitted: u8 = 0;
        for (reqs) |req| {
            self.reader.submit(req) catch |err| {
                self.finalizePartialSubmitRollback(slot_idx, record_idx, submitted, pin_immediately);
                return err;
            };
            submitted += 1;
        }
    }

    fn handleCompletion(self: *ExpertCache, comp: aio.Completion) void {
        const gen: u32 = @intCast(comp.user_data >> 32);
        const slot_idx: u32 = @intCast((comp.user_data >> 8) & 0xFF_FFFF);
        if (slot_idx >= self.slots.len) return;

        const slot = &self.slots[slot_idx];
        if (slot.generation != gen or slot.pending_blobs == 0) return;
        if (slot.state == .quarantined) {
            self.stats.bytes_read += comp.bytes_read;
            slot.pending_blobs -= 1;
            return;
        }
        if (slot.state != .inflight) return;

        self.stats.bytes_read += comp.bytes_read;
        if (comp.err_code != 0 and slot.io_err_code == 0) {
            slot.io_err_code = comp.err_code;
        }
        if (comp.short_read) {
            slot.io_short_read = true;
        }

        slot.pending_blobs -= 1;
        if (slot.pending_blobs == 0) {
            if (slot.io_err_code == 0 and !slot.io_short_read) {
                slot.state = .ready;
            } else {
                self.stats.io_errors += 1;
                if (slot.pin_count == 0) {
                    const rec_idx = @as(usize, slot.key.layer) * @as(usize, self.num_experts) + @as(usize, slot.key.expert);
                    if (self.records[rec_idx].slot == slot_idx) {
                        self.records[rec_idx].slot = INVALID_SLOT;
                    }
                    slot.state = .empty;
                    slot.prefetched_unused = false;
                } else {
                    slot.state = .failed;
                }
            }
        }
    }

    fn waitSlotDone(self: *ExpertCache, slot_idx: u32) CacheError!void {
        const deadline_ns = monotonicNowNs() +| (self.io_timeout_ms *| std.time.ns_per_ms);
        while (self.slots[slot_idx].state == .inflight) {
            const now = monotonicNowNs();
            if (now >= deadline_ns) return error.Timeout;
            const rem_ms = @max(@as(u64, 1), (deadline_ns - now) / std.time.ns_per_ms);
            _ = try self.waitCompletions(rem_ms);
        }
    }

    fn waitSlotDoneBestEffort(self: *ExpertCache, slot_idx: u32) void {
        while (self.slots[slot_idx].state == .inflight) {
            const n = self.waitCompletions(self.io_timeout_ms) catch break;
            if (n == 0) break;
        }
    }

    fn drainInflightBestEffort(self: *ExpertCache) void {
        while (self.reader.inflightCount() > 0) {
            const n = self.waitCompletions(self.io_timeout_ms) catch break;
            if (n == 0) break;
        }
    }

    fn mapSlotFailure(slot: *const SlotMeta) CacheError {
        if (slot.io_err_code != 0) {
            if (slot.io_err_code == @backingInt(std.c.E.CANCELED)) return error.Canceled;
            return error.ReadFailed;
        }
        if (slot.io_short_read) return error.ShortRead;
        return error.ReadFailed;
    }

    fn clearFailedPinnedSlot(self: *ExpertCache, slot_idx: u32, record_idx: usize) void {
        self.unpinSlot(slot_idx);
        if (self.records[record_idx].slot == slot_idx) {
            self.records[record_idx].slot = INVALID_SLOT;
        }
        const slot = &self.slots[slot_idx];
        slot.state = .empty;
        slot.prefetched_unused = false;
        slot.io_err_code = 0;
        slot.io_short_read = false;
    }

    fn clearFailedUnpinnedSlot(self: *ExpertCache, slot_idx: u32, record_idx: usize) void {
        if (self.records[record_idx].slot == slot_idx) {
            self.records[record_idx].slot = INVALID_SLOT;
        }
        const slot = &self.slots[slot_idx];
        slot.state = .empty;
        slot.prefetched_unused = false;
        slot.io_err_code = 0;
        slot.io_short_read = false;
    }

    fn buildColdPinnedSlot(
        self: *const ExpertCache,
        key: ExpertKey,
        slot_idx: u32,
        cold: ColdExpertTriple,
    ) PinnedSlot {
        const sub = self.resolveSlotSubOffsets(slot_idx, cold);
        const base = self.pool.slotArenaOffset(slot_idx);
        const slot_buf = self.pool.slotSliceFor(slot_idx);
        const gate_len: usize = @intCast(cold.gate.len);
        const up_len: usize = @intCast(cold.up.len);
        const down_len: usize = @intCast(cold.down.len);
        const g_off = base + @as(u64, sub.g);
        const u_off = base + @as(u64, sub.u);
        const d_off = base + @as(u64, sub.d);
        return .{
            .key = key,
            .slot_index = slot_idx,
            .weights = .{
                .gate_qweight_offset = g_off,
                .gate_sb_offset = if (cold.gate_params_offset == 0) 0 else g_off + cold.gate_params_offset,
                .up_qweight_offset = u_off,
                .up_sb_offset = if (cold.up_params_offset == 0) 0 else u_off + cold.up_params_offset,
                .down_qweight_offset = d_off,
                .down_sb_offset = if (cold.down_params_offset == 0) 0 else d_off + cold.down_params_offset,
            },
            .metal_buffer = self.pool.metal_buffer,
            .gate_bytes = @alignCast(slot_buf[sub.g .. sub.g + gate_len]),
            .up_bytes = @alignCast(slot_buf[sub.u .. sub.u + up_len]),
            .down_bytes = @alignCast(slot_buf[sub.d .. sub.d + down_len]),
            .is_hot = false,
        };
    }
};

fn monotonicNowNs() u64 {
    return vmstat.nowNs() catch 0;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

fn testBudget(bytes: usize) budget_mod.Budget {
    return budget_mod.Budget.compute(.{
        .memory_bytes = @max(bytes * 4, 64 * page.APPLE_PAGE_SIZE),
        .user_wire_limit = bytes * 2,
        .global_user_wire_limit = bytes * 2,
        .gpu_working_set_bytes = bytes * 2,
        .configured_cap = null,
        .headroom_bytes = page.APPLE_PAGE_SIZE,
    });
}

fn expertFillByte(layer: u16, expert_idx: u16, blob_kind: u8, page_in_blob: usize) u8 {
    const h: u32 = (@as(u32, layer) *% 73) ^ (@as(u32, expert_idx) *% 19) ^
        (@as(u32, blob_kind) *% 41) ^ (@as(u32, @truncate(page_in_blob)) *% 11) ^ 0x3D;
    return @truncate(h);
}

const SyntheticColdPack = struct {
    path_buf: [std.fs.max_path_bytes]u8,
    path_len: usize,
    file: aio.DirectFile,
    num_layers: u16,
    num_experts: u16,
    blob_bytes: usize,

    fn create(tag: []const u8, num_layers: u16, num_experts: u16, blob_bytes: usize) !SyntheticColdPack {
        var pack: SyntheticColdPack = .{
            .path_buf = undefined,
            .path_len = 0,
            .file = .{ .fd = -1, .size = 0 },
            .num_layers = num_layers,
            .num_experts = num_experts,
            .blob_bytes = blob_bytes,
        };
        const pid = std.c.getpid();
        const stamp = monotonicNowNs();
        const path_z = try paths.tmpPathFmtZ(
            &pack.path_buf,
            "aminfer_cache_test_{s}_{d}_{d}.bin",
            .{ tag, pid, stamp },
        );
        pack.path_len = path_z.len;

        const fd = std.c.open(
            path_z.ptr,
            .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true },
            @as(std.c.mode_t, 0o600),
        );
        if (fd < 0) return error.OpenFailed;
        errdefer _ = std.c.unlink(path_z.ptr);
        {
            defer _ = std.c.close(fd);
            try aio.enableNoCache(fd);

            const expert_bytes = blob_bytes * 3;
            const scratch = try page.WiredRegion.init(expert_bytes);
            defer scratch.deinit();

            var offset: u64 = 0;
            for (0..num_layers) |l| {
                for (0..num_experts) |e| {
                    for (0..3) |b| {
                        const dst = scratch.bytes[b * blob_bytes .. (b + 1) * blob_bytes];
                        const pages = blob_bytes / page.APPLE_PAGE_SIZE;
                        for (0..pages) |p| {
                            const val = expertFillByte(@intCast(l), @intCast(e), @intCast(b), p);
                            @memset(dst[p * page.APPLE_PAGE_SIZE .. (p + 1) * page.APPLE_PAGE_SIZE], val);
                        }
                    }
                    var done: usize = 0;
                    while (done < scratch.bytes.len) {
                        const rc = std.c.pwrite(fd, scratch.bytes.ptr + done, scratch.bytes.len - done, @intCast(offset + done));
                        if (rc < 0) {
                            if (std.c.errno(rc) == .INTR) continue;
                            return error.ReadFailed;
                        }
                        done += @intCast(rc);
                    }
                    offset += expert_bytes;
                }
            }
            if (std.c.fsync(fd) != 0) return error.ReadFailed;
        }

        pack.file = try aio.DirectFile.openReadOnly(path_z);
        return pack;
    }

    fn deinit(self: *SyntheticColdPack) void {
        self.file.close();
        const path_z: [:0]const u8 = self.path_buf[0..self.path_len :0];
        _ = std.c.unlink(path_z.ptr);
    }

    fn tripleFor(self: *const SyntheticColdPack, layer: u16, expert_idx: u16) !ColdExpertTriple {
        const flat = @as(u64, layer) * @as(u64, self.num_experts) + @as(u64, expert_idx);
        const base = flat * @as(u64, self.blob_bytes) * 3;
        return .{
            .fd = self.file.fd,
            .gate = try expert.NvmeExpert.init(0, base, self.blob_bytes),
            .up = try expert.NvmeExpert.init(0, base + self.blob_bytes, self.blob_bytes),
            .down = try expert.NvmeExpert.init(0, base + 2 * self.blob_bytes, self.blob_bytes),
            .gate_params_offset = 1024,
            .up_params_offset = 1024,
            .down_params_offset = 1024,
        };
    }

    fn expectSlotMatches(self: *const SyntheticColdPack, pinned: PinnedSlot) !void {
        const slices = [3][]const u8{ pinned.gate_bytes, pinned.up_bytes, pinned.down_bytes };
        const pages = self.blob_bytes / page.APPLE_PAGE_SIZE;
        for (slices, 0..) |sl, b| {
            try std.testing.expectEqual(self.blob_bytes, sl.len);
            for (0..pages) |p| {
                const expected = expertFillByte(pinned.key.layer, pinned.key.expert, @intCast(b), p);
                const page_sl = sl[p * page.APPLE_PAGE_SIZE .. (p + 1) * page.APPLE_PAGE_SIZE];
                try std.testing.expectEqual(expected, page_sl[0]);
                try std.testing.expectEqual(expected, page_sl[page_sl.len / 2]);
                try std.testing.expectEqual(expected, page_sl[page_sl.len - 1]);
            }
        }
    }
};

test "ExpertSlotPool carves 16 KiB-aligned slots from WiredArena with deterministic ExpertWeights offsets" {
    const gate_bytes = 2 * page.APPLE_PAGE_SIZE;
    const up_bytes = 2 * page.APPLE_PAGE_SIZE;
    const down_bytes = 3 * page.APPLE_PAGE_SIZE;
    const spec: PoolSpec = .{
        .num_slots = 4,
        .gate_blob_bytes = gate_bytes,
        .up_blob_bytes = up_bytes,
        .down_blob_bytes = down_bytes,
    };

    const prefix_bytes = page.APPLE_PAGE_SIZE;
    const total = prefix_bytes + try spec.totalBytes();
    var arena = try arena_mod.WiredArena.init(total, testBudget(total));
    defer arena.deinit();

    // Carve one leading page first to verify non-zero `arena_base_offset` math.
    _ = try arena.allocPages(prefix_bytes);

    var device = try metal.Device.open();
    defer device.close();
    const shared_buf = try metal.Buffer.wrap(device, arena.bytes());
    defer shared_buf.close();

    var pool = try ExpertSlotPool.initFromArena(&arena, shared_buf, spec);
    defer pool.deinit();

    try std.testing.expectEqual(@as(u64, prefix_bytes), pool.arena_base_offset);
    try std.testing.expectEqual(@as(usize, 7 * page.APPLE_PAGE_SIZE), pool.slot_bytes);

    const w2 = pool.slotExpertWeights(2, 512, 1024, 2048);
    const base2: u64 = prefix_bytes + 2 * 7 * page.APPLE_PAGE_SIZE;
    try std.testing.expectEqual(base2, w2.gate_qweight_offset);
    try std.testing.expectEqual(base2 + 512, w2.gate_sb_offset);
    try std.testing.expectEqual(base2 + gate_bytes, w2.up_qweight_offset);
    try std.testing.expectEqual(base2 + gate_bytes + 1024, w2.up_sb_offset);
    try std.testing.expectEqual(base2 + gate_bytes + up_bytes, w2.down_qweight_offset);
    try std.testing.expectEqual(base2 + gate_bytes + up_bytes + 2048, w2.down_sb_offset);

    // Float experts (`params_offset == 0`) keep `*_sb_offset == 0`.
    const wf = pool.slotExpertWeights(1, 0, 0, 0);
    try std.testing.expectEqual(@as(u64, 0), wf.gate_sb_offset);
    try std.testing.expectEqual(@as(u64, 0), wf.up_sb_offset);
    try std.testing.expectEqual(@as(u64, 0), wf.down_sb_offset);

    const wired = try pool.wiredSources(0);
    try std.testing.expectEqual(gate_bytes, wired[0].bytes.len);
    try std.testing.expectEqual(up_bytes, wired[1].bytes.len);
    try std.testing.expectEqual(down_bytes, wired[2].bytes.len);
}

test "ExpertCache resolves hot experts with zero slot overhead and rejects thunderbolt_peer" {
    const gpa = std.testing.allocator;
    const blob_bytes = page.APPLE_PAGE_SIZE;
    const spec: PoolSpec = .{
        .num_slots = 1,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    const total = try spec.totalBytes();
    var pool = try ExpertSlotPool.initOwned(testBudget(total), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{ .backend = .kqueue_aio, .max_inflight = 8 });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{ .num_layers = 1, .num_experts = 4 });
    defer cache.deinit(gpa);

    const hot_region = try page.WiredRegion.init(3 * page.APPLE_PAGE_SIZE);
    defer hot_region.deinit();
    @memset(hot_region.bytes, 0x7E);

    try cache.registerHot(0, 0, .{
        .gate = try expert.WiredExpert.init(hot_region.bytes[0..page.APPLE_PAGE_SIZE]),
        .up = try expert.WiredExpert.init(hot_region.bytes[page.APPLE_PAGE_SIZE .. 2 * page.APPLE_PAGE_SIZE]),
        .down = try expert.WiredExpert.init(hot_region.bytes[2 * page.APPLE_PAGE_SIZE .. 3 * page.APPLE_PAGE_SIZE]),
        .weights = .{
            .gate_qweight_offset = 0,
            .gate_sb_offset = 64,
            .up_qweight_offset = page.APPLE_PAGE_SIZE,
            .up_sb_offset = page.APPLE_PAGE_SIZE + 64,
            .down_qweight_offset = 2 * page.APPLE_PAGE_SIZE,
            .down_sb_offset = 2 * page.APPLE_PAGE_SIZE + 64,
        },
    });
    try cache.registerPeer(0, 1, .{ .peer = 1, .remote_offset = 0, .len = page.APPLE_PAGE_SIZE });

    try std.testing.expectEqual(PrefetchOutcome.already_hot, try cache.prefetch(0, 0));
    const pinned = try cache.acquirePinned(0, 0);
    try std.testing.expect(pinned.is_hot);
    try std.testing.expectEqual(@as(?u32, null), pinned.slot_index);
    try std.testing.expectEqual(@as(u8, 0x7E), pinned.gate_bytes[0]);
    try std.testing.expectEqual(@as(usize, 0), cache.pinnedCount());
    try std.testing.expectEqual(@as(u64, 1), cache.telemetry().hot_hits);

    try std.testing.expectError(error.TransportUnavailable, cache.prefetch(0, 1));
    try std.testing.expectError(error.TransportUnavailable, cache.acquirePinned(0, 1));
}

test "ExpertCache pin-safety prevents mid-pass eviction and returns NoEvictableSlot when full" {
    const gpa = std.testing.allocator;
    const blob_bytes = 2 * page.APPLE_PAGE_SIZE;
    var pack = try SyntheticColdPack.create("pinsafe", 1, 4, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 2,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{ .backend = .kqueue_aio, .max_inflight = 16 });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{ .num_layers = 1, .num_experts = 4 });
    defer cache.deinit(gpa);

    for (0..4) |e| {
        try cache.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }

    // Pin 2 cold experts filling the 2-slot pool completely.
    const p0 = try cache.acquirePinned(0, 0);
    const p1 = try cache.acquirePinned(0, 1);
    try pack.expectSlotMatches(p0);
    try pack.expectSlotMatches(p1);
    try std.testing.expectEqual(@as(usize, 2), cache.pinnedCount());

    // Re-acquiring an already pinned expert succeeds without consuming another slot.
    const p0_again = try cache.acquirePinned(0, 0);
    try std.testing.expectEqual(p0.slot_index, p0_again.slot_index);
    try std.testing.expectEqual(@as(usize, 2), cache.pinnedCount());

    // Under pressure: neither `prefetch` nor `acquirePinned` may evict pinned slots.
    try std.testing.expectError(error.NoEvictableSlot, cache.prefetch(0, 2));
    try std.testing.expectError(error.NoEvictableSlot, cache.acquirePinned(0, 2));
    try std.testing.expectEqual(@as(u64, 0), cache.telemetry().evictions);
    try std.testing.expect(cache.isResident(0, 0));
    try std.testing.expect(cache.isResident(0, 1));
    try std.testing.expect(!cache.isResident(0, 2));

    // Releasing verification-pass pins restores evictability immediately.
    cache.releasePins();
    try std.testing.expectEqual(@as(usize, 0), cache.pinnedCount());

    const p2 = try cache.acquirePinned(0, 2);
    try pack.expectSlotMatches(p2);
    try std.testing.expectEqual(@as(u64, 1), cache.telemetry().evictions);
    cache.releasePins();
}

test "ExpertCache LFU with periodic recency decay evicts in exact expected order" {
    const gpa = std.testing.allocator;
    const blob_bytes = page.APPLE_PAGE_SIZE;
    var pack = try SyntheticColdPack.create("lfudecay", 1, 4, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 2,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 16,
        .worker_count = 2,
    });
    defer reader.deinit(gpa);

    // Disable automatic decay for Part A (pure LFU check).
    var cache = try ExpertCache.init(gpa, &pool, &reader, .{
        .num_layers = 1,
        .num_experts = 4,
        .decay_interval = 0,
    });
    defer cache.deinit(gpa);

    for (0..4) |e| {
        try cache.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }

    // Part A: E0 gets 5 hits, then E1 gets 1 more recent hit. Loading E2 must evict E1 (lower LFU).
    for (0..5) |_| {
        _ = try cache.acquirePinned(0, 0);
        cache.releasePins();
    }
    _ = try cache.acquirePinned(0, 1);
    cache.releasePins();

    const p2 = try cache.acquirePinned(0, 2);
    try pack.expectSlotMatches(p2);
    cache.releasePins();

    try std.testing.expect(cache.isResident(0, 0));
    try std.testing.expect(!cache.isResident(0, 1));
    try std.testing.expect(cache.isResident(0, 2));

    // Part B: Recency decay — enable periodic halving every 2 accesses. E0 goes
    // cold while E2 gets fresh hits across several halvings, aging E0 below E2.
    cache.decay_interval = 2;
    for (0..8) |_| {
        _ = try cache.acquirePinned(0, 2);
        cache.releasePins();
    }

    // Now E3 must evict the stale E0 (decayed score) and keep recently-hot E2!
    const p3 = try cache.acquirePinned(0, 3);
    try pack.expectSlotMatches(p3);
    cache.releasePins();

    try std.testing.expect(!cache.isResident(0, 0));
    try std.testing.expect(cache.isResident(0, 2));
    try std.testing.expect(cache.isResident(0, 3));
}

test "ExpertCache deduplicates in-flight prefetches and tracks unused prefetched evictions" {
    const gpa = std.testing.allocator;
    const blob_bytes = 32 * page.APPLE_PAGE_SIZE; // 512 KiB per blob, 1.5 MiB per expert
    var pack = try SyntheticColdPack.create("dedup", 1, 6, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 4,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 32,
        .worker_count = 1,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{ .num_layers = 1, .num_experts = 6 });
    defer cache.deinit(gpa);

    for (0..6) |e| {
        try cache.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }

    // Queue 4 cold experts back-to-back on a single worker so E3 is deterministically
    // queued in-flight behind E0..E2; re-prefetching E3 must coalesce without duplicate I/O.
    for (0..4) |e| {
        try std.testing.expectEqual(PrefetchOutcome.submitted, try cache.prefetch(0, @intCast(e)));
    }
    const dup = try cache.prefetch(0, 3);
    try std.testing.expectEqual(PrefetchOutcome.coalesced_inflight, dup);
    try std.testing.expectEqual(@as(u64, 4), cache.telemetry().prefetch_submitted);
    try std.testing.expectEqual(@as(u64, 1), cache.telemetry().prefetch_coalesced);

    // Acquiring E3 waits only for its in-flight read and records a prefetch hit (0 sync misses).
    const p3 = try cache.acquirePinned(0, 3);
    try pack.expectSlotMatches(p3);
    try std.testing.expectEqual(@as(u64, 1), cache.telemetry().prefetch_hits);
    try std.testing.expectEqual(@as(u64, 0), cache.telemetry().sync_misses);
    cache.releasePins();

    try cache.drainInflight();
    // E0, E1, E2 were prefetched and never acquired yet -> 3 currently unused.
    try std.testing.expectEqual(@as(u64, 3), cache.countCurrentlyUnusedPrefetched());

    // Boost E3 so one of {E0, E1, E2} is evicted when E4 loads -> unused_prefetched_experts == 1.
    _ = try cache.acquirePinned(0, 3);
    cache.releasePins();

    const p4 = try cache.acquirePinned(0, 4);
    try pack.expectSlotMatches(p4);
    cache.releasePins();

    try std.testing.expectEqual(@as(u64, 1), cache.telemetry().unused_prefetched_experts);
    try std.testing.expectEqual(@as(u64, 2), cache.countCurrentlyUnusedPrefetched());

    // Verify layerColdMask matches exact current residency.
    var cold_mask: [6]bool = undefined;
    try cache.layerColdMask(0, &cold_mask);
    try std.testing.expect(!cold_mask[3]); // resident
    try std.testing.expect(!cold_mask[4]); // resident
    try std.testing.expect(cold_mask[5]); // cold non-resident
}

test "ExpertCache recovers cleanly from ShortRead without leaking pins or slots" {
    const gpa = std.testing.allocator;
    const blob_bytes = page.APPLE_PAGE_SIZE;
    var pack = try SyntheticColdPack.create("shortread", 1, 1, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 1,
        .gate_blob_bytes = 2 * blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{ .backend = .kqueue_aio, .max_inflight = 8 });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{ .num_layers = 1, .num_experts = 2 });
    defer cache.deinit(gpa);

    // Register a valid expert 0 and an out-of-EOF expert 1 (offset past file end).
    try cache.registerCold(0, 0, try pack.tripleFor(0, 0));
    try cache.registerCold(0, 1, .{
        .fd = pack.file.fd,
        .gate = try expert.NvmeExpert.init(0, pack.file.size, 2 * blob_bytes),
        .up = try expert.NvmeExpert.init(0, 0, blob_bytes),
        .down = try expert.NvmeExpert.init(0, blob_bytes, blob_bytes),
    });

    // Sync miss on out-of-EOF expert must fail with ShortRead and leave 0 pins leaked.
    try std.testing.expectError(error.ShortRead, cache.acquirePinned(0, 1));
    try std.testing.expectEqual(@as(usize, 0), cache.pinnedCount());
    try std.testing.expectEqual(@as(usize, 0), cache.residentColdCount());
    try std.testing.expectEqual(@as(u64, 1), cache.telemetry().io_errors);

    // The single slot remains usable for valid expert 0 afterwards.
    const p0 = try cache.acquirePinned(0, 0);
    try pack.expectSlotMatches(p0);
    try std.testing.expectEqual(@as(usize, 1), cache.pinnedCount());
    cache.releasePins();
}

test "ExpertCache async prefetch delivers zero-miss hits on both kqueue_aio and ecore_pread" {
    const gpa = std.testing.allocator;
    const blob_bytes = 4 * page.APPLE_PAGE_SIZE; // 64 KiB per blob, 192 KiB per expert
    var pack = try SyntheticColdPack.create("zeromiss", 2, 4, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 8,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };

    for ([_]aio.IoBackend{ .kqueue_aio, .ecore_pread }) |backend| {
        var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
        defer pool.deinit();

        var reader = try aio.AsyncExpertReader.init(gpa, .{
            .backend = backend,
            .max_inflight = 32,
            .worker_count = 2,
        });
        defer reader.deinit(gpa);

        var cache = try ExpertCache.init(gpa, &pool, &reader, .{ .num_layers = 2, .num_experts = 4 });
        defer cache.deinit(gpa);

        for (0..2) |l| {
            for (0..4) |e| {
                try cache.registerCold(@intCast(l), @intCast(e), try pack.tripleFor(@intCast(l), @intCast(e)));
            }
        }

        // Prefetch all 8 experts ahead of verification pass.
        for (0..2) |l| {
            for (0..4) |e| {
                try std.testing.expectEqual(PrefetchOutcome.submitted, try cache.prefetch(@intCast(l), @intCast(e)));
            }
        }
        try cache.drainInflight();

        // Acquire all 8 experts in one verification pass: 100% prefetch hits, 0 sync misses.
        for (0..2) |l| {
            for (0..4) |e| {
                const pinned = try cache.acquirePinned(@intCast(l), @intCast(e));
                try pack.expectSlotMatches(pinned);
            }
        }
        const stats = cache.telemetry();
        try std.testing.expectEqual(@as(u64, 8), stats.prefetch_hits);
        try std.testing.expectEqual(@as(u64, 0), stats.sync_misses);
        try std.testing.expectEqual(@as(u64, 0), stats.cache_hits);
        try std.testing.expectEqual(@as(u64, 8 * 3 * blob_bytes), stats.bytes_read);
        try std.testing.expectEqual(@as(f64, 1.0), stats.prefetchHitRate());
        try std.testing.expectEqual(@as(f64, 1.0), stats.coldHitRate());

        // Second pass over the same resident experts records pure `cache_hits`.
        cache.releasePins();
        for (0..2) |l| {
            for (0..4) |e| {
                const pinned = try cache.acquirePinned(@intCast(l), @intCast(e));
                try pack.expectSlotMatches(pinned);
            }
        }
        cache.releasePins();
        try std.testing.expectEqual(@as(u64, 8), cache.telemetry().cache_hits);
        try std.testing.expectEqual(@as(u64, 0), cache.telemetry().sync_misses);
    }
}

test "C27 two-tier session LFU promotion resists scan thrashing with 0 memcpy and 100% lossless payloads" {
    const gpa = std.testing.allocator;
    const blob_bytes = 2 * page.APPLE_PAGE_SIZE; // 32 KiB per blob, 96 KiB per expert
    const num_experts: u16 = 54; // 6 hot working-set experts + 48 strictly one-shot tail experts
    const num_slots: u32 = 12;

    var pack = try SyntheticColdPack.create("c27_tier", 1, num_experts, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = num_slots,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };

    const runWorkload = struct {
        fn run(
            alloc: std.mem.Allocator,
            sp: PoolSpec,
            pk: *const SyntheticColdPack,
            ws_ratio_pct: u8,
            min_prob: u32,
            check_promotion_invariants: bool,
        ) !Telemetry {
            var pool = try ExpertSlotPool.initOwned(testBudget(try sp.totalBytes()), null, sp);
            defer pool.deinit();

            var reader = try aio.AsyncExpertReader.init(alloc, .{
                .backend = .ecore_pread,
                .max_inflight = 16,
                .worker_count = 2,
            });
            defer reader.deinit(alloc);

            var cache = try ExpertCache.init(alloc, &pool, &reader, .{
                .num_layers = 1,
                .num_experts = num_experts,
                // Short decay interval exercises scan-decay inversion: single-tier LFU halves hot scores
                // during a 12-expert scan and evicts them, whereas C27's Session LFU Working-Set Tier
                // absorbs all one-shot scans strictly in the Streaming Probation Tier!
                .decay_interval = 16,
                .working_set_ratio_pct = ws_ratio_pct,
                .min_probation_slots = min_prob,
            });
            defer cache.deinit(alloc);

            for (0..num_experts) |e| {
                try cache.registerCold(0, @intCast(e), try pk.tripleFor(0, @intCast(e)));
            }

            // Warm up 6 Zipf hot working-set cold experts (`0..5`) twice so they
            // promote from `.probation` -> `.lfu_working_set` in-place (0 memcpy).
            var initial_slots: [6]u32 = undefined;
            for (0..6) |e| {
                const p1 = try cache.acquirePinned(0, @intCast(e));
                try pk.expectSlotMatches(p1);
                initial_slots[e] = p1.slot_index.?;
                if (check_promotion_invariants) {
                    try std.testing.expectEqual(@as(?SlotTier, .probation), cache.slotTier(0, @intCast(e)));
                }
            }
            cache.releasePins();

            for (0..6) |e| {
                const p2 = try cache.acquirePinned(0, @intCast(e));
                try pk.expectSlotMatches(p2);
                if (check_promotion_invariants) {
                    // O(1) metadata-only promotion: physical 16 KiB slot index NEVER changes (`0` memcpy!).
                    try std.testing.expectEqual(initial_slots[e], p2.slot_index.?);
                    try std.testing.expectEqual(@as(?SlotTier, .lfu_working_set), cache.slotTier(0, @intCast(e)));
                }
            }
            cache.releasePins();
            if (check_promotion_invariants) {
                try std.testing.expectEqual(@as(u32, 6), cache.workingSetCount());
            }

            // Interleave 4 bursts of one-shot cold tail scans (`6..31`) with repeated
            // accesses to the 6 working-set experts (`0..5`).
            var tail_cursor: u16 = 6;
            for (0..4) |_| {
                // Burst of 12 one-shot tail experts (exceeds probation cap and full pool size!).
                for (0..12) |_| {
                    const te = tail_cursor;
                    tail_cursor = if (tail_cursor + 1 >= num_experts) 6 else tail_cursor + 1;
                    const pt = try cache.acquirePinned(0, te);
                    try pk.expectSlotMatches(pt);
                    cache.releasePins();
                }

                // Re-access all 6 working-set experts: under C27 two-tier promotion,
                // all 6 remain resident in `.lfu_working_set` with 0 NVMe re-reads!
                const misses_before = cache.telemetry().sync_misses;
                for (0..6) |e| {
                    const ph = try cache.acquirePinned(0, @intCast(e));
                    try pk.expectSlotMatches(ph);
                    if (check_promotion_invariants) {
                        try std.testing.expectEqual(initial_slots[e], ph.slot_index.?);
                        try std.testing.expectEqual(@as(?SlotTier, .lfu_working_set), cache.slotTier(0, @intCast(e)));
                    }
                }
                cache.releasePins();
                if (check_promotion_invariants) {
                    try std.testing.expectEqual(misses_before, cache.telemetry().sync_misses);
                }
            }

            return cache.telemetry();
        }
    }.run;

    const c27_stats = try runWorkload(gpa, spec, &pack, 65, 4, true);
    const plain_stats = try runWorkload(gpa, spec, &pack, 0, 0, false);

    try std.testing.expect(c27_stats.session_promotions >= 6);
    try std.testing.expect(c27_stats.promoted_hits >= 24);
    try std.testing.expect(c27_stats.probation_evictions > 0);
    // C27 two-tier promotion achieves markedly higher hit rate and fewer NVMe misses than single-tier!
    try std.testing.expect(c27_stats.sync_misses < plain_stats.sync_misses);
    try std.testing.expect(c27_stats.coldHitRate() > plain_stats.coldHitRate() + 0.15);
}

test "C27 filterColdTailWorkspace lossless default 0.0 and opt-in skipping preserves hot, resident, top-1, and weight scale" {
    const gpa = std.testing.allocator;
    const blob_bytes = page.APPLE_PAGE_SIZE;
    var pack = try SyntheticColdPack.create("c27_skip", 1, 8, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 4,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 8,
        .worker_count = 1,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{ .num_layers = 1, .num_experts = 8 });
    defer cache.deinit(gpa);

    const hot_region = try page.WiredRegion.init(3 * page.APPLE_PAGE_SIZE);
    defer hot_region.deinit();
    const hot_triple: HotExpertTriple = .{
        .gate = try expert.WiredExpert.init(hot_region.bytes[0..page.APPLE_PAGE_SIZE]),
        .up = try expert.WiredExpert.init(hot_region.bytes[page.APPLE_PAGE_SIZE .. 2 * page.APPLE_PAGE_SIZE]),
        .down = try expert.WiredExpert.init(hot_region.bytes[2 * page.APPLE_PAGE_SIZE .. 3 * page.APPLE_PAGE_SIZE]),
        .weights = .{
            .gate_qweight_offset = 0,
            .gate_sb_offset = 0,
            .up_qweight_offset = page.APPLE_PAGE_SIZE,
            .up_sb_offset = 0,
            .down_qweight_offset = 2 * page.APPLE_PAGE_SIZE,
            .down_sb_offset = 0,
        },
    };
    // Experts 0, 1: wired hot. Experts 2..7: cold NVMe, with expert 2 pre-resident in wired cache!
    try cache.registerHot(0, 0, hot_triple);
    try cache.registerHot(0, 1, hot_triple);
    for (2..8) |e| {
        try cache.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }
    _ = try cache.acquirePinned(0, 2);
    cache.releasePins();
    try std.testing.expectEqual(ResidencyState.cached_ready, cache.residencyState(0, 2));
    try std.testing.expectEqual(ResidencyState.cold_nvme, cache.residencyState(0, 4));

    const ws_spec: moe.WorkspaceSpec = .{
        .max_tokens = 3,
        .num_experts = 8,
        .top_k = 4,
        .hidden_size = 16,
        .intermediate_size = 16,
    };
    const ws_bytes = try page.alignUp(try moe.MoeWorkspace.requiredBytes(ws_spec));
    var ws_arena = try arena_mod.WiredArena.init(ws_bytes, testBudget(ws_bytes));
    defer ws_arena.deinit();
    var ws = try moe.MoeWorkspace.init(&ws_arena, ws_spec);

    // Fill `down_out` with canary `99.0` to verify skipped slots get explicitly zeroed!
    @memset(ws.down_out, 99.0);
    // Token 0: e0(hot,0.02), e2(cached,0.03), e3(cold,1.45), e4(cold,0.05) -> orig_sum=1.55
    // Token 1: all 4 uncached cold with weights [0.25, 0.26, 0.24, 0.25] -> top-1 guard keeps k=1 (e4)!
    // Token 2: e0(hot,1.25), e2(cached,1.25), e1(hot,0.0), e7(cold,0.0) -> orig_sum=2.50, skips e7!
    const init_e = [_]u32{
        0, 2, 3, 4,
        3, 4, 5, 6,
        0, 2, 1, 7,
    };
    const init_w = [_]f32{
        0.02, 0.03, 1.45, 0.05,
        0.25, 0.26, 0.24, 0.25,
        1.25, 1.25, 0.00, 0.00,
    };
    @memcpy(ws.scratch_topk_experts[0..12], &init_e);
    @memcpy(ws.scratch_topk_weights[0..12], &init_w);

    // 1. Default `min_weight = 0.0` is strictly lossless (`0` skipped).
    const skipped0 = cache.filterColdTailWorkspace(0, &ws, 3, 4, 16, true, 0.0, null);
    try std.testing.expectEqual(@as(u64, 0), skipped0);
    try std.testing.expectEqual(@as(u64, 0), cache.telemetry().cold_skipped_min_weight);

    // 2. Opt-in `min_weight = 0.30`: skips tok0:k3(e4), tok1:k0,k2,k3(e3,e5,e6), tok2:k3(e7) = 5 skipped!
    const skipped = cache.filterColdTailWorkspace(0, &ws, 3, 4, 16, true, 0.30, null);
    try std.testing.expectEqual(@as(u64, 5), skipped);
    try std.testing.expectEqual(@as(u64, 5), cache.telemetry().cold_skipped_min_weight);

    // Token 0 kept e0(hot), e2(cached_ready), e3(cold above threshold); skipped e4. Sum preserved == 1.55!
    try std.testing.expect(ws.scratch_topk_weights[0] > 0.0);
    try std.testing.expect(ws.scratch_topk_weights[1] > 0.0);
    try std.testing.expect(ws.scratch_topk_weights[2] > 0.0);
    try std.testing.expectEqual(@as(f32, 0.0), ws.scratch_topk_weights[3]);
    try std.testing.expectApproxEqAbs(
        @as(f32, 1.55),
        ws.scratch_topk_weights[0] + ws.scratch_topk_weights[1] + ws.scratch_topk_weights[2],
        1e-5,
    );

    // Token 1 top-1 guard kept ONLY k=1 (e4), renormalized to orig_sum = 1.0!
    try std.testing.expectEqual(@as(f32, 0.0), ws.scratch_topk_weights[4]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ws.scratch_topk_weights[5], 1e-5);
    try std.testing.expectEqual(@as(f32, 0.0), ws.scratch_topk_weights[6]);
    try std.testing.expectEqual(@as(f32, 0.0), ws.scratch_topk_weights[7]);

    // Token 2 kept e0, e2, e1 (all hot/cached), skipped e7; scale 2.50 preserved!
    try std.testing.expectEqual(@as(f32, 0.0), ws.scratch_topk_weights[11]);
    try std.testing.expectApproxEqAbs(
        @as(f32, 2.50),
        ws.scratch_topk_weights[8] + ws.scratch_topk_weights[9] + ws.scratch_topk_weights[10],
        1e-5,
    );

    // Verify skipped `down_out` rows were zeroed and kept rows remain untouched!
    const skipped_flat = [_]usize{ 3, 4, 6, 7, 11 };
    for (skipped_flat) |sf| {
        for (ws.down_out[sf * 16 .. (sf + 1) * 16]) |v| {
            try std.testing.expectEqual(@as(f32, 0.0), v);
        }
    }
    try std.testing.expectEqual(@as(f32, 99.0), ws.down_out[0]);
    try std.testing.expectEqual(@as(f32, 99.0), ws.down_out[5 * 16]);

    // Verify rebuilt CSR has exactly `12 - 5 = 7` active assignments and excludes e5, e6, e7!
    const num_u = ws.schedule_header.num_unique_experts;
    try std.testing.expectEqual(@as(u32, 7), ws.expert_token_offsets[num_u]);
    for (ws.unique_experts[0..num_u]) |ue| {
        try std.testing.expect(ue != 5 and ue != 6 and ue != 7);
    }
}

test "F15.2 ExpertCache quarantines slot when partial submit fails and undrained blobs remain" {
    const gpa = std.testing.allocator;
    const blob_bytes = page.APPLE_PAGE_SIZE;
    var pack = try SyntheticColdPack.create("f15_quarantine", 1, 2, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 1,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    // Use max_inflight = 4 (>= BLOBS_PER_EXPERT = 3) and occupy 2 slots with unreaped
    // reads so submitting 3 sub-blobs fails on blob 2 with QueueFull!
    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 4,
        .worker_count = 1,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{
        .num_layers = 1,
        .num_experts = 2,
        .io_timeout_ms = 5_000,
    });
    defer cache.deinit(gpa);

    // Register a non-contiguous cold0 (with gaps) so 3-blob fallback hits partial
    // submit failure on blob 2 when only 2 of 4 I/O slots remain available.
    const cold0_base = try pack.tripleFor(0, 0);
    const cold1 = try pack.tripleFor(0, 1);
    const cold0: ColdExpertTriple = .{
        .fd = cold0_base.fd,
        .gate = cold0_base.gate,
        .up = cold0_base.down,
        .down = cold1.down,
    };
    try cache.registerCold(0, 0, cold0);
    try cache.registerCold(0, 1, cold1);

    var scratch = try page.WiredRegion.init(blob_bytes);
    defer scratch.deinit();
    for (0..2) |k| {
        try reader.submit(.{
            .fd = cold0.fd,
            .offset = cold0.gate.offset,
            .dst = scratch.bytes,
            .user_data = ExpertCache.packTag(0, 0, @intCast(k)),
        });
    }

    // 1. Real partial submit failure when drain succeeds: slot returns cleanly to `.empty`.
    try std.testing.expectError(error.QueueFull, cache.startSlotLoad(0, .{ .layer = 0, .expert = 0 }, 0, cold0, false, true));
    try std.testing.expectEqual(@as(usize, 0), cache.quarantinedSlotCount());
    try std.testing.expectEqual(SlotState.empty, cache.slots[0].state);

    // 2. Partial submit rollback when `pending_blobs` cannot drain (`reader` holds 1 unreaped op
    //    whose generation doesn't match): slot transitions to `.quarantined` and is NEVER reusable!
    try reader.submit(.{
        .fd = cold0.fd,
        .offset = cold0.gate.offset,
        .dst = scratch.bytes,
        .user_data = ExpertCache.packTag(2, 0, 0),
    });
    // Temporarily force zero timeout + inflight state to verify quarantine on undrained rollback.
    cache.slots[0].state = .inflight;
    cache.slots[0].generation = 99;
    cache.slots[0].pin_count = 1;
    cache.pinned_slots[0] = 0;
    cache.pinned_slot_count = 1;
    cache.records[0].slot = 0;
    cache.io_timeout_ms = 0;
    cache.finalizePartialSubmitRollback(0, 0, 1, true);
    cache.io_timeout_ms = 5_000;
    try std.testing.expectEqual(SlotState.quarantined, cache.slots[0].state);
    try std.testing.expectEqual(@as(usize, 1), cache.quarantinedSlotCount());
    try std.testing.expectEqual(INVALID_SLOT, cache.records[0].slot);
    try std.testing.expectEqual(ResidencyState.cold_nvme, cache.residencyState(0, 0));
    try std.testing.expect(cache.selectEvictionVictim() == null);
    try std.testing.expectError(error.NoEvictableSlot, cache.acquirePinned(0, 1));

    // Even if a late completion for the quarantined generation arrives, slot stays `.quarantined`!
    cache.handleCompletion(.{
        .user_data = ExpertCache.packTag(99, 0, 0),
        .bytes_read = blob_bytes,
        .err_code = 0,
        .short_read = false,
    });
    try std.testing.expectEqual(@as(u8, 0), cache.slots[0].pending_blobs);
    try std.testing.expectEqual(SlotState.quarantined, cache.slots[0].state);
    try std.testing.expect(cache.selectEvictionVictim() == null);
}

test "P1.1 single-extent [down|gate|up] direct read binds exact Q3 sub-offsets inside Q4 slot with 1 I/O slot" {
    const gpa = std.testing.allocator;
    const ps = page.APPLE_PAGE_SIZE;
    // File stores 2 contiguous Q3 triples in alphabetical [down | gate | up] order:
    // down = 2 pages, gate = 1 page, up = 1 page (total Q3 = 4 pages) inside Q4 slots (7 pages)!
    const down_len: usize = 2 * ps;
    const gate_len: usize = 1 * ps;
    const up_len: usize = 1 * ps;
    const q3_total: usize = down_len + gate_len + up_len;

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pid = std.c.getpid();
    const stamp = monotonicNowNs();
    const path_z = try paths.tmpPathFmtZ(&path_buf, "aminfer_p11_dgu_{d}_{d}.bin", .{ pid, stamp });
    defer _ = std.c.unlink(path_z.ptr);

    {
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        try aio.enableNoCache(fd);

        const region = try page.WiredRegion.init(2 * q3_total);
        defer region.deinit();
        for (0..2) |e| {
            const base = e * q3_total;
            @memset(region.bytes[base .. base + down_len], @intCast(0x20 + e)); // down
            @memset(region.bytes[base + down_len .. base + down_len + gate_len], @intCast(0x40 + e)); // gate
            @memset(region.bytes[base + down_len + gate_len .. base + q3_total], @intCast(0x60 + e)); // up
        }
        var off: usize = 0;
        while (off < region.bytes.len) {
            const rc = std.c.pwrite(fd, region.bytes.ptr + off, region.bytes.len - off, @intCast(off));
            if (rc <= 0) return error.ReadFailed;
            off += @intCast(rc);
        }
    }

    var dfile = try aio.DirectFile.openReadOnly(path_z);
    defer dfile.close();

    // Q4 slot pool: gate=2p, up=2p, down=3p (7p total per slot) so Q3 (4p) sits inside Q4 slot!
    const q4_spec: PoolSpec = .{
        .num_slots = 2,
        .gate_blob_bytes = 2 * ps,
        .up_blob_bytes = 2 * ps,
        .down_blob_bytes = 3 * ps,
    };
    const prefix_bytes = ps;
    const total_arena = prefix_bytes + try q4_spec.totalBytes();
    var arena = try arena_mod.WiredArena.init(total_arena, testBudget(total_arena));
    defer arena.deinit();
    _ = try arena.allocPages(prefix_bytes);

    var pool = try ExpertSlotPool.initFromArena(&arena, null, q4_spec);
    defer pool.deinit();

    // max_inflight = 3: occupy 2 slots so only 1 I/O slot remains; single-extent prefetch must succeed!
    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 3,
        .worker_count = 1,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{ .num_layers = 1, .num_experts = 2 });
    defer cache.deinit(gpa);

    const e0_triple: ColdExpertTriple = .{
        .fd = dfile.fd,
        .down = try expert.NvmeExpert.init(0, 0, down_len),
        .gate = try expert.NvmeExpert.init(0, down_len, gate_len),
        .up = try expert.NvmeExpert.init(0, down_len + gate_len, up_len),
        .gate_params_offset = 512,
        .up_params_offset = 768,
        .down_params_offset = 1024,
    };
    const cl0 = e0_triple.contiguousLayout().?;
    try std.testing.expectEqual(@as(u64, 0), cl0.file_offset);
    try std.testing.expectEqual(q3_total, cl0.total_bytes);
    try std.testing.expectEqual(@as(u64, 0), cl0.down_sub_off);
    try std.testing.expectEqual(@as(u64, down_len), cl0.gate_sub_off);
    try std.testing.expectEqual(@as(u64, down_len + gate_len), cl0.up_sub_off);

    // Non-contiguous e1 (gap between down and gate) falls back cleanly to 3-blob path.
    const e1_noncontig: ColdExpertTriple = .{
        .fd = dfile.fd,
        .down = try expert.NvmeExpert.init(0, q3_total, down_len),
        .gate = try expert.NvmeExpert.init(0, q3_total + down_len + gate_len, gate_len),
        .up = try expert.NvmeExpert.init(0, 0, up_len),
    };
    try std.testing.expect(e1_noncontig.contiguousLayout() == null);

    try cache.registerCold(0, 0, e0_triple);
    try cache.registerCold(0, 1, e1_noncontig);

    // Leave strictly 1 available I/O slot in `reader`: contiguous prefetch succeeds, non-contiguous returns QueueFull!
    var scratch = try page.WiredRegion.init(ps);
    defer scratch.deinit();
    try reader.submit(.{ .fd = dfile.fd, .offset = 0, .dst = scratch.bytes, .user_data = ExpertCache.packTag(0, 0, 0) });
    try reader.submit(.{ .fd = dfile.fd, .offset = ps, .dst = scratch.bytes, .user_data = ExpertCache.packTag(0, 0, 1) });
    try std.testing.expectEqual(@as(usize, 1), reader.availableSlots());
    try std.testing.expectError(error.QueueFull, cache.prefetch(0, 1));
    try std.testing.expectEqual(PrefetchOutcome.submitted, try cache.prefetch(0, 0));

    const pin0 = try cache.acquirePinned(0, 0);
    defer cache.releasePins();

    try std.testing.expectEqual(@as(u8, 0x20), pin0.down_bytes[0]);
    try std.testing.expectEqual(@as(u8, 0x40), pin0.gate_bytes[0]);
    try std.testing.expectEqual(@as(u8, 0x60), pin0.up_bytes[0]);

    const slot0_base = pool.slotArenaOffset(pin0.slot_index.?);
    try std.testing.expectEqual(slot0_base + down_len, pin0.weights.gate_qweight_offset);
    try std.testing.expectEqual(slot0_base + down_len + 512, pin0.weights.gate_sb_offset);
    try std.testing.expectEqual(slot0_base + down_len + gate_len, pin0.weights.up_qweight_offset);
    try std.testing.expectEqual(slot0_base + down_len + gate_len + 768, pin0.weights.up_sb_offset);
    try std.testing.expectEqual(slot0_base, pin0.weights.down_qweight_offset);
    try std.testing.expectEqual(slot0_base + 1024, pin0.weights.down_sb_offset);
}

test "P2.1 upward-spillover 3-class ExpertSlotPool spills upward without NoEvictableSlot and never down-evicts" {
    const gpa = std.testing.allocator;
    const ps = page.APPLE_PAGE_SIZE;
    // 3 ascending classes: C0=3p (Q3), C1=6p (Q4), C2=9p (Q6), 1 slot each.
    const c0_blob = 1 * ps; // triple = 3p
    const c1_blob = 2 * ps; // triple = 6p
    const c2_blob = 3 * ps; // triple = 9p

    var pack_q3 = try SyntheticColdPack.create("p21_q3", 1, 4, c0_blob);
    defer pack_q3.deinit();
    var pack_q4 = try SyntheticColdPack.create("p21_q4", 1, 2, c1_blob);
    defer pack_q4.deinit();
    var pack_q6 = try SyntheticColdPack.create("p21_q6", 1, 2, c2_blob);
    defer pack_q6.deinit();

    const multi_spec: MultiClassPoolSpec = .{
        .class_count = 3,
        .classes = .{
            .{ .num_slots = 1, .slot_bytes = 3 * ps },
            .{ .num_slots = 1, .slot_bytes = 6 * ps },
            .{ .num_slots = 1, .slot_bytes = 9 * ps },
        },
    };
    var pool = try ExpertSlotPool.initMultiClassOwned(testBudget(try multi_spec.totalBytes()), null, multi_spec);
    defer pool.deinit();

    try std.testing.expectEqual(@as(u32, 3), pool.numSlots());
    try std.testing.expectEqual(@as(?u8, 0), pool.classForBytes(3 * ps));
    try std.testing.expectEqual(@as(?u8, 1), pool.classForBytes(4 * ps));
    try std.testing.expectEqual(@as(?u8, 2), pool.classForBytes(9 * ps));
    try std.testing.expectEqual(@as(?u8, null), pool.classForBytes(10 * ps));
    try std.testing.expectEqual(@as(usize, 3 * ps), pool.slotBytesFor(0));
    try std.testing.expectEqual(@as(usize, 6 * ps), pool.slotBytesFor(1));
    try std.testing.expectEqual(@as(usize, 9 * ps), pool.slotBytesFor(2));

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 16,
        .worker_count = 2,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{ .num_layers = 1, .num_experts = 6 });
    defer cache.deinit(gpa);

    // Register 3 Q3 experts (e0..e2), 1 Q4 expert (e3), 1 Q6 expert (e4).
    for (0..3) |e| {
        try cache.registerCold(0, @intCast(e), try pack_q3.tripleFor(0, @intCast(e)));
    }
    try cache.registerCold(0, 3, try pack_q4.tripleFor(0, 0));
    try cache.registerCold(0, 4, try pack_q6.tripleFor(0, 0));

    // Pin 3 Q3 experts simultaneously: C0 -> C1 -> C2 upward spillover succeeds without NoEvictableSlot!
    const p0 = try cache.acquirePinned(0, 0);
    const p1 = try cache.acquirePinned(0, 1);
    const p2 = try cache.acquirePinned(0, 2);
    try std.testing.expectEqual(@as(?u32, 0), p0.slot_index);
    try std.testing.expectEqual(@as(?u32, 1), p1.slot_index);
    try std.testing.expectEqual(@as(?u32, 2), p2.slot_index);
    try pack_q3.expectSlotMatches(p0);
    try pack_q3.expectSlotMatches(p1);
    try pack_q3.expectSlotMatches(p2);
    cache.releasePins();

    // Pin Q4 (e3 -> slot 1) and Q6 (e4 -> slot 2), leaving Q3 slot 0 UNPINNED!
    // Requesting a larger Q4 expert when C1 and C2 are pinned MUST return NoEvictableSlot
    // (never evicts smaller C0 slot 0!).
    const pq4 = try cache.acquirePinned(0, 3);
    const pq6 = try cache.acquirePinned(0, 4);
    try std.testing.expectEqual(@as(?u32, 1), pq4.slot_index);
    try std.testing.expectEqual(@as(?u32, 2), pq6.slot_index);
    try std.testing.expectEqual(@as(u32, 1), cache.countUnpinnedEligibleSlots(3 * ps));
    try std.testing.expectEqual(@as(u32, 0), cache.countUnpinnedEligibleSlots(6 * ps));

    // Register another Q4 expert e5 and verify NoEvictableSlot (C0 is unpinned but too small!).
    try cache.registerCold(0, 5, try pack_q4.tripleFor(0, 1));
    const evictions_before = cache.telemetry().evictions;
    try std.testing.expectError(error.NoEvictableSlot, cache.acquirePinned(0, 5));
    try std.testing.expectEqual(evictions_before, cache.telemetry().evictions);
    cache.releasePins();
}

test "P1.3 & P2.2 acquireLayerBatchPinned sorts LBAs, protects Pass 1 hits, and promotes by CSR multiplicity" {
    const gpa = std.testing.allocator;
    const blob_bytes = 2 * page.APPLE_PAGE_SIZE; // 6 pages per expert
    const num_experts: u16 = 8;
    var pack = try SyntheticColdPack.create("p13_batch", 1, num_experts, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 6,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 16,
        .worker_count = 2,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{
        .num_layers = 1,
        .num_experts = num_experts,
        .working_set_ratio_pct = 65,
        .min_probation_slots = 2,
    });
    defer cache.deinit(gpa);

    // Expert 0 is hot, experts 1..7 are cold.
    const hot_reg = try page.WiredRegion.init(3 * page.APPLE_PAGE_SIZE);
    defer hot_reg.deinit();
    const hot_weights: moe.ExpertWeights = .{
        .gate_qweight_offset = 0,
        .gate_sb_offset = 0,
        .up_qweight_offset = page.APPLE_PAGE_SIZE,
        .up_sb_offset = 0,
        .down_qweight_offset = 2 * page.APPLE_PAGE_SIZE,
        .down_sb_offset = 0,
    };
    try cache.registerHot(0, 0, .{
        .gate = try expert.WiredExpert.init(hot_reg.bytes[0..page.APPLE_PAGE_SIZE]),
        .up = try expert.WiredExpert.init(hot_reg.bytes[page.APPLE_PAGE_SIZE .. 2 * page.APPLE_PAGE_SIZE]),
        .down = try expert.WiredExpert.init(hot_reg.bytes[2 * page.APPLE_PAGE_SIZE .. 3 * page.APPLE_PAGE_SIZE]),
        .weights = hot_weights,
    });
    for (1..num_experts) |e| {
        try cache.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }

    // Fill all 6 slots with e1..e6, keeping e6 as oldest probation victim (e7 is uncached).
    for (1..7) |e| {
        _ = try cache.acquirePinned(0, @intCast(e));
        cache.releasePins();
    }

    // Acquire unsorted layer batch {e5 (ready), e7 (cold miss), e2 (ready), e0 (hot)}:
    // CSR counts: e5=1, e7=3 (>= 2 -> immediate working-set promotion!), e2=2, e0=1.
    // Pass 1 must pin e5 & e2 FIRST so Pass 2 for e7 cannot evict e5 or e2!
    const unique = [_]u32{ 5, 7, 2, 0 };
    const csr = [_]u32{ 0, 1, 4, 6, 7 };
    var out_w: [num_experts]moe.ExpertWeights = @splat(std.mem.zeroes(moe.ExpertWeights));

    try cache.acquireLayerBatchPinned(0, &unique, &csr, &out_w);
    defer cache.releasePins();

    try std.testing.expectEqual(@as(usize, 3), cache.pinnedCount()); // e5, e2, e7 pinned; e0 hot
    try std.testing.expectEqual(hot_weights, out_w[0]);
    try std.testing.expect(cache.isResident(0, 5));
    try std.testing.expect(cache.isResident(0, 2));
    try std.testing.expect(cache.isResident(0, 7));

    // Verify CSR multiplicity promoted e7 on its very first load (`count = 3 >= 2`)!
    try std.testing.expectEqual(@as(u32, 3), cache.sessionFreq(0, 7));
    try std.testing.expectEqual(@as(?SlotTier, .lfu_working_set), cache.slotTier(0, 7));

    // Verify out_weights for e7 matches its actual slot arena offset!
    const e7_slot = cache.records[7].slot;
    try std.testing.expectEqual(pool.slotArenaOffset(e7_slot), out_w[7].gate_qweight_offset);
    try std.testing.expectEqual(pool.slotArenaOffset(e7_slot) + blob_bytes, out_w[7].up_qweight_offset);
    try std.testing.expectEqual(pool.slotArenaOffset(e7_slot) + 2 * blob_bytes, out_w[7].down_qweight_offset);
    cache.releasePins();

    // Multi-miss reverse-LBA batch with throttled I/O queue (max_inflight = 3, 4 contiguous misses).
    var pool2 = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool2.deinit();
    var reader2 = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 3,
        .worker_count = 1,
    });
    defer reader2.deinit(gpa);
    var cache2 = try ExpertCache.init(gpa, &pool2, &reader2, .{
        .num_layers = 1,
        .num_experts = num_experts,
        .working_set_ratio_pct = 65,
        .min_probation_slots = 2,
    });
    defer cache2.deinit(gpa);
    for (1..num_experts) |e| {
        try cache2.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }
    try std.testing.expectEqual(@as(u32, 6), cache2.countUnpinnedEligibleSlots(3 * blob_bytes));

    // Prefetch e1 so Pass 1 exercises `.inflight`/`.ready`, while {7, 5, 3} are cold misses in reverse LBA order.
    _ = try cache2.prefetch(0, 1);
    const batch2 = [_]u32{ 7, 5, 3, 1 };
    const csr2 = [_]u32{ 0, 5, 7, 8, 9 }; // e7=5->clamped 4, e5=2, e3=1, e1=1
    var out_w2: [num_experts]moe.ExpertWeights = @splat(std.mem.zeroes(moe.ExpertWeights));
    try cache2.acquireLayerBatchPinned(0, &batch2, &csr2, &out_w2);
    defer cache2.releasePins();

    try std.testing.expectEqual(@as(usize, 4), cache2.pinnedCount());
    try std.testing.expectEqual(@as(u32, 2), cache2.countUnpinnedEligibleSlots(3 * blob_bytes));
    try std.testing.expectEqual(@as(u32, 4), cache2.sessionFreq(0, 7)); // clamped at 4!
    try std.testing.expectEqual(@as(u32, 2), cache2.sessionFreq(0, 5));
    try std.testing.expectEqual(@as(?SlotTier, .lfu_working_set), cache2.slotTier(0, 7));
    try std.testing.expectEqual(@as(?SlotTier, .lfu_working_set), cache2.slotTier(0, 5));
    for (batch2) |eid| {
        const s = cache2.records[eid].slot;
        try std.testing.expectEqual(pool2.slotArenaOffset(s), out_w2[eid].gate_qweight_offset);
    }
}

test "P2.1 acquireLayerBatchPinned evicts own-class working set before spilling into scarce larger class" {
    const gpa = std.testing.allocator;
    const ps = page.APPLE_PAGE_SIZE;
    // 3 ascending classes matching Qwen3.8 heterogeneous MoE geometry:
    // C0 = 1 slot (3p), C1 = 4 slots (6p, working_set cap = 3, probation = 1), C2 = 1 slot (9p).
    var pack_c0 = try SyntheticColdPack.create("p21_ws_c0", 1, 2, 1 * ps);
    defer pack_c0.deinit();
    var pack_c1 = try SyntheticColdPack.create("p21_ws_c1", 2, 8, 2 * ps);
    defer pack_c1.deinit();
    var pack_c2 = try SyntheticColdPack.create("p21_ws_c2", 1, 12, 3 * ps);
    defer pack_c2.deinit();

    const multi_spec: MultiClassPoolSpec = .{
        .class_count = 3,
        .classes = .{
            .{ .num_slots = 1, .slot_bytes = 3 * ps },
            .{ .num_slots = 4, .slot_bytes = 6 * ps },
            .{ .num_slots = 1, .slot_bytes = 9 * ps },
        },
    };
    var pool = try ExpertSlotPool.initMultiClassOwned(testBudget(try multi_spec.totalBytes()), null, multi_spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 16,
        .worker_count = 2,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{
        .num_layers = 2,
        .num_experts = 10,
        .working_set_ratio_pct = 95,
        .min_probation_slots = 1,
    });
    defer cache.deinit(gpa);

    // Layer 0: 4 C1 experts filling C1 (3 promoted into lfu_working_set, 1 in probation).
    for (0..4) |e| {
        try cache.registerCold(0, @intCast(e), try pack_c1.tripleFor(0, @intCast(e)));
    }
    // Layer 1: 2 C0 experts (e0..e1, lowest LBAs), 2 C1 misses (e2..e3), and 1 C2 miss (e4, highest LBA).
    // When e0 pins C0's sole slot and e1 spills upward while C1's probation slot is taken,
    // e1 MUST evict a C1 working-set slot rather than stealing C2's sole empty slot and
    // starving e4 with `error.NoEvictableSlot`.
    try cache.registerCold(1, 0, try pack_c0.tripleFor(0, 0));
    try cache.registerCold(1, 1, try pack_c0.tripleFor(0, 1));
    try cache.registerCold(1, 2, try pack_c1.tripleFor(1, 0));
    try cache.registerCold(1, 3, try pack_c1.tripleFor(1, 1));
    try cache.registerCold(1, 4, try pack_c2.tripleFor(0, 11));

    var out_w: [10]moe.ExpertWeights = @splat(std.mem.zeroes(moe.ExpertWeights));
    const l0_batch = [_]u32{ 0, 1, 2, 3 };
    const l0_csr = [_]u32{ 0, 3, 6, 9, 12 };
    try cache.acquireLayerBatchPinned(0, &l0_batch, &l0_csr, &out_w);
    cache.releasePins();
    var ws_promoted: u32 = 0;
    for (l0_batch) |eid| {
        if (cache.slotTier(0, @intCast(eid)) == .lfu_working_set) ws_promoted += 1;
    }
    try std.testing.expectEqual(@as(u32, 3), ws_promoted);

    const l1_batch = [_]u32{ 0, 1, 2, 3, 4 };
    const l1_csr = [_]u32{ 0, 1, 2, 3, 4, 5 };
    try cache.acquireLayerBatchPinned(1, &l1_batch, &l1_csr, &out_w);
    defer cache.releasePins();

    try std.testing.expectEqual(@as(usize, 5), cache.pinnedCount());
    const c2_slot = cache.records[1 * 10 + 4].slot;
    try std.testing.expectEqual(@as(u8, 2), pool.classOfSlot(c2_slot));
    for ([_]u32{ 2, 3 }) |eid| {
        const s = cache.records[1 * 10 + eid].slot;
        try std.testing.expectEqual(@as(u8, 1), pool.classOfSlot(s));
    }
}

test "M9.13 acquire_wall_ns multi-miss wall-clock bound, zero-wait layers, and unused_prefetched_resident" {
    const gpa = std.testing.allocator;
    const ps = page.APPLE_PAGE_SIZE;
    const blob_bytes = 2 * ps;
    const num_experts: u16 = 8;

    var pack = try SyntheticColdPack.create("m913_acquire_wall", 1, num_experts, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 8,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 16,
        .worker_count = 4,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{
        .num_layers = 1,
        .num_experts = num_experts,
        .working_set_ratio_pct = 0,
    });
    defer cache.deinit(gpa);

    for (0..num_experts) |e| {
        try cache.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }

    var out_w: [num_experts]moe.ExpertWeights = @splat(std.mem.zeroes(moe.ExpertWeights));
    // 1. Multi-miss concurrent batch (4 misses in parallel): single per-layer wall-clock wait
    //    must be positive and <= summed per-expert sync_miss_wait_ns + prefetch_wait_ns.
    const batch = [_]u32{ 0, 1, 2, 3 };
    const csr = [_]u32{ 0, 1, 2, 3, 4 };
    try cache.acquireLayerBatchPinned(0, &batch, &csr, &out_w);
    cache.releasePins();

    const t1 = cache.telemetry();
    try std.testing.expectEqual(@as(u64, 4), t1.sync_misses);
    try std.testing.expect(t1.acquire_wall_ns > 0);
    try std.testing.expect(t1.acquireWallUs() > 0.0);
    try std.testing.expect(t1.acquire_wall_ns <= t1.sync_miss_wait_ns + t1.prefetch_wait_ns);
    try std.testing.expectEqual(@as(u64, 0), t1.unused_prefetched_resident);

    // 2. Zero-wait layer re-acquiring cached-ready experts must add 0 to acquire_wall_ns.
    try cache.acquireLayerBatchPinned(0, &batch, &csr, &out_w);
    cache.releasePins();
    const t2 = cache.telemetry();
    try std.testing.expectEqual(@as(u64, 4), t2.cache_hits);
    try std.testing.expectEqual(t1.acquire_wall_ns, t2.acquire_wall_ns);

    // 3. resetTelemetry resets acquire_wall_ns to 0.
    cache.resetTelemetry();
    const t_reset = cache.telemetry();
    try std.testing.expectEqual(@as(u64, 0), t_reset.acquire_wall_ns);
    try std.testing.expectEqual(@as(f64, 0.0), t_reset.acquireWallUs());

    // 4. Prefetch 3 unused experts -> unused_prefetched_resident matches countCurrentlyUnusedPrefetched().
    _ = try cache.prefetch(0, 4);
    _ = try cache.prefetch(0, 5);
    _ = try cache.prefetch(0, 6);
    try cache.drainInflight();
    try std.testing.expectEqual(@as(u64, 3), cache.countCurrentlyUnusedPrefetched());
    try std.testing.expectEqual(@as(u64, 3), cache.telemetry().unused_prefetched_resident);

    // Consuming 1 prefetched expert drops unused_prefetched_resident from 3 -> 2 (and adds 0 wait since already ready).
    const hit_pref = [_]u32{4};
    try cache.acquireLayerBatchPinned(0, &hit_pref, null, &out_w);
    cache.releasePins();
    try std.testing.expectEqual(@as(u64, 2), cache.countCurrentlyUnusedPrefetched());
    try std.testing.expectEqual(@as(u64, 2), cache.telemetry().unused_prefetched_resident);
    try std.testing.expectEqual(@as(u64, 0), cache.telemetry().acquire_wall_ns);

    // 5. Single-acquire cold miss wait path also populates acquire_wall_ns.
    const single = try cache.acquirePinned(0, 7);
    cache.releasePin(single.slot_index.?);
    const t_single = cache.telemetry();
    try std.testing.expectEqual(@as(u64, 1), t_single.sync_misses);
    try std.testing.expect(t_single.acquire_wall_ns > 0);
    try std.testing.expectEqual(t_single.sync_miss_wait_ns, t_single.acquire_wall_ns);

    // 6. 1-miss batch + inflight-prefetch batch + eviction transitioning
    //    unused_prefetched_resident -> unused_prefetched_experts (zero double-count).
    var pack_small = try SyntheticColdPack.create("m913_1miss_inflight", 1, 6, blob_bytes);
    defer pack_small.deinit();
    const spec_small: PoolSpec = .{
        .num_slots = 3,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool_s = try ExpertSlotPool.initOwned(testBudget(try spec_small.totalBytes()), null, spec_small);
    defer pool_s.deinit();
    var reader_s = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 16,
        .worker_count = 2,
    });
    defer reader_s.deinit(gpa);
    var cache_s = try ExpertCache.init(gpa, &pool_s, &reader_s, .{
        .num_layers = 1,
        .num_experts = 6,
        .working_set_ratio_pct = 0,
    });
    defer cache_s.deinit(gpa);
    for (0..6) |e| try cache_s.registerCold(0, @intCast(e), try pack_small.tripleFor(0, @intCast(e)));

    var out_s: [6]moe.ExpertWeights = @splat(std.mem.zeroes(moe.ExpertWeights));
    // 6a. Exact 1-miss acquireLayerBatchPinned: acquire_wall_ns == sync_miss_wait_ns (exact, zero skew).
    try cache_s.acquireLayerBatchPinned(0, &[_]u32{0}, null, &out_s);
    cache_s.releasePins();
    const ts1 = cache_s.telemetry();
    try std.testing.expectEqual(@as(u64, 1), ts1.sync_misses);
    try std.testing.expect(ts1.acquire_wall_ns > 0);
    try std.testing.expectEqual(ts1.sync_miss_wait_ns, ts1.acquire_wall_ns);
    try std.testing.expect(ts1.acquire_wall_ns <= ts1.sync_miss_wait_ns + ts1.prefetch_wait_ns);

    // 6b. In-flight prefetch + concurrent miss batch: bound holds deterministically.
    cache_s.resetTelemetry();
    _ = try cache_s.prefetch(0, 1);
    try cache_s.acquireLayerBatchPinned(0, &[_]u32{ 1, 2 }, null, &out_s);
    cache_s.releasePins();
    const ts2 = cache_s.telemetry();
    try std.testing.expectEqual(@as(u64, 1), ts2.prefetch_hits);
    try std.testing.expectEqual(@as(u64, 1), ts2.sync_misses);
    try std.testing.expect(ts2.acquire_wall_ns > 0);
    try std.testing.expect(ts2.acquire_wall_ns <= ts2.sync_miss_wait_ns + ts2.prefetch_wait_ns);

    // 6c. Prefetch into all 3 slots, then force 1 eviction -> unused_prefetched_resident drops 3 -> 2
    //     while unused_prefetched_experts increments 0 -> 1.
    cache_s.resetTelemetry();
    _ = try cache_s.prefetch(0, 3);
    _ = try cache_s.prefetch(0, 4);
    _ = try cache_s.prefetch(0, 5);
    try cache_s.drainInflight();
    try std.testing.expectEqual(@as(u64, 3), cache_s.telemetry().unused_prefetched_resident);
    try std.testing.expectEqual(@as(u64, 0), cache_s.telemetry().unused_prefetched_experts);
    try cache_s.acquireLayerBatchPinned(0, &[_]u32{0}, null, &out_s);
    cache_s.releasePins();
    const ts3 = cache_s.telemetry();
    try std.testing.expectEqual(@as(u64, 2), ts3.unused_prefetched_resident);
    try std.testing.expectEqual(@as(u64, 1), ts3.unused_prefetched_experts);
}

test "M9.15 beginAcquireLayerBatch / finishAcquireLayerBatch fast path, mixed overlap split, and deferred queue-full submit" {
    const gpa = std.testing.allocator;
    const blob_bytes = 2 * page.APPLE_PAGE_SIZE;
    const num_experts: u16 = 10;

    var pack = try SyntheticColdPack.create("m915_split_batch", 1, num_experts, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 6,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 16,
        .worker_count = 2,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{
        .num_layers = 1,
        .num_experts = num_experts,
        .working_set_ratio_pct = 50,
    });
    defer cache.deinit(gpa);

    const hot_reg = try page.WiredRegion.init(3 * page.APPLE_PAGE_SIZE);
    defer hot_reg.deinit();
    const hot_weights: moe.ExpertWeights = .{
        .gate_qweight_offset = 16384,
        .gate_sb_offset = 16384 + 64,
        .up_qweight_offset = 32768,
        .up_sb_offset = 32768 + 64,
        .down_qweight_offset = 49152,
        .down_sb_offset = 49152 + 64,
    };
    try cache.registerHot(0, 0, .{
        .gate = try expert.WiredExpert.init(hot_reg.bytes[0..page.APPLE_PAGE_SIZE]),
        .up = try expert.WiredExpert.init(hot_reg.bytes[page.APPLE_PAGE_SIZE .. 2 * page.APPLE_PAGE_SIZE]),
        .down = try expert.WiredExpert.init(hot_reg.bytes[2 * page.APPLE_PAGE_SIZE .. 3 * page.APPLE_PAGE_SIZE]),
        .weights = hot_weights,
    });
    for (1..num_experts) |e| {
        try cache.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }

    // Warm e1 and e2 into `.ready` cold slots.
    var out_w: [num_experts]moe.ExpertWeights = @splat(std.mem.zeroes(moe.ExpertWeights));
    try cache.acquireLayerBatchPinned(0, &[_]u32{ 1, 2 }, &[_]u32{ 0, 1, 2 }, &out_w);
    cache.releasePins();
    cache.resetTelemetry();

    // 1. Fast path (!hasPending()): hot + ready hits only, 0 wait, 0 Pass-2 work.
    @memset(&out_w, std.mem.zeroes(moe.ExpertWeights));
    var fast_batch = try cache.beginAcquireLayerBatch(0, &[_]u32{ 0, 1, 2 }, &[_]u32{ 0, 1, 2, 3 }, &out_w);
    try std.testing.expect(!fast_batch.hasPending());
    try std.testing.expect(fast_batch.allSubmitted());
    try std.testing.expectEqual(@as(u32, 3), fast_batch.resident_count);
    try std.testing.expectEqual(@as(u32, 0), fast_batch.pending_count);
    try std.testing.expect(fast_batch.isResident(0));
    try std.testing.expect(fast_batch.isResident(1));
    try std.testing.expect(fast_batch.isResident(2));
    try std.testing.expect(!fast_batch.isResident(3));
    try std.testing.expectEqual(@as(usize, 2), cache.pinnedCount());
    try std.testing.expectEqual(hot_weights, out_w[0]);
    try std.testing.expectEqual(pool.slotArenaOffset(cache.records[1].slot), out_w[1].gate_qweight_offset);
    try std.testing.expectEqual(pool.slotArenaOffset(cache.records[2].slot), out_w[2].gate_qweight_offset);
    // Calling finishAcquireLayerBatch on a no-pending batch is a clean no-op.
    try cache.finishAcquireLayerBatch(&fast_batch, &out_w);
    try std.testing.expectEqual(@as(u64, 0), cache.telemetry().acquire_wall_ns);
    cache.releasePins();

    // 2. Mixed hot (e0) + ready (e1) + prefetched/inflight (e3) + misses (e5, e4):
    //    `beginAcquireLayerBatch` must populate `out_weights` for BOTH resident AND
    //    submitted/inflight pending experts before returning, and `finishAcquireLayerBatch`
    //    must leave `out_weights` untouched when `allSubmitted()` is true.
    cache.resetTelemetry();
    @memset(&out_w, std.mem.zeroes(moe.ExpertWeights));
    _ = try cache.prefetch(0, 3);
    var mixed = try cache.beginAcquireLayerBatch(0, &[_]u32{ 0, 1, 3, 5, 4 }, &[_]u32{ 0, 1, 2, 3, 6, 8 }, &out_w);
    try std.testing.expect(mixed.hasPending());
    try std.testing.expect(mixed.allSubmitted());
    try std.testing.expect(mixed.isResident(0));
    try std.testing.expect(mixed.isResident(1));
    try std.testing.expect(!mixed.isResident(4));
    try std.testing.expect(!mixed.isResident(5));
    try std.testing.expect(mixed.resident_count >= 2);
    try std.testing.expect(mixed.pending_count >= 2);
    try std.testing.expectEqual(@as(u32, 5), mixed.resident_count + mixed.pending_count);
    try std.testing.expectEqual(@as(usize, 4), cache.pinnedCount());

    // Verify `out_weights` is already fully populated before `finishAcquireLayerBatch`.
    try std.testing.expectEqual(hot_weights, out_w[0]);
    for ([_]u32{ 1, 3, 4, 5 }) |eid| {
        const s = cache.records[eid].slot;
        try std.testing.expect(s != INVALID_SLOT);
        try std.testing.expectEqual(pool.slotArenaOffset(s), out_w[eid].gate_qweight_offset);
    }
    const out_before_finish = out_w;

    try cache.finishAcquireLayerBatch(&mixed, &out_w);
    try std.testing.expectEqualSlices(moe.ExpertWeights, &out_before_finish, &out_w);
    try std.testing.expectEqual(@as(usize, 4), cache.pinnedCount());

    for ([_]u32{ 1, 3, 4, 5 }) |eid| {
        try std.testing.expect(cache.isResident(0, @intCast(eid)));
        const s = cache.records[eid].slot;
        const slice = pool.slotSliceFor(s);
        try std.testing.expectEqual(expertFillByte(0, @intCast(eid), 0, 0), slice[0]);
        try std.testing.expectEqual(expertFillByte(0, @intCast(eid), 1, 0), slice[blob_bytes]);
        try std.testing.expectEqual(expertFillByte(0, @intCast(eid), 2, 0), slice[2 * blob_bytes]);
    }
    const tm = cache.telemetry();
    try std.testing.expectEqual(@as(u64, 2), tm.sync_misses);
    try std.testing.expectEqual(@as(u64, 1), tm.prefetch_hits);
    try std.testing.expect(tm.acquire_wall_ns > 0);
    try std.testing.expect(tm.acquire_wall_ns <= tm.sync_miss_wait_ns + tm.prefetch_wait_ns);
    cache.releasePins();

    // 3. Queue-full deferred submission (!allSubmitted()): reader max_inflight=3 with
    //    4 contiguous misses leaves 1 miss deferred to `finishAcquireLayerBatch`.
    var reader_tight = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = BLOBS_PER_EXPERT,
        .worker_count = 1,
    });
    defer reader_tight.deinit(gpa);
    var pool_tight = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool_tight.deinit();
    var cache_tight = try ExpertCache.init(gpa, &pool_tight, &reader_tight, .{
        .num_layers = 1,
        .num_experts = 6,
        .working_set_ratio_pct = 0,
    });
    defer cache_tight.deinit(gpa);
    for (0..6) |e| {
        try cache_tight.registerCold(0, @intCast(e), try pack.tripleFor(0, @intCast(e)));
    }
    var out_t: [6]moe.ExpertWeights = @splat(std.mem.zeroes(moe.ExpertWeights));
    var tight_batch = try cache_tight.beginAcquireLayerBatch(0, &[_]u32{ 0, 1, 2, 3 }, null, &out_t);
    try std.testing.expect(tight_batch.hasPending());
    try std.testing.expect(!tight_batch.allSubmitted());
    try std.testing.expectEqual(@as(u32, 0), tight_batch.resident_count);
    try std.testing.expectEqual(@as(u32, 4), tight_batch.pending_count);
    try cache_tight.finishAcquireLayerBatch(&tight_batch, &out_t);
    try std.testing.expect(tight_batch.allSubmitted());
    try std.testing.expectEqual(@as(usize, 4), cache_tight.pinnedCount());
    for (0..4) |e| {
        const s = cache_tight.records[e].slot;
        try std.testing.expect(s != INVALID_SLOT);
        try std.testing.expectEqual(pool_tight.slotArenaOffset(s), out_t[e].gate_qweight_offset);
    }
    cache_tight.releasePins();
}

test "M9.15 finishAcquireLayerBatch error preserves Stage-1 resident pins until explicit release" {
    const gpa = std.testing.allocator;
    const blob_bytes = page.APPLE_PAGE_SIZE;

    var pack = try SyntheticColdPack.create("m915_err_pins", 1, 4, blob_bytes);
    defer pack.deinit();

    const spec: PoolSpec = .{
        .num_slots = 4,
        .gate_blob_bytes = blob_bytes,
        .up_blob_bytes = blob_bytes,
        .down_blob_bytes = blob_bytes,
    };
    var pool = try ExpertSlotPool.initOwned(testBudget(try spec.totalBytes()), null, spec);
    defer pool.deinit();

    var reader = try aio.AsyncExpertReader.init(gpa, .{
        .backend = .ecore_pread,
        .max_inflight = 16,
        .worker_count = 2,
    });
    defer reader.deinit(gpa);

    var cache = try ExpertCache.init(gpa, &pool, &reader, .{
        .num_layers = 1,
        .num_experts = 4,
        .working_set_ratio_pct = 0,
    });
    defer cache.deinit(gpa);

    const hot_reg = try page.WiredRegion.init(3 * page.APPLE_PAGE_SIZE);
    defer hot_reg.deinit();
    const hot_weights: moe.ExpertWeights = .{
        .gate_qweight_offset = 16384,
        .gate_sb_offset = 16448,
        .up_qweight_offset = 32768,
        .up_sb_offset = 32832,
        .down_qweight_offset = 49152,
        .down_sb_offset = 49216,
    };
    try cache.registerHot(0, 0, .{
        .gate = try expert.WiredExpert.init(hot_reg.bytes[0..page.APPLE_PAGE_SIZE]),
        .up = try expert.WiredExpert.init(hot_reg.bytes[page.APPLE_PAGE_SIZE .. 2 * page.APPLE_PAGE_SIZE]),
        .down = try expert.WiredExpert.init(hot_reg.bytes[2 * page.APPLE_PAGE_SIZE .. 3 * page.APPLE_PAGE_SIZE]),
        .weights = hot_weights,
    });
    try cache.registerCold(0, 1, try pack.tripleFor(0, 1));

    // Point e2's down blob past EOF so async read fails deterministically with `error.ShortRead`.
    var bad_triple = try pack.tripleFor(0, 2);
    bad_triple.down.offset = 128 * page.APPLE_PAGE_SIZE;
    try cache.registerCold(0, 2, bad_triple);
    try cache.registerCold(0, 3, try pack.tripleFor(0, 3));

    // Pre-warm e1 so it is a `.ready` Stage-1 resident cold slot.
    var out_w: [4]moe.ExpertWeights = @splat(std.mem.zeroes(moe.ExpertWeights));
    try cache.acquireLayerBatchPinned(0, &[_]u32{1}, null, &out_w);
    cache.releasePins();
    const s_e1 = cache.records[1].slot;
    try std.testing.expect(s_e1 != INVALID_SLOT);

    // 1. Two-stage split: `finishAcquireLayerBatch` fails on e2 (`ShortRead`) and MUST
    //    keep Stage-1 resident e1 pinned while clearing only the failed Stage-2 slot e2.
    var batch = try cache.beginAcquireLayerBatch(0, &[_]u32{ 0, 1, 2 }, null, &out_w);
    try std.testing.expectEqual(@as(u32, 2), batch.resident_count);
    try std.testing.expectEqual(@as(u32, 1), batch.pending_count);
    try std.testing.expect(batch.hasPending());
    try std.testing.expect(batch.allSubmitted());
    try std.testing.expectEqual(@as(usize, 2), cache.pinnedCount());
    const s_e2 = cache.records[2].slot;
    try std.testing.expect(s_e2 != INVALID_SLOT and s_e2 != s_e1);

    try std.testing.expectError(error.ShortRead, cache.finishAcquireLayerBatch(&batch, &out_w));

    // Failed Stage-2 miss slot e2 was unpinned and cleared; Stage-1 resident e1 remains pinned!
    try std.testing.expectEqual(INVALID_SLOT, cache.records[2].slot);
    try std.testing.expectEqual(SlotState.empty, cache.slots[s_e2].state);
    try std.testing.expectEqual(@as(u32, 0), cache.slots[s_e2].pin_count);
    try std.testing.expectEqual(s_e1, cache.records[1].slot);
    try std.testing.expectEqual(SlotState.ready, cache.slots[s_e1].state);
    try std.testing.expectEqual(@as(u32, 1), cache.slots[s_e1].pin_count);
    try std.testing.expectEqual(@as(usize, 1), cache.pinnedCount());

    // Caller's post-GPU-idle `releasePins()` cleanly unpins e1 with zero double-unpin.
    cache.releasePins();
    try std.testing.expectEqual(@as(usize, 0), cache.pinnedCount());
    try std.testing.expectEqual(@as(u32, 0), cache.slots[s_e1].pin_count);

    // 2. Single-stage `acquireLayerBatchPinned` wrapper rolls back ALL pins on `finish` error.
    try std.testing.expectError(error.ShortRead, cache.acquireLayerBatchPinned(0, &[_]u32{ 0, 1, 2 }, null, &out_w));
    try std.testing.expectEqual(@as(usize, 0), cache.pinnedCount());
    try std.testing.expectEqual(@as(u32, 0), cache.slots[s_e1].pin_count);
    try std.testing.expectEqual(INVALID_SLOT, cache.records[2].slot);

    // Cache remains completely healthy for subsequent acquires.
    try cache.acquireLayerBatchPinned(0, &[_]u32{ 1, 3 }, null, &out_w);
    try std.testing.expectEqual(@as(usize, 2), cache.pinnedCount());
    cache.releasePins();
}
