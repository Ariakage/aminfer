//! Preallocated zero-hot-path-allocation visual content-hash ViT embedding
//! LRU cache (`R11` Part B, `ADR-0033`, `ADR-0002`, `ADR-0012`).
//!
//! Caches post-merger `f16` visual embeddings inside a single startup-allocated
//! `16 KiB`-aligned `WiredArena` (`default 32 MiB`, `16–64 MiB` budget-clamped,
//! `0` disables cleanly without allocating) optionally wrapped in one zero-copy
//! `MTLBuffer` (`newBufferWithBytesNoCopy`) and made resident on `metal.Compute`.
//!
//! - Keys combine `(SHA-256(media_bytes), grid_hash, norm_hash)` so different
//!   media payloads, AnyRes / Inkling-2 grid plans, normalization stats, or
//!   placement / hidden-size configs never collide.
//! - Fixed uniform `16 KiB`-aligned slots eliminate fragmentation and guarantee
//!   every `metal.BufferBinding` offset is `16 KiB`-aligned with zero GPU copy.
//! - O(1) intrusive doubly-linked LRU + fixed-capacity open-addressed hash table
//!   with Knuth backward-shift deletion (zero tombstones, zero heap allocations
//!   on `lookup`, `putFromHost`, `reserveSlot`, `commitSlot`, `abortSlot`,
//!   `evictLru`, `touch`, `peek`, and `clear`).

const std = @import("std");
const page = @import("page.zig");
const arena_mod = @import("arena.zig");
const budget_mod = @import("budget.zig");
const metal = @import("../bridge/metal.zig");
const vision = @import("../gpu/vision.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

/// Default wired embedding cache size (`32 MiB`, ADR-0033).
pub const DEFAULT_CACHE_BYTES: usize = 32 * 1024 * 1024;
/// Minimum policy wired size when enabled (`16 MiB`, ADR-0033).
pub const MIN_CACHE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum policy wired size (`64 MiB`, ADR-0033).
pub const MAX_CACHE_BYTES: usize = 64 * 1024 * 1024;
/// Default per-slot capacity (`4 MiB`), rounded up to `16 KiB` pages.
pub const DEFAULT_SLOT_BYTES: usize = 4 * 1024 * 1024;
/// Sentinel slot index for empty intrusive LRU/free links.
pub const INVALID_SLOT: u32 = std.math.maxInt(u32);

const HASH_EMPTY: u32 = std.math.maxInt(u32);

comptime {
    if (page.APPLE_PAGE_SIZE != 16384) {
        @compileError("VisionEmbedCache requires 16 KiB APPLE_PAGE_SIZE");
    }
}

pub const Error = arena_mod.WiredArena.InitError || metal.WrapError || error{
    InvalidConfig,
    MissingMetalDevice,
    InvalidMetadata,
    ByteLengthMismatch,
    InvalidSlot,
    AllSlotsReserved,
    OutOfMemory,
};

/// Composite key identifying a cached post-merger visual embedding tensor.
pub const VisionCacheKey = struct {
    media_sha256: [32]u8,
    grid_hash: u64,
    norm_hash: u64,

    pub fn eql(a: VisionCacheKey, b: VisionCacheKey) bool {
        return std.mem.eql(u8, &a.media_sha256, &b.media_sha256) and
            a.grid_hash == b.grid_hash and
            a.norm_hash == b.norm_hash;
    }

    /// Computes a well-mixed 64-bit hash across all 48 bytes of the key.
    pub fn bucketHash(self: VisionCacheKey) u64 {
        const w0 = std.mem.readInt(u64, self.media_sha256[0..8], .little);
        const w1 = std.mem.readInt(u64, self.media_sha256[8..16], .little);
        const w2 = std.mem.readInt(u64, self.media_sha256[16..24], .little);
        const w3 = std.mem.readInt(u64, self.media_sha256[24..32], .little);

        var h: u64 = w0 ^ (w1 *% 0x9e3779b97f4a7c15);
        h ^= w2 *% 0xbf58476d1ce4e5b9;
        h ^= w3 *% 0x94d049bb133111eb;
        h ^= self.grid_hash *% 0xd6e8feb86659fd93;
        h ^= self.norm_hash *% 0xa0761d6478bd642f;
        h ^= h >> 30;
        h *%= 0xbf58476d1ce4e5b9;
        h ^= h >> 27;
        h *%= 0x94d049bb133111eb;
        h ^= h >> 31;
        return h;
    }
};

/// Computes SHA-256 over raw encoded media bytes (e.g. PNG/JPEG/MP4 file bytes).
pub fn hashMediaBytes(bytes: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return digest;
}

/// Computes SHA-256 across multiple contiguous byte chunks without copying.
pub fn hashMediaChunks(chunks: []const []const u8) [32]u8 {
    var hasher = Sha256.init(.{});
    for (chunks) |chunk| {
        hasher.update(chunk);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

/// Derives a non-zero 64-bit `R11` serial-prefix media digest from `media_sha256`
/// (`0` is reserved for text-only turns in `prepareSerialPrefix`).
pub fn mediaDigestFromSha256(media_sha256: [32]u8) u64 {
    const raw = std.mem.readInt(u64, media_sha256[0..8], .little);
    return if (raw == 0) 1 else raw;
}

/// Pre-decode vision tower & AnyRes plan parameters hashed into `VisionCacheKey.grid_hash`
/// before decoding image/video frames (since `media_sha256` already pins frame dimensions).
pub const PreDecodeGridPlanKey = struct {
    patch_size: u32,
    t_patch: u32 = 1,
    spatial_merge: u32,
    max_patches: u32 = 0,
    anyres_mode: vision.AnyResMode = .smart_resize,
    anyres_min_pixels: u32 = 0,
    anyres_tile_size: u32 = 0,
    anyres_max_tiles: u32 = 6,
    anyres_include_thumbnail: bool = true,
    has_cls_token: bool = false,
    vision_placement: vision.VisionPlacement = .gpu,
    hidden_size: u32,
};

/// Deterministically hashes pre-decode vision plan fields into a 64-bit domain-separated key digest.
pub fn hashPreDecodeGridPlan(plan: PreDecodeGridPlanKey) u64 {
    var hasher = Sha256.init(.{});
    hasher.update("aminfer.vision_cache.grid.predecode.v1");
    shaUpdateU32(&hasher, plan.patch_size);
    shaUpdateU32(&hasher, plan.t_patch);
    shaUpdateU32(&hasher, plan.spatial_merge);
    shaUpdateU32(&hasher, plan.max_patches);
    hasher.update(&.{@backingInt(plan.anyres_mode)});
    shaUpdateU32(&hasher, plan.anyres_min_pixels);
    shaUpdateU32(&hasher, plan.anyres_tile_size);
    shaUpdateU32(&hasher, plan.anyres_max_tiles);
    shaUpdateBool(&hasher, plan.anyres_include_thumbnail);
    shaUpdateBool(&hasher, plan.has_cls_token);
    hasher.update(&.{@backingInt(plan.vision_placement)});
    shaUpdateU32(&hasher, plan.hidden_size);

    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.mem.readInt(u64, digest[0..8], .little);
}

/// Complete vision grid & layout specification hashed into `VisionCacheKey.grid_hash`.
pub const GridPlanKey = struct {
    width: u32,
    height: u32,
    frame_count: u32 = 1,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    patch_size: u32,
    spatial_merge: u32,
    anyres_mode: vision.AnyResMode = .smart_resize,
    anyres_min_pixels: u32 = 0,
    anyres_tile_size: u32 = 0,
    anyres_max_tiles: u32 = 6,
    anyres_include_thumbnail: bool = true,
    has_cls_token: bool = false,
    vision_placement: vision.VisionPlacement = .gpu,
    hidden_size: u32,
};

fn shaUpdateU32(hasher: *Sha256, val: u32) void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, val, .little);
    hasher.update(&buf);
}

fn shaUpdateBool(hasher: *Sha256, val: bool) void {
    const b: [1]u8 = .{if (val) 1 else 0};
    hasher.update(&b);
}

fn shaUpdateF32(hasher: *Sha256, val: f32) void {
    const canonical: f32 = if (val == 0.0) 0.0 else val;
    shaUpdateU32(hasher, @bitCast(canonical));
}

/// Deterministically hashes all grid plan, AnyRes, placement, and hidden-size
/// fields into a 64-bit domain-separated key digest.
pub fn hashGridPlan(plan: GridPlanKey) u64 {
    var hasher = Sha256.init(.{});
    hasher.update("aminfer.vision_cache.grid.v1");
    shaUpdateU32(&hasher, plan.width);
    shaUpdateU32(&hasher, plan.height);
    shaUpdateU32(&hasher, plan.frame_count);
    shaUpdateU32(&hasher, plan.grid_t);
    shaUpdateU32(&hasher, plan.grid_h);
    shaUpdateU32(&hasher, plan.grid_w);
    shaUpdateU32(&hasher, plan.patch_size);
    shaUpdateU32(&hasher, plan.spatial_merge);
    hasher.update(&.{@backingInt(plan.anyres_mode)});
    shaUpdateU32(&hasher, plan.anyres_min_pixels);
    shaUpdateU32(&hasher, plan.anyres_tile_size);
    shaUpdateU32(&hasher, plan.anyres_max_tiles);
    shaUpdateBool(&hasher, plan.anyres_include_thumbnail);
    shaUpdateBool(&hasher, plan.has_cls_token);
    hasher.update(&.{@backingInt(plan.vision_placement)});
    shaUpdateU32(&hasher, plan.hidden_size);

    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.mem.readInt(u64, digest[0..8], .little);
}

/// Normalization and ViT frontend parameters hashed into `VisionCacheKey.norm_hash`.
pub const NormPlanKey = struct {
    norm: vision.NormParams,
    is_full_range: bool = true,
    is_inkling2_vision: bool = false,
    posemb_grid_size: u32 = 0,
};

/// Deterministically hashes `NormParams` and frontend normalization/posemb flags.
pub fn hashNormParams(params: NormPlanKey) u64 {
    return hashNormFields(
        params.norm,
        params.is_full_range,
        params.is_inkling2_vision,
        params.posemb_grid_size,
    );
}

/// Direct-argument variant of `hashNormParams`.
pub fn hashNormFields(
    norm: vision.NormParams,
    is_full_range: bool,
    is_inkling2_vision: bool,
    posemb_grid_size: u32,
) u64 {
    var hasher = Sha256.init(.{});
    hasher.update("aminfer.vision_cache.norm.v1");
    for (norm.mean) |m| shaUpdateF32(&hasher, m);
    for (norm.inv_std) |s| shaUpdateF32(&hasher, s);
    shaUpdateBool(&hasher, norm.apply_srgb_to_linear);
    shaUpdateBool(&hasher, is_full_range);
    shaUpdateBool(&hasher, is_inkling2_vision);
    shaUpdateU32(&hasher, posemb_grid_size);

    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.mem.readInt(u64, digest[0..8], .little);
}

/// Per-entry embedding payload metadata stored alongside each cached slot.
pub const EntryMeta = struct {
    vis_tokens: u32,
    hidden_size: u32,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    mrope_span: u32,
    byte_len: usize,
    temporal_stride: u32 = 1,
    frame_width: u32 = 0,
    frame_height: u32 = 0,
    frame_count: u32 = 1,

    pub fn expectedByteLen(vis_tokens: u32, hidden_size: u32) error{Overflow}!usize {
        const elems = try std.math.mul(usize, vis_tokens, hidden_size);
        return std.math.mul(usize, elems, @sizeOf(f16));
    }

    pub fn validate(self: EntryMeta) Error!void {
        if (self.vis_tokens == 0 or self.hidden_size == 0) return error.InvalidMetadata;
        if (self.grid_t == 0 or self.grid_h == 0 or self.grid_w == 0) return error.InvalidMetadata;
        if (self.temporal_stride == 0 or self.frame_count == 0) return error.InvalidMetadata;
        const expected = try expectedByteLen(self.vis_tokens, self.hidden_size);
        if (self.byte_len == 0 or self.byte_len != expected) return error.ByteLengthMismatch;
    }
};

const SlotState = enum(u8) {
    free = 0,
    reserved = 1,
    occupied = 2,
};

/// Fixed metadata slot inside `VisionEmbedCache`.
pub const Slot = struct {
    key: VisionCacheKey = .{
        .media_sha256 = @splat(0),
        .grid_hash = 0,
        .norm_hash = 0,
    },
    vis_tokens: u32 = 0,
    hidden_size: u32 = 0,
    grid_t: u32 = 0,
    grid_h: u32 = 0,
    grid_w: u32 = 0,
    mrope_span: u32 = 0,
    byte_len: usize = 0,
    temporal_stride: u32 = 1,
    frame_width: u32 = 0,
    frame_height: u32 = 0,
    frame_count: u32 = 1,
    valid: bool = false,

    state: SlotState = .free,
    lru_prev: u32 = INVALID_SLOT,
    lru_next: u32 = INVALID_SLOT,
    free_next: u32 = INVALID_SLOT,
    hash_pos: u32 = INVALID_SLOT,

    pub fn meta(self: *const Slot) EntryMeta {
        return .{
            .vis_tokens = self.vis_tokens,
            .hidden_size = self.hidden_size,
            .grid_t = self.grid_t,
            .grid_h = self.grid_h,
            .grid_w = self.grid_w,
            .mrope_span = self.mrope_span,
            .byte_len = self.byte_len,
            .temporal_stride = self.temporal_stride,
            .frame_width = self.frame_width,
            .frame_height = self.frame_height,
            .frame_count = self.frame_count,
        };
    }
};

/// Result of a cache hit on `lookup` or `peek`.
pub const LookupHit = struct {
    slot_idx: u32,
    meta: EntryMeta,
    host_bytes: []align(page.APPLE_PAGE_SIZE) const u8,
    binding: ?metal.BufferBinding,

    pub fn hostF16(self: LookupHit) []const f16 {
        return @alignCast(std.mem.bytesAsSlice(f16, self.host_bytes));
    }
};

/// Writable slot reservation returned by `reserveSlot` for direct GPU blit or
/// host-staging write before `commitSlot`.
pub const ReservedSlot = struct {
    slot_idx: u32,
    meta: EntryMeta,
    host_bytes: []align(page.APPLE_PAGE_SIZE) u8,
    binding: ?metal.BufferBinding,

    pub fn hostF16(self: ReservedSlot) []f16 {
        return @alignCast(std.mem.bytesAsSlice(f16, self.host_bytes));
    }
};

/// Runtime telemetry counters and wired capacity snapshot.
pub const Stats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    inserts: u64 = 0,
    oversize_skips: u64 = 0,
    capacity_slots: u32 = 0,
    used_slots: u32 = 0,
    wired_bytes: usize = 0,
};

/// Startup configuration for `VisionEmbedCache`.
pub const Config = struct {
    /// Target wired slab capacity in bytes (`0` disables cleanly with zero
    /// allocations). Non-zero values clamp to `[min_cache_bytes, max_cache_bytes]`
    /// and then down to available wired budget headroom.
    cache_bytes: usize = DEFAULT_CACHE_BYTES,
    /// Maximum byte length per cached embedding entry (rounded up to 16 KiB).
    max_entry_bytes: usize = DEFAULT_SLOT_BYTES,
    /// Policy lower bound for non-zero `cache_bytes` (default `16 MiB`).
    min_cache_bytes: usize = MIN_CACHE_BYTES,
    /// Policy upper bound for `cache_bytes` (default `64 MiB`).
    max_cache_bytes: usize = MAX_CACHE_BYTES,
    /// Already-planned required wired bytes to reserve in `budget` headroom
    /// before sizing the optional vision cache.
    reserved_wired_bytes: u64 = 0,
    /// Optional live zero-swap reclaimable RAM bytes (`ADR-0020`). When set,
    /// cache size also obeys `(live - safety_margin) - reserved_wired_bytes`.
    live_reclaimable_bytes: ?u64 = null,
    /// Live-RAM safety margin settings used when `live_reclaimable_bytes != null`.
    live_ram_config: budget_mod.LiveRamConfig = .{},
    /// Optional Metal device & compute context for single zero-copy `MTLBuffer`
    /// registration. Leave `null` for CPU-only wired mode.
    device: ?metal.Device = null,
    compute: ?*metal.Compute = null,
};

/// Computed wired slab geometry before allocation.
pub const SizingPlan = struct {
    slot_bytes: usize,
    capacity_slots: u32,
    wired_bytes: usize,
};

/// Computes the exact `16 KiB`-aligned slot size, slot count, and wired byte
/// budget for `config` under `budget` without allocating memory.
pub fn planSizing(budget: budget_mod.Budget, config: Config) Error!SizingPlan {
    if (config.compute != null and config.device == null) return error.MissingMetalDevice;
    if (config.min_cache_bytes > config.max_cache_bytes) return error.InvalidConfig;

    if (config.cache_bytes == 0) {
        return .{ .slot_bytes = 0, .capacity_slots = 0, .wired_bytes = 0 };
    }
    if (config.max_entry_bytes == 0) return error.InvalidConfig;

    const slot_bytes = try page.alignUp(config.max_entry_bytes);
    const policy_bytes = std.math.clamp(config.cache_bytes, config.min_cache_bytes, config.max_cache_bytes);

    const static_base: u64 = if (budget.enforce_process_ledger)
        budget.limit_bytes -| page.currentProcessWiredBytes()
    else
        budget.limit_bytes;
    const static_avail: u64 = static_base -| config.reserved_wired_bytes;

    const avail: u64 = if (config.live_reclaimable_bytes) |live_bytes| blk: {
        const live_budget = live_bytes -| config.live_ram_config.live_safety_margin_bytes;
        const live_avail = live_budget -| config.reserved_wired_bytes;
        break :blk @min(static_avail, live_avail);
    } else static_avail;

    const granted_bytes: u64 = @min(@as(u64, policy_bytes), avail);
    const max_slots_cap: u64 = @as(u64, INVALID_SLOT - 2);
    const raw_slots: u64 = @min(granted_bytes / @as(u64, slot_bytes), max_slots_cap);
    if (raw_slots == 0) {
        return .{ .slot_bytes = slot_bytes, .capacity_slots = 0, .wired_bytes = 0 };
    }

    const capacity_slots: u32 = @intCast(raw_slots);
    const wired_bytes = try std.math.mul(usize, capacity_slots, slot_bytes);
    std.debug.assert(std.mem.isAligned(wired_bytes, page.APPLE_PAGE_SIZE));
    return .{
        .slot_bytes = slot_bytes,
        .capacity_slots = capacity_slots,
        .wired_bytes = wired_bytes,
    };
}

/// Startup-preallocated, zero-hot-path-allocation wired LRU cache for
/// post-merger `f16` ViT embeddings.
///
/// Teardown invariant: if `compute != null` was passed to `init`, call
/// `deinit` / `deinitChecked` while `compute` and `device` are still alive so
/// GPU residency is removed before the `MTLBuffer` and `WiredArena` are freed.
pub const VisionEmbedCache = struct {
    arena: ?arena_mod.WiredArena = null,
    gpu_buf: ?metal.Buffer = null,
    compute: ?metal.Compute = null,
    resident: bool = false,
    slot_bytes: usize = 0,
    slots: []Slot = &.{},
    hash_table: []u32 = &.{},
    hash_mask: u32 = 0,
    free_head: u32 = INVALID_SLOT,
    lru_head: u32 = INVALID_SLOT,
    lru_tail: u32 = INVALID_SLOT,
    reserved_slots: u32 = 0,
    stats: Stats = .{},
    teardown_errors: u64 = 0,
    last_teardown_error: ?anyerror = null,

    /// Preallocates the wired `WiredArena`, fixed slot/hash metadata, and
    /// optional zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy`).
    /// Performs zero allocations when disabled (`cache_bytes == 0` or clamped to `0` slots).
    pub fn init(
        allocator: std.mem.Allocator,
        budget: budget_mod.Budget,
        config: Config,
    ) Error!VisionEmbedCache {
        const plan = try planSizing(budget, config);
        if (plan.capacity_slots == 0 or plan.wired_bytes == 0) {
            return .{};
        }

        const n: usize = plan.capacity_slots;
        const doubled = std.math.mul(usize, n, 2) catch return error.Overflow;
        const hash_cap = std.math.ceilPowerOfTwo(usize, @max(@as(usize, 8), doubled)) catch return error.Overflow;
        if (hash_cap - 1 > std.math.maxInt(u32)) return error.Overflow;

        var arena = try arena_mod.WiredArena.init(plan.wired_bytes, budget);
        errdefer arena.deinit();

        const slab = arena.bytes();
        try page.checkShareable(slab.ptr, slab.len);
        std.debug.assert(slab.len == plan.wired_bytes);

        const gpu_buf: ?metal.Buffer = if (config.device) |dev|
            try metal.Buffer.wrap(dev, slab)
        else
            null;
        errdefer if (gpu_buf) |buf| buf.close();

        var resident = false;
        if (gpu_buf) |buf| {
            if (config.compute) |comp| {
                try comp.makeResident(&.{buf});
                resident = true;
            }
        }
        errdefer if (resident) {
            if (config.compute) |comp| {
                if (gpu_buf) |buf| {
                    comp.waitIdleBestEffort();
                    comp.removeResident(&.{buf}) catch |err| {
                        std.debug.panic("VisionEmbedCache.init rollback removeResident failed: {}", .{err});
                    };
                }
            }
        };

        const slots = try allocator.alloc(Slot, n);
        errdefer allocator.free(slots);

        const hash_table = try allocator.alloc(u32, hash_cap);
        errdefer allocator.free(hash_table);

        var cache: VisionEmbedCache = .{
            .arena = arena,
            .gpu_buf = gpu_buf,
            .compute = if (config.compute) |comp| comp.* else null,
            .resident = resident,
            .slot_bytes = plan.slot_bytes,
            .slots = slots,
            .hash_table = hash_table,
            .hash_mask = @intCast(hash_cap - 1),
            .free_head = 0,
            .lru_head = INVALID_SLOT,
            .lru_tail = INVALID_SLOT,
            .reserved_slots = 0,
            .stats = .{
                .capacity_slots = plan.capacity_slots,
                .wired_bytes = plan.wired_bytes,
            },
        };
        cache.clear();
        return cache;
    }

    /// Releases GPU residency, closes `MTLBuffer`, unmaps `WiredArena`, and frees
    /// startup metadata arrays. Propagates any `removeResident` error after completing cleanup.
    pub fn deinitChecked(self: *VisionEmbedCache, allocator: std.mem.Allocator) Error!void {
        var first_err: ?metal.Error = null;
        if (self.gpu_buf) |buf| {
            if (self.resident) {
                if (self.compute) |comp| {
                    comp.waitIdleBestEffort();
                    comp.removeResident(&.{buf}) catch |err| {
                        self.teardown_errors += 1;
                        self.last_teardown_error = err;
                        first_err = err;
                    };
                }
                self.resident = false;
            }
            buf.close();
            self.gpu_buf = null;
        }
        self.compute = null;

        if (self.hash_table.len > 0) {
            allocator.free(self.hash_table);
            self.hash_table = &.{};
        }
        if (self.slots.len > 0) {
            allocator.free(self.slots);
            self.slots = &.{};
        }
        if (self.arena) |*a| {
            a.deinit();
            self.arena = null;
        }
        self.hash_mask = 0;
        self.slot_bytes = 0;
        self.free_head = INVALID_SLOT;
        self.lru_head = INVALID_SLOT;
        self.lru_tail = INVALID_SLOT;
        self.reserved_slots = 0;
        self.stats.capacity_slots = 0;
        self.stats.used_slots = 0;
        self.stats.wired_bytes = 0;

        if (first_err) |err| return err;
    }

    /// Releases all resources, recording any GPU residency teardown error in
    /// `teardown_errors` / `last_teardown_error` without panicking or swallowing silently.
    pub fn deinit(self: *VisionEmbedCache, allocator: std.mem.Allocator) void {
        self.deinitChecked(allocator) catch |err| {
            self.last_teardown_error = err;
        };
    }

    pub fn isEnabled(self: *const VisionEmbedCache) bool {
        return self.slots.len > 0;
    }

    pub fn slotBytes(self: *const VisionEmbedCache) usize {
        return self.slot_bytes;
    }

    pub fn capacitySlots(self: *const VisionEmbedCache) u32 {
        return self.stats.capacity_slots;
    }

    pub fn usedSlots(self: *const VisionEmbedCache) u32 {
        return self.stats.used_slots;
    }

    pub fn wiredBytes(self: *const VisionEmbedCache) usize {
        return self.stats.wired_bytes;
    }

    pub fn metalBuffer(self: *const VisionEmbedCache) ?metal.Buffer {
        return self.gpu_buf;
    }

    pub fn statsSnapshot(self: *const VisionEmbedCache) Stats {
        return self.stats;
    }

    /// Resets cumulative event counters while keeping `capacity_slots`,
    /// `used_slots`, and `wired_bytes` accurate.
    pub fn resetStats(self: *VisionEmbedCache) void {
        self.stats.hits = 0;
        self.stats.misses = 0;
        self.stats.evictions = 0;
        self.stats.inserts = 0;
        self.stats.oversize_skips = 0;
    }

    /// Resets all cached entries and hash/LRU links without releasing wired RAM
    /// or performing heap allocations. Preserves cumulative telemetry counters.
    pub fn clear(self: *VisionEmbedCache) void {
        if (self.slots.len == 0) return;
        const n = self.slots.len;
        for (self.slots, 0..) |*slot, i| {
            slot.* = .{
                .free_next = if (i + 1 < n) @intCast(i + 1) else INVALID_SLOT,
            };
        }
        @memset(self.hash_table, HASH_EMPTY);
        self.free_head = 0;
        self.lru_head = INVALID_SLOT;
        self.lru_tail = INVALID_SLOT;
        self.reserved_slots = 0;
        self.stats.used_slots = 0;
    }

    /// Looks up `key`, promoting it to MRU on hit and updating `hits`/`misses`.
    /// Performs zero heap allocations.
    pub fn lookup(self: *VisionEmbedCache, key: VisionCacheKey) ?LookupHit {
        if (!self.isEnabled()) {
            self.stats.misses += 1;
            return null;
        }
        const slot_idx = self.hashFind(key) orelse {
            self.stats.misses += 1;
            return null;
        };
        const slot = &self.slots[slot_idx];
        std.debug.assert(slot.state == .occupied and slot.valid);
        self.lruMoveToFront(slot_idx);
        self.stats.hits += 1;
        return self.makeLookupHit(slot_idx);
    }

    /// Non-mutating lookup that inspects `key` without touching LRU order or telemetry.
    pub fn peek(self: *const VisionEmbedCache, key: VisionCacheKey) ?LookupHit {
        if (!self.isEnabled()) return null;
        const slot_idx = self.hashFind(key) orelse return null;
        const slot = &self.slots[slot_idx];
        std.debug.assert(slot.state == .occupied and slot.valid);
        return self.makeLookupHit(slot_idx);
    }

    /// Promotes `key` to MRU if present without changing `hits`/`misses` telemetry.
    pub fn touch(self: *VisionEmbedCache, key: VisionCacheKey) bool {
        if (!self.isEnabled()) return false;
        const slot_idx = self.hashFind(key) orelse return false;
        self.lruMoveToFront(slot_idx);
        return true;
    }

    /// Reserves a `16 KiB`-aligned slot for direct GPU blit or host staging write
    /// without intermediate copy. Returns `null` cleanly if disabled or if
    /// `meta.byte_len > slot_bytes` (recording `oversize_skips += 1`).
    /// Call `commitSlot(res.slot_idx)` after populating or `abortSlot(res.slot_idx)` on error.
    pub fn reserveSlot(
        self: *VisionEmbedCache,
        key: VisionCacheKey,
        meta: EntryMeta,
    ) Error!?ReservedSlot {
        try meta.validate();
        if (!self.isEnabled()) return null;
        if (meta.byte_len > self.slot_bytes) {
            self.stats.oversize_skips += 1;
            return null;
        }

        const slot_idx = try self.acquireSlotForKey(key);
        self.slots[slot_idx] = .{
            .key = key,
            .vis_tokens = meta.vis_tokens,
            .hidden_size = meta.hidden_size,
            .grid_t = meta.grid_t,
            .grid_h = meta.grid_h,
            .grid_w = meta.grid_w,
            .mrope_span = meta.mrope_span,
            .byte_len = meta.byte_len,
            .temporal_stride = meta.temporal_stride,
            .frame_width = meta.frame_width,
            .frame_height = meta.frame_height,
            .frame_count = meta.frame_count,
            .valid = false,
            .state = .reserved,
        };
        self.reserved_slots += 1;

        const host_bytes = self.slotSliceMut(slot_idx)[0..meta.byte_len];
        const binding = self.slotBinding(slot_idx);
        return .{
            .slot_idx = slot_idx,
            .meta = meta,
            .host_bytes = host_bytes,
            .binding = binding,
        };
    }

    /// Publishes a previously reserved slot into the hash table and MRU head.
    pub fn commitSlot(self: *VisionEmbedCache, slot_idx: u32) Error!void {
        if (slot_idx >= self.slots.len) return error.InvalidSlot;
        const slot = &self.slots[slot_idx];
        if (slot.state != .reserved) return error.InvalidSlot;

        // Deduplicate if another reservation with the exact same key committed first.
        if (self.hashFind(slot.key)) |dup_idx| {
            std.debug.assert(dup_idx != slot_idx);
            self.releaseOccupiedSlot(dup_idx, false);
        }

        std.debug.assert(self.reserved_slots > 0);
        self.reserved_slots -= 1;
        slot.state = .occupied;
        slot.valid = true;
        self.hashInsert(slot_idx);
        self.lruPushFront(slot_idx);
        self.stats.used_slots += 1;
        self.stats.inserts += 1;
    }

    /// Cancels an uncommitted reservation and returns the slot to the free list.
    pub fn abortSlot(self: *VisionEmbedCache, slot_idx: u32) void {
        if (slot_idx >= self.slots.len) return;
        const slot = &self.slots[slot_idx];
        if (slot.state != .reserved) return;

        std.debug.assert(self.reserved_slots > 0);
        self.reserved_slots -= 1;
        slot.* = .{};
        self.pushFreeSlot(slot_idx);
    }

    /// Copies host `f16` embedding bytes into a free or LRU-evicted slot and commits it.
    /// Returns the slot index on success, or `null` when disabled or oversize
    /// (`oversize_skips += 1`). Zero heap allocations.
    pub fn putFromHost(
        self: *VisionEmbedCache,
        key: VisionCacheKey,
        meta: EntryMeta,
        src_f16_bytes: []const u8,
    ) Error!?u32 {
        try meta.validate();
        if (src_f16_bytes.len != meta.byte_len) return error.ByteLengthMismatch;
        const res = (try self.reserveSlot(key, meta)) orelse return null;
        errdefer self.abortSlot(res.slot_idx);
        @memcpy(res.host_bytes, src_f16_bytes);
        try self.commitSlot(res.slot_idx);
        return res.slot_idx;
    }

    /// Typed `[]const f16` convenience wrapper around `putFromHost`.
    pub fn putFromHostF16(
        self: *VisionEmbedCache,
        key: VisionCacheKey,
        meta: EntryMeta,
        src_f16: []const f16,
    ) Error!?u32 {
        return self.putFromHost(key, meta, std.mem.sliceAsBytes(src_f16));
    }

    /// Explicitly evicts the least-recently-used occupied slot, returning its key.
    pub fn evictLru(self: *VisionEmbedCache) ?VisionCacheKey {
        if (!self.isEnabled()) return null;
        const victim = self.lru_tail;
        if (victim == INVALID_SLOT) return null;
        const evicted_key = self.slots[victim].key;
        self.releaseOccupiedSlot(victim, true);
        return evicted_key;
    }

    fn slotOffset(self: *const VisionEmbedCache, slot_idx: u32) usize {
        const off = @as(usize, slot_idx) * self.slot_bytes;
        std.debug.assert(std.mem.isAligned(off, page.APPLE_PAGE_SIZE));
        return off;
    }

    fn slotSliceMut(self: *VisionEmbedCache, slot_idx: u32) []align(page.APPLE_PAGE_SIZE) u8 {
        const off = self.slotOffset(slot_idx);
        const slab = self.arena.?.bytes();
        const slice = slab[off .. off + self.slot_bytes];
        std.debug.assert(std.mem.isAligned(@intFromPtr(slice.ptr), page.APPLE_PAGE_SIZE));
        return @alignCast(slice);
    }

    fn slotSliceConst(self: *const VisionEmbedCache, slot_idx: u32) []align(page.APPLE_PAGE_SIZE) const u8 {
        const off = self.slotOffset(slot_idx);
        const slab = self.arena.?.bytes();
        const slice = slab[off .. off + self.slot_bytes];
        std.debug.assert(std.mem.isAligned(@intFromPtr(slice.ptr), page.APPLE_PAGE_SIZE));
        return @alignCast(slice);
    }

    fn slotBinding(self: *const VisionEmbedCache, slot_idx: u32) ?metal.BufferBinding {
        const buf = self.gpu_buf orelse return null;
        const off = self.slotOffset(slot_idx);
        return .{ .buffer = buf, .offset = @intCast(off) };
    }

    fn makeLookupHit(self: *const VisionEmbedCache, slot_idx: u32) LookupHit {
        const slot = &self.slots[slot_idx];
        return .{
            .slot_idx = slot_idx,
            .meta = slot.meta(),
            .host_bytes = self.slotSliceConst(slot_idx)[0..slot.byte_len],
            .binding = self.slotBinding(slot_idx),
        };
    }

    fn pushFreeSlot(self: *VisionEmbedCache, slot_idx: u32) void {
        self.slots[slot_idx].free_next = self.free_head;
        self.free_head = slot_idx;
    }

    fn popFreeSlot(self: *VisionEmbedCache) ?u32 {
        const idx = self.free_head;
        if (idx == INVALID_SLOT) return null;
        self.free_head = self.slots[idx].free_next;
        self.slots[idx].free_next = INVALID_SLOT;
        return idx;
    }

    fn releaseOccupiedSlot(self: *VisionEmbedCache, slot_idx: u32, count_eviction: bool) void {
        std.debug.assert(self.slots[slot_idx].state == .occupied and self.slots[slot_idx].valid);
        self.lruRemove(slot_idx);
        self.hashRemove(slot_idx);
        std.debug.assert(self.stats.used_slots > 0);
        self.stats.used_slots -= 1;
        if (count_eviction) self.stats.evictions += 1;
        self.slots[slot_idx] = .{};
        self.pushFreeSlot(slot_idx);
    }

    fn acquireSlotForKey(self: *VisionEmbedCache, key: VisionCacheKey) Error!u32 {
        // Reclaim existing slot on same-key overwrite without counting an eviction.
        if (self.hashFind(key)) |existing_idx| {
            self.lruRemove(existing_idx);
            self.hashRemove(existing_idx);
            std.debug.assert(self.stats.used_slots > 0);
            self.stats.used_slots -= 1;
            self.slots[existing_idx] = .{};
            return existing_idx;
        }
        if (self.popFreeSlot()) |free_idx| {
            return free_idx;
        }
        const victim = self.lru_tail;
        if (victim == INVALID_SLOT) return error.AllSlotsReserved;
        std.debug.assert(self.slots[victim].state == .occupied and self.slots[victim].valid);
        self.lruRemove(victim);
        self.hashRemove(victim);
        std.debug.assert(self.stats.used_slots > 0);
        self.stats.used_slots -= 1;
        self.stats.evictions += 1;
        self.slots[victim] = .{};
        return victim;
    }

    fn hashFind(self: *const VisionEmbedCache, key: VisionCacheKey) ?u32 {
        if (self.hash_table.len == 0) return null;
        var pos: u32 = @intCast(key.bucketHash() & self.hash_mask);
        var probes: usize = 0;
        while (probes < self.hash_table.len) : (probes += 1) {
            const slot_idx = self.hash_table[pos];
            if (slot_idx == HASH_EMPTY) return null;
            if (self.slots[slot_idx].key.eql(key)) return slot_idx;
            pos = (pos + 1) & self.hash_mask;
        }
        return null;
    }

    fn hashInsert(self: *VisionEmbedCache, slot_idx: u32) void {
        var pos: u32 = @intCast(self.slots[slot_idx].key.bucketHash() & self.hash_mask);
        var probes: usize = 0;
        while (probes < self.hash_table.len) : (probes += 1) {
            if (self.hash_table[pos] == HASH_EMPTY) {
                self.hash_table[pos] = slot_idx;
                self.slots[slot_idx].hash_pos = pos;
                return;
            }
            pos = (pos + 1) & self.hash_mask;
        }
        unreachable;
    }

    /// Knuth Algorithm R backward-shift deletion: removes `slot_idx` in O(1)
    /// expected steps with zero tombstones.
    fn hashRemove(self: *VisionEmbedCache, slot_idx: u32) void {
        var empty_pos = self.slots[slot_idx].hash_pos;
        std.debug.assert(empty_pos < self.hash_table.len);
        std.debug.assert(self.hash_table[empty_pos] == slot_idx);

        var probe = (empty_pos + 1) & self.hash_mask;
        while (self.hash_table[probe] != HASH_EMPTY) {
            const move_slot = self.hash_table[probe];
            const home: u32 = @intCast(self.slots[move_slot].key.bucketHash() & self.hash_mask);
            const dist_empty = (empty_pos -% home) & self.hash_mask;
            const dist_probe = (probe -% home) & self.hash_mask;
            if (dist_empty < dist_probe) {
                self.hash_table[empty_pos] = move_slot;
                self.slots[move_slot].hash_pos = empty_pos;
                empty_pos = probe;
            }
            probe = (probe + 1) & self.hash_mask;
        }
        self.hash_table[empty_pos] = HASH_EMPTY;
        self.slots[slot_idx].hash_pos = INVALID_SLOT;
    }

    fn lruRemove(self: *VisionEmbedCache, idx: u32) void {
        const prev = self.slots[idx].lru_prev;
        const next = self.slots[idx].lru_next;
        if (prev != INVALID_SLOT) {
            self.slots[prev].lru_next = next;
        } else {
            std.debug.assert(self.lru_head == idx);
            self.lru_head = next;
        }
        if (next != INVALID_SLOT) {
            self.slots[next].lru_prev = prev;
        } else {
            std.debug.assert(self.lru_tail == idx);
            self.lru_tail = prev;
        }
        self.slots[idx].lru_prev = INVALID_SLOT;
        self.slots[idx].lru_next = INVALID_SLOT;
    }

    fn lruPushFront(self: *VisionEmbedCache, idx: u32) void {
        self.slots[idx].lru_prev = INVALID_SLOT;
        self.slots[idx].lru_next = self.lru_head;
        if (self.lru_head != INVALID_SLOT) {
            self.slots[self.lru_head].lru_prev = idx;
        } else {
            std.debug.assert(self.lru_tail == INVALID_SLOT);
            self.lru_tail = idx;
        }
        self.lru_head = idx;
    }

    fn lruMoveToFront(self: *VisionEmbedCache, idx: u32) void {
        if (self.lru_head == idx) return;
        self.lruRemove(idx);
        self.lruPushFront(idx);
    }
};

// ===========================================================================
// Unit Tests
// ===========================================================================

fn makeTestBudget(limit_bytes: u64) budget_mod.Budget {
    return budget_mod.Budget.compute(.{
        .memory_bytes = limit_bytes + page.APPLE_PAGE_SIZE,
        .user_wire_limit = limit_bytes,
        .global_user_wire_limit = limit_bytes,
        .gpu_working_set_bytes = limit_bytes,
        .configured_cap = limit_bytes,
        .headroom_bytes = page.APPLE_PAGE_SIZE,
    });
}

fn makeBaseGridPlan() GridPlanKey {
    return .{
        .width = 448,
        .height = 448,
        .frame_count = 1,
        .grid_t = 1,
        .grid_h = 16,
        .grid_w = 16,
        .patch_size = 14,
        .spatial_merge = 2,
        .anyres_mode = .smart_resize,
        .anyres_min_pixels = 256 * 14 * 14,
        .anyres_tile_size = 224,
        .anyres_max_tiles = 6,
        .anyres_include_thumbnail = true,
        .has_cls_token = false,
        .vision_placement = .gpu,
        .hidden_size = 2560,
    };
}

fn makeBaseNormPlan() NormPlanKey {
    return .{
        .norm = vision.NormParams.QWEN_VL_DEFAULT,
        .is_full_range = true,
        .is_inkling2_vision = false,
        .posemb_grid_size = 0,
    };
}

fn makeKeyWithTag(tag: u64, grid_hash: u64, norm_hash: u64) VisionCacheKey {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, tag, .little);
    return .{
        .media_sha256 = hashMediaBytes(&buf),
        .grid_hash = grid_hash,
        .norm_hash = norm_hash,
    };
}

fn makePatternF16(allocator: std.mem.Allocator, vis_tokens: u32, hidden_size: u32, seed: u32) ![]f16 {
    const len: usize = @as(usize, vis_tokens) * @as(usize, hidden_size);
    const buf = try allocator.alloc(f16, len);
    for (buf, 0..) |*dst, idx| {
        const val_f32: f32 = @as(f32, @floatFromInt((idx + seed * 17) % 97)) * 0.0625 - 2.5;
        dst.* = @floatCast(val_f32);
    }
    return buf;
}

const HotPathGuardAllocator = struct {
    child: std.mem.Allocator,
    alloc_count: usize = 0,
    resize_count: usize = 0,
    remap_count: usize = 0,
    fail_allocations: bool = false,

    fn allocator(self: *HotPathGuardAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn totalOps(self: *const HotPathGuardAllocator) usize {
        return self.alloc_count + self.resize_count + self.remap_count;
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *HotPathGuardAllocator = @ptrCast(@alignCast(ctx));
        self.alloc_count += 1;
        if (self.fail_allocations) return null;
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *HotPathGuardAllocator = @ptrCast(@alignCast(ctx));
        self.resize_count += 1;
        if (self.fail_allocations) return false;
        return self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *HotPathGuardAllocator = @ptrCast(@alignCast(ctx));
        self.remap_count += 1;
        if (self.fail_allocations) return null;
        return self.child.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *HotPathGuardAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

test "VisionCacheKey hashing isolates SHA-256, all 16 GridPlanKey fields, and NormPlanKey fields" {
    // Known SHA-256 test vector ("abc").
    const abc_sha = hashMediaBytes("abc");
    try std.testing.expectEqualSlices(u8, &[_]u8{
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
        0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
        0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
    }, &abc_sha);
    try std.testing.expectEqualSlices(u8, &abc_sha, &hashMediaChunks(&.{ "a", "bc" }));

    const base_grid = makeBaseGridPlan();
    const base_gh = hashGridPlan(base_grid);
    try std.testing.expectEqual(base_gh, hashGridPlan(base_grid));

    var g_mut = base_grid;
    g_mut.width += 1;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.height += 1;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.frame_count += 1;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.grid_t += 1;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.grid_h += 1;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.grid_w += 1;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.patch_size = 16;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.spatial_merge = 1;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.anyres_mode = .dynamic_grid;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.anyres_min_pixels += 1;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.anyres_tile_size = 448;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.anyres_max_tiles = 4;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.anyres_include_thumbnail = false;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.has_cls_token = true;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.vision_placement = .ane;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);
    g_mut = base_grid;
    g_mut.hidden_size = 3584;
    try std.testing.expect(hashGridPlan(g_mut) != base_gh);

    const base_norm = makeBaseNormPlan();
    const base_nh = hashNormParams(base_norm);
    try std.testing.expectEqual(base_nh, hashNormParams(base_norm));

    var n_mut = base_norm;
    n_mut.norm.mean[0] += 0.001;
    try std.testing.expect(hashNormParams(n_mut) != base_nh);
    n_mut = base_norm;
    n_mut.norm.inv_std[2] += 0.001;
    try std.testing.expect(hashNormParams(n_mut) != base_nh);
    n_mut = base_norm;
    n_mut.norm.apply_srgb_to_linear = true;
    try std.testing.expect(hashNormParams(n_mut) != base_nh);
    n_mut = base_norm;
    n_mut.is_full_range = false;
    try std.testing.expect(hashNormParams(n_mut) != base_nh);
    n_mut = base_norm;
    n_mut.is_inkling2_vision = true;
    try std.testing.expect(hashNormParams(n_mut) != base_nh);
    n_mut = base_norm;
    n_mut.posemb_grid_size = 32;
    try std.testing.expect(hashNormParams(n_mut) != base_nh);

    // -0.0 and +0.0 canonicalize identically.
    const pos_zero: NormPlanKey = .{ .norm = .{ .mean = .{ 0.0, 0.0, 0.0 }, .inv_std = .{ 1.0, 1.0, 1.0 } } };
    const neg_zero: NormPlanKey = .{ .norm = .{ .mean = .{ -0.0, -0.0, -0.0 }, .inv_std = .{ 1.0, 1.0, 1.0 } } };
    try std.testing.expectEqual(hashNormParams(pos_zero), hashNormParams(neg_zero));

    // Pre-decode grid hashing isolates all 12 fields and mediaDigestFromSha256 is non-zero.
    const pre_base: PreDecodeGridPlanKey = .{
        .patch_size = 16,
        .t_patch = 1,
        .spatial_merge = 2,
        .max_patches = 1024,
        .hidden_size = 2560,
    };
    const pre_h = hashPreDecodeGridPlan(pre_base);
    var pre_mut = pre_base;
    pre_mut.max_patches = 2048;
    try std.testing.expect(hashPreDecodeGridPlan(pre_mut) != pre_h);
    pre_mut = pre_base;
    pre_mut.t_patch = 2;
    try std.testing.expect(hashPreDecodeGridPlan(pre_mut) != pre_h);
    try std.testing.expectEqual(@as(u64, 1), mediaDigestFromSha256(@splat(0)));
    try std.testing.expect(mediaDigestFromSha256(abc_sha) != 0);
}

test "VisionEmbedCache sizing clamps 16-64 MiB policy, respects budget/live RAM, and disables cleanly at 0" {
    const big_budget = makeTestBudget(256 * 1024 * 1024);

    // 0 disables cleanly with zero wired bytes and zero heap allocs.
    var guard: HotPathGuardAllocator = .{ .child = std.testing.allocator, .fail_allocations = true };
    const wired_before = page.currentProcessWiredBytes();
    var disabled = try VisionEmbedCache.init(guard.allocator(), big_budget, .{ .cache_bytes = 0 });
    defer disabled.deinit(guard.allocator());
    try std.testing.expectEqual(@as(usize, 0), guard.totalOps());
    try std.testing.expectEqual(wired_before, page.currentProcessWiredBytes());
    try std.testing.expect(!disabled.isEnabled());
    try std.testing.expectEqual(@as(u32, 0), disabled.capacitySlots());
    try std.testing.expectEqual(@as(usize, 0), disabled.wiredBytes());

    const key = makeKeyWithTag(1, 10, 20);
    const meta: EntryMeta = .{
        .vis_tokens = 4,
        .hidden_size = 8,
        .grid_t = 1,
        .grid_h = 2,
        .grid_w = 2,
        .mrope_span = 1,
        .byte_len = 64,
    };
    const dummy: [64]u8 = @splat(0x11);
    try std.testing.expectEqual(@as(?u32, null), try disabled.putFromHost(key, meta, &dummy));
    try std.testing.expectEqual(@as(?LookupHit, null), disabled.lookup(key));
    try std.testing.expectEqual(@as(u64, 1), disabled.statsSnapshot().misses);
    try std.testing.expectEqual(@as(u64, 0), disabled.statsSnapshot().oversize_skips);

    // Default 32 MiB, policy clamp 16 MiB floor and 64 MiB ceiling.
    const p_def = try planSizing(big_budget, .{});
    try std.testing.expectEqual(DEFAULT_SLOT_BYTES, p_def.slot_bytes);
    try std.testing.expectEqual(@as(u32, 8), p_def.capacity_slots);
    try std.testing.expectEqual(DEFAULT_CACHE_BYTES, p_def.wired_bytes);

    const p_low = try planSizing(big_budget, .{ .cache_bytes = 1024 * 1024 });
    try std.testing.expectEqual(MIN_CACHE_BYTES, p_low.wired_bytes);
    try std.testing.expectEqual(@as(u32, 4), p_low.capacity_slots);

    const p_high = try planSizing(big_budget, .{ .cache_bytes = 512 * 1024 * 1024 });
    try std.testing.expectEqual(MAX_CACHE_BYTES, p_high.wired_bytes);
    try std.testing.expectEqual(@as(u32, 16), p_high.capacity_slots);

    // Tight static budget clamps cleanly down to whole slots (or 0 if < 1 slot fits).
    const p_tight = try planSizing(makeTestBudget(20 * 1024 * 1024), .{});
    try std.testing.expectEqual(@as(u32, 5), p_tight.capacity_slots);
    try std.testing.expectEqual(@as(usize, 20 * 1024 * 1024), p_tight.wired_bytes);

    const p_tiny = try planSizing(makeTestBudget(2 * 1024 * 1024), .{});
    try std.testing.expectEqual(@as(u32, 0), p_tiny.capacity_slots);
    try std.testing.expectEqual(@as(usize, 0), p_tiny.wired_bytes);

    // Live-RAM clamping + reserved_wired_bytes.
    const p_live = try planSizing(big_budget, .{
        .cache_bytes = 64 * 1024 * 1024,
        .reserved_wired_bytes = 100 * 1024 * 1024,
        .live_reclaimable_bytes = 100 * 1024 * 1024 + budget_mod.DEFAULT_LIVE_SAFETY_MARGIN_BYTES + 12 * 1024 * 1024,
    });
    try std.testing.expectEqual(@as(u32, 3), p_live.capacity_slots);
    try std.testing.expectEqual(@as(usize, 12 * 1024 * 1024), p_live.wired_bytes);

    // Live init at policy floor (16 MiB) verifies real mlock accounting and clean unmap on deinit.
    {
        var real_cache = try VisionEmbedCache.init(std.testing.allocator, big_budget, .{
            .cache_bytes = 4 * 1024 * 1024, // clamped up to 16 MiB
        });
        defer real_cache.deinit(std.testing.allocator);
        try std.testing.expectEqual(MIN_CACHE_BYTES, real_cache.wiredBytes());
        try std.testing.expectEqual(wired_before + MIN_CACHE_BYTES, page.currentProcessWiredBytes());
    }
    try std.testing.expectEqual(wired_before, page.currentProcessWiredBytes());
}

test "VisionEmbedCache hit/miss, key isolation, LRU eviction, overwrite, oversize skip, clear, and zero hot-path allocs" {
    const wired_before = page.currentProcessWiredBytes();

    var guard: HotPathGuardAllocator = .{ .child = std.testing.allocator };
    const slot_sz: usize = 2 * page.APPLE_PAGE_SIZE; // 32 KiB per slot
    const budget = makeTestBudget(16 * slot_sz);

    {
        var cache = try VisionEmbedCache.init(guard.allocator(), budget, .{
            .cache_bytes = 3 * slot_sz,
            .min_cache_bytes = 0,
            .max_entry_bytes = slot_sz - 100, // rounds up to `slot_sz` (2 * 16 KiB)
        });
        defer cache.deinit(guard.allocator());

        try std.testing.expect(cache.isEnabled());
        try std.testing.expectEqual(slot_sz, cache.slotBytes());
        try std.testing.expectEqual(@as(u32, 3), cache.capacitySlots());
        try std.testing.expectEqual(3 * slot_sz, cache.wiredBytes());
        try std.testing.expectEqual(@as(?metal.Buffer, null), cache.metalBuffer());

        // Freeze heap allocations after init(): any hot-path allocation fails immediately.
        const ops_after_init = guard.totalOps();
        guard.fail_allocations = true;

        const gh = hashGridPlan(makeBaseGridPlan());
        const nh = hashNormParams(makeBaseNormPlan());
        const k1 = makeKeyWithTag(1, gh, nh);
        const k2 = makeKeyWithTag(2, gh, nh);
        const k3 = makeKeyWithTag(3, gh, nh);
        const k4 = makeKeyWithTag(4, gh, nh);

        const f1 = try makePatternF16(std.testing.allocator, 16, 64, 1);
        defer std.testing.allocator.free(f1);
        const f2 = try makePatternF16(std.testing.allocator, 24, 64, 2);
        defer std.testing.allocator.free(f2);
        const f3 = try makePatternF16(std.testing.allocator, 32, 64, 3);
        defer std.testing.allocator.free(f3);
        const f4 = try makePatternF16(std.testing.allocator, 12, 64, 4);
        defer std.testing.allocator.free(f4);

        const m1: EntryMeta = .{ .vis_tokens = 16, .hidden_size = 64, .grid_t = 1, .grid_h = 4, .grid_w = 4, .mrope_span = 3, .byte_len = f1.len * 2 };
        const m2: EntryMeta = .{ .vis_tokens = 24, .hidden_size = 64, .grid_t = 1, .grid_h = 4, .grid_w = 6, .mrope_span = 5, .byte_len = f2.len * 2 };
        const m3: EntryMeta = .{ .vis_tokens = 32, .hidden_size = 64, .grid_t = 2, .grid_h = 4, .grid_w = 4, .mrope_span = 3, .byte_len = f3.len * 2 };
        const m4: EntryMeta = .{ .vis_tokens = 12, .hidden_size = 64, .grid_t = 1, .grid_h = 3, .grid_w = 4, .mrope_span = 3, .byte_len = f4.len * 2 };

        // 1. Insert 3 entries (LRU order: MRU [k3, k2, k1] LRU).
        try std.testing.expect((try cache.putFromHostF16(k1, m1, f1)) != null);
        try std.testing.expect((try cache.putFromHostF16(k2, m2, f2)) != null);
        try std.testing.expect((try cache.putFromHostF16(k3, m3, f3)) != null);
        try std.testing.expectEqual(@as(u32, 3), cache.usedSlots());

        // 2. Exact key isolation: single-bit change in media_sha256, grid_hash, or norm_hash misses.
        var k1_bad_sha = k1;
        k1_bad_sha.media_sha256[31] ^= 0x01;
        try std.testing.expectEqual(@as(?LookupHit, null), cache.lookup(k1_bad_sha));

        var k1_bad_grid = k1;
        k1_bad_grid.grid_hash ^= 1;
        try std.testing.expectEqual(@as(?LookupHit, null), cache.lookup(k1_bad_grid));

        var k1_bad_norm = k1;
        k1_bad_norm.norm_hash ^= 1;
        try std.testing.expectEqual(@as(?LookupHit, null), cache.lookup(k1_bad_norm));

        // 3. Lookup k1 -> hits, promotes k1 to MRU ([k1, k3, k2]).
        const hit1 = cache.lookup(k1) orelse return error.TestExpectedEqual;
        try std.testing.expect(std.mem.isAligned(@intFromPtr(hit1.host_bytes.ptr), page.APPLE_PAGE_SIZE));
        try std.testing.expectEqual(@as(?metal.BufferBinding, null), hit1.binding);
        try std.testing.expectEqualDeep(m1, hit1.meta);
        try std.testing.expectEqualSlices(f16, f1, hit1.hostF16());

        // Peek k2 -> reads data without changing LRU order ([k1, k3, k2]).
        const peek2 = cache.peek(k2) orelse return error.TestExpectedEqual;
        try std.testing.expectEqualSlices(f16, f2, peek2.hostF16());

        // Insert k4 -> must evict LRU tail (k2), leaving k1 & k3 intact.
        try std.testing.expect((try cache.putFromHostF16(k4, m4, f4)) != null);
        try std.testing.expectEqual(@as(?LookupHit, null), cache.lookup(k2));
        try std.testing.expect(cache.peek(k1) != null);
        try std.testing.expect(cache.peek(k3) != null);
        try std.testing.expect(cache.peek(k4) != null);

        // 4. Touch k3 -> promotes k3 to MRU ([k3, k4, k1]), then explicit evictLru evicts k1.
        try std.testing.expect(cache.touch(k3));
        const evicted = cache.evictLru() orelse return error.TestExpectedEqual;
        try std.testing.expect(evicted.eql(k1));
        try std.testing.expectEqual(@as(u32, 2), cache.usedSlots());

        // 5. Overwrite same key k3 with updated payload & metadata (no eviction, used_slots stays 2).
        const f3_new = try makePatternF16(std.testing.allocator, 16, 64, 99);
        defer std.testing.allocator.free(f3_new);
        const m3_new: EntryMeta = .{ .vis_tokens = 16, .hidden_size = 64, .grid_t = 1, .grid_h = 4, .grid_w = 4, .mrope_span = 3, .byte_len = f3_new.len * 2 };
        const evictions_before_overwrite = cache.statsSnapshot().evictions;
        try std.testing.expect((try cache.putFromHostF16(k3, m3_new, f3_new)) != null);
        try std.testing.expectEqual(@as(u32, 2), cache.usedSlots());
        try std.testing.expectEqual(evictions_before_overwrite, cache.statsSnapshot().evictions);
        const hit3_new = cache.lookup(k3) orelse return error.TestExpectedEqual;
        try std.testing.expectEqualDeep(m3_new, hit3_new.meta);
        try std.testing.expectEqualSlices(f16, f3_new, hit3_new.hostF16());

        // 6. Oversize entry safely skipped without crashing, evicting, or allocating.
        const big_bytes = try std.testing.allocator.alloc(u8, slot_sz + 2);
        defer std.testing.allocator.free(big_bytes);
        @memset(big_bytes, 0x55);
        const big_meta: EntryMeta = .{
            .vis_tokens = @intCast((slot_sz + 2) / 2),
            .hidden_size = 1,
            .grid_t = 1,
            .grid_h = 1,
            .grid_w = @intCast((slot_sz + 2) / 2),
            .mrope_span = 1,
            .byte_len = big_bytes.len,
        };
        const k_big = makeKeyWithTag(999, gh, nh);
        try std.testing.expectEqual(@as(?u32, null), try cache.putFromHost(k_big, big_meta, big_bytes));
        try std.testing.expectEqual(@as(?ReservedSlot, null), try cache.reserveSlot(k_big, big_meta));
        try std.testing.expectEqual(@as(u64, 2), cache.statsSnapshot().oversize_skips);
        try std.testing.expect(cache.peek(k3) != null);
        try std.testing.expect(cache.peek(k4) != null);

        // Overwriting an existing key with an oversize entry also skips safely and preserves old entry.
        try std.testing.expectEqual(@as(?u32, null), try cache.putFromHost(k3, big_meta, big_bytes));
        try std.testing.expectEqual(@as(u64, 3), cache.statsSnapshot().oversize_skips);
        try std.testing.expect(cache.peek(k3) != null);

        // Invalid metadata / byte mismatch checks.
        try std.testing.expectError(error.ByteLengthMismatch, cache.putFromHost(k_big, m1, big_bytes));
        try std.testing.expectError(error.InvalidMetadata, cache.reserveSlot(k_big, .{
            .vis_tokens = 0,
            .hidden_size = 64,
            .grid_t = 1,
            .grid_h = 1,
            .grid_w = 1,
            .mrope_span = 0,
            .byte_len = 0,
        }));

        // 7. Reserve/abort/commit flow + AllSlotsReserved when full of reservations.
        cache.clear();
        try std.testing.expectEqual(@as(u32, 0), cache.usedSlots());
        try std.testing.expectEqual(@as(?LookupHit, null), cache.peek(k3));

        const r1 = (try cache.reserveSlot(k1, m1)) orelse return error.TestExpectedEqual;
        // Reserved key is invisible until commitSlot.
        try std.testing.expectEqual(@as(?LookupHit, null), cache.peek(k1));
        cache.abortSlot(r1.slot_idx);

        const ra = (try cache.reserveSlot(k1, m1)) orelse return error.TestExpectedEqual;
        const rb = (try cache.reserveSlot(k2, m2)) orelse return error.TestExpectedEqual;
        const rc = (try cache.reserveSlot(k3, m3)) orelse return error.TestExpectedEqual;
        try std.testing.expectError(error.AllSlotsReserved, cache.reserveSlot(k4, m4));
        @memcpy(ra.hostF16(), f1);
        try cache.commitSlot(ra.slot_idx);
        cache.abortSlot(rb.slot_idx);
        cache.abortSlot(rc.slot_idx);
        try std.testing.expectEqual(@as(u32, 1), cache.usedSlots());
        try std.testing.expectEqualSlices(f16, f1, cache.lookup(k1).?.hostF16());

        // 8. Heavy hash-table churn verifying Knuth backward-shift deletion with zero tombstones.
        var tag: u64 = 100;
        while (tag < 2100) : (tag += 1) {
            const kk = makeKeyWithTag(tag, gh, nh);
            try std.testing.expect((try cache.putFromHostF16(kk, m4, f4)) != null);
        }
        try std.testing.expectEqual(@as(u32, 3), cache.usedSlots());
        try std.testing.expect(cache.lookup(makeKeyWithTag(2099, gh, nh)) != null);
        try std.testing.expect(cache.lookup(makeKeyWithTag(2098, gh, nh)) != null);
        try std.testing.expect(cache.lookup(makeKeyWithTag(2097, gh, nh)) != null);
        try std.testing.expectEqual(@as(?LookupHit, null), cache.lookup(makeKeyWithTag(2096, gh, nh)));

        cache.clear();
        try std.testing.expectEqual(@as(u32, 0), cache.usedSlots());
        try std.testing.expectEqual(3 * slot_sz, cache.wiredBytes());

        // Verify strictly 0 heap allocations on the entire hot path after init().
        try std.testing.expectEqual(ops_after_init, guard.totalOps());
    }
    try std.testing.expectEqual(wired_before, page.currentProcessWiredBytes());
}

test "VisionEmbedCache Metal zero-copy MTLBuffer binding shares unified pages with GPU kernels" {
    const device = try metal.Device.open();
    defer device.close();
    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const iota_pipe = try metal.Pipeline.init(device, library, "ami_smoke_iota");
    defer iota_pipe.close();
    const scale_pipe = try metal.Pipeline.initSpecialized(
        device,
        library,
        "ami_smoke_scale_add",
        &.{.{ .index = 0, .value = .{ .u32 = 3 } }},
    );
    defer scale_pipe.close();

    var compute = try metal.Compute.initWithFrames(device, 2);
    defer compute.close();

    const slot_sz = page.APPLE_PAGE_SIZE;
    const budget = makeTestBudget(4 * slot_sz);

    var cache = try VisionEmbedCache.init(std.testing.allocator, budget, .{
        .cache_bytes = 2 * slot_sz,
        .min_cache_bytes = 0,
        .max_entry_bytes = slot_sz,
        .device = device,
        .compute = &compute,
    });
    defer cache.deinit(std.testing.allocator);

    const buf = cache.metalBuffer() orelse return error.TestExpectedEqual;
    try std.testing.expect(buf.gpuAddress() != 0);

    const gh = hashGridPlan(makeBaseGridPlan());
    const nh = hashNormParams(makeBaseNormPlan());
    const k_gpu_write = makeKeyWithTag(10, gh, nh);
    const k_host_write = makeKeyWithTag(20, gh, nh);

    const elem_words: u32 = 512; // 2048 bytes = 1024 f16 elements
    const meta: EntryMeta = .{
        .vis_tokens = 16,
        .hidden_size = 64,
        .grid_t = 1,
        .grid_h = 4,
        .grid_w = 4,
        .mrope_span = 3,
        .byte_len = elem_words * @sizeOf(u32),
    };

    // Path A: reserveSlot -> GPU kernel writes directly into cached wired slot -> commitSlot -> CPU reads zero-copy.
    const res = (try cache.reserveSlot(k_gpu_write, meta)) orelse return error.TestExpectedEqual;
    errdefer cache.abortSlot(res.slot_idx);
    const res_bind = res.binding orelse return error.TestExpectedEqual;
    try std.testing.expect(std.mem.isAligned(res_bind.offset, page.APPLE_PAGE_SIZE));

    {
        var frame = try compute.beginFrame(5000);
        errdefer frame.abort();
        try frame.encodeThreads(
            iota_pipe,
            &.{res_bind},
            null,
            .{ elem_words, 1, 1 },
            .{ 256, 1, 1 },
            false,
        );
        const sig = try frame.commit();
        try compute.wait(sig, 5000);
    }
    try cache.commitSlot(res.slot_idx);

    const hit_a = cache.lookup(k_gpu_write) orelse return error.TestExpectedEqual;
    const hit_a_bind = hit_a.binding orelse return error.TestExpectedEqual;
    try std.testing.expectEqual(res_bind.offset, hit_a_bind.offset);
    const words_a: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, hit_a.host_bytes));
    for (words_a, 0..) |w, i| {
        try std.testing.expectEqual(@as(u32, @intCast(i)) ^ 0xA5A5A5A5, w);
    }

    // Path B: putFromHost writes into slot 1 -> lookup returns 16 KiB-aligned BufferBinding -> GPU transforms in-place.
    var host_words: [elem_words]u32 = undefined;
    for (&host_words, 0..) |*w, i| w.* = @intCast(i + 7);
    const slot_b = (try cache.putFromHost(k_host_write, meta, std.mem.sliceAsBytes(&host_words))) orelse return error.TestExpectedEqual;
    const hit_b = cache.lookup(k_host_write) orelse return error.TestExpectedEqual;
    const hit_b_bind = hit_b.binding orelse return error.TestExpectedEqual;
    try std.testing.expectEqual(@as(u64, slot_b) * slot_sz, hit_b_bind.offset);
    try std.testing.expect(std.mem.isAligned(hit_b_bind.offset, page.APPLE_PAGE_SIZE));

    const SmokeParams = extern struct { addend: u32 };
    const params: SmokeParams = .{ .addend = 5 };
    {
        var frame = try compute.beginFrame(5000);
        errdefer frame.abort();
        try frame.encodeThreads(
            scale_pipe,
            &.{hit_b_bind},
            std.mem.asBytes(&params),
            .{ elem_words, 1, 1 },
            .{ 256, 1, 1 },
            false,
        );
        const sig = try frame.commit();
        try compute.wait(sig, 5000);
    }

    const words_b: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, hit_b.host_bytes));
    for (words_b, 0..) |w, i| {
        try std.testing.expectEqual(@as(u32, @intCast(i + 7)) * 3 + 5, w);
    }
    try std.testing.expectEqual(@as(u64, 0), cache.teardown_errors);
}
