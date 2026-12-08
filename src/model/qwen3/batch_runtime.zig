//! Continuous-batching runtime (`C14`), shared `PrefixCache` CoW (`R8`),
//! ChatML boundary checkpoints (`C15`), tiered retired `q8` KV (`R5`), and
//! multi-LoRA batch dispatch (`W19`) for `Qwen3Model`.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const arena_mod = @import("../../mem/arena.zig");
const amf = @import("../../format/amf.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const sysinfo = @import("../../platform/sysinfo.zig");
const vmstat = @import("../../platform/vmstat.zig");
const accept_mod = @import("../../spec/accept.zig");
const prefix_cache_mod = @import("../../mem/prefix_cache.zig");
const batch_sched = @import("../../runtime/batch_scheduler.zig");
const lora = @import("../lora.zig");
const config_loader = @import("config_loader.zig");
const GpuPrefillMode = config_loader.GpuPrefillMode;
const StepError = config_loader.StepError;
const Qwen3Model = config_loader.Qwen3Model;
const gpu_ane_exec = @import("gpu_ane_exec.zig");
const sme2_lora = @import("sme2_lora.zig");
const batch_slot_common = @import("../batch_slot_common.zig");

pub const BatchRuntimeConfig = struct {
    /// Maximum active concurrent request slots (`1..=batch_sched.MAX_BATCH_SLOTS`).
    max_slots: u32 = 8,
    /// Maximum cached `chunk_tokens` (`512`-token) full/tail blocks in `PrefixCache`
    /// (`0` disables `R8` shared prefix caching).
    prefix_cache_chunks: u32 = 0,
    /// Optional `R5` per-slot group-64 `q8` retirement threshold (`0` disables retirement).
    kv_retire_q8_after_chunks: u32 = 0,
    /// Optional explicit total physical `IOSurface` chunk groups across all slots + prefix cache
    /// (`0` auto-sizes within remaining wired budget).
    kv_pool_chunk_groups: u32 = 0,
    /// Optional explicit wired budget override (defaults to `Budget.fromHost`).
    budget_override: ?budget_mod.Budget = null,
    /// M6.8 (`G15`): GPU prefill mode (`null` inherits `model.gpu_prefill_mode`, default `.wide`).
    gpu_prefill_mode: ?GpuPrefillMode = null,
    /// M6.8 (`P1-B`): Reject startup with `error.ExceedsLiveZeroSwapRam` if required runtime
    /// wired bytes exceed live zero-swap reclaimable RAM minus `live_safety_margin_bytes`.
    strict_live_ram: bool = false,
    /// M6.8 (`P1-B`): Safety margin subtracted from live reclaimable RAM (default 512 MiB).
    live_safety_margin_bytes: u64 = budget_mod.DEFAULT_LIVE_SAFETY_MARGIN_BYTES,
    /// Optional synthetic live zero-swap RAM override for deterministic tests.
    live_reclaimable_override: ?u64 = null,
    /// M9.22 (`R10`): Optional directory for NVMe `DiskPrefixCache` (`null` disables SSD prefix spill/reload).
    disk_prefix_cache_dir: ?[]const u8 = null,
    /// M9.22 (`R10` `L2`): Maximum `.amkvc` directory size in bytes before oldest-`mtime` eviction (`4 GiB` default).
    disk_prefix_max_dir_bytes: u64 = 4 * 1024 * 1024 * 1024,
    /// M9.22 (`R10` `L3`): SSD persistence durability mode (`.best_effort` default vs `.full_fsync`).
    disk_prefix_durability: prefix_cache_mod.DurabilityMode = .best_effort,
    /// M9.22 (`R10` `E1`): SARIA selective SSD spill admission policy.
    disk_prefix_saria: prefix_cache_mod.SariaAdmissionConfig = .{},
};

pub const BatchRuntimeStats = struct {
    max_slots: u32,
    pool_chunk_groups: u32,
    pool_free_groups: u32,
    prefix_cache_capacity: u32,
    prefix_cache_live_entries: u32,
    prefix_cache_pinned_entries: u32,
    prefix_hits: u64,
    prefix_hit_tokens: u64,
    prefix_cow_copies: u64,
    boundary_hits: u64,
    evict_first_evictions: u64,
    kv_retire_events: u64,
    decode_batch_steps: u64,
    decode_batch_tokens: u64,
    total_wired_bytes: u64,
    live_admission: budget_mod.LiveAdmissionPlan,
    disk_prefix_stats: ?prefix_cache_mod.DiskPrefixStats,
};

pub const BatchRuntimeError = error{
    InvalidConfig,
    TreeNotEnabled,
    BudgetExceeded,
    OutOfMemory,
} || sysinfo.Error || vmstat.Error || budget_mod.PlanError || arena_mod.WiredArena.InitError ||
    arena_mod.WiredArena.AllocError || metal.WrapError || metal.Error ||
    attention.RetiredKvQ8PoolError || prefix_cache_mod.Error || prefix_cache_mod.DiskPrefixError;

const NONE_GROUP: u32 = batch_slot_common.NONE_GROUP;

const BatchSlotState = struct {
    in_use: bool = false,
    seq_len: u32 = 0,
    matched_prefix_tokens: u32 = 0,
    prefix_cached_full_chunks: u32 = 0,
    last_cached_parent_id: u32 = prefix_cache_mod.NONE_ID,
    num_retired_chunks: u32 = 0,
    pinned_full_count: u32 = 0,
    /// `[max_chunks]` physical chunk group ID for chunk `c` (`NONE_GROUP` if unallocated/retired).
    chunk_group_ids: []u32 = &.{},
    /// `[max_chunks]` true iff chunk `c` is owned read-only by `PrefixCache` (pinned).
    chunk_is_shared: []bool = &.{},
    /// `[max_chunks]` `PrefixCache` entry IDs pinned by this slot.
    pinned_full_ids: []u32 = &.{},
    /// `[max_retired_per_slot]` true iff retired slot `r` is owned by `PrefixCache`.
    retired_is_shared: []bool = &.{},
    /// `[max_seq_len]` wired prompt token history for exact `PrefixCache` insertion (`0` alloc).
    prompt_tokens: []u32 = &.{},
    /// Active `W19` LoRA adapter slot bound to this request slot (`lora.NO_ADAPTER` for base).
    lora_slot: u32 = lora.NO_ADAPTER,
    /// Monotonic generation tag paired with `lora_slot` to prevent ABA aliasing (`F22.1`).
    lora_generation: u64 = 0,
    /// True iff this batch slot currently holds a pin refcount in `LoraRegistry` (`F22.1`).
    lora_pinned: bool = false,
};

/// Preallocated zero-allocation continuous-batching (`C14`), shared `PrefixCache` (`R8`),
/// and optional retired `q8` KV (`R5`) runtime attached to a loaded `Qwen3Model`.
///
/// Advances `B` (`1 <= B <= max_slots`) concurrent decode requests in ONE batched
/// `M = B` GPU/SME2 forward pass per iteration (`encodeBatchQkNormRopeKvWrite`,
/// `encodeBatchGqaDecodeAttn`, CSR-deduplicated MoE / batched Dense FFN, batched
/// `lm_head`, and isolated per-slot `D11` `RequestRng` sampling) with `0` dynamic
/// heap allocations on the hot path.
pub const Qwen3BatchRuntime = struct {
    model: *Qwen3Model,
    max_slots: u32,
    max_chunks: u32,
    active_per_slot: u32,
    max_retired_per_slot: u32,
    kv_retire_after_chunks: u32,
    pool_chunk_groups: u32,
    total_wired_bytes: u64,

    batch_arena: arena_mod.WiredArena,
    batch_buf: metal.Buffer,

    /// Flat `[pool_chunk_groups * num_layers * 2]` IOSurface `RGBA16Float` KV tiles.
    pool_tiles: []metal.KvTile,
    pool_free_stack: []u32,
    pool_free_top: u32,

    /// Per-layer `[max_slots * active_per_slot]` active `KvTilePair` table base offset.
    layer_kv_tiles_base_off: u64,
    layer_kv_tiles_stride_bytes: u64,
    layer_kv_tiles_host: []attention.KvTilePair,

    /// Per-layer `[max_slots * max_retired_per_slot]` retired `q8` ID table base offset.
    layer_retired_ids_base_off: u64,
    layer_retired_ids_stride_bytes: u64,
    layer_retired_ids_host: []u32,

    /// Per-layer `[max_slots]` `BatchKvWriteSlot` upload descriptors.
    layer_write_slots_base_off: u64,
    layer_write_slots_stride_bytes: u64,
    layer_write_slots_host: []attention.BatchKvWriteSlot,

    /// Per-layer `[max_slots]` `BatchGqaSlotDesc` upload descriptors.
    layer_gqa_descs_base_off: u64,
    layer_gqa_descs_stride_bytes: u64,
    layer_gqa_descs_host: []attention.BatchGqaSlotDesc,

    gqa_batch_scratch_bind: metal.BufferBinding,
    retired_pool: ?attention.RetiredKvQ8Pool,
    prefix_cache: ?prefix_cache_mod.PrefixCache,
    disk_prefix_cache: ?prefix_cache_mod.DiskPrefixCache = null,
    disk_kv_pack_buf: []align(page.APPLE_PAGE_SIZE) u8 = &.{},
    disk_fp16_kv_bytes_per_layer: u32 = 0,
    disk_q8_kv_bytes_per_layer: u32 = 0,
    disk_estimated_fp16_artifact_bytes: u64 = 0,
    disk_estimated_q8_artifact_bytes: u64 = 0,
    last_disk_prefix_stats: ?prefix_cache_mod.DiskPrefixStats = null,

    slots: []BatchSlotState,
    scratch_handles: []prefix_cache_mod.KvBlockHandle,
    scratch_evicted_handles: []prefix_cache_mod.KvBlockHandle,
    p_res: []f32,

    // Telemetry & M6.8 state
    gpu_prefill_mode: GpuPrefillMode,
    live_admission: budget_mod.LiveAdmissionPlan,
    prefix_hits: u64 = 0,
    prefix_hit_tokens: u64 = 0,
    prefix_cow_copies: u64 = 0,
    kv_retire_events: u64 = 0,
    decode_batch_steps: u64 = 0,
    decode_batch_tokens: u64 = 0,
    teardown_recovery_errors: u64 = 0,
    last_teardown_error: ?anyerror = null,
    prefix_cow_errors: u64 = 0,
    last_prefix_cow_error: ?anyerror = null,
    /// Optional non-owning `W19` multi-LoRA registry shared across concurrent batch slots.
    lora_registry: ?*lora.LoraRegistry = null,

    pub fn init(
        allocator: std.mem.Allocator,
        model: *Qwen3Model,
        cfg: BatchRuntimeConfig,
    ) BatchRuntimeError!Qwen3BatchRuntime {
        if (cfg.max_slots == 0 or cfg.max_slots > batch_sched.MAX_BATCH_SLOTS) {
            return error.InvalidConfig;
        }
        const needed_tree: u32 = @max(cfg.max_slots, 2);
        if (model.max_tree_nodes < needed_tree) {
            return error.TreeNotEnabled;
        }
        const eff_gpu_prefill_mode: GpuPrefillMode = cfg.gpu_prefill_mode orelse model.gpu_prefill_mode;

        const num_layers: usize = model.layers.len;
        const max_chunks: u32 = model.num_chunks;
        const retire_after: u32 = cfg.kv_retire_q8_after_chunks;
        const use_retired_q8 = (retire_after > 0 and max_chunks > retire_after);
        if (use_retired_q8 and (model.config.head_dim % attention.KV_Q8_GROUP_SIZE) != 0) {
            return error.InvalidConfig;
        }

        const active_per_slot: u32 = if (use_retired_q8)
            @min(max_chunks, @max(retire_after, 2))
        else
            max_chunks;
        const max_retired_per_slot: u32 = if (use_retired_q8) max_chunks - retire_after else 0;

        const facts = try sysinfo.Facts.read();
        const dev_info = try model.device.info();
        const wired_budget = cfg.budget_override orelse budget_mod.Budget.fromHost(facts, dev_info, .{});

        // Compute core (non-prefix-cache) `batch_arena` bytes and per-chunk-group KV bytes first
        // so `P1-B` live non-anonymous RAM admission can softly auto-scale optional `PrefixCache`
        // chunks when live zero-swap headroom is tighter than static headroom.
        const layer_kv_tiles_stride_bytes: usize = amf.align64(
            @as(usize, cfg.max_slots) * @as(usize, active_per_slot) * @sizeOf(attention.KvTilePair),
        );
        const layer_retired_ids_stride_bytes: usize = if (use_retired_q8)
            amf.align64(@as(usize, cfg.max_slots) * @as(usize, max_retired_per_slot) * @sizeOf(u32))
        else
            0;
        const layer_write_slots_stride_bytes: usize = amf.align64(
            @as(usize, cfg.max_slots) * @sizeOf(attention.BatchKvWriteSlot),
        );
        const layer_gqa_descs_stride_bytes: usize = amf.align64(
            @as(usize, cfg.max_slots) * @sizeOf(attention.BatchGqaSlotDesc),
        );
        const gqa_batch_layout = attention.gqaBatchScratchLayout(
            cfg.max_slots,
            model.config.num_attention_heads,
            model.config.head_dim,
            attention.MAX_SPLITS,
        );
        const prompt_hist_bytes: usize = amf.align64(
            @as(usize, cfg.max_slots) * @as(usize, model.max_seq_len) * @sizeOf(u32),
        );
        const kv_tile_rows: u32 = model.config.num_key_value_heads * model.chunk_tokens;
        const kv_tile_alloc_bytes: u64 = try page.alignUp(
            @as(usize, kv_tile_rows) * model.config.head_dim * @sizeOf(f16),
        );
        const bytes_per_group: u64 = @as(u64, num_layers) * 2 * kv_tile_alloc_bytes;

        const base_retired_spec: attention.RetiredKvQ8PoolSpec = .{
            .num_kv_heads = model.config.num_key_value_heads,
            .head_dim = model.config.head_dim,
            .chunk_tokens = model.chunk_tokens,
            .max_chunks = if (use_retired_q8) @as(u32, @intCast(num_layers)) * (cfg.max_slots * max_retired_per_slot) else 1,
        };
        const base_retired_bytes: usize = if (use_retired_q8)
            try attention.RetiredKvQ8Pool.requiredArenaBytes(base_retired_spec)
        else
            0;
        const base_arena_raw: usize =
            base_retired_bytes +
            num_layers * layer_kv_tiles_stride_bytes +
            num_layers * layer_retired_ids_stride_bytes +
            num_layers * layer_write_slots_stride_bytes +
            num_layers * layer_gqa_descs_stride_bytes +
            amf.align64(gqa_batch_layout.total_bytes) +
            prompt_hist_bytes +
            8 * page.APPLE_PAGE_SIZE;
        const base_arena_bytes: u64 = try page.alignUp(base_arena_raw);
        const min_req_groups: u32 = if (cfg.kv_pool_chunk_groups > 0) cfg.kv_pool_chunk_groups else cfg.max_slots;
        const required_runtime_bytes: u64 = base_arena_bytes + @as(u64, min_req_groups) * bytes_per_group;

        const req_pc_spec: prefix_cache_mod.PrefixCacheSpec = .{
            .max_entries = if (cfg.prefix_cache_chunks > 0) cfg.prefix_cache_chunks else 1,
            .block_tokens = model.chunk_tokens,
            .num_kv_layers = @intCast(num_layers),
        };
        const req_pc_meta_bytes: u64 = if (cfg.prefix_cache_chunks > 0)
            try prefix_cache_mod.PrefixCache.requiredBytes(req_pc_spec)
        else
            0;
        const req_pc_retired_bytes: u64 = if (use_retired_q8 and cfg.prefix_cache_chunks > 0) blk: {
            const full_spec: attention.RetiredKvQ8PoolSpec = .{
                .num_kv_heads = model.config.num_key_value_heads,
                .head_dim = model.config.head_dim,
                .chunk_tokens = model.chunk_tokens,
                .max_chunks = @as(u32, @intCast(num_layers)) * (cfg.max_slots * max_retired_per_slot + cfg.prefix_cache_chunks),
            };
            break :blk (try attention.RetiredKvQ8Pool.requiredArenaBytes(full_spec)) -| base_retired_bytes;
        } else 0;
        const optional_pc_bytes: u64 = if (cfg.prefix_cache_chunks > 0)
            req_pc_meta_bytes + req_pc_retired_bytes + @as(u64, cfg.prefix_cache_chunks) * bytes_per_group
        else
            0;

        const already_wired: u64 = if (wired_budget.enforce_process_ledger)
            @max(budget_mod.currentProcessWiredBytes(), model.totalWiredBytes())
        else
            model.totalWiredBytes();
        if (already_wired > wired_budget.limit_bytes) return error.BudgetExceeded;
        const rem_limit_raw: u64 = wired_budget.limit_bytes - already_wired;
        const rem_budget: budget_mod.Budget = .{
            .limit_bytes = rem_limit_raw - (rem_limit_raw % page.APPLE_PAGE_SIZE),
            .binding_limit = wired_budget.binding_limit,
            .raw_limit_bytes = rem_limit_raw,
        };
        const live_reclaimable_bytes: u64 = cfg.live_reclaimable_override orelse
            (try vmstat.Snapshot.capture()).liveZeroSwapReclaimableBytes();
        const live_admission = try rem_budget.planWithLiveRam(
            required_runtime_bytes,
            optional_pc_bytes,
            live_reclaimable_bytes,
            .{
                .live_safety_margin_bytes = cfg.live_safety_margin_bytes,
                .strict_live_ram = cfg.strict_live_ram,
            },
        );
        const eff_prefix_cache_chunks: u32 = if (cfg.prefix_cache_chunks > 0 and live_admission.cache_scaled_down) blk: {
            const unit_bytes: usize = @intCast(@max(@as(u64, 1), optional_pc_bytes / cfg.prefix_cache_chunks));
            break :blk @intCast(budget_mod.scaleOptionalCount(
                cfg.prefix_cache_chunks,
                unit_bytes,
                live_admission.granted_optional_cache_bytes,
                0,
            ));
        } else cfg.prefix_cache_chunks;

        const retired_pool_chunks: u32 = if (use_retired_q8)
            @as(u32, @intCast(num_layers)) * (cfg.max_slots * max_retired_per_slot + eff_prefix_cache_chunks)
        else
            1;
        const retired_pool_spec: attention.RetiredKvQ8PoolSpec = .{
            .num_kv_heads = model.config.num_key_value_heads,
            .head_dim = model.config.head_dim,
            .chunk_tokens = model.chunk_tokens,
            .max_chunks = retired_pool_chunks,
        };
        const retired_pool_bytes: usize = if (use_retired_q8)
            try attention.RetiredKvQ8Pool.requiredArenaBytes(retired_pool_spec)
        else
            0;
        const pc_spec: prefix_cache_mod.PrefixCacheSpec = .{
            .max_entries = if (eff_prefix_cache_chunks > 0) eff_prefix_cache_chunks else 1,
            .block_tokens = model.chunk_tokens,
            .num_kv_layers = @intCast(num_layers),
        };
        const pc_bytes: usize = if (eff_prefix_cache_chunks > 0)
            try prefix_cache_mod.PrefixCache.requiredBytes(pc_spec)
        else
            0;

        const arena_raw: usize =
            retired_pool_bytes +
            pc_bytes +
            num_layers * layer_kv_tiles_stride_bytes +
            num_layers * layer_retired_ids_stride_bytes +
            num_layers * layer_write_slots_stride_bytes +
            num_layers * layer_gqa_descs_stride_bytes +
            amf.align64(gqa_batch_layout.total_bytes) +
            prompt_hist_bytes +
            8 * page.APPLE_PAGE_SIZE;
        const batch_arena_bytes = try page.alignUp(arena_raw);

        // Size shared IOSurface chunk group pool within remaining wired budget.
        const desired_groups: u32 = if (cfg.kv_pool_chunk_groups > 0)
            cfg.kv_pool_chunk_groups
        else
            cfg.max_slots * active_per_slot + eff_prefix_cache_chunks;

        const base_used: u64 = already_wired + batch_arena_bytes;
        if (base_used + @as(u64, cfg.max_slots) * bytes_per_group > wired_budget.limit_bytes) {
            return error.BudgetExceeded;
        }
        // Bound default shared IOSurface pool below macOS's per-process IOSurface ceiling
        // (~4,608 surfaces across model + batch pool) to avoid `TileCreationFailed`.
        const max_total_iosurfaces: u64 = 4608;
        const model_iosurfaces: u64 = @as(u64, model.kv_tiles.len);
        const surf_per_group: u64 = @as(u64, num_layers) * 2;
        const iosurface_cap_groups: u64 = if (max_total_iosurfaces > model_iosurfaces and surf_per_group > 0)
            (max_total_iosurfaces - model_iosurfaces) / surf_per_group
        else
            cfg.max_slots;
        const ram_cap_groups: u64 = (wired_budget.limit_bytes - base_used) / bytes_per_group;
        const headroom_groups: u32 = @intCast(@min(
            @as(u64, desired_groups),
            @min(ram_cap_groups, if (cfg.kv_pool_chunk_groups > 0) @as(u64, desired_groups) else iosurface_cap_groups),
        ));
        const pool_chunk_groups: u32 = if (cfg.kv_pool_chunk_groups > 0) blk: {
            if (cfg.kv_pool_chunk_groups > headroom_groups) return error.BudgetExceeded;
            break :blk cfg.kv_pool_chunk_groups;
        } else @max(cfg.max_slots, headroom_groups);

        const pool_kv_bytes: u64 = @as(u64, pool_chunk_groups) * bytes_per_group;
        const total_wired_bytes: u64 = batch_arena_bytes + pool_kv_bytes;
        const plan_bytes: u64 = if (wired_budget.enforce_process_ledger)
            total_wired_bytes
        else
            model.totalWiredBytes() + total_wired_bytes;
        try wired_budget.checkPlan(plan_bytes);

        // Allocate `batch_arena` + wrap `MTLBuffer` + register resident.
        var batch_arena = try arena_mod.WiredArena.init(batch_arena_bytes, wired_budget);
        errdefer batch_arena.deinit();
        const batch_buf = try metal.Buffer.wrap(model.device, batch_arena.bytes());
        errdefer batch_buf.close();

        const retired_pool: ?attention.RetiredKvQ8Pool = if (use_retired_q8)
            try attention.RetiredKvQ8Pool.init(&batch_arena, retired_pool_spec)
        else
            null;
        const prefix_cache: ?prefix_cache_mod.PrefixCache = if (eff_prefix_cache_chunks > 0)
            try prefix_cache_mod.PrefixCache.init(&batch_arena, pc_spec)
        else
            null;

        const kv_tiles_raw = try batch_arena.allocAligned(num_layers * layer_kv_tiles_stride_bytes, 64);
        @memset(kv_tiles_raw, 0);
        const layer_kv_tiles_base_off: u64 = @intCast(batch_arena.offsetOf(kv_tiles_raw.ptr));
        const layer_kv_tiles_host: []attention.KvTilePair = @alignCast(std.mem.bytesAsSlice(attention.KvTilePair, kv_tiles_raw));

        var layer_retired_ids_base_off: u64 = 0;
        var layer_retired_ids_host: []u32 = &.{};
        if (use_retired_q8) {
            const ret_raw = try batch_arena.allocAligned(num_layers * layer_retired_ids_stride_bytes, 64);
            @memset(ret_raw, 0);
            layer_retired_ids_base_off = @intCast(batch_arena.offsetOf(ret_raw.ptr));
            layer_retired_ids_host = @alignCast(std.mem.bytesAsSlice(u32, ret_raw));
        }

        const ws_raw = try batch_arena.allocAligned(num_layers * layer_write_slots_stride_bytes, 64);
        @memset(ws_raw, 0);
        const layer_write_slots_base_off: u64 = @intCast(batch_arena.offsetOf(ws_raw.ptr));
        const layer_write_slots_host: []attention.BatchKvWriteSlot = @alignCast(
            std.mem.bytesAsSlice(attention.BatchKvWriteSlot, ws_raw),
        );

        const gd_raw = try batch_arena.allocAligned(num_layers * layer_gqa_descs_stride_bytes, 64);
        @memset(gd_raw, 0);
        const layer_gqa_descs_base_off: u64 = @intCast(batch_arena.offsetOf(gd_raw.ptr));
        const layer_gqa_descs_host: []attention.BatchGqaSlotDesc = @alignCast(
            std.mem.bytesAsSlice(attention.BatchGqaSlotDesc, gd_raw),
        );

        const gqa_sc_raw = try batch_arena.allocAligned(gqa_batch_layout.total_bytes, 64);
        const gqa_batch_scratch_bind: metal.BufferBinding = .{
            .buffer = batch_buf,
            .offset = @intCast(batch_arena.offsetOf(gqa_sc_raw.ptr)),
        };

        const prompt_hist_raw = try batch_arena.allocAligned(prompt_hist_bytes, 64);
        const prompt_hist_all: []u32 = @alignCast(std.mem.bytesAsSlice(u32, prompt_hist_raw));

        // Allocate shared IOSurface KV tile pool.
        const total_pool_tiles: usize = @as(usize, pool_chunk_groups) * num_layers * 2;
        const pool_tiles = try allocator.alloc(metal.KvTile, total_pool_tiles);
        var tiles_inited: usize = 0;
        errdefer {
            for (0..tiles_inited) |i| pool_tiles[i].close();
            allocator.free(pool_tiles);
        }
        for (0..total_pool_tiles) |i| {
            pool_tiles[i] = try metal.KvTile.init(model.device, model.config.head_dim, kv_tile_rows, .{});
            tiles_inited += 1;
        }

        try model.compute.makeResident(&.{batch_buf});
        try model.compute.makeTilesResident(pool_tiles);

        const pool_free_stack = try allocator.alloc(u32, pool_chunk_groups);
        errdefer allocator.free(pool_free_stack);
        batch_slot_common.ChunkGroupFreePool.initStack(pool_free_stack);

        const slots = try allocator.alloc(BatchSlotState, cfg.max_slots);
        var slots_inited: usize = 0;
        errdefer {
            for (0..slots_inited) |si| {
                allocator.free(slots[si].chunk_group_ids);
                allocator.free(slots[si].chunk_is_shared);
                allocator.free(slots[si].pinned_full_ids);
                if (slots[si].retired_is_shared.len > 0) allocator.free(slots[si].retired_is_shared);
            }
            allocator.free(slots);
        }
        for (0..cfg.max_slots) |si| {
            const gids = try allocator.alloc(u32, max_chunks);
            errdefer allocator.free(gids);
            @memset(gids, NONE_GROUP);

            const shared = try allocator.alloc(bool, max_chunks);
            errdefer allocator.free(shared);
            @memset(shared, false);

            const pids = try allocator.alloc(u32, max_chunks);
            errdefer allocator.free(pids);
            @memset(pids, prefix_cache_mod.NONE_ID);

            const rshared: []bool = if (max_retired_per_slot > 0) blk: {
                const rs = try allocator.alloc(bool, max_retired_per_slot);
                @memset(rs, false);
                break :blk rs;
            } else &.{};

            const p_off = si * @as(usize, model.max_seq_len);
            slots[si] = .{
                .chunk_group_ids = gids,
                .chunk_is_shared = shared,
                .pinned_full_ids = pids,
                .retired_is_shared = rshared,
                .prompt_tokens = prompt_hist_all[p_off .. p_off + model.max_seq_len],
            };
            slots_inited += 1;
        }

        const scratch_handles = try allocator.alloc(prefix_cache_mod.KvBlockHandle, num_layers);
        errdefer allocator.free(scratch_handles);
        const scratch_evicted_handles = try allocator.alloc(prefix_cache_mod.KvBlockHandle, num_layers);
        errdefer allocator.free(scratch_evicted_handles);
        const p_res = try allocator.alloc(f32, model.config.vocab_size);
        errdefer allocator.free(p_res);

        var disk_kv_pack_buf: []align(page.APPLE_PAGE_SIZE) u8 = &.{};
        errdefer if (disk_kv_pack_buf.len > 0) allocator.free(disk_kv_pack_buf);
        var disk_fp16_kv_bytes_per_layer: u32 = 0;
        var disk_q8_kv_bytes_per_layer: u32 = 0;
        var disk_estimated_fp16_artifact_bytes: u64 = 0;
        var disk_estimated_q8_artifact_bytes: u64 = 0;
        var disk_prefix_cache: ?prefix_cache_mod.DiskPrefixCache = null;
        errdefer if (disk_prefix_cache) |*dpc| dpc.deinit(allocator);

        if (cfg.disk_prefix_cache_dir) |cache_dir| {
            if (eff_prefix_cache_chunks > 0) {
                const n_kv_heads = model.config.num_key_value_heads;
                const head_dim = model.config.head_dim;
                disk_fp16_kv_bytes_per_layer = try prefix_cache_mod.DiskPrefixCache.fp16TilePairBytes(
                    n_kv_heads,
                    head_dim,
                    head_dim,
                    model.chunk_tokens,
                );
                const fp16_art_kv = try prefix_cache_mod.DiskPrefixCache.kvBytesPerArtifact(
                    .fp16_tile,
                    @intCast(num_layers),
                    n_kv_heads,
                    head_dim,
                    model.chunk_tokens,
                );
                var max_kv_art: usize = fp16_art_kv;
                disk_estimated_fp16_artifact_bytes = try batch_slot_common.computeDiskArtifactFootprint(
                    model.chunk_tokens,
                    fp16_art_kv,
                    0,
                );
                if (retired_pool) |rpool| {
                    disk_q8_kv_bytes_per_layer = try prefix_cache_mod.DiskPrefixCache.kvBytesPerLayer(
                        .retired_q8,
                        n_kv_heads,
                        head_dim,
                        model.chunk_tokens,
                    );
                    if (disk_q8_kv_bytes_per_layer != rpool.chunk_stride_bytes) {
                        return error.InvalidConfig;
                    }
                    const q8_art_kv = try prefix_cache_mod.DiskPrefixCache.kvBytesPerArtifact(
                        .retired_q8,
                        @intCast(num_layers),
                        n_kv_heads,
                        head_dim,
                        model.chunk_tokens,
                    );
                    max_kv_art = @max(max_kv_art, q8_art_kv);
                    disk_estimated_q8_artifact_bytes = try batch_slot_common.computeDiskArtifactFootprint(
                        model.chunk_tokens,
                        q8_art_kv,
                        0,
                    );
                }
                const pack_bytes = try page.alignUp(max_kv_art);
                disk_kv_pack_buf = try allocator.alignedAlloc(u8, .fromByteUnits(page.APPLE_PAGE_SIZE), pack_bytes);
                const crc_ids = batch_slot_common.resolveDiskModelCrcPair(
                    model.amf_header_crc32,
                    model.amf_dir_crc32,
                    std.mem.asBytes(&model.config),
                );
                disk_prefix_cache = try prefix_cache_mod.DiskPrefixCache.init(allocator, .{
                    .cache_dir = cache_dir,
                    .amf_header_crc32 = crc_ids.header,
                    .amf_dir_crc32 = crc_ids.dir,
                    .max_tokens_per_artifact = @max(prefix_cache_mod.DEFAULT_BLOCK_TOKENS, model.chunk_tokens),
                    .max_kv_bytes_per_artifact = max_kv_art,
                    .max_gdn_bytes_per_artifact = 0,
                    .max_dir_bytes = cfg.disk_prefix_max_dir_bytes,
                    .durability = cfg.disk_prefix_durability,
                    .saria = cfg.disk_prefix_saria,
                });
            }
        }

        return .{
            .model = model,
            .max_slots = cfg.max_slots,
            .max_chunks = max_chunks,
            .active_per_slot = active_per_slot,
            .max_retired_per_slot = max_retired_per_slot,
            .kv_retire_after_chunks = retire_after,
            .pool_chunk_groups = pool_chunk_groups,
            .total_wired_bytes = total_wired_bytes,
            .batch_arena = batch_arena,
            .batch_buf = batch_buf,
            .pool_tiles = pool_tiles,
            .pool_free_stack = pool_free_stack,
            .pool_free_top = pool_chunk_groups,
            .layer_kv_tiles_base_off = layer_kv_tiles_base_off,
            .layer_kv_tiles_stride_bytes = layer_kv_tiles_stride_bytes,
            .layer_kv_tiles_host = layer_kv_tiles_host,
            .layer_retired_ids_base_off = layer_retired_ids_base_off,
            .layer_retired_ids_stride_bytes = layer_retired_ids_stride_bytes,
            .layer_retired_ids_host = layer_retired_ids_host,
            .layer_write_slots_base_off = layer_write_slots_base_off,
            .layer_write_slots_stride_bytes = layer_write_slots_stride_bytes,
            .layer_write_slots_host = layer_write_slots_host,
            .layer_gqa_descs_base_off = layer_gqa_descs_base_off,
            .layer_gqa_descs_stride_bytes = layer_gqa_descs_stride_bytes,
            .layer_gqa_descs_host = layer_gqa_descs_host,
            .gqa_batch_scratch_bind = gqa_batch_scratch_bind,
            .retired_pool = retired_pool,
            .prefix_cache = prefix_cache,
            .disk_prefix_cache = disk_prefix_cache,
            .disk_kv_pack_buf = disk_kv_pack_buf,
            .disk_fp16_kv_bytes_per_layer = disk_fp16_kv_bytes_per_layer,
            .disk_q8_kv_bytes_per_layer = disk_q8_kv_bytes_per_layer,
            .disk_estimated_fp16_artifact_bytes = disk_estimated_fp16_artifact_bytes,
            .disk_estimated_q8_artifact_bytes = disk_estimated_q8_artifact_bytes,
            .slots = slots,
            .scratch_handles = scratch_handles,
            .scratch_evicted_handles = scratch_evicted_handles,
            .p_res = p_res,
            .gpu_prefill_mode = eff_gpu_prefill_mode,
            .live_admission = live_admission,
            .lora_registry = model.lora_registry,
        };
    }

    inline fn teardownCounters(self: *Qwen3BatchRuntime) batch_slot_common.TeardownCounters {
        return batch_slot_common.TeardownCounters.init(
            &self.teardown_recovery_errors,
            &self.last_teardown_error,
        );
    }

    inline fn chunkPool(self: *Qwen3BatchRuntime) batch_slot_common.ChunkGroupFreePool {
        return .{
            .stack = self.pool_free_stack,
            .top = &self.pool_free_top,
            .capacity = self.pool_chunk_groups,
        };
    }

    fn unpinSlotLora(self: *Qwen3BatchRuntime, slot: *BatchSlotState) void {
        batch_slot_common.unpinSlotLora(
            self.lora_registry,
            &slot.lora_slot,
            &slot.lora_generation,
            &slot.lora_pinned,
            self.teardownCounters(),
        );
    }

    fn resolveValidatedSlotLora(
        self: *const Qwen3BatchRuntime,
        reg: *const lora.LoraRegistry,
        slot: *const BatchSlotState,
    ) error{InvalidState}!u32 {
        _ = self;
        return batch_slot_common.resolveValidatedSlotLora(
            reg,
            slot.lora_slot,
            slot.lora_generation,
            slot.lora_pinned,
        );
    }

    pub fn attachLoraRegistry(self: *Qwen3BatchRuntime, registry: ?*lora.LoraRegistry) void {
        for (self.slots) |*slot| self.unpinSlotLora(slot);
        self.lora_registry = registry;
    }

    pub fn setSlotLora(self: *Qwen3BatchRuntime, slot_id: u32, lora_slot: u32) lora.LoraError!void {
        if (slot_id >= self.max_slots) return error.InvalidConfig;
        const slot = &self.slots[slot_id];
        try batch_slot_common.setSlotLoraBinding(
            self.lora_registry,
            lora_slot,
            &slot.lora_slot,
            &slot.lora_generation,
            &slot.lora_pinned,
            self.teardownCounters(),
        );
    }

    pub fn setSlotModelSelector(self: *Qwen3BatchRuntime, slot_id: u32, model_selector: []const u8) lora.LoraError!void {
        if (slot_id >= self.max_slots) return error.InvalidConfig;
        const slot = &self.slots[slot_id];
        const sel = lora.parseModelSelector(model_selector);
        if (sel.adapter == null) {
            self.unpinSlotLora(slot);
            return;
        }
        const reg = self.lora_registry orelse return error.AdapterNotFound;
        const resolved = (try reg.resolveModelSelector(model_selector)) orelse {
            self.unpinSlotLora(slot);
            return;
        };
        const handle = try reg.pinSlot(resolved);
        self.unpinSlotLora(slot);
        slot.lora_slot = handle.slot_id;
        slot.lora_generation = handle.generation;
        slot.lora_pinned = true;
    }

    pub fn deinit(self: *Qwen3BatchRuntime, allocator: std.mem.Allocator) void {
        self.flushDiskPrefixCacheOnShutdown();
        if (self.disk_prefix_cache) |*dpc| {
            dpc.flush();
            self.last_disk_prefix_stats = dpc.stats();
            dpc.deinit(allocator);
            self.disk_prefix_cache = null;
        }
        if (self.disk_kv_pack_buf.len > 0) {
            allocator.free(self.disk_kv_pack_buf);
            self.disk_kv_pack_buf = &.{};
        }
        for (self.slots) |*slot| self.unpinSlotLora(slot);
        allocator.free(self.p_res);
        allocator.free(self.scratch_evicted_handles);
        allocator.free(self.scratch_handles);
        for (self.slots) |slot| {
            allocator.free(slot.chunk_group_ids);
            allocator.free(slot.chunk_is_shared);
            allocator.free(slot.pinned_full_ids);
            if (slot.retired_is_shared.len > 0) allocator.free(slot.retired_is_shared);
        }
        allocator.free(self.slots);
        allocator.free(self.pool_free_stack);
        for (self.pool_tiles) |tile| tile.close();
        allocator.free(self.pool_tiles);
        self.batch_buf.close();
        self.batch_arena.deinit();
        self.prefix_cache = null;
        self.retired_pool = null;
    }

    pub fn totalWiredBytes(self: *const Qwen3BatchRuntime) u64 {
        return self.total_wired_bytes;
    }

    pub fn stats(self: *const Qwen3BatchRuntime) BatchRuntimeStats {
        const pc_cap: u32 = if (self.prefix_cache) |pc| pc.spec.max_entries else 0;
        const pc_live: u32 = if (self.prefix_cache) |pc| pc.liveEntries() else 0;
        const pc_pinned: u32 = if (self.prefix_cache) |pc| pc.pinnedEntries() else 0;
        const b_hits: u64 = if (self.prefix_cache) |pc| pc.boundary_hits else 0;
        const ef_evicts: u64 = if (self.prefix_cache) |pc| pc.evict_first_evictions else 0;
        const dpc_stats: ?prefix_cache_mod.DiskPrefixStats = if (self.disk_prefix_cache) |*dpc|
            dpc.stats()
        else
            self.last_disk_prefix_stats;
        return .{
            .max_slots = self.max_slots,
            .pool_chunk_groups = self.pool_chunk_groups,
            .pool_free_groups = self.pool_free_top,
            .prefix_cache_capacity = pc_cap,
            .prefix_cache_live_entries = pc_live,
            .prefix_cache_pinned_entries = pc_pinned,
            .prefix_hits = self.prefix_hits,
            .prefix_hit_tokens = self.prefix_hit_tokens,
            .prefix_cow_copies = self.prefix_cow_copies,
            .boundary_hits = b_hits,
            .evict_first_evictions = ef_evicts,
            .kv_retire_events = self.kv_retire_events,
            .decode_batch_steps = self.decode_batch_steps,
            .decode_batch_tokens = self.decode_batch_tokens,
            .total_wired_bytes = self.total_wired_bytes,
            .live_admission = self.live_admission,
            .disk_prefix_stats = dpc_stats,
        };
    }

    pub fn batchBackend(self: *Qwen3BatchRuntime) batch_sched.BatchBackend {
        return .{
            .ctx = self,
            .lookupPrefixFn = if (self.prefix_cache != null) lookupPrefixCb else null,
            .prefillSlotFn = prefillSlotCb,
            .stepDecodeBatchFn = stepDecodeBatchCb,
            .releaseSlotFn = releaseSlotCb,
        };
    }

    fn poolTilePair(self: *const Qwen3BatchRuntime, group_id: u32, layer_idx: usize) struct { k: metal.KvTile, v: metal.KvTile } {
        const num_layers = self.model.layers.len;
        const base = (@as(usize, group_id) * num_layers + layer_idx) * 2;
        return .{ .k = self.pool_tiles[base], .v = self.pool_tiles[base + 1] };
    }

    fn layerKvTilesSlice(self: *const Qwen3BatchRuntime, layer_idx: usize) []attention.KvTilePair {
        const stride_elems = self.layer_kv_tiles_stride_bytes / @sizeOf(attention.KvTilePair);
        const start = layer_idx * stride_elems;
        return self.layer_kv_tiles_host[start .. start + @as(usize, self.max_slots) * self.active_per_slot];
    }

    fn slotKvTilesSlice(self: *const Qwen3BatchRuntime, layer_idx: usize, slot_id: u32) []attention.KvTilePair {
        const layer_slice = self.layerKvTilesSlice(layer_idx);
        const off = @as(usize, slot_id) * self.active_per_slot;
        return layer_slice[off .. off + self.active_per_slot];
    }

    fn slotKvTilesBinding(self: *const Qwen3BatchRuntime, layer_idx: usize, slot_id: u32) metal.BufferBinding {
        const off = self.layer_kv_tiles_base_off +
            @as(u64, layer_idx) * self.layer_kv_tiles_stride_bytes +
            @as(u64, slot_id) * @as(u64, self.active_per_slot) * @sizeOf(attention.KvTilePair);
        return .{ .buffer = self.batch_buf, .offset = off };
    }

    fn layerKvTilesBinding(self: *const Qwen3BatchRuntime, layer_idx: usize) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.layer_kv_tiles_base_off + @as(u64, layer_idx) * self.layer_kv_tiles_stride_bytes,
        };
    }

    fn slotRetiredIdsSlice(self: *const Qwen3BatchRuntime, layer_idx: usize, slot_id: u32) []u32 {
        if (self.max_retired_per_slot == 0) return &.{};
        const stride_elems = self.layer_retired_ids_stride_bytes / @sizeOf(u32);
        const start = layer_idx * stride_elems + @as(usize, slot_id) * self.max_retired_per_slot;
        return self.layer_retired_ids_host[start .. start + self.max_retired_per_slot];
    }

    fn slotRetiredIdsBinding(self: *const Qwen3BatchRuntime, layer_idx: usize, slot_id: u32) metal.BufferBinding {
        const off = self.layer_retired_ids_base_off +
            @as(u64, layer_idx) * self.layer_retired_ids_stride_bytes +
            @as(u64, slot_id) * @as(u64, self.max_retired_per_slot) * @sizeOf(u32);
        return .{ .buffer = self.batch_buf, .offset = off };
    }

    fn layerRetiredIdsBinding(self: *const Qwen3BatchRuntime, layer_idx: usize) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.layer_retired_ids_base_off + @as(u64, layer_idx) * self.layer_retired_ids_stride_bytes,
        };
    }

    fn layerWriteSlotsSlice(self: *const Qwen3BatchRuntime, layer_idx: usize) []attention.BatchKvWriteSlot {
        const stride_elems = self.layer_write_slots_stride_bytes / @sizeOf(attention.BatchKvWriteSlot);
        const start = layer_idx * stride_elems;
        return self.layer_write_slots_host[start .. start + self.max_slots];
    }

    fn layerWriteSlotsBinding(self: *const Qwen3BatchRuntime, layer_idx: usize) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.layer_write_slots_base_off + @as(u64, layer_idx) * self.layer_write_slots_stride_bytes,
        };
    }

    fn layerGqaDescsSlice(self: *const Qwen3BatchRuntime, layer_idx: usize) []attention.BatchGqaSlotDesc {
        const stride_elems = self.layer_gqa_descs_stride_bytes / @sizeOf(attention.BatchGqaSlotDesc);
        const start = layer_idx * stride_elems;
        return self.layer_gqa_descs_host[start .. start + self.max_slots];
    }

    fn layerGqaDescsBinding(self: *const Qwen3BatchRuntime, layer_idx: usize) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.layer_gqa_descs_base_off + @as(u64, layer_idx) * self.layer_gqa_descs_stride_bytes,
        };
    }

    fn onBeforePrefixEvictCb(ctx: *anyopaque, victim_id: u32) void {
        const self: *Qwen3BatchRuntime = @ptrCast(@alignCast(ctx));
        self.maybeSpillLiveEntryToDisk(victim_id, false);
    }

    inline fn evictSpillHook(self: *Qwen3BatchRuntime) ?batch_slot_common.EvictSpillHook {
        if (self.disk_prefix_cache == null) return null;
        return .{ .ctx = self, .on_before_evict = onBeforePrefixEvictCb };
    }

    /// Flushes all SARIA-admitted unspilled full blocks synchronously and drains
    /// the background `DiskPrefixCache` spill queue before reading final stats.
    pub fn flushDiskPrefixCache(self: *Qwen3BatchRuntime) void {
        self.flushDiskPrefixCacheOnShutdown();
        if (self.disk_prefix_cache) |*dpc| {
            dpc.flush();
        }
    }

    fn flushDiskPrefixCacheOnShutdown(self: *Qwen3BatchRuntime) void {
        if (self.disk_prefix_cache == null) return;
        const pc = &(self.prefix_cache orelse return);
        for (0..pc.spec.max_entries) |id| {
            self.maybeSpillLiveEntryToDisk(@intCast(id), true);
        }
    }

    fn maybeSpillLiveEntryToDisk(self: *Qwen3BatchRuntime, entry_id: u32, sync: bool) void {
        var dpc = &(self.disk_prefix_cache orelse return);
        var pc = &(self.prefix_cache orelse return);
        const info = pc.entryInfo(entry_id) catch return;
        if (info.spilled_to_disk or info.valid_tokens != pc.spec.block_tokens) return;
        const handles = pc.entryHandles(entry_id) catch return;
        const num_layers = self.model.layers.len;
        if (handles.len != num_layers or num_layers == 0) return;

        const first_storage = handles[0].storage;
        for (handles[1..]) |h| {
            if (h.storage != first_storage) return;
        }

        const kv_fmt: prefix_cache_mod.DiskKvFormat = switch (first_storage) {
            .active_tile => .fp16_tile,
            .retired_q8 => if (self.retired_pool != null) .retired_q8 else return,
        };
        const kv_bpl: u32 = switch (kv_fmt) {
            .fp16_tile => self.disk_fp16_kv_bytes_per_layer,
            .retired_q8 => self.disk_q8_kv_bytes_per_layer,
            else => return,
        };
        const q_tag: u16 = switch (kv_fmt) {
            .fp16_tile => batch_slot_common.DISK_QUANT_PROFILE_FP16_TILE,
            .retired_q8 => batch_slot_common.DISK_QUANT_PROFILE_RETIRED_Q8,
            else => return,
        };
        const est_bytes: u64 = switch (kv_fmt) {
            .fp16_tile => self.disk_estimated_fp16_artifact_bytes,
            .retired_q8 => self.disk_estimated_q8_artifact_bytes,
            else => return,
        };
        const total_kv_bytes: usize = @as(usize, num_layers) * kv_bpl;
        if (total_kv_bytes > self.disk_kv_pack_buf.len) return;

        const decision = dpc.shouldAdmitSpill(.{
            .hit_count = info.hit_count,
            .prefix_tokens = info.valid_tokens,
            .evict_first = info.evict_first,
            .already_spilled = info.spilled_to_disk,
            .estimated_bytes = est_bytes,
        });
        if (!decision.isAdmitted()) return;

        const tokens = pc.entryTokens(entry_id) catch return;
        const parent_hash = pc.entryParentHash(entry_id) catch return;

        switch (kv_fmt) {
            .fp16_tile => {
                const row_bytes: usize = @as(usize, self.model.config.head_dim) * @sizeOf(f16);
                const rows: u32 = self.model.config.num_key_value_heads * self.model.chunk_tokens;
                for (0..num_layers) |l| {
                    const pair = self.poolTilePair(handles[l].pool_slot_id, l);
                    batch_slot_common.packKvTilePair(
                        pair.k,
                        pair.v,
                        row_bytes,
                        row_bytes,
                        rows,
                        self.disk_kv_pack_buf[l * kv_bpl ..][0..kv_bpl],
                    ) catch |err| {
                        self.teardownCounters().record(err);
                        return;
                    };
                }
            },
            .retired_q8 => {
                const rpool = &(self.retired_pool.?);
                const rdata = rpool.bytes();
                for (0..num_layers) |l| {
                    const off = rpool.chunkOffsetBytes(handles[l].pool_slot_id) catch |err| {
                        self.teardownCounters().record(err);
                        return;
                    };
                    @memcpy(
                        self.disk_kv_pack_buf[l * kv_bpl ..][0..kv_bpl],
                        rdata[@intCast(off)..][0..kv_bpl],
                    );
                }
            },
            else => return,
        }

        const payload: prefix_cache_mod.DiskSpillPayload = .{
            .prefix_hash = info.hash,
            .parent_hash = parent_hash,
            .tokens = tokens,
            .num_kv_layers = @intCast(num_layers),
            .kv_format = kv_fmt,
            .quant_profile_tag = q_tag,
            .kv_bytes_per_layer = kv_bpl,
            .kv_bytes = self.disk_kv_pack_buf[0..total_kv_bytes],
            .gdn_bytes = null,
        };
        if (sync) {
            dpc.spillSync(payload) catch |err| {
                self.teardownCounters().record(err);
                return;
            };
            pc.markSpilledToDisk(entry_id) catch |err| {
                self.teardownCounters().record(err);
            };
        } else {
            const queued = dpc.spillAsync(payload) catch |err| {
                self.teardownCounters().record(err);
                return;
            };
            if (queued) {
                pc.markSpilledToDisk(entry_id) catch |err| {
                    self.teardownCounters().record(err);
                };
            }
        }
    }

    fn acquireRetiredSlotsForReload(self: *Qwen3BatchRuntime, dst_slots: []u32) bool {
        var rpool = &(self.retired_pool orelse return false);
        const need = dst_slots.len;
        if (rpool.freeCount() < need) {
            var pc = &(self.prefix_cache orelse return false);
            while (rpool.freeCount() < need) {
                if (pc.peekLruEvictCandidate()) |victim_id| {
                    self.maybeSpillLiveEntryToDisk(victim_id, false);
                }
                const ev = pc.evictLru(self.scratch_evicted_handles) catch break;
                self.reclaimEvictedHandles(self.scratch_evicted_handles);
                _ = ev;
            }
        }
        if (rpool.freeCount() < need) return false;
        var acquired: usize = 0;
        for (0..need) |i| {
            dst_slots[i] = rpool.acquireSlot() catch |err| {
                self.teardownCounters().record(err);
                for (0..acquired) |j| {
                    rpool.releaseSlot(dst_slots[j]) catch |rerr| {
                        self.teardownCounters().record(rerr);
                    };
                }
                return false;
            };
            acquired += 1;
        }
        return true;
    }

    fn reloadMissingFullBlocksFromDisk(
        self: *Qwen3BatchRuntime,
        slot_id: u32,
        prompt_tokens: []const u32,
        match: *prefix_cache_mod.PrefixMatch,
        cap_full: usize,
    ) void {
        var dpc = &(self.disk_prefix_cache orelse return);
        var pc = &(self.prefix_cache orelse return);
        const slot = &self.slots[slot_id];
        const bs = self.model.chunk_tokens;
        const num_layers = self.model.layers.len;
        if (num_layers == 0 or prompt_tokens.len <= 1) return;
        const limit_len = prompt_tokens.len - 1;

        var n_retired: u32 = 0;
        var n_active: u32 = 0;
        for (slot.pinned_full_ids[0..match.full_block_count]) |eid| {
            const h0 = pc.entryHandle(eid, 0) catch return;
            switch (h0.storage) {
                .retired_q8 => n_retired += 1,
                .active_tile => n_active += 1,
            }
        }

        var parent_id: u32 = if (match.full_block_count > 0)
            slot.pinned_full_ids[match.full_block_count - 1]
        else
            prefix_cache_mod.NONE_ID;
        var parent_hash: u64 = if (parent_id != prefix_cache_mod.NONE_ID)
            (pc.entryInfo(parent_id) catch return).hash
        else
            0;

        const row_bytes: usize = @as(usize, self.model.config.head_dim) * @sizeOf(f16);
        const rows: u32 = self.model.config.num_key_value_heads * bs;
        const fp16_total = @as(usize, num_layers) * self.disk_fp16_kv_bytes_per_layer;
        const q8_total = @as(usize, num_layers) * self.disk_q8_kv_bytes_per_layer;

        while (match.full_block_count < cap_full and (@as(usize, match.full_block_count) + 1) * bs <= limit_len) {
            const c = match.full_block_count;
            const tok_start: usize = @as(usize, c) * bs;
            const chunk_tokens = prompt_tokens[tok_start .. tok_start + bs];
            const chain_hash = prefix_cache_mod.hashBlock(parent_hash, chunk_tokens);

            var reloaded_fmt: ?prefix_cache_mod.DiskKvFormat = null;
            if (n_active < self.active_per_slot and fp16_total <= self.disk_kv_pack_buf.len) {
                if (dpc.reload(
                    chain_hash,
                    chunk_tokens,
                    .fp16_tile,
                    batch_slot_common.DISK_QUANT_PROFILE_FP16_TILE,
                    self.disk_kv_pack_buf[0..fp16_total],
                    null,
                )) |hit_opt| {
                    if (hit_opt != null) reloaded_fmt = .fp16_tile else break;
                } else |err| switch (err) {
                    error.FormatMismatch => {},
                    else => {
                        self.teardownCounters().record(err);
                        break;
                    },
                }
            }

            if (reloaded_fmt == null and self.retired_pool != null and
                n_active == 0 and n_retired < self.max_retired_per_slot and q8_total <= self.disk_kv_pack_buf.len)
            {
                if (dpc.reload(
                    chain_hash,
                    chunk_tokens,
                    .retired_q8,
                    batch_slot_common.DISK_QUANT_PROFILE_RETIRED_Q8,
                    self.disk_kv_pack_buf[0..q8_total],
                    null,
                )) |hit_opt| {
                    if (hit_opt != null) reloaded_fmt = .retired_q8 else break;
                } else |err| {
                    self.teardownCounters().record(err);
                    break;
                }
            }

            const fmt = reloaded_fmt orelse break;

            if (match.tail_entry_id != prefix_cache_mod.NONE_ID) {
                batch_slot_common.releaseTailPinSafe(pc, match, self.teardownCounters());
                match.tail_tokens = 0;
            }

            var dup_gid: u32 = NONE_GROUP;
            var retired_slots_buf: [512]u32 = undefined;
            var retired_acquired: usize = 0;

            switch (fmt) {
                .fp16_tile => {
                    const gid = self.acquireChunkGroup() orelse break;
                    dup_gid = gid;
                    var unpack_ok = true;
                    for (0..num_layers) |l| {
                        const pair = self.poolTilePair(gid, l);
                        batch_slot_common.unpackKvTilePair(
                            pair.k,
                            pair.v,
                            row_bytes,
                            row_bytes,
                            rows,
                            self.disk_kv_pack_buf[l * self.disk_fp16_kv_bytes_per_layer ..][0..self.disk_fp16_kv_bytes_per_layer],
                        ) catch |err| {
                            self.teardownCounters().record(err);
                            unpack_ok = false;
                            break;
                        };
                        self.scratch_handles[l] = prefix_cache_mod.KvBlockHandle.activeFromTiles(pair.k, pair.v, gid);
                    }
                    if (!unpack_ok) {
                        self.releaseChunkGroup(gid);
                        break;
                    }
                },
                .retired_q8 => {
                    if (num_layers > retired_slots_buf.len) break;
                    if (!self.acquireRetiredSlotsForReload(retired_slots_buf[0..num_layers])) break;
                    retired_acquired = num_layers;
                    var rpool = &(self.retired_pool.?);
                    const rdata = rpool.bytes();
                    var copy_ok = true;
                    for (0..num_layers) |l| {
                        const dst_slot = retired_slots_buf[l];
                        const off = rpool.chunkOffsetBytes(dst_slot) catch |err| {
                            self.teardownCounters().record(err);
                            copy_ok = false;
                            break;
                        };
                        @memcpy(
                            rdata[@intCast(off)..][0..self.disk_q8_kv_bytes_per_layer],
                            self.disk_kv_pack_buf[l * self.disk_q8_kv_bytes_per_layer ..][0..self.disk_q8_kv_bytes_per_layer],
                        );
                        self.scratch_handles[l] = prefix_cache_mod.KvBlockHandle.retiredQ8(dst_slot);
                    }
                    if (!copy_ok) {
                        for (0..retired_acquired) |l| {
                            rpool.releaseSlot(retired_slots_buf[l]) catch |err| {
                                self.teardownCounters().record(err);
                            };
                        }
                        break;
                    }
                },
                else => break,
            }

            if (pc.freeEntries() == 0 and !pc.hasFullBlock(parent_id, chunk_tokens)) {
                batch_slot_common.evictOneForSpill(
                    &self.prefix_cache,
                    self.chunkPool(),
                    &self.retired_pool,
                    null,
                    self.scratch_evicted_handles,
                    self.teardownCounters(),
                    self.evictSpillHook(),
                );
            }

            const ins = pc.insertFullBlock(
                parent_id,
                chunk_tokens,
                self.scratch_handles,
                .{
                    .evict_if_full = true,
                    .evicted_handles_out = self.scratch_evicted_handles,
                    .pin_on_insert = true,
                },
            ) catch |err| {
                self.teardownCounters().record(err);
                if (dup_gid != NONE_GROUP) self.releaseChunkGroup(dup_gid);
                if (retired_acquired > 0) {
                    var rpool = &(self.retired_pool.?);
                    for (0..retired_acquired) |l| {
                        rpool.releaseSlot(retired_slots_buf[l]) catch |rerr| {
                            self.teardownCounters().record(rerr);
                        };
                    }
                }
                break;
            };
            if (ins.evicted != null) {
                self.reclaimEvictedHandles(self.scratch_evicted_handles);
            }
            if (ins.already_existed) {
                if (dup_gid != NONE_GROUP) self.releaseChunkGroup(dup_gid);
                if (retired_acquired > 0) {
                    var rpool = &(self.retired_pool.?);
                    for (0..retired_acquired) |l| {
                        rpool.releaseSlot(retired_slots_buf[l]) catch |rerr| {
                            self.teardownCounters().record(rerr);
                        };
                    }
                }
            }
            pc.markSpilledToDisk(ins.entry_id) catch |err| {
                self.teardownCounters().record(err);
            };

            const bound_h0 = pc.entryHandle(ins.entry_id, 0) catch break;
            switch (bound_h0.storage) {
                .active_tile => n_active += 1,
                .retired_q8 => n_retired += 1,
            }
            slot.pinned_full_ids[match.full_block_count] = ins.entry_id;
            match.full_block_count += 1;
            match.matched_tokens = match.full_block_count * bs;
            parent_id = ins.entry_id;
            parent_hash = chain_hash;
        }
    }

    fn releaseChunkGroup(self: *Qwen3BatchRuntime, group_id: u32) void {
        self.chunkPool().release(group_id);
    }

    fn reclaimEvictedHandles(self: *Qwen3BatchRuntime, handles: []const prefix_cache_mod.KvBlockHandle) void {
        batch_slot_common.reclaimEvictedEntry(
            self.chunkPool(),
            &self.retired_pool,
            null,
            null,
            handles,
            self.teardownCounters(),
        );
    }

    fn acquireChunkGroup(self: *Qwen3BatchRuntime) ?u32 {
        return batch_slot_common.acquireChunkGroupWithSpill(
            self.chunkPool(),
            &self.prefix_cache,
            self.scratch_evicted_handles,
            &self.retired_pool,
            null,
            self.teardownCounters(),
            self.evictSpillHook(),
        );
    }

    fn syncSlotActiveTables(self: *Qwen3BatchRuntime, slot_id: u32) void {
        const slot = &self.slots[slot_id];
        const num_layers = self.model.layers.len;
        for (0..num_layers) |l| {
            const tbl = self.slotKvTilesSlice(l, slot_id);
            for (0..self.active_per_slot) |a_idx| {
                const c = slot.num_retired_chunks + @as(u32, @intCast(a_idx));
                if (c < self.max_chunks and slot.chunk_group_ids[c] != NONE_GROUP) {
                    const pair = self.poolTilePair(slot.chunk_group_ids[c], l);
                    tbl[a_idx] = attention.KvTilePair.fromTiles(pair.k, pair.v, .rgba16f);
                } else {
                    tbl[a_idx] = .{ .k_tex_id = 0, .v_tex_id = 0 };
                }
            }
        }
    }

    fn retireSlotOldestActiveChunk(self: *Qwen3BatchRuntime, slot_id: u32) bool {
        var rpool = &(self.retired_pool orelse return false);
        const slot = &self.slots[slot_id];
        const c = slot.num_retired_chunks;
        if (c >= self.max_retired_per_slot or c >= self.max_chunks) return false;
        // Do not retire a chunk that is shared read-only with `PrefixCache` or unallocated.
        if (slot.chunk_is_shared[c] or slot.chunk_group_ids[c] == NONE_GROUP) return false;
        const num_layers = self.model.layers.len;
        if (rpool.freeCount() < num_layers) return false;

        const src_group = slot.chunk_group_ids[c];
        var frame = self.model.compute.beginFrame(self.model.timeout_ms) catch return false;
        var acquired: usize = 0;
        for (0..num_layers) |l| {
            const dst_slot = rpool.acquireSlot() catch |err| {
                frame.abort();
                self.teardown_recovery_errors += 1;
                self.last_teardown_error = err;
                for (0..acquired) |li| {
                    const rids = self.slotRetiredIdsSlice(li, slot_id);
                    rpool.releaseSlot(rids[c]) catch |rerr| {
                        self.teardown_recovery_errors += 1;
                        self.last_teardown_error = rerr;
                    };
                }
                return false;
            };
            const rids = self.slotRetiredIdsSlice(l, slot_id);
            rids[c] = dst_slot;
            acquired += 1;
            const pair = self.poolTilePair(src_group, l);
            self.model.attn_pipes.encodeKvRetireTileToQ8(&frame, .{
                .k_tile = pair.k,
                .v_tile = pair.v,
                .pool = rpool,
                .pool_buf = self.batch_buf,
                .dst_slot = dst_slot,
            }, false) catch |err| {
                frame.abort();
                self.teardown_recovery_errors += 1;
                self.last_teardown_error = err;
                for (0..acquired) |li| {
                    const rids_undo = self.slotRetiredIdsSlice(li, slot_id);
                    rpool.releaseSlot(rids_undo[c]) catch |rerr| {
                        self.teardown_recovery_errors += 1;
                        self.last_teardown_error = rerr;
                    };
                }
                return false;
            };
        }
        const sig = frame.commit() catch |err| {
            self.teardown_recovery_errors += 1;
            self.last_teardown_error = err;
            for (0..acquired) |li| {
                const rids_undo = self.slotRetiredIdsSlice(li, slot_id);
                rpool.releaseSlot(rids_undo[c]) catch |rerr| {
                    self.teardown_recovery_errors += 1;
                    self.last_teardown_error = rerr;
                };
            }
            return false;
        };
        self.model.compute.wait(sig, self.model.timeout_ms) catch |err| {
            self.teardown_recovery_errors += 1;
            self.last_teardown_error = err;
            return false;
        };

        slot.retired_is_shared[c] = false;
        slot.chunk_group_ids[c] = NONE_GROUP;
        self.releaseChunkGroup(src_group);
        slot.num_retired_chunks += 1;
        self.kv_retire_events += 1;
        self.syncSlotActiveTables(slot_id);
        return true;
    }

    fn ensureSlotWritableChunk(self: *Qwen3BatchRuntime, slot_id: u32, chunk_idx: u32) bool {
        if (chunk_idx >= self.max_chunks) return false;
        const slot = &self.slots[slot_id];
        if (chunk_idx < slot.num_retired_chunks) return false;

        // If retired q8 tier is enabled and this chunk exceeds active window, retire oldest private chunk.
        while (self.retired_pool != null and
            chunk_idx >= slot.num_retired_chunks + self.active_per_slot and
            slot.seq_len >= (slot.num_retired_chunks + 1) * self.model.chunk_tokens)
        {
            if (!self.retireSlotOldestActiveChunk(slot_id)) break;
        }
        if (chunk_idx >= slot.num_retired_chunks + self.active_per_slot) return false;

        if (slot.chunk_group_ids[chunk_idx] != NONE_GROUP) {
            return !slot.chunk_is_shared[chunk_idx];
        }
        const g = self.acquireChunkGroup() orelse return false;
        slot.chunk_group_ids[chunk_idx] = g;
        slot.chunk_is_shared[chunk_idx] = false;
        const a_idx: usize = chunk_idx - slot.num_retired_chunks;
        for (0..self.model.layers.len) |l| {
            const pair = self.poolTilePair(g, l);
            self.slotKvTilesSlice(l, slot_id)[a_idx] = attention.KvTilePair.fromTiles(pair.k, pair.v, .rgba16f);
        }
        return true;
    }

    fn maybeRetireSlotExcess(self: *Qwen3BatchRuntime, slot_id: u32) void {
        if (self.retired_pool == null) return;
        const slot = &self.slots[slot_id];
        if (slot.seq_len == 0) return;
        const total_live_chunks: u32 = (slot.seq_len + self.model.chunk_tokens - 1) / self.model.chunk_tokens;
        while (total_live_chunks > slot.num_retired_chunks + self.kv_retire_after_chunks and
            slot.seq_len >= (slot.num_retired_chunks + 1) * self.model.chunk_tokens)
        {
            if (!self.retireSlotOldestActiveChunk(slot_id)) break;
        }
    }

    fn copyTailGroupGpu(
        self: *Qwen3BatchRuntime,
        src_group: u32,
        dst_group: u32,
        valid_tokens: u32,
    ) metal.Error!void {
        var frame = try self.model.compute.beginFrame(self.model.timeout_ms);
        var frame_active = true;
        errdefer if (frame_active) frame.abort();
        for (0..self.model.layers.len) |l| {
            const src_pair = self.poolTilePair(src_group, l);
            const dst_pair = self.poolTilePair(dst_group, l);
            try prefix_cache_mod.PrefixCache.encodeTailCowCopy(
                self.model.attn_pipes,
                &frame,
                src_pair.k,
                src_pair.v,
                dst_pair.k,
                dst_pair.v,
                self.model.config.num_key_value_heads,
                self.model.config.head_dim,
                self.model.chunk_tokens,
                valid_tokens,
                false,
            );
        }
        const sig = try frame.commit();
        frame_active = false;
        try self.model.compute.wait(sig, self.model.timeout_ms);
        self.prefix_cow_copies += 1;
    }

    fn resetSlotState(self: *Qwen3BatchRuntime, slot_id: u32) void {
        if (slot_id >= self.max_slots) return;
        const slot = &self.slots[slot_id];
        const tc = self.teardownCounters();
        batch_slot_common.unpinSlotPrefixEntries(
            &self.prefix_cache,
            slot.pinned_full_ids,
            &slot.pinned_full_count,
            tc,
        );
        batch_slot_common.releaseSlotPrivateChunks(
            slot.chunk_group_ids,
            slot.chunk_is_shared,
            self.max_chunks,
            self.chunkPool(),
        );
        batch_slot_common.releaseSlotPrivateRetiredChunks(
            &self.retired_pool,
            &slot.num_retired_chunks,
            slot.retired_is_shared,
            self.model.layers.len,
            self.max_retired_per_slot,
            self.layer_retired_ids_host,
            self.layer_retired_ids_stride_bytes,
            slot_id,
            tc,
        );
        slot.seq_len = 0;
        slot.matched_prefix_tokens = 0;
        slot.prefix_cached_full_chunks = 0;
        slot.last_cached_parent_id = prefix_cache_mod.NONE_ID;
        self.unpinSlotLora(slot);
        slot.in_use = false;
        self.syncSlotActiveTables(slot_id);
    }

    fn lookupPrefixCb(ctx: *anyopaque, slot_id: u16, prompt_tokens: []const u32) batch_sched.PrefixLookupResult {
        const self: *Qwen3BatchRuntime = @ptrCast(@alignCast(ctx));
        return self.lookupPrefix(slot_id, prompt_tokens);
    }

    pub fn lookupPrefix(self: *Qwen3BatchRuntime, slot_id: u16, prompt_tokens: []const u32) batch_sched.PrefixLookupResult {
        if (slot_id >= self.max_slots) return .{};
        self.resetSlotState(slot_id);
        const slot = &self.slots[slot_id];
        slot.in_use = true;
        const handle: u64 = @as(u64, slot_id) + 1;

        var pc = &(self.prefix_cache orelse return .{ .matched_tokens = 0, .prefix_handle = handle });
        if (!batch_slot_common.validatePrefixLookupPrompt(
            prompt_tokens,
            self.model.max_seq_len,
            self.model.config.vocab_size,
        )) {
            return .{ .matched_tokens = 0, .prefix_handle = handle };
        }

        const cap_full: usize = if (self.retired_pool != null)
            self.max_chunks
        else
            @min(self.max_chunks, self.active_per_slot);
        var match = pc.matchAndPin(prompt_tokens, slot.pinned_full_ids[0..cap_full], .{
            .max_match_tokens = prompt_tokens.len - 1,
            .allow_partial_tail = true,
            .require_gdn_snapshot = false,
        }) catch return .{ .matched_tokens = 0, .prefix_handle = handle };

        if (self.disk_prefix_cache != null) {
            for (slot.pinned_full_ids[0..match.full_block_count]) |eid| {
                self.maybeSpillLiveEntryToDisk(eid, false);
            }
            self.reloadMissingFullBlocksFromDisk(slot_id, prompt_tokens, &match, cap_full);
        }

        if (match.matched_tokens == 0) {
            return .{ .matched_tokens = 0, .prefix_handle = handle };
        }

        // Bind matched full blocks (`0` copy!).
        for (0..match.full_block_count) |ci| {
            const eid = slot.pinned_full_ids[ci];
            const h0 = pc.entryHandle(eid, 0) catch |err| {
                self.teardown_recovery_errors += 1;
                self.last_teardown_error = err;
                batch_slot_common.releasePrefixMatchSafe(
                    pc,
                    &match,
                    slot.pinned_full_ids[0..match.full_block_count],
                    self.teardownCounters(),
                );
                self.resetSlotState(slot_id);
                slot.in_use = true;
                return .{ .matched_tokens = 0, .prefix_handle = handle };
            };
            if (h0.storage == .active_tile) {
                slot.chunk_group_ids[ci] = h0.pool_slot_id;
                slot.chunk_is_shared[ci] = true;
            } else {
                // Retired full prefix block (always precedes active blocks).
                slot.retired_is_shared[ci] = true;
                slot.num_retired_chunks += 1;
            }
        }
        slot.pinned_full_count = match.full_block_count;
        slot.prefix_cached_full_chunks = match.full_block_count;
        slot.last_cached_parent_id = if (match.full_block_count > 0)
            slot.pinned_full_ids[match.full_block_count - 1]
        else
            prefix_cache_mod.NONE_ID;

        for (0..self.model.layers.len) |l| {
            _ = pc.populateLayerKvTables(
                slot.pinned_full_ids[0..match.full_block_count],
                @intCast(l),
                self.slotRetiredIdsSlice(l, slot_id),
                self.slotKvTilesSlice(l, slot_id),
            ) catch |err| {
                self.teardown_recovery_errors += 1;
                self.last_teardown_error = err;
                batch_slot_common.releasePrefixMatchSafe(
                    pc,
                    &match,
                    slot.pinned_full_ids[0..match.full_block_count],
                    self.teardownCounters(),
                );
                slot.pinned_full_count = 0;
                self.resetSlotState(slot_id);
                slot.in_use = true;
                return .{ .matched_tokens = 0, .prefix_handle = handle };
            };
        }

        // Handle partial tail match via GPU CoW copy into a private writable chunk group.
        var final_matched = match.full_block_count * self.model.chunk_tokens;
        if (match.tail_tokens > 0 and match.tail_entry_id != prefix_cache_mod.NONE_ID) {
            const tail_c = match.full_block_count;
            const tail_src_handle = pc.entryHandle(match.tail_entry_id, 0) catch null;
            if (tail_src_handle != null and tail_src_handle.?.storage == .active_tile and
                tail_c < slot.num_retired_chunks + self.active_per_slot)
            {
                if (self.acquireChunkGroup()) |dst_g| {
                    if (self.copyTailGroupGpu(tail_src_handle.?.pool_slot_id, dst_g, match.tail_tokens)) |_| {
                        slot.chunk_group_ids[tail_c] = dst_g;
                        slot.chunk_is_shared[tail_c] = false;
                        const a_idx: usize = tail_c - slot.num_retired_chunks;
                        for (0..self.model.layers.len) |l| {
                            const pair = self.poolTilePair(dst_g, l);
                            self.slotKvTilesSlice(l, slot_id)[a_idx] = attention.KvTilePair.fromTiles(pair.k, pair.v, .rgba16f);
                        }
                        final_matched += match.tail_tokens;
                    } else |err| {
                        self.prefix_cow_errors += 1;
                        self.last_prefix_cow_error = err;
                        self.releaseChunkGroup(dst_g);
                    }
                }
            }
            batch_slot_common.releaseTailPinSafe(pc, &match, self.teardownCounters());
        }

        @memcpy(slot.prompt_tokens[0..final_matched], prompt_tokens[0..final_matched]);
        slot.seq_len = final_matched;
        slot.matched_prefix_tokens = final_matched;
        if (final_matched > 0) {
            self.prefix_hits += 1;
            self.prefix_hit_tokens += final_matched;
        }
        return .{ .matched_tokens = final_matched, .prefix_handle = handle };
    }

    fn populatePrefixCacheAfterPrefill(
        self: *Qwen3BatchRuntime,
        slot_id: u32,
        is_final_chunk: bool,
        is_boundary_checkpoint: bool,
    ) void {
        var pc = &(self.prefix_cache orelse return);
        const slot = &self.slots[slot_id];
        if (slot.lora_slot != lora.NO_ADAPTER) return;
        const bs: u32 = self.model.chunk_tokens;
        const num_layers = self.model.layers.len;

        // Promote every newly completed full `bs`-token chunk into `PrefixCache` (`0` copy!).
        while ((slot.prefix_cached_full_chunks + 1) * bs <= slot.seq_len) {
            const c = slot.prefix_cached_full_chunks;
            if (!slot.chunk_is_shared[c] and slot.chunk_group_ids[c] != NONE_GROUP) {
                const gid = slot.chunk_group_ids[c];
                for (0..num_layers) |l| {
                    const pair = self.poolTilePair(gid, l);
                    self.scratch_handles[l] = prefix_cache_mod.KvBlockHandle.activeFromTiles(pair.k, pair.v, gid);
                }
                const tok_start: usize = @as(usize, c) * bs;
                const blk_tokens = slot.prompt_tokens[tok_start .. tok_start + bs];
                if (self.disk_prefix_cache != null and pc.freeEntries() == 0 and !pc.hasFullBlock(slot.last_cached_parent_id, blk_tokens)) {
                    batch_slot_common.evictOneForSpill(
                        &self.prefix_cache,
                        self.chunkPool(),
                        &self.retired_pool,
                        null,
                        self.scratch_evicted_handles,
                        self.teardownCounters(),
                        self.evictSpillHook(),
                    );
                }
                const ins = pc.insertFullBlock(
                    slot.last_cached_parent_id,
                    blk_tokens,
                    self.scratch_handles,
                    .{
                        .evict_if_full = true,
                        .evicted_handles_out = self.scratch_evicted_handles,
                        .pin_on_insert = true,
                    },
                ) catch break;

                if (ins.evicted != null) {
                    self.reclaimEvictedHandles(self.scratch_evicted_handles);
                }
                if (ins.already_existed) {
                    // Deduplicate: switch slot to existing shared entry and release duplicate chunk group.
                    const existing_h0 = pc.entryHandle(ins.entry_id, 0) catch break;
                    if (existing_h0.storage == .active_tile) {
                        self.releaseChunkGroup(gid);
                        slot.chunk_group_ids[c] = existing_h0.pool_slot_id;
                        const a_idx: usize = c - slot.num_retired_chunks;
                        for (0..num_layers) |l| {
                            const h_l = pc.entryHandle(ins.entry_id, @intCast(l)) catch break;
                            self.slotKvTilesSlice(l, slot_id)[a_idx] = h_l.toTilePair();
                        }
                    } else {
                        pc.unpin(ins.entry_id) catch |err| {
                            self.teardown_recovery_errors += 1;
                            self.last_teardown_error = err;
                        };
                        break;
                    }
                }
                slot.chunk_is_shared[c] = true;
                slot.pinned_full_ids[slot.pinned_full_count] = ins.entry_id;
                slot.pinned_full_count += 1;
                slot.last_cached_parent_id = ins.entry_id;
            }
            slot.prefix_cached_full_chunks += 1;
        }

        // Snapshot partial tail (`1..bs-1`) via GPU CoW into `PrefixCache` when either
        // the prompt completes OR a ChatML message-boundary checkpoint (`C15`, ADR-0020)
        // lands mid-tile (`insertBoundaryCheckpoint` marks intra-tile checkpoints `evict_first = true`).
        if (is_final_chunk or is_boundary_checkpoint) {
            const tail_len = slot.seq_len % bs;
            const tail_c = slot.seq_len / bs;
            if (tail_len > 0 and tail_c < self.max_chunks and
                !slot.chunk_is_shared[tail_c] and slot.chunk_group_ids[tail_c] != NONE_GROUP)
            {
                if (self.acquireChunkGroup()) |snap_g| {
                    if (self.copyTailGroupGpu(slot.chunk_group_ids[tail_c], snap_g, tail_len)) |_| {
                        for (0..num_layers) |l| {
                            const pair = self.poolTilePair(snap_g, l);
                            self.scratch_handles[l] = prefix_cache_mod.KvBlockHandle.activeFromTiles(pair.k, pair.v, snap_g);
                        }
                        const tok_start: usize = @as(usize, tail_c) * bs;
                        const tail_tokens = slot.prompt_tokens[tok_start .. tok_start + tail_len];
                        if (self.disk_prefix_cache != null and pc.freeEntries() == 0 and !pc.hasTailBlock(slot.last_cached_parent_id, tail_tokens)) {
                            batch_slot_common.evictOneForSpill(
                                &self.prefix_cache,
                                self.chunkPool(),
                                &self.retired_pool,
                                null,
                                self.scratch_evicted_handles,
                                self.teardownCounters(),
                                self.evictSpillHook(),
                            );
                        }
                        const ins_res = if (is_boundary_checkpoint)
                            pc.insertBoundaryCheckpoint(
                                slot.last_cached_parent_id,
                                tail_tokens,
                                self.scratch_handles,
                                .{
                                    .evict_if_full = true,
                                    .evicted_handles_out = self.scratch_evicted_handles,
                                    .pin_on_insert = false,
                                    .evict_first = true,
                                },
                            )
                        else
                            pc.insertTailBlock(
                                slot.last_cached_parent_id,
                                tail_tokens,
                                self.scratch_handles,
                                .{
                                    .evict_if_full = true,
                                    .evicted_handles_out = self.scratch_evicted_handles,
                                    .pin_on_insert = false,
                                },
                            );
                        if (ins_res) |ins| {
                            if (ins.evicted != null) {
                                self.reclaimEvictedHandles(self.scratch_evicted_handles);
                            }
                            if (ins.already_existed) {
                                self.releaseChunkGroup(snap_g);
                            }
                        } else |_| {
                            self.releaseChunkGroup(snap_g);
                        }
                    } else |err| {
                        self.prefix_cow_errors += 1;
                        self.last_prefix_cow_error = err;
                        self.releaseChunkGroup(snap_g);
                    }
                }
            }
        }
    }

    fn runPrefillWideChunk(
        self: *Qwen3BatchRuntime,
        slot_id: u32,
        tokens: []const u32,
        base_pos: u32,
        is_final_chunk: bool,
        compute_logits: bool,
    ) StepError!u32 {
        const m: u32 = @intCast(tokens.len);
        const model = self.model;
        if (m == 0) return error.InvalidArgument;
        if (@as(u64, base_pos) + m > model.max_seq_len) return error.PositionOutOfRange;
        for (tokens) |tid| {
            if (tid >= model.config.vocab_size) return error.TokenOutOfRange;
        }
        const slot = &self.slots[slot_id];
        const h = model.config.hidden_size;
        const kv_dim = model.config.num_key_value_heads * model.config.head_dim;

        const first_c: u32 = base_pos / model.chunk_tokens;
        const last_c: u32 = (base_pos + m - 1) / model.chunk_tokens;
        var ci: u32 = first_c;
        while (ci <= last_c) : (ci += 1) {
            if (!self.ensureSlotWritableChunk(slot_id, ci)) return error.PositionOutOfRange;
        }

        if (self.lora_registry) |reg| {
            const lslot = self.resolveValidatedSlotLora(reg, slot) catch return error.InvalidArgument;
            if (reg.activeAdapterCount() > 0 and lslot != lora.NO_ADAPTER) {
                return self.runPrefillWideChunkWithLora(reg, slot_id, lslot, tokens, base_pos, is_final_chunk, compute_logits);
            }
        }

        @memcpy(model.wp_token_ids_host[0..m], tokens);
        const last_l: usize = model.layers.len - 1;
        const allow_tail_prune = model.enable_prompt_tail_pruning and !model.compute_all_logits;
        const prune_non_final_last = allow_tail_prune and (!is_final_chunk or !compute_logits);
        const prune_final_last_to_m1 = allow_tail_prune and is_final_chunk and compute_logits and (m > 1);

        const has_retired = (self.retired_pool != null and slot.num_retired_chunks > 0);
        const rpool_bind: ?metal.BufferBinding = if (has_retired) self.retired_pool.?.binding(self.batch_buf) else null;
        const ret_plane_stride: u32 = if (has_retired) self.retired_pool.?.plane_stride_bytes else 0;
        const ret_chunk_stride: u32 = if (has_retired) self.retired_pool.?.chunk_stride_bytes else 0;
        const kv_len_after: u32 = base_pos + m;

        var frame = try model.compute.beginFrame(model.timeout_ms);
        errdefer frame.abort();

        try model.encodeEmbedLookupUnified(&frame, .{
            .weight = model.embed.weight,
            .scale_bias = model.embed.scale_bias,
            .tokens = .{ .token_ids = model.wp_token_ids_bind },
            .out = model.wp_x_bind,
            .m = m,
            .vocab_size = model.config.vocab_size,
            .hidden_size = h,
        }, model.wp_token_ids_host, model.wp_x_host, false);

        for (model.layers, 0..) |layer, l| {
            const is_last_layer = (l == last_l);
            const skip_last_rest = is_last_layer and prune_non_final_last;
            const tail_m1_last = is_last_layer and prune_final_last_to_m1;
            const slot_kv_bind = self.slotKvTilesBinding(l, slot_id);
            const slot_ret_ids_bind: ?metal.BufferBinding = if (has_retired) self.slotRetiredIdsBinding(l, slot_id) else null;

            try model.attn_pipes.encodeRmsNorm(&frame, .{
                .x = model.wp_x_bind,
                .w = layer.input_layernorm.binding,
                .y = model.wp_x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
            }, true);

            if (skip_last_rest) {
                // P0-B1 non-final chunk at L-1: write complete L-1 KvTiles so PrefixCache
                // & boundary checkpoints stay 100% intact across all layers, then stop!
                try model.encodeLinearGemmWithTile(&frame, layer.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                try model.encodeLinearGemmWithTile(&frame, layer.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                try model.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                    .q = model.wp_q_bind,
                    .k = model.wp_k_bind,
                    .v = model.wp_v_bind,
                    .q_norm = layer.q_norm,
                    .k_norm = layer.k_norm,
                    .kv_tiles = slot_kv_bind,
                    .num_tokens = m,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .start_pos = base_pos,
                    .chunk_tokens = model.chunk_tokens,
                    .num_retired_chunks = slot.num_retired_chunks,
                    .kv_only = true,
                    .rms_eps = model.config.rms_norm_eps,
                    .rope_theta = model.config.rope_theta,
                    .norm_dtype = layer.qk_norm_dtype,
                }, true);
                break;
            }

            const last_x_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            const last_x_norm_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.wp_x_norm_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };

            if (tail_m1_last) {
                try model.encodeLinearGemmWithTile(&frame, layer.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                try model.encodeLinearGemmWithTile(&frame, layer.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                try model.encodeLinearGemv(&frame, layer.q_proj, last_x_norm_bind, model.wp_q_bind, false);

                try model.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                    .q = model.wp_q_bind,
                    .k = model.wp_k_bind,
                    .v = model.wp_v_bind,
                    .q_norm = layer.q_norm,
                    .k_norm = layer.k_norm,
                    .kv_tiles = slot_kv_bind,
                    .num_tokens = m - 1,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .start_pos = base_pos,
                    .chunk_tokens = model.chunk_tokens,
                    .num_retired_chunks = slot.num_retired_chunks,
                    .kv_only = true,
                    .rms_eps = model.config.rms_norm_eps,
                    .rope_theta = model.config.rope_theta,
                    .norm_dtype = layer.qk_norm_dtype,
                }, true);
                const last_k_bind: metal.BufferBinding = .{
                    .buffer = model.scratch_buf,
                    .offset = model.wp_k_bind.offset + @as(u64, m - 1) * kv_dim * @sizeOf(f16),
                };
                const last_v_bind: metal.BufferBinding = .{
                    .buffer = model.scratch_buf,
                    .offset = model.wp_v_bind.offset + @as(u64, m - 1) * kv_dim * @sizeOf(f16),
                };
                try model.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                    .q = model.wp_q_bind,
                    .k = last_k_bind,
                    .v = last_v_bind,
                    .q_norm = layer.q_norm,
                    .k_norm = layer.k_norm,
                    .kv_tiles = slot_kv_bind,
                    .num_tokens = 1,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .start_pos = base_pos + m - 1,
                    .chunk_tokens = model.chunk_tokens,
                    .num_retired_chunks = slot.num_retired_chunks,
                    .kv_only = false,
                    .rms_eps = model.config.rms_norm_eps,
                    .rope_theta = model.config.rope_theta,
                    .norm_dtype = layer.qk_norm_dtype,
                }, false);

                try model.attn_pipes.encodeGqaCausalPrefillFlashAttn(&frame, .{
                    .q = model.wp_q_bind,
                    .kv_tiles = slot_kv_bind,
                    .retired_pool = rpool_bind,
                    .retired_chunk_ids = slot_ret_ids_bind,
                    .out = model.wp_attn_out_bind,
                    .num_q = 1,
                    .q_start_pos = base_pos + m - 1,
                    .kv_len = kv_len_after,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .chunk_tokens = model.chunk_tokens,
                    .num_retired_chunks = if (has_retired) slot.num_retired_chunks else 0,
                    .retired_plane_stride_bytes = ret_plane_stride,
                    .retired_chunk_stride_bytes = ret_chunk_stride,
                }, true);
            } else {
                try model.encodeQkvProj(&frame, layer.q_proj, layer.k_proj, layer.v_proj, model.wp_x_norm_bind, model.wp_q_bind, model.wp_k_bind, model.wp_v_bind, m, .gemm_wide, true);

                try model.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                    .q = model.wp_q_bind,
                    .k = model.wp_k_bind,
                    .v = model.wp_v_bind,
                    .q_norm = layer.q_norm,
                    .k_norm = layer.k_norm,
                    .kv_tiles = slot_kv_bind,
                    .num_tokens = m,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .start_pos = base_pos,
                    .chunk_tokens = model.chunk_tokens,
                    .num_retired_chunks = slot.num_retired_chunks,
                    .kv_only = false,
                    .rms_eps = model.config.rms_norm_eps,
                    .rope_theta = model.config.rope_theta,
                    .norm_dtype = layer.qk_norm_dtype,
                }, true);

                try model.attn_pipes.encodeGqaCausalPrefillFlashAttn(&frame, .{
                    .q = model.wp_q_bind,
                    .kv_tiles = slot_kv_bind,
                    .retired_pool = rpool_bind,
                    .retired_chunk_ids = slot_ret_ids_bind,
                    .out = model.wp_attn_out_bind,
                    .num_q = m,
                    .q_start_pos = base_pos,
                    .kv_len = kv_len_after,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .chunk_tokens = model.chunk_tokens,
                    .num_retired_chunks = if (has_retired) slot.num_retired_chunks else 0,
                    .retired_plane_stride_bytes = ret_plane_stride,
                    .retired_chunk_stride_bytes = ret_chunk_stride,
                }, true);
            }

            const eff_m: u32 = if (tail_m1_last) 1 else m;
            const eff_x_bind: metal.BufferBinding = if (tail_m1_last) last_x_bind else model.wp_x_bind;

            try gpu_ane_exec.encodeProjResidualAndPostNorm(
                model,
                &frame,
                layer.o_proj,
                layer.post_attention_layernorm,
                model.wp_attn_out_bind,
                eff_x_bind,
                model.wp_proj_out_bind,
                model.wp_x_norm_bind,
                eff_m,
                .gemm_wide,
                true,
            );

            switch (model.config.arch) {
                .qwen3_moe => {
                    const ws_ptr = &(model.wp_moe_ws.?);
                    const moe_args: moe.MoELayerArgs = .{
                        .x = model.wp_x_norm_bind,
                        .router = layer.router,
                        .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                        .expert_table = layer.expert_table,
                        .workspace = ws_ptr,
                        .workspace_buf = model.scratch_buf,
                        .residual = eff_x_bind,
                        .out = eff_x_bind,
                        .m = eff_m,
                        .num_experts = model.config.num_experts,
                        .top_k = model.config.num_experts_per_tok,
                        .hidden_size = h,
                        .intermediate_size = model.config.moe_intermediate_size,
                        .norm_topk_prob = model.config.norm_topk_prob,
                    };
                    try model.encodeMoELayerDispatch(&frame, layer, moe_args, true);
                },
                .qwen3_dense => {
                    try gpu_ane_exec.encodeDenseGateUpAct(
                        model,
                        &frame,
                        layer,
                        model.wp_x_norm_bind,
                        model.wp_dense_gate_bind,
                        model.wp_dense_up_bind,
                        model.wp_dense_act_bind,
                        eff_m,
                        .gemm_wide,
                        true,
                    );
                    try gpu_ane_exec.encodeDownResidual(
                        model,
                        &frame,
                        layer.dense_down,
                        model.wp_dense_act_bind,
                        eff_x_bind,
                        model.wp_proj_out_bind,
                        eff_m,
                        .gemm_wide,
                        true,
                    );
                },
            }
        }

        if (compute_logits) {
            const last_x_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            try model.attn_pipes.encodeRmsNorm(&frame, .{
                .x = last_x_bind,
                .w = model.final_norm.binding,
                .y = model.wp_x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = model.final_norm.dtype,
            }, true);
            try model.encodeLinearGemv(&frame, model.lm_head, model.wp_x_norm_bind, model.logits_bind, true);
            try model.moe_pipes.encodeArgmaxRows(&frame, .{
                .logits = model.logits_bind,
                .out_token_ids = model.out_token_id_bind,
                .num_rows = 1,
                .vocab_size = model.config.vocab_size,
                .logits_dtype = .f16,
            }, true);
        }

        const sig = try frame.commit();
        try model.compute.wait(sig, model.timeout_ms);
        slot.seq_len = kv_len_after;
        if (compute_logits) model.last_logits_row = 0;
        return if (compute_logits) model.out_token_ids_host[0] else 0;
    }

    fn runPrefillWideChunkWithLora(
        self: *Qwen3BatchRuntime,
        reg: *lora.LoraRegistry,
        slot_id: u32,
        lora_slot: u32,
        tokens: []const u32,
        base_pos: u32,
        is_final_chunk: bool,
        compute_logits: bool,
    ) StepError!u32 {
        _ = is_final_chunk;
        const m: u32 = @intCast(tokens.len);
        const m_usize: usize = tokens.len;
        const model = self.model;
        const slot = &self.slots[slot_id];
        const h = model.config.hidden_size;

        const qkv_mask = lora.TargetProjection.q_proj.bit() |
            lora.TargetProjection.k_proj.bit() |
            lora.TargetProjection.v_proj.bit();
        const o_mask = lora.TargetProjection.o_proj.bit();
        const gate_up_mask = lora.TargetProjection.gate_proj.bit() | lora.TargetProjection.up_proj.bit();
        const down_mask = lora.TargetProjection.down_proj.bit();

        @memcpy(model.wp_token_ids_host[0..m], tokens);
        const has_retired = (self.retired_pool != null and slot.num_retired_chunks > 0);
        const rpool_bind: ?metal.BufferBinding = if (has_retired) self.retired_pool.?.binding(self.batch_buf) else null;
        const ret_plane_stride: u32 = if (has_retired) self.retired_pool.?.plane_stride_bytes else 0;
        const ret_chunk_stride: u32 = if (has_retired) self.retired_pool.?.chunk_stride_bytes else 0;
        const kv_len_after: u32 = base_pos + m;

        var frame_opt: ?metal.Compute.Frame = null;
        errdefer if (frame_opt) |*f| f.abort();

        {
            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
            try model.encodeEmbedLookupUnified(f, .{
                .weight = model.embed.weight,
                .scale_bias = model.embed.scale_bias,
                .tokens = .{ .token_ids = model.wp_token_ids_bind },
                .out = model.wp_x_bind,
                .m = m,
                .vocab_size = model.config.vocab_size,
                .hidden_size = h,
            }, model.wp_token_ids_host, model.wp_x_host, false);
        }

        for (model.layers, 0..) |layer, l| {
            const slot_kv_bind = self.slotKvTilesBinding(l, slot_id);
            const slot_ret_ids_bind: ?metal.BufferBinding = if (has_retired) self.slotRetiredIdsBinding(l, slot_id) else null;

            const qkv_has_lora = reg.slotTargetsLayerMask(lora_slot, l, qkv_mask);
            {
                const had = (frame_opt != null);
                const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                try model.attn_pipes.encodeRmsNorm(f, .{
                    .x = model.wp_x_bind,
                    .w = layer.input_layernorm.binding,
                    .y = model.wp_x_norm_bind,
                    .num_rows = m,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = layer.input_layernorm.dtype,
                }, had);
                if (!qkv_has_lora) {
                    try model.encodeQkvProj(f, layer.q_proj, layer.k_proj, layer.v_proj, model.wp_x_norm_bind, model.wp_q_bind, model.wp_k_bind, model.wp_v_bind, m, .gemm_wide, true);
                } else {
                    try model.encodeLinearGemmWithTile(f, layer.q_proj, model.wp_x_norm_bind, model.wp_q_bind, m, true, true);
                    try model.encodeLinearGemmWithTile(f, layer.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, false);
                    try model.encodeLinearGemmWithTile(f, layer.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                }
            }
            if (qkv_has_lora) {
                try sme2_lora.flushOptionalFrame(model, &frame_opt);
                try reg.applySingleAdapterProjectionF16(lora_slot, l, .q_proj, model.wp_x_norm_host, model.wp_q_host, m_usize);
                try reg.applySingleAdapterProjectionF16(lora_slot, l, .k_proj, model.wp_x_norm_host, model.wp_k_host, m_usize);
                try reg.applySingleAdapterProjectionF16(lora_slot, l, .v_proj, model.wp_x_norm_host, model.wp_v_host, m_usize);
            }
            const o_has_lora = reg.slotTargetsLayerMask(lora_slot, l, o_mask);
            {
                const had = (frame_opt != null);
                const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                try model.attn_pipes.encodePrefillQkNormRopeKvWrite(f, .{
                    .q = model.wp_q_bind,
                    .k = model.wp_k_bind,
                    .v = model.wp_v_bind,
                    .q_norm = layer.q_norm,
                    .k_norm = layer.k_norm,
                    .kv_tiles = slot_kv_bind,
                    .num_tokens = m,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .start_pos = base_pos,
                    .chunk_tokens = model.chunk_tokens,
                    .num_retired_chunks = slot.num_retired_chunks,
                    .kv_only = false,
                    .rms_eps = model.config.rms_norm_eps,
                    .rope_theta = model.config.rope_theta,
                    .norm_dtype = layer.qk_norm_dtype,
                }, had);
                try model.attn_pipes.encodeGqaCausalPrefillFlashAttn(f, .{
                    .q = model.wp_q_bind,
                    .kv_tiles = slot_kv_bind,
                    .retired_pool = rpool_bind,
                    .retired_chunk_ids = slot_ret_ids_bind,
                    .out = model.wp_attn_out_bind,
                    .num_q = m,
                    .q_start_pos = base_pos,
                    .kv_len = kv_len_after,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .chunk_tokens = model.chunk_tokens,
                    .num_retired_chunks = if (has_retired) slot.num_retired_chunks else 0,
                    .retired_plane_stride_bytes = ret_plane_stride,
                    .retired_chunk_stride_bytes = ret_chunk_stride,
                }, true);
                if (!o_has_lora) {
                    try gpu_ane_exec.encodeProjResidualAndPostNorm(
                        model,
                        f,
                        layer.o_proj,
                        layer.post_attention_layernorm,
                        model.wp_attn_out_bind,
                        model.wp_x_bind,
                        model.wp_proj_out_bind,
                        model.wp_x_norm_bind,
                        m,
                        .gemm_wide,
                        true,
                    );
                } else {
                    try model.encodeLinearGemmWithTile(f, layer.o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, m, true, true);
                }
            }
            if (o_has_lora) {
                try sme2_lora.flushOptionalFrame(model, &frame_opt);
                try reg.applySingleAdapterProjectionF16(lora_slot, l, .o_proj, model.wp_attn_out_host, model.wp_proj_out_host, m_usize);
                const had = (frame_opt != null);
                const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                try gpu_ane_exec.encodeResidualThenRmsNorm(model, f, model.wp_x_bind, model.wp_proj_out_bind, layer.post_attention_layernorm, model.wp_x_norm_bind, m, had);
            }
            switch (model.config.arch) {
                .qwen3_moe => {
                    const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                    const ws_ptr = &(model.wp_moe_ws.?);
                    const moe_args: moe.MoELayerArgs = .{
                        .x = model.wp_x_norm_bind,
                        .router = layer.router,
                        .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                        .expert_table = layer.expert_table,
                        .workspace = ws_ptr,
                        .workspace_buf = model.scratch_buf,
                        .residual = model.wp_x_bind,
                        .out = model.wp_x_bind,
                        .m = m,
                        .num_experts = model.config.num_experts,
                        .top_k = model.config.num_experts_per_tok,
                        .hidden_size = h,
                        .intermediate_size = model.config.moe_intermediate_size,
                        .norm_topk_prob = model.config.norm_topk_prob,
                    };
                    try model.encodeMoELayerDispatch(f, layer, moe_args, true);
                },
                .qwen3_dense => {
                    const gu_has_lora = reg.slotTargetsLayerMask(lora_slot, l, gate_up_mask);
                    const dn_has_lora = reg.slotTargetsLayerMask(lora_slot, l, down_mask);
                    if (!gu_has_lora) {
                        const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                        try gpu_ane_exec.encodeDenseGateUpAct(
                            model,
                            f,
                            layer,
                            model.wp_x_norm_bind,
                            model.wp_dense_gate_bind,
                            model.wp_dense_up_bind,
                            model.wp_dense_act_bind,
                            m,
                            .gemm_wide,
                            true,
                        );
                    } else {
                        {
                            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                            try model.encodeLinearGemmWithTile(f, layer.dense_gate, model.wp_x_norm_bind, model.wp_dense_gate_bind, m, true, true);
                            try model.encodeLinearGemmWithTile(f, layer.dense_up, model.wp_x_norm_bind, model.wp_dense_up_bind, m, true, false);
                        }
                        try sme2_lora.flushOptionalFrame(model, &frame_opt);
                        try reg.applySingleAdapterProjectionF16(lora_slot, l, .gate_proj, model.wp_x_norm_host, model.wp_dense_gate_host, m_usize);
                        try reg.applySingleAdapterProjectionF16(lora_slot, l, .up_proj, model.wp_x_norm_host, model.wp_dense_up_host, m_usize);
                        {
                            const had = (frame_opt != null);
                            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                            try model.moe_pipes.encodeSiluMul(f, .{
                                .gate = model.wp_dense_gate_bind,
                                .up = model.wp_dense_up_bind,
                                .out = model.wp_dense_act_bind,
                                .count = m * model.config.intermediate_size,
                            }, had);
                        }
                    }
                    if (!dn_has_lora) {
                        const had = (frame_opt != null);
                        const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                        try gpu_ane_exec.encodeDownResidual(model, f, layer.dense_down, model.wp_dense_act_bind, model.wp_x_bind, model.wp_proj_out_bind, m, .gemm_wide, had);
                    } else {
                        {
                            const had = (frame_opt != null);
                            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                            try model.encodeLinearGemmWithTile(f, layer.dense_down, model.wp_dense_act_bind, model.wp_proj_out_bind, m, true, had);
                        }
                        try sme2_lora.flushOptionalFrame(model, &frame_opt);
                        try reg.applySingleAdapterProjectionF16(lora_slot, l, .down_proj, model.wp_dense_act_host, model.wp_proj_out_host, m_usize);
                        {
                            const had = (frame_opt != null);
                            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                            try model.moe_pipes.encodeResidualAdd(f, .{
                                .x = model.wp_x_bind,
                                .delta = model.wp_proj_out_bind,
                                .count = m * h,
                            }, had);
                        }
                    }
                },
            }
        }

        if (compute_logits) {
            const had = (frame_opt != null);
            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
            const last_x_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            try model.attn_pipes.encodeRmsNorm(f, .{
                .x = last_x_bind,
                .w = model.final_norm.binding,
                .y = model.wp_x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = model.final_norm.dtype,
            }, had);
            try model.encodeLinearGemv(f, model.lm_head, model.wp_x_norm_bind, model.logits_bind, true);
            try model.moe_pipes.encodeArgmaxRows(f, .{
                .logits = model.logits_bind,
                .out_token_ids = model.out_token_id_bind,
                .num_rows = 1,
                .vocab_size = model.config.vocab_size,
                .logits_dtype = .f16,
            }, true);
        }

        try sme2_lora.flushOptionalFrame(model, &frame_opt);
        slot.seq_len = kv_len_after;
        if (compute_logits) model.last_logits_row = 0;
        return if (compute_logits) model.out_token_ids_host[0] else 0;
    }

    fn runPrefillSubChunk(
        self: *Qwen3BatchRuntime,
        slot_id: u32,
        tokens: []const u32,
        base_pos: u32,
        compute_logits: bool,
    ) StepError!u32 {
        const m: u32 = @intCast(tokens.len);
        const model = self.model;
        if (m == 0) return error.InvalidArgument;
        if (@as(u64, base_pos) + m > model.max_seq_len) return error.PositionOutOfRange;
        for (tokens) |tid| {
            if (tid >= model.config.vocab_size) return error.TokenOutOfRange;
        }
        const slot = &self.slots[slot_id];
        const h = model.config.hidden_size;

        var acc_nodes: [attention.MAX_TREE_NODES]u16 = undefined;
        for (0..m) |i| {
            model.tree_token_ids_host[i] = tokens[i];
            model.tree_positions_host[i] = base_pos + @as(u32, @intCast(i));
            model.tree_ancestor_masks_host[i] = if (i == 63) ~@as(u64, 0) else (@as(u64, 1) << @as(u6, @intCast(i + 1))) - 1;
            acc_nodes[i] = @intCast(i);
        }

        const first_c: u32 = base_pos / model.chunk_tokens;
        const last_c: u32 = (base_pos + m - 1) / model.chunk_tokens;
        var ci: u32 = first_c;
        while (ci <= last_c) : (ci += 1) {
            if (!self.ensureSlotWritableChunk(slot_id, ci)) return error.PositionOutOfRange;
        }

        var frame_opt: ?metal.Compute.Frame = null;
        errdefer if (frame_opt) |*f| f.abort();

        {
            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
            try model.encodeEmbedLookupUnified(f, .{
                .weight = model.embed.weight,
                .scale_bias = model.embed.scale_bias,
                .tokens = .{ .token_ids = model.tree_token_ids_bind },
                .out = model.x_bind,
                .m = m,
                .vocab_size = model.config.vocab_size,
                .hidden_size = h,
            }, model.tree_token_ids_host, model.x_host, false);
        }

        for (model.layers, 0..) |layer, l| {
            {
                const had = (frame_opt != null);
                const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                try model.attn_pipes.encodeRmsNorm(f, .{
                    .x = model.x_bind,
                    .w = layer.input_layernorm.binding,
                    .y = model.x_norm_bind,
                    .num_rows = m,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = layer.input_layernorm.dtype,
                }, had);
            }

            if (model.has_sme2_weights) {
                _ = try sme2_lora.execLinearHetero(model, &frame_opt, layer.q_proj, model.x_norm_bind, model.x_norm_host, model.q_bind, model.q_host, m, true);
                _ = try sme2_lora.execLinearHetero(model, &frame_opt, layer.k_proj, model.x_norm_bind, model.x_norm_host, model.k_bind, model.k_host, m, false);
                _ = try sme2_lora.execLinearHetero(model, &frame_opt, layer.v_proj, model.x_norm_bind, model.x_norm_host, model.v_bind, model.v_host, m, false);
            } else {
                const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                try model.encodeQkvProj(f, layer.q_proj, layer.k_proj, layer.v_proj, model.x_norm_bind, model.q_bind, model.k_bind, model.v_bind, m, .gemm32, true);
            }

            {
                const had = (frame_opt != null);
                const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                const k_tree_bind = gpu_ane_exec.treeKBinding(model, l);
                const v_tree_bind = gpu_ane_exec.treeVBinding(model, l);
                try model.attn_pipes.encodeTreeQkNormRope(f, .{
                    .q = model.q_bind,
                    .k = model.k_bind,
                    .v = model.v_bind,
                    .q_norm = layer.q_norm,
                    .k_norm = layer.k_norm,
                    .positions = model.tree_positions_bind,
                    .k_tree_out = k_tree_bind,
                    .v_tree_out = v_tree_bind,
                    .num_nodes = m,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .rms_eps = model.config.rms_norm_eps,
                    .rope_theta = model.config.rope_theta,
                    .norm_dtype = layer.qk_norm_dtype,
                }, had);

                if (slot.num_retired_chunks > 0 and base_pos > 0) {
                    const rpool = self.retired_pool.?;
                    const ret_toks: u64 = @as(u64, slot.num_retired_chunks) * @as(u64, model.chunk_tokens);
                    try model.attn_pipes.encodeGqaTieredTreeVerifyAttn(f, .{
                        .q = model.q_bind,
                        .kv_tiles = if (@as(u64, base_pos) > ret_toks) self.slotKvTilesBinding(l, slot_id) else null,
                        .retired_pool = rpool.binding(self.batch_buf),
                        .retired_chunk_ids = self.slotRetiredIdsBinding(l, slot_id),
                        .base_pos = base_pos,
                        .k_tree = k_tree_bind,
                        .v_tree = v_tree_bind,
                        .ancestor_masks = model.tree_ancestor_masks_bind,
                        .out = model.attn_out_bind,
                        .scratch = model.gqa_tree_scratch_bind,
                        .max_splits = attention.MAX_SPLITS,
                        .num_nodes = m,
                        .num_q_heads = model.config.num_attention_heads,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .chunk_tokens = model.chunk_tokens,
                        .num_retired_chunks = slot.num_retired_chunks,
                        .retired_plane_stride_bytes = rpool.plane_stride_bytes,
                        .retired_chunk_stride_bytes = rpool.chunk_stride_bytes,
                    }, true);
                } else {
                    try model.attn_pipes.encodeGqaTreeVerifyAttn(f, .{
                        .q = model.q_bind,
                        .kv_tiles = if (base_pos > 0) self.slotKvTilesBinding(l, slot_id) else null,
                        .base_pos = base_pos,
                        .k_tree = k_tree_bind,
                        .v_tree = v_tree_bind,
                        .ancestor_masks = model.tree_ancestor_masks_bind,
                        .out = model.attn_out_bind,
                        .scratch = model.gqa_tree_scratch_bind,
                        .max_splits = attention.MAX_SPLITS,
                        .num_nodes = m,
                        .num_q_heads = model.config.num_attention_heads,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .chunk_tokens = model.chunk_tokens,
                    }, true);
                }
            }

            if (model.has_sme2_weights) {
                _ = try sme2_lora.execLinearHetero(model, &frame_opt, layer.o_proj, model.attn_out_bind, model.attn_out_host, model.proj_out_bind, model.proj_out_host, m, true);
                const had = (frame_opt != null);
                const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                try gpu_ane_exec.encodeResidualThenRmsNorm(model, f, model.x_bind, model.proj_out_bind, layer.post_attention_layernorm, model.x_norm_bind, m, had);
            } else {
                const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                try gpu_ane_exec.encodeProjResidualAndPostNorm(
                    model,
                    f,
                    layer.o_proj,
                    layer.post_attention_layernorm,
                    model.attn_out_bind,
                    model.x_bind,
                    model.proj_out_bind,
                    model.x_norm_bind,
                    m,
                    .gemm32,
                    true,
                );
            }

            switch (model.config.arch) {
                .qwen3_moe => {
                    const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                    var layer_ws = model.moe_ws.?;
                    layer_ws.schedule_header_off = model.layer_sched_hdr_base_off + @as(u64, l) * 64;
                    const moe_args: moe.MoELayerArgs = .{
                        .x = model.x_norm_bind,
                        .router = layer.router,
                        .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                        .expert_table = layer.expert_table,
                        .workspace = &layer_ws,
                        .workspace_buf = model.scratch_buf,
                        .residual = model.x_bind,
                        .out = model.x_bind,
                        .m = m,
                        .num_experts = model.config.num_experts,
                        .top_k = model.config.num_experts_per_tok,
                        .hidden_size = h,
                        .intermediate_size = model.config.moe_intermediate_size,
                        .norm_topk_prob = model.config.norm_topk_prob,
                    };
                    try model.encodeMoELayerDispatch(f, layer, moe_args, true);
                },
                .qwen3_dense => {
                    if (model.has_sme2_weights) {
                        _ = try sme2_lora.execLinearHetero(model, &frame_opt, layer.dense_gate, model.x_norm_bind, model.x_norm_host, model.dense_gate_bind, model.dense_gate_host, m, true);
                        _ = try sme2_lora.execLinearHetero(model, &frame_opt, layer.dense_up, model.x_norm_bind, model.x_norm_host, model.dense_up_bind, model.dense_up_host, m, false);
                        {
                            const had = (frame_opt != null);
                            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                            try model.moe_pipes.encodeSiluMul(f, .{
                                .gate = model.dense_gate_bind,
                                .up = model.dense_up_bind,
                                .out = model.dense_act_bind,
                                .count = m * model.config.intermediate_size,
                            }, had);
                        }
                        _ = try sme2_lora.execLinearHetero(model, &frame_opt, layer.dense_down, model.dense_act_bind, model.dense_act_host, model.proj_out_bind, model.proj_out_host, m, true);
                        {
                            const had = (frame_opt != null);
                            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                            try model.moe_pipes.encodeResidualAdd(f, .{
                                .x = model.x_bind,
                                .delta = model.proj_out_bind,
                                .count = m * h,
                            }, had);
                        }
                    } else {
                        const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                        try gpu_ane_exec.encodeDenseGateUpAct(
                            model,
                            f,
                            layer,
                            model.x_norm_bind,
                            model.dense_gate_bind,
                            model.dense_up_bind,
                            model.dense_act_bind,
                            m,
                            .gemm32,
                            true,
                        );
                        try gpu_ane_exec.encodeDownResidual(
                            model,
                            f,
                            layer.dense_down,
                            model.dense_act_bind,
                            model.x_bind,
                            model.proj_out_bind,
                            m,
                            .gemm32,
                            true,
                        );
                    }
                },
            }
        }

        // Commit accepted causal K/V rows straight into this slot's private IOSurface tiles.
        {
            const had = (frame_opt != null);
            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
            var first_commit = true;
            var offset: u32 = 0;
            while (offset < m) {
                const cur_base = base_pos + offset;
                const c0: u32 = cur_base / model.chunk_tokens;
                const max_end: u32 = (c0 + 2) * model.chunk_tokens;
                const take: u32 = @min(m - offset, max_end - cur_base);
                const crosses = ((cur_base + take - 1) / model.chunk_tokens) > c0;
                const g0 = slot.chunk_group_ids[c0];
                const g1: u32 = if (crosses) slot.chunk_group_ids[c0 + 1] else NONE_GROUP;
                for (0..model.layers.len) |l| {
                    const t0 = self.poolTilePair(g0, l);
                    const t1 = if (crosses) self.poolTilePair(g1, l) else null;
                    try model.attn_pipes.encodeKvTreeCommit(f, .{
                        .k_tree = gpu_ane_exec.treeKBinding(model, l),
                        .v_tree = gpu_ane_exec.treeVBinding(model, l),
                        .accepted_nodes = .{ .inline_u16 = acc_nodes[offset .. offset + take] },
                        .accepted_count = take,
                        .k_tile0 = t0.k,
                        .v_tile0 = t0.v,
                        .k_tile1 = if (t1) |p| p.k else null,
                        .v_tile1 = if (t1) |p| p.v else null,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .base_pos = cur_base,
                        .chunk_tokens = model.chunk_tokens,
                    }, if (first_commit) had else false);
                    first_commit = false;
                }
                offset += take;
            }
        }

        if (compute_logits) {
            const had = (frame_opt != null);
            const f = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
            const last_x_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            try model.attn_pipes.encodeRmsNorm(f, .{
                .x = last_x_bind,
                .w = model.final_norm.binding,
                .y = model.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = model.final_norm.dtype,
            }, had);
            if (model.has_sme2_weights) {
                _ = try sme2_lora.execLinearHetero(model, &frame_opt, model.lm_head, model.x_norm_bind, model.x_norm_host, model.logits_bind, model.logits_mut_host, 1, true);
                const f2 = try sme2_lora.ensureOptionalFrame(model, &frame_opt);
                try model.moe_pipes.encodeArgmaxRows(f2, .{
                    .logits = model.logits_bind,
                    .out_token_ids = model.out_token_id_bind,
                    .num_rows = 1,
                    .vocab_size = model.config.vocab_size,
                    .logits_dtype = .f16,
                }, false);
            } else {
                try model.encodeLinearGemv(f, model.lm_head, model.x_norm_bind, model.logits_bind, true);
                try model.moe_pipes.encodeArgmaxRows(f, .{
                    .logits = model.logits_bind,
                    .out_token_ids = model.out_token_id_bind,
                    .num_rows = 1,
                    .vocab_size = model.config.vocab_size,
                    .logits_dtype = .f16,
                }, true);
            }
        }

        try sme2_lora.flushOptionalFrame(model, &frame_opt);
        slot.seq_len = base_pos + m;
        if (compute_logits) model.last_logits_row = 0;
        return if (compute_logits) model.out_token_ids_host[0] else 0;
    }

    fn prefillSlotCb(ctx: *anyopaque, chunk: *const batch_sched.PrefillChunkView) batch_sched.BackendError!batch_sched.PrefillResult {
        const self: *Qwen3BatchRuntime = @ptrCast(@alignCast(ctx));
        return self.prefillSlot(chunk);
    }

    pub fn prefillSlot(self: *Qwen3BatchRuntime, chunk: *const batch_sched.PrefillChunkView) batch_sched.BackendError!batch_sched.PrefillResult {
        if (chunk.slot_id >= self.max_slots or chunk.tokens.len == 0) return error.InvalidState;
        if (@as(u64, chunk.start_pos) + chunk.tokens.len > self.model.max_seq_len) return error.PrefillFailed;
        for (chunk.tokens) |tid| {
            if (tid >= self.model.config.vocab_size) return error.PrefillFailed;
        }
        const cold_active = (self.model.cold_rt != null);
        if (cold_active) {
            if (self.disk_prefix_cache) |*dpc| dpc.enterDecodeCriticalRead();
        }
        defer if (cold_active) {
            if (self.disk_prefix_cache) |*dpc| dpc.exitDecodeCriticalRead();
        };
        const slot = &self.slots[chunk.slot_id];
        if (!slot.in_use) {
            self.resetSlotState(chunk.slot_id);
            slot.in_use = true;
        }
        @memcpy(
            slot.prompt_tokens[chunk.start_pos .. chunk.start_pos + chunk.tokens.len],
            chunk.tokens,
        );

        const use_wide = (self.gpu_prefill_mode == .wide and self.model.usesWideGpuPrefill());
        const sub_cap: usize = if (use_wide) blk: {
            const wcap = self.model.wide_prefill_max_tokens;
            break :blk if (self.retired_pool != null) @min(wcap, self.model.chunk_tokens) else wcap;
        } else self.model.max_tree_nodes;
        var off: usize = 0;
        var last_argmax: u32 = 0;
        while (off < chunk.tokens.len) {
            const take = @min(sub_cap, chunk.tokens.len - off);
            const sub_pos = chunk.start_pos + @as(u32, @intCast(off));
            const at_chunk_end = (off + take == chunk.tokens.len);
            const is_last = at_chunk_end and chunk.is_final_chunk;
            const is_boundary = at_chunk_end and chunk.is_message_boundary_checkpoint;
            last_argmax = if (use_wide)
                self.runPrefillWideChunk(
                    chunk.slot_id,
                    chunk.tokens[off .. off + take],
                    sub_pos,
                    is_last,
                    is_last,
                ) catch return error.PrefillFailed
            else
                self.runPrefillSubChunk(
                    chunk.slot_id,
                    chunk.tokens[off .. off + take],
                    sub_pos,
                    is_last,
                ) catch return error.PrefillFailed;
            self.populatePrefixCacheAfterPrefill(chunk.slot_id, is_last, is_boundary);
            self.maybeRetireSlotExcess(chunk.slot_id);
            off += take;
        }

        if (chunk.is_final_chunk) {
            const first_tok: u32 = if (chunk.temperature > 0.0)
                self.model.sampleFromLastLogits(chunk.temperature, chunk.rng.random(), self.p_res) catch return error.PrefillFailed
            else
                last_argmax;
            return .{ .first_token = first_tok };
        }
        return .{};
    }

    fn stepDecodeBatchCb(
        ctx: *anyopaque,
        view: *const batch_sched.BatchStepView,
        out_next_tokens: []u32,
    ) batch_sched.BackendError!void {
        const self: *Qwen3BatchRuntime = @ptrCast(@alignCast(ctx));
        return self.stepDecodeBatch(view, out_next_tokens);
    }

    /// Advances all `B = view.batchSize()` (`1 <= B <= max_slots`) active decode
    /// slots in ONE batched `M = B` GPU/SME2 pass (`0` heap allocations).
    pub fn stepDecodeBatch(
        self: *Qwen3BatchRuntime,
        view: *const batch_sched.BatchStepView,
        out_next_tokens: []u32,
    ) batch_sched.BackendError!void {
        const b_usize = view.batchSize();
        if (b_usize == 0 or b_usize > self.max_slots or out_next_tokens.len < b_usize) {
            return error.InvalidState;
        }
        const cold_active = (self.model.cold_rt != null);
        if (cold_active) {
            if (self.disk_prefix_cache) |*dpc| dpc.enterDecodeCriticalRead();
        }
        defer if (cold_active) {
            if (self.disk_prefix_cache) |*dpc| dpc.exitDecodeCriticalRead();
        };
        const b_u32: u32 = @intCast(b_usize);
        const model = self.model;
        const h = model.config.hidden_size;
        const v_size: usize = model.config.vocab_size;

        var max_seq: u32 = 0;
        for (0..b_usize) |bi| {
            const sid: u32 = view.slot_ids[bi];
            const tok = view.input_tokens[bi];
            const pos = view.seq_positions[bi];
            if (sid >= self.max_slots or tok >= model.config.vocab_size or pos >= model.max_seq_len) {
                return error.DecodeFailed;
            }
            const c = pos / model.chunk_tokens;
            if (!self.ensureSlotWritableChunk(sid, c)) return error.SlotUnavailable;
            model.tree_token_ids_host[bi] = tok;
            max_seq = @max(max_seq, pos + 1);
        }

        // Populate per-layer bindless KV write slots and tiered GQA slot descriptors.
        for (0..model.layers.len) |l| {
            const w_slots = self.layerWriteSlotsSlice(l);
            const g_descs = self.layerGqaDescsSlice(l);
            for (0..b_usize) |bi| {
                const sid: u32 = view.slot_ids[bi];
                const pos = view.seq_positions[bi];
                const slot = &self.slots[sid];
                const c = pos / model.chunk_tokens;
                const pair = self.poolTilePair(slot.chunk_group_ids[c], l);
                w_slots[bi] = attention.BatchKvWriteSlot.fromTiles(pair.k, pair.v, pos, model.chunk_tokens);
                g_descs[bi] = .{
                    .seq_len = pos + 1,
                    .tile_table_offset = sid * self.active_per_slot,
                    .retired_offset = sid * self.max_retired_per_slot,
                    .num_retired_chunks = slot.num_retired_chunks,
                };
            }
        }

        // Strict zero-overhead W19 gate OUTSIDE the transformer layer loop:
        // when `active_adapters == 0` or no active slot in this batch selects a LoRA,
        // the base `stepDecodeBatch` loop executes with ZERO extra branches.
        if (self.lora_registry) |reg| {
            var batch_lora: [batch_sched.MAX_BATCH_SLOTS]u32 = @splat(lora.NO_ADAPTER);
            var any_lora = false;
            for (0..b_usize) |bi| {
                const sid: u32 = view.slot_ids[bi];
                const lslot = try self.resolveValidatedSlotLora(reg, &self.slots[sid]);
                batch_lora[bi] = lslot;
                if (lslot != lora.NO_ADAPTER) any_lora = true;
            }
            if (any_lora and reg.activeAdapterCount() > 0) {
                return self.stepDecodeBatchWithLora(reg, view, batch_lora[0..b_usize], max_seq, out_next_tokens);
            }
        }

        var frame_opt: ?metal.Compute.Frame = null;
        errdefer if (frame_opt) |*f| f.abort();

        {
            const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
            model.encodeEmbedLookupUnified(f, .{
                .weight = model.embed.weight,
                .scale_bias = model.embed.scale_bias,
                .tokens = .{ .token_ids = model.tree_token_ids_bind },
                .out = model.x_bind,
                .m = b_u32,
                .vocab_size = model.config.vocab_size,
                .hidden_size = h,
            }, model.tree_token_ids_host, model.x_host, false) catch return error.DecodeFailed;
        }

        const ret_pool_bind: ?metal.BufferBinding = if (self.retired_pool) |rp| rp.binding(self.batch_buf) else null;
        const ret_plane_stride: u32 = if (self.retired_pool) |rp| rp.plane_stride_bytes else 0;
        const ret_chunk_stride: u32 = if (self.retired_pool) |rp| rp.chunk_stride_bytes else 0;

        for (model.layers, 0..) |layer, l| {
            {
                const had = (frame_opt != null);
                const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                model.attn_pipes.encodeRmsNorm(f, .{
                    .x = model.x_bind,
                    .w = layer.input_layernorm.binding,
                    .y = model.x_norm_bind,
                    .num_rows = b_u32,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = layer.input_layernorm.dtype,
                }, had) catch return error.DecodeFailed;
            }

            if (model.has_sme2_weights) {
                _ = sme2_lora.execLinearHetero(model, &frame_opt, layer.q_proj, model.x_norm_bind, model.x_norm_host, model.q_bind, model.q_host, b_u32, true) catch return error.DecodeFailed;
                _ = sme2_lora.execLinearHetero(model, &frame_opt, layer.k_proj, model.x_norm_bind, model.x_norm_host, model.k_bind, model.k_host, b_u32, false) catch return error.DecodeFailed;
                _ = sme2_lora.execLinearHetero(model, &frame_opt, layer.v_proj, model.x_norm_bind, model.x_norm_host, model.v_bind, model.v_host, b_u32, false) catch return error.DecodeFailed;
            } else {
                const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                model.encodeQkvProj(f, layer.q_proj, layer.k_proj, layer.v_proj, model.x_norm_bind, model.q_bind, model.k_bind, model.v_bind, b_u32, .gemm32, true) catch return error.DecodeFailed;
            }

            {
                const had = (frame_opt != null);
                const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                model.attn_pipes.encodeBatchQkNormRopeKvWrite(f, .{
                    .q = model.q_bind,
                    .k = model.k_bind,
                    .v = model.v_bind,
                    .q_norm = layer.q_norm,
                    .k_norm = layer.k_norm,
                    .slots = self.layerWriteSlotsBinding(l),
                    .batch_size = b_u32,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .chunk_tokens = model.chunk_tokens,
                    .rms_eps = model.config.rms_norm_eps,
                    .rope_theta = model.config.rope_theta,
                    .norm_dtype = layer.qk_norm_dtype,
                }, had) catch return error.DecodeFailed;

                model.attn_pipes.encodeBatchGqaDecodeAttn(f, .{
                    .q = model.q_bind,
                    .kv_tiles = self.layerKvTilesBinding(l),
                    .retired_pool = ret_pool_bind,
                    .retired_chunk_ids = if (ret_pool_bind != null) self.layerRetiredIdsBinding(l) else null,
                    .slots = self.layerGqaDescsBinding(l),
                    .out = model.attn_out_bind,
                    .scratch = self.gqa_batch_scratch_bind,
                    .max_splits = attention.MAX_SPLITS,
                    .batch_size = b_u32,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .max_seq_len = max_seq,
                    .chunk_tokens = model.chunk_tokens,
                    .retired_plane_stride_bytes = ret_plane_stride,
                    .retired_chunk_stride_bytes = ret_chunk_stride,
                }, true) catch return error.DecodeFailed;
            }

            if (model.has_sme2_weights) {
                _ = sme2_lora.execLinearHetero(model, &frame_opt, layer.o_proj, model.attn_out_bind, model.attn_out_host, model.proj_out_bind, model.proj_out_host, b_u32, true) catch return error.DecodeFailed;
                const had = (frame_opt != null);
                const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                gpu_ane_exec.encodeResidualThenRmsNorm(model, f, model.x_bind, model.proj_out_bind, layer.post_attention_layernorm, model.x_norm_bind, b_u32, had) catch return error.DecodeFailed;
            } else {
                const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                gpu_ane_exec.encodeProjResidualAndPostNorm(
                    model,
                    f,
                    layer.o_proj,
                    layer.post_attention_layernorm,
                    model.attn_out_bind,
                    model.x_bind,
                    model.proj_out_bind,
                    model.x_norm_bind,
                    b_u32,
                    .gemm32,
                    true,
                ) catch return error.DecodeFailed;
            }

            switch (model.config.arch) {
                .qwen3_moe => {
                    const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                    var layer_ws = model.moe_ws.?;
                    layer_ws.schedule_header_off = model.layer_sched_hdr_base_off + @as(u64, l) * 64;
                    const moe_args: moe.MoELayerArgs = .{
                        .x = model.x_norm_bind,
                        .router = layer.router,
                        .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                        .expert_table = layer.expert_table,
                        .workspace = &layer_ws,
                        .workspace_buf = model.scratch_buf,
                        .residual = model.x_bind,
                        .out = model.x_bind,
                        .m = b_u32,
                        .num_experts = model.config.num_experts,
                        .top_k = model.config.num_experts_per_tok,
                        .hidden_size = h,
                        .intermediate_size = model.config.moe_intermediate_size,
                        .norm_topk_prob = model.config.norm_topk_prob,
                    };
                    model.encodeMoELayerDispatch(f, layer, moe_args, true) catch return error.DecodeFailed;
                },
                .qwen3_dense => {
                    if (model.has_sme2_weights) {
                        _ = sme2_lora.execLinearHetero(model, &frame_opt, layer.dense_gate, model.x_norm_bind, model.x_norm_host, model.dense_gate_bind, model.dense_gate_host, b_u32, true) catch return error.DecodeFailed;
                        _ = sme2_lora.execLinearHetero(model, &frame_opt, layer.dense_up, model.x_norm_bind, model.x_norm_host, model.dense_up_bind, model.dense_up_host, b_u32, false) catch return error.DecodeFailed;
                        {
                            const had = (frame_opt != null);
                            const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                            model.moe_pipes.encodeSiluMul(f, .{
                                .gate = model.dense_gate_bind,
                                .up = model.dense_up_bind,
                                .out = model.dense_act_bind,
                                .count = b_u32 * model.config.intermediate_size,
                            }, had) catch return error.DecodeFailed;
                        }
                        _ = sme2_lora.execLinearHetero(model, &frame_opt, layer.dense_down, model.dense_act_bind, model.dense_act_host, model.proj_out_bind, model.proj_out_host, b_u32, true) catch return error.DecodeFailed;
                        {
                            const had = (frame_opt != null);
                            const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                            model.moe_pipes.encodeResidualAdd(f, .{
                                .x = model.x_bind,
                                .delta = model.proj_out_bind,
                                .count = b_u32 * h,
                            }, had) catch return error.DecodeFailed;
                        }
                    } else {
                        const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                        gpu_ane_exec.encodeDenseGateUpAct(
                            model,
                            f,
                            layer,
                            model.x_norm_bind,
                            model.dense_gate_bind,
                            model.dense_up_bind,
                            model.dense_act_bind,
                            b_u32,
                            .gemm32,
                            true,
                        ) catch return error.DecodeFailed;
                        gpu_ane_exec.encodeDownResidual(
                            model,
                            f,
                            layer.dense_down,
                            model.dense_act_bind,
                            model.x_bind,
                            model.proj_out_bind,
                            b_u32,
                            .gemm32,
                            true,
                        ) catch return error.DecodeFailed;
                    }
                },
            }
        }

        // Batched `M = B` final norm + `lm_head` + `argmax`.
        {
            const had = (frame_opt != null);
            const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
            model.attn_pipes.encodeRmsNorm(f, .{
                .x = model.x_bind,
                .w = model.final_norm.binding,
                .y = model.x_norm_bind,
                .num_rows = b_u32,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = model.final_norm.dtype,
            }, had) catch return error.DecodeFailed;
        }
        if (model.has_sme2_weights) {
            _ = sme2_lora.execLinearHetero(model, &frame_opt, model.lm_head, model.x_norm_bind, model.x_norm_host, model.logits_bind, model.logits_mut_host, b_u32, true) catch return error.DecodeFailed;
            const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
            model.moe_pipes.encodeArgmaxRows(f, .{
                .logits = model.logits_bind,
                .out_token_ids = model.out_token_id_bind,
                .num_rows = b_u32,
                .vocab_size = model.config.vocab_size,
                .logits_dtype = .f16,
            }, false) catch return error.DecodeFailed;
        } else {
            const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
            model.encodeLinearGemm(f, model.lm_head, model.x_norm_bind, model.logits_bind, b_u32, true) catch return error.DecodeFailed;
            model.moe_pipes.encodeArgmaxRows(f, .{
                .logits = model.logits_bind,
                .out_token_ids = model.out_token_id_bind,
                .num_rows = b_u32,
                .vocab_size = model.config.vocab_size,
                .logits_dtype = .f16,
            }, true) catch return error.DecodeFailed;
        }

        sme2_lora.flushOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;

        // Per-slot `D11` isolated sampling & seq_len update.
        for (0..b_usize) |bi| {
            const sid: u32 = view.slot_ids[bi];
            const temp = view.temperatures[bi];
            if (temp > 0.0) {
                const row = model.logits_host[bi * v_size .. (bi + 1) * v_size];
                accept_mod.softmaxRow(f16, row, temp, self.p_res) catch return error.DecodeFailed;
                out_next_tokens[bi] = accept_mod.sampleCategorical(self.p_res[0..v_size], view.rngs[bi].random());
            } else {
                out_next_tokens[bi] = model.out_token_ids_host[bi];
            }
            self.slots[sid].seq_len = view.seq_positions[bi] + 1;
            self.maybeRetireSlotExcess(sid);
        }

        self.decode_batch_steps += 1;
        self.decode_batch_tokens += b_usize;
    }

    /// Heterogeneous multi-LoRA `C14` continuous-batching decode step (`W19`):
    /// concurrent slots in one batch may mix base-only (`NO_ADAPTER`) and distinct
    /// hot-loaded LoRA adapters over a single shared wired base `.amf`.
    fn stepDecodeBatchWithLora(
        self: *Qwen3BatchRuntime,
        reg: *lora.LoraRegistry,
        view: *const batch_sched.BatchStepView,
        batch_lora_slots: []const u32,
        max_seq: u32,
        out_next_tokens: []u32,
    ) batch_sched.BackendError!void {
        const b_usize = view.batchSize();
        const b_u32: u32 = @intCast(b_usize);
        const model = self.model;
        const h = model.config.hidden_size;
        const v_size: usize = model.config.vocab_size;

        const qkv_mask = lora.TargetProjection.q_proj.bit() |
            lora.TargetProjection.k_proj.bit() |
            lora.TargetProjection.v_proj.bit();
        const o_mask = lora.TargetProjection.o_proj.bit();
        const gate_up_mask = lora.TargetProjection.gate_proj.bit() | lora.TargetProjection.up_proj.bit();
        const down_mask = lora.TargetProjection.down_proj.bit();

        var frame_opt: ?metal.Compute.Frame = null;
        errdefer if (frame_opt) |*f| f.abort();

        {
            const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
            model.encodeEmbedLookupUnified(f, .{
                .weight = model.embed.weight,
                .scale_bias = model.embed.scale_bias,
                .tokens = .{ .token_ids = model.tree_token_ids_bind },
                .out = model.x_bind,
                .m = b_u32,
                .vocab_size = model.config.vocab_size,
                .hidden_size = h,
            }, model.tree_token_ids_host, model.x_host, false) catch return error.DecodeFailed;
        }

        const ret_pool_bind: ?metal.BufferBinding = if (self.retired_pool) |rp| rp.binding(self.batch_buf) else null;
        const ret_plane_stride: u32 = if (self.retired_pool) |rp| rp.plane_stride_bytes else 0;
        const ret_chunk_stride: u32 = if (self.retired_pool) |rp| rp.chunk_stride_bytes else 0;

        for (model.layers, 0..) |layer, l| {
            {
                const had = (frame_opt != null);
                const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                model.attn_pipes.encodeRmsNorm(f, .{
                    .x = model.x_bind,
                    .w = layer.input_layernorm.binding,
                    .y = model.x_norm_bind,
                    .num_rows = b_u32,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = layer.input_layernorm.dtype,
                }, had) catch return error.DecodeFailed;
                model.encodeLinearGemm(f, layer.q_proj, model.x_norm_bind, model.q_bind, b_u32, true) catch return error.DecodeFailed;
                model.encodeLinearGemm(f, layer.k_proj, model.x_norm_bind, model.k_bind, b_u32, false) catch return error.DecodeFailed;
                model.encodeLinearGemm(f, layer.v_proj, model.x_norm_bind, model.v_bind, b_u32, false) catch return error.DecodeFailed;
            }
            if (reg.batchTargetsLayerMask(batch_lora_slots, l, qkv_mask)) {
                sme2_lora.flushOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                reg.applyBatchProjectionF16(batch_lora_slots, l, .q_proj, model.x_norm_host, model.q_host) catch return error.DecodeFailed;
                reg.applyBatchProjectionF16(batch_lora_slots, l, .k_proj, model.x_norm_host, model.k_host) catch return error.DecodeFailed;
                reg.applyBatchProjectionF16(batch_lora_slots, l, .v_proj, model.x_norm_host, model.v_host) catch return error.DecodeFailed;
            }
            {
                const had = (frame_opt != null);
                const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                model.attn_pipes.encodeBatchQkNormRopeKvWrite(f, .{
                    .q = model.q_bind,
                    .k = model.k_bind,
                    .v = model.v_bind,
                    .q_norm = layer.q_norm,
                    .k_norm = layer.k_norm,
                    .slots = self.layerWriteSlotsBinding(l),
                    .batch_size = b_u32,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .chunk_tokens = model.chunk_tokens,
                    .rms_eps = model.config.rms_norm_eps,
                    .rope_theta = model.config.rope_theta,
                    .norm_dtype = layer.qk_norm_dtype,
                }, had) catch return error.DecodeFailed;
                model.attn_pipes.encodeBatchGqaDecodeAttn(f, .{
                    .q = model.q_bind,
                    .kv_tiles = self.layerKvTilesBinding(l),
                    .retired_pool = ret_pool_bind,
                    .retired_chunk_ids = if (ret_pool_bind != null) self.layerRetiredIdsBinding(l) else null,
                    .slots = self.layerGqaDescsBinding(l),
                    .out = model.attn_out_bind,
                    .scratch = self.gqa_batch_scratch_bind,
                    .max_splits = attention.MAX_SPLITS,
                    .batch_size = b_u32,
                    .num_q_heads = model.config.num_attention_heads,
                    .num_kv_heads = model.config.num_key_value_heads,
                    .head_dim = model.config.head_dim,
                    .max_seq_len = max_seq,
                    .chunk_tokens = model.chunk_tokens,
                    .retired_plane_stride_bytes = ret_plane_stride,
                    .retired_chunk_stride_bytes = ret_chunk_stride,
                }, true) catch return error.DecodeFailed;
                model.encodeLinearGemm(f, layer.o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, true) catch return error.DecodeFailed;
            }
            if (reg.batchTargetsLayerMask(batch_lora_slots, l, o_mask)) {
                sme2_lora.flushOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                reg.applyBatchProjectionF16(batch_lora_slots, l, .o_proj, model.attn_out_host, model.proj_out_host) catch return error.DecodeFailed;
            }
            {
                const had = (frame_opt != null);
                const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                model.moe_pipes.encodeResidualAdd(f, .{
                    .x = model.x_bind,
                    .delta = model.proj_out_bind,
                    .count = b_u32 * h,
                }, had) catch return error.DecodeFailed;
                model.attn_pipes.encodeRmsNorm(f, .{
                    .x = model.x_bind,
                    .w = layer.post_attention_layernorm.binding,
                    .y = model.x_norm_bind,
                    .num_rows = b_u32,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = layer.post_attention_layernorm.dtype,
                }, true) catch return error.DecodeFailed;
            }

            switch (model.config.arch) {
                .qwen3_moe => {
                    const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                    var layer_ws = model.moe_ws.?;
                    layer_ws.schedule_header_off = model.layer_sched_hdr_base_off + @as(u64, l) * 64;
                    const moe_args: moe.MoELayerArgs = .{
                        .x = model.x_norm_bind,
                        .router = layer.router,
                        .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                        .expert_table = layer.expert_table,
                        .workspace = &layer_ws,
                        .workspace_buf = model.scratch_buf,
                        .residual = model.x_bind,
                        .out = model.x_bind,
                        .m = b_u32,
                        .num_experts = model.config.num_experts,
                        .top_k = model.config.num_experts_per_tok,
                        .hidden_size = h,
                        .intermediate_size = model.config.moe_intermediate_size,
                        .norm_topk_prob = model.config.norm_topk_prob,
                    };
                    model.encodeMoELayerDispatch(f, layer, moe_args, true) catch return error.DecodeFailed;
                },
                .qwen3_dense => {
                    {
                        const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                        model.encodeLinearGemm(f, layer.dense_gate, model.x_norm_bind, model.dense_gate_bind, b_u32, true) catch return error.DecodeFailed;
                        model.encodeLinearGemm(f, layer.dense_up, model.x_norm_bind, model.dense_up_bind, b_u32, false) catch return error.DecodeFailed;
                    }
                    if (reg.batchTargetsLayerMask(batch_lora_slots, l, gate_up_mask)) {
                        sme2_lora.flushOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                        reg.applyBatchProjectionF16(batch_lora_slots, l, .gate_proj, model.x_norm_host, model.dense_gate_host) catch return error.DecodeFailed;
                        reg.applyBatchProjectionF16(batch_lora_slots, l, .up_proj, model.x_norm_host, model.dense_up_host) catch return error.DecodeFailed;
                    }
                    {
                        const had = (frame_opt != null);
                        const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                        model.moe_pipes.encodeSiluMul(f, .{
                            .gate = model.dense_gate_bind,
                            .up = model.dense_up_bind,
                            .out = model.dense_act_bind,
                            .count = b_u32 * model.config.intermediate_size,
                        }, had) catch return error.DecodeFailed;
                        model.encodeLinearGemm(f, layer.dense_down, model.dense_act_bind, model.proj_out_bind, b_u32, true) catch return error.DecodeFailed;
                    }
                    if (reg.batchTargetsLayerMask(batch_lora_slots, l, down_mask)) {
                        sme2_lora.flushOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                        reg.applyBatchProjectionF16(batch_lora_slots, l, .down_proj, model.dense_act_host, model.proj_out_host) catch return error.DecodeFailed;
                    }
                    {
                        const had = (frame_opt != null);
                        const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
                        model.moe_pipes.encodeResidualAdd(f, .{
                            .x = model.x_bind,
                            .delta = model.proj_out_bind,
                            .count = b_u32 * h,
                        }, had) catch return error.DecodeFailed;
                    }
                },
            }
        }

        {
            const had = (frame_opt != null);
            const f = sme2_lora.ensureOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;
            model.attn_pipes.encodeRmsNorm(f, .{
                .x = model.x_bind,
                .w = model.final_norm.binding,
                .y = model.x_norm_bind,
                .num_rows = b_u32,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = model.final_norm.dtype,
            }, had) catch return error.DecodeFailed;
            model.encodeLinearGemm(f, model.lm_head, model.x_norm_bind, model.logits_bind, b_u32, true) catch return error.DecodeFailed;
            model.moe_pipes.encodeArgmaxRows(f, .{
                .logits = model.logits_bind,
                .out_token_ids = model.out_token_id_bind,
                .num_rows = b_u32,
                .vocab_size = model.config.vocab_size,
                .logits_dtype = .f16,
            }, true) catch return error.DecodeFailed;
        }
        sme2_lora.flushOptionalFrame(model, &frame_opt) catch return error.DecodeFailed;

        for (0..b_usize) |bi| {
            const sid: u32 = view.slot_ids[bi];
            const temp = view.temperatures[bi];
            if (temp > 0.0) {
                const row = model.logits_host[bi * v_size .. (bi + 1) * v_size];
                accept_mod.softmaxRow(f16, row, temp, self.p_res) catch return error.DecodeFailed;
                out_next_tokens[bi] = accept_mod.sampleCategorical(self.p_res[0..v_size], view.rngs[bi].random());
            } else {
                out_next_tokens[bi] = model.out_token_ids_host[bi];
            }
            self.slots[sid].seq_len = view.seq_positions[bi] + 1;
            self.maybeRetireSlotExcess(sid);
        }

        self.decode_batch_steps += 1;
        self.decode_batch_tokens += b_usize;
    }

    fn releaseSlotCb(ctx: *anyopaque, slot_id: u16, prefix_handle: u64) void {
        _ = prefix_handle;
        const self: *Qwen3BatchRuntime = @ptrCast(@alignCast(ctx));
        self.resetSlotState(slot_id);
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "M9.22 R10+E1 Qwen3BatchRuntime DiskPrefixCache restart persistence and bit-exact parity" {
    const gpa = std.testing.allocator;
    const synth = @import("synth_tests.zig");

    const cfg: config_loader.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
        .tie_word_embeddings = false,
    };
    const img = try synth.buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x922_1001);
    defer gpa.free(img);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/qwen3_dpc_restart", .{tmp.sub_path});

    var prompt: [520]u32 = undefined;
    for (&prompt, 0..) |*t, i| {
        t.* = @intCast((i * 13 + 7) % cfg.vocab_size);
    }
    const gen_len: usize = 5;

    const Helper = struct {
        fn runGreedy(
            alloc: std.mem.Allocator,
            rt: *Qwen3BatchRuntime,
            pr: []const u32,
            out_tokens: *[gen_len]u32,
            out_logits_bits: []u16,
        ) !void {
            var sched = try batch_sched.BatchScheduler.init(alloc, .{
                .max_batch_size = 2,
                .max_prefill_chunk_tokens = 1024,
                .max_prompt_tokens = 1024,
            });
            defer sched.deinit(alloc);

            const Ctx = struct {
                tokens: *[gen_len]u32,
                count: usize = 0,
                fn onToken(ctx_ptr: *anyopaque, _: u16, _: u64, tid: u32, _: u32) bool {
                    const self_c: *@This() = @ptrCast(@alignCast(ctx_ptr));
                    if (self_c.count < gen_len) {
                        self_c.tokens[self_c.count] = tid;
                        self_c.count += 1;
                    }
                    return true;
                }
            };
            var ctx: Ctx = .{ .tokens = out_tokens };
            const obs: batch_sched.StepObserver = .{
                .ctx = &ctx,
                .onTokenFn = Ctx.onToken,
            };
            const backend = rt.batchBackend();
            _ = try sched.enqueue(pr, .{
                .request_id = 1,
                .user_tag = 0,
                .max_tokens = gen_len,
                .ignore_eos = true,
            });
            while (sched.activeSlotCount() > 0) {
                _ = sched.step(backend, obs);
            }
            try std.testing.expectEqual(gen_len, ctx.count);
            const row = rt.model.logits_host[0..rt.model.config.vocab_size];
            for (row, 0..) |v, idx| {
                out_logits_bits[idx] = @bitCast(v);
            }
        }
    };

    var cold_tokens: [gen_len]u32 = undefined;
    var cold_logits: [cfg.vocab_size]u16 = undefined;
    {
        var cold_m = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 1024,
            .chunk_tokens = prefix_cache_mod.DEFAULT_BLOCK_TOKENS,
            .max_tree_nodes = 16,
        });
        defer cold_m.deinit(gpa);
        var cold_rt = try Qwen3BatchRuntime.init(gpa, &cold_m, .{
            .max_slots = 2,
            .prefix_cache_chunks = 0,
        });
        defer cold_rt.deinit(gpa);
        try Helper.runGreedy(gpa, &cold_rt, &prompt, &cold_tokens, &cold_logits);
    }

    // Runtime 1 prefills the >=512-token prompt twice so SARIA admits (hit_count >= 1) and persists to SSD.
    {
        var m1 = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 1024,
            .chunk_tokens = prefix_cache_mod.DEFAULT_BLOCK_TOKENS,
            .max_tree_nodes = 16,
        });
        defer m1.deinit(gpa);
        var rt1 = try Qwen3BatchRuntime.init(gpa, &m1, .{
            .max_slots = 2,
            .prefix_cache_chunks = 8,
            .disk_prefix_cache_dir = cache_dir,
        });
        var t1: [gen_len]u32 = undefined;
        var l1: [cfg.vocab_size]u16 = undefined;
        try Helper.runGreedy(gpa, &rt1, &prompt, &t1, &l1);
        try Helper.runGreedy(gpa, &rt1, &prompt, &t1, &l1);
        try std.testing.expectEqualSlices(u32, &cold_tokens, &t1);
        rt1.deinit(gpa);
        const st1 = rt1.stats().disk_prefix_stats.?;
        try std.testing.expect(st1.spills_completed >= 1);
    }

    // Fresh Runtime 2 on the same temp dir reloads the 512-token prefix with bit-exact parity.
    {
        var m2 = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 1024,
            .chunk_tokens = prefix_cache_mod.DEFAULT_BLOCK_TOKENS,
            .max_tree_nodes = 16,
        });
        defer m2.deinit(gpa);
        var rt2 = try Qwen3BatchRuntime.init(gpa, &m2, .{
            .max_slots = 2,
            .prefix_cache_chunks = 8,
            .disk_prefix_cache_dir = cache_dir,
        });
        defer rt2.deinit(gpa);

        var t2: [gen_len]u32 = undefined;
        var l2: [cfg.vocab_size]u16 = undefined;
        try Helper.runGreedy(gpa, &rt2, &prompt, &t2, &l2);

        const st2 = rt2.stats();
        const dpc2 = st2.disk_prefix_stats.?;
        try std.testing.expect(dpc2.reloads_hit >= 1);
        try std.testing.expect(st2.prefix_hit_tokens >= 512);
        try std.testing.expectEqualSlices(u32, &cold_tokens, &t2);
        try std.testing.expectEqualSlices(u16, &cold_logits, &l2);
    }
}

test "M9.22 R10+E1 Qwen3BatchRuntime SARIA rejects single-shot >=512-token prompt without SSD spill" {
    const gpa = std.testing.allocator;
    const synth = @import("synth_tests.zig");

    const cfg: config_loader.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
        .tie_word_embeddings = false,
    };
    const img = try synth.buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x922_1002);
    defer gpa.free(img);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/qwen3_dpc_saria_reject", .{tmp.sub_path});

    var prompt: [520]u32 = undefined;
    for (&prompt, 0..) |*t, i| {
        t.* = @intCast((i * 19 + 3) % cfg.vocab_size);
    }

    var m1 = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 1024,
        .chunk_tokens = prefix_cache_mod.DEFAULT_BLOCK_TOKENS,
        .max_tree_nodes = 16,
    });
    defer m1.deinit(gpa);

    var rt1 = try Qwen3BatchRuntime.init(gpa, &m1, .{
        .max_slots = 2,
        .prefix_cache_chunks = 8,
        .disk_prefix_cache_dir = cache_dir,
    });

    var sched = try batch_sched.BatchScheduler.init(gpa, .{
        .max_batch_size = 2,
        .max_prefill_chunk_tokens = 1024,
        .max_prompt_tokens = 1024,
    });
    defer sched.deinit(gpa);

    const NoopObs = struct {
        fn onToken(_: *anyopaque, _: u16, _: u64, _: u32, _: u32) bool {
            return true;
        }
    };
    var dummy: u8 = 0;
    const obs: batch_sched.StepObserver = .{
        .ctx = &dummy,
        .onTokenFn = NoopObs.onToken,
    };
    _ = try sched.enqueue(&prompt, .{
        .request_id = 1,
        .user_tag = 0,
        .max_tokens = 2,
        .ignore_eos = true,
    });
    while (sched.activeSlotCount() > 0) {
        _ = sched.step(rt1.batchBackend(), obs);
    }

    rt1.deinit(gpa);
    const st1 = rt1.stats().disk_prefix_stats.?;
    try std.testing.expectEqual(@as(u64, 0), st1.spills_completed);
    try std.testing.expect(st1.spills_rejected_low_hits >= 1);
}
