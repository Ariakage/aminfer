//! Continuous batching (`GraphBatchRuntime`), hybrid GDN/QSA/GQA PrefixCache CoW, multi-slot LoRA, and C30 per-row rollback.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const arena_mod = @import("../../mem/arena.zig");
const amf = @import("../../format/amf.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const sysinfo = @import("../../platform/sysinfo.zig");
const accept_mod = @import("../../spec/accept.zig");
const qwen3 = @import("../qwen3.zig");
const lora = @import("../lora.zig");
const prefix_cache_mod = @import("../../mem/prefix_cache.zig");
const batch_sched = @import("../../runtime/batch_scheduler.zig");
const vmstat = @import("../../platform/vmstat.zig");
const loop_cd_mod = @import("../../spec/loop_cd.zig");
const batch_slot_common = @import("../batch_slot_common.zig");

const model_types_mod = @import("model_types.zig");

const GraphStepError = model_types_mod.GraphStepError;
const GraphLayerWeights = model_types_mod.GraphLayerWeights;
const GraphModel = model_types_mod.GraphModel;
// ===========================================================================
// Section 5b: M6.5 C14 + R8 Multi-Slot Continuous Batching & GDN PrefixCache
// ===========================================================================

pub const GraphBatchConfig = struct {
    max_slots: u32 = 8,
    prefix_cache_chunks: u32 = 0,
    kv_pool_chunk_groups: u32 = 0,
    budget_override: ?budget_mod.Budget = null,
    /// M6.8 (`G15`): GPU prefill mode (`null` inherits `model.gpu_prefill_mode`, default `.wide`).
    gpu_prefill_mode: ?qwen3.GpuPrefillMode = null,
    /// M6.8 (`P1-B`): Reject startup if required wired bytes exceed live zero-swap RAM minus margin.
    strict_live_ram: bool = false,
    /// M6.8 (`P1-B`): Safety margin held back from live zero-swap reclaimable RAM (default 512 MiB).
    live_safety_margin_bytes: u64 = budget_mod.DEFAULT_LIVE_SAFETY_MARGIN_BYTES,
    /// Optional synthetic live zero-swap RAM override for deterministic tests.
    live_reclaimable_override: ?u64 = null,
    /// M9.8 / H5: Maximum speculative draft width per batch slot (`0..=63`).
    /// When `> 0` on models with GDN or QSA layers, preallocates `max_spec_draft_width + 1`
    /// per-step checkpoints (`0` = pre-draft base at `spec_base_pos`, `1..=max_spec_draft_width`
    /// via `recordSpeculativeBatchStep`) in `batch_arena` for zero-alloc partial-acceptance rollback.
    max_spec_draft_width: u32 = 0,
    /// M9.22 (`R10`): Optional directory for NVMe `DiskPrefixCache` (`null` disables SSD prefix spill/reload).
    disk_prefix_cache_dir: ?[]const u8 = null,
    /// M9.22 (`R10` `L2`): Maximum `.amkvc` directory size in bytes before oldest-`mtime` eviction (`4 GiB` default).
    disk_prefix_max_dir_bytes: u64 = 4 * 1024 * 1024 * 1024,
    /// M9.22 (`R10` `L3`): SSD persistence durability mode (`.best_effort` default vs `.full_fsync`).
    disk_prefix_durability: prefix_cache_mod.DurabilityMode = .best_effort,
    /// M9.22 (`R10` `E1`): SARIA selective SSD spill admission policy.
    disk_prefix_saria: prefix_cache_mod.SariaAdmissionConfig = .{},
};

pub const GraphBatchStats = struct {
    max_slots: u32,
    pool_chunk_groups: u32,
    pool_free_groups: u32,
    prefix_cache_capacity: u32,
    prefix_cache_live_entries: u32,
    prefix_cache_pinned_entries: u32,
    gdn_snapshots_active: u32,
    prefix_hits: u64,
    prefix_hit_tokens: u64,
    prefix_cow_copies: u64,
    boundary_hits: u64,
    evict_first_evictions: u64,
    gdn_snapshot_clones: u64,
    decode_batch_steps: u64,
    decode_batch_tokens: u64,
    total_wired_bytes: u64,
    live_admission: budget_mod.LiveAdmissionPlan,
    disk_prefix_stats: ?prefix_cache_mod.DiskPrefixStats,
};

pub const GraphBatchError = error{
    InvalidConfig,
    UnsupportedArchitecture,
    TreeNotEnabled,
    BudgetExceeded,
    OutOfMemory,
} || sysinfo.Error || vmstat.Error || budget_mod.PlanError || arena_mod.WiredArena.InitError ||
    arena_mod.WiredArena.AllocError || metal.WrapError || metal.Error ||
    hybrid.ArenaError || hybrid.GdnSnapshotPoolError || prefix_cache_mod.Error || prefix_cache_mod.DiskPrefixError;

const GRAPH_NONE_GROUP: u32 = batch_slot_common.NONE_GROUP;

const GraphBatchSlotState = struct {
    in_use: bool = false,
    seq_len: u32 = 0,
    swa_logical_cursor: u32 = 0,
    sconv_pos: u32 = 0,
    spec_base_pos: u32 = 0,
    spec_draft_width: u32 = 0,
    spec_gdn_checkpoint_mask: u64 = 0,
    ced_encoder_prefix_len: u32 = 0,
    matched_prefix_tokens: u32 = 0,
    prefix_cached_full_chunks: u32 = 0,
    last_cached_parent_id: u32 = prefix_cache_mod.NONE_ID,
    pinned_full_count: u32 = 0,
    chunk_group_ids: []u32 = &.{},
    chunk_is_shared: []bool = &.{},
    pinned_full_ids: []u32 = &.{},
    prompt_tokens: []u32 = &.{},
    lora_slot: u32 = lora.NO_ADAPTER,
    lora_generation: u64 = 0,
    lora_pinned: bool = false,
    loop_cd_think: loop_cd_mod.LoopCdThinkTracker = .{},
    loop_cd_think_snap: loop_cd_mod.LoopCdThinkTracker.State = .{},
};

/// Preallocated zero-allocation continuous-batching (`C14`) & shared `PrefixCache` +
/// `GdnSnapshotPool` (`R8`) runtime attached to a loaded hybrid `GraphModel`
/// (`GDN + QSA/GQA + MoE/Dense + 4-branch GR`).
pub const GraphBatchRuntime = struct {
    pub const BatchRollbackError = error{
        InvalidBatchSize,
        InvalidSlot,
        InvalidDraftStep,
        DraftWidthExceedsCapacity,
        MissingSpeculativeCheckpoint,
        AcceptedExceedsDraft,
        RollbackUnderflow,
    };

    pub const BatchRollbackSummary = struct {
        slots_rolled_back: u32 = 0,
        total_accepted: u32 = 0,
        total_rejected: u32 = 0,
        chunks_released: u32 = 0,
    };

    pub const SlotRollbackInfo = struct {
        seq_len: u32,
        swa_logical_cursor: u32,
        sconv_pos: u32,
        in_thinking: bool,
    };
    model: *GraphModel,
    max_slots: u32,
    max_chunks: u32,
    kv_chunk_tokens: u32,
    num_kv_layers: u32,
    num_gdn_layers: u32,
    num_qsa_layers: u32,
    num_gqa_layers: u32,
    pool_chunk_groups: u32,
    total_wired_bytes: u64,

    /// Maps transformer layer index `l` -> compact KV layer index (`0..num_kv_layers-1` or `maxInt`).
    layer_to_kv_idx: []u32,
    kv_idx_to_layer: []u32,

    batch_arena: arena_mod.WiredArena,
    batch_buf: metal.Buffer,

    // Multi-slot GDN recurrent state & conv1d history pools (`[num_gdn_layers, max_slots, ...]`)
    gdn_pool_base_off: u64,
    gdn_slot_stride_bytes: u64,
    gdn_layer_stride_bytes: u64,
    gdn_conv_pool_base_off: u64,
    gdn_conv_slot_stride_bytes: u64,
    gdn_conv_layer_stride_bytes: u64,
    gdn_conv_f16_per_layer: u32,
    gdn_slot_ids_off: u64,
    gdn_slot_ids_host: []u32,
    gdn_snapshot_pool: ?hybrid.GdnSnapshotPool,

    // Shared IOSurface KV chunk pool (`[pool_chunk_groups * num_kv_layers * 2]`)
    pool_tiles: []metal.KvTile,
    pool_free_stack: []u32,
    pool_free_top: u32,

    // Per-KV-layer `[max_slots * max_chunks]` active KvTilePair tables
    kv_tiles_base_off: u64,
    kv_tiles_layer_stride_bytes: u64,
    kv_tiles_host: []attention.KvTilePair,

    // Per-GQA-layer batch write slots & slot descs + shared batch GQA scratch
    write_slots_base_off: u64,
    write_slots_layer_stride_bytes: u64,
    write_slots_host: []attention.BatchKvWriteSlot,
    gqa_descs_base_off: u64,
    gqa_descs_layer_stride_bytes: u64,
    gqa_descs_host: []attention.BatchGqaSlotDesc,
    gqa_batch_scratch_bind: metal.BufferBinding,

    // Per-QSA-layer per-slot `block_keys` (`[num_qsa_layers, max_slots, kv_heads * max_blocks * d]`)
    qsa_block_keys_base_off: u64,
    qsa_block_keys_slot_stride_bytes: u64,
    qsa_block_keys_layer_stride_bytes: u64,
    qsa_max_blocks: u32,

    // M7 per-slot zero-copy FP4 MLA KV / CSA2 summary / SWA arenas (`C14` + `deepseek41` CED)
    slot_mla_kv: []hybrid.MlaFp4KvArena = &.{},
    slot_csa2_sum: []hybrid.Csa2SummaryArena = &.{},
    slot_mla_swa: []hybrid.MlaSwaRingArena = &.{},
    /// Preallocated row-0 `f16` logits staging slice (`batch_arena`, zero hot-path alloc)
    /// used by multi-slot `mla_csa2` `stepDecodeBatch` (`H4`) so every slot `bi` in
    /// `0..b_usize` ends with its own coherent row in `model.logits_host[bi * v .. (bi + 1) * v]`.
    mla_row0_logits_scratch: []f16 = &.{},

    prefix_cache: ?prefix_cache_mod.PrefixCache,
    disk_prefix_cache: ?prefix_cache_mod.DiskPrefixCache = null,
    disk_kv_pack_buf: []align(page.APPLE_PAGE_SIZE) u8 = &.{},
    disk_gdn_pack_buf: []align(page.APPLE_PAGE_SIZE) u8 = &.{},
    disk_kv_bytes_per_layer: u32 = 0,
    disk_gdn_bytes_per_artifact: usize = 0,
    disk_estimated_artifact_bytes: u64 = 0,
    last_disk_prefix_stats: ?prefix_cache_mod.DiskPrefixStats = null,
    slots: []GraphBatchSlotState,
    scratch_handles: []prefix_cache_mod.KvBlockHandle,
    scratch_evicted_handles: []prefix_cache_mod.KvBlockHandle,
    p_res: []f32,

    // Telemetry & M6.8 state
    gpu_prefill_mode: qwen3.GpuPrefillMode,
    live_admission: budget_mod.LiveAdmissionPlan,
    prefix_hits: u64 = 0,
    prefix_hit_tokens: u64 = 0,
    prefix_cow_copies: u64 = 0,
    gdn_snapshot_clones: u64 = 0,
    decode_batch_steps: u64 = 0,
    decode_batch_tokens: u64 = 0,
    teardown_recovery_errors: u64 = 0,
    last_teardown_error: ?anyerror = null,
    // `C30` / `H5` per-row batch speculative rollback tracking (preallocated in `batch_arena`, zero hot-path alloc)
    active_spec_slot_ids: [batch_sched.MAX_BATCH_SLOTS]u32 = @splat(0),
    active_spec_slot_count: u32 = 0,
    spec_max_draft_width: u32 = 0,
    spec_gdn_pool_bytes: usize = 0,
    spec_gdn_conv_pool_bytes: usize = 0,
    spec_qsa_bk_bytes: usize = 0,
    gdn_state_spec_base_off: u64 = 0,
    gdn_conv_spec_base_off: u64 = 0,
    qsa_bk_spec_base_off: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        model: *GraphModel,
        cfg: GraphBatchConfig,
    ) GraphBatchError!GraphBatchRuntime {
        if (cfg.max_slots == 0 or cfg.max_slots > batch_sched.MAX_BATCH_SLOTS or cfg.max_spec_draft_width > 63) {
            return error.InvalidConfig;
        }
        const needed_tree: u32 = @max(cfg.max_slots, 2);
        if (model.max_tree_nodes < needed_tree) {
            return error.TreeNotEnabled;
        }
        const eff_gpu_prefill_mode: qwen3.GpuPrefillMode = cfg.gpu_prefill_mode orelse model.gpu_prefill_mode;

        const n_layers = model.layers.len;
        const layer_to_kv_idx = try allocator.alloc(u32, n_layers);
        errdefer allocator.free(layer_to_kv_idx);
        @memset(layer_to_kv_idx, std.math.maxInt(u32));

        var num_kv_layers: u32 = 0;
        var num_gdn_layers: u32 = 0;
        var num_qsa_layers: u32 = 0;
        var num_gqa_layers: u32 = 0;
        var num_mla_csa2_layers: u32 = 0;
        var qsa_chunk_tokens: u32 = 0;
        var qsa_max_blocks: u32 = 0;
        var max_conv_k: u32 = 0;
        for (model.layers, 0..) |layer, l| {
            switch (layer.attn) {
                .gdn => |g| {
                    num_gdn_layers += 1;
                    if (g.conv1d_w != null and g.conv_k > max_conv_k) max_conv_k = g.conv_k;
                },
                .qsa => |qsa| {
                    layer_to_kv_idx[l] = num_kv_layers;
                    num_kv_layers += 1;
                    num_qsa_layers += 1;
                    qsa_chunk_tokens = qsa.kv_ring.chunk_tokens;
                    qsa_max_blocks = @max(qsa_max_blocks, qsa.max_blocks);
                },
                .gqa => {
                    layer_to_kv_idx[l] = num_kv_layers;
                    num_kv_layers += 1;
                    num_gqa_layers += 1;
                },
                .swa => {
                    layer_to_kv_idx[l] = num_kv_layers;
                    num_kv_layers += 1;
                },
                .mla_csa2 => {
                    if (model.mla_kv_arena == null or model.csa2_summary_arena == null) {
                        return error.UnsupportedArchitecture;
                    }
                    num_mla_csa2_layers += 1;
                },
                // `.kda`, `.mla_dsa`, and `.ds_v41_mla` lack per-slot batch arenas (`H4`).
                .kda, .mla_dsa, .ds_v41_mla => return error.UnsupportedArchitecture,
            }
        }
        // H4: Reject M82 (`Inkling 2` / `Hy4`) unconditionally, and on the non-MLA multi-slot
        // batch path (`num_mla_csa2_layers == 0`), reject PLE, Engram, Step-LoRA, and non-GQA
        // recurrent backbones that lack multi-slot recurrent state isolation.
        // (`num_mla_csa2_layers > 0` swaps per-slot MLA/CSA2/SWA/CED state onto `self.model`
        // and executes `GraphModel`'s full CED + Mega-mHC + Engram loop schedule per slot.)
        const ls_init = model.config.axes.loop_schedule;
        if (model.m82 != null or model.has_qwen4_ple or model.adapter_rt != null) {
            return error.UnsupportedArchitecture;
        }
        if (num_mla_csa2_layers == 0) {
            if (model.ple_rt != null or model.has_ds_engram) {
                return error.UnsupportedArchitecture;
            }
            if (ls_init.isRecurrent() and (ls_init.adapter_kind != .none or
                ls_init.early_exit_gate != .none or
                model.mhc_arena != null or
                model.has_qwen4_hc or
                num_gqa_layers != @as(u32, @intCast(n_layers))))
            {
                return error.UnsupportedArchitecture;
            }
        }
        // Reject `.causal_enc_dec` backbones that lack per-slot MLA+CED arenas (`H4`),
        // and reject mixed `mla_csa2` + non-MLA layer stacks that lack unified per-slot isolation.
        if (model.config.isCausalEncDec() and num_mla_csa2_layers == 0) {
            return error.UnsupportedArchitecture;
        }
        if (num_mla_csa2_layers > 0 and (num_kv_layers > 0 or num_gdn_layers > 0)) {
            return error.UnsupportedArchitecture;
        }
        if (num_mla_csa2_layers > 0) {
            const req_logits = std.math.mul(usize, @as(usize, cfg.max_slots), @as(usize, model.config.vocab_size)) catch return error.InvalidConfig;
            if (model.logits_host_mut.len < req_logits) {
                return error.TreeNotEnabled;
            }
        }
        const kv_idx_to_layer = try allocator.alloc(u32, num_kv_layers);
        errdefer allocator.free(kv_idx_to_layer);
        for (layer_to_kv_idx, 0..) |ki, l| {
            if (ki != std.math.maxInt(u32)) kv_idx_to_layer[ki] = @intCast(l);
        }

        const kv_chunk_tokens: u32 = if (num_qsa_layers > 0) qsa_chunk_tokens else model.chunk_tokens;
        const max_chunks: u32 = (model.max_seq_len + kv_chunk_tokens - 1) / kv_chunk_tokens;

        const facts = try sysinfo.Facts.read();
        const dev_info = try model.device.info();
        const wired_budget = cfg.budget_override orelse budget_mod.Budget.fromHost(facts, dev_info, .{});

        // Compute multi-slot GDN state & conv1d pool strides.
        const gdn_state_elems: usize = if (num_gdn_layers > 0)
            @as(usize, model.config.linear_num_value_heads) *
                model.config.linear_key_head_dim * model.config.linear_value_head_dim
        else
            0;
        const gdn_slot_stride_bytes: usize = if (num_gdn_layers > 0) amf.align64(gdn_state_elems * @sizeOf(f32)) else 0;
        const gdn_layer_stride_bytes: usize = gdn_slot_stride_bytes * cfg.max_slots;
        const gdn_pool_bytes: usize = @as(usize, num_gdn_layers) * gdn_layer_stride_bytes;

        const conv_hist: u32 = if (max_conv_k > 1) max_conv_k - 1 else 0;
        const conv_dim: u32 = if (num_gdn_layers > 0) 2 * model.config.gdnQkDim() + model.config.gdnVDim() else 0;
        const gdn_conv_f16_per_layer: u32 = conv_hist * conv_dim;
        const gdn_conv_slot_stride_bytes: usize = if (gdn_conv_f16_per_layer > 0)
            amf.align64(@as(usize, gdn_conv_f16_per_layer) * @sizeOf(f16))
        else
            0;
        const gdn_conv_layer_stride_bytes: usize = gdn_conv_slot_stride_bytes * cfg.max_slots;
        const gdn_conv_pool_bytes: usize = @as(usize, num_gdn_layers) * gdn_conv_layer_stride_bytes;

        const kv_tiles_layer_stride_bytes: usize = if (num_kv_layers > 0)
            amf.align64(@as(usize, cfg.max_slots) * @as(usize, max_chunks) * @sizeOf(attention.KvTilePair))
        else
            0;
        const write_slots_layer_stride_bytes: usize = if (num_gqa_layers > 0)
            amf.align64(@as(usize, cfg.max_slots) * @sizeOf(attention.BatchKvWriteSlot))
        else
            0;
        const gqa_descs_layer_stride_bytes: usize = if (num_gqa_layers > 0)
            amf.align64(@as(usize, cfg.max_slots) * @sizeOf(attention.BatchGqaSlotDesc))
        else
            0;
        const gqa_batch_layout = attention.gqaBatchScratchLayout(
            cfg.max_slots,
            model.config.num_attention_heads,
            @max(model.config.head_dim, model.config.globalVHeadDim()),
            attention.MAX_SPLITS,
        );
        const gqa_batch_bytes: usize = if (num_gqa_layers > 0) amf.align64(gqa_batch_layout.total_bytes) else 0;
        const qsa_block_keys_slot_stride_bytes: usize = if (num_qsa_layers > 0)
            amf.align64(@as(usize, model.config.num_key_value_heads) * qsa_max_blocks * model.config.head_dim * @sizeOf(f16))
        else
            0;
        const qsa_block_keys_layer_stride_bytes: usize = qsa_block_keys_slot_stride_bytes * cfg.max_slots;
        const qsa_block_keys_total_bytes: usize = @as(usize, num_qsa_layers) * qsa_block_keys_layer_stride_bytes;
        const prompt_hist_bytes: usize = amf.align64(@as(usize, cfg.max_slots) * model.max_seq_len * @sizeOf(u32));

        // Pre-compute MLA per-slot arena + row-0 logits staging bytes (`H4`) and
        // per-draft-step GDN/QSA speculative checkpoint bytes (`H5`) BEFORE `ADR-0020`
        // live-RAM admission so `required_runtime_bytes` accurately reflects all pinned memory.
        const has_mla_batch = (num_mla_csa2_layers > 0 and model.mla_kv_arena != null);
        const slot_mla_kv_spec: hybrid.MlaFp4KvSpec = if (model.mla_kv_arena) |ka| .{
            .num_kv_layers = ka.spec.num_kv_layers,
            .max_tokens = model.max_seq_len,
            .kv_lora_rank = ka.spec.kv_lora_rank,
            .qk_rope_dim = ka.spec.qk_rope_dim,
            .rope_tail_format = ka.spec.rope_tail_format,
        } else .{ .num_kv_layers = 1, .max_tokens = 1, .kv_lora_rank = 32, .qk_rope_dim = 0 };
        const slot_csa2_sum_spec: hybrid.Csa2SummarySpec = if (model.csa2_summary_arena) |sa| .{
            .num_kv_layers = sa.spec.num_kv_layers,
            .max_tokens = model.max_seq_len,
            .index_dim = sa.spec.index_dim,
            .block_tokens = sa.spec.block_tokens,
            .coarse_group_blocks = sa.spec.coarse_group_blocks,
        } else .{ .num_kv_layers = 1, .max_tokens = 1, .index_dim = 32 };
        const slot_mla_swa_spec: ?hybrid.MlaSwaRingSpec = if (model.mla_swa_arena) |sw| sw.spec else null;
        var batch_mla_bytes: usize = 0;
        const mla_row0_logits_bytes: usize = if (has_mla_batch)
            amf.align64(@as(usize, model.config.vocab_size) * @sizeOf(f16))
        else
            0;
        if (has_mla_batch) {
            const per_slot_kv = try hybrid.MlaFp4KvArena.requiredBytes(slot_mla_kv_spec);
            const per_slot_sum = try hybrid.Csa2SummaryArena.requiredBytes(slot_csa2_sum_spec);
            const per_slot_swa = if (slot_mla_swa_spec) |sw| try hybrid.MlaSwaRingArena.requiredBytes(sw) else 0;
            const per_slot_total = std.math.add(usize, std.math.add(usize, per_slot_kv, per_slot_sum) catch return error.BudgetExceeded, per_slot_swa) catch return error.BudgetExceeded;
            batch_mla_bytes = std.math.mul(usize, @as(usize, cfg.max_slots), per_slot_total) catch return error.BudgetExceeded;
        }

        const spec_needs_checkpoints: bool = (cfg.max_spec_draft_width > 0) and (num_gdn_layers > 0 or num_qsa_layers > 0);
        const spec_checkpoint_count: usize = if (spec_needs_checkpoints) @as(usize, cfg.max_spec_draft_width) + 1 else 0;
        const gdn_spec_state_snap_bytes: usize = if (spec_needs_checkpoints)
            (std.math.mul(usize, spec_checkpoint_count, gdn_pool_bytes) catch return error.BudgetExceeded)
        else
            0;
        const gdn_spec_conv_snap_bytes: usize = if (spec_needs_checkpoints)
            (std.math.mul(usize, spec_checkpoint_count, gdn_conv_pool_bytes) catch return error.BudgetExceeded)
        else
            0;
        const qsa_spec_bk_snap_bytes: usize = if (spec_needs_checkpoints)
            (std.math.mul(usize, spec_checkpoint_count, qsa_block_keys_total_bytes) catch return error.BudgetExceeded)
        else
            0;

        // P1-B (`R9`, ADR-0020): Evaluate required runtime bytes vs live non-anonymous Mach RAM
        // and softly auto-scale optional `PrefixCache` + `GdnSnapshotPool` entries if tighter.
        const bytes_per_group: u64 = if (num_kv_layers > 0) blk: {
            var acc: u64 = 0;
            for (0..num_kv_layers) |ki| {
                const li = kv_idx_to_layer[ki];
                switch (model.layers[li].attn) {
                    .swa => |swa| {
                        const r: usize = @as(usize, swa.num_kv_heads) * kv_chunk_tokens;
                        acc += try page.alignUp(r * swa.k_head_dim * @sizeOf(f16));
                        acc += try page.alignUp(r * swa.v_head_dim * @sizeOf(f16));
                    },
                    .gqa => |gqa| {
                        const r: usize = @as(usize, model.config.num_key_value_heads) * kv_chunk_tokens;
                        acc += try page.alignUp(r * gqa.k_head_dim * @sizeOf(f16));
                        acc += try page.alignUp(r * gqa.v_head_dim * @sizeOf(f16));
                    },
                    else => {
                        const r: usize = @as(usize, model.config.num_key_value_heads) * kv_chunk_tokens;
                        acc += 2 * try page.alignUp(r * model.config.head_dim * @sizeOf(f16));
                    },
                }
            }
            break :blk acc;
        } else 0;
        const base_arena_raw: usize =
            gdn_pool_bytes +
            gdn_conv_pool_bytes +
            gdn_spec_state_snap_bytes +
            gdn_spec_conv_snap_bytes +
            qsa_spec_bk_snap_bytes +
            batch_mla_bytes +
            mla_row0_logits_bytes +
            amf.align64(@as(usize, cfg.max_slots) * @sizeOf(u32)) +
            @as(usize, num_kv_layers) * kv_tiles_layer_stride_bytes +
            @as(usize, num_gqa_layers) * write_slots_layer_stride_bytes +
            @as(usize, num_gqa_layers) * gqa_descs_layer_stride_bytes +
            gqa_batch_bytes +
            qsa_block_keys_total_bytes +
            prompt_hist_bytes +
            16 * page.APPLE_PAGE_SIZE;
        const base_arena_bytes: u64 = try page.alignUp(base_arena_raw);
        const min_req_groups: u32 = if (num_kv_layers > 0)
            (if (cfg.kv_pool_chunk_groups > 0) cfg.kv_pool_chunk_groups else cfg.max_slots)
        else
            0;
        const required_runtime_bytes: u64 = base_arena_bytes + @as(u64, min_req_groups) * bytes_per_group;

        const req_use_gdn_snap = (num_gdn_layers > 0 and cfg.prefix_cache_chunks > 0);
        const req_gdn_snap_bytes: u64 = if (req_use_gdn_snap)
            try hybrid.GdnSnapshotPool.requiredArenaBytes(.{
                .state = .{
                    .num_gdn_layers = num_gdn_layers,
                    .num_v_heads = model.config.linear_num_value_heads,
                    .head_k_dim = model.config.linear_key_head_dim,
                    .head_v_dim = model.config.linear_value_head_dim,
                },
                .conv_f16_per_layer = gdn_conv_f16_per_layer,
                .max_snapshots = cfg.prefix_cache_chunks,
            })
        else
            0;
        const req_pc_meta_bytes: u64 = if (cfg.prefix_cache_chunks > 0)
            try prefix_cache_mod.PrefixCache.requiredBytes(.{
                .max_entries = cfg.prefix_cache_chunks,
                .block_tokens = kv_chunk_tokens,
                .num_kv_layers = @max(num_kv_layers, 1),
            })
        else
            0;
        const optional_pc_bytes: u64 = if (cfg.prefix_cache_chunks > 0)
            req_gdn_snap_bytes + req_pc_meta_bytes + @as(u64, cfg.prefix_cache_chunks) * bytes_per_group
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

        const use_gdn_snap = (num_gdn_layers > 0 and eff_prefix_cache_chunks > 0);
        const gdn_snap_spec: hybrid.GdnSnapshotPoolSpec = .{
            .state = .{
                .num_gdn_layers = if (num_gdn_layers > 0) num_gdn_layers else 1,
                .num_v_heads = if (num_gdn_layers > 0) model.config.linear_num_value_heads else 1,
                .head_k_dim = if (num_gdn_layers > 0) model.config.linear_key_head_dim else 64,
                .head_v_dim = if (num_gdn_layers > 0) model.config.linear_value_head_dim else 64,
            },
            .conv_f16_per_layer = gdn_conv_f16_per_layer,
            .max_snapshots = if (use_gdn_snap) eff_prefix_cache_chunks else 1,
        };
        const gdn_snap_bytes: usize = if (use_gdn_snap)
            try hybrid.GdnSnapshotPool.requiredArenaBytes(gdn_snap_spec)
        else
            0;

        const pc_spec: prefix_cache_mod.PrefixCacheSpec = .{
            .max_entries = if (eff_prefix_cache_chunks > 0) eff_prefix_cache_chunks else 1,
            .block_tokens = kv_chunk_tokens,
            .num_kv_layers = @max(num_kv_layers, 1),
        };
        const pc_bytes: usize = if (eff_prefix_cache_chunks > 0)
            try prefix_cache_mod.PrefixCache.requiredBytes(pc_spec)
        else
            0;

        const arena_raw: usize =
            gdn_snap_bytes +
            pc_bytes +
            gdn_pool_bytes +
            gdn_conv_pool_bytes +
            gdn_spec_state_snap_bytes +
            gdn_spec_conv_snap_bytes +
            qsa_spec_bk_snap_bytes +
            batch_mla_bytes +
            mla_row0_logits_bytes +
            amf.align64(@as(usize, cfg.max_slots) * @sizeOf(u32)) + // gdn_slot_ids
            @as(usize, num_kv_layers) * kv_tiles_layer_stride_bytes +
            @as(usize, num_gqa_layers) * write_slots_layer_stride_bytes +
            @as(usize, num_gqa_layers) * gqa_descs_layer_stride_bytes +
            gqa_batch_bytes +
            qsa_block_keys_total_bytes +
            prompt_hist_bytes +
            16 * page.APPLE_PAGE_SIZE;
        const batch_arena_bytes = try page.alignUp(arena_raw);

        // Size shared IOSurface chunk group pool when KV layers exist.
        var pool_chunk_groups: u32 = 0;
        var pool_kv_bytes: u64 = 0;
        if (num_kv_layers > 0) {
            const desired_groups: u32 = if (cfg.kv_pool_chunk_groups > 0)
                cfg.kv_pool_chunk_groups
            else
                cfg.max_slots * max_chunks + eff_prefix_cache_chunks;
            const base_used: u64 = already_wired + batch_arena_bytes;
            if (base_used + @as(u64, cfg.max_slots) * bytes_per_group > wired_budget.limit_bytes) {
                return error.BudgetExceeded;
            }
            const max_total_iosurfaces: u64 = 4608;
            var model_iosurfaces: u64 = @as(u64, model.gqa_kv_tiles.len);
            for (model.layers) |layer| {
                if (layer.attn == .qsa) {
                    model_iosurfaces += @as(u64, layer.attn.qsa.kv_ring.k_tiles.len) + layer.attn.qsa.kv_ring.v_tiles.len;
                }
            }
            const surf_per_group: u64 = @as(u64, num_kv_layers) * 2;
            const iosurface_cap_groups: u64 = if (max_total_iosurfaces > model_iosurfaces and surf_per_group > 0)
                (max_total_iosurfaces - model_iosurfaces) / surf_per_group
            else
                cfg.max_slots;
            const ram_cap_groups: u64 = (wired_budget.limit_bytes - base_used) / bytes_per_group;
            const headroom_groups: u32 = @intCast(@min(
                @as(u64, desired_groups),
                @min(ram_cap_groups, if (cfg.kv_pool_chunk_groups > 0) @as(u64, desired_groups) else iosurface_cap_groups),
            ));
            pool_chunk_groups = if (cfg.kv_pool_chunk_groups > 0) blk: {
                if (cfg.kv_pool_chunk_groups > headroom_groups) return error.BudgetExceeded;
                break :blk cfg.kv_pool_chunk_groups;
            } else @max(cfg.max_slots, headroom_groups);
            pool_kv_bytes = @as(u64, pool_chunk_groups) * bytes_per_group;
        }

        const total_wired_bytes: u64 = batch_arena_bytes + pool_kv_bytes;
        const plan_bytes: u64 = if (wired_budget.enforce_process_ledger)
            total_wired_bytes
        else
            model.totalWiredBytes() + total_wired_bytes;
        try wired_budget.checkPlan(plan_bytes);

        var batch_arena = try arena_mod.WiredArena.init(batch_arena_bytes, wired_budget);
        errdefer batch_arena.deinit();
        const batch_buf = try metal.Buffer.wrap(model.device, batch_arena.bytes());
        errdefer batch_buf.close();

        const gdn_snapshot_pool: ?hybrid.GdnSnapshotPool = if (use_gdn_snap)
            try hybrid.GdnSnapshotPool.init(&batch_arena, gdn_snap_spec)
        else
            null;
        const prefix_cache: ?prefix_cache_mod.PrefixCache = if (eff_prefix_cache_chunks > 0)
            try prefix_cache_mod.PrefixCache.init(&batch_arena, pc_spec)
        else
            null;

        var gdn_pool_base_off: u64 = 0;
        if (gdn_pool_bytes > 0) {
            const raw = try batch_arena.allocAligned(gdn_pool_bytes, 64);
            @memset(raw, 0);
            gdn_pool_base_off = @intCast(batch_arena.offsetOf(raw.ptr));
        }
        var gdn_conv_pool_base_off: u64 = 0;
        if (gdn_conv_pool_bytes > 0) {
            const raw = try batch_arena.allocAligned(gdn_conv_pool_bytes, 64);
            @memset(raw, 0);
            gdn_conv_pool_base_off = @intCast(batch_arena.offsetOf(raw.ptr));
        }

        const slot_ids_raw = try batch_arena.allocAligned(@as(usize, cfg.max_slots) * @sizeOf(u32), 64);
        @memset(slot_ids_raw, 0);
        const gdn_slot_ids_off: u64 = @intCast(batch_arena.offsetOf(slot_ids_raw.ptr));
        const gdn_slot_ids_host: []u32 = @alignCast(std.mem.bytesAsSlice(u32, slot_ids_raw[0 .. @as(usize, cfg.max_slots) * @sizeOf(u32)]));

        var kv_tiles_base_off: u64 = 0;
        var kv_tiles_host: []attention.KvTilePair = &.{};
        if (num_kv_layers > 0) {
            const raw = try batch_arena.allocAligned(@as(usize, num_kv_layers) * kv_tiles_layer_stride_bytes, 64);
            @memset(raw, 0);
            kv_tiles_base_off = @intCast(batch_arena.offsetOf(raw.ptr));
            kv_tiles_host = @alignCast(std.mem.bytesAsSlice(attention.KvTilePair, raw));
        }

        var write_slots_base_off: u64 = 0;
        var write_slots_host: []attention.BatchKvWriteSlot = &.{};
        var gqa_descs_base_off: u64 = 0;
        var gqa_descs_host: []attention.BatchGqaSlotDesc = &.{};
        var gqa_batch_scratch_bind: metal.BufferBinding = .{ .buffer = batch_buf, .offset = 0 };
        if (num_gqa_layers > 0) {
            const ws_raw = try batch_arena.allocAligned(@as(usize, num_gqa_layers) * write_slots_layer_stride_bytes, 64);
            @memset(ws_raw, 0);
            write_slots_base_off = @intCast(batch_arena.offsetOf(ws_raw.ptr));
            write_slots_host = @alignCast(std.mem.bytesAsSlice(attention.BatchKvWriteSlot, ws_raw));

            const gd_raw = try batch_arena.allocAligned(@as(usize, num_gqa_layers) * gqa_descs_layer_stride_bytes, 64);
            @memset(gd_raw, 0);
            gqa_descs_base_off = @intCast(batch_arena.offsetOf(gd_raw.ptr));
            gqa_descs_host = @alignCast(std.mem.bytesAsSlice(attention.BatchGqaSlotDesc, gd_raw));

            const sc_raw = try batch_arena.allocAligned(gqa_batch_layout.total_bytes, 64);
            gqa_batch_scratch_bind = .{ .buffer = batch_buf, .offset = @intCast(batch_arena.offsetOf(sc_raw.ptr)) };
        }

        var qsa_block_keys_base_off: u64 = 0;
        if (qsa_block_keys_total_bytes > 0) {
            const raw = try batch_arena.allocAligned(qsa_block_keys_total_bytes, 64);
            @memset(raw, 0);
            qsa_block_keys_base_off = @intCast(batch_arena.offsetOf(raw.ptr));
        }

        var gdn_state_spec_base_off: u64 = 0;
        if (gdn_spec_state_snap_bytes > 0) {
            const raw = try batch_arena.allocAligned(gdn_spec_state_snap_bytes, 64);
            @memset(raw, 0);
            gdn_state_spec_base_off = @intCast(batch_arena.offsetOf(raw.ptr));
        }
        var gdn_conv_spec_base_off: u64 = 0;
        if (gdn_spec_conv_snap_bytes > 0) {
            const raw = try batch_arena.allocAligned(gdn_spec_conv_snap_bytes, 64);
            @memset(raw, 0);
            gdn_conv_spec_base_off = @intCast(batch_arena.offsetOf(raw.ptr));
        }
        var qsa_bk_spec_base_off: u64 = 0;
        if (qsa_spec_bk_snap_bytes > 0) {
            const raw = try batch_arena.allocAligned(qsa_spec_bk_snap_bytes, 64);
            @memset(raw, 0);
            qsa_bk_spec_base_off = @intCast(batch_arena.offsetOf(raw.ptr));
        }

        const prompt_hist_raw = try batch_arena.allocAligned(prompt_hist_bytes, 64);
        const prompt_hist_all: []u32 = @alignCast(std.mem.bytesAsSlice(u32, prompt_hist_raw));

        var slot_mla_kv: []hybrid.MlaFp4KvArena = &.{};
        errdefer if (slot_mla_kv.len > 0) allocator.free(slot_mla_kv);
        var slot_csa2_sum: []hybrid.Csa2SummaryArena = &.{};
        errdefer if (slot_csa2_sum.len > 0) allocator.free(slot_csa2_sum);
        var slot_mla_swa: []hybrid.MlaSwaRingArena = &.{};
        errdefer if (slot_mla_swa.len > 0) allocator.free(slot_mla_swa);
        var mla_row0_logits_scratch: []f16 = &.{};
        if (has_mla_batch) {
            const r0_raw = try batch_arena.allocAligned(mla_row0_logits_bytes, 64);
            @memset(r0_raw, 0);
            mla_row0_logits_scratch = @alignCast(std.mem.bytesAsSlice(f16, r0_raw[0 .. @as(usize, model.config.vocab_size) * @sizeOf(f16)]));
            slot_mla_kv = try allocator.alloc(hybrid.MlaFp4KvArena, cfg.max_slots);
            slot_csa2_sum = try allocator.alloc(hybrid.Csa2SummaryArena, cfg.max_slots);
            if (slot_mla_swa_spec != null) {
                slot_mla_swa = try allocator.alloc(hybrid.MlaSwaRingArena, cfg.max_slots);
            }
            for (0..cfg.max_slots) |si| {
                slot_mla_kv[si] = try hybrid.MlaFp4KvArena.init(&batch_arena, slot_mla_kv_spec);
                slot_csa2_sum[si] = try hybrid.Csa2SummaryArena.init(&batch_arena, slot_csa2_sum_spec);
                if (slot_mla_swa_spec) |sw| {
                    slot_mla_swa[si] = try hybrid.MlaSwaRingArena.init(&batch_arena, sw);
                }
            }
        }

        // Allocate shared IOSurface KV tiles (per-layer geometry supporting asymmetric `192/128` SWA & GQA).
        const total_pool_tiles: usize = @as(usize, pool_chunk_groups) * num_kv_layers * 2;
        const pool_tiles = try allocator.alloc(metal.KvTile, total_pool_tiles);
        var tiles_built: usize = 0;
        errdefer {
            for (0..tiles_built) |ti| pool_tiles[ti].close();
            allocator.free(pool_tiles);
        }
        for (0..pool_chunk_groups) |_| {
            for (0..num_kv_layers) |ki| {
                const li = kv_idx_to_layer[ki];
                var k_hd: u32 = model.config.head_dim;
                var v_hd: u32 = model.config.head_dim;
                var kvh: u32 = model.config.num_key_value_heads;
                switch (model.layers[li].attn) {
                    .swa => |swa| {
                        k_hd = swa.k_head_dim;
                        v_hd = swa.v_head_dim;
                        kvh = swa.num_kv_heads;
                    },
                    .gqa => |gqa| {
                        k_hd = gqa.k_head_dim;
                        v_hd = gqa.v_head_dim;
                    },
                    else => {},
                }
                const l_rows: u32 = kvh * kv_chunk_tokens;
                pool_tiles[tiles_built] = try metal.KvTile.init(model.device, k_hd, l_rows, .{});
                tiles_built += 1;
                pool_tiles[tiles_built] = try metal.KvTile.init(model.device, v_hd, l_rows, .{});
                tiles_built += 1;
            }
        }

        try model.compute.makeResident(&.{batch_buf});
        if (pool_tiles.len > 0) try model.compute.makeTilesResident(pool_tiles);

        const pool_free_stack = try allocator.alloc(u32, pool_chunk_groups);
        errdefer allocator.free(pool_free_stack);
        batch_slot_common.ChunkGroupFreePool.initStack(pool_free_stack);

        const slots = try allocator.alloc(GraphBatchSlotState, cfg.max_slots);
        var slots_built: usize = 0;
        errdefer {
            for (0..slots_built) |si| {
                allocator.free(slots[si].chunk_group_ids);
                allocator.free(slots[si].chunk_is_shared);
                allocator.free(slots[si].pinned_full_ids);
            }
            allocator.free(slots);
        }
        for (0..cfg.max_slots) |si| {
            const gids = try allocator.alloc(u32, max_chunks);
            errdefer allocator.free(gids);
            @memset(gids, GRAPH_NONE_GROUP);

            const shared = try allocator.alloc(bool, max_chunks);
            errdefer allocator.free(shared);
            @memset(shared, false);

            const pids = try allocator.alloc(u32, max_chunks);
            errdefer allocator.free(pids);
            @memset(pids, prefix_cache_mod.NONE_ID);

            const p_off = si * @as(usize, model.max_seq_len);
            slots[si] = .{
                .chunk_group_ids = gids,
                .chunk_is_shared = shared,
                .pinned_full_ids = pids,
                .prompt_tokens = prompt_hist_all[p_off .. p_off + model.max_seq_len],
            };
            slots_built += 1;
        }

        const handle_len: usize = @max(num_kv_layers, 1);
        const scratch_handles = try allocator.alloc(prefix_cache_mod.KvBlockHandle, handle_len);
        errdefer allocator.free(scratch_handles);
        const scratch_evicted_handles = try allocator.alloc(prefix_cache_mod.KvBlockHandle, handle_len);
        errdefer allocator.free(scratch_evicted_handles);
        const p_res = try allocator.alloc(f32, model.config.vocab_size);
        errdefer allocator.free(p_res);

        var disk_kv_pack_buf: []align(page.APPLE_PAGE_SIZE) u8 = &.{};
        errdefer if (disk_kv_pack_buf.len > 0) allocator.free(disk_kv_pack_buf);
        var disk_gdn_pack_buf: []align(page.APPLE_PAGE_SIZE) u8 = &.{};
        errdefer if (disk_gdn_pack_buf.len > 0) allocator.free(disk_gdn_pack_buf);
        var disk_kv_bytes_per_layer: u32 = 0;
        var disk_gdn_bytes_per_artifact: usize = 0;
        var disk_estimated_artifact_bytes: u64 = 0;
        var disk_prefix_cache: ?prefix_cache_mod.DiskPrefixCache = null;
        errdefer if (disk_prefix_cache) |*dpc| dpc.deinit(allocator);

        if (cfg.disk_prefix_cache_dir) |cache_dir| {
            if (eff_prefix_cache_chunks > 0 and (num_kv_layers > 0 or num_gdn_layers > 0)) {
                if (num_kv_layers > 0) {
                    var max_layer_bytes: u32 = 0;
                    for (0..num_kv_layers) |ki| {
                        const li = kv_idx_to_layer[ki];
                        var k_hd: u32 = model.config.head_dim;
                        var v_hd: u32 = model.config.head_dim;
                        var kvh: u32 = model.config.num_key_value_heads;
                        switch (model.layers[li].attn) {
                            .swa => |swa| {
                                k_hd = swa.k_head_dim;
                                v_hd = swa.v_head_dim;
                                kvh = swa.num_kv_heads;
                            },
                            .gqa => |gqa| {
                                k_hd = gqa.k_head_dim;
                                v_hd = gqa.v_head_dim;
                            },
                            else => {},
                        }
                        const lb = try prefix_cache_mod.DiskPrefixCache.fp16TilePairBytes(
                            kvh,
                            k_hd,
                            v_hd,
                            kv_chunk_tokens,
                        );
                        max_layer_bytes = @max(max_layer_bytes, lb);
                    }
                    disk_kv_bytes_per_layer = max_layer_bytes;
                }
                const total_kv_bytes: usize = std.math.mul(usize, num_kv_layers, disk_kv_bytes_per_layer) catch return error.Overflow;
                if (total_kv_bytes > 0) {
                    const aligned_kv = try page.alignUp(total_kv_bytes);
                    disk_kv_pack_buf = try allocator.alignedAlloc(u8, .fromByteUnits(page.APPLE_PAGE_SIZE), aligned_kv);
                    @memset(disk_kv_pack_buf, 0);
                }

                if (gdn_snapshot_pool) |sp| {
                    disk_gdn_bytes_per_artifact = std.math.add(usize, sp.state_slab_bytes, sp.conv_slab_bytes) catch return error.Overflow;
                    if (disk_gdn_bytes_per_artifact > 0) {
                        const aligned_gdn = try page.alignUp(disk_gdn_bytes_per_artifact);
                        disk_gdn_pack_buf = try allocator.alignedAlloc(u8, .fromByteUnits(page.APPLE_PAGE_SIZE), aligned_gdn);
                        @memset(disk_gdn_pack_buf, 0);
                    }
                }

                disk_estimated_artifact_bytes = try batch_slot_common.computeDiskArtifactFootprint(
                    kv_chunk_tokens,
                    total_kv_bytes,
                    disk_gdn_bytes_per_artifact,
                );
                const cfg_fp = [_]u32{
                    model.config.vocab_size,
                    model.config.hidden_size,
                    model.config.num_hidden_layers,
                    model.config.num_attention_heads,
                    model.config.num_key_value_heads,
                    model.config.head_dim,
                    model.config.linear_num_value_heads,
                    model.config.linear_key_head_dim,
                    model.config.linear_value_head_dim,
                };
                const crc_ids = batch_slot_common.resolveDiskModelCrcPair(
                    model.amf_header_crc32,
                    model.amf_dir_crc32,
                    std.mem.sliceAsBytes(&cfg_fp),
                );
                disk_prefix_cache = try prefix_cache_mod.DiskPrefixCache.init(allocator, .{
                    .cache_dir = cache_dir,
                    .amf_header_crc32 = crc_ids.header,
                    .amf_dir_crc32 = crc_ids.dir,
                    .max_tokens_per_artifact = @max(prefix_cache_mod.DEFAULT_BLOCK_TOKENS, kv_chunk_tokens),
                    .max_kv_bytes_per_artifact = total_kv_bytes,
                    .max_gdn_bytes_per_artifact = disk_gdn_bytes_per_artifact,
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
            .kv_chunk_tokens = kv_chunk_tokens,
            .num_kv_layers = num_kv_layers,
            .num_gdn_layers = num_gdn_layers,
            .num_qsa_layers = num_qsa_layers,
            .num_gqa_layers = num_gqa_layers,
            .pool_chunk_groups = pool_chunk_groups,
            .total_wired_bytes = total_wired_bytes,
            .layer_to_kv_idx = layer_to_kv_idx,
            .kv_idx_to_layer = kv_idx_to_layer,
            .batch_arena = batch_arena,
            .batch_buf = batch_buf,
            .gdn_pool_base_off = gdn_pool_base_off,
            .gdn_slot_stride_bytes = gdn_slot_stride_bytes,
            .gdn_layer_stride_bytes = gdn_layer_stride_bytes,
            .gdn_conv_pool_base_off = gdn_conv_pool_base_off,
            .gdn_conv_slot_stride_bytes = gdn_conv_slot_stride_bytes,
            .gdn_conv_layer_stride_bytes = gdn_conv_layer_stride_bytes,
            .gdn_conv_f16_per_layer = gdn_conv_f16_per_layer,
            .gdn_slot_ids_off = gdn_slot_ids_off,
            .gdn_slot_ids_host = gdn_slot_ids_host,
            .gdn_snapshot_pool = gdn_snapshot_pool,
            .pool_tiles = pool_tiles,
            .pool_free_stack = pool_free_stack,
            .pool_free_top = pool_chunk_groups,
            .kv_tiles_base_off = kv_tiles_base_off,
            .kv_tiles_layer_stride_bytes = kv_tiles_layer_stride_bytes,
            .kv_tiles_host = kv_tiles_host,
            .write_slots_base_off = write_slots_base_off,
            .write_slots_layer_stride_bytes = write_slots_layer_stride_bytes,
            .write_slots_host = write_slots_host,
            .gqa_descs_base_off = gqa_descs_base_off,
            .gqa_descs_layer_stride_bytes = gqa_descs_layer_stride_bytes,
            .gqa_descs_host = gqa_descs_host,
            .gqa_batch_scratch_bind = gqa_batch_scratch_bind,
            .qsa_block_keys_base_off = qsa_block_keys_base_off,
            .qsa_block_keys_slot_stride_bytes = qsa_block_keys_slot_stride_bytes,
            .qsa_block_keys_layer_stride_bytes = qsa_block_keys_layer_stride_bytes,
            .qsa_max_blocks = qsa_max_blocks,
            .slot_mla_kv = slot_mla_kv,
            .slot_csa2_sum = slot_csa2_sum,
            .slot_mla_swa = slot_mla_swa,
            .mla_row0_logits_scratch = mla_row0_logits_scratch,
            .prefix_cache = prefix_cache,
            .disk_prefix_cache = disk_prefix_cache,
            .disk_kv_pack_buf = disk_kv_pack_buf,
            .disk_gdn_pack_buf = disk_gdn_pack_buf,
            .disk_kv_bytes_per_layer = disk_kv_bytes_per_layer,
            .disk_gdn_bytes_per_artifact = disk_gdn_bytes_per_artifact,
            .disk_estimated_artifact_bytes = disk_estimated_artifact_bytes,
            .slots = slots,
            .scratch_handles = scratch_handles,
            .scratch_evicted_handles = scratch_evicted_handles,
            .p_res = p_res,
            .gpu_prefill_mode = eff_gpu_prefill_mode,
            .live_admission = live_admission,
            .spec_max_draft_width = if (spec_needs_checkpoints) cfg.max_spec_draft_width else 0,
            .spec_gdn_pool_bytes = if (spec_needs_checkpoints) gdn_pool_bytes else 0,
            .spec_gdn_conv_pool_bytes = if (spec_needs_checkpoints) gdn_conv_pool_bytes else 0,
            .spec_qsa_bk_bytes = if (spec_needs_checkpoints) qsa_block_keys_total_bytes else 0,
            .gdn_state_spec_base_off = gdn_state_spec_base_off,
            .gdn_conv_spec_base_off = gdn_conv_spec_base_off,
            .qsa_bk_spec_base_off = qsa_bk_spec_base_off,
        };
    }

    pub fn deinit(self: *GraphBatchRuntime, allocator: std.mem.Allocator) void {
        self.flushDiskPrefixCacheOnShutdown();
        if (self.disk_prefix_cache) |*dpc| {
            dpc.flush();
            self.last_disk_prefix_stats = dpc.stats();
            dpc.deinit(allocator);
            self.disk_prefix_cache = null;
        }
        if (self.disk_gdn_pack_buf.len > 0) {
            allocator.free(self.disk_gdn_pack_buf);
            self.disk_gdn_pack_buf = &.{};
        }
        if (self.disk_kv_pack_buf.len > 0) {
            allocator.free(self.disk_kv_pack_buf);
            self.disk_kv_pack_buf = &.{};
        }
        for (self.slots) |*slot| self.unpinSlotLora(slot);
        if (self.slot_mla_swa.len > 0) allocator.free(self.slot_mla_swa);
        if (self.slot_csa2_sum.len > 0) allocator.free(self.slot_csa2_sum);
        if (self.slot_mla_kv.len > 0) allocator.free(self.slot_mla_kv);
        allocator.free(self.p_res);
        allocator.free(self.scratch_evicted_handles);
        allocator.free(self.scratch_handles);
        for (self.slots) |slot| {
            allocator.free(slot.chunk_group_ids);
            allocator.free(slot.chunk_is_shared);
            allocator.free(slot.pinned_full_ids);
        }
        allocator.free(self.slots);
        allocator.free(self.pool_free_stack);
        if (self.pool_tiles.len > 0) {
            self.model.compute.removeTilesResident(self.pool_tiles) catch |err| {
                std.debug.panic("GraphBatchRuntime removeTilesResident failed: {}", .{err});
            };
            for (self.pool_tiles) |tile| tile.close();
        }
        allocator.free(self.pool_tiles);
        self.model.compute.removeResident(&.{self.batch_buf}) catch |err| {
            std.debug.panic("GraphBatchRuntime removeResident failed: {}", .{err});
        };
        self.batch_buf.close();
        self.batch_arena.deinit();
        self.prefix_cache = null;
        self.gdn_snapshot_pool = null;
        allocator.free(self.kv_idx_to_layer);
        allocator.free(self.layer_to_kv_idx);
    }

    pub fn totalWiredBytes(self: *const GraphBatchRuntime) u64 {
        return self.total_wired_bytes;
    }

    pub fn stats(self: *const GraphBatchRuntime) GraphBatchStats {
        const pc_cap: u32 = if (self.prefix_cache) |pc| pc.spec.max_entries else 0;
        const pc_live: u32 = if (self.prefix_cache) |pc| pc.liveEntries() else 0;
        const pc_pinned: u32 = if (self.prefix_cache) |pc| pc.pinnedEntries() else 0;
        const b_hits: u64 = if (self.prefix_cache) |pc| pc.boundary_hits else 0;
        const ef_evicts: u64 = if (self.prefix_cache) |pc| pc.evict_first_evictions else 0;
        const gdn_act: u32 = if (self.gdn_snapshot_pool) |sp| sp.activeCount() else 0;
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
            .gdn_snapshots_active = gdn_act,
            .prefix_hits = self.prefix_hits,
            .prefix_hit_tokens = self.prefix_hit_tokens,
            .prefix_cow_copies = self.prefix_cow_copies,
            .boundary_hits = b_hits,
            .evict_first_evictions = ef_evicts,
            .gdn_snapshot_clones = self.gdn_snapshot_clones,
            .decode_batch_steps = self.decode_batch_steps,
            .decode_batch_tokens = self.decode_batch_tokens,
            .total_wired_bytes = self.total_wired_bytes,
            .live_admission = self.live_admission,
            .disk_prefix_stats = dpc_stats,
        };
    }

    pub fn batchBackend(self: *GraphBatchRuntime) batch_sched.BatchBackend {
        return .{
            .ctx = self,
            .lookupPrefixFn = if (self.prefix_cache != null) lookupPrefixCb else null,
            .prefillSlotFn = prefillSlotCb,
            .stepDecodeBatchFn = stepDecodeBatchCb,
            .releaseSlotFn = releaseSlotCb,
        };
    }

    inline fn teardownCounters(self: *GraphBatchRuntime) batch_slot_common.TeardownCounters {
        return batch_slot_common.TeardownCounters.init(
            &self.teardown_recovery_errors,
            &self.last_teardown_error,
        );
    }

    inline fn chunkPool(self: *GraphBatchRuntime) batch_slot_common.ChunkGroupFreePool {
        return .{
            .stack = self.pool_free_stack,
            .top = &self.pool_free_top,
            .capacity = self.pool_chunk_groups,
        };
    }

    fn unpinSlotLora(self: *GraphBatchRuntime, slot: *GraphBatchSlotState) void {
        batch_slot_common.unpinSlotLora(
            self.model.lora_registry,
            &slot.lora_slot,
            &slot.lora_generation,
            &slot.lora_pinned,
            self.teardownCounters(),
        );
    }

    fn resolveValidatedSlotLora(
        self: *const GraphBatchRuntime,
        slot: *const GraphBatchSlotState,
    ) error{InvalidState}!u32 {
        return batch_slot_common.resolveValidatedSlotLora(
            self.model.lora_registry,
            slot.lora_slot,
            slot.lora_generation,
            slot.lora_pinned,
        );
    }

    pub fn setSlotLora(self: *GraphBatchRuntime, slot_id: u32, lora_slot: u32) lora.LoraError!void {
        if (slot_id >= self.max_slots) return error.InvalidConfig;
        const slot = &self.slots[slot_id];
        try batch_slot_common.setSlotLoraBinding(
            self.model.lora_registry,
            lora_slot,
            &slot.lora_slot,
            &slot.lora_generation,
            &slot.lora_pinned,
            self.teardownCounters(),
        );
    }

    pub fn setSlotLoraAdapter(self: *GraphBatchRuntime, slot_id: u32, name: ?[]const u8) lora.LoraError!void {
        if (slot_id >= self.max_slots) return;
        const slot = &self.slots[slot_id];
        const raw = name orelse {
            self.unpinSlotLora(slot);
            return;
        };
        if (raw.len == 0) {
            self.unpinSlotLora(slot);
            return;
        }
        const reg = self.model.lora_registry orelse return error.AdapterNotFound;
        const sid_opt: ?u32 = if (reg.findSlotByName(raw)) |sid|
            sid
        else if (std.mem.indexOfScalar(u8, raw, ':') != null)
            try reg.resolveModelSelector(raw)
        else
            return error.AdapterNotFound;
        const sid = sid_opt orelse {
            self.unpinSlotLora(slot);
            return;
        };
        const handle = try reg.pinSlot(sid);
        self.unpinSlotLora(slot);
        slot.lora_slot = handle.slot_id;
        slot.lora_generation = handle.generation;
        slot.lora_pinned = true;
    }

    pub fn selectSlotModelAdapter(self: *GraphBatchRuntime, slot_id: u32, model_selector: []const u8) lora.LoraError!void {
        if (slot_id >= self.max_slots) return;
        const slot = &self.slots[slot_id];
        const sel = lora.parseModelSelector(model_selector);
        if (sel.adapter == null) {
            self.unpinSlotLora(slot);
            return;
        }
        const reg = self.model.lora_registry orelse return error.AdapterNotFound;
        const sid = (try reg.resolveModelSelector(model_selector)) orelse {
            self.unpinSlotLora(slot);
            return;
        };
        const handle = try reg.pinSlot(sid);
        self.unpinSlotLora(slot);
        slot.lora_slot = handle.slot_id;
        slot.lora_generation = handle.generation;
        slot.lora_pinned = true;
    }

    fn poolTilePair(self: *const GraphBatchRuntime, group_id: u32, kv_idx: u32) struct { k: metal.KvTile, v: metal.KvTile } {
        const base = (@as(usize, group_id) * self.num_kv_layers + kv_idx) * 2;
        return .{ .k = self.pool_tiles[base], .v = self.pool_tiles[base + 1] };
    }

    fn slotKvTilesSlice(self: *const GraphBatchRuntime, kv_idx: u32, slot_id: u32) []attention.KvTilePair {
        const stride_elems = self.kv_tiles_layer_stride_bytes / @sizeOf(attention.KvTilePair);
        const start = @as(usize, kv_idx) * stride_elems + @as(usize, slot_id) * self.max_chunks;
        return self.kv_tiles_host[start .. start + self.max_chunks];
    }

    fn slotKvTilesBinding(self: *const GraphBatchRuntime, kv_idx: u32, slot_id: u32) metal.BufferBinding {
        const off = self.kv_tiles_base_off +
            @as(u64, kv_idx) * self.kv_tiles_layer_stride_bytes +
            @as(u64, slot_id) * @as(u64, self.max_chunks) * @sizeOf(attention.KvTilePair);
        return .{ .buffer = self.batch_buf, .offset = off };
    }

    fn layerKvTilesBinding(self: *const GraphBatchRuntime, kv_idx: u32) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.kv_tiles_base_off + @as(u64, kv_idx) * self.kv_tiles_layer_stride_bytes,
        };
    }

    fn gdnLayerPoolBinding(self: *const GraphBatchRuntime, gdn_idx: u32) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.gdn_pool_base_off + @as(u64, gdn_idx) * self.gdn_layer_stride_bytes,
        };
    }

    fn gdnSlotStateBinding(self: *const GraphBatchRuntime, gdn_idx: u32, slot_id: u32) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.gdn_pool_base_off +
                @as(u64, gdn_idx) * self.gdn_layer_stride_bytes +
                @as(u64, slot_id) * self.gdn_slot_stride_bytes,
        };
    }

    fn gdnSlotConvBinding(self: *const GraphBatchRuntime, gdn_idx: u32, slot_id: u32) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.gdn_conv_pool_base_off +
                @as(u64, gdn_idx) * self.gdn_conv_layer_stride_bytes +
                @as(u64, slot_id) * self.gdn_conv_slot_stride_bytes,
        };
    }

    fn qsaSlotBlockKeysBinding(self: *const GraphBatchRuntime, qsa_idx: u32, slot_id: u32) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.qsa_block_keys_base_off +
                @as(u64, qsa_idx) * self.qsa_block_keys_layer_stride_bytes +
                @as(u64, slot_id) * self.qsa_block_keys_slot_stride_bytes,
        };
    }

    fn gqaWriteSlotsSlice(self: *const GraphBatchRuntime, gqa_idx: u32) []attention.BatchKvWriteSlot {
        const stride_elems = self.write_slots_layer_stride_bytes / @sizeOf(attention.BatchKvWriteSlot);
        const start = @as(usize, gqa_idx) * stride_elems;
        return self.write_slots_host[start .. start + self.max_slots];
    }

    fn gqaWriteSlotsBinding(self: *const GraphBatchRuntime, gqa_idx: u32) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.write_slots_base_off + @as(u64, gqa_idx) * self.write_slots_layer_stride_bytes,
        };
    }

    fn gqaDescsSlice(self: *const GraphBatchRuntime, gqa_idx: u32) []attention.BatchGqaSlotDesc {
        const stride_elems = self.gqa_descs_layer_stride_bytes / @sizeOf(attention.BatchGqaSlotDesc);
        const start = @as(usize, gqa_idx) * stride_elems;
        return self.gqa_descs_host[start .. start + self.max_slots];
    }

    fn gqaDescsBinding(self: *const GraphBatchRuntime, gqa_idx: u32) metal.BufferBinding {
        return .{
            .buffer = self.batch_buf,
            .offset = self.gqa_descs_base_off + @as(u64, gqa_idx) * self.gqa_descs_layer_stride_bytes,
        };
    }

    fn kvLayerGeometry(self: *const GraphBatchRuntime, kv_idx: usize) struct {
        k_row_bytes: usize,
        v_row_bytes: usize,
        rows: u32,
    } {
        const li = self.kv_idx_to_layer[kv_idx];
        var k_hd: u32 = self.model.config.head_dim;
        var v_hd: u32 = self.model.config.head_dim;
        var kvh: u32 = self.model.config.num_key_value_heads;
        switch (self.model.layers[li].attn) {
            .swa => |swa| {
                k_hd = swa.k_head_dim;
                v_hd = swa.v_head_dim;
                kvh = swa.num_kv_heads;
            },
            .gqa => |gqa| {
                k_hd = gqa.k_head_dim;
                v_hd = gqa.v_head_dim;
            },
            else => {},
        }
        return .{
            .k_row_bytes = @as(usize, k_hd) * @sizeOf(f16),
            .v_row_bytes = @as(usize, v_hd) * @sizeOf(f16),
            .rows = kvh * self.kv_chunk_tokens,
        };
    }

    fn onBeforePrefixEvictCb(ctx: *anyopaque, victim_id: u32) void {
        const self: *GraphBatchRuntime = @ptrCast(@alignCast(ctx));
        self.maybeSpillLiveEntryToDisk(victim_id, false);
    }

    inline fn evictSpillHook(self: *GraphBatchRuntime) ?batch_slot_common.EvictSpillHook {
        if (self.disk_prefix_cache == null) return null;
        return .{ .ctx = self, .on_before_evict = onBeforePrefixEvictCb };
    }

    /// Flushes all SARIA-admitted unspilled full blocks synchronously and drains
    /// the background `DiskPrefixCache` spill queue before reading final stats.
    pub fn flushDiskPrefixCache(self: *GraphBatchRuntime) void {
        self.flushDiskPrefixCacheOnShutdown();
        if (self.disk_prefix_cache) |*dpc| {
            dpc.flush();
        }
    }

    fn flushDiskPrefixCacheOnShutdown(self: *GraphBatchRuntime) void {
        if (self.disk_prefix_cache == null) return;
        const pc = &(self.prefix_cache orelse return);
        for (0..pc.spec.max_entries) |id| {
            self.maybeSpillLiveEntryToDisk(@intCast(id), true);
        }
    }

    fn maybeSpillLiveEntryToDisk(self: *GraphBatchRuntime, entry_id: u32, sync: bool) void {
        var dpc = &(self.disk_prefix_cache orelse return);
        var pc = &(self.prefix_cache orelse return);
        const info = pc.entryInfo(entry_id) catch return;
        if (info.spilled_to_disk or info.valid_tokens != pc.spec.block_tokens) return;
        if (self.num_gdn_layers > 0 and info.gdn_snapshot_id == prefix_cache_mod.NO_SNAPSHOT) return;

        const decision = dpc.shouldAdmitSpill(.{
            .hit_count = info.hit_count,
            .prefix_tokens = info.valid_tokens,
            .evict_first = info.evict_first,
            .already_spilled = info.spilled_to_disk,
            .estimated_bytes = self.disk_estimated_artifact_bytes,
        });
        if (!decision.isAdmitted()) return;

        const tokens = pc.entryTokens(entry_id) catch return;
        const parent_hash = pc.entryParentHash(entry_id) catch return;

        var kv_slice: []const u8 = &.{};
        if (self.num_kv_layers > 0) {
            const handles = pc.entryHandles(entry_id) catch return;
            if (handles.len != self.num_kv_layers) return;
            const total_kv_bytes: usize = @as(usize, self.num_kv_layers) * self.disk_kv_bytes_per_layer;
            if (total_kv_bytes > self.disk_kv_pack_buf.len) return;
            for (0..self.num_kv_layers) |ki| {
                if (handles[ki].storage != .active_tile) return;
                const pair = self.poolTilePair(handles[ki].pool_slot_id, @intCast(ki));
                const geom = self.kvLayerGeometry(ki);
                const layer_dst = self.disk_kv_pack_buf[ki * self.disk_kv_bytes_per_layer ..][0..self.disk_kv_bytes_per_layer];
                batch_slot_common.packKvTilePair(
                    pair.k,
                    pair.v,
                    geom.k_row_bytes,
                    geom.v_row_bytes,
                    geom.rows,
                    layer_dst,
                ) catch |err| {
                    self.teardownCounters().record(err);
                    return;
                };
            }
            kv_slice = self.disk_kv_pack_buf[0..total_kv_bytes];
        }

        var gdn_slice: ?[]const u8 = null;
        if (self.num_gdn_layers > 0) {
            const sp = &(self.gdn_snapshot_pool orelse return);
            if (info.gdn_snapshot_id >= sp.spec.max_snapshots or self.disk_gdn_bytes_per_artifact > self.disk_gdn_pack_buf.len) {
                return;
            }
            const arena_bytes = self.batch_arena.bytes();
            const st_off: usize = @intCast(sp.base_offset + @as(u64, info.gdn_snapshot_id) * sp.state_slab_bytes);
            @memcpy(self.disk_gdn_pack_buf[0..sp.state_slab_bytes], arena_bytes[st_off..][0..sp.state_slab_bytes]);
            if (sp.conv_slab_bytes > 0) {
                const cv_off: usize = @intCast(sp.conv_base_offset + @as(u64, info.gdn_snapshot_id) * sp.conv_slab_bytes);
                @memcpy(
                    self.disk_gdn_pack_buf[sp.state_slab_bytes..][0..sp.conv_slab_bytes],
                    arena_bytes[cv_off..][0..sp.conv_slab_bytes],
                );
            }
            gdn_slice = self.disk_gdn_pack_buf[0..self.disk_gdn_bytes_per_artifact];
        }

        const kv_fmt: prefix_cache_mod.DiskKvFormat = if (self.num_kv_layers > 0) .fp16_tile else .none;
        const q_tag: u16 = if (self.num_kv_layers > 0)
            batch_slot_common.DISK_QUANT_PROFILE_FP16_TILE
        else
            batch_slot_common.DISK_QUANT_PROFILE_GDN_ONLY;
        const payload: prefix_cache_mod.DiskSpillPayload = .{
            .prefix_hash = info.hash,
            .parent_hash = parent_hash,
            .tokens = tokens,
            .num_kv_layers = self.num_kv_layers,
            .kv_format = kv_fmt,
            .quant_profile_tag = q_tag,
            .kv_bytes_per_layer = self.disk_kv_bytes_per_layer,
            .kv_bytes = kv_slice,
            .gdn_bytes = gdn_slice,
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

    fn reloadMissingFullBlocksFromDisk(
        self: *GraphBatchRuntime,
        slot_id: u32,
        prompt_tokens: []const u32,
        match: *prefix_cache_mod.PrefixMatch,
    ) void {
        var dpc = &(self.disk_prefix_cache orelse return);
        var pc = &(self.prefix_cache orelse return);
        const slot = &self.slots[slot_id];
        const bs = self.kv_chunk_tokens;
        if (prompt_tokens.len <= 1 or (self.num_kv_layers == 0 and self.num_gdn_layers == 0)) return;
        const limit_len = prompt_tokens.len - 1;

        var parent_id: u32 = if (match.full_block_count > 0)
            slot.pinned_full_ids[match.full_block_count - 1]
        else
            prefix_cache_mod.NONE_ID;
        var parent_hash: u64 = if (parent_id != prefix_cache_mod.NONE_ID)
            (pc.entryInfo(parent_id) catch return).hash
        else
            0;

        const kv_fmt: prefix_cache_mod.DiskKvFormat = if (self.num_kv_layers > 0) .fp16_tile else .none;
        const q_tag: u16 = if (self.num_kv_layers > 0)
            batch_slot_common.DISK_QUANT_PROFILE_FP16_TILE
        else
            batch_slot_common.DISK_QUANT_PROFILE_GDN_ONLY;
        const total_kv_bytes: usize = @as(usize, self.num_kv_layers) * self.disk_kv_bytes_per_layer;
        const kv_dst: []u8 = if (total_kv_bytes > 0) self.disk_kv_pack_buf[0..total_kv_bytes] else &.{};
        const gdn_dst: ?[]u8 = if (self.disk_gdn_bytes_per_artifact > 0)
            self.disk_gdn_pack_buf[0..self.disk_gdn_bytes_per_artifact]
        else
            null;

        while (match.full_block_count < self.max_chunks and (@as(usize, match.full_block_count) + 1) * bs <= limit_len) {
            const c = match.full_block_count;
            const tok_start: usize = @as(usize, c) * bs;
            const chunk_tokens = prompt_tokens[tok_start .. tok_start + bs];
            const chain_hash = prefix_cache_mod.hashBlock(parent_hash, chunk_tokens);

            const hit_opt = dpc.reload(
                chain_hash,
                chunk_tokens,
                kv_fmt,
                q_tag,
                kv_dst,
                gdn_dst,
            ) catch |err| {
                self.teardownCounters().record(err);
                break;
            };
            const hit = hit_opt orelse break;
            if (self.num_gdn_layers > 0) {
                if (!hit.has_gdn_snapshot or hit.gdn_bytes_loaded != self.disk_gdn_bytes_per_artifact) {
                    break;
                }
            }

            if (match.tail_entry_id != prefix_cache_mod.NONE_ID) {
                batch_slot_common.releaseTailPinSafe(pc, match, self.teardownCounters());
                match.tail_tokens = 0;
            }

            var gid: u32 = GRAPH_NONE_GROUP;
            if (self.num_kv_layers > 0) {
                gid = self.acquireChunkGroup() orelse break;
                var unpack_ok = true;
                for (0..self.num_kv_layers) |ki| {
                    const pair = self.poolTilePair(gid, @intCast(ki));
                    const geom = self.kvLayerGeometry(ki);
                    const layer_src = kv_dst[ki * self.disk_kv_bytes_per_layer ..][0..self.disk_kv_bytes_per_layer];
                    batch_slot_common.unpackKvTilePair(
                        pair.k,
                        pair.v,
                        geom.k_row_bytes,
                        geom.v_row_bytes,
                        geom.rows,
                        layer_src,
                    ) catch |err| {
                        self.teardownCounters().record(err);
                        unpack_ok = false;
                        break;
                    };
                    self.scratch_handles[ki] = prefix_cache_mod.KvBlockHandle.activeFromTiles(pair.k, pair.v, gid);
                }
                if (!unpack_ok) {
                    self.releaseChunkGroup(gid);
                    break;
                }
            } else {
                self.scratch_handles[0] = .{ .k_tex_id = 0, .v_tex_id = 0, .pool_slot_id = 0, .storage = .active_tile };
            }

            var snap_id: u32 = prefix_cache_mod.NO_SNAPSHOT;
            if (self.num_gdn_layers > 0) {
                snap_id = self.acquireGdnSnapshotSlot() orelse {
                    if (gid != GRAPH_NONE_GROUP) self.releaseChunkGroup(gid);
                    break;
                };
                const sp = &(self.gdn_snapshot_pool.?);
                const arena_bytes = self.batch_arena.bytes();
                const st_off: usize = @intCast(sp.base_offset + @as(u64, snap_id) * sp.state_slab_bytes);
                @memcpy(arena_bytes[st_off..][0..sp.state_slab_bytes], gdn_dst.?[0..sp.state_slab_bytes]);
                if (sp.conv_slab_bytes > 0) {
                    const cv_off: usize = @intCast(sp.conv_base_offset + @as(u64, snap_id) * sp.conv_slab_bytes);
                    @memcpy(
                        arena_bytes[cv_off..][0..sp.conv_slab_bytes],
                        gdn_dst.?[sp.state_slab_bytes..][0..sp.conv_slab_bytes],
                    );
                }
            }

            if (pc.freeEntries() == 0 and !pc.hasFullBlock(parent_id, chunk_tokens)) {
                batch_slot_common.evictOneForSpill(
                    &self.prefix_cache,
                    self.chunkPool(),
                    null,
                    &self.gdn_snapshot_pool,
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
                    .gdn_snapshot_id = snap_id,
                    .evict_if_full = true,
                    .evicted_handles_out = self.scratch_evicted_handles,
                    .pin_on_insert = true,
                },
            ) catch |err| {
                self.teardownCounters().record(err);
                if (gid != GRAPH_NONE_GROUP) self.releaseChunkGroup(gid);
                self.releaseGdnSnapshotSafe(snap_id);
                break;
            };
            if (ins.evicted) |ev| self.reclaimEvicted(ev, self.scratch_evicted_handles);
            if (ins.already_existed) {
                if (gid != GRAPH_NONE_GROUP) self.releaseChunkGroup(gid);
                self.releaseGdnSnapshotSafe(snap_id);
            }
            pc.markSpilledToDisk(ins.entry_id) catch |err| {
                self.teardownCounters().record(err);
            };

            const bound_info = pc.entryInfo(ins.entry_id) catch break;
            slot.pinned_full_ids[match.full_block_count] = ins.entry_id;
            match.full_block_count += 1;
            match.matched_tokens = match.full_block_count * bs;
            match.gdn_snapshot_id = bound_info.gdn_snapshot_id;
            parent_id = ins.entry_id;
            parent_hash = chain_hash;
        }
    }

    fn releaseChunkGroup(self: *GraphBatchRuntime, group_id: u32) void {
        self.chunkPool().release(group_id);
    }

    fn releaseGdnSnapshotSafe(self: *GraphBatchRuntime, snap_id: u32) void {
        batch_slot_common.releaseRecurrentSnapshotSlot(
            &self.gdn_snapshot_pool,
            snap_id,
            self.teardownCounters(),
        );
    }

    fn reclaimEvicted(self: *GraphBatchRuntime, ev: prefix_cache_mod.EvictedEntry, handles: []const prefix_cache_mod.KvBlockHandle) void {
        batch_slot_common.reclaimEvictedEntry(
            self.chunkPool(),
            null,
            &self.gdn_snapshot_pool,
            ev,
            handles,
            self.teardownCounters(),
        );
    }

    fn acquireChunkGroup(self: *GraphBatchRuntime) ?u32 {
        if (self.num_kv_layers == 0) return GRAPH_NONE_GROUP;
        return batch_slot_common.acquireChunkGroupWithSpill(
            self.chunkPool(),
            &self.prefix_cache,
            self.scratch_evicted_handles,
            null,
            &self.gdn_snapshot_pool,
            self.teardownCounters(),
            self.evictSpillHook(),
        );
    }

    fn acquireGdnSnapshotSlot(self: *GraphBatchRuntime) ?u32 {
        return batch_slot_common.acquireRecurrentSnapshotSlotWithSpill(
            &self.gdn_snapshot_pool,
            self.chunkPool(),
            &self.prefix_cache,
            self.scratch_evicted_handles,
            null,
            self.teardownCounters(),
            self.evictSpillHook(),
        );
    }

    fn clearSlotGdnState(self: *GraphBatchRuntime, slot_id: u32) void {
        if (self.num_gdn_layers == 0) return;
        const base = self.batch_arena.bytes();
        for (0..self.num_gdn_layers) |g| {
            const s_off: usize = @intCast(self.gdn_pool_base_off + g * self.gdn_layer_stride_bytes + @as(usize, slot_id) * self.gdn_slot_stride_bytes);
            @memset(base[s_off .. s_off + self.gdn_slot_stride_bytes], 0);
            if (self.gdn_conv_slot_stride_bytes > 0) {
                const c_off: usize = @intCast(self.gdn_conv_pool_base_off + g * self.gdn_conv_layer_stride_bytes + @as(usize, slot_id) * self.gdn_conv_slot_stride_bytes);
                @memset(base[c_off .. c_off + self.gdn_conv_slot_stride_bytes], 0);
            }
        }
    }

    fn saveOrRestoreGdnSnapshotGpu(self: *GraphBatchRuntime, slot_id: u32, snap_id: u32, is_restore: bool) bool {
        const sp = &(self.gdn_snapshot_pool orelse return false);
        const snap_state = sp.stateBinding(self.batch_buf, snap_id) catch return false;
        const snap_conv = sp.convBinding(self.batch_buf, snap_id) catch return false;
        const slot_state: metal.BufferBinding = .{
            .buffer = self.batch_buf,
            .offset = self.gdn_pool_base_off + @as(u64, slot_id) * self.gdn_slot_stride_bytes,
        };
        const slot_conv: ?metal.BufferBinding = if (self.gdn_conv_f16_per_layer > 0) .{
            .buffer = self.batch_buf,
            .offset = self.gdn_conv_pool_base_off + @as(u64, slot_id) * self.gdn_conv_slot_stride_bytes,
        } else null;
        const slot_state_layer_stride_f32: u32 = @intCast(self.gdn_layer_stride_bytes / @sizeOf(f32));
        const slot_conv_layer_stride_f16: u32 = @intCast(self.gdn_conv_layer_stride_bytes / @sizeOf(f16));

        var frame = self.model.compute.beginFrame(self.model.timeout_ms) catch return false;
        self.model.hybrid_pipes.encodeGdnCloneState(&frame, .{
            .src_state = if (is_restore) snap_state else slot_state,
            .dst_state = if (is_restore) slot_state else snap_state,
            .src_conv = if (is_restore) snap_conv else slot_conv,
            .dst_conv = if (is_restore) slot_conv else snap_conv,
            .num_gdn_layers = self.num_gdn_layers,
            .state_f32_per_layer = sp.layer_state_elems,
            .src_state_layer_stride_f32 = if (is_restore) sp.stateLayerStrideF32() else slot_state_layer_stride_f32,
            .dst_state_layer_stride_f32 = if (is_restore) slot_state_layer_stride_f32 else sp.stateLayerStrideF32(),
            .conv_f16_per_layer = self.gdn_conv_f16_per_layer,
            .src_conv_layer_stride_f16 = if (is_restore) sp.convLayerStrideF16() else slot_conv_layer_stride_f16,
            .dst_conv_layer_stride_f16 = if (is_restore) slot_conv_layer_stride_f16 else sp.convLayerStrideF16(),
        }, false) catch {
            frame.abort();
            return false;
        };
        const sig = frame.commit() catch return false;
        self.model.compute.wait(sig, self.model.timeout_ms) catch return false;
        self.gdn_snapshot_clones += 1;
        return true;
    }

    fn copyTailGroupGpu(self: *GraphBatchRuntime, src_group: u32, dst_group: u32, valid_tokens: u32) bool {
        if (self.num_kv_layers == 0) return true;
        var frame = self.model.compute.beginFrame(self.model.timeout_ms) catch return false;
        for (0..self.num_kv_layers) |ki| {
            const src_pair = self.poolTilePair(src_group, @intCast(ki));
            const dst_pair = self.poolTilePair(dst_group, @intCast(ki));
            prefix_cache_mod.PrefixCache.encodeTailCowCopy(
                self.model.attn_pipes,
                &frame,
                src_pair.k,
                src_pair.v,
                dst_pair.k,
                dst_pair.v,
                self.model.config.num_key_value_heads,
                self.model.config.head_dim,
                self.kv_chunk_tokens,
                valid_tokens,
                false,
            ) catch {
                frame.abort();
                return false;
            };
        }
        const sig = frame.commit() catch return false;
        self.model.compute.wait(sig, self.model.timeout_ms) catch return false;
        self.prefix_cow_copies += 1;
        return true;
    }

    fn refreshSlotQsaBlockSummaries(self: *GraphBatchRuntime, slot_id: u32, start_pos: u32, new_kv_len: u32) bool {
        if (self.num_qsa_layers == 0 or new_kv_len == 0) return true;
        var frame = self.model.compute.beginFrame(self.model.timeout_ms) catch return false;
        var had = false;
        const blk_tok = self.model.config.qsa_block_size;
        for (self.model.layers, 0..) |layer, l| {
            switch (layer.attn) {
                .qsa => |qsa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const start_block: u32 = start_pos / blk_tok;
                    const total_blocks: u32 = (new_kv_len + blk_tok - 1) / blk_tok;
                    const num_blocks: u32 = if (total_blocks > start_block) (total_blocks - start_block) else 1;
                    self.model.hybrid_pipes.encodeQsaUpdateBlockSummary(&frame, .{
                        .kv_tiles = self.slotKvTilesBinding(kv_idx, slot_id),
                        .block_keys = self.qsaSlotBlockKeysBinding(qsa.qsa_idx, slot_id),
                        .num_kv_heads = self.model.config.num_key_value_heads,
                        .head_dim = self.model.config.head_dim,
                        .kv_len = new_kv_len,
                        .window_size = 0,
                        .ring_capacity = 0,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .block_tokens = blk_tok,
                        .start_block = start_block,
                        .num_blocks = num_blocks,
                    }, had) catch {
                        frame.abort();
                        return false;
                    };
                    had = true;
                },
                else => {},
            }
        }
        if (had) {
            const sig = frame.commit() catch return false;
            self.model.compute.wait(sig, self.model.timeout_ms) catch return false;
        } else {
            frame.abort();
        }
        return true;
    }

    fn ensureSlotWritableChunk(self: *GraphBatchRuntime, slot_id: u32, chunk_idx: u32) bool {
        if (self.num_kv_layers == 0) return true;
        if (chunk_idx >= self.max_chunks) return false;
        const slot = &self.slots[slot_id];
        if (slot.chunk_group_ids[chunk_idx] != GRAPH_NONE_GROUP) {
            return !slot.chunk_is_shared[chunk_idx];
        }
        const g = self.acquireChunkGroup() orelse return false;
        slot.chunk_group_ids[chunk_idx] = g;
        slot.chunk_is_shared[chunk_idx] = false;
        for (0..self.num_kv_layers) |ki| {
            const pair = self.poolTilePair(g, @intCast(ki));
            self.slotKvTilesSlice(@intCast(ki), slot_id)[chunk_idx] = attention.KvTilePair.fromTiles(pair.k, pair.v, .rgba16f);
        }
        return true;
    }

    fn resetSlotState(self: *GraphBatchRuntime, slot_id: u32) void {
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
        slot.seq_len = 0;
        slot.swa_logical_cursor = 0;
        slot.sconv_pos = 0;
        slot.spec_base_pos = 0;
        slot.spec_draft_width = 0;
        slot.spec_gdn_checkpoint_mask = 0;
        slot.loop_cd_think.reset();
        slot.loop_cd_think_snap = .{};
        slot.ced_encoder_prefix_len = 0;
        slot.matched_prefix_tokens = 0;
        if (self.slot_mla_kv.len > 0) {
            @memset(self.slot_mla_kv[slot_id].backing, 0);
            @memset(self.slot_csa2_sum[slot_id].backing, 0);
            if (self.slot_mla_swa.len > 0) @memset(self.slot_mla_swa[slot_id].backing, 0);
        }
        slot.prefix_cached_full_chunks = 0;
        slot.last_cached_parent_id = prefix_cache_mod.NONE_ID;
        slot.in_use = false;
        self.clearSlotGdnState(slot_id);
        for (0..self.num_kv_layers) |ki| {
            @memset(self.slotKvTilesSlice(@intCast(ki), slot_id), .{ .k_tex_id = 0, .v_tex_id = 0 });
        }
    }

    fn lookupPrefixCb(ctx: *anyopaque, slot_id: u16, prompt_tokens: []const u32) batch_sched.PrefixLookupResult {
        const self: *GraphBatchRuntime = @ptrCast(@alignCast(ctx));
        return self.lookupPrefix(slot_id, prompt_tokens);
    }

    pub fn lookupPrefix(self: *GraphBatchRuntime, slot_id: u16, prompt_tokens: []const u32) batch_sched.PrefixLookupResult {
        if (slot_id >= self.max_slots) return .{};
        self.resetSlotState(slot_id);
        const slot = &self.slots[slot_id];
        slot.in_use = true;
        const handle: u64 = @as(u64, slot_id) + 1;
        if (slot.lora_slot != lora.NO_ADAPTER) {
            return .{ .matched_tokens = 0, .prefix_handle = handle };
        }

        var pc = &(self.prefix_cache orelse return .{ .matched_tokens = 0, .prefix_handle = handle });
        if (!batch_slot_common.validatePrefixLookupPrompt(
            prompt_tokens,
            self.model.max_seq_len,
            self.model.config.vocab_size,
        )) {
            return .{ .matched_tokens = 0, .prefix_handle = handle };
        }

        const require_gdn = (self.num_gdn_layers > 0);
        var match = pc.matchAndPin(prompt_tokens, slot.pinned_full_ids[0..self.max_chunks], .{
            .max_match_tokens = prompt_tokens.len - 1,
            .allow_partial_tail = true,
            .require_gdn_snapshot = require_gdn,
        }) catch return .{ .matched_tokens = 0, .prefix_handle = handle };

        if (self.disk_prefix_cache != null) {
            for (slot.pinned_full_ids[0..match.full_block_count]) |eid| {
                self.maybeSpillLiveEntryToDisk(eid, false);
            }
            self.reloadMissingFullBlocksFromDisk(slot_id, prompt_tokens, &match);
        }

        if (match.matched_tokens == 0) {
            return .{ .matched_tokens = 0, .prefix_handle = handle };
        }

        // Bind shared full KV chunks (`0` copy).
        if (self.num_kv_layers > 0) {
            for (0..match.full_block_count) |ci| {
                const eid = slot.pinned_full_ids[ci];
                const h0 = pc.entryHandle(eid, 0) catch |err| {
                    self.teardownCounters().record(err);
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
                slot.chunk_group_ids[ci] = h0.pool_slot_id;
                slot.chunk_is_shared[ci] = true;
                for (0..self.num_kv_layers) |ki| {
                    const hl = pc.entryHandle(eid, @intCast(ki)) catch |err| {
                        self.teardownCounters().record(err);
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
                    self.slotKvTilesSlice(@intCast(ki), slot_id)[ci] = hl.toTilePair();
                }
            }
        }
        slot.pinned_full_count = match.full_block_count;
        slot.prefix_cached_full_chunks = match.full_block_count;
        slot.last_cached_parent_id = if (match.full_block_count > 0)
            slot.pinned_full_ids[match.full_block_count - 1]
        else
            prefix_cache_mod.NONE_ID;

        var final_matched = match.full_block_count * self.kv_chunk_tokens;
        var effective_snap = if (match.full_block_count > 0) blk_snap: {
            const info = pc.entryInfo(slot.pinned_full_ids[match.full_block_count - 1]) catch |err| {
                self.teardownCounters().record(err);
                batch_slot_common.releaseTailPinSafe(pc, &match, self.teardownCounters());
                self.resetSlotState(slot_id);
                slot.in_use = true;
                return .{ .matched_tokens = 0, .prefix_handle = handle };
            };
            break :blk_snap info.gdn_snapshot_id;
        } else prefix_cache_mod.NO_SNAPSHOT;

        if (match.tail_tokens > 0 and match.tail_entry_id != prefix_cache_mod.NONE_ID) {
            if (self.num_kv_layers == 0) {
                final_matched += match.tail_tokens;
                effective_snap = match.gdn_snapshot_id;
            } else {
                const tail_c = match.full_block_count;
                const tail_h0 = pc.entryHandle(match.tail_entry_id, 0) catch null;
                if (tail_h0 != null and tail_h0.?.storage == .active_tile and tail_c < self.max_chunks) {
                    if (self.acquireChunkGroup()) |dst_g| {
                        if (self.copyTailGroupGpu(tail_h0.?.pool_slot_id, dst_g, match.tail_tokens)) {
                            slot.chunk_group_ids[tail_c] = dst_g;
                            slot.chunk_is_shared[tail_c] = false;
                            for (0..self.num_kv_layers) |ki| {
                                const pair = self.poolTilePair(dst_g, @intCast(ki));
                                self.slotKvTilesSlice(@intCast(ki), slot_id)[tail_c] = attention.KvTilePair.fromTiles(pair.k, pair.v, .rgba16f);
                            }
                            final_matched += match.tail_tokens;
                            effective_snap = match.gdn_snapshot_id;
                        } else {
                            self.releaseChunkGroup(dst_g);
                        }
                    }
                }
            }
            batch_slot_common.releaseTailPinSafe(pc, &match, self.teardownCounters());
        }

        // Restore GDN recurrent state + conv1d history snapshot on GPU (`ami_gdn_clone_state`).
        if (require_gdn and final_matched > 0) {
            if (effective_snap == prefix_cache_mod.NO_SNAPSHOT or
                !self.saveOrRestoreGdnSnapshotGpu(slot_id, effective_snap, true))
            {
                self.resetSlotState(slot_id);
                slot.in_use = true;
                return .{ .matched_tokens = 0, .prefix_handle = handle };
            }
        }

        // Refresh QSA block key summaries for the matched prefix tokens.
        if (final_matched > 0 and self.num_qsa_layers > 0) {
            if (!self.refreshSlotQsaBlockSummaries(slot_id, 0, final_matched)) {
                self.resetSlotState(slot_id);
                slot.in_use = true;
                return .{ .matched_tokens = 0, .prefix_handle = handle };
            }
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

    fn populatePrefixCache(
        self: *GraphBatchRuntime,
        slot_id: u32,
        is_final_chunk: bool,
        is_boundary_checkpoint: bool,
    ) void {
        var pc = &(self.prefix_cache orelse return);
        const slot = &self.slots[slot_id];
        if (slot.lora_slot != lora.NO_ADAPTER) return;
        const bs = self.kv_chunk_tokens;

        while ((slot.prefix_cached_full_chunks + 1) * bs <= slot.seq_len) {
            const c = slot.prefix_cached_full_chunks;
            if (!slot.chunk_is_shared[c]) {
                var snap_id: u32 = prefix_cache_mod.NO_SNAPSHOT;
                if (self.num_gdn_layers > 0) {
                    // Only exact when `slot.seq_len == (c + 1) * bs` (GDN state matches exact boundary).
                    if (slot.seq_len == (c + 1) * bs) {
                        if (self.acquireGdnSnapshotSlot()) |sid| {
                            if (self.saveOrRestoreGdnSnapshotGpu(slot_id, sid, false)) {
                                snap_id = sid;
                            } else {
                                self.releaseGdnSnapshotSafe(sid);
                            }
                        }
                    }
                    if (snap_id == prefix_cache_mod.NO_SNAPSHOT) {
                        slot.prefix_cached_full_chunks += 1;
                        continue;
                    }
                }

                const gid = slot.chunk_group_ids[c];
                if (self.num_kv_layers > 0) {
                    if (gid == GRAPH_NONE_GROUP) {
                        self.releaseGdnSnapshotSafe(snap_id);
                        break;
                    }
                    for (0..self.num_kv_layers) |ki| {
                        const pair = self.poolTilePair(gid, @intCast(ki));
                        self.scratch_handles[ki] = prefix_cache_mod.KvBlockHandle.activeFromTiles(pair.k, pair.v, gid);
                    }
                } else {
                    self.scratch_handles[0] = .{ .k_tex_id = 0, .v_tex_id = 0, .pool_slot_id = 0, .storage = .active_tile };
                }

                const tok_start: usize = @as(usize, c) * bs;
                const blk_tokens = slot.prompt_tokens[tok_start .. tok_start + bs];
                if (self.disk_prefix_cache != null and pc.freeEntries() == 0 and !pc.hasFullBlock(slot.last_cached_parent_id, blk_tokens)) {
                    batch_slot_common.evictOneForSpill(
                        &self.prefix_cache,
                        self.chunkPool(),
                        null,
                        &self.gdn_snapshot_pool,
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
                        .gdn_snapshot_id = snap_id,
                        .evict_if_full = true,
                        .evicted_handles_out = self.scratch_evicted_handles,
                        .pin_on_insert = true,
                    },
                ) catch {
                    self.releaseGdnSnapshotSafe(snap_id);
                    break;
                };
                if (ins.evicted) |ev| self.reclaimEvicted(ev, self.scratch_evicted_handles);
                if (ins.already_existed) {
                    self.releaseGdnSnapshotSafe(snap_id);
                    if (self.num_kv_layers > 0) {
                        const eh0 = pc.entryHandle(ins.entry_id, 0) catch break;
                        self.releaseChunkGroup(gid);
                        slot.chunk_group_ids[c] = eh0.pool_slot_id;
                        for (0..self.num_kv_layers) |ki| {
                            const hl = pc.entryHandle(ins.entry_id, @intCast(ki)) catch break;
                            self.slotKvTilesSlice(@intCast(ki), slot_id)[c] = hl.toTilePair();
                        }
                    }
                }
                slot.chunk_is_shared[c] = true;
                slot.pinned_full_ids[slot.pinned_full_count] = ins.entry_id;
                slot.pinned_full_count += 1;
                slot.last_cached_parent_id = ins.entry_id;
            }
            slot.prefix_cached_full_chunks += 1;
        }

        // Snapshot partial tail (`1..bs-1`) with optional GDN checkpoint when either
        // the prompt completes OR a ChatML message-boundary checkpoint (`C15`, ADR-0020)
        // lands mid-tile (`insertBoundaryCheckpoint` marks intra-tile checkpoints `evict_first = true`).
        if (is_final_chunk or is_boundary_checkpoint) {
            const tail_len = slot.seq_len % bs;
            const tail_c = slot.seq_len / bs;
            if (tail_len > 0 and tail_c < self.max_chunks and !slot.chunk_is_shared[tail_c]) {
                var snap_id: u32 = prefix_cache_mod.NO_SNAPSHOT;
                if (self.num_gdn_layers > 0) {
                    if (self.acquireGdnSnapshotSlot()) |sid| {
                        if (self.saveOrRestoreGdnSnapshotGpu(slot_id, sid, false)) {
                            snap_id = sid;
                        } else {
                            self.releaseGdnSnapshotSafe(sid);
                            return;
                        }
                    } else return;
                }
                var snap_g: u32 = GRAPH_NONE_GROUP;
                if (self.num_kv_layers > 0) {
                    const src_g = slot.chunk_group_ids[tail_c];
                    if (src_g == GRAPH_NONE_GROUP) {
                        self.releaseGdnSnapshotSafe(snap_id);
                        return;
                    }
                    snap_g = self.acquireChunkGroup() orelse {
                        self.releaseGdnSnapshotSafe(snap_id);
                        return;
                    };
                    if (!self.copyTailGroupGpu(src_g, snap_g, tail_len)) {
                        self.releaseChunkGroup(snap_g);
                        self.releaseGdnSnapshotSafe(snap_id);
                        return;
                    }
                    for (0..self.num_kv_layers) |ki| {
                        const pair = self.poolTilePair(snap_g, @intCast(ki));
                        self.scratch_handles[ki] = prefix_cache_mod.KvBlockHandle.activeFromTiles(pair.k, pair.v, snap_g);
                    }
                } else {
                    self.scratch_handles[0] = .{ .k_tex_id = 0, .v_tex_id = 0, .pool_slot_id = 0, .storage = .active_tile };
                }

                const tok_start: usize = @as(usize, tail_c) * bs;
                const tail_tokens = slot.prompt_tokens[tok_start .. tok_start + tail_len];
                if (self.disk_prefix_cache != null and pc.freeEntries() == 0 and !pc.hasTailBlock(slot.last_cached_parent_id, tail_tokens)) {
                    batch_slot_common.evictOneForSpill(
                        &self.prefix_cache,
                        self.chunkPool(),
                        null,
                        &self.gdn_snapshot_pool,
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
                            .gdn_snapshot_id = snap_id,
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
                            .gdn_snapshot_id = snap_id,
                            .evict_if_full = true,
                            .evicted_handles_out = self.scratch_evicted_handles,
                            .pin_on_insert = false,
                        },
                    );
                if (ins_res) |ins| {
                    if (ins.evicted) |ev| self.reclaimEvicted(ev, self.scratch_evicted_handles);
                    if (ins.already_existed) {
                        self.releaseChunkGroup(snap_g);
                        self.releaseGdnSnapshotSafe(snap_id);
                    }
                } else |_| {
                    self.releaseChunkGroup(snap_g);
                    self.releaseGdnSnapshotSafe(snap_id);
                }
            }
        }
    }

    fn runSlotPrefillWideChunk(
        self: *GraphBatchRuntime,
        slot_id: u32,
        tokens: []const u32,
        base_pos: u32,
        is_final_chunk: bool,
        compute_logits: bool,
    ) GraphStepError!u32 {
        const model = self.model;
        const slot = &self.slots[slot_id];
        const m: u32 = @intCast(tokens.len);
        if (m == 0) return error.InvalidBatchSize;
        if (@as(u64, base_pos) + m > model.max_seq_len) return error.SequenceFull;
        for (tokens) |tid| {
            if (tid >= model.config.vocab_size) return error.TokenOutOfRange;
        }
        const h = model.config.hidden_size;
        const w_stride = model.wide_prefill_max_tokens;
        const kv_len_after: u32 = base_pos + m;

        for (0..m) |i| {
            model.wp_token_ids_host[i] = tokens[i];
            model.wp_pos3d_host[i] = hybrid.Pos3D.text(base_pos + @as(u32, @intCast(i)));
        }
        if (self.num_kv_layers > 0) {
            const c0: u32 = base_pos / self.kv_chunk_tokens;
            const c1: u32 = (base_pos + m - 1) / self.kv_chunk_tokens;
            var ci: u32 = c0;
            while (ci <= c1) : (ci += 1) {
                if (!self.ensureSlotWritableChunk(slot_id, ci)) return error.SequenceFull;
            }
        }

        const last_l: usize = model.layers.len - 1;
        const allow_tail_prune = model.enable_prompt_tail_pruning and !model.compute_all_logits;
        const prune_non_final_last = allow_tail_prune and (!is_final_chunk or !compute_logits);
        const prune_final_last_to_m1 = allow_tail_prune and is_final_chunk and compute_logits and (m > 1);

        var frame = try model.compute.beginFrame(model.timeout_ms);
        errdefer frame.abort();
        model.beginLoraFrame(frame.slot);

        try model.encodeEmbedLookupUnified(&frame, .{
            .weight = model.embed.weight,
            .scale_bias = model.embed.scale_bias,
            .tokens = .{ .token_ids = model.wp_token_ids_bind },
            .out = model.wp_x_bind,
            .m = m,
            .vocab_size = model.config.vocab_size,
            .hidden_size = h,
        }, model.wp_token_ids_host, model.wp_x_host, false);

        if (model.wp_gr_arena) |*gr| {
            try model.hybrid_pipes.encodeGrInitStream0(&frame, .{
                .x0 = model.wp_x_bind,
                .stream = gr.binding(model.scratch_buf),
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = w_stride,
            }, true);
        }

        for (model.layers, 0..) |*layer, l| {
            const is_last_layer = (l == last_l);
            const skip_last_rest = is_last_layer and prune_non_final_last;
            const tail_m1_last = is_last_layer and prune_final_last_to_m1;
            const eff_m: u32 = if (tail_m1_last) 1 else m;

            if (model.wp_gr_arena) |*gr| {
                const grw = layer.gr.?;
                try model.hybrid_pipes.encodeGrComputeGates(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .w_read = grw.read_gate,
                    .w_write = grw.write_gate,
                    .w_decay = grw.decay_gate,
                    .g_read_out = model.wp_gr_g_read_bind,
                    .g_write_out = model.wp_gr_g_write_bind,
                    .decay_out = model.wp_gr_decay_bind,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                    .weight_dtype = grw.dtype,
                }, true);
                try model.hybrid_pipes.encodeGrReadGate(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .g_read = model.wp_gr_g_read_bind,
                    .x_in = model.wp_x_bind,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                }, true);
            }

            try model.attn_pipes.encodeRmsNorm(&frame, .{
                .x = model.wp_x_bind,
                .w = layer.input_layernorm.binding,
                .y = model.wp_x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
                .unit_offset = model.config.rmsnorm_unit_offset,
            }, true);

            const last_x_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            const last_x_norm_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.wp_x_norm_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            const eff_x_bind: metal.BufferBinding = if (tail_m1_last) last_x_bind else model.wp_x_bind;

            switch (layer.attn) {
                .gdn => |g| {
                    const qk_dim = model.config.gdnQkDim();
                    const v_dim = model.config.gdnVDim();
                    const need_q = (!skip_last_rest) or (g.conv1d_w != null);
                    const q_eff_bind = if (g.conv1d_w != null) model.wp_q_conv_bind else model.wp_q_bind;
                    const k_eff_bind = if (g.conv1d_w != null) model.wp_k_conv_bind else model.wp_k_bind;
                    const v_eff_bind = if (g.conv1d_w != null) model.wp_v_conv_bind else model.wp_v_bind;

                    if (need_q) {
                        try model.encodeLinearGemmWithTile(&frame, g.q_proj, model.wp_x_norm_bind, model.wp_q_bind, m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, g.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, false);
                    } else {
                        try model.encodeLinearGemmWithTile(&frame, g.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                    }
                    try model.encodeLinearGemmWithTile(&frame, g.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                    try model.hybrid_pipes.encodeGdnComputeGates(&frame, .{
                        .x = model.wp_x_norm_bind,
                        .w_a = g.a_proj,
                        .w_b = g.b_proj,
                        .a_log = g.a_log,
                        .dt_bias = g.dt_bias,
                        .g_out = model.wp_gdn_g_bind,
                        .beta_out = model.wp_gdn_beta_bind,
                        .m = m,
                        .hidden_dim = h,
                        .num_v_heads = model.config.linear_num_value_heads,
                        .weight_dtype = g.ab_dtype,
                    }, false);
                    if (!skip_last_rest) {
                        if (tail_m1_last) {
                            const last_z: metal.BufferBinding = .{
                                .buffer = model.scratch_buf,
                                .offset = model.wp_gdn_z_bind.offset + @as(u64, m - 1) * v_dim * @sizeOf(f16),
                            };
                            try model.encodeLinearGemv(&frame, g.g_proj, last_x_norm_bind, last_z, false);
                            if (model.hasActiveLora()) {
                                _ = try model.encodeLoraSingle(&frame, l, .gate_attn, last_x_norm_bind, last_z, 1, g.g_proj.k, g.g_proj.n, true);
                            }
                        } else {
                            try model.encodeLinearGemmWithTile(&frame, g.g_proj, model.wp_x_norm_bind, model.wp_gdn_z_bind, m, true, false);
                            if (model.hasActiveLora()) {
                                _ = try model.encodeLoraSingle(&frame, l, .gate_attn, model.wp_x_norm_bind, model.wp_gdn_z_bind, m, g.g_proj.k, g.g_proj.n, true);
                            }
                        }
                    }
                    if (model.hasActiveLora()) {
                        if (need_q) {
                            _ = try model.encodeLoraSingle(&frame, l, .q_proj, model.wp_x_norm_bind, model.wp_q_bind, m, g.q_proj.k, g.q_proj.n, true);
                        }
                        _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, g.k_proj.k, g.k_proj.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, g.v_proj.k, g.v_proj.n, true);
                    }

                    if (g.conv1d_w) |cw| {
                        const conv_bind = self.gdnSlotConvBinding(g.gdn_idx, slot_id);
                        try model.hybrid_pipes.encodeGdnConv1dSilu(&frame, .{
                            .q_in = model.wp_q_bind,
                            .k_in = model.wp_k_bind,
                            .v_in = model.wp_v_bind,
                            .conv_w = cw,
                            .conv_state_in = conv_bind,
                            .conv_state_out = conv_bind,
                            .q_out = q_eff_bind,
                            .k_out = k_eff_bind,
                            .v_out = v_eff_bind,
                            .m = m,
                            .gdn_qk = qk_dim,
                            .gdn_v = v_dim,
                            .conv_k = g.conv_k,
                            .is_tree = false,
                            .write_state = true,
                        }, true);
                    }

                    const slot_s = self.gdnSlotStateBinding(g.gdn_idx, slot_id);
                    try model.hybrid_pipes.encodeGdnPrefill(&frame, .{
                        .q = q_eff_bind,
                        .k = k_eff_bind,
                        .v = v_eff_bind,
                        .g = model.wp_gdn_g_bind,
                        .beta = model.wp_gdn_beta_bind,
                        .z = model.wp_gdn_z_bind,
                        .norm_w = if (g.out_norm) |n| n.binding else null,
                        .norm_dtype = if (g.out_norm) |n| n.dtype else .f16,
                        .state_in = slot_s,
                        .state_out = slot_s,
                        .out = model.wp_attn_out_bind,
                        .seq_len = m,
                        .num_k_heads = model.config.linear_num_key_heads,
                        .num_v_heads = model.config.linear_num_value_heads,
                        .head_k_dim = model.config.linear_key_head_dim,
                        .head_v_dim = model.config.linear_value_head_dim,
                        .rms_eps = model.config.rms_norm_eps,
                        .write_state_only = skip_last_rest,
                        .out_start_token = if (tail_m1_last) m - 1 else 0,
                    }, true);
                    if (skip_last_rest) break;
                    try model.encodeLinearGemmWithTile(&frame, g.o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, eff_m, true, true);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, eff_m, g.o_proj.k, g.o_proj.n, true);
                    }
                },
                .qsa => |*qsa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const kv_d = model.config.kvDim();
                    const slot_kv_bind = self.slotKvTilesBinding(kv_idx, slot_id);
                    const bk_bind = self.qsaSlotBlockKeysBinding(qsa.qsa_idx, slot_id);
                    const mrope_rot: u32 = (model.config.mrope_section.section[0] + model.config.mrope_section.section[1] + model.config.mrope_section.section[2]) * 2;
                    const eff_rot_dim: u32 = if (mrope_rot > 0 and mrope_rot <= model.config.head_dim) mrope_rot else model.config.head_dim;
                    const blk_tok = model.config.qsa_block_size;

                    if (skip_last_rest) {
                        try model.encodeLinearGemmWithTile(&frame, qsa.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, qsa.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                        }
                        try model.hybrid_pipes.encodeQsaPrefillRope(&frame, .{
                            .q = model.wp_q_bind,
                            .k = model.wp_k_bind,
                            .v = model.wp_v_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .positions_3d = model.wp_pos3d_bind,
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = m,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = model.config.mrope_section,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .kv_only = true,
                            .write_to_tiles = true,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = model.config.rope_theta,
                        }, true);
                        const start_blk = base_pos / blk_tok;
                        const tot_blk = (kv_len_after + blk_tok - 1) / blk_tok;
                        try model.hybrid_pipes.encodeQsaUpdateBlockSummary(&frame, .{
                            .kv_tiles = slot_kv_bind,
                            .block_keys = bk_bind,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .kv_len = kv_len_after,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .block_tokens = blk_tok,
                            .start_block = start_blk,
                            .num_blocks = if (tot_blk > start_blk) tot_blk - start_blk else 1,
                        }, true);
                        break;
                    }

                    if (tail_m1_last) {
                        try model.encodeLinearGemmWithTile(&frame, qsa.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, qsa.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                        try model.encodeLinearGemv(&frame, qsa.q_proj, last_x_norm_bind, model.wp_q_bind, false);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .q_proj, last_x_norm_bind, model.wp_q_bind, 1, qsa.q_proj.k, qsa.q_proj.n, true);
                        }
                        try model.hybrid_pipes.encodeQsaPrefillRope(&frame, .{
                            .q = model.wp_q_bind,
                            .k = model.wp_k_bind,
                            .v = model.wp_v_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .positions_3d = model.wp_pos3d_bind,
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = m - 1,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = model.config.mrope_section,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .kv_only = true,
                            .write_to_tiles = true,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = model.config.rope_theta,
                        }, true);
                        try model.hybrid_pipes.encodeQsaPrefillRope(&frame, .{
                            .q = model.wp_q_bind,
                            .k = .{ .buffer = model.scratch_buf, .offset = model.wp_k_bind.offset + @as(u64, m - 1) * kv_d * @sizeOf(f16) },
                            .v = .{ .buffer = model.scratch_buf, .offset = model.wp_v_bind.offset + @as(u64, m - 1) * kv_d * @sizeOf(f16) },
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .positions_3d = .{ .buffer = model.scratch_buf, .offset = model.wp_pos3d_bind.offset + @as(u64, m - 1) * @sizeOf(hybrid.Pos3D) },
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = 1,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos + m - 1,
                            .mrope = model.config.mrope_section,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .kv_only = false,
                            .write_to_tiles = true,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = model.config.rope_theta,
                        }, false);
                    } else {
                        try model.encodeLinearGemmWithTile(&frame, qsa.q_proj, model.wp_x_norm_bind, model.wp_q_bind, m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, qsa.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, false);
                        try model.encodeLinearGemmWithTile(&frame, qsa.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .q_proj, model.wp_x_norm_bind, model.wp_q_bind, m, qsa.q_proj.k, qsa.q_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                        }
                        try model.hybrid_pipes.encodeQsaPrefillRope(&frame, .{
                            .q = model.wp_q_bind,
                            .k = model.wp_k_bind,
                            .v = model.wp_v_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .positions_3d = model.wp_pos3d_bind,
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = m,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = model.config.mrope_section,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .kv_only = false,
                            .write_to_tiles = true,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = model.config.rope_theta,
                        }, true);
                    }

                    const start_blk = base_pos / blk_tok;
                    const tot_blk = (kv_len_after + blk_tok - 1) / blk_tok;
                    try model.hybrid_pipes.encodeQsaUpdateBlockSummary(&frame, .{
                        .kv_tiles = slot_kv_bind,
                        .block_keys = bk_bind,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .kv_len = kv_len_after,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .block_tokens = blk_tok,
                        .start_block = start_blk,
                        .num_blocks = if (tot_blk > start_blk) tot_blk - start_blk else 1,
                    }, true);
                    try model.hybrid_pipes.encodeQsaAttention(&frame, .{
                        .q = model.wp_q_bind,
                        .kv_tiles = slot_kv_bind,
                        .block_keys = bk_bind,
                        .index_buf = &(qsa.wp_index_buf.?),
                        .index_metal_buf = model.scratch_buf,
                        .out = model.wp_attn_out_bind,
                        .num_nodes = eff_m,
                        .num_q_heads = model.config.num_attention_heads,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .kv_len = kv_len_after,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .block_tokens = blk_tok,
                        .top_k_blocks = model.config.qsa_top_k_blocks,
                        .reuse_block_indices = false,
                        .causal_q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                    }, true);
                    try model.encodeLinearGemmWithTile(&frame, qsa.o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, eff_m, true, true);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, eff_m, qsa.o_proj.k, qsa.o_proj.n, true);
                    }
                },
                .gqa => |gqa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const kv_d = model.config.kvDim();
                    const v_d = model.config.globalVDim();
                    const slot_kv_bind = self.slotKvTilesBinding(kv_idx, slot_id);
                    const use_g26 = model.config.usesG26GlobalGqa() or gqa.sink_bias != null or
                        gqa.k_head_dim != gqa.v_head_dim or gqa.rotary_dim != gqa.k_head_dim or gqa.k_head_dim > 128;
                    const eff_mrope = hybrid.MropeSection.text1d(gqa.rotary_dim);
                    if (skip_last_rest) {
                        try model.encodeLinearGemmWithTile(&frame, gqa.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, gqa.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
                        }
                        if (use_g26) {
                            try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                                .q = model.wp_q_bind,
                                .k = model.wp_k_bind,
                                .v = model.wp_v_bind,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .norm_dtype = gqa.qk_norm_dtype,
                                .kv_tiles = slot_kv_bind,
                                .num_tokens = m,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .rotary_dim = gqa.rotary_dim,
                                .start_pos = base_pos,
                                .mrope = eff_mrope,
                                .yarn = model.config.yarn,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = true,
                                .write_to_tiles = true,
                                .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .v_scale = model.config.attention_value_scale,
                            }, true);
                        } else {
                            try model.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                                .q = model.wp_q_bind,
                                .k = model.wp_k_bind,
                                .v = model.wp_v_bind,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .kv_tiles = slot_kv_bind,
                                .num_tokens = m,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .head_dim = model.config.head_dim,
                                .start_pos = base_pos,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = true,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .norm_dtype = gqa.qk_norm_dtype,
                            }, true);
                        }
                        break;
                    }
                    if (tail_m1_last) {
                        try model.encodeLinearGemmWithTile(&frame, gqa.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, gqa.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                        try model.encodeLinearGemv(&frame, gqa.q_proj, last_x_norm_bind, model.wp_q_bind, false);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .q_proj, last_x_norm_bind, model.wp_q_bind, 1, gqa.q_proj.k, gqa.q_proj.n, true);
                        }
                        const last_k = metal.BufferBinding{ .buffer = model.scratch_buf, .offset = model.wp_k_bind.offset + @as(u64, m - 1) * kv_d * @sizeOf(f16) };
                        const last_v = metal.BufferBinding{ .buffer = model.scratch_buf, .offset = model.wp_v_bind.offset + @as(u64, m - 1) * v_d * @sizeOf(f16) };
                        if (use_g26) {
                            try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                                .q = model.wp_q_bind,
                                .k = model.wp_k_bind,
                                .v = model.wp_v_bind,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .norm_dtype = gqa.qk_norm_dtype,
                                .kv_tiles = slot_kv_bind,
                                .num_tokens = m - 1,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .rotary_dim = gqa.rotary_dim,
                                .start_pos = base_pos,
                                .mrope = eff_mrope,
                                .yarn = model.config.yarn,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = true,
                                .write_to_tiles = true,
                                .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .v_scale = model.config.attention_value_scale,
                            }, true);
                            try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                                .q = model.wp_q_bind,
                                .k = last_k,
                                .v = last_v,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .norm_dtype = gqa.qk_norm_dtype,
                                .kv_tiles = slot_kv_bind,
                                .num_tokens = 1,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .rotary_dim = gqa.rotary_dim,
                                .start_pos = base_pos + m - 1,
                                .mrope = eff_mrope,
                                .yarn = model.config.yarn,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = false,
                                .write_to_tiles = true,
                                .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .v_scale = model.config.attention_value_scale,
                            }, false);
                        } else {
                            try model.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                                .q = model.wp_q_bind,
                                .k = model.wp_k_bind,
                                .v = model.wp_v_bind,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .kv_tiles = slot_kv_bind,
                                .num_tokens = m - 1,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .head_dim = model.config.head_dim,
                                .start_pos = base_pos,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = true,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .norm_dtype = gqa.qk_norm_dtype,
                            }, true);
                            try model.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                                .q = model.wp_q_bind,
                                .k = last_k,
                                .v = last_v,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .kv_tiles = slot_kv_bind,
                                .num_tokens = 1,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .head_dim = model.config.head_dim,
                                .start_pos = base_pos + m - 1,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = false,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .norm_dtype = gqa.qk_norm_dtype,
                            }, false);
                        }
                    } else {
                        try model.encodeQkvProj(&frame, gqa.q_proj, gqa.k_proj, gqa.v_proj, model.wp_x_norm_bind, model.wp_q_bind, model.wp_k_bind, model.wp_v_bind, m, .gemm_wide, true);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .q_proj, model.wp_x_norm_bind, model.wp_q_bind, m, gqa.q_proj.k, gqa.q_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
                        }
                        if (use_g26) {
                            try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                                .q = model.wp_q_bind,
                                .k = model.wp_k_bind,
                                .v = model.wp_v_bind,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .norm_dtype = gqa.qk_norm_dtype,
                                .kv_tiles = slot_kv_bind,
                                .num_tokens = m,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .rotary_dim = gqa.rotary_dim,
                                .start_pos = base_pos,
                                .mrope = eff_mrope,
                                .yarn = model.config.yarn,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = false,
                                .write_to_tiles = true,
                                .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .v_scale = model.config.attention_value_scale,
                            }, true);
                        } else {
                            try model.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                                .q = model.wp_q_bind,
                                .k = model.wp_k_bind,
                                .v = model.wp_v_bind,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .kv_tiles = slot_kv_bind,
                                .num_tokens = m,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .head_dim = model.config.head_dim,
                                .start_pos = base_pos,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = false,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .norm_dtype = gqa.qk_norm_dtype,
                            }, true);
                        }
                    }
                    if (use_g26) {
                        try model.attn_pipes.encodeG26GqaPrefill(&frame, .{
                            .q = model.wp_q_bind,
                            .kv_tiles = slot_kv_bind,
                            .sink_bias = gqa.sink_bias,
                            .sink_dtype = @backingInt(gqa.sink_bias_dtype),
                            .out = model.wp_attn_out_bind,
                            .num_q = eff_m,
                            .q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                            .kv_len = kv_len_after,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .k_head_dim = gqa.k_head_dim,
                            .v_head_dim = gqa.v_head_dim,
                            .chunk_tokens = self.kv_chunk_tokens,
                        }, true);
                    } else {
                        try model.attn_pipes.encodeGqaCausalPrefillFlashAttn(&frame, .{
                            .q = model.wp_q_bind,
                            .kv_tiles = slot_kv_bind,
                            .out = model.wp_attn_out_bind,
                            .num_q = eff_m,
                            .q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                            .kv_len = kv_len_after,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .chunk_tokens = self.kv_chunk_tokens,
                        }, true);
                    }
                    if (gqa.q_gate_proj) |qgp| {
                        const q_src = if (tail_m1_last) last_x_norm_bind else model.wp_x_norm_bind;
                        try model.encodeLinearGemmWithTile(&frame, qgp, q_src, model.wp_gdn_z_bind, eff_m, true, true);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .gate_attn, q_src, model.wp_gdn_z_bind, eff_m, qgp.k, qgp.n, true);
                        }
                        try model.attn_pipes.encodeMulSigmoidF16(&frame, .{
                            .out = model.wp_attn_out_bind,
                            .gate = model.wp_gdn_z_bind,
                            .count = eff_m * model.config.globalAttnOutDim(),
                        }, true);
                    }
                    try model.encodeLinearGemmWithTile(&frame, gqa.o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, eff_m, true, true);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, eff_m, gqa.o_proj.k, gqa.o_proj.n, true);
                    }
                },
                .swa => |swa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const slot_kv_bind = self.slotKvTilesBinding(kv_idx, slot_id);
                    const eff_mrope = hybrid.MropeSection.text1d(swa.rotary_dim);
                    const swa_k_d = swa.num_kv_heads * swa.k_head_dim;
                    const swa_v_d = swa.num_kv_heads * swa.v_head_dim;
                    if (skip_last_rest) {
                        try model.encodeLinearGemmWithTile(&frame, swa.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, swa.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
                        }
                        try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                            .q = model.wp_q_bind,
                            .k = model.wp_k_bind,
                            .v = model.wp_v_bind,
                            .q_norm = swa.q_norm,
                            .k_norm = swa.k_norm,
                            .norm_dtype = swa.qk_norm_dtype,
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = m,
                            .num_q_heads = swa.num_q_heads,
                            .num_kv_heads = swa.num_kv_heads,
                            .k_head_dim = swa.k_head_dim,
                            .v_head_dim = swa.v_head_dim,
                            .rotary_dim = swa.rotary_dim,
                            .start_pos = base_pos,
                            .mrope = eff_mrope,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .ring_capacity = 0,
                            .kv_only = true,
                            .write_to_tiles = true,
                            .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = swa.rope_theta,
                            .v_scale = model.config.attention_value_scale,
                        }, true);
                        break;
                    }
                    if (tail_m1_last) {
                        try model.encodeLinearGemmWithTile(&frame, swa.k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, swa.v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, true, false);
                        try model.encodeLinearGemv(&frame, swa.q_proj, last_x_norm_bind, model.wp_q_bind, false);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .q_proj, last_x_norm_bind, model.wp_q_bind, 1, swa.q_proj.k, swa.q_proj.n, true);
                        }
                        try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                            .q = model.wp_q_bind,
                            .k = model.wp_k_bind,
                            .v = model.wp_v_bind,
                            .q_norm = swa.q_norm,
                            .k_norm = swa.k_norm,
                            .norm_dtype = swa.qk_norm_dtype,
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = m - 1,
                            .num_q_heads = swa.num_q_heads,
                            .num_kv_heads = swa.num_kv_heads,
                            .k_head_dim = swa.k_head_dim,
                            .v_head_dim = swa.v_head_dim,
                            .rotary_dim = swa.rotary_dim,
                            .start_pos = base_pos,
                            .mrope = eff_mrope,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .ring_capacity = 0,
                            .kv_only = true,
                            .write_to_tiles = true,
                            .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = swa.rope_theta,
                            .v_scale = model.config.attention_value_scale,
                        }, true);
                        try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                            .q = model.wp_q_bind,
                            .k = .{ .buffer = model.scratch_buf, .offset = model.wp_k_bind.offset + @as(u64, m - 1) * swa_k_d * @sizeOf(f16) },
                            .v = .{ .buffer = model.scratch_buf, .offset = model.wp_v_bind.offset + @as(u64, m - 1) * swa_v_d * @sizeOf(f16) },
                            .q_norm = swa.q_norm,
                            .k_norm = swa.k_norm,
                            .norm_dtype = swa.qk_norm_dtype,
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = 1,
                            .num_q_heads = swa.num_q_heads,
                            .num_kv_heads = swa.num_kv_heads,
                            .k_head_dim = swa.k_head_dim,
                            .v_head_dim = swa.v_head_dim,
                            .rotary_dim = swa.rotary_dim,
                            .start_pos = base_pos + m - 1,
                            .mrope = eff_mrope,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .ring_capacity = 0,
                            .kv_only = false,
                            .write_to_tiles = true,
                            .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = swa.rope_theta,
                            .v_scale = model.config.attention_value_scale,
                        }, false);
                    } else {
                        try model.encodeQkvProj(&frame, swa.q_proj, swa.k_proj, swa.v_proj, model.wp_x_norm_bind, model.wp_q_bind, model.wp_k_bind, model.wp_v_bind, m, .gemm_wide, true);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .q_proj, model.wp_x_norm_bind, model.wp_q_bind, m, swa.q_proj.k, swa.q_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.wp_x_norm_bind, model.wp_k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.wp_x_norm_bind, model.wp_v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
                        }
                        try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                            .q = model.wp_q_bind,
                            .k = model.wp_k_bind,
                            .v = model.wp_v_bind,
                            .q_norm = swa.q_norm,
                            .k_norm = swa.k_norm,
                            .norm_dtype = swa.qk_norm_dtype,
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = m,
                            .num_q_heads = swa.num_q_heads,
                            .num_kv_heads = swa.num_kv_heads,
                            .k_head_dim = swa.k_head_dim,
                            .v_head_dim = swa.v_head_dim,
                            .rotary_dim = swa.rotary_dim,
                            .start_pos = base_pos,
                            .mrope = eff_mrope,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .ring_capacity = 0,
                            .kv_only = false,
                            .write_to_tiles = true,
                            .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = swa.rope_theta,
                            .v_scale = model.config.attention_value_scale,
                        }, true);
                    }
                    try model.hybrid_pipes.encodeG26SwaAttn(&frame, .{
                        .q = model.wp_q_bind,
                        .kv_tiles = slot_kv_bind,
                        .k_extra = model.wp_k_bind,
                        .v_extra = model.wp_v_bind,
                        .sink_bias = swa.sink_bias,
                        .sink_dtype = swa.sink_bias_dtype,
                        .out = model.wp_attn_out_bind,
                        .num_q = eff_m,
                        .q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                        .chunk_start_pos = kv_len_after,
                        .kv_len = kv_len_after,
                        .num_q_heads = swa.num_q_heads,
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .window_size = swa.kv_ring.window_size,
                        .ring_capacity = 0,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .is_prefill = true,
                    }, true);
                    try model.encodeLinearGemmWithTile(&frame, swa.o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, eff_m, true, true);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .o_proj, model.wp_attn_out_bind, model.wp_proj_out_bind, eff_m, swa.o_proj.k, swa.o_proj.n, true);
                    }
                },
                .mla_csa2, .kda, .mla_dsa, .ds_v41_mla => {},
            }

            if (model.wp_gr_arena) |*gr| {
                const stream_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = model.scratch_buf, .offset = gr.base_offset + @as(u64, m - 1) * h * @sizeOf(f16) }
                else
                    gr.binding(model.scratch_buf);
                const decay_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = model.scratch_buf, .offset = model.wp_gr_decay_bind.offset + @as(u64, m - 1) * 4 * 4 }
                else
                    model.wp_gr_decay_bind;
                const gwrite_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = model.scratch_buf, .offset = model.wp_gr_g_write_bind.offset + @as(u64, m - 1) * 4 * 4 }
                else
                    model.wp_gr_g_write_bind;
                const gread_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = model.scratch_buf, .offset = model.wp_gr_g_read_bind.offset + @as(u64, m - 1) * 4 * 4 }
                else
                    model.wp_gr_g_read_bind;
                try model.hybrid_pipes.encodeGrWriteGate(&frame, .{
                    .stream = stream_eff,
                    .y_delta = model.wp_proj_out_bind,
                    .decay = decay_eff,
                    .g_write = gwrite_eff,
                    .m = eff_m,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                }, true);
                try model.hybrid_pipes.encodeGrReadGate(&frame, .{
                    .stream = stream_eff,
                    .g_read = gread_eff,
                    .x_in = eff_x_bind,
                    .m = eff_m,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                }, true);
                try model.attn_pipes.encodeRmsNorm(&frame, .{
                    .x = eff_x_bind,
                    .w = layer.post_attention_layernorm.binding,
                    .y = model.wp_x_norm_bind,
                    .num_rows = eff_m,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = layer.post_attention_layernorm.dtype,
                    .unit_offset = model.config.rmsnorm_unit_offset,
                }, true);
            } else {
                try model.encodeResidualThenRmsNorm(&frame, eff_x_bind, model.wp_proj_out_bind, layer.post_attention_layernorm, model.wp_x_norm_bind, eff_m, true);
            }

            switch (model.config.layerFfnKind(l)) {
                .dense_swiglu => {
                    const gu_lora_mask = lora.TargetProjection.gate_proj.bit() | lora.TargetProjection.up_proj.bit();
                    if (model.hasActiveLoraMask(l, gu_lora_mask)) {
                        try model.encodeLinearGemmWithTile(&frame, layer.dense_gate, model.wp_x_norm_bind, model.wp_dense_gate_bind, eff_m, true, true);
                        try model.encodeLinearGemmWithTile(&frame, layer.dense_up, model.wp_x_norm_bind, model.wp_dense_up_bind, eff_m, true, false);
                        _ = try model.encodeLoraSingle(&frame, l, .gate_proj, model.wp_x_norm_bind, model.wp_dense_gate_bind, eff_m, layer.dense_gate.k, layer.dense_gate.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .up_proj, model.wp_x_norm_bind, model.wp_dense_up_bind, eff_m, layer.dense_up.k, layer.dense_up.n, true);
                        try model.moe_pipes.encodeSiluMul(&frame, .{
                            .gate = model.wp_dense_gate_bind,
                            .up = model.wp_dense_up_bind,
                            .out = model.wp_dense_act_bind,
                            .count = eff_m * model.config.intermediate_size,
                            .swiglu_limit = model.config.layerExpertSwigluLimit(l),
                        }, true);
                    } else {
                        try model.encodeDenseGateUpAct(
                            &frame,
                            layer.dense_gate,
                            layer.dense_up,
                            model.wp_x_norm_bind,
                            model.wp_dense_gate_bind,
                            model.wp_dense_up_bind,
                            model.wp_dense_act_bind,
                            eff_m,
                            .gemm_wide,
                            model.config.layerExpertSwigluLimit(l),
                            true,
                        );
                    }
                    if (model.wp_gr_arena) |*gr| {
                        try model.encodeLinearGemmWithTile(&frame, layer.dense_down, model.wp_dense_act_bind, model.wp_proj_out_bind, eff_m, true, true);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .down_proj, model.wp_dense_act_bind, model.wp_proj_out_bind, eff_m, layer.dense_down.k, layer.dense_down.n, true);
                        }
                        const stream_eff: metal.BufferBinding = if (tail_m1_last)
                            .{ .buffer = model.scratch_buf, .offset = gr.base_offset + @as(u64, m - 1) * h * @sizeOf(f16) }
                        else
                            gr.binding(model.scratch_buf);
                        const decay_eff: metal.BufferBinding = if (tail_m1_last)
                            .{ .buffer = model.scratch_buf, .offset = model.wp_gr_decay_bind.offset + @as(u64, m - 1) * 4 * 4 }
                        else
                            model.wp_gr_decay_bind;
                        const gwrite_eff: metal.BufferBinding = if (tail_m1_last)
                            .{ .buffer = model.scratch_buf, .offset = model.wp_gr_g_write_bind.offset + @as(u64, m - 1) * 4 * 4 }
                        else
                            model.wp_gr_g_write_bind;
                        try model.hybrid_pipes.encodeGrWriteGate(&frame, .{
                            .stream = stream_eff,
                            .y_delta = model.wp_proj_out_bind,
                            .decay = decay_eff,
                            .g_write = gwrite_eff,
                            .m = eff_m,
                            .hidden_dim = h,
                            .branch_token_stride = w_stride,
                        }, true);
                    } else if (model.enable_g18_fusion and (eff_m == 1 or eff_m >= 64) and !model.hasActiveLoraFor(l, .down_proj)) {
                        try model.encodeLinearGemmWithTileResidual(&frame, layer.dense_down, model.wp_dense_act_bind, eff_x_bind, eff_x_bind, eff_m, true, true);
                    } else {
                        try model.encodeLinearGemmWithTile(&frame, layer.dense_down, model.wp_dense_act_bind, model.wp_proj_out_bind, eff_m, true, true);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .down_proj, model.wp_dense_act_bind, model.wp_proj_out_bind, eff_m, layer.dense_down.k, layer.dense_down.n, true);
                        }
                        try model.moe_pipes.encodeResidualAdd(&frame, .{
                            .x = eff_x_bind,
                            .delta = model.wp_proj_out_bind,
                            .count = eff_m * h,
                        }, true);
                    }
                },
                .moe_swiglu => {
                    const ws_ptr = &(model.wp_moe_ws.?);
                    const router_src: moe.RouterSource = if (layer.router_quant_dtype) |rqd| .{
                        .quant_weights = .{
                            .qweight = layer.router_binding,
                            .scale_bias = layer.router_scale_bias.?,
                            .bits = switch (rqd) {
                                .q2_affine => .q2,
                                .q3_affine => .q3,
                                .q4_affine => .q4,
                                else => return error.InvalidBatchSize,
                            },
                        },
                    } else .{
                        .weights = .{
                            .binding = layer.router_binding,
                            .dtype = layer.router_dtype,
                        },
                    };
                    const residual_bind: ?metal.BufferBinding = if (model.wp_gr_arena != null) null else eff_x_bind;
                    const out_bind: metal.BufferBinding = if (model.wp_gr_arena != null) model.wp_proj_out_bind else eff_x_bind;
                    const moe_args: moe.MoELayerArgs = .{
                        .x = model.wp_x_norm_bind,
                        .router = router_src,
                        .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                        .expert_table = layer.expert_table,
                        .workspace = ws_ptr,
                        .workspace_buf = model.scratch_buf,
                        .residual = residual_bind,
                        .out = out_bind,
                        .m = eff_m,
                        .num_experts = model.config.num_experts,
                        .top_k = model.config.num_experts_per_tok,
                        .hidden_size = h,
                        .intermediate_size = model.config.moe_intermediate_size,
                        .norm_topk_prob = model.config.norm_topk_prob,
                        .shared_expert = layer.shared_expert,
                        .shared_weights_base = if (layer.shared_expert_buf) |sb| .{ .buffer = sb, .offset = 0 } else null,
                        .shared_expert_dtype = layer.shared_expert_dtype,
                        .shared_intermediate_size = model.config.shared_expert_intermediate_size,
                        .shared_gate_weight = layer.shared_gate_weight,
                        .shared_gate_dtype = layer.shared_gate_dtype,
                    };
                    try model.encodeMoELayerDispatch(&frame, layer, moe_args, true);
                    if (model.wp_gr_arena) |*gr| {
                        const stream_eff: metal.BufferBinding = if (tail_m1_last)
                            .{ .buffer = model.scratch_buf, .offset = gr.base_offset + @as(u64, m - 1) * h * @sizeOf(f16) }
                        else
                            gr.binding(model.scratch_buf);
                        const decay_eff: metal.BufferBinding = if (tail_m1_last)
                            .{ .buffer = model.scratch_buf, .offset = model.wp_gr_decay_bind.offset + @as(u64, m - 1) * 4 * 4 }
                        else
                            model.wp_gr_decay_bind;
                        const gwrite_eff: metal.BufferBinding = if (tail_m1_last)
                            .{ .buffer = model.scratch_buf, .offset = model.wp_gr_g_write_bind.offset + @as(u64, m - 1) * 4 * 4 }
                        else
                            model.wp_gr_g_write_bind;
                        try model.hybrid_pipes.encodeGrWriteGate(&frame, .{
                            .stream = stream_eff,
                            .y_delta = model.wp_proj_out_bind,
                            .decay = decay_eff,
                            .g_write = gwrite_eff,
                            .m = eff_m,
                            .hidden_dim = h,
                            .branch_token_stride = w_stride,
                        }, true);
                    }
                },
            }
        }

        if (compute_logits) {
            const last_x_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            if (model.wp_gr_arena) |*gr| {
                const stream_last: metal.BufferBinding = .{
                    .buffer = model.scratch_buf,
                    .offset = gr.base_offset + @as(u64, m - 1) * h * @sizeOf(f16),
                };
                try model.hybrid_pipes.encodeGrCollapse(&frame, .{
                    .stream = stream_last,
                    .out = last_x_bind,
                    .mode = .mean,
                    .m = 1,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                }, true);
            }
            try model.attn_pipes.encodeRmsNorm(&frame, .{
                .x = last_x_bind,
                .w = model.final_norm.binding,
                .y = model.wp_x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = model.final_norm.dtype,
                .unit_offset = model.config.rmsnorm_unit_offset,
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

    fn runSlotPrefillSubChunk(
        self: *GraphBatchRuntime,
        slot_id: u32,
        tokens: []const u32,
        base_pos: u32,
        compute_logits: bool,
    ) GraphStepError!u32 {
        const model = self.model;
        const slot = &self.slots[slot_id];
        const m: u32 = @intCast(tokens.len);
        if (m == 0) return error.InvalidBatchSize;
        if (@as(u64, base_pos) + m > model.max_seq_len) return error.SequenceFull;
        for (tokens) |tid| {
            if (tid >= model.config.vocab_size) return error.TokenOutOfRange;
        }
        const h = model.config.hidden_size;

        var acc_nodes: [hybrid.MAX_TREE_NODES]u16 = undefined;
        for (0..m) |i| {
            const p = base_pos + @as(u32, @intCast(i));
            model.token_ids_host[i] = tokens[i];
            model.positions_host[i] = p;
            model.pos3d_host[i] = hybrid.Pos3D.text(p);
            model.ancestor_masks_host[i] = if (i == 63) std.math.maxInt(u64) else ((@as(u64, 1) << @intCast(i + 1)) - 1);
            acc_nodes[i] = @intCast(i);
        }

        if (self.num_kv_layers > 0) {
            const c0: u32 = base_pos / self.kv_chunk_tokens;
            const c1: u32 = (base_pos + m - 1) / self.kv_chunk_tokens;
            var ci: u32 = c0;
            while (ci <= c1) : (ci += 1) {
                if (!self.ensureSlotWritableChunk(slot_id, ci)) return error.SequenceFull;
            }
        }

        var frame = try model.compute.beginFrame(model.timeout_ms);
        errdefer frame.abort();
        model.beginLoraFrame(frame.slot);

        try model.encodeEmbedLookupUnified(&frame, .{
            .weight = model.embed.weight,
            .scale_bias = model.embed.scale_bias,
            .tokens = .{ .token_ids = model.token_ids_bind },
            .out = model.x_bind,
            .m = m,
            .vocab_size = model.config.vocab_size,
            .hidden_size = h,
        }, model.token_ids_host, model.x_host, false);

        if (model.gr_arena) |*gr| {
            try model.hybrid_pipes.encodeGrInitStream0(&frame, .{
                .x0 = model.x_bind,
                .stream = gr.binding(model.scratch_buf),
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = model.max_tree_nodes,
            }, true);
        }

        const ls = model.config.axes.loop_schedule;
        const R: u32 = if (ls.isRecurrent())
            @min(model.configured_max_loops, model.loop_cd.effectiveMaxLoops(model.effective_max_loops))
        else
            1;
        const n_layers_u32: u32 = @intCast(model.layers.len);
        const core_start: u32 = if (R > 1) @min(ls.start_layer, n_layers_u32) else 0;
        const core_end: u32 = if (R > 1)
            @min(@max(if (ls.end_layer > ls.start_layer) ls.end_layer else n_layers_u32, core_start), n_layers_u32)
        else
            n_layers_u32;
        const prefill_lcd_mask = self.computeBatchLoopCdRowMask(1, R, compute_logits);
        const run_loop_cd = (prefill_lcd_mask != 0);

        for (0..core_start) |l| {
            try self.encodeSlotPrefillLayer(&frame, slot_id, l, m, base_pos, acc_nodes[0..m], 0, true);
        }
        if (R > 1 and ls.inject_x_init) {
            if (model.gr_arena) |*gr| {
                try model.hybrid_pipes.encodeGrCollapse(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .out = model.x_init_bind,
                    .mode = .stream0,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                }, true);
            } else {
                try model.moe_pipes.encodeCopyStrided(&frame, .{
                    .src = model.x_bind,
                    .dst = model.x_init_bind,
                    .num_rows = m,
                    .copy_cols = h,
                    .src_stride = h,
                    .dst_stride = h,
                }, true);
            }
        }
        var r_step: u32 = 0;
        while (r_step < R) : (r_step += 1) {
            model.loop_stats.total_loop_steps += 1;
            if (r_step >= 1 and ls.inject_x_init) {
                try model.hybrid_pipes.encodeBlendF16(&frame, .{
                    .dst = if (model.gr_arena) |*gr| gr.binding(model.scratch_buf) else model.x_bind,
                    .src = model.x_init_bind,
                    .count = m * h,
                    .a = 0.5,
                    .b = 0.5,
                }, true);
            }
            const is_final_pass = (r_step == R - 1);
            for (core_start..core_end) |l| {
                try self.encodeSlotPrefillLayer(&frame, slot_id, l, m, base_pos, acc_nodes[0..m], r_step, is_final_pass);
            }
            if (r_step == 0 and run_loop_cd) {
                if (model.gr_arena) |*gr| {
                    try model.hybrid_pipes.encodeGrCollapse(&frame, .{
                        .stream = gr.binding(model.scratch_buf),
                        .out = model.loop_cd_pass0_x_bind,
                        .mode = .mean,
                        .m = m,
                        .hidden_dim = h,
                        .branch_token_stride = model.max_tree_nodes,
                    }, true);
                } else {
                    try model.moe_pipes.encodeCopyStrided(&frame, .{
                        .src = model.x_bind,
                        .dst = model.loop_cd_pass0_x_bind,
                        .num_rows = m,
                        .copy_cols = h,
                        .src_stride = h,
                        .dst_stride = h,
                    }, true);
                }
                if (core_end < n_layers_u32 and model.gr_arena == null) {
                    for (core_end..n_layers_u32) |l| {
                        try self.encodeSlotPrefillLayer(&frame, slot_id, l, m, base_pos, acc_nodes[0..m], 0, false);
                    }
                }
                const weak_src = if (core_end < n_layers_u32 and model.gr_arena == null)
                    model.x_bind
                else
                    model.loop_cd_pass0_x_bind;
                const weak_last: metal.BufferBinding = .{
                    .buffer = weak_src.buffer,
                    .offset = weak_src.offset + @as(u64, m - 1) * h * @sizeOf(f16),
                };
                try model.attn_pipes.encodeRmsNorm(&frame, .{
                    .x = weak_last,
                    .w = model.final_norm.binding,
                    .y = model.x_norm_bind,
                    .num_rows = 1,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = model.final_norm.dtype,
                    .unit_offset = model.config.rmsnorm_unit_offset,
                }, true);
                try model.encodeLinearBatched(&frame, model.lm_head, model.x_norm_bind, model.loop_cd_weak_logits_bind, 1, true);
                if (core_end < n_layers_u32 and model.gr_arena == null) {
                    try model.moe_pipes.encodeCopyStrided(&frame, .{
                        .src = model.loop_cd_pass0_x_bind,
                        .dst = model.x_bind,
                        .num_rows = m,
                        .copy_cols = h,
                        .src_stride = h,
                        .dst_stride = h,
                    }, true);
                }
            }
        }
        for (core_end..n_layers_u32) |l| {
            try self.encodeSlotPrefillLayer(&frame, slot_id, l, m, base_pos, acc_nodes[0..m], 0, true);
        }

        if (model.gr_arena) |*gr| {
            try model.hybrid_pipes.encodeGrCollapse(&frame, .{
                .stream = gr.binding(model.scratch_buf),
                .out = model.x_bind,
                .mode = .mean,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = model.max_tree_nodes,
            }, true);
        }

        if (compute_logits) {
            const last_x_bind: metal.BufferBinding = .{
                .buffer = model.scratch_buf,
                .offset = model.x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            try model.attn_pipes.encodeRmsNorm(&frame, .{
                .x = last_x_bind,
                .w = model.final_norm.binding,
                .y = model.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = model.final_norm.dtype,
                .unit_offset = model.config.rmsnorm_unit_offset,
            }, true);
            try model.encodeLinearBatched(&frame, model.lm_head, model.x_norm_bind, model.logits_bind, 1, true);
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
        if (compute_logits and run_loop_cd) {
            model.contrastLoopCdLogits(1, prefill_lcd_mask);
        }
        slot.seq_len = base_pos + m;
        if (compute_logits) model.last_logits_row = 0;
        return if (compute_logits) model.out_token_ids_host[0] else 0;
    }

    fn encodeSlotPrefillLayer(
        self: *GraphBatchRuntime,
        frame_ptr: *metal.Compute.Frame,
        slot_id: u32,
        l: usize,
        m: u32,
        base_pos: u32,
        acc_nodes: []const u16,
        loop_step: u32,
        commit_kv: bool,
    ) GraphStepError!void {
        const model = self.model;
        const slot = &self.slots[slot_id];
        const h = model.config.hidden_size;
        var frame = frame_ptr.*;
        defer frame_ptr.* = frame;
        const layer = &model.layers[l];
        {
            // Optional 4-branch GR read gate
            if (model.gr_arena) |*gr| {
                const grw = layer.gr.?;
                try model.hybrid_pipes.encodeGrComputeGates(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .w_read = grw.read_gate,
                    .w_write = grw.write_gate,
                    .w_decay = grw.decay_gate,
                    .g_read_out = model.gr_g_read_bind,
                    .g_write_out = model.gr_g_write_bind,
                    .decay_out = model.gr_decay_bind,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                    .weight_dtype = grw.dtype,
                }, true);
                try model.hybrid_pipes.encodeGrReadGate(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .g_read = model.gr_g_read_bind,
                    .x_in = model.x_bind,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                }, true);
            }

            try model.attn_pipes.encodeRmsNorm(&frame, .{
                .x = model.x_bind,
                .w = layer.input_layernorm.binding,
                .y = model.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
                .unit_offset = model.config.rmsnorm_unit_offset,
            }, true);

            switch (layer.attn) {
                .gdn => |g| {
                    try model.encodeLinearBatched(&frame, g.q_proj, model.x_norm_bind, model.q_bind, m, true);
                    try model.encodeLinearBatched(&frame, g.k_proj, model.x_norm_bind, model.k_bind, m, false);
                    try model.encodeLinearBatched(&frame, g.v_proj, model.x_norm_bind, model.v_bind, m, false);
                    try model.encodeLinearBatched(&frame, g.g_proj, model.x_norm_bind, model.gdn_z_bind, m, false);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .q_proj, model.x_norm_bind, model.q_bind, m, g.q_proj.k, g.q_proj.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.x_norm_bind, model.k_bind, m, g.k_proj.k, g.k_proj.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.x_norm_bind, model.v_bind, m, g.v_proj.k, g.v_proj.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .gate_attn, model.x_norm_bind, model.gdn_z_bind, m, g.g_proj.k, g.g_proj.n, true);
                    }
                    try model.hybrid_pipes.encodeGdnComputeGates(&frame, .{
                        .x = model.x_norm_bind,
                        .w_a = g.a_proj,
                        .w_b = g.b_proj,
                        .a_log = g.a_log,
                        .dt_bias = g.dt_bias,
                        .g_out = .{ .buffer = model.scratch_buf, .offset = g.tree_g_off },
                        .beta_out = .{ .buffer = model.scratch_buf, .offset = g.tree_beta_off },
                        .m = m,
                        .hidden_dim = h,
                        .num_v_heads = model.config.linear_num_value_heads,
                        .weight_dtype = g.ab_dtype,
                    }, false);

                    var q_eff = model.q_bind;
                    var k_eff: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = g.tree_k_off };
                    var v_eff: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = g.tree_v_off };
                    if (g.conv1d_w) |cw| {
                        const conv_bind = self.gdnSlotConvBinding(g.gdn_idx, slot_id);
                        try model.hybrid_pipes.encodeGdnConv1dSilu(&frame, .{
                            .q_in = model.q_bind,
                            .k_in = model.k_bind,
                            .v_in = model.v_bind,
                            .conv_w = cw,
                            .conv_state_in = conv_bind,
                            .conv_state_out = conv_bind,
                            .q_out = model.q_conv_bind,
                            .k_out = k_eff,
                            .v_out = v_eff,
                            .m = m,
                            .gdn_qk = model.config.gdnQkDim(),
                            .gdn_v = model.config.gdnVDim(),
                            .conv_k = g.conv_k,
                            .is_tree = false,
                            .write_state = true,
                        }, true);
                        q_eff = model.q_conv_bind;
                    } else {
                        k_eff = model.k_bind;
                        v_eff = model.v_bind;
                    }

                    const slot_s = self.gdnSlotStateBinding(g.gdn_idx, slot_id);
                    if (m == 1) {
                        try model.hybrid_pipes.encodeGdnDecode(&frame, .{
                            .q = q_eff,
                            .k = k_eff,
                            .v = v_eff,
                            .g = .{ .buffer = model.scratch_buf, .offset = g.tree_g_off },
                            .beta = .{ .buffer = model.scratch_buf, .offset = g.tree_beta_off },
                            .z = model.gdn_z_bind,
                            .norm_w = if (g.out_norm) |n| n.binding else null,
                            .norm_dtype = if (g.out_norm) |n| n.dtype else .f16,
                            .state_in = slot_s,
                            .state_out = slot_s,
                            .out = model.attn_out_bind,
                            .num_k_heads = model.config.linear_num_key_heads,
                            .num_v_heads = model.config.linear_num_value_heads,
                            .head_k_dim = model.config.linear_key_head_dim,
                            .head_v_dim = model.config.linear_value_head_dim,
                            .rms_eps = model.config.rms_norm_eps,
                        }, true);
                    } else {
                        try model.hybrid_pipes.encodeGdnPrefill(&frame, .{
                            .q = q_eff,
                            .k = k_eff,
                            .v = v_eff,
                            .g = .{ .buffer = model.scratch_buf, .offset = g.tree_g_off },
                            .beta = .{ .buffer = model.scratch_buf, .offset = g.tree_beta_off },
                            .z = model.gdn_z_bind,
                            .norm_w = if (g.out_norm) |n| n.binding else null,
                            .norm_dtype = if (g.out_norm) |n| n.dtype else .f16,
                            .state_in = slot_s,
                            .state_out = slot_s,
                            .out = model.attn_out_bind,
                            .seq_len = m,
                            .num_k_heads = model.config.linear_num_key_heads,
                            .num_v_heads = model.config.linear_num_value_heads,
                            .head_k_dim = model.config.linear_key_head_dim,
                            .head_v_dim = model.config.linear_value_head_dim,
                            .rms_eps = model.config.rms_norm_eps,
                        }, true);
                    }
                    try model.encodeLinearBatched(&frame, g.o_proj, model.attn_out_bind, model.proj_out_bind, m, true);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .o_proj, model.attn_out_bind, model.proj_out_bind, m, g.o_proj.k, g.o_proj.n, true);
                    }
                },
                .qsa => |*qsa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const tree_k: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = qsa.tree_k_off };
                    const tree_v: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = qsa.tree_v_off };
                    try model.encodeLinearBatched(&frame, qsa.q_proj, model.x_norm_bind, model.q_bind, m, true);
                    try model.encodeLinearBatched(&frame, qsa.k_proj, model.x_norm_bind, model.k_bind, m, false);
                    try model.encodeLinearBatched(&frame, qsa.v_proj, model.x_norm_bind, model.v_bind, m, false);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .q_proj, model.x_norm_bind, model.q_bind, m, qsa.q_proj.k, qsa.q_proj.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.x_norm_bind, model.k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.x_norm_bind, model.v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                    }

                    const mrope_rot: u32 = (model.config.mrope_section.section[0] + model.config.mrope_section.section[1] + model.config.mrope_section.section[2]) * 2;
                    const eff_rot_dim: u32 = if (mrope_rot > 0 and mrope_rot <= model.config.head_dim) mrope_rot else model.config.head_dim;
                    try model.hybrid_pipes.encodeQsaTreeRope(&frame, .{
                        .q = model.q_bind,
                        .k = model.k_bind,
                        .v = model.v_bind,
                        .q_norm = qsa.q_norm,
                        .k_norm = qsa.k_norm,
                        .positions_3d = model.pos3d_bind,
                        .k_tree_out = tree_k,
                        .v_tree_out = tree_v,
                        .num_nodes = m,
                        .num_q_heads = model.config.num_attention_heads,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .rotary_dim = eff_rot_dim,
                        .mrope = model.config.mrope_section,
                        .rms_eps = model.config.rms_norm_eps,
                        .rope_theta = model.config.rope_theta,
                        .yarn = model.config.yarn,
                        .norm_dtype = qsa.qk_norm_dtype,
                    }, true);

                    const bk_bind = self.qsaSlotBlockKeysBinding(qsa.qsa_idx, slot_id);
                    try model.hybrid_pipes.encodeQsaAttention(&frame, .{
                        .q = model.q_bind,
                        .kv_tiles = if (base_pos > 0) self.slotKvTilesBinding(kv_idx, slot_id) else null,
                        .block_keys = bk_bind,
                        .index_buf = &qsa.index_buf,
                        .index_metal_buf = model.scratch_buf,
                        .k_tree = tree_k,
                        .v_tree = tree_v,
                        .ancestor_masks = model.ancestor_masks_bind,
                        .out = model.attn_out_bind,
                        .num_nodes = m,
                        .num_q_heads = model.config.num_attention_heads,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .kv_len = base_pos,
                        .window_size = 0,
                        .ring_capacity = 0,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .block_tokens = model.config.qsa_block_size,
                        .top_k_blocks = model.config.qsa_top_k_blocks,
                        .reuse_block_indices = false,
                    }, true);

                    // Commit KV rows into this slot's private tiles & refresh block summaries.
                    const c0: u32 = base_pos / self.kv_chunk_tokens;
                    const c1: u32 = (base_pos + m - 1) / self.kv_chunk_tokens;
                    const p0 = self.poolTilePair(slot.chunk_group_ids[c0], kv_idx);
                    const p1 = if (c1 != c0) self.poolTilePair(slot.chunk_group_ids[c1], kv_idx) else null;
                    try model.hybrid_pipes.encodeQsaKvTreeCommit(&frame, .{
                        .k_tree = tree_k,
                        .v_tree = tree_v,
                        .accepted_nodes = .{ .inline_u16 = acc_nodes[0..m] },
                        .accepted_count = m,
                        .k_tile0 = p0.k,
                        .v_tile0 = p0.v,
                        .k_tile1 = if (p1) |pp| pp.k else null,
                        .v_tile1 = if (p1) |pp| pp.v else null,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .base_pos = base_pos,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .ring_capacity = 0,
                    }, true);

                    const new_kv_len = base_pos + m;
                    const blk_tok = model.config.qsa_block_size;
                    const start_blk = base_pos / blk_tok;
                    const tot_blk = (new_kv_len + blk_tok - 1) / blk_tok;
                    try model.hybrid_pipes.encodeQsaUpdateBlockSummary(&frame, .{
                        .kv_tiles = self.slotKvTilesBinding(kv_idx, slot_id),
                        .block_keys = bk_bind,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .kv_len = new_kv_len,
                        .window_size = 0,
                        .ring_capacity = 0,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .block_tokens = blk_tok,
                        .start_block = start_blk,
                        .num_blocks = if (tot_blk > start_blk) tot_blk - start_blk else 1,
                    }, true);

                    try model.encodeLinearBatched(&frame, qsa.o_proj, model.attn_out_bind, model.proj_out_bind, m, true);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .o_proj, model.attn_out_bind, model.proj_out_bind, m, qsa.o_proj.k, qsa.o_proj.n, true);
                    }
                },
                .gqa => |gqa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const tree_k: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = gqa.tree_k_off };
                    const tree_v: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = gqa.tree_v_off };
                    const use_g26 = model.config.usesG26GlobalGqa() or gqa.sink_bias != null or
                        gqa.k_head_dim != gqa.v_head_dim or gqa.rotary_dim != gqa.k_head_dim or gqa.k_head_dim > 128;
                    const eff_mrope = hybrid.MropeSection.text1d(gqa.rotary_dim);
                    try model.encodeLinearBatched(&frame, gqa.q_proj, model.x_norm_bind, model.q_bind, m, true);
                    if (loop_step == 0) {
                        try model.encodeLinearBatched(&frame, gqa.k_proj, model.x_norm_bind, model.k_bind, m, false);
                        try model.encodeLinearBatched(&frame, gqa.v_proj, model.x_norm_bind, model.v_bind, m, false);
                    }
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .q_proj, model.x_norm_bind, model.q_bind, m, gqa.q_proj.k, gqa.q_proj.n, true);
                        if (loop_step == 0) {
                            _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.x_norm_bind, model.k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
                            _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.x_norm_bind, model.v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
                        }
                    }
                    if (use_g26) {
                        try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                            .q = model.q_bind,
                            .k = model.k_bind,
                            .v = model.v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .norm_dtype = gqa.qk_norm_dtype,
                            .positions_3d = model.pos3d_bind,
                            .k_out = if (loop_step == 0) tree_k else model.k_bind,
                            .v_out = if (loop_step == 0) tree_v else model.v_bind,
                            .num_tokens = m,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .k_head_dim = gqa.k_head_dim,
                            .v_head_dim = gqa.v_head_dim,
                            .rotary_dim = gqa.rotary_dim,
                            .start_pos = base_pos,
                            .mrope = eff_mrope,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .kv_only = false,
                            .write_to_tiles = false,
                            .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = model.config.rope_theta,
                            .v_scale = model.config.attention_value_scale,
                        }, true);
                        try model.attn_pipes.encodeG26GqaAttn(&frame, .{
                            .q = model.q_bind,
                            .kv_tiles = if (base_pos > 0) self.slotKvTilesBinding(kv_idx, slot_id) else null,
                            .k_tree = tree_k,
                            .v_tree = tree_v,
                            .ancestor_masks = model.ancestor_masks_bind,
                            .sink_bias = gqa.sink_bias,
                            .sink_dtype = @backingInt(gqa.sink_bias_dtype),
                            .out = model.attn_out_bind,
                            .scratch = model.gqa_scratch_bind,
                            .max_splits = attention.MAX_SPLITS,
                            .num_nodes = m,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .k_head_dim = gqa.k_head_dim,
                            .v_head_dim = gqa.v_head_dim,
                            .base_pos = base_pos,
                            .chunk_tokens = self.kv_chunk_tokens,
                        }, true);
                        if (commit_kv) {
                            try model.hybrid_pipes.encodeG26KvCommit(&frame, .{
                                .k_src = tree_k,
                                .v_src = tree_v,
                                .kv_tiles = self.slotKvTilesBinding(kv_idx, slot_id),
                                .num_kv_heads = model.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .start_pos = base_pos,
                                .accepted_nodes = acc_nodes[0..m],
                                .chunk_tokens = self.kv_chunk_tokens,
                                .ring_capacity = 0,
                            }, true);
                        }
                    } else {
                        try model.attn_pipes.encodeTreeQkNormRope(&frame, .{
                            .q = model.q_bind,
                            .k = model.k_bind,
                            .v = model.v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .positions = model.positions_bind,
                            .k_tree_out = if (loop_step == 0) tree_k else model.k_bind,
                            .v_tree_out = if (loop_step == 0) tree_v else model.v_bind,
                            .num_nodes = m,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = model.config.rope_theta,
                            .norm_dtype = gqa.qk_norm_dtype,
                        }, true);
                        try model.attn_pipes.encodeGqaTreeVerifyAttn(&frame, .{
                            .q = model.q_bind,
                            .kv_tiles = if (base_pos > 0) self.slotKvTilesBinding(kv_idx, slot_id) else null,
                            .base_pos = base_pos,
                            .k_tree = tree_k,
                            .v_tree = tree_v,
                            .ancestor_masks = model.ancestor_masks_bind,
                            .out = model.attn_out_bind,
                            .scratch = model.gqa_scratch_bind,
                            .max_splits = attention.MAX_SPLITS,
                            .num_nodes = m,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .chunk_tokens = self.kv_chunk_tokens,
                        }, true);

                        if (commit_kv) {
                            const c0: u32 = base_pos / self.kv_chunk_tokens;
                            const c1: u32 = (base_pos + m - 1) / self.kv_chunk_tokens;
                            const p0 = self.poolTilePair(slot.chunk_group_ids[c0], kv_idx);
                            const p1 = if (c1 != c0) self.poolTilePair(slot.chunk_group_ids[c1], kv_idx) else null;
                            try model.attn_pipes.encodeKvTreeCommit(&frame, .{
                                .k_tree = tree_k,
                                .v_tree = tree_v,
                                .accepted_nodes = .{ .inline_u16 = acc_nodes[0..m] },
                                .accepted_count = m,
                                .k_tile0 = p0.k,
                                .v_tile0 = p0.v,
                                .k_tile1 = if (p1) |pp| pp.k else null,
                                .v_tile1 = if (p1) |pp| pp.v else null,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .head_dim = model.config.head_dim,
                                .base_pos = base_pos,
                                .chunk_tokens = self.kv_chunk_tokens,
                            }, true);
                        }
                    }
                    if (gqa.q_gate_proj) |qgp| {
                        try model.encodeLinearBatched(&frame, qgp, model.x_norm_bind, model.gdn_z_bind, m, true);
                        if (model.hasActiveLora()) {
                            _ = try model.encodeLoraSingle(&frame, l, .gate_attn, model.x_norm_bind, model.gdn_z_bind, m, qgp.k, qgp.n, true);
                        }
                        try model.attn_pipes.encodeMulSigmoidF16(&frame, .{
                            .out = model.attn_out_bind,
                            .gate = model.gdn_z_bind,
                            .count = m * model.config.globalAttnOutDim(),
                        }, true);
                    }

                    try model.encodeLinearBatched(&frame, gqa.o_proj, model.attn_out_bind, model.proj_out_bind, m, true);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .o_proj, model.attn_out_bind, model.proj_out_bind, m, gqa.o_proj.k, gqa.o_proj.n, true);
                    }
                },
                .swa => |swa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const tree_k: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = swa.tree_k_off };
                    const tree_v: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = swa.tree_v_off };
                    const eff_mrope = hybrid.MropeSection.text1d(swa.rotary_dim);
                    try model.encodeLinearBatched(&frame, swa.q_proj, model.x_norm_bind, model.q_bind, m, true);
                    try model.encodeLinearBatched(&frame, swa.k_proj, model.x_norm_bind, model.k_bind, m, false);
                    try model.encodeLinearBatched(&frame, swa.v_proj, model.x_norm_bind, model.v_bind, m, false);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .q_proj, model.x_norm_bind, model.q_bind, m, swa.q_proj.k, swa.q_proj.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .k_proj, model.x_norm_bind, model.k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
                        _ = try model.encodeLoraSingle(&frame, l, .v_proj, model.x_norm_bind, model.v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
                    }
                    try model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                        .q = model.q_bind,
                        .k = model.k_bind,
                        .v = model.v_bind,
                        .q_norm = swa.q_norm,
                        .k_norm = swa.k_norm,
                        .norm_dtype = swa.qk_norm_dtype,
                        .positions_3d = model.pos3d_bind,
                        .k_out = tree_k,
                        .v_out = tree_v,
                        .num_tokens = m,
                        .num_q_heads = swa.num_q_heads,
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .rotary_dim = swa.rotary_dim,
                        .start_pos = base_pos,
                        .mrope = eff_mrope,
                        .yarn = model.config.yarn,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .ring_capacity = 0,
                        .kv_only = false,
                        .write_to_tiles = false,
                        .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                        .rms_eps = model.config.rms_norm_eps,
                        .rope_theta = swa.rope_theta,
                        .v_scale = model.config.attention_value_scale,
                    }, true);
                    try model.hybrid_pipes.encodeG26SwaAttn(&frame, .{
                        .q = model.q_bind,
                        .kv_tiles = if (base_pos > 0) self.slotKvTilesBinding(kv_idx, slot_id) else null,
                        .k_extra = tree_k,
                        .v_extra = tree_v,
                        .ancestor_masks = model.ancestor_masks_bind,
                        .node_positions = model.positions_bind,
                        .sink_bias = swa.sink_bias,
                        .sink_dtype = swa.sink_bias_dtype,
                        .out = model.attn_out_bind,
                        .num_q = m,
                        .q_start_pos = base_pos,
                        .kv_len = base_pos,
                        .num_q_heads = swa.num_q_heads,
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .window_size = swa.kv_ring.window_size,
                        .ring_capacity = 0,
                        .chunk_tokens = self.kv_chunk_tokens,
                        .is_prefill = false,
                    }, true);
                    try model.hybrid_pipes.encodeG26KvCommit(&frame, .{
                        .k_src = tree_k,
                        .v_src = tree_v,
                        .kv_tiles = self.slotKvTilesBinding(kv_idx, slot_id),
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .start_pos = base_pos,
                        .accepted_nodes = acc_nodes[0..m],
                        .chunk_tokens = self.kv_chunk_tokens,
                        .ring_capacity = 0,
                    }, true);
                    try model.encodeLinearBatched(&frame, swa.o_proj, model.attn_out_bind, model.proj_out_bind, m, true);
                    if (model.hasActiveLora()) {
                        _ = try model.encodeLoraSingle(&frame, l, .o_proj, model.attn_out_bind, model.proj_out_bind, m, swa.o_proj.k, swa.o_proj.n, true);
                    }
                },
                .mla_csa2, .kda, .mla_dsa, .ds_v41_mla => {},
            }

            // Residual add (4-branch GR or standard)
            if (model.gr_arena) |*gr| {
                try model.hybrid_pipes.encodeGrWriteGate(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .y_delta = model.proj_out_bind,
                    .decay = model.gr_decay_bind,
                    .g_write = model.gr_g_write_bind,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                }, true);
                const grw = layer.gr.?;
                try model.hybrid_pipes.encodeGrComputeGates(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .w_read = grw.read_gate,
                    .w_write = grw.write_gate,
                    .w_decay = grw.decay_gate,
                    .g_read_out = model.gr_g_read_bind,
                    .g_write_out = model.gr_g_write_bind,
                    .decay_out = model.gr_decay_bind,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                    .weight_dtype = grw.dtype,
                }, true);
                try model.hybrid_pipes.encodeGrReadGate(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .g_read = model.gr_g_read_bind,
                    .x_in = model.x_bind,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                }, true);
            } else {
                try model.moe_pipes.encodeResidualAdd(&frame, .{
                    .x = model.x_bind,
                    .delta = model.proj_out_bind,
                    .count = m * h,
                }, true);
            }

            try model.attn_pipes.encodeRmsNorm(&frame, .{
                .x = model.x_bind,
                .w = layer.post_attention_layernorm.binding,
                .y = model.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = layer.post_attention_layernorm.dtype,
                .unit_offset = model.config.rmsnorm_unit_offset,
            }, true);

            try self.encodeLayerFfnBatched(&frame, l, layer, m, null);
        }
    }

    fn encodeLayerFfnBatched(
        self: *GraphBatchRuntime,
        frame: *metal.Compute.Frame,
        l: usize,
        layer: *GraphLayerWeights,
        m: u32,
        batch_lora_slots: ?[]const u32,
    ) GraphStepError!void {
        const model = self.model;
        const h = model.config.hidden_size;
        switch (model.config.layerFfnKind(l)) {
            .dense_swiglu => {
                try model.encodeLinearBatched(frame, layer.dense_gate, model.x_norm_bind, model.dense_gate_bind, m, true);
                try model.encodeLinearBatched(frame, layer.dense_up, model.x_norm_bind, model.dense_up_bind, m, false);
                if (batch_lora_slots) |slots| {
                    if (slots.len > 0) {
                        _ = try model.encodeLoraBatch(frame, slots, l, .gate_proj, model.x_norm_bind, model.dense_gate_bind, m, layer.dense_gate.k, layer.dense_gate.n, true);
                        _ = try model.encodeLoraBatch(frame, slots, l, .up_proj, model.x_norm_bind, model.dense_up_bind, m, layer.dense_up.k, layer.dense_up.n, true);
                    }
                } else if (model.hasActiveLora()) {
                    _ = try model.encodeLoraSingle(frame, l, .gate_proj, model.x_norm_bind, model.dense_gate_bind, m, layer.dense_gate.k, layer.dense_gate.n, true);
                    _ = try model.encodeLoraSingle(frame, l, .up_proj, model.x_norm_bind, model.dense_up_bind, m, layer.dense_up.k, layer.dense_up.n, true);
                }
                try model.moe_pipes.encodeSiluMul(frame, .{
                    .gate = model.dense_gate_bind,
                    .up = model.dense_up_bind,
                    .out = model.dense_act_bind,
                    .count = m * model.config.intermediate_size,
                    .swiglu_limit = model.config.swiglu_limit,
                }, true);
                try model.encodeLinearBatched(frame, layer.dense_down, model.dense_act_bind, model.proj_out_bind, m, true);
                if (batch_lora_slots) |slots| {
                    if (slots.len > 0) {
                        _ = try model.encodeLoraBatch(frame, slots, l, .down_proj, model.dense_act_bind, model.proj_out_bind, m, layer.dense_down.k, layer.dense_down.n, true);
                    }
                } else if (model.hasActiveLora()) {
                    _ = try model.encodeLoraSingle(frame, l, .down_proj, model.dense_act_bind, model.proj_out_bind, m, layer.dense_down.k, layer.dense_down.n, true);
                }
                if (model.gr_arena) |*gr| {
                    try model.hybrid_pipes.encodeGrWriteGate(frame, .{
                        .stream = gr.binding(model.scratch_buf),
                        .y_delta = model.proj_out_bind,
                        .decay = model.gr_decay_bind,
                        .g_write = model.gr_g_write_bind,
                        .m = m,
                        .hidden_dim = h,
                        .branch_token_stride = model.max_tree_nodes,
                    }, true);
                } else {
                    try model.moe_pipes.encodeResidualAdd(frame, .{
                        .x = model.x_bind,
                        .delta = model.proj_out_bind,
                        .count = m * h,
                    }, true);
                }
            },
            .moe_swiglu => {
                var layer_ws = model.moe_ws.?;
                layer_ws.schedule_header_off = model.layer_sched_hdr_off + @as(u64, l) * 64;
                const router_src: moe.RouterSource = if (layer.router_quant_dtype) |rqd| .{
                    .quant_weights = .{
                        .qweight = layer.router_binding,
                        .scale_bias = layer.router_scale_bias.?,
                        .bits = switch (rqd) {
                            .q2_affine => .q2,
                            .q3_affine => .q3,
                            .q4_affine => .q4,
                            else => return error.InvalidBatchSize,
                        },
                    },
                } else .{
                    .weights = .{
                        .binding = layer.router_binding,
                        .dtype = layer.router_dtype,
                    },
                };
                const residual_bind: ?metal.BufferBinding = if (model.gr_arena != null) null else model.x_bind;
                const out_bind: metal.BufferBinding = if (model.gr_arena != null) model.proj_out_bind else model.x_bind;
                const moe_args: moe.MoELayerArgs = .{
                    .x = model.x_norm_bind,
                    .router = router_src,
                    .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                    .expert_table = layer.expert_table,
                    .workspace = &layer_ws,
                    .workspace_buf = model.scratch_buf,
                    .residual = residual_bind,
                    .out = out_bind,
                    .m = m,
                    .num_experts = model.config.num_experts,
                    .top_k = model.config.num_experts_per_tok,
                    .hidden_size = h,
                    .intermediate_size = model.config.moe_intermediate_size,
                    .norm_topk_prob = model.config.norm_topk_prob,
                    .shared_expert = layer.shared_expert,
                    .shared_weights_base = if (layer.shared_expert_buf) |sb| .{ .buffer = sb, .offset = 0 } else null,
                    .shared_expert_dtype = layer.shared_expert_dtype,
                    .shared_intermediate_size = model.config.shared_expert_intermediate_size,
                    .shared_gate_weight = layer.shared_gate_weight,
                    .shared_gate_dtype = layer.shared_gate_dtype,
                };
                try model.encodeMoELayerDispatch(frame, layer, moe_args, true);
                if (model.gr_arena) |*gr| {
                    try model.hybrid_pipes.encodeGrWriteGate(frame, .{
                        .stream = gr.binding(model.scratch_buf),
                        .y_delta = model.proj_out_bind,
                        .decay = model.gr_decay_bind,
                        .g_write = model.gr_g_write_bind,
                        .m = m,
                        .hidden_dim = h,
                        .branch_token_stride = model.max_tree_nodes,
                    }, true);
                }
            },
        }
    }

    fn prefillSlotCb(ctx: *anyopaque, chunk: *const batch_sched.PrefillChunkView) batch_sched.BackendError!batch_sched.PrefillResult {
        const self: *GraphBatchRuntime = @ptrCast(@alignCast(ctx));
        return self.prefillSlot(chunk);
    }

    pub fn prefillSlot(self: *GraphBatchRuntime, chunk: *const batch_sched.PrefillChunkView) batch_sched.BackendError!batch_sched.PrefillResult {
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
        const validated_lora = try self.resolveValidatedSlotLora(slot);
        const saved_lora_slot = self.model.active_lora_slot;
        self.model.active_lora_slot = validated_lora;
        defer self.model.active_lora_slot = saved_lora_slot;
        @memcpy(slot.prompt_tokens[chunk.start_pos .. chunk.start_pos + chunk.tokens.len], chunk.tokens);

        if (self.slot_mla_kv.len > 0) {
            const m = self.model;
            const saved_buf = m.mla_kv_buf;
            const saved_kv = m.mla_kv_arena;
            const saved_sum = m.csa2_summary_arena;
            const saved_swa = m.mla_swa_arena;
            const saved_enc = m.ced_encoder_prefix_len;
            const saved_seq = m.seq_len;
            const saved_mrope = m.mrope_next_pos;
            defer {
                m.mla_kv_buf = saved_buf;
                m.mla_kv_arena = saved_kv;
                m.csa2_summary_arena = saved_sum;
                m.mla_swa_arena = saved_swa;
                m.ced_encoder_prefix_len = saved_enc;
                m.seq_len = saved_seq;
                m.mrope_next_pos = saved_mrope;
            }
            m.mla_kv_buf = self.batch_buf;
            m.mla_kv_arena = self.slot_mla_kv[chunk.slot_id];
            m.csa2_summary_arena = self.slot_csa2_sum[chunk.slot_id];
            m.mla_swa_arena = if (self.slot_mla_swa.len > 0) self.slot_mla_swa[chunk.slot_id] else null;
            m.ced_encoder_prefix_len = slot.ced_encoder_prefix_len;
            m.seq_len = slot.seq_len;
            m.mrope_next_pos = slot.seq_len;
            if (chunk.start_pos > 0) {
                @memcpy(m.token_history[0..chunk.start_pos], slot.prompt_tokens[0..chunk.start_pos]);
            }
            const last_argmax = m.prefillChunkWithOptions(chunk.tokens, chunk.start_pos, .{
                .compute_logits = chunk.is_final_chunk,
                .preserve_all_top_hidden = false,
            }) catch return error.PrefillFailed;
            slot.ced_encoder_prefix_len = m.ced_encoder_prefix_len;
            slot.seq_len = m.seq_len;
            if (chunk.is_final_chunk) {
                const first_tok: u32 = if (chunk.temperature > 0.0)
                    m.sampleFromLastLogits(chunk.temperature, chunk.rng.random(), self.p_res) catch return error.PrefillFailed
                else
                    last_argmax;
                return .{ .first_token = first_tok };
            }
            return .{};
        }

        const use_wide = (self.gpu_prefill_mode == .wide and self.model.usesWideGpuPrefill() and self.model.effective_max_loops == 1);
        const sub_cap: usize = if (use_wide) self.model.wide_prefill_max_tokens else self.model.max_tree_nodes;
        const bs: usize = self.kv_chunk_tokens;
        var off: usize = 0;
        var last_argmax: u32 = 0;
        while (off < chunk.tokens.len) {
            const sub_pos = chunk.start_pos + @as(u32, @intCast(off));
            // Align sub-chunk end to full-block boundary when GDN + PrefixCache are active so GDN snapshots land on exact block boundaries!
            const to_boundary = bs - (@as(usize, sub_pos) % bs);
            const take = if (self.num_gdn_layers > 0 and self.prefix_cache != null)
                @min(@min(sub_cap, chunk.tokens.len - off), to_boundary)
            else
                @min(sub_cap, chunk.tokens.len - off);
            const at_chunk_end = (off + take == chunk.tokens.len);
            const is_last = at_chunk_end and chunk.is_final_chunk;
            const is_boundary = at_chunk_end and chunk.is_message_boundary_checkpoint;
            last_argmax = if (use_wide)
                self.runSlotPrefillWideChunk(
                    chunk.slot_id,
                    chunk.tokens[off .. off + take],
                    sub_pos,
                    is_last,
                    is_last,
                ) catch return error.PrefillFailed
            else
                self.runSlotPrefillSubChunk(
                    chunk.slot_id,
                    chunk.tokens[off .. off + take],
                    sub_pos,
                    is_last,
                ) catch return error.PrefillFailed;
            self.populatePrefixCache(chunk.slot_id, is_last, is_boundary);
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
        const self: *GraphBatchRuntime = @ptrCast(@alignCast(ctx));
        return self.stepDecodeBatch(view, out_next_tokens);
    }

    /// Advances all `B = view.batchSize()` (`1 <= B <= max_slots`) active hybrid
    /// `GDN + QSA/GQA + MoE/Dense + GR` decode slots in ONE batched `M = B` Metal 4 pass!
    pub fn stepDecodeBatch(
        self: *GraphBatchRuntime,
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

        if (self.slot_mla_kv.len > 0) {
            const total_logits_elems = std.math.mul(usize, b_usize, v_size) catch return error.InvalidState;
            if (model.logits_host_mut.len < total_logits_elems or self.mla_row0_logits_scratch.len < v_size) {
                return error.InvalidState;
            }
            const saved_buf = model.mla_kv_buf;
            const saved_kv = model.mla_kv_arena;
            const saved_sum = model.csa2_summary_arena;
            const saved_swa = model.mla_swa_arena;
            const saved_enc = model.ced_encoder_prefix_len;
            const saved_seq = model.seq_len;
            const saved_mrope = model.mrope_next_pos;
            const saved_lcd_cfgs = model.loop_cd_row_configs_override;
            const saved_lcd_mask = model.loop_cd_row_mask_override;
            const saved_lcd_cb = model.loop_cd_allowed_mask_cb;
            defer {
                model.mla_kv_buf = saved_buf;
                model.mla_kv_arena = saved_kv;
                model.csa2_summary_arena = saved_sum;
                model.mla_swa_arena = saved_swa;
                model.ced_encoder_prefix_len = saved_enc;
                model.seq_len = saved_seq;
                model.mrope_next_pos = saved_mrope;
                model.loop_cd_row_configs_override = saved_lcd_cfgs;
                model.loop_cd_row_mask_override = saved_lcd_mask;
                model.loop_cd_allowed_mask_cb = saved_lcd_cb;
            }
            const MlaRowOffsetMaskCtx = struct {
                orig: loop_cd_mod.AllowedMaskCallback,
                bi: u32,

                fn fillFn(ctx: *anyopaque, _: u32) ?[]const u32 {
                    const c_self: *const @This() = @ptrCast(@alignCast(ctx));
                    return c_self.orig.getRowMask(c_self.bi);
                }
            };
            for (0..b_usize) |bi| {
                const sid: u32 = view.slot_ids[bi];
                const tok = view.input_tokens[bi];
                const pos = view.seq_positions[bi];
                if (sid >= self.max_slots or tok >= model.config.vocab_size or pos >= model.max_seq_len) {
                    return error.DecodeFailed;
                }
                const slot = &self.slots[sid];
                const validated_lora = try self.resolveValidatedSlotLora(slot);
                const saved_lora = model.active_lora_slot;
                model.active_lora_slot = validated_lora;
                defer model.active_lora_slot = saved_lora;
                model.mla_kv_buf = self.batch_buf;
                model.mla_kv_arena = self.slot_mla_kv[sid];
                model.csa2_summary_arena = self.slot_csa2_sum[sid];
                model.mla_swa_arena = if (self.slot_mla_swa.len > 0) self.slot_mla_swa[sid] else null;
                model.ced_encoder_prefix_len = slot.ced_encoder_prefix_len;
                model.seq_len = pos;
                model.mrope_next_pos = pos;
                model.loop_cd_row_configs_override = if (saved_lcd_cfgs) |cfgs|
                    (if (bi < cfgs.len) cfgs[bi .. bi + 1] else &.{})
                else
                    null;
                model.loop_cd_row_mask_override = if (saved_lcd_mask) |ov|
                    (if (bi < 64) ((ov >> @intCast(bi)) & 1) else 0)
                else
                    null;
                var row_cb_ctx: MlaRowOffsetMaskCtx = if (saved_lcd_cb) |orig_cb| .{
                    .orig = orig_cb,
                    .bi = @intCast(bi),
                } else undefined;
                model.loop_cd_allowed_mask_cb = if (saved_lcd_cb != null)
                    .{ .ctx = &row_cb_ctx, .fill_fn = MlaRowOffsetMaskCtx.fillFn }
                else
                    null;
                if (pos > 0) {
                    @memcpy(model.token_history[0..pos], slot.prompt_tokens[0..pos]);
                }
                const next_argmax = model.stepDecode(tok, pos) catch return error.DecodeFailed;
                slot.prompt_tokens[pos] = tok;
                slot.seq_len = pos + 1;
                const temp = view.temperatures[bi];
                out_next_tokens[bi] = if (temp > 0.0)
                    model.sampleFromLastLogits(temp, view.rngs[bi].random(), self.p_res) catch return error.DecodeFailed
                else
                    next_argmax;
                // H4: Preserve every slot's coherent `f16` logits in its own batch row
                // `model.logits_host[bi * v_size .. (bi + 1) * v_size]` (zero hot-path alloc).
                if (b_usize > 1) {
                    if (bi == 0) {
                        @memcpy(self.mla_row0_logits_scratch[0..v_size], model.logits_host[0..v_size]);
                    } else {
                        @memcpy(model.logits_host_mut[bi * v_size .. (bi + 1) * v_size], model.logits_host[0..v_size]);
                    }
                }
            }
            if (b_usize > 1) {
                @memcpy(model.logits_host_mut[0..v_size], self.mla_row0_logits_scratch[0..v_size]);
            }
            model.last_logits_row = 0;
            self.decode_batch_steps += 1;
            self.decode_batch_tokens += b_usize;
            return;
        }

        var max_seq: u32 = 0;
        var batch_lora_slots: [batch_sched.MAX_BATCH_SLOTS]u32 = undefined;
        var any_batch_lora: bool = false;
        const can_run_batch_lora = (model.lora_registry != null and model.lora_pipes != null and model.lora_ws != null and model.lora_registry.?.activeAdapterCount() > 0);
        for (0..b_usize) |bi| {
            const sid: u32 = view.slot_ids[bi];
            const tok = view.input_tokens[bi];
            const pos = view.seq_positions[bi];
            if (sid >= self.max_slots or tok >= model.config.vocab_size or pos >= model.max_seq_len) {
                return error.DecodeFailed;
            }
            if (self.num_kv_layers > 0) {
                if (!self.ensureSlotWritableChunk(sid, pos / self.kv_chunk_tokens)) return error.SlotUnavailable;
            }
            model.token_ids_host[bi] = tok;
            model.positions_host[bi] = pos;
            model.pos3d_host[bi] = hybrid.Pos3D.text(pos);
            model.ancestor_masks_host[bi] = 1;
            self.gdn_slot_ids_host[bi] = sid;
            const lslot = try self.resolveValidatedSlotLora(&self.slots[sid]);
            batch_lora_slots[bi] = lslot;
            if (can_run_batch_lora and lslot != lora.NO_ADAPTER) any_batch_lora = true;
            max_seq = @max(max_seq, pos + 1);
        }
        const row_lora_slots: []const u32 = if (any_batch_lora) batch_lora_slots[0..b_usize] else &.{};

        // Stage per-GQA-layer batch write slots & slot descriptors.
        for (model.layers, 0..) |layer, l| {
            switch (layer.attn) {
                .gqa => |gqa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const w_slots = self.gqaWriteSlotsSlice(gqa.gqa_idx);
                    const g_descs = self.gqaDescsSlice(gqa.gqa_idx);
                    for (0..b_usize) |bi| {
                        const sid: u32 = view.slot_ids[bi];
                        const pos = view.seq_positions[bi];
                        const c = pos / self.kv_chunk_tokens;
                        const pair = self.poolTilePair(self.slots[sid].chunk_group_ids[c], kv_idx);
                        w_slots[bi] = attention.BatchKvWriteSlot.fromTiles(pair.k, pair.v, pos, self.kv_chunk_tokens);
                        g_descs[bi] = .{
                            .seq_len = pos + 1,
                            .tile_table_offset = sid * self.max_chunks,
                            .retired_offset = 0,
                            .num_retired_chunks = 0,
                        };
                    }
                },
                else => {},
            }
        }

        var frame = model.compute.beginFrame(model.timeout_ms) catch return error.DecodeFailed;
        errdefer frame.abort();
        model.beginLoraFrame(frame.slot);

        model.encodeEmbedLookupUnified(&frame, .{
            .weight = model.embed.weight,
            .scale_bias = model.embed.scale_bias,
            .tokens = .{ .token_ids = model.token_ids_bind },
            .out = model.x_bind,
            .m = b_u32,
            .vocab_size = model.config.vocab_size,
            .hidden_size = h,
        }, model.token_ids_host, model.x_host, false) catch return error.DecodeFailed;

        if (model.gr_arena) |*gr| {
            model.hybrid_pipes.encodeGrInitStream0(&frame, .{
                .x0 = model.x_bind,
                .stream = gr.binding(model.scratch_buf),
                .m = b_u32,
                .hidden_dim = h,
                .branch_token_stride = model.max_tree_nodes,
            }, true) catch return error.DecodeFailed;
        }

        const gdn_slot_ids_bind: metal.BufferBinding = .{ .buffer = self.batch_buf, .offset = self.gdn_slot_ids_off };
        const gdn_slot_stride_f32: u32 = if (self.gdn_slot_stride_bytes > 0)
            @intCast(self.gdn_slot_stride_bytes / @sizeOf(f32))
        else
            0;

        const ls = model.config.axes.loop_schedule;
        const R: u32 = if (ls.isRecurrent())
            @min(model.configured_max_loops, model.loop_cd.effectiveMaxLoops(model.effective_max_loops))
        else
            1;
        const n_layers_u32: u32 = @intCast(model.layers.len);
        const core_start: u32 = if (R > 1) @min(ls.start_layer, n_layers_u32) else 0;
        const core_end: u32 = if (R > 1)
            @min(@max(if (ls.end_layer > ls.start_layer) ls.end_layer else n_layers_u32, core_start), n_layers_u32)
        else
            n_layers_u32;
        const decode_lcd_mask = self.computeBatchLoopCdRowMask(b_u32, R, true);
        const run_loop_cd = (decode_lcd_mask != 0);

        for (0..core_start) |l| {
            try self.encodeDecodeBatchLayer(&frame, view, row_lora_slots, any_batch_lora, max_seq, gdn_slot_ids_bind, gdn_slot_stride_f32, l, 0);
        }
        if (R > 1 and ls.inject_x_init) {
            if (model.gr_arena) |*gr| {
                model.hybrid_pipes.encodeGrCollapse(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .out = model.x_init_bind,
                    .mode = .stream0,
                    .m = b_u32,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                }, true) catch return error.DecodeFailed;
            } else {
                model.moe_pipes.encodeCopyStrided(&frame, .{
                    .src = model.x_bind,
                    .dst = model.x_init_bind,
                    .num_rows = b_u32,
                    .copy_cols = h,
                    .src_stride = h,
                    .dst_stride = h,
                }, true) catch return error.DecodeFailed;
            }
        }
        var r_step: u32 = 0;
        while (r_step < R) : (r_step += 1) {
            model.loop_stats.total_loop_steps += 1;
            if (r_step >= 1 and ls.inject_x_init) {
                model.hybrid_pipes.encodeBlendF16(&frame, .{
                    .dst = if (model.gr_arena) |*gr| gr.binding(model.scratch_buf) else model.x_bind,
                    .src = model.x_init_bind,
                    .count = b_u32 * h,
                    .a = 0.5,
                    .b = 0.5,
                }, true) catch return error.DecodeFailed;
            }
            for (core_start..core_end) |l| {
                try self.encodeDecodeBatchLayer(&frame, view, row_lora_slots, any_batch_lora, max_seq, gdn_slot_ids_bind, gdn_slot_stride_f32, l, r_step);
            }
            if (r_step == 0 and run_loop_cd) {
                if (model.gr_arena) |*gr| {
                    model.hybrid_pipes.encodeGrCollapse(&frame, .{
                        .stream = gr.binding(model.scratch_buf),
                        .out = model.loop_cd_pass0_x_bind,
                        .mode = .mean,
                        .m = b_u32,
                        .hidden_dim = h,
                        .branch_token_stride = model.max_tree_nodes,
                    }, true) catch return error.DecodeFailed;
                } else {
                    model.moe_pipes.encodeCopyStrided(&frame, .{
                        .src = model.x_bind,
                        .dst = model.loop_cd_pass0_x_bind,
                        .num_rows = b_u32,
                        .copy_cols = h,
                        .src_stride = h,
                        .dst_stride = h,
                    }, true) catch return error.DecodeFailed;
                }
                if (core_end < n_layers_u32 and model.gr_arena == null) {
                    for (core_end..n_layers_u32) |l| {
                        try self.encodeDecodeBatchLayer(&frame, view, row_lora_slots, any_batch_lora, max_seq, gdn_slot_ids_bind, gdn_slot_stride_f32, l, 0);
                    }
                }
                const weak_src = if (core_end < n_layers_u32 and model.gr_arena == null)
                    model.x_bind
                else
                    model.loop_cd_pass0_x_bind;
                model.attn_pipes.encodeRmsNorm(&frame, .{
                    .x = weak_src,
                    .w = model.final_norm.binding,
                    .y = model.x_norm_bind,
                    .num_rows = b_u32,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = model.final_norm.dtype,
                    .unit_offset = model.config.rmsnorm_unit_offset,
                }, true) catch return error.DecodeFailed;
                model.encodeLinearBatched(&frame, model.lm_head, model.x_norm_bind, model.loop_cd_weak_logits_bind, b_u32, true) catch return error.DecodeFailed;
                if (core_end < n_layers_u32 and model.gr_arena == null) {
                    model.moe_pipes.encodeCopyStrided(&frame, .{
                        .src = model.loop_cd_pass0_x_bind,
                        .dst = model.x_bind,
                        .num_rows = b_u32,
                        .copy_cols = h,
                        .src_stride = h,
                        .dst_stride = h,
                    }, true) catch return error.DecodeFailed;
                }
            }
        }
        for (core_end..n_layers_u32) |l| {
            try self.encodeDecodeBatchLayer(&frame, view, row_lora_slots, any_batch_lora, max_seq, gdn_slot_ids_bind, gdn_slot_stride_f32, l, 0);
        }

        if (model.gr_arena) |*gr| {
            model.hybrid_pipes.encodeGrCollapse(&frame, .{
                .stream = gr.binding(model.scratch_buf),
                .out = model.x_bind,
                .mode = .mean,
                .m = b_u32,
                .hidden_dim = h,
                .branch_token_stride = model.max_tree_nodes,
            }, true) catch return error.DecodeFailed;
        }

        model.attn_pipes.encodeRmsNorm(&frame, .{
            .x = model.x_bind,
            .w = model.final_norm.binding,
            .y = model.x_norm_bind,
            .num_rows = b_u32,
            .hidden_dim = h,
            .eps = model.config.rms_norm_eps,
            .w_dtype = model.final_norm.dtype,
            .unit_offset = model.config.rmsnorm_unit_offset,
        }, true) catch return error.DecodeFailed;
        model.encodeLinearBatched(&frame, model.lm_head, model.x_norm_bind, model.logits_bind, b_u32, true) catch return error.DecodeFailed;
        model.moe_pipes.encodeArgmaxRows(&frame, .{
            .logits = model.logits_bind,
            .out_token_ids = model.out_token_id_bind,
            .num_rows = b_u32,
            .vocab_size = model.config.vocab_size,
            .logits_dtype = .f16,
        }, true) catch return error.DecodeFailed;

        const sig = frame.commit() catch return error.DecodeFailed;
        model.compute.wait(sig, model.timeout_ms) catch return error.DecodeFailed;
        if (run_loop_cd) {
            model.contrastLoopCdLogits(b_u32, decode_lcd_mask);
        }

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
            self.slots[sid].swa_logical_cursor = view.seq_positions[bi] + 1;
            self.slots[sid].sconv_pos = view.seq_positions[bi] + 1;
        }

        self.decode_batch_steps += 1;
        self.decode_batch_tokens += b_usize;
    }

    fn computeBatchLoopCdRowMask(self: *GraphBatchRuntime, m: u32, R: u32, compute_logits: bool) u64 {
        const model = self.model;
        const ls = model.config.axes.loop_schedule;
        var has_row_cfg_enabled = false;
        if (model.loop_cd_row_configs_override) |cfgs| {
            const limit: usize = @min(@as(usize, m), @min(cfgs.len, @as(usize, 64)));
            for (0..limit) |ri| {
                if (cfgs[ri].enabled) {
                    has_row_cfg_enabled = true;
                    break;
                }
            }
        }
        const can_loop_cd = ls.isRecurrent() and R >= 2 and compute_logits and
            (model.loop_cd.enabled or has_row_cfg_enabled) and model.loop_cd_max_m > 0 and m <= model.loop_cd_max_m and
            model.loop_cd_weak_logits_host.len >= @as(usize, m) * model.config.vocab_size;
        if (!can_loop_cd) return 0;
        const mask_m = loop_cd_mod.lowBitsMask(m);
        const mask: u64 = if (model.loop_cd_row_configs_override) |cfgs| blk: {
            var cfg_mask: u64 = 0;
            const limit: usize = @min(@as(usize, m), @as(usize, 64));
            for (0..limit) |ri| {
                const rcfg = if (ri < cfgs.len) cfgs[ri] else model.loop_cd;
                if (rcfg.enabled) cfg_mask |= (@as(u64, 1) << @intCast(ri));
            }
            break :blk if (model.loop_cd_row_mask_override) |ov|
                (ov & cfg_mask & mask_m)
            else
                (cfg_mask & mask_m);
        } else if (model.loop_cd_row_mask_override) |ov|
            (ov & mask_m)
        else if (model.loop_cd_think.shouldApplyLoopCd(model.loop_cd))
            mask_m
        else
            0;
        const active_rows: u32 = @popCount(mask);
        model.loop_cd_active_steps += active_rows;
        model.loop_cd_skipped_thinking_steps += m - active_rows;
        return mask;
    }

    fn encodeDecodeBatchLayer(
        self: *GraphBatchRuntime,
        frame_ptr: *metal.Compute.Frame,
        view: *const batch_sched.BatchStepView,
        row_lora_slots: []const u32,
        any_batch_lora: bool,
        max_seq: u32,
        gdn_slot_ids_bind: metal.BufferBinding,
        gdn_slot_stride_f32: u32,
        l: usize,
        loop_step: u32,
    ) batch_sched.BackendError!void {
        const model = self.model;
        const b_usize = view.batchSize();
        const b_u32: u32 = @intCast(b_usize);
        const h = model.config.hidden_size;
        var frame = frame_ptr.*;
        defer frame_ptr.* = frame;
        const layer = &model.layers[l];
        {
            if (model.gr_arena) |*gr| {
                const grw = layer.gr.?;
                model.hybrid_pipes.encodeGrComputeGates(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .w_read = grw.read_gate,
                    .w_write = grw.write_gate,
                    .w_decay = grw.decay_gate,
                    .g_read_out = model.gr_g_read_bind,
                    .g_write_out = model.gr_g_write_bind,
                    .decay_out = model.gr_decay_bind,
                    .m = b_u32,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                    .weight_dtype = grw.dtype,
                }, true) catch return error.DecodeFailed;
                model.hybrid_pipes.encodeGrReadGate(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .g_read = model.gr_g_read_bind,
                    .x_in = model.x_bind,
                    .m = b_u32,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                }, true) catch return error.DecodeFailed;
            }

            model.attn_pipes.encodeRmsNorm(&frame, .{
                .x = model.x_bind,
                .w = layer.input_layernorm.binding,
                .y = model.x_norm_bind,
                .num_rows = b_u32,
                .hidden_dim = h,
                .eps = model.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
                .unit_offset = model.config.rmsnorm_unit_offset,
            }, true) catch return error.DecodeFailed;

            switch (layer.attn) {
                .gdn => |g| {
                    model.encodeLinearBatched(&frame, g.q_proj, model.x_norm_bind, model.q_bind, b_u32, true) catch return error.DecodeFailed;
                    model.encodeLinearBatched(&frame, g.k_proj, model.x_norm_bind, model.k_bind, b_u32, false) catch return error.DecodeFailed;
                    model.encodeLinearBatched(&frame, g.v_proj, model.x_norm_bind, model.v_bind, b_u32, false) catch return error.DecodeFailed;
                    model.encodeLinearBatched(&frame, g.g_proj, model.x_norm_bind, model.gdn_z_bind, b_u32, false) catch return error.DecodeFailed;
                    if (any_batch_lora) {
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .q_proj, model.x_norm_bind, model.q_bind, b_u32, g.q_proj.k, g.q_proj.n, true) catch return error.DecodeFailed;
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .k_proj, model.x_norm_bind, model.k_bind, b_u32, g.k_proj.k, g.k_proj.n, true) catch return error.DecodeFailed;
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .v_proj, model.x_norm_bind, model.v_bind, b_u32, g.v_proj.k, g.v_proj.n, true) catch return error.DecodeFailed;
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .gate_attn, model.x_norm_bind, model.gdn_z_bind, b_u32, g.g_proj.k, g.g_proj.n, true) catch return error.DecodeFailed;
                    }
                    model.hybrid_pipes.encodeGdnComputeGates(&frame, .{
                        .x = model.x_norm_bind,
                        .w_a = g.a_proj,
                        .w_b = g.b_proj,
                        .a_log = g.a_log,
                        .dt_bias = g.dt_bias,
                        .g_out = .{ .buffer = model.scratch_buf, .offset = g.tree_g_off },
                        .beta_out = .{ .buffer = model.scratch_buf, .offset = g.tree_beta_off },
                        .m = b_u32,
                        .hidden_dim = h,
                        .num_v_heads = model.config.linear_num_value_heads,
                        .weight_dtype = g.ab_dtype,
                    }, false) catch return error.DecodeFailed;

                    var q_eff = model.q_bind;
                    var k_eff = model.k_bind;
                    var v_eff = model.v_bind;
                    if (g.conv1d_w) |cw| {
                        const qk_d: u64 = model.config.gdnQkDim();
                        const v_d: u64 = model.config.gdnVDim();
                        for (0..b_usize) |bi| {
                            const sid: u32 = view.slot_ids[bi];
                            const conv_bind = self.gdnSlotConvBinding(g.gdn_idx, sid);
                            model.hybrid_pipes.encodeGdnConv1dSilu(&frame, .{
                                .q_in = .{ .buffer = model.q_bind.buffer, .offset = model.q_bind.offset + @as(u64, bi) * qk_d * 2 },
                                .k_in = .{ .buffer = model.k_bind.buffer, .offset = model.k_bind.offset + @as(u64, bi) * qk_d * 2 },
                                .v_in = .{ .buffer = model.v_bind.buffer, .offset = model.v_bind.offset + @as(u64, bi) * v_d * 2 },
                                .conv_w = cw,
                                .conv_state_in = conv_bind,
                                .conv_state_out = conv_bind,
                                .q_out = .{ .buffer = model.q_conv_bind.buffer, .offset = model.q_conv_bind.offset + @as(u64, bi) * qk_d * 2 },
                                .k_out = .{ .buffer = model.scratch_buf, .offset = g.tree_k_off + @as(u64, bi) * qk_d * 2 },
                                .v_out = .{ .buffer = model.scratch_buf, .offset = g.tree_v_off + @as(u64, bi) * v_d * 2 },
                                .m = 1,
                                .gdn_qk = model.config.gdnQkDim(),
                                .gdn_v = model.config.gdnVDim(),
                                .conv_k = g.conv_k,
                                .is_tree = false,
                                .write_state = true,
                            }, bi == 0) catch return error.DecodeFailed;
                        }
                        q_eff = model.q_conv_bind;
                        k_eff = .{ .buffer = model.scratch_buf, .offset = g.tree_k_off };
                        v_eff = .{ .buffer = model.scratch_buf, .offset = g.tree_v_off };
                    }

                    // ONE batched `ami_gdn_batch_decode` dispatch updating all `B` slots concurrently!
                    const pool_bind = self.gdnLayerPoolBinding(g.gdn_idx);
                    model.hybrid_pipes.encodeGdnBatchDecode(&frame, .{
                        .q = q_eff,
                        .k = k_eff,
                        .v = v_eff,
                        .g = .{ .buffer = model.scratch_buf, .offset = g.tree_g_off },
                        .beta = .{ .buffer = model.scratch_buf, .offset = g.tree_beta_off },
                        .z = model.gdn_z_bind,
                        .norm_w = if (g.out_norm) |n| n.binding else null,
                        .norm_dtype = if (g.out_norm) |n| n.dtype else .f16,
                        .state_in_pool = pool_bind,
                        .state_out_pool = pool_bind,
                        .out = model.attn_out_bind,
                        .state_in_slots = gdn_slot_ids_bind,
                        .batch_size = b_u32,
                        .num_k_heads = model.config.linear_num_key_heads,
                        .num_v_heads = model.config.linear_num_value_heads,
                        .head_k_dim = model.config.linear_key_head_dim,
                        .head_v_dim = model.config.linear_value_head_dim,
                        .slot_stride_f32 = gdn_slot_stride_f32,
                        .rms_eps = model.config.rms_norm_eps,
                        .out_gate_sigmoid = model.config.gdn_output_gate_sigmoid,
                    }, true) catch return error.DecodeFailed;

                    model.encodeLinearBatched(&frame, g.o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, true) catch return error.DecodeFailed;
                    if (any_batch_lora) {
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, g.o_proj.k, g.o_proj.n, true) catch return error.DecodeFailed;
                    }
                },
                .qsa => |*qsa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const tree_k: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = qsa.tree_k_off };
                    const tree_v: metal.BufferBinding = .{ .buffer = model.scratch_buf, .offset = qsa.tree_v_off };
                    model.encodeLinearBatched(&frame, qsa.q_proj, model.x_norm_bind, model.q_bind, b_u32, true) catch return error.DecodeFailed;
                    model.encodeLinearBatched(&frame, qsa.k_proj, model.x_norm_bind, model.k_bind, b_u32, false) catch return error.DecodeFailed;
                    model.encodeLinearBatched(&frame, qsa.v_proj, model.x_norm_bind, model.v_bind, b_u32, false) catch return error.DecodeFailed;
                    if (any_batch_lora) {
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .q_proj, model.x_norm_bind, model.q_bind, b_u32, qsa.q_proj.k, qsa.q_proj.n, true) catch return error.DecodeFailed;
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .k_proj, model.x_norm_bind, model.k_bind, b_u32, qsa.k_proj.k, qsa.k_proj.n, true) catch return error.DecodeFailed;
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .v_proj, model.x_norm_bind, model.v_bind, b_u32, qsa.v_proj.k, qsa.v_proj.n, true) catch return error.DecodeFailed;
                    }

                    const mrope_rot: u32 = (model.config.mrope_section.section[0] + model.config.mrope_section.section[1] + model.config.mrope_section.section[2]) * 2;
                    const eff_rot_dim: u32 = if (mrope_rot > 0 and mrope_rot <= model.config.head_dim) mrope_rot else model.config.head_dim;
                    model.hybrid_pipes.encodeQsaTreeRope(&frame, .{
                        .q = model.q_bind,
                        .k = model.k_bind,
                        .v = model.v_bind,
                        .q_norm = qsa.q_norm,
                        .k_norm = qsa.k_norm,
                        .positions_3d = model.pos3d_bind,
                        .k_tree_out = tree_k,
                        .v_tree_out = tree_v,
                        .num_nodes = b_u32,
                        .num_q_heads = model.config.num_attention_heads,
                        .num_kv_heads = model.config.num_key_value_heads,
                        .head_dim = model.config.head_dim,
                        .rotary_dim = eff_rot_dim,
                        .mrope = model.config.mrope_section,
                        .rms_eps = model.config.rms_norm_eps,
                        .rope_theta = model.config.rope_theta,
                        .yarn = model.config.yarn,
                        .norm_dtype = qsa.qk_norm_dtype,
                    }, true) catch return error.DecodeFailed;

                    const q_row_bytes: u64 = @as(u64, model.config.qDim()) * @sizeOf(f16);
                    const kv_row_bytes: u64 = @as(u64, model.config.kvDim()) * @sizeOf(f16);
                    const blk_tok = model.config.qsa_block_size;
                    for (0..b_usize) |bi| {
                        const sid: u32 = view.slot_ids[bi];
                        const pos = view.seq_positions[bi];
                        const bk_bind = self.qsaSlotBlockKeysBinding(qsa.qsa_idx, sid);
                        const q_sub: metal.BufferBinding = .{ .buffer = model.q_bind.buffer, .offset = model.q_bind.offset + @as(u64, bi) * q_row_bytes };
                        const out_sub: metal.BufferBinding = .{ .buffer = model.attn_out_bind.buffer, .offset = model.attn_out_bind.offset + @as(u64, bi) * q_row_bytes };
                        const kt_sub: metal.BufferBinding = .{ .buffer = tree_k.buffer, .offset = tree_k.offset + @as(u64, bi) * kv_row_bytes };
                        const vt_sub: metal.BufferBinding = .{ .buffer = tree_v.buffer, .offset = tree_v.offset + @as(u64, bi) * kv_row_bytes };
                        model.hybrid_pipes.encodeQsaAttention(&frame, .{
                            .q = q_sub,
                            .kv_tiles = if (pos > 0) self.slotKvTilesBinding(kv_idx, sid) else null,
                            .block_keys = bk_bind,
                            .index_buf = &qsa.index_buf,
                            .index_metal_buf = model.scratch_buf,
                            .k_tree = kt_sub,
                            .v_tree = vt_sub,
                            .ancestor_masks = model.ancestor_masks_bind,
                            .out = out_sub,
                            .num_nodes = 1,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .kv_len = pos,
                            .window_size = 0,
                            .ring_capacity = 0,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .block_tokens = blk_tok,
                            .top_k_blocks = model.config.qsa_top_k_blocks,
                            .reuse_block_indices = false,
                        }, true) catch return error.DecodeFailed;

                        const c = pos / self.kv_chunk_tokens;
                        const pair = self.poolTilePair(self.slots[sid].chunk_group_ids[c], kv_idx);
                        const acc1 = [_]u16{0};
                        model.hybrid_pipes.encodeQsaKvTreeCommit(&frame, .{
                            .k_tree = kt_sub,
                            .v_tree = vt_sub,
                            .accepted_nodes = .{ .inline_u16 = &acc1 },
                            .accepted_count = 1,
                            .k_tile0 = pair.k,
                            .v_tile0 = pair.v,
                            .k_tile1 = null,
                            .v_tile1 = null,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .base_pos = pos,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .ring_capacity = 0,
                        }, true) catch return error.DecodeFailed;

                        model.hybrid_pipes.encodeQsaUpdateBlockSummary(&frame, .{
                            .kv_tiles = self.slotKvTilesBinding(kv_idx, sid),
                            .block_keys = bk_bind,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .kv_len = pos + 1,
                            .window_size = 0,
                            .ring_capacity = 0,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .block_tokens = blk_tok,
                            .start_block = pos / blk_tok,
                            .num_blocks = 1,
                        }, true) catch return error.DecodeFailed;
                    }

                    model.encodeLinearBatched(&frame, qsa.o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, true) catch return error.DecodeFailed;
                    if (any_batch_lora) {
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, qsa.o_proj.k, qsa.o_proj.n, true) catch return error.DecodeFailed;
                    }
                },
                .gqa => |gqa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const use_g26 = model.config.usesG26GlobalGqa() or gqa.sink_bias != null or
                        gqa.k_head_dim != gqa.v_head_dim or gqa.rotary_dim != gqa.k_head_dim or gqa.k_head_dim > 128;
                    if (loop_step == 0) {
                        model.encodeQkvProj(&frame, gqa.q_proj, gqa.k_proj, gqa.v_proj, model.x_norm_bind, model.q_bind, model.k_bind, model.v_bind, b_u32, .batched_gemv, true) catch return error.DecodeFailed;
                        if (any_batch_lora) {
                            _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .q_proj, model.x_norm_bind, model.q_bind, b_u32, gqa.q_proj.k, gqa.q_proj.n, true) catch return error.DecodeFailed;
                            _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .k_proj, model.x_norm_bind, model.k_bind, b_u32, gqa.k_proj.k, gqa.k_proj.n, true) catch return error.DecodeFailed;
                            _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .v_proj, model.x_norm_bind, model.v_bind, b_u32, gqa.v_proj.k, gqa.v_proj.n, true) catch return error.DecodeFailed;
                        }
                    } else {
                        model.encodeLinearBatched(&frame, gqa.q_proj, model.x_norm_bind, model.q_bind, b_u32, true) catch return error.DecodeFailed;
                        if (any_batch_lora) {
                            _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .q_proj, model.x_norm_bind, model.q_bind, b_u32, gqa.q_proj.k, gqa.q_proj.n, true) catch return error.DecodeFailed;
                        }
                    }

                    if (use_g26) {
                        const eff_mrope = hybrid.MropeSection.text1d(gqa.rotary_dim);
                        const q_d: u64 = model.config.qDim();
                        const k_d: u64 = model.config.kvDim();
                        const v_d: u64 = model.config.globalVDim();
                        const o_d: u64 = model.config.globalAttnOutDim();
                        for (0..b_usize) |bi| {
                            const sid: u32 = view.slot_ids[bi];
                            const pos: u32 = view.seq_positions[bi];
                            const q_row = metal.BufferBinding{ .buffer = model.q_bind.buffer, .offset = model.q_bind.offset + @as(u64, bi) * q_d * 2 };
                            const k_row = metal.BufferBinding{ .buffer = model.k_bind.buffer, .offset = model.k_bind.offset + @as(u64, bi) * k_d * 2 };
                            const v_row = metal.BufferBinding{ .buffer = model.v_bind.buffer, .offset = model.v_bind.offset + @as(u64, bi) * v_d * 2 };
                            const o_row = metal.BufferBinding{ .buffer = model.attn_out_bind.buffer, .offset = model.attn_out_bind.offset + @as(u64, bi) * o_d * 2 };
                            const pos3d_row = metal.BufferBinding{ .buffer = model.pos3d_bind.buffer, .offset = model.pos3d_bind.offset + @as(u64, bi) * @sizeOf(hybrid.Pos3D) };
                            const slot_kv_bind = self.slotKvTilesBinding(kv_idx, sid);
                            model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                                .q = q_row,
                                .k = k_row,
                                .v = v_row,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .norm_dtype = gqa.qk_norm_dtype,
                                .positions_3d = if (loop_step == 0) null else pos3d_row,
                                .k_out = if (loop_step == 0) null else k_row,
                                .v_out = if (loop_step == 0) null else v_row,
                                .kv_tiles = if (loop_step == 0) slot_kv_bind else null,
                                .num_tokens = 1,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .rotary_dim = gqa.rotary_dim,
                                .start_pos = pos,
                                .mrope = eff_mrope,
                                .yarn = model.config.yarn,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .kv_only = false,
                                .write_to_tiles = (loop_step == 0),
                                .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .v_scale = model.config.attention_value_scale,
                            }, true) catch return error.DecodeFailed;
                            model.attn_pipes.encodeG26GqaAttn(&frame, .{
                                .q = q_row,
                                .kv_tiles = slot_kv_bind,
                                .sink_bias = gqa.sink_bias,
                                .sink_dtype = @backingInt(gqa.sink_bias_dtype),
                                .out = o_row,
                                .scratch = model.gqa_scratch_bind,
                                .max_splits = attention.MAX_SPLITS,
                                .num_nodes = 1,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .base_pos = pos + 1,
                                .chunk_tokens = self.kv_chunk_tokens,
                            }, true) catch return error.DecodeFailed;
                        }
                    } else {
                        if (loop_step == 0) {
                            model.attn_pipes.encodeBatchQkNormRopeKvWrite(&frame, .{
                                .q = model.q_bind,
                                .k = model.k_bind,
                                .v = model.v_bind,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .slots = self.gqaWriteSlotsBinding(gqa.gqa_idx),
                                .batch_size = b_u32,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .head_dim = model.config.head_dim,
                                .chunk_tokens = self.kv_chunk_tokens,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .norm_dtype = gqa.qk_norm_dtype,
                            }, true) catch return error.DecodeFailed;
                        } else {
                            model.attn_pipes.encodeTreeQkNormRope(&frame, .{
                                .q = model.q_bind,
                                .k = model.k_bind,
                                .v = model.v_bind,
                                .q_norm = gqa.q_norm,
                                .k_norm = gqa.k_norm,
                                .positions = model.positions_bind,
                                .k_tree_out = model.k_bind,
                                .v_tree_out = model.v_bind,
                                .num_nodes = b_u32,
                                .num_q_heads = model.config.num_attention_heads,
                                .num_kv_heads = model.config.num_key_value_heads,
                                .head_dim = model.config.head_dim,
                                .rms_eps = model.config.rms_norm_eps,
                                .rope_theta = model.config.rope_theta,
                                .norm_dtype = gqa.qk_norm_dtype,
                            }, true) catch return error.DecodeFailed;
                        }

                        model.attn_pipes.encodeBatchGqaDecodeAttn(&frame, .{
                            .q = model.q_bind,
                            .kv_tiles = self.layerKvTilesBinding(kv_idx),
                            .slots = self.gqaDescsBinding(gqa.gqa_idx),
                            .out = model.attn_out_bind,
                            .scratch = self.gqa_batch_scratch_bind,
                            .max_splits = attention.MAX_SPLITS,
                            .batch_size = b_u32,
                            .num_q_heads = model.config.num_attention_heads,
                            .num_kv_heads = model.config.num_key_value_heads,
                            .head_dim = model.config.head_dim,
                            .max_seq_len = max_seq,
                            .chunk_tokens = self.kv_chunk_tokens,
                        }, true) catch return error.DecodeFailed;
                    }
                    if (gqa.q_gate_proj) |qgp| {
                        model.encodeLinearBatched(&frame, qgp, model.x_norm_bind, model.gdn_z_bind, b_u32, true) catch return error.DecodeFailed;
                        if (any_batch_lora) {
                            _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .gate_attn, model.x_norm_bind, model.gdn_z_bind, b_u32, qgp.k, qgp.n, true) catch return error.DecodeFailed;
                        }
                        model.attn_pipes.encodeMulSigmoidF16(&frame, .{
                            .out = model.attn_out_bind,
                            .gate = model.gdn_z_bind,
                            .count = b_u32 * model.config.globalAttnOutDim(),
                        }, true) catch return error.DecodeFailed;
                    }

                    model.encodeLinearBatched(&frame, gqa.o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, true) catch return error.DecodeFailed;
                    if (any_batch_lora) {
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, gqa.o_proj.k, gqa.o_proj.n, true) catch return error.DecodeFailed;
                    }
                },
                .swa => |swa| {
                    const kv_idx = self.layer_to_kv_idx[l];
                    const eff_mrope = hybrid.MropeSection.text1d(swa.rotary_dim);
                    const q_d: u64 = @as(u64, swa.num_q_heads) * swa.k_head_dim;
                    const k_d: u64 = @as(u64, swa.num_kv_heads) * swa.k_head_dim;
                    const v_d: u64 = @as(u64, swa.num_kv_heads) * swa.v_head_dim;
                    const o_d: u64 = @as(u64, swa.num_q_heads) * swa.v_head_dim;
                    model.encodeQkvProj(&frame, swa.q_proj, swa.k_proj, swa.v_proj, model.x_norm_bind, model.q_bind, model.k_bind, model.v_bind, b_u32, .batched_gemv, true) catch return error.DecodeFailed;
                    if (any_batch_lora) {
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .q_proj, model.x_norm_bind, model.q_bind, b_u32, swa.q_proj.k, swa.q_proj.n, true) catch return error.DecodeFailed;
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .k_proj, model.x_norm_bind, model.k_bind, b_u32, swa.k_proj.k, swa.k_proj.n, true) catch return error.DecodeFailed;
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .v_proj, model.x_norm_bind, model.v_bind, b_u32, swa.v_proj.k, swa.v_proj.n, true) catch return error.DecodeFailed;
                    }
                    for (0..b_usize) |bi| {
                        const sid: u32 = view.slot_ids[bi];
                        const pos: u32 = view.seq_positions[bi];
                        const q_row = metal.BufferBinding{ .buffer = model.q_bind.buffer, .offset = model.q_bind.offset + @as(u64, bi) * q_d * 2 };
                        const k_row = metal.BufferBinding{ .buffer = model.k_bind.buffer, .offset = model.k_bind.offset + @as(u64, bi) * k_d * 2 };
                        const v_row = metal.BufferBinding{ .buffer = model.v_bind.buffer, .offset = model.v_bind.offset + @as(u64, bi) * v_d * 2 };
                        const o_row = metal.BufferBinding{ .buffer = model.attn_out_bind.buffer, .offset = model.attn_out_bind.offset + @as(u64, bi) * o_d * 2 };
                        const slot_kv_bind = self.slotKvTilesBinding(kv_idx, sid);
                        model.hybrid_pipes.encodeG26QkNormRopeKv(&frame, .{
                            .q = q_row,
                            .k = k_row,
                            .v = v_row,
                            .q_norm = swa.q_norm,
                            .k_norm = swa.k_norm,
                            .norm_dtype = swa.qk_norm_dtype,
                            .kv_tiles = slot_kv_bind,
                            .num_tokens = 1,
                            .num_q_heads = swa.num_q_heads,
                            .num_kv_heads = swa.num_kv_heads,
                            .k_head_dim = swa.k_head_dim,
                            .v_head_dim = swa.v_head_dim,
                            .rotary_dim = swa.rotary_dim,
                            .start_pos = pos,
                            .mrope = eff_mrope,
                            .yarn = model.config.yarn,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .ring_capacity = 0,
                            .kv_only = false,
                            .write_to_tiles = true,
                            .qk_norm_unit_offset = model.config.rmsnorm_unit_offset,
                            .rms_eps = model.config.rms_norm_eps,
                            .rope_theta = swa.rope_theta,
                            .v_scale = model.config.attention_value_scale,
                        }, bi == 0) catch return error.DecodeFailed;
                        model.hybrid_pipes.encodeG26SwaAttn(&frame, .{
                            .q = q_row,
                            .kv_tiles = slot_kv_bind,
                            .sink_bias = swa.sink_bias,
                            .sink_dtype = swa.sink_bias_dtype,
                            .out = o_row,
                            .num_q = 1,
                            .q_start_pos = pos,
                            .kv_len = pos + 1,
                            .num_q_heads = swa.num_q_heads,
                            .num_kv_heads = swa.num_kv_heads,
                            .k_head_dim = swa.k_head_dim,
                            .v_head_dim = swa.v_head_dim,
                            .window_size = swa.kv_ring.window_size,
                            .ring_capacity = 0,
                            .chunk_tokens = self.kv_chunk_tokens,
                            .is_prefill = false,
                        }, true) catch return error.DecodeFailed;
                    }
                    model.encodeLinearBatched(&frame, swa.o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, true) catch return error.DecodeFailed;
                    if (any_batch_lora) {
                        _ = model.encodeLoraBatch(&frame, row_lora_slots, l, .o_proj, model.attn_out_bind, model.proj_out_bind, b_u32, swa.o_proj.k, swa.o_proj.n, true) catch return error.DecodeFailed;
                    }
                },
                .mla_csa2, .kda, .mla_dsa, .ds_v41_mla => {},
            }

            if (model.gr_arena) |*gr| {
                model.hybrid_pipes.encodeGrWriteGate(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .y_delta = model.proj_out_bind,
                    .decay = model.gr_decay_bind,
                    .g_write = model.gr_g_write_bind,
                    .m = b_u32,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                }, true) catch return error.DecodeFailed;
                const grw = layer.gr.?;
                model.hybrid_pipes.encodeGrComputeGates(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .w_read = grw.read_gate,
                    .w_write = grw.write_gate,
                    .w_decay = grw.decay_gate,
                    .g_read_out = model.gr_g_read_bind,
                    .g_write_out = model.gr_g_write_bind,
                    .decay_out = model.gr_decay_bind,
                    .m = b_u32,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                    .weight_dtype = grw.dtype,
                }, true) catch return error.DecodeFailed;
                model.hybrid_pipes.encodeGrReadGate(&frame, .{
                    .stream = gr.binding(model.scratch_buf),
                    .g_read = model.gr_g_read_bind,
                    .x_in = model.x_bind,
                    .m = b_u32,
                    .hidden_dim = h,
                    .branch_token_stride = model.max_tree_nodes,
                }, true) catch return error.DecodeFailed;
                model.attn_pipes.encodeRmsNorm(&frame, .{
                    .x = model.x_bind,
                    .w = layer.post_attention_layernorm.binding,
                    .y = model.x_norm_bind,
                    .num_rows = b_u32,
                    .hidden_dim = h,
                    .eps = model.config.rms_norm_eps,
                    .w_dtype = layer.post_attention_layernorm.dtype,
                    .unit_offset = model.config.rmsnorm_unit_offset,
                }, true) catch return error.DecodeFailed;
            } else {
                model.encodeResidualThenRmsNorm(&frame, model.x_bind, model.proj_out_bind, layer.post_attention_layernorm, model.x_norm_bind, b_u32, true) catch return error.DecodeFailed;
            }

            self.encodeLayerFfnBatched(&frame, l, layer, b_u32, row_lora_slots) catch return error.DecodeFailed;
        }
    }

    pub fn slotThinkTracker(self: *const GraphBatchRuntime, slot_id: u32) ?*const loop_cd_mod.LoopCdThinkTracker {
        if (slot_id >= self.max_slots) return null;
        return &self.slots[slot_id].loop_cd_think;
    }

    pub fn slotThinkTrackerMut(self: *GraphBatchRuntime, slot_id: u32) ?*loop_cd_mod.LoopCdThinkTracker {
        if (slot_id >= self.max_slots) return null;
        return &self.slots[slot_id].loop_cd_think;
    }

    pub fn slotRollbackInfo(self: *const GraphBatchRuntime, slot_id: u32) ?SlotRollbackInfo {
        if (slot_id >= self.max_slots) return null;
        const slot = &self.slots[slot_id];
        return .{
            .seq_len = slot.seq_len,
            .swa_logical_cursor = slot.swa_logical_cursor,
            .sconv_pos = slot.sconv_pos,
            .in_thinking = slot.loop_cd_think.inThinking(),
        };
    }

    /// Read-only view of slot `slot_id`'s live `GDN` recurrent state for GDN layer `gdn_idx`.
    pub fn slotGdnStateSlice(self: *const GraphBatchRuntime, gdn_idx: u32, slot_id: u32) []const f32 {
        if (gdn_idx >= self.num_gdn_layers or slot_id >= self.max_slots or self.gdn_slot_stride_bytes == 0) {
            return &.{};
        }
        const raw = self.batch_arena.bytes();
        const off: usize = @intCast(self.gdn_pool_base_off +
            @as(u64, gdn_idx) * self.gdn_layer_stride_bytes +
            @as(u64, slot_id) * self.gdn_slot_stride_bytes);
        const len: usize = @intCast(self.gdn_slot_stride_bytes);
        return @alignCast(std.mem.bytesAsSlice(f32, raw[off..][0..len]));
    }

    /// Read-only view of slot `slot_id`'s live `GDN` causal `conv1d` history for GDN layer `gdn_idx`.
    pub fn slotGdnConvSlice(self: *const GraphBatchRuntime, gdn_idx: u32, slot_id: u32) []const f16 {
        if (gdn_idx >= self.num_gdn_layers or slot_id >= self.max_slots or self.gdn_conv_f16_per_layer == 0) {
            return &.{};
        }
        const raw = self.batch_arena.bytes();
        const off: usize = @intCast(self.gdn_conv_pool_base_off +
            @as(u64, gdn_idx) * self.gdn_conv_layer_stride_bytes +
            @as(u64, slot_id) * self.gdn_conv_slot_stride_bytes);
        const byte_len: usize = @as(usize, self.gdn_conv_f16_per_layer) * @sizeOf(f16);
        return @alignCast(std.mem.bytesAsSlice(f16, raw[off..][0..byte_len]));
    }

    fn captureSpeculativeSlotCheckpoint(self: *GraphBatchRuntime, sid: u32, step_idx: u32) void {
        const raw = self.batch_arena.bytes();
        const step: usize = step_idx;
        if (self.num_gdn_layers > 0 and self.gdn_slot_stride_bytes > 0 and self.spec_gdn_pool_bytes > 0) {
            const src_base: usize = @intCast(self.gdn_pool_base_off);
            const dst_base: usize = @intCast(self.gdn_state_spec_base_off);
            const step_off: usize = step * self.spec_gdn_pool_bytes;
            const len: usize = @intCast(self.gdn_slot_stride_bytes);
            for (0..self.num_gdn_layers) |gi| {
                const rel: usize = gi * @as(usize, @intCast(self.gdn_layer_stride_bytes)) +
                    @as(usize, sid) * len;
                @memcpy(raw[dst_base + step_off + rel ..][0..len], raw[src_base + rel ..][0..len]);
            }
        }
        if (self.num_gdn_layers > 0 and self.gdn_conv_slot_stride_bytes > 0 and self.spec_gdn_conv_pool_bytes > 0) {
            const src_base: usize = @intCast(self.gdn_conv_pool_base_off);
            const dst_base: usize = @intCast(self.gdn_conv_spec_base_off);
            const step_off: usize = step * self.spec_gdn_conv_pool_bytes;
            const len: usize = @intCast(self.gdn_conv_slot_stride_bytes);
            for (0..self.num_gdn_layers) |gi| {
                const rel: usize = gi * @as(usize, @intCast(self.gdn_conv_layer_stride_bytes)) +
                    @as(usize, sid) * len;
                @memcpy(raw[dst_base + step_off + rel ..][0..len], raw[src_base + rel ..][0..len]);
            }
        }
        if (self.num_qsa_layers > 0 and self.qsa_block_keys_slot_stride_bytes > 0 and self.spec_qsa_bk_bytes > 0) {
            const src_base: usize = @intCast(self.qsa_block_keys_base_off);
            const dst_base: usize = @intCast(self.qsa_bk_spec_base_off);
            const step_off: usize = step * self.spec_qsa_bk_bytes;
            const len: usize = @intCast(self.qsa_block_keys_slot_stride_bytes);
            for (0..self.num_qsa_layers) |qi| {
                const rel: usize = qi * @as(usize, @intCast(self.qsa_block_keys_layer_stride_bytes)) +
                    @as(usize, sid) * len;
                @memcpy(raw[dst_base + step_off + rel ..][0..len], raw[src_base + rel ..][0..len]);
            }
        }
    }

    fn restoreSpeculativeSlotCheckpoint(self: *GraphBatchRuntime, sid: u32, step_idx: u32) void {
        const raw = self.batch_arena.bytes();
        const step: usize = step_idx;
        if (self.num_gdn_layers > 0 and self.gdn_slot_stride_bytes > 0 and self.spec_gdn_pool_bytes > 0) {
            const dst_base: usize = @intCast(self.gdn_pool_base_off);
            const src_base: usize = @intCast(self.gdn_state_spec_base_off);
            const step_off: usize = step * self.spec_gdn_pool_bytes;
            const len: usize = @intCast(self.gdn_slot_stride_bytes);
            for (0..self.num_gdn_layers) |gi| {
                const rel: usize = gi * @as(usize, @intCast(self.gdn_layer_stride_bytes)) +
                    @as(usize, sid) * len;
                @memcpy(raw[dst_base + rel ..][0..len], raw[src_base + step_off + rel ..][0..len]);
            }
        }
        if (self.num_gdn_layers > 0 and self.gdn_conv_slot_stride_bytes > 0 and self.spec_gdn_conv_pool_bytes > 0) {
            const dst_base: usize = @intCast(self.gdn_conv_pool_base_off);
            const src_base: usize = @intCast(self.gdn_conv_spec_base_off);
            const step_off: usize = step * self.spec_gdn_conv_pool_bytes;
            const len: usize = @intCast(self.gdn_conv_slot_stride_bytes);
            for (0..self.num_gdn_layers) |gi| {
                const rel: usize = gi * @as(usize, @intCast(self.gdn_conv_layer_stride_bytes)) +
                    @as(usize, sid) * len;
                @memcpy(raw[dst_base + rel ..][0..len], raw[src_base + step_off + rel ..][0..len]);
            }
        }
        if (self.num_qsa_layers > 0 and self.qsa_block_keys_slot_stride_bytes > 0 and self.spec_qsa_bk_bytes > 0) {
            const dst_base: usize = @intCast(self.qsa_block_keys_base_off);
            const src_base: usize = @intCast(self.qsa_bk_spec_base_off);
            const step_off: usize = step * self.spec_qsa_bk_bytes;
            const len: usize = @intCast(self.qsa_block_keys_slot_stride_bytes);
            for (0..self.num_qsa_layers) |qi| {
                const rel: usize = qi * @as(usize, @intCast(self.qsa_block_keys_layer_stride_bytes)) +
                    @as(usize, sid) * len;
                @memcpy(raw[dst_base + rel ..][0..len], raw[src_base + step_off + rel ..][0..len]);
            }
        }
    }

    /// Snapshots per-slot speculative base positions, `LoopCdThinkTracker` states,
    /// and checkpoint `0` (`spec_base_pos`) of BOTH `gdn_pool` (`gdn_state`),
    /// `gdn_conv_pool`, and `qsa_block_keys` before a concurrent `M > 1` draft batch
    /// (`C30` / `H5`, zero hot-path heap allocations).
    pub fn beginSpeculativeBatchSlots(
        self: *GraphBatchRuntime,
        slot_ids: []const u32,
        draft_widths: []const u32,
    ) BatchRollbackError!void {
        if (slot_ids.len == 0 or slot_ids.len != draft_widths.len or slot_ids.len > self.max_slots or slot_ids.len > batch_sched.MAX_BATCH_SLOTS) {
            return error.InvalidBatchSize;
        }
        const needs_step_snaps = (self.num_gdn_layers > 0 or self.num_qsa_layers > 0);
        for (slot_ids, draft_widths) |sid, width| {
            if (sid >= self.max_slots) return error.InvalidSlot;
            if (needs_step_snaps and width > 0 and width > self.spec_max_draft_width) {
                return error.DraftWidthExceedsCapacity;
            }
        }
        for (slot_ids, draft_widths, 0..) |sid, width, bi| {
            const slot = &self.slots[sid];
            slot.in_use = true;
            slot.spec_base_pos = slot.seq_len;
            slot.spec_draft_width = width;
            slot.spec_gdn_checkpoint_mask = 0;
            slot.loop_cd_think_snap = slot.loop_cd_think.snapshot();
            self.active_spec_slot_ids[bi] = sid;
            if (needs_step_snaps and width > 0) {
                self.captureSpeculativeSlotCheckpoint(sid, 0);
                slot.spec_gdn_checkpoint_mask = 1;
            }
        }
        self.active_spec_slot_count = @intCast(slot_ids.len);
    }

    /// Captures per-draft-step checkpoint `step_idx` (`1..=spec_max_draft_width`, i.e., state
    /// immediately after advancing `step_idx` drafted tokens from `spec_base_pos`) for all
    /// active speculative batch slots bound by `beginSpeculativeBatchSlots` (`H5`, zero
    /// hot-path heap allocations).
    pub fn recordSpeculativeBatchStep(
        self: *GraphBatchRuntime,
        step_idx: u32,
    ) BatchRollbackError!void {
        if (self.active_spec_slot_count == 0) return error.InvalidBatchSize;
        return self.recordSpeculativeBatchStepForIds(
            self.active_spec_slot_ids[0..self.active_spec_slot_count],
            step_idx,
        );
    }

    /// Explicit `slot_ids` variant of `recordSpeculativeBatchStep` (`H5`, zero hot-path alloc).
    pub fn recordSpeculativeBatchStepForIds(
        self: *GraphBatchRuntime,
        slot_ids: []const u32,
        step_idx: u32,
    ) BatchRollbackError!void {
        if (slot_ids.len == 0 or slot_ids.len > self.max_slots or slot_ids.len > batch_sched.MAX_BATCH_SLOTS) {
            return error.InvalidBatchSize;
        }
        if (step_idx == 0 or step_idx > 63) return error.InvalidDraftStep;
        const needs_step_snaps = (self.num_gdn_layers > 0 or self.num_qsa_layers > 0);
        if (needs_step_snaps and step_idx > self.spec_max_draft_width) {
            return error.DraftWidthExceedsCapacity;
        }
        for (slot_ids) |sid| {
            if (sid >= self.max_slots) return error.InvalidSlot;
        }
        if (!needs_step_snaps) return;

        const bit: u64 = @as(u64, 1) << @intCast(step_idx);
        for (slot_ids) |sid| {
            const slot = &self.slots[sid];
            if (step_idx <= slot.spec_draft_width) {
                self.captureSpeculativeSlotCheckpoint(sid, step_idx);
                slot.spec_gdn_checkpoint_mask |= bit;
            }
        }
    }

    /// Rolls back heterogeneous per-row accepted counts (`1..B` or `0..B`) across the
    /// active slots bound by `beginSpeculativeBatchSlots` (or slots `0..accepted_counts.len`
    /// when called directly), handling full-attention KV chunk trimming, `HybridKvRing`
    /// SWA logical cursor rollback, exact per-step `gdn_state` + `gdn_conv` + `qsa_block_keys`
    /// checkpoint restore (`H5`), and `LoopCdThinkTracker` state rollback (`C30`, zero
    /// hot-path heap allocations).
    pub fn rollbackBatchSlots(
        self: *GraphBatchRuntime,
        accepted_counts: []const u32,
    ) BatchRollbackError!BatchRollbackSummary {
        if (accepted_counts.len == 0 or accepted_counts.len > self.max_slots or accepted_counts.len > batch_sched.MAX_BATCH_SLOTS) {
            return error.InvalidBatchSize;
        }
        var default_ids: [batch_sched.MAX_BATCH_SLOTS]u32 = undefined;
        const slot_ids: []const u32 = if (self.active_spec_slot_count > 0) blk_ids: {
            if (accepted_counts.len != self.active_spec_slot_count) return error.InvalidBatchSize;
            break :blk_ids self.active_spec_slot_ids[0..self.active_spec_slot_count];
        } else blk_def: {
            for (0..accepted_counts.len) |i| default_ids[i] = @intCast(i);
            break :blk_def default_ids[0..accepted_counts.len];
        };
        return self.rollbackBatchSlotsForIds(slot_ids, accepted_counts);
    }

    pub fn rollbackBatchSlotsForIds(
        self: *GraphBatchRuntime,
        slot_ids: []const u32,
        accepted_counts: []const u32,
    ) BatchRollbackError!BatchRollbackSummary {
        if (slot_ids.len == 0 or slot_ids.len != accepted_counts.len or slot_ids.len > self.max_slots) {
            return error.InvalidBatchSize;
        }

        const needs_step_snaps = (self.num_gdn_layers > 0 or self.num_qsa_layers > 0);
        // Validate every slot & required speculative checkpoint upfront so partial failure
        // never leaves slots half-rolled-back.
        for (slot_ids, accepted_counts) |sid, accepted| {
            if (sid >= self.max_slots) return error.InvalidSlot;
            const slot = &self.slots[sid];
            const width: u32 = if (slot.spec_draft_width > 0)
                slot.spec_draft_width
            else if (slot.seq_len >= slot.spec_base_pos)
                slot.seq_len - slot.spec_base_pos
            else
                return error.RollbackUnderflow;
            if (accepted > width) return error.AcceptedExceedsDraft;
            if (needs_step_snaps and accepted < width) {
                if (accepted > self.spec_max_draft_width or accepted > 63) {
                    return error.MissingSpeculativeCheckpoint;
                }
                const bit: u64 = @as(u64, 1) << @intCast(accepted);
                if ((slot.spec_gdn_checkpoint_mask & bit) == 0) {
                    return error.MissingSpeculativeCheckpoint;
                }
            }
        }

        var summary: BatchRollbackSummary = .{};
        for (slot_ids, accepted_counts) |sid, accepted| {
            const slot = &self.slots[sid];
            const width: u32 = if (slot.spec_draft_width > 0)
                slot.spec_draft_width
            else
                slot.seq_len - slot.spec_base_pos;

            const rejected: u32 = width - accepted;
            const target_len: u32 = slot.spec_base_pos + accepted;

            // 1. Full-attention KV length trim + release exclusive tail chunk groups beyond `target_len`.
            const keep_chunks: u32 = if (target_len == 0)
                0
            else
                (target_len + self.kv_chunk_tokens - 1) / self.kv_chunk_tokens;
            var c: usize = keep_chunks;
            while (c < self.max_chunks) : (c += 1) {
                const g = slot.chunk_group_ids[c];
                if (g != GRAPH_NONE_GROUP) {
                    if (!slot.chunk_is_shared[c]) {
                        self.releaseChunkGroup(g);
                        summary.chunks_released += 1;
                    }
                    slot.chunk_group_ids[c] = GRAPH_NONE_GROUP;
                    slot.chunk_is_shared[c] = false;
                    for (0..self.num_kv_layers) |ki| {
                        self.slotKvTilesSlice(@intCast(ki), sid)[c] = .{ .k_tex_id = 0, .v_tex_id = 0 };
                    }
                }
            }
            slot.seq_len = target_len;
            slot.prefix_cached_full_chunks = @min(slot.prefix_cached_full_chunks, target_len / self.kv_chunk_tokens);

            // 2. `HybridKvRing` SWA logical cursor rollback.
            slot.swa_logical_cursor = target_len;

            // 3. Exact per-step `gdn_pool` (`gdn_state`), `gdn_conv_pool`, and `qsa_block_keys`
            // checkpoint restore at `spec_base_pos + accepted` (`H5`).
            slot.sconv_pos = target_len;
            if (rejected > 0 and needs_step_snaps) {
                self.restoreSpeculativeSlotCheckpoint(sid, accepted);
            }

            // 4. `LoopCdThinkTracker` state rollback (`<= 64` step ring or pre-draft snapshot).
            if (rejected > 0) {
                if (!slot.loop_cd_think.rollbackSteps(rejected)) {
                    slot.loop_cd_think.restore(slot.loop_cd_think_snap);
                }
            }

            slot.spec_base_pos = target_len;
            slot.spec_draft_width = 0;
            slot.spec_gdn_checkpoint_mask = 0;
            summary.slots_rolled_back += 1;
            summary.total_accepted += accepted;
            summary.total_rejected += rejected;
        }

        self.active_spec_slot_count = 0;
        return summary;
    }

    fn releaseSlotCb(ctx: *anyopaque, slot_id: u16, prefix_handle: u64) void {
        _ = prefix_handle;
        const self: *GraphBatchRuntime = @ptrCast(@alignCast(ctx));
        if (slot_id < self.max_slots) {
            self.unpinSlotLora(&self.slots[slot_id]);
        }
        self.resetSlotState(slot_id);
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "M9.22 R10+E1 GraphBatchRuntime hybrid GDN+QSA DiskPrefixCache restart persistence and bit-exact parity" {
    const gpa = std.testing.allocator;
    const synth_fixtures = @import("synth_fixtures.zig");

    var bundle = try synth_fixtures.buildSynthQwen4TestBundle(gpa, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(gpa);
    bundle.cfg.qsa_window_size = 0;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/graph_dpc_restart", .{tmp.sub_path});

    var prompt: [520]u32 = undefined;
    for (&prompt, 0..) |*t, i| {
        t.* = @intCast((i * 17 + 5) % bundle.cfg.vocab_size);
    }
    const gen_len: usize = 5;

    const Helper = struct {
        fn runGreedy(
            alloc: std.mem.Allocator,
            rt: *GraphBatchRuntime,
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

    const cold_logits = try gpa.alloc(u16, bundle.cfg.vocab_size);
    defer gpa.free(cold_logits);
    const l1 = try gpa.alloc(u16, bundle.cfg.vocab_size);
    defer gpa.free(l1);
    const l2 = try gpa.alloc(u16, bundle.cfg.vocab_size);
    defer gpa.free(l2);

    var cold_tokens: [gen_len]u32 = undefined;
    {
        var cold_m = try GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 1024,
            .max_tree_nodes = 16,
        });
        defer cold_m.deinit(gpa);
        var cold_rt = try GraphBatchRuntime.init(gpa, &cold_m, .{
            .max_slots = 2,
            .prefix_cache_chunks = 0,
        });
        defer cold_rt.deinit(gpa);
        try Helper.runGreedy(gpa, &cold_rt, &prompt, &cold_tokens, cold_logits);
    }

    // Runtime 1 prefills the >=512-token prompt twice so SARIA admits and persists KV + GDN snapshots.
    {
        var m1 = try GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 1024,
            .max_tree_nodes = 16,
        });
        defer m1.deinit(gpa);
        var rt1 = try GraphBatchRuntime.init(gpa, &m1, .{
            .max_slots = 2,
            .prefix_cache_chunks = 8,
            .disk_prefix_cache_dir = cache_dir,
        });
        var t1: [gen_len]u32 = undefined;
        try Helper.runGreedy(gpa, &rt1, &prompt, &t1, l1);
        try Helper.runGreedy(gpa, &rt1, &prompt, &t1, l1);
        try std.testing.expectEqualSlices(u32, &cold_tokens, &t1);
        rt1.deinit(gpa);
        const st1 = rt1.stats().disk_prefix_stats.?;
        try std.testing.expect(st1.spills_completed >= 1);
    }

    // Fresh Runtime 2 reloads both QSA KV tiles and GDN recurrent/conv1d state with bit-exact parity.
    {
        var m2 = try GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 1024,
            .max_tree_nodes = 16,
        });
        defer m2.deinit(gpa);
        var rt2 = try GraphBatchRuntime.init(gpa, &m2, .{
            .max_slots = 2,
            .prefix_cache_chunks = 8,
            .disk_prefix_cache_dir = cache_dir,
        });
        defer rt2.deinit(gpa);

        var t2: [gen_len]u32 = undefined;
        try Helper.runGreedy(gpa, &rt2, &prompt, &t2, l2);

        const st2 = rt2.stats();
        const dpc2 = st2.disk_prefix_stats.?;
        try std.testing.expect(dpc2.reloads_hit >= 1);
        try std.testing.expect(st2.prefix_hit_tokens >= 512);
        try std.testing.expectEqualSlices(u32, &cold_tokens, &t2);
        try std.testing.expectEqualSlices(u16, cold_logits, l2);
    }
}

test "M9.22 R10+E1 GraphBatchRuntime SARIA rejects single-shot >=512-token prompt without SSD spill" {
    const gpa = std.testing.allocator;
    const synth_fixtures = @import("synth_fixtures.zig");

    var bundle = try synth_fixtures.buildSynthQwen4TestBundle(gpa, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(gpa);
    bundle.cfg.qsa_window_size = 0;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/graph_dpc_saria_reject", .{tmp.sub_path});

    var prompt: [520]u32 = undefined;
    for (&prompt, 0..) |*t, i| {
        t.* = @intCast((i * 23 + 11) % bundle.cfg.vocab_size);
    }

    var m1 = try GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 1024,
        .max_tree_nodes = 16,
    });
    defer m1.deinit(gpa);

    var rt1 = try GraphBatchRuntime.init(gpa, &m1, .{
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
