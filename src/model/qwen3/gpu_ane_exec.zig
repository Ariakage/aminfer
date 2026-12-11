//! Metal 4 GPU single-token decode, wide prefill, speculative tree
//! verification, cold-expert NVMe streaming, embeddings/rerank, and
//! hybrid ANE/GPU wavefront execution for `Qwen3Model`.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const arena_mod = @import("../../mem/arena.zig");
const quant = @import("../../quant/spec.zig");
const imatrix_mod = @import("../../quant/imatrix.zig");
const amf = @import("../../format/amf.zig");
const dequant = @import("../../gpu/dequant.zig");
const quant_formats = @import("../../gpu/quant_formats.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const vmstat = @import("../../platform/vmstat.zig");
const wavefront = @import("../../ane/wavefront.zig");
const predictor_mod = @import("../../ane/predictor.zig");
const embed_rerank = @import("../embed_rerank.zig");
const config_loader = @import("config_loader.zig");
const PrefillChunkOptions = config_loader.PrefillChunkOptions;
const LoadError = config_loader.LoadError;
const StepError = config_loader.StepError;
const VerifyTreeResult = config_loader.VerifyTreeResult;
const HybridPrefillOptions = config_loader.HybridPrefillOptions;
const HybridPrefillResult = config_loader.HybridPrefillResult;
const AneOProjHook = config_loader.AneOProjHook;
const LinearBinding = config_loader.LinearBinding;
const NormBinding = config_loader.NormBinding;
const LayerWeights = config_loader.LayerWeights;
const ColdRuntime = config_loader.ColdRuntime;
const HybridPrefillRuntime = config_loader.HybridPrefillRuntime;
const Qwen3Model = config_loader.Qwen3Model;
const sme2_lora = @import("sme2_lora.zig");

/// Populates KV cache at `pos` for `token_id`, skipping final norm / `lm_head` / argmax.
/// Zero dynamic heap allocation.
pub fn prefillToken(self: *Qwen3Model, token_id: u32, pos: u32) StepError!void {
    _ = try runStep(self, token_id, pos, true);
}

/// Executes one complete non-speculative greedy decode step inside a single
/// reusable Metal 4 command buffer with zero dynamic heap allocation and
/// returns the argmax next token ID.
pub fn stepDecode(self: *Qwen3Model, token_id: u32, pos: u32) StepError!u32 {
    return runStep(self, token_id, pos, false);
}

/// Builds an offline `ImatrixCollector` sized to this `Qwen3Model`'s exact per-layer
/// attention (`o_proj.k == qDim()`) and FFN/MoE dimensions (`W35`, ADR-0035 Stage `3A-0`).
/// Allocated strictly in normal heap RAM (never wired).
pub fn initImatrixCollector(
    self: *const Qwen3Model,
    allocator: std.mem.Allocator,
) imatrix_mod.Error!imatrix_mod.ImatrixCollector {
    return initImatrixCollectorWithOptions(self, allocator, true, 4.0);
}

pub fn initImatrixCollectorWithOptions(
    self: *const Qwen3Model,
    allocator: std.mem.Allocator,
    collect_per_expert_ffn_in: bool,
    expert_shrinkage_prior: f64,
) imatrix_mod.Error!imatrix_mod.ImatrixCollector {
    if (self.layers.len == 0) return error.InvalidConfig;
    const specs = try allocator.alloc(imatrix_mod.LayerSpec, self.layers.len);
    defer allocator.free(specs);

    const is_moe = (self.config.arch == .qwen3_moe);
    for (self.layers, 0..) |layer, l| {
        specs[l] = .{
            .attn_kind = .gqa,
            .attn_o_in_dim = layer.o_proj.k,
            .has_q_gate_proj = false,
            .has_gdn_ab_proj = false,
            .is_moe = is_moe,
            .num_experts = if (is_moe) self.config.num_experts else 0,
            .moe_intermediate_size = if (is_moe) self.config.moe_intermediate_size else 0,
            .dense_intermediate_size = if (!is_moe) self.config.intermediate_size else 0,
            .shared_intermediate_size = 0,
        };
    }

    return imatrix_mod.ImatrixCollector.init(allocator, .{
        .hidden_size = self.config.hidden_size,
        .layers = specs,
        .collect_per_expert_ffn_in = collect_per_expert_ffn_in,
        .expert_shrinkage_prior = expert_shrinkage_prior,
    });
}

/// Runs one calibration prompt token-by-token via `stepDecode` with
/// `self.imatrix_collector` attached, recording `attn_in`, `attn_o_in`,
/// `ffn_in`, `dense_down_in` or per-expert MoE routed activations, and
/// `lm_head_in` for every token in `prompt_tokens` (`W35`).
pub fn collectImatrixPrompt(self: *Qwen3Model, prompt_tokens: []const u32) StepError!void {
    const ic = self.imatrix_collector orelse return error.InvalidArgument;
    if (self.has_sme2_weights or self.hasActiveLora()) return error.InvalidArgument;
    if (prompt_tokens.len == 0) return;
    if (prompt_tokens.len > self.max_seq_len) return error.PositionOutOfRange;
    for (prompt_tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }

    self.resetKvCache();
    for (prompt_tokens, 0..) |tid, pos| {
        _ = try stepDecode(self, tid, @intCast(pos));
    }
    ic.notePrompt(prompt_tokens.len);
}

pub fn stepDecodeVision(self: *Qwen3Model, token_id: u32, pos: u32, skip_lm_head: bool) StepError!u32 {
    return runStep(self, token_id, pos, skip_lm_head);
}

pub fn encodeStepInitialInput(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    token_id: u32,
    insert_barrier_before: bool,
) StepError!void {
    if (self.custom_step_embed_override) |src_bind| {
        const h = self.config.hidden_size;
        try self.moe_pipes.encodeCopyStrided(frame, .{
            .src = src_bind,
            .dst = self.x_bind,
            .num_rows = 1,
            .copy_cols = h,
            .src_stride = h,
            .dst_stride = h,
        }, insert_barrier_before);
    } else {
        try self.encodeEmbedLookupUnified(frame, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_id = token_id },
            .out = self.x_bind,
            .m = 1,
            .vocab_size = self.config.vocab_size,
            .hidden_size = self.config.hidden_size,
        }, null, null, insert_barrier_before);
    }
}

pub fn encodeStepQkNormRopeKvWrite(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    layer: LayerWeights,
    l: usize,
    chunk_idx: usize,
    pos: u32,
    insert_barrier_before: bool,
) StepError!void {
    const kv_pair = kvTileAt(self, l, chunk_idx);
    if (self.custom_step_mrope_override) |mrope_ov| {
        try mrope_ov.pipes.encodeG26QkNormRopeKv(frame, .{
            .q = self.q_bind,
            .k = self.k_bind,
            .v = self.v_bind,
            .q_norm = layer.q_norm,
            .k_norm = layer.k_norm,
            .norm_dtype = layer.qk_norm_dtype,
            .positions_3d = mrope_ov.pos3d_bind,
            .k_out = self.k_bind,
            .v_out = self.v_bind,
            .num_tokens = 1,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .k_head_dim = self.config.head_dim,
            .v_head_dim = self.config.head_dim,
            .rotary_dim = self.config.head_dim,
            .start_pos = pos,
            .mrope = mrope_ov.section,
            .chunk_tokens = self.chunk_tokens,
            .kv_only = false,
            .write_to_tiles = false,
            .rms_eps = self.config.rms_norm_eps,
            .rope_theta = self.config.rope_theta,
        }, insert_barrier_before);
        try self.attn_pipes.encodeKvTreeCommit(frame, .{
            .k_tree = self.k_bind,
            .v_tree = self.v_bind,
            .accepted_nodes = .{ .inline_u16 = &.{0} },
            .accepted_count = 1,
            .k_tile0 = kv_pair.k,
            .v_tile0 = kv_pair.v,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .base_pos = pos,
            .chunk_tokens = self.chunk_tokens,
        }, true);
    } else {
        try self.attn_pipes.encodeQkNormRopeKvWrite(frame, .{
            .q = self.q_bind,
            .k = self.k_bind,
            .v = self.v_bind,
            .q_norm = layer.q_norm,
            .k_norm = layer.k_norm,
            .k_tile = kv_pair.k,
            .v_tile = kv_pair.v,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .pos = pos,
            .chunk_tokens = self.chunk_tokens,
            .rms_eps = self.config.rms_norm_eps,
            .rope_theta = self.config.rope_theta,
            .norm_dtype = layer.qk_norm_dtype,
        }, insert_barrier_before);
    }
}

pub fn kvTileAt(self: *const Qwen3Model, layer_idx: usize, chunk_idx: usize) struct { k: metal.KvTile, v: metal.KvTile } {
    std.debug.assert(chunk_idx >= self.num_retired_chunks);
    const active_idx: usize = chunk_idx - self.num_retired_chunks;
    std.debug.assert(active_idx < self.active_kv_chunks);
    const phys: usize = self.active_tile_phys_ring[active_idx];
    const base = (layer_idx * @as(usize, self.active_kv_chunks) + phys) * 2;
    return .{ .k = self.kv_tiles[base], .v = self.kv_tiles[base + 1] };
}

pub fn encodeLayerGqaDecode(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    l: usize,
    cur_seq_len: u32,
    insert_barrier_before: bool,
) metal.Error!void {
    const layer = self.layers[l];
    if (self.num_retired_chunks > 0) {
        const pool = self.retired_kv_pool.?;
        const retired_tokens: u64 = @as(u64, self.num_retired_chunks) * @as(u64, self.chunk_tokens);
        try self.attn_pipes.encodeGqaTieredDecodeAttn(frame, .{
            .q = self.q_bind,
            .kv_tiles = if (@as(u64, cur_seq_len) > retired_tokens) layer.kv_tiles_binding else null,
            .retired_pool = pool.binding(self.scratch_buf),
            .retired_chunk_ids = layer.retired_ids_binding,
            .out = self.attn_out_bind,
            .scratch = self.gqa_scratch_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .seq_len = cur_seq_len,
            .chunk_tokens = self.chunk_tokens,
            .num_retired_chunks = self.num_retired_chunks,
            .retired_plane_stride_bytes = pool.plane_stride_bytes,
            .retired_chunk_stride_bytes = pool.chunk_stride_bytes,
        }, insert_barrier_before);
    } else {
        try self.attn_pipes.encodeGqaDecodeAttn(frame, .{
            .q = self.q_bind,
            .kv_tiles = layer.kv_tiles_binding,
            .out = self.attn_out_bind,
            .scratch = self.gqa_scratch_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .seq_len = cur_seq_len,
            .chunk_tokens = self.chunk_tokens,
        }, insert_barrier_before);
    }
}

pub fn encodeLayerGqaTreeVerify(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    l: usize,
    m: u32,
    base_pos: u32,
    k_tree: metal.BufferBinding,
    v_tree: metal.BufferBinding,
    insert_barrier_before: bool,
) metal.Error!void {
    const layer = self.layers[l];
    if (self.num_retired_chunks > 0 and base_pos > 0) {
        const pool = self.retired_kv_pool.?;
        const retired_tokens: u64 = @as(u64, self.num_retired_chunks) * @as(u64, self.chunk_tokens);
        try self.attn_pipes.encodeGqaTieredTreeVerifyAttn(frame, .{
            .q = self.q_bind,
            .kv_tiles = if (@as(u64, base_pos) > retired_tokens) layer.kv_tiles_binding else null,
            .retired_pool = pool.binding(self.scratch_buf),
            .retired_chunk_ids = layer.retired_ids_binding,
            .base_pos = base_pos,
            .k_tree = k_tree,
            .v_tree = v_tree,
            .ancestor_masks = self.tree_ancestor_masks_bind,
            .out = self.attn_out_bind,
            .scratch = self.gqa_tree_scratch_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_nodes = m,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .chunk_tokens = self.chunk_tokens,
            .num_retired_chunks = self.num_retired_chunks,
            .retired_plane_stride_bytes = pool.plane_stride_bytes,
            .retired_chunk_stride_bytes = pool.chunk_stride_bytes,
        }, insert_barrier_before);
    } else {
        try self.attn_pipes.encodeGqaTreeVerifyAttn(frame, .{
            .q = self.q_bind,
            .kv_tiles = if (base_pos > 0) layer.kv_tiles_binding else null,
            .base_pos = base_pos,
            .k_tree = k_tree,
            .v_tree = v_tree,
            .ancestor_masks = self.tree_ancestor_masks_bind,
            .out = self.attn_out_bind,
            .scratch = self.gqa_tree_scratch_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_nodes = m,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .chunk_tokens = self.chunk_tokens,
        }, insert_barrier_before);
    }
}

pub fn treeKBinding(self: *const Qwen3Model, layer_idx: usize) metal.BufferBinding {
    return .{ .buffer = self.scratch_buf, .offset = self.tree_k_base_off + @as(u64, layer_idx) * self.tree_kv_layer_stride };
}

pub fn treeVBinding(self: *const Qwen3Model, layer_idx: usize) metal.BufferBinding {
    return .{ .buffer = self.scratch_buf, .offset = self.tree_v_base_off + @as(u64, layer_idx) * self.tree_kv_layer_stride };
}

pub fn encodeLinearGemv(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    lin: LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    return self.encodeLinearGemvResidual(frame, lin, x, y, null, insert_barrier_before);
}

pub fn encodeLinearGemvResidual(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    lin: LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    residual: ?metal.BufferBinding,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
    return self.dequant_pipes.encodeLinearUnified(frame, .{
        .amf_dtype = lin.effectiveAmfDType(),
        .group_size = lin.group_size,
        .tensor_scale_per_row = lin.tensor_scale_per_row,
        .weight = lin.weight,
        .params = lin.scale_bias,
        .x = x,
        .y = y,
        .residual = residual,
        .m = 1,
        .n = lin.n,
        .k = lin.k,
        .mode = .gemv,
        .qf_pipes = qf_ptr,
        .act_quant_policy = self.act_quant_policy,
        .act_scratch = act_b,
        .act_scratch_bytes = self.act_quant_bytes,
    }, insert_barrier_before);
}

/// Encodes a linear projection for `m >= 1` rows, using `encodeLinearGemv`
/// for `m == 1` and weight-stationary bit-exact batched GEMV for `m > 1`.
pub fn encodeLinearBatched(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    lin: LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    m: u32,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    return self.encodeLinearBatchedResidual(frame, lin, x, y, null, m, insert_barrier_before);
}

pub fn encodeLinearBatchedResidual(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    lin: LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    residual: ?metal.BufferBinding,
    m: u32,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    if (m == 1) {
        return self.encodeLinearGemvResidual(frame, lin, x, y, residual, insert_barrier_before);
    }
    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
    return self.dequant_pipes.encodeLinearUnified(frame, .{
        .amf_dtype = lin.effectiveAmfDType(),
        .group_size = lin.group_size,
        .tensor_scale_per_row = lin.tensor_scale_per_row,
        .weight = lin.weight,
        .params = lin.scale_bias,
        .x = x,
        .y = y,
        .residual = residual,
        .m = m,
        .n = lin.n,
        .k = lin.k,
        .mode = .batched,
        .qf_pipes = qf_ptr,
        .act_quant_policy = self.act_quant_policy,
        .act_scratch = act_b,
        .act_scratch_bytes = self.act_quant_bytes,
    }, insert_barrier_before);
}

/// Encodes a linear projection for `m >= 1` rows, dispatching to GEMV (`m == 1`),
/// weight-stationary batched GEMV (`2 <= m < 16`), or tiled `simdgroup_float8x8`
/// GEMM (`m >= 16`, e.g. 512-token prefill chunks, `G6` / `G15`).
pub fn encodeLinearGemm(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    lin: LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    m: u32,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    return self.encodeLinearGemmWithTile(frame, lin, x, y, m, true, insert_barrier_before);
}

pub fn encodeLinearGemmWithTile(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    lin: LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    m: u32,
    wide_tile: bool,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    return self.encodeLinearGemmWithTileResidual(frame, lin, x, y, null, m, wide_tile, insert_barrier_before);
}

pub fn encodeLinearGemmWithTileResidual(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    lin: LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    residual: ?metal.BufferBinding,
    m: u32,
    wide_tile: bool,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    if (m < 16) {
        return self.encodeLinearBatchedResidual(frame, lin, x, y, residual, m, insert_barrier_before);
    }
    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
    const tile_b: ?metal.BufferBinding = if (self.qf_tile_buf) |tb| .{ .buffer = tb, .offset = 0 } else null;
    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
    return self.dequant_pipes.encodeLinearUnified(frame, .{
        .amf_dtype = lin.effectiveAmfDType(),
        .group_size = lin.group_size,
        .tensor_scale_per_row = lin.tensor_scale_per_row,
        .weight = lin.weight,
        .params = lin.scale_bias,
        .x = x,
        .y = y,
        .residual = residual,
        .m = m,
        .n = lin.n,
        .k = lin.k,
        .mode = if (wide_tile) .gemm_wide else .gemm32,
        .qf_pipes = qf_ptr,
        .tile_f16 = tile_b,
        .tile_f16_bytes = self.qf_tile_bytes,
        .act_quant_policy = self.act_quant_policy,
        .act_scratch = act_b,
        .act_scratch_bytes = self.act_quant_bytes,
    }, insert_barrier_before);
}

pub const LinearDispatchMode = enum {
    batched_gemv,
    gemm32,
    gemm_wide,
};

fn encodeLinearByModeResidual(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    lin: LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    residual: ?metal.BufferBinding,
    m: u32,
    mode: LinearDispatchMode,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    return switch (mode) {
        .batched_gemv => self.encodeLinearBatchedResidual(frame, lin, x, y, residual, m, insert_barrier_before),
        .gemm32 => self.encodeLinearGemmWithTileResidual(frame, lin, x, y, residual, m, false, insert_barrier_before),
        .gemm_wide => self.encodeLinearGemmWithTileResidual(frame, lin, x, y, residual, m, true, insert_barrier_before),
    };
}

fn qkvProjBinding(lin: LinearBinding, y: metal.BufferBinding) dequant.QkvProjBinding {
    return .{
        .dtype = dequant.weightDTypeToAmf(lin.dtype),
        .weight = lin.weight,
        .scale_bias = lin.scale_bias,
        .y = y,
        .n = lin.n,
    };
}

fn quadProjBinding(lin: LinearBinding, y: metal.BufferBinding) dequant.QuadProjBinding {
    return .{
        .dtype = lin.effectiveAmfDType(),
        .group_size = lin.group_size,
        .weight = lin.weight,
        .scale_bias = lin.scale_bias,
        .y = y,
        .n = lin.n,
        .k = lin.k,
    };
}

/// G18/C1 fused QKV helper (`ADR-0023 §1`, `ADR-0032`): dispatches
/// `ami_fused_qkv_gemv` (`m == 1`), `ami_fused_quad_gemv_batch{,16}`
/// (`2 <= m` in `.batched_gemv`, including `M = 9..16` zero-spill single weight
/// read at 0-ULP parity), or `ami_fused_qkv_gemm` (`m >= g18_qkv_gemm_min_m`)
/// when `q/k/v` share one homogeneous `DType` (and not Apple10+ NAX wide tile).
/// Strictly preserves the unfused 3-projection path on heterogeneous GSQ layers
/// or A/B disable.
pub fn encodeQkvProj(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    q_proj: LinearBinding,
    k_proj: LinearBinding,
    v_proj: LinearBinding,
    x: metal.BufferBinding,
    q_out: metal.BufferBinding,
    k_out: metal.BufferBinding,
    v_out: metal.BufferBinding,
    m: u32,
    mode: LinearDispatchMode,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    const q_amf = q_proj.effectiveAmfDType();
    const k_amf = k_proj.effectiveAmfDType();
    const v_amf = v_proj.effectiveAmfDType();
    const any_qf = dequant.usesQuantFormats(q_amf, q_proj.group_size) or
        dequant.usesQuantFormats(k_amf, k_proj.group_size) or
        dequant.usesQuantFormats(v_amf, v_proj.group_size);
    const use_nax_wide = mode == .gemm_wide and m >= 64 and self.dequant_pipes.activeBackend().isNax();
    if (self.enable_g18_fusion and !self.act_quant_policy.isEnabled() and !any_qf) {
        if (m >= 2 and (mode == .batched_gemv or m < 16)) {
            const b0 = quadProjBinding(q_proj, q_out);
            const b1 = quadProjBinding(k_proj, k_out);
            const b2 = quadProjBinding(v_proj, v_out);
            const k = q_proj.k;
            const x_align_mask: u64 = if ((k & 3) == 0) 7 else 1;
            const x_aligned = (x.offset & x_align_mask) == 0;
            if (x_aligned and dequant.canFuseQuad(
                dequant.QuadProjSpec.fromBinding(b0, k),
                dequant.QuadProjSpec.fromBinding(b1, k),
                dequant.QuadProjSpec.fromBinding(b2, k),
                null,
            )) {
                const path = self.dequant_pipes.encodeFusedQuadGemvBatch(frame, .{
                    .x = x,
                    .p0 = b0,
                    .p1 = b1,
                    .p2 = b2,
                    .p3 = null,
                    .m = m,
                    .k = k,
                    .allow_unfused_fallback = false,
                }, insert_barrier_before) catch |err| switch (err) {
                    error.HeterogeneousDType, error.UnsupportedDType => dequant.FusionPath.unfused_heterogeneous,
                    else => |e| return e,
                };
                if (path == .fused) return;
            }
        } else if (((m == 1) or (mode != .batched_gemv and m >= self.g18_qkv_gemm_min_m)) and !use_nax_wide and dequant.canFuseQkv(q_amf, k_amf, v_amf)) {
            const path = self.dequant_pipes.encodeFusedQkvGemm(frame, .{
                .x = x,
                .q = qkvProjBinding(q_proj, q_out),
                .k_proj = qkvProjBinding(k_proj, k_out),
                .v = qkvProjBinding(v_proj, v_out),
                .m = m,
                .k = q_proj.k,
                .allow_unfused_fallback = false,
            }, insert_barrier_before) catch |err| switch (err) {
                error.HeterogeneousDType, error.UnsupportedDType => dequant.FusionPath.unfused_heterogeneous,
                else => |e| return e,
            };
            if (path == .fused) return;
        }
    }
    const seq_barrier = self.act_quant_policy.isEnabled() or (any_qf and m >= 16);
    try encodeLinearByModeResidual(self, frame, q_proj, x, q_out, null, m, mode, insert_barrier_before);
    try encodeLinearByModeResidual(self, frame, k_proj, x, k_out, null, m, mode, seq_barrier);
    try encodeLinearByModeResidual(self, frame, v_proj, x, v_out, null, m, mode, seq_barrier);
}

/// G18/C1 fused dense Gate+Up+SwiGLU (`ADR-0023 §1`, `ADR-0032`) with strict
/// heterogeneous-GSQ guard. On `.batched_gemv` (`M >= 2`, including `M = 9..16`),
/// fuses Gate+Up into 2-way `ami_fused_quad_gemv_batch{,16}` + `encodeSiluMul`
/// preserving 0-ULP bit-exactness with `M = 1` GEMV.
pub fn encodeDenseGateUpAct(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    layer: LayerWeights,
    x_norm: metal.BufferBinding,
    gate_out: metal.BufferBinding,
    up_out: metal.BufferBinding,
    act_out: metal.BufferBinding,
    m: u32,
    mode: LinearDispatchMode,
    insert_barrier_before: bool,
) StepError!void {
    const g_amf = layer.dense_gate.effectiveAmfDType();
    const u_amf = layer.dense_up.effectiveAmfDType();
    const any_qf = dequant.usesQuantFormats(g_amf, layer.dense_gate.group_size) or
        dequant.usesQuantFormats(u_amf, layer.dense_up.group_size);
    const allow_fused_m = (mode != .batched_gemv and m >= self.g18_swiglu_gemm_min_m);
    if (self.enable_g18_fusion and !self.act_quant_policy.isEnabled() and !any_qf and allow_fused_m and dequant.canFuseGateUp(g_amf, u_amf)) {
        var used_fused = true;
        self.dequant_pipes.encodeDenseGateUpSwiglu(frame, .{
            .x = x_norm,
            .gate_dtype = g_amf,
            .w_gate = layer.dense_gate.weight,
            .sb_gate = layer.dense_gate.scale_bias,
            .up_dtype = u_amf,
            .w_up = layer.dense_up.weight,
            .sb_up = layer.dense_up.scale_bias,
            .y = act_out,
            .m = m,
            .n = layer.dense_gate.n,
            .k = layer.dense_gate.k,
        }, insert_barrier_before) catch |err| switch (err) {
            error.HeterogeneousDType, error.UnsupportedDType => {
                used_fused = false;
            },
            else => |e| return e,
        };
        if (used_fused) return;
    }
    var fused_batch_pair = false;
    if (self.enable_g18_fusion and !self.act_quant_policy.isEnabled() and !any_qf and mode == .batched_gemv and m >= 2) {
        const b0 = quadProjBinding(layer.dense_gate, gate_out);
        const b1 = quadProjBinding(layer.dense_up, up_out);
        const k = layer.dense_gate.k;
        const x_align_mask: u64 = if ((k & 3) == 0) 7 else 1;
        const x_aligned = (x_norm.offset & x_align_mask) == 0;
        if (x_aligned and dequant.canFuseQuad(
            dequant.QuadProjSpec.fromBinding(b0, k),
            dequant.QuadProjSpec.fromBinding(b1, k),
            null,
            null,
        )) {
            const path = self.dequant_pipes.encodeFusedQuadGemvBatch(frame, .{
                .x = x_norm,
                .p0 = b0,
                .p1 = b1,
                .p2 = null,
                .p3 = null,
                .m = m,
                .k = k,
                .allow_unfused_fallback = false,
            }, insert_barrier_before) catch |err| switch (err) {
                error.HeterogeneousDType, error.UnsupportedDType => dequant.FusionPath.unfused_heterogeneous,
                else => |e| return e,
            };
            fused_batch_pair = (path == .fused);
        }
    }
    if (!fused_batch_pair) {
        const seq_barrier = self.act_quant_policy.isEnabled() or (any_qf and m >= 16);
        try encodeLinearByModeResidual(self, frame, layer.dense_gate, x_norm, gate_out, null, m, mode, insert_barrier_before);
        try encodeLinearByModeResidual(self, frame, layer.dense_up, x_norm, up_out, null, m, mode, seq_barrier);
    }
    try self.moe_pipes.encodeSiluMul(frame, .{
        .gate = gate_out,
        .up = up_out,
        .out = act_out,
        .count = m * self.config.intermediate_size,
    }, true);
}

/// G18 fused residual epilogue + RMSNorm helper (`o_proj` -> `x += o_proj(...)` -> `rmsnorm`).
pub fn encodeProjResidualAndPostNorm(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    proj: LinearBinding,
    norm: NormBinding,
    attn_out: metal.BufferBinding,
    x: metal.BufferBinding,
    proj_out: metal.BufferBinding,
    x_norm: metal.BufferBinding,
    m: u32,
    mode: LinearDispatchMode,
    insert_barrier_before: bool,
) StepError!void {
    if (self.enable_g18_fusion and (m == 1 or m >= 64)) {
        try encodeLinearByModeResidual(self, frame, proj, attn_out, x, x, m, mode, insert_barrier_before);
    } else {
        try encodeLinearByModeResidual(self, frame, proj, attn_out, proj_out, null, m, mode, insert_barrier_before);
        try self.moe_pipes.encodeResidualAdd(frame, .{
            .x = x,
            .delta = proj_out,
            .count = m * self.config.hidden_size,
        }, true);
    }
    try self.attn_pipes.encodeRmsNorm(frame, .{
        .x = x,
        .w = norm.binding,
        .y = x_norm,
        .num_rows = m,
        .hidden_dim = self.config.hidden_size,
        .eps = self.config.rms_norm_eps,
        .w_dtype = norm.dtype,
    }, true);
}

/// G18 fused residual epilogue helper (`down_proj` -> `x += down_proj(...)`).
pub fn encodeDownResidual(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    proj: LinearBinding,
    act_in: metal.BufferBinding,
    x: metal.BufferBinding,
    proj_out: metal.BufferBinding,
    m: u32,
    mode: LinearDispatchMode,
    insert_barrier_before: bool,
) StepError!void {
    if (self.enable_g18_fusion and (m == 1 or m >= 64)) {
        try encodeLinearByModeResidual(self, frame, proj, act_in, x, x, m, mode, insert_barrier_before);
    } else {
        try encodeLinearByModeResidual(self, frame, proj, act_in, proj_out, null, m, mode, insert_barrier_before);
        try self.moe_pipes.encodeResidualAdd(frame, .{
            .x = x,
            .delta = proj_out,
            .count = m * self.config.hidden_size,
        }, true);
    }
}

/// G18 fused `ami_fused_residual_rmsnorm` (`x += delta`, `x_norm = rmsnorm(x)`)
/// for post-LoRA / ANE delta boundaries, with unfused A/B fallback.
pub fn encodeResidualThenRmsNorm(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    x: metal.BufferBinding,
    delta: metal.BufferBinding,
    norm: NormBinding,
    x_norm: metal.BufferBinding,
    m: u32,
    insert_barrier_before: bool,
) moe.EncodeError!void {
    if (self.enable_g18_fusion) {
        try self.attn_pipes.encodeFusedResidualRmsNorm(frame, .{
            .x = x,
            .delta = delta,
            .w = norm.binding,
            .x_norm = x_norm,
            .num_rows = m,
            .hidden_dim = self.config.hidden_size,
            .eps = self.config.rms_norm_eps,
            .w_dtype = norm.dtype,
        }, insert_barrier_before);
        return;
    }
    try self.moe_pipes.encodeResidualAdd(frame, .{
        .x = x,
        .delta = delta,
        .count = m * self.config.hidden_size,
    }, insert_barrier_before);
    try self.attn_pipes.encodeRmsNorm(frame, .{
        .x = x,
        .w = norm.binding,
        .y = x_norm,
        .num_rows = m,
        .hidden_dim = self.config.hidden_size,
        .eps = self.config.rms_norm_eps,
        .w_dtype = norm.dtype,
    }, true);
}

/// Dispatches one complete MoE FFN layer onto GPU: preserves the fast
/// single-dispatch path untouched for uniform legacy layers, and routes
/// multi-format `G23` (`W21`/`W22` dtypes) or `G24` `act_quant` layers
/// through `encodeMoELayerMultiFormat` with zero hot-path allocations.
pub fn encodeMoELayerDispatch(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    layer: LayerWeights,
    moe_args: moe.MoELayerArgs,
    insert_barrier_before: bool,
) moe.EncodeError!void {
    var resolved_args = moe_args;
    const router_uses_qf = (layer.router_layout != .sme2_panel64) and
        dequant.usesQuantFormats(layer.router_amf_dtype, layer.router_group_size);
    if (router_uses_qf) {
        // Only replace the router when caller passed `layer.router` (not pre-computed SME2 `.logits`).
        if (resolved_args.router != .logits or layer.router_weight != null) {
            if (resolved_args.router != .logits) {
                const qfp = if (self.qf_pipes) |*p| p else return error.PipelineNotInitialized;
                const r_dt = quant_formats.DType.fromAmf(layer.router_amf_dtype) orelse return error.InvalidArgument;
                resolved_args.router = .{ .quant_format = .{
                    .dtype = r_dt,
                    .group_size = layer.router_group_size,
                    .tensor_scale_per_row = layer.router_tensor_scale_per_row,
                    .qweight = layer.router_weight orelse return error.InvalidArgument,
                    .params = layer.router_params,
                    .qf_pipes = qfp,
                } };
            }
        }
    }
    if (layer.uses_quant_formats_moe or self.act_quant_policy.isEnabled() or router_uses_qf) {
        const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
        const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
        return self.moe_pipes.encodeMoELayerMultiFormat(frame, .{
            .base = resolved_args,
            .is_heterogeneous = layer.is_heterogeneous_moe,
            .expert_schemes = if (layer.is_heterogeneous_moe) layer.expert_schemes_bind else null,
            .scheme_counts = layer.expert_scheme_counts,
            .scheme_descs = layer.expert_scheme_descs,
            .qf_pipes = qf_ptr,
            .act_quant_policy = self.act_quant_policy,
            .act_scratch = act_b,
            .act_scratch_bytes = self.act_quant_bytes,
        }, insert_barrier_before);
    }
    if (layer.is_heterogeneous_moe) {
        try self.moe_pipes.encodeMoELayerHetero(frame, .{
            .base = resolved_args,
            .expert_schemes = layer.expert_schemes_bind,
            .scheme_counts = layer.expert_scheme_counts,
        }, insert_barrier_before);
    } else {
        switch (layer.expert_dtype) {
            .q2_affine => try self.moe_pipes.encodeMoELayer(frame, .q2, resolved_args, insert_barrier_before),
            .q3_affine => try self.moe_pipes.encodeMoELayer(frame, .q3, resolved_args, insert_barrier_before),
            .q4_affine => try self.moe_pipes.encodeMoELayer(frame, .q4, resolved_args, insert_barrier_before),
            .f16 => try self.moe_pipes.encodeMoELayerFloat(frame, .f16, resolved_args, insert_barrier_before),
            .bf16 => try self.moe_pipes.encodeMoELayerFloat(frame, .bf16, resolved_args, insert_barrier_before),
        }
    }
}

/// Unified embedding lookup supporting both legacy GPU `encodeEmbedLookup`
/// (`f16`/`bf16`/`q2..q4` g64) and any `W21`/`W22` quantized embedding table
/// (`q2..q8`, `fp8`, `mxfp8`, `nvfp4`, and all 23 GGUF block formats).
pub fn encodeEmbedLookupUnified(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    args: moe.EmbedLookupArgs,
    host_token_ids: ?[]const u32,
    host_out_f16: ?[]f16,
    insert_barrier_before: bool,
) moe.EncodeError!void {
    const emb_amf = self.embed.effectiveAmfDType();
    if (!dequant.usesQuantFormats(emb_amf, self.embed.group_size)) {
        return self.moe_pipes.encodeEmbedLookup(frame, self.embed.dtype, args, insert_barrier_before);
    }
    const qf_dt = quant_formats.DType.fromAmf(emb_amf) orelse return error.InvalidArgument;
    switch (args.tokens) {
        .token_id => |tok| {
            const qf = if (self.qf_pipes) |*qfp| qfp else return error.PipelineNotInitialized;
            try qf.encodeDequantTileF16(frame, qf_dt, self.embed.group_size, .{
                .qweight = self.embed.weight,
                .params = self.embed.scale_bias,
                .dst_f16 = args.out,
                .n_total = self.embed.n,
                .k_total = self.embed.k,
                .tile_n_start = tok,
                .tile_n = 1,
                .tile_k_start = 0,
                .tile_k = self.embed.k,
                .tensor_scale_per_row = self.embed.tensor_scale_per_row,
            }, insert_barrier_before);
        },
        .token_ids => {
            if (host_token_ids != null and host_out_f16 != null and self.embed_dequant_f32 != null) {
                const tids = host_token_ids.?[0..args.m];
                const dst_f16 = host_out_f16.?;
                const tmp_f32 = self.embed_dequant_f32.?;
                const h: usize = self.embed.k;
                const p_bytes: []const u8 = self.embed.scale_bias_host orelse &.{};
                for (tids, 0..) |tok, r| {
                    quant_formats.dequantRowCpuRef(
                        qf_dt,
                        self.embed.group_size,
                        self.embed.weight_host,
                        p_bytes,
                        tok,
                        self.embed.n,
                        h,
                        tmp_f32,
                    ) catch return error.InvalidArgument;
                    const row_out = dst_f16[r * h ..][0..h];
                    for (0..h) |j| row_out[j] = @floatCast(tmp_f32[j]);
                }
                return;
            }
            if (host_token_ids) |tids_full| {
                const qf = if (self.qf_pipes) |*qfp| qfp else return error.PipelineNotInitialized;
                const h: u64 = self.embed.k;
                for (tids_full[0..args.m], 0..) |tok, r| {
                    try qf.encodeDequantTileF16(frame, qf_dt, self.embed.group_size, .{
                        .qweight = self.embed.weight,
                        .params = self.embed.scale_bias,
                        .dst_f16 = .{
                            .buffer = args.out.buffer,
                            .offset = args.out.offset + @as(u64, r) * h * @sizeOf(f16),
                        },
                        .n_total = self.embed.n,
                        .k_total = self.embed.k,
                        .tile_n_start = tok,
                        .tile_n = 1,
                        .tile_k_start = 0,
                        .tile_k = self.embed.k,
                        .tensor_scale_per_row = self.embed.tensor_scale_per_row,
                    }, if (r == 0) insert_barrier_before else false);
                }
                return;
            }
            return error.InvalidArgument;
        },
    }
}

pub fn matchesAuxTap(self: *const Qwen3Model, layer_idx: usize) bool {
    if (!self.enable_feature_taps) return false;
    for (self.aux_layer_ids) |tap_l| {
        if (layer_idx == tap_l) return true;
    }
    return false;
}

pub fn encodeAuxTapIfMatched(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    layer_idx: usize,
    num_nodes: u32,
) moe.EncodeError!void {
    if (!self.enable_feature_taps) return;
    const h = self.config.hidden_size;
    var barrier = true;
    for (self.aux_layer_ids, 0..) |tap_l, slot| {
        if (layer_idx == tap_l) {
            try self.moe_pipes.encodeCopyStrided(frame, .{
                .src = self.x_bind,
                .dst = self.aux_concat_bind,
                .num_rows = num_nodes,
                .copy_cols = h,
                .src_stride = h,
                .src_col_off = 0,
                .dst_stride = 3 * h,
                .dst_col_off = @as(u32, @intCast(slot)) * h,
            }, barrier);
            barrier = false;
        }
    }
}

fn runStep(self: *Qwen3Model, token_id: u32, pos: u32, skip_lm_head: bool) StepError!u32 {
    if (token_id >= self.config.vocab_size) return error.TokenOutOfRange;
    if (pos >= self.max_seq_len) return error.PositionOutOfRange;
    try config_loader.retireBeforeWritePos(self, pos);
    if (self.hasActiveLora()) {
        return sme2_lora.runStepWithLora(self, token_id, pos, skip_lm_head);
    }
    if (self.has_sme2_weights) {
        return sme2_lora.runStepHeterogeneous(self, token_id, pos, skip_lm_head);
    }
    if (self.imatrix_collector) |ic| {
        return runStepImatrix(self, ic, token_id, pos, skip_lm_head);
    }
    if (self.cold_rt != null) {
        return runStepCold(self, token_id, pos, skip_lm_head);
    }

    const cur_seq_len: u32 = pos + 1;
    const chunk_idx: usize = @intCast(pos / self.chunk_tokens);

    // Encode embedding lookup + all transformer layers + optional head into
    // ONE reusable Metal 4 command buffer with zero CPU copies or heap allocs.
    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();

    try encodeStepInitialInput(self, &frame, token_id, false);

    for (self.layers, 0..) |layer, l| {
        // input_layernorm: x -> x_norm (waits on embed lookup or prior layer)
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.x_bind,
            .w = layer.input_layernorm.binding,
            .y = self.x_norm_bind,
            .num_rows = 1,
            .hidden_dim = self.config.hidden_size,
            .eps = self.config.rms_norm_eps,
            .w_dtype = layer.input_layernorm.dtype,
        }, true);

        // q_proj, k_proj, v_proj (G18 fused homogeneous QKV GEMV fast path + heterogeneous GSQ guard).
        try self.encodeQkvProj(&frame, layer.q_proj, layer.k_proj, layer.v_proj, self.x_norm_bind, self.q_bind, self.k_bind, self.v_bind, 1, .batched_gemv, true);

        // QK-Norm + RoPE / 3D M-RoPE + RGBA16Float IOSurface KV-tile write.
        try encodeStepQkNormRopeKvWrite(self, &frame, layer, l, chunk_idx, pos, true);

        // GQA decode attention over committed IOSurface (and retired q8) KV tiles.
        try encodeLayerGqaDecode(self, &frame, l, cur_seq_len, true);

        // o_proj + residual add + post_attention_layernorm (G18 residual epilogue when enabled).
        try encodeProjResidualAndPostNorm(
            self,
            &frame,
            layer.o_proj,
            layer.post_attention_layernorm,
            self.attn_out_bind,
            self.x_bind,
            self.proj_out_bind,
            self.x_norm_bind,
            1,
            .batched_gemv,
            true,
        );

        // FFN + residual add into x.
        switch (self.config.arch) {
            .qwen3_moe => {
                var layer_ws = self.moe_ws.?;
                if (self.router_trace_enabled) {
                    layer_ws.scratch_topk_experts_off = self.router_trace_base_off + @as(u64, l) * 64;
                }
                const moe_args: moe.MoELayerArgs = .{
                    .x = self.x_norm_bind,
                    .router = layer.router,
                    .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                    .expert_table = layer.expert_table,
                    .workspace = &layer_ws,
                    .workspace_buf = self.scratch_buf,
                    .residual = self.x_bind,
                    .out = self.x_bind,
                    .m = 1,
                    .num_experts = self.config.num_experts,
                    .top_k = self.config.num_experts_per_tok,
                    .hidden_size = self.config.hidden_size,
                    .intermediate_size = self.config.moe_intermediate_size,
                    .norm_topk_prob = self.config.norm_topk_prob,
                };
                try self.encodeMoELayerDispatch(&frame, layer, moe_args, true);
            },
            .qwen3_dense => {
                try encodeDenseGateUpAct(
                    self,
                    &frame,
                    layer,
                    self.x_norm_bind,
                    self.dense_gate_bind,
                    self.dense_up_bind,
                    self.dense_act_bind,
                    1,
                    .batched_gemv,
                    true,
                );
                try encodeDownResidual(
                    self,
                    &frame,
                    layer.dense_down,
                    self.dense_act_bind,
                    self.x_bind,
                    self.proj_out_bind,
                    1,
                    .batched_gemv,
                    true,
                );
            },
        }

        try encodeAuxTapIfMatched(self, &frame, l, 1);
    }

    if (!skip_lm_head) {
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.x_bind,
            .w = self.final_norm.binding,
            .y = self.x_norm_bind,
            .num_rows = 1,
            .hidden_dim = self.config.hidden_size,
            .eps = self.config.rms_norm_eps,
            .w_dtype = self.final_norm.dtype,
        }, true);
        try self.encodeLinearGemv(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, true);
        try self.moe_pipes.encodeArgmax(&frame, .{
            .logits = self.logits_bind,
            .out_token_id = self.out_token_id_bind,
            .vocab_size = self.config.vocab_size,
        }, true);
    }

    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);
    self.seq_len = cur_seq_len;
    if (!skip_lm_head) self.last_logits_row = 0;
    return if (skip_lm_head) 0 else self.out_token_id_host.*;
}

/// Offline `W35` calibration single-token forward pass for `Qwen3Model` (both dense
/// and MoE, all-wired or cold-expert). Preserves exact numerical parity with `runStep`
/// while synchronizing at per-sublayer boundaries to record `attn_in`, `attn_o_in`,
/// `ffn_in`, `dense_down_in` / MoE routed activations, and `lm_head_in`.
fn runStepImatrix(
    self: *Qwen3Model,
    ic: *imatrix_mod.ImatrixCollector,
    token_id: u32,
    pos: u32,
    skip_lm_head: bool,
) StepError!u32 {
    const cur_seq_len: u32 = pos + 1;
    const chunk_idx: usize = @intCast(pos / self.chunk_tokens);
    const h = self.config.hidden_size;

    defer if (self.cold_rt) |crt| crt.expert_cache.releasePins();

    for (self.layers, 0..) |layer, l| {
        // 1. Embed (layer 0) + input_layernorm + QKV + QK-Norm/RoPE/KV-write + GQA decode.
        {
            var frame = try self.compute.beginFrame(self.timeout_ms);
            errdefer frame.abort();
            if (l == 0) {
                try encodeStepInitialInput(self, &frame, token_id, false);
            }
            try self.attn_pipes.encodeRmsNorm(&frame, .{
                .x = self.x_bind,
                .w = layer.input_layernorm.binding,
                .y = self.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
            }, l == 0);
            try self.encodeQkvProj(&frame, layer.q_proj, layer.k_proj, layer.v_proj, self.x_norm_bind, self.q_bind, self.k_bind, self.v_bind, 1, .batched_gemv, true);
            try encodeStepQkNormRopeKvWrite(self, &frame, layer, l, chunk_idx, pos, true);
            try encodeLayerGqaDecode(self, &frame, l, cur_seq_len, true);
            const sig = try frame.commit();
            try self.compute.wait(sig, self.timeout_ms);
        }
        ic.recordAttnIn(l, self.x_norm_host, 1);
        ic.recordAttnOIn(l, self.attn_out_host, 1);

        // 2. o_proj + residual + post_attention_layernorm + FFN / MoE.
        switch (self.config.arch) {
            .qwen3_dense => {
                {
                    var frame = try self.compute.beginFrame(self.timeout_ms);
                    errdefer frame.abort();
                    try encodeProjResidualAndPostNorm(
                        self,
                        &frame,
                        layer.o_proj,
                        layer.post_attention_layernorm,
                        self.attn_out_bind,
                        self.x_bind,
                        self.proj_out_bind,
                        self.x_norm_bind,
                        1,
                        .batched_gemv,
                        false,
                    );
                    try encodeDenseGateUpAct(
                        self,
                        &frame,
                        layer,
                        self.x_norm_bind,
                        self.dense_gate_bind,
                        self.dense_up_bind,
                        self.dense_act_bind,
                        1,
                        .batched_gemv,
                        true,
                    );
                    try encodeDownResidual(
                        self,
                        &frame,
                        layer.dense_down,
                        self.dense_act_bind,
                        self.x_bind,
                        self.proj_out_bind,
                        1,
                        .batched_gemv,
                        true,
                    );
                    try encodeAuxTapIfMatched(self, &frame, l, 1);
                    const sig = try frame.commit();
                    try self.compute.wait(sig, self.timeout_ms);
                }
                ic.recordFfnIn(l, self.x_norm_host, 1);
                ic.recordDenseDownIn(l, self.dense_act_host, 1);
            },
            .qwen3_moe => {
                if (self.cold_rt) |crt| {
                    const ws = &(self.moe_ws.?);
                    {
                        var frame = try self.compute.beginFrame(self.timeout_ms);
                        errdefer frame.abort();
                        try encodeProjResidualAndPostNorm(
                            self,
                            &frame,
                            layer.o_proj,
                            layer.post_attention_layernorm,
                            self.attn_out_bind,
                            self.x_bind,
                            self.proj_out_bind,
                            self.x_norm_bind,
                            1,
                            .batched_gemv,
                            false,
                        );
                        try encodeLayerRouter(self, &frame, l, ws, self.scratch_buf, self.x_norm_bind, 1, true);
                        const sig = try frame.commit();
                        try self.compute.wait(sig, self.timeout_ms);
                    }
                    ic.recordFfnIn(l, self.x_norm_host, 1);

                    // `prepareColdLayerExperts` also records Pass 1 routed experts if multi-shard mixed hot+cold.
                    const prep = try prepareColdLayerExperts(self, crt, l, ws, self.scratch_buf, self.x_norm_bind, 1);
                    if (self.router_trace_enabled) {
                        const tk: usize = self.config.num_experts_per_tok;
                        @memcpy(self.router_trace_host[l * moe.MAX_TOP_K ..][0..tk], ws.scratch_topk_experts[0..tk]);
                    }
                    {
                        var frame = try self.compute.beginFrame(self.timeout_ms);
                        errdefer frame.abort();
                        try encodeMoEGateUpDown(self, &frame, l, prep.weights_buf, ws, self.scratch_buf, self.x_norm_bind, 1, false);
                        try self.moe_pipes.encodeReduce(&frame, .{
                            .workspace = ws,
                            .workspace_buf = self.scratch_buf,
                            .residual = self.x_bind,
                            .out = self.x_bind,
                            .m = 1,
                            .hidden_size = h,
                            .top_k = self.config.num_experts_per_tok,
                        }, true);
                        try encodeAuxTapIfMatched(self, &frame, l, 1);
                        const sig = try frame.commit();
                        try self.compute.wait(sig, self.timeout_ms);
                    }
                    crt.expert_cache.releasePins();
                    const num_u: usize = ws.schedule_header.num_unique_experts;
                    if (num_u > 0) {
                        ic.recordMoeRouted(
                            l,
                            self.x_norm_host,
                            1,
                            ws.unique_experts[0..num_u],
                            ws.expert_token_offsets[0 .. num_u + 1],
                            ws.token_indices,
                            ws.inter,
                        );
                    }
                } else {
                    var layer_ws = self.moe_ws.?;
                    if (self.router_trace_enabled) {
                        layer_ws.scratch_topk_experts_off = self.router_trace_base_off + @as(u64, l) * 64;
                    }
                    {
                        var frame = try self.compute.beginFrame(self.timeout_ms);
                        errdefer frame.abort();
                        try encodeProjResidualAndPostNorm(
                            self,
                            &frame,
                            layer.o_proj,
                            layer.post_attention_layernorm,
                            self.attn_out_bind,
                            self.x_bind,
                            self.proj_out_bind,
                            self.x_norm_bind,
                            1,
                            .batched_gemv,
                            false,
                        );
                        const moe_args: moe.MoELayerArgs = .{
                            .x = self.x_norm_bind,
                            .router = layer.router,
                            .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                            .expert_table = layer.expert_table,
                            .workspace = &layer_ws,
                            .workspace_buf = self.scratch_buf,
                            .residual = self.x_bind,
                            .out = self.x_bind,
                            .m = 1,
                            .num_experts = self.config.num_experts,
                            .top_k = self.config.num_experts_per_tok,
                            .hidden_size = h,
                            .intermediate_size = self.config.moe_intermediate_size,
                            .norm_topk_prob = self.config.norm_topk_prob,
                        };
                        try self.encodeMoELayerDispatch(&frame, layer, moe_args, true);
                        try encodeAuxTapIfMatched(self, &frame, l, 1);
                        const sig = try frame.commit();
                        try self.compute.wait(sig, self.timeout_ms);
                    }
                    ic.recordFfnIn(l, self.x_norm_host, 1);
                    const num_u: usize = layer_ws.schedule_header.num_unique_experts;
                    if (num_u > 0) {
                        ic.recordMoeRouted(
                            l,
                            self.x_norm_host,
                            1,
                            layer_ws.unique_experts[0..num_u],
                            layer_ws.expert_token_offsets[0 .. num_u + 1],
                            layer_ws.token_indices,
                            layer_ws.inter,
                        );
                    }
                }
            },
        }
    }

    if (!skip_lm_head) {
        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.x_bind,
            .w = self.final_norm.binding,
            .y = self.x_norm_bind,
            .num_rows = 1,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = self.final_norm.dtype,
        }, false);
        try self.encodeLinearGemv(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, true);
        try self.moe_pipes.encodeArgmax(&frame, .{
            .logits = self.logits_bind,
            .out_token_id = self.out_token_id_bind,
            .vocab_size = self.config.vocab_size,
        }, true);
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
        ic.recordLmHeadIn(self.x_norm_host, 1);
    }

    self.seq_len = cur_seq_len;
    if (!skip_lm_head) self.last_logits_row = 0;
    return if (skip_lm_head) 0 else self.out_token_id_host.*;
}

/// Executes one batched `M`-node speculative tree verification forward pass
/// inside a single reusable Metal 4 command buffer (G5), writing temporary
/// rotated K/V rows into per-layer scratch buffers without mutating committed
/// IOSurface `KvTile`s until `commitTreeKv` is called. Zero dynamic heap alloc.
pub fn verifyTree(
    self: *Qwen3Model,
    token_ids: []const u32,
    positions: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
    compute_logits: bool,
) StepError!VerifyTreeResult {
    if (self.has_sme2_weights) {
        return sme2_lora.verifyTreeHeterogeneous(self, token_ids, positions, ancestor_masks, base_pos, compute_logits);
    }
    if (self.cold_rt != null) {
        return verifyTreeCold(self, token_ids, positions, ancestor_masks, base_pos, compute_logits);
    }
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (token_ids.len == 0 or token_ids.len != positions.len or token_ids.len != ancestor_masks.len) {
        return error.InvalidArgument;
    }
    if (token_ids.len > self.max_tree_nodes) return error.TreeTooLarge;
    if (base_pos > self.max_seq_len) return error.PositionOutOfRange;

    const m: u32 = @intCast(token_ids.len);
    for (0..m) |i| {
        if (token_ids[i] >= self.config.vocab_size) return error.TokenOutOfRange;
        if (positions[i] >= self.max_seq_len) return error.PositionOutOfRange;
    }
    @memcpy(self.tree_token_ids_host[0..m], token_ids);
    @memcpy(self.tree_positions_host[0..m], positions);
    @memcpy(self.tree_ancestor_masks_host[0..m], ancestor_masks);

    const h = self.config.hidden_size;

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();

    try self.encodeEmbedLookupUnified(&frame, .{
        .weight = self.embed.weight,
        .scale_bias = self.embed.scale_bias,
        .tokens = .{ .token_ids = self.tree_token_ids_bind },
        .out = self.x_bind,
        .m = m,
        .vocab_size = self.config.vocab_size,
        .hidden_size = h,
    }, self.tree_token_ids_host, self.x_host, false);

    for (self.layers, 0..) |layer, l| {
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.x_bind,
            .w = layer.input_layernorm.binding,
            .y = self.x_norm_bind,
            .num_rows = m,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = layer.input_layernorm.dtype,
        }, true);

        try self.encodeQkvProj(&frame, layer.q_proj, layer.k_proj, layer.v_proj, self.x_norm_bind, self.q_bind, self.k_bind, self.v_bind, m, .batched_gemv, true);

        const k_tree_bind = treeKBinding(self, l);
        const v_tree_bind = treeVBinding(self, l);
        try self.attn_pipes.encodeTreeQkNormRope(&frame, .{
            .q = self.q_bind,
            .k = self.k_bind,
            .v = self.v_bind,
            .q_norm = layer.q_norm,
            .k_norm = layer.k_norm,
            .positions = self.tree_positions_bind,
            .k_tree_out = k_tree_bind,
            .v_tree_out = v_tree_bind,
            .num_nodes = m,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .rms_eps = self.config.rms_norm_eps,
            .rope_theta = self.config.rope_theta,
            .norm_dtype = layer.qk_norm_dtype,
        }, true);

        try encodeLayerGqaTreeVerify(self, &frame, l, m, base_pos, k_tree_bind, v_tree_bind, true);

        try encodeProjResidualAndPostNorm(
            self,
            &frame,
            layer.o_proj,
            layer.post_attention_layernorm,
            self.attn_out_bind,
            self.x_bind,
            self.proj_out_bind,
            self.x_norm_bind,
            m,
            .batched_gemv,
            true,
        );

        switch (self.config.arch) {
            .qwen3_moe => {
                // Use per-layer ScheduleHeader offset so all layers' unique active
                // expert counts remain readable after the single command buffer completes.
                var layer_ws = self.moe_ws.?;
                layer_ws.schedule_header_off = self.layer_sched_hdr_base_off + @as(u64, l) * 64;
                const moe_args: moe.MoELayerArgs = .{
                    .x = self.x_norm_bind,
                    .router = layer.router,
                    .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                    .expert_table = layer.expert_table,
                    .workspace = &layer_ws,
                    .workspace_buf = self.scratch_buf,
                    .residual = self.x_bind,
                    .out = self.x_bind,
                    .m = m,
                    .num_experts = self.config.num_experts,
                    .top_k = self.config.num_experts_per_tok,
                    .hidden_size = h,
                    .intermediate_size = self.config.moe_intermediate_size,
                    .norm_topk_prob = self.config.norm_topk_prob,
                };
                try self.encodeMoELayerDispatch(&frame, layer, moe_args, true);
            },
            .qwen3_dense => {
                try encodeDenseGateUpAct(
                    self,
                    &frame,
                    layer,
                    self.x_norm_bind,
                    self.dense_gate_bind,
                    self.dense_up_bind,
                    self.dense_act_bind,
                    m,
                    .batched_gemv,
                    true,
                );
                try encodeDownResidual(
                    self,
                    &frame,
                    layer.dense_down,
                    self.dense_act_bind,
                    self.x_bind,
                    self.proj_out_bind,
                    m,
                    .batched_gemv,
                    true,
                );
            },
        }

        try encodeAuxTapIfMatched(self, &frame, l, m);
    }

    if (compute_logits) {
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.x_bind,
            .w = self.final_norm.binding,
            .y = self.x_norm_bind,
            .num_rows = m,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = self.final_norm.dtype,
        }, true);
        try self.encodeLinearBatched(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, m, true);
        try self.moe_pipes.encodeArgmaxRows(&frame, .{
            .logits = self.logits_bind,
            .out_token_ids = self.out_token_id_bind,
            .num_rows = m,
            .vocab_size = self.config.vocab_size,
            .logits_dtype = .f16,
        }, true);
    }

    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);
    if (compute_logits) self.last_logits_row = @as(usize, m) - 1;

    var total_unique: u64 = 0;
    if (self.config.arch == .qwen3_moe) {
        for (0..self.layers.len) |l| {
            const hdr: *const moe.ScheduleHeader = @ptrCast(@alignCast(self.layer_sched_hdr_raw.ptr + l * 64));
            total_unique += hdr.num_unique_experts;
        }
    }
    const avg_unique: f64 = if (self.config.arch == .qwen3_moe)
        @as(f64, @floatFromInt(total_unique)) / @as(f64, @floatFromInt(self.layers.len))
    else
        0.0;

    const kv_per_layer: u64 =
        2 * @as(u64, self.config.num_key_value_heads) * (@as(u64, base_pos) + m) * self.config.head_dim * @sizeOf(f16);
    const kv_total: u64 = @as(u64, self.config.num_hidden_layers) * kv_per_layer;
    const head_bytes: u64 = if (compute_logits)
        @as(u64, m) * self.embed_row_alg_bytes + (self.global_head_bytes - self.embed_row_alg_bytes)
    else
        @as(u64, m) * self.embed_row_alg_bytes;
    const layer_weight_bytes: u64 = if (self.config.arch == .qwen3_moe)
        self.total_layers_non_expert_bytes + total_unique * self.single_expert_bytes
    else
        self.total_layers_static_bytes;

    return .{
        .num_nodes = m,
        .argmax_tokens = self.out_token_ids_host[0..m],
        .logits_f16 = self.logits_host[0 .. @as(usize, m) * self.config.vocab_size],
        .total_unique_experts = total_unique,
        .avg_unique_experts_per_layer = avg_unique,
        .actual_bytes_moved = layer_weight_bytes + kv_total + head_bytes,
    };
}

/// Commits ONLY the `accepted_nodes` KV rows from the most recent `verifyTree`
/// pass into committed IOSurface `RGBA16Float` `KvTile`s at sequence positions
/// `base_pos .. base_pos + accepted_nodes.len`, handling chunk boundaries cleanly,
/// and gathers accepted target feature taps (`accepted_aux_bind`, `accepted_top_bind`)
/// in the same Metal 4 command buffer. Zero dynamic heap allocation.
pub fn commitTreeKv(
    self: *Qwen3Model,
    base_pos: u32,
    accepted_nodes: []const u16,
) StepError!void {
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (accepted_nodes.len == 0 or accepted_nodes.len > self.max_tree_nodes) return error.InvalidArgument;
    const accepted_count: u32 = @intCast(accepted_nodes.len);
    if (@as(u64, base_pos) + accepted_count > self.max_seq_len) return error.PositionOutOfRange;

    for (accepted_nodes, 0..) |node_idx, i| {
        if (node_idx >= self.max_tree_nodes) return error.InvalidArgument;
        self.tree_accepted_nodes_host[i] = node_idx;
    }
    try config_loader.retireBeforeCommitRange(self, base_pos, accepted_count);

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();

    // Commit accepted K/V rows per layer; loop handles even tiny test chunk sizes
    // where `accepted_count` might span >2 chunks (for 512-token chunks it runs once).
    var first_dispatch = true;
    var offset: u32 = 0;
    while (offset < accepted_count) {
        const cur_base = base_pos + offset;
        const chunk0: u32 = cur_base / self.chunk_tokens;
        const max_end_in_two_chunks: u32 = (chunk0 + 2) * self.chunk_tokens;
        const remain = accepted_count - offset;
        const take: u32 = @min(remain, max_end_in_two_chunks - cur_base);
        const crosses = ((cur_base + take - 1) / self.chunk_tokens) > chunk0;

        for (0..self.layers.len) |l| {
            const t0 = kvTileAt(self, l, @intCast(chunk0));
            const t1 = if (crosses) kvTileAt(self, l, @intCast(chunk0 + 1)) else null;
            try self.attn_pipes.encodeKvTreeCommit(&frame, .{
                .k_tree = treeKBinding(self, l),
                .v_tree = treeVBinding(self, l),
                .accepted_nodes = .{ .inline_u16 = accepted_nodes[offset .. offset + take] },
                .accepted_count = take,
                .k_tile0 = t0.k,
                .v_tile0 = t0.v,
                .k_tile1 = if (t1) |p| p.k else null,
                .v_tile1 = if (t1) |p| p.v else null,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .base_pos = cur_base,
                .chunk_tokens = self.chunk_tokens,
            }, !first_dispatch);
            first_dispatch = false;
        }
        offset += take;
    }

    if (self.enable_feature_taps) {
        const h = self.config.hidden_size;
        try self.moe_pipes.encodeGatherRows(&frame, .{
            .src = self.aux_concat_bind,
            .indices = self.tree_accepted_nodes_bind,
            .dst = self.accepted_aux_bind,
            .count = accepted_count,
            .row_elems = 3 * h,
        }, false);
        try self.moe_pipes.encodeGatherRows(&frame, .{
            .src = self.x_bind,
            .indices = self.tree_accepted_nodes_bind,
            .dst = self.accepted_top_bind,
            .count = accepted_count,
            .row_elems = h,
        }, false);
    }

    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);
    self.seq_len = base_pos + accepted_count;
    try config_loader.retireExcessCompletedChunks(self);
}

/// Executes one wide-chunk (`1 <= tokens.len <= wide_prefill_max_tokens`) GPU
/// causal prefill pass (`G15` + `P0-B1`, ADR-0020): `64x64` wide GEMM, direct
/// bindless `KvTilePair` write (`0` `tree_k`/`tree_v -> commitTreeKv` copy),
/// block-tiled causal FlashAttention-2 skipping upper-triangular KV blocks,
/// wide `MoeWorkspace`, and lossless `prompt_tail` final-layer compute pruning.
fn prefillWideChunk(
    self: *Qwen3Model,
    tokens: []const u32,
    start_pos: u32,
    is_final_chunk: bool,
    compute_logits: bool,
    preserve_all_top_hidden: bool,
) StepError!u32 {
    const m: u32 = @intCast(tokens.len);
    if (m == 0 or m > self.wide_prefill_max_tokens) return error.InvalidArgument;
    if (@as(u64, start_pos) + m > self.max_seq_len) return error.PositionOutOfRange;
    for (tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }
    try config_loader.retireBeforeCommitRange(self, start_pos, m);

    if (self.hasActiveLora()) {
        return sme2_lora.prefillWideChunkWithLora(self, tokens, start_pos, is_final_chunk, compute_logits, preserve_all_top_hidden);
    }

    @memcpy(self.wp_token_ids_host[0..m], tokens);
    const h = self.config.hidden_size;
    const q_dim = self.config.num_attention_heads * self.config.head_dim;
    const kv_dim = self.config.num_key_value_heads * self.config.head_dim;
    const last_l: usize = self.layers.len - 1;
    const aux_needs_last_layer = self.enable_feature_taps and
        (self.aux_layer_ids[0] == last_l or self.aux_layer_ids[1] == last_l or self.aux_layer_ids[2] == last_l);
    const allow_tail_prune = self.enable_prompt_tail_pruning and !self.compute_all_logits and
        !preserve_all_top_hidden and !aux_needs_last_layer;
    const prune_non_final_last = allow_tail_prune and (!is_final_chunk or !compute_logits);
    const prune_final_last_to_m1 = allow_tail_prune and is_final_chunk and compute_logits and (m > 1);

    const has_retired = (self.retired_kv_pool != null and self.num_retired_chunks > 0);
    const rpool_bind: ?metal.BufferBinding = if (has_retired) self.retired_kv_pool.?.binding(self.scratch_buf) else null;
    const ret_plane_stride: u32 = if (has_retired) self.retired_kv_pool.?.plane_stride_bytes else 0;
    const ret_chunk_stride: u32 = if (has_retired) self.retired_kv_pool.?.chunk_stride_bytes else 0;
    const kv_len_after: u32 = start_pos + m;

    defer if (self.cold_rt) |crt| crt.expert_cache.releasePins();
    var frame = try self.compute.beginFrame(self.timeout_ms);
    var frame_active = true;
    errdefer if (frame_active) frame.abort();

    try self.encodeEmbedLookupUnified(&frame, .{
        .weight = self.embed.weight,
        .scale_bias = self.embed.scale_bias,
        .tokens = .{ .token_ids = self.wp_token_ids_bind },
        .out = self.wp_x_bind,
        .m = m,
        .vocab_size = self.config.vocab_size,
        .hidden_size = h,
    }, self.wp_token_ids_host, self.wp_x_host, false);

    for (self.layers, 0..) |layer, l| {
        const is_last_layer = (l == last_l);
        const skip_last_rest = is_last_layer and prune_non_final_last;
        const tail_m1_last = is_last_layer and prune_final_last_to_m1;

        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.wp_x_bind,
            .w = layer.input_layernorm.binding,
            .y = self.wp_x_norm_bind,
            .num_rows = m,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = layer.input_layernorm.dtype,
        }, true);

        if (skip_last_rest) {
            // P0-B1 non-final chunk at L-1: project K/V only, write KvTiles, and stop!
            try self.encodeLinearGemmWithTile(&frame, layer.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, true);
            try self.encodeLinearGemmWithTile(&frame, layer.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
            try self.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                .q = self.wp_q_bind,
                .k = self.wp_k_bind,
                .v = self.wp_v_bind,
                .q_norm = layer.q_norm,
                .k_norm = layer.k_norm,
                .kv_tiles = layer.kv_tiles_binding,
                .num_tokens = m,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .start_pos = start_pos,
                .chunk_tokens = self.chunk_tokens,
                .num_retired_chunks = self.num_retired_chunks,
                .kv_only = true,
                .rms_eps = self.config.rms_norm_eps,
                .rope_theta = self.config.rope_theta,
                .norm_dtype = layer.qk_norm_dtype,
            }, true);
            break;
        }

        const last_x_bind: metal.BufferBinding = .{
            .buffer = self.scratch_buf,
            .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
        };
        const last_x_norm_bind: metal.BufferBinding = .{
            .buffer = self.scratch_buf,
            .offset = self.wp_x_norm_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
        };

        if (tail_m1_last) {
            // P0-B1 final chunk at L-1: write all `m` tokens' K/V, project Q for M=1 (last token),
            // and run FlashAttn + O_proj + FFN as M=1 GEMV.
            try self.encodeLinearGemmWithTile(&frame, layer.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, true);
            try self.encodeLinearGemmWithTile(&frame, layer.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
            try self.encodeLinearGemv(&frame, layer.q_proj, last_x_norm_bind, self.wp_q_bind, false);

            try self.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                .q = self.wp_q_bind,
                .k = self.wp_k_bind,
                .v = self.wp_v_bind,
                .q_norm = layer.q_norm,
                .k_norm = layer.k_norm,
                .kv_tiles = layer.kv_tiles_binding,
                .num_tokens = m - 1,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .start_pos = start_pos,
                .chunk_tokens = self.chunk_tokens,
                .num_retired_chunks = self.num_retired_chunks,
                .kv_only = true,
                .rms_eps = self.config.rms_norm_eps,
                .rope_theta = self.config.rope_theta,
                .norm_dtype = layer.qk_norm_dtype,
            }, true);
            const last_k_bind: metal.BufferBinding = .{
                .buffer = self.scratch_buf,
                .offset = self.wp_k_bind.offset + @as(u64, m - 1) * kv_dim * @sizeOf(f16),
            };
            const last_v_bind: metal.BufferBinding = .{
                .buffer = self.scratch_buf,
                .offset = self.wp_v_bind.offset + @as(u64, m - 1) * kv_dim * @sizeOf(f16),
            };
            try self.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                .q = self.wp_q_bind,
                .k = last_k_bind,
                .v = last_v_bind,
                .q_norm = layer.q_norm,
                .k_norm = layer.k_norm,
                .kv_tiles = layer.kv_tiles_binding,
                .num_tokens = 1,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .start_pos = start_pos + m - 1,
                .chunk_tokens = self.chunk_tokens,
                .num_retired_chunks = self.num_retired_chunks,
                .kv_only = false,
                .rms_eps = self.config.rms_norm_eps,
                .rope_theta = self.config.rope_theta,
                .norm_dtype = layer.qk_norm_dtype,
            }, false);

            try self.attn_pipes.encodeGqaCausalPrefillFlashAttn(&frame, .{
                .q = self.wp_q_bind,
                .kv_tiles = layer.kv_tiles_binding,
                .retired_pool = rpool_bind,
                .retired_chunk_ids = if (has_retired) layer.retired_ids_binding else null,
                .out = self.wp_attn_out_bind,
                .num_q = 1,
                .q_start_pos = start_pos + m - 1,
                .kv_len = kv_len_after,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .chunk_tokens = self.chunk_tokens,
                .num_retired_chunks = if (has_retired) self.num_retired_chunks else 0,
                .retired_plane_stride_bytes = ret_plane_stride,
                .retired_chunk_stride_bytes = ret_chunk_stride,
            }, true);
        } else {
            try self.encodeQkvProj(&frame, layer.q_proj, layer.k_proj, layer.v_proj, self.wp_x_norm_bind, self.wp_q_bind, self.wp_k_bind, self.wp_v_bind, m, .gemm_wide, true);

            try self.attn_pipes.encodePrefillQkNormRopeKvWrite(&frame, .{
                .q = self.wp_q_bind,
                .k = self.wp_k_bind,
                .v = self.wp_v_bind,
                .q_norm = layer.q_norm,
                .k_norm = layer.k_norm,
                .kv_tiles = layer.kv_tiles_binding,
                .num_tokens = m,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .start_pos = start_pos,
                .chunk_tokens = self.chunk_tokens,
                .num_retired_chunks = self.num_retired_chunks,
                .kv_only = false,
                .rms_eps = self.config.rms_norm_eps,
                .rope_theta = self.config.rope_theta,
                .norm_dtype = layer.qk_norm_dtype,
            }, true);

            try self.attn_pipes.encodeGqaCausalPrefillFlashAttn(&frame, .{
                .q = self.wp_q_bind,
                .kv_tiles = layer.kv_tiles_binding,
                .retired_pool = rpool_bind,
                .retired_chunk_ids = if (has_retired) layer.retired_ids_binding else null,
                .out = self.wp_attn_out_bind,
                .num_q = m,
                .q_start_pos = start_pos,
                .kv_len = kv_len_after,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .chunk_tokens = self.chunk_tokens,
                .num_retired_chunks = if (has_retired) self.num_retired_chunks else 0,
                .retired_plane_stride_bytes = ret_plane_stride,
                .retired_chunk_stride_bytes = ret_chunk_stride,
            }, true);
        }

        const eff_m: u32 = if (tail_m1_last) 1 else m;
        const eff_x_bind: metal.BufferBinding = if (tail_m1_last) last_x_bind else self.wp_x_bind;
        _ = q_dim;

        try encodeProjResidualAndPostNorm(
            self,
            &frame,
            layer.o_proj,
            layer.post_attention_layernorm,
            self.wp_attn_out_bind,
            eff_x_bind,
            self.wp_proj_out_bind,
            self.wp_x_norm_bind,
            eff_m,
            .gemm_wide,
            true,
        );

        switch (self.config.arch) {
            .qwen3_moe => {
                const ws_ptr = &(self.wp_moe_ws.?);
                if (self.cold_rt) |crt| {
                    if (crt.layer_has_cold[l]) {
                        try encodeLayerRouter(self, &frame, l, ws_ptr, self.scratch_buf, self.wp_x_norm_bind, eff_m, true);
                        frame_active = false;
                        const sig_r = try frame.commit();
                        try self.compute.wait(sig_r, self.timeout_ms);
                        crt.expert_cache.releasePins();
                        const prep = try prepareColdLayerExperts(self, crt, l, ws_ptr, self.scratch_buf, self.wp_x_norm_bind, eff_m);
                        frame = try self.compute.beginFrame(self.timeout_ms);
                        frame_active = true;
                        try encodeMoEGateUpDown(self, &frame, l, prep.weights_buf, ws_ptr, self.scratch_buf, self.wp_x_norm_bind, eff_m, false);
                        try self.moe_pipes.encodeReduce(&frame, .{
                            .workspace = ws_ptr,
                            .workspace_buf = self.scratch_buf,
                            .residual = eff_x_bind,
                            .out = eff_x_bind,
                            .m = eff_m,
                            .hidden_size = h,
                            .top_k = self.config.num_experts_per_tok,
                        }, true);
                    } else {
                        const moe_args: moe.MoELayerArgs = .{
                            .x = self.wp_x_norm_bind,
                            .router = layer.router,
                            .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                            .expert_table = layer.expert_table,
                            .workspace = ws_ptr,
                            .workspace_buf = self.scratch_buf,
                            .residual = eff_x_bind,
                            .out = eff_x_bind,
                            .m = eff_m,
                            .num_experts = self.config.num_experts,
                            .top_k = self.config.num_experts_per_tok,
                            .hidden_size = h,
                            .intermediate_size = self.config.moe_intermediate_size,
                            .norm_topk_prob = self.config.norm_topk_prob,
                        };
                        try self.encodeMoELayerDispatch(&frame, layer, moe_args, true);
                    }
                } else {
                    const moe_args: moe.MoELayerArgs = .{
                        .x = self.wp_x_norm_bind,
                        .router = layer.router,
                        .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                        .expert_table = layer.expert_table,
                        .workspace = ws_ptr,
                        .workspace_buf = self.scratch_buf,
                        .residual = eff_x_bind,
                        .out = eff_x_bind,
                        .m = eff_m,
                        .num_experts = self.config.num_experts,
                        .top_k = self.config.num_experts_per_tok,
                        .hidden_size = h,
                        .intermediate_size = self.config.moe_intermediate_size,
                        .norm_topk_prob = self.config.norm_topk_prob,
                    };
                    try self.encodeMoELayerDispatch(&frame, layer, moe_args, true);
                }
            },
            .qwen3_dense => {
                try encodeDenseGateUpAct(
                    self,
                    &frame,
                    layer,
                    self.wp_x_norm_bind,
                    self.wp_dense_gate_bind,
                    self.wp_dense_up_bind,
                    self.wp_dense_act_bind,
                    eff_m,
                    .gemm_wide,
                    true,
                );
                try encodeDownResidual(
                    self,
                    &frame,
                    layer.dense_down,
                    self.wp_dense_act_bind,
                    eff_x_bind,
                    self.wp_proj_out_bind,
                    eff_m,
                    .gemm_wide,
                    true,
                );
            },
        }

        if (self.enable_feature_taps and !tail_m1_last) {
            var tap_barrier = true;
            for (self.aux_layer_ids, 0..) |tap_l, slot| {
                if (l == tap_l) {
                    try self.moe_pipes.encodeCopyStrided(&frame, .{
                        .src = self.wp_x_bind,
                        .dst = self.accepted_aux_bind,
                        .num_rows = m,
                        .copy_cols = h,
                        .src_stride = h,
                        .src_col_off = 0,
                        .dst_stride = 3 * h,
                        .dst_col_off = @as(u32, @intCast(slot)) * h,
                    }, tap_barrier);
                    tap_barrier = false;
                }
            }
        }
    }

    if (self.enable_feature_taps and preserve_all_top_hidden) {
        try self.moe_pipes.encodeCopyStrided(&frame, .{
            .src = self.wp_x_bind,
            .dst = self.accepted_top_bind,
            .num_rows = m,
            .copy_cols = h,
            .src_stride = h,
            .dst_stride = h,
        }, true);
    }

    var logits_rows_computed: u32 = 0;
    if (compute_logits and (is_final_chunk or self.compute_all_logits)) {
        if (self.compute_all_logits) {
            try self.attn_pipes.encodeRmsNorm(&frame, .{
                .x = self.wp_x_bind,
                .w = self.final_norm.binding,
                .y = self.wp_x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
            }, true);
            try self.encodeLinearGemmWithTile(&frame, self.lm_head, self.wp_x_norm_bind, self.logits_bind, m, true, true);
            try self.moe_pipes.encodeArgmaxRows(&frame, .{
                .logits = self.logits_bind,
                .out_token_ids = self.out_token_id_bind,
                .num_rows = m,
                .vocab_size = self.config.vocab_size,
                .logits_dtype = .f16,
            }, true);
            logits_rows_computed = m;
        } else {
            const last_x_bind: metal.BufferBinding = .{
                .buffer = self.scratch_buf,
                .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            try self.attn_pipes.encodeRmsNorm(&frame, .{
                .x = last_x_bind,
                .w = self.final_norm.binding,
                .y = self.wp_x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
            }, true);
            try self.encodeLinearGemv(&frame, self.lm_head, self.wp_x_norm_bind, self.logits_bind, true);
            try self.moe_pipes.encodeArgmaxRows(&frame, .{
                .logits = self.logits_bind,
                .out_token_ids = self.out_token_id_bind,
                .num_rows = 1,
                .vocab_size = self.config.vocab_size,
                .logits_dtype = .f16,
            }, true);
            logits_rows_computed = 1;
        }
    }

    frame_active = false;
    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);

    if (kv_len_after > self.seq_len) self.seq_len = kv_len_after;
    try config_loader.retireExcessCompletedChunks(self);

    if (logits_rows_computed > 0) {
        self.last_logits_row = @as(usize, logits_rows_computed) - 1;
        return self.out_token_ids_host[self.last_logits_row];
    }
    return 0;
}

pub const FinalNormTapMode = enum(u8) {
    none = 0,
    all_rows = 1,
    first_row = 2,
    last_row = 3,
};

/// Zero-copy read-only view of the final-RMSNormed hidden states captured by
/// the most recent `prefillFinalNormHidden` call (`[rows * hidden_size]f16`).
pub fn readFinalNormHiddenF16(self: *const Qwen3Model) []const f16 {
    const count: usize = @as(usize, self.last_final_norm_hidden_rows) * self.config.hidden_size;
    if (count == 0) return &.{};
    return if (self.last_final_norm_uses_wide)
        self.wp_x_norm_host[0..count]
    else
        self.x_norm_host[0..count];
}

/// Reuses `G15` wide prefill (with automatic fallback to `runStep`) to compute
/// post-`final_norm` hidden states in wired shared memory while **strictly eliding
/// `lm_head` and `argmax`** (`C21`, `ADR-0022`). Zero dynamic heap allocations.
pub fn prefillFinalNormHidden(
    self: *Qwen3Model,
    tokens: []const u32,
    start_pos: u32,
    tap_mode: FinalNormTapMode,
) StepError![]const f16 {
    if (tokens.len == 0) return error.InvalidArgument;
    const h = self.config.hidden_size;

    if (self.usesWideGpuPrefill()) {
        const m: u32 = @intCast(tokens.len);
        if (m > self.wide_prefill_max_tokens) return error.TreeTooLarge;
        if (start_pos + m > self.max_seq_len) return error.PositionOutOfRange;
        for (tokens) |tid| {
            if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
        }
        try config_loader.retireBeforeCommitRange(self, start_pos, m);

        // Run the transformer stack via wide prefill with `compute_logits = false`.
        // Setting `preserve_all_top_hidden = true` prevents last-layer tail pruning
        // so `wp_x_bind[0..m, 0..h]` contains all valid top-layer hidden rows!
        // When `tap_mode == .none`, tail pruning remains active to skip unused last-layer FFN work.
        const need_top_rows = (tap_mode != .none);
        _ = try prefillWideChunk(self, tokens, start_pos, true, false, need_top_rows);

        if (tap_mode == .none) {
            self.last_final_norm_hidden_rows = 0;
            self.last_final_norm_uses_wide = true;
            return &.{};
        }

        const norm_src: metal.BufferBinding = switch (tap_mode) {
            .all_rows, .first_row => self.wp_x_bind,
            .last_row => .{
                .buffer = self.scratch_buf,
                .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            },
            .none => unreachable,
        };
        const norm_rows: u32 = switch (tap_mode) {
            .all_rows => m,
            .first_row, .last_row => 1,
            .none => 0,
        };

        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = norm_src,
            .w = self.final_norm.binding,
            .y = self.wp_x_norm_bind,
            .num_rows = norm_rows,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = self.final_norm.dtype,
        }, false);
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);

        self.last_final_norm_hidden_rows = norm_rows;
        self.last_final_norm_uses_wide = true;
        return self.wp_x_norm_host[0 .. @as(usize, norm_rows) * h];
    }

    // Non-wide fallback (e.g. `tree64` or tiny models): run token-by-token skipping `lm_head`.
    if (tokens.len > 1 and tap_mode == .all_rows) return error.TreeTooLarge;
    for (tokens, 0..) |tok, i| {
        _ = try runStep(self, tok, start_pos + @as(u32, @intCast(i)), true);
        if (tap_mode == .first_row and i == 0) break;
    }
    if (tap_mode == .none) {
        self.last_final_norm_hidden_rows = 0;
        self.last_final_norm_uses_wide = false;
        return &.{};
    }
    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();
    try self.attn_pipes.encodeRmsNorm(&frame, .{
        .x = self.x_bind,
        .w = self.final_norm.binding,
        .y = self.x_norm_bind,
        .num_rows = 1,
        .hidden_dim = h,
        .eps = self.config.rms_norm_eps,
        .w_dtype = self.final_norm.dtype,
    }, false);
    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);

    self.last_final_norm_hidden_rows = 1;
    self.last_final_norm_uses_wide = false;
    return self.x_norm_host[0..h];
}

/// Computes a pooled, optionally Matryoshka-sliced and L2-normalized embedding
/// directly into `out_embedding` using `G15` wide prefill while eliding `lm_head`
/// (`C21`, `ADR-0022`). Zero dynamic heap allocations.
pub fn prefillEmbeddings(
    self: *Qwen3Model,
    tokens: []const u32,
    opts: embed_rerank.EmbedOptions,
    out_embedding: []f32,
) (StepError || embed_rerank.EmbedError)![]f32 {
    if (tokens.len == 0) return error.EmptyInput;
    const h = self.config.hidden_size;
    const eff_dim: usize = try embed_rerank.effectiveDimensions(h, opts.dimensions);
    if (out_embedding.len < eff_dim) return error.BufferTooSmall;
    if (opts.reset_kv_before) self.resetKvCache();

    const chunk_cap: usize = if (self.usesWideGpuPrefill()) self.prefillChunkCap() else 1;
    switch (opts.pooling) {
        .cls => {
            // Causal token 0 only attends to itself; running `[tokens[0]]` is exact and elides `lm_head`.
            const first_hidden = try self.prefillFinalNormHidden(tokens[0..1], 0, .first_row);
            return embed_rerank.poolHiddenF16(first_hidden, 1, h, opts, out_embedding);
        },
        .last_token => {
            var off: usize = 0;
            while (off < tokens.len) {
                const take = @min(chunk_cap, tokens.len - off);
                const is_last = (off + take == tokens.len);
                const hidden = try self.prefillFinalNormHidden(
                    tokens[off .. off + take],
                    @intCast(off),
                    if (is_last) .last_row else .none,
                );
                if (is_last) {
                    return embed_rerank.poolHiddenF16(hidden, 1, h, opts, out_embedding);
                }
                off += take;
            }
            unreachable;
        },
        .mean => {
            var acc = try embed_rerank.MeanPoolAccumulator.init(out_embedding, eff_dim);
            var off: usize = 0;
            while (off < tokens.len) {
                const take = @min(chunk_cap, tokens.len - off);
                const hidden = try self.prefillFinalNormHidden(
                    tokens[off .. off + take],
                    @intCast(off),
                    .all_rows,
                );
                try acc.addChunkF16(hidden, take, h);
                off += take;
            }
            return acc.finish(opts.normalize);
        },
    }
}

/// Scores one pre-tokenized `(query, document)` cross-encoder sequence using
/// wide prefill final-token logits (`C21`, zero dynamic heap allocations).
pub fn scoreRerankSequence(
    self: *Qwen3Model,
    tokens: []const u32,
    doc_index: u32,
    cfg: embed_rerank.RerankConfig,
) (StepError || embed_rerank.EmbedError)!embed_rerank.RerankScore {
    if (tokens.len == 0) return error.EmptyInput;
    self.resetKvCache();
    if (self.usesWideGpuPrefill() or self.max_tree_nodes > 1) {
        _ = try self.prefillChunk(tokens, 0, true);
    } else {
        for (tokens[0 .. tokens.len - 1], 0..) |tok, i| {
            try self.prefillToken(tok, @intCast(i));
        }
        _ = try self.stepDecode(tokens[tokens.len - 1], @intCast(tokens.len - 1));
    }
    return embed_rerank.scoreCrossEncoderLogitsF16(self.readLastLogitsF16(), doc_index, cfg);
}

/// Scores and deterministically ranks `formatted_docs` in descending relevance order
/// into `out_scores`, slicing to `cfg.top_n` if requested (`0` dynamic heap allocations).
pub fn rerankSequences(
    self: *Qwen3Model,
    formatted_docs: []const []const u32,
    cfg: embed_rerank.RerankConfig,
    out_scores: []embed_rerank.RerankScore,
) (StepError || embed_rerank.EmbedError)![]embed_rerank.RerankScore {
    if (out_scores.len < formatted_docs.len) return error.BufferTooSmall;
    for (formatted_docs, 0..) |seq, i| {
        out_scores[i] = try self.scoreRerankSequence(seq, @intCast(i), cfg);
    }
    const filled = out_scores[0..formatted_docs.len];
    embed_rerank.sortRerankScoresDesc(filled);
    if (cfg.top_n) |k| {
        const take: usize = @min(@as(usize, k), filled.len);
        return filled[0..take];
    }
    return filled;
}

/// Batched causal prompt prefill chunk: uses wide-chunk FlashAttention + `64x64`
/// GEMM + `P0-B1` tail pruning when `gpu_prefill_mode == .wide`, or legacy
/// `<= 64` `verifyTree` + `commitTreeKv` when `.tree64` (or SME2/cold-expert).
pub fn prefillChunk(
    self: *Qwen3Model,
    tokens: []const u32,
    start_pos: u32,
    compute_logits: bool,
) StepError!u32 {
    return self.prefillChunkWithOptions(tokens, start_pos, .{
        .compute_logits = compute_logits,
        .preserve_all_top_hidden = self.enable_feature_taps or self.compute_all_logits,
    });
}

pub fn prefillChunkWithOptions(
    self: *Qwen3Model,
    tokens: []const u32,
    start_pos: u32,
    opts: PrefillChunkOptions,
) StepError!u32 {
    if (tokens.len == 0) return error.TreeTooLarge;
    if (@as(u64, start_pos) + tokens.len > self.max_seq_len) return error.PositionOutOfRange;
    for (tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }
    if (self.usesWideGpuPrefill()) {
        const cap: usize = self.prefillChunkCap();
        var off: usize = 0;
        var last_tok: u32 = 0;
        while (off < tokens.len) {
            const take: usize = @min(cap, tokens.len - off);
            const is_last = (off + take == tokens.len);
            const chunk_start: u32 = std.math.add(u32, start_pos, @as(u32, @intCast(off))) catch return error.PositionOutOfRange;
            last_tok = try prefillWideChunk(
                self,
                tokens[off .. off + take],
                chunk_start,
                is_last,
                opts.compute_logits and is_last,
                opts.preserve_all_top_hidden,
            );
            off += take;
        }
        return last_tok;
    }
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (tokens.len > self.max_tree_nodes) return error.TreeTooLarge;
    const m: usize = tokens.len;
    var positions: [attention.MAX_TREE_NODES]u32 = undefined;
    var masks: [attention.MAX_TREE_NODES]u64 = undefined;
    var accepted: [attention.MAX_TREE_NODES]u16 = undefined;
    for (0..m) |i| {
        positions[i] = std.math.add(u32, start_pos, @as(u32, @intCast(i))) catch return error.PositionOutOfRange;
        masks[i] = if (i == 63) ~@as(u64, 0) else (@as(u64, 1) << @as(u6, @intCast(i + 1))) - 1;
        accepted[i] = @intCast(i);
    }
    if (self.has_pure_cpu_sme2_dense) {
        const m_u32: u32 = @intCast(m);
        try config_loader.retireBeforeCommitRange(self, start_pos, m_u32);
        const cands = try sme2_lora.stepDraftTreeBatchSme2(
            self,
            tokens,
            positions[0..m],
            0,
            masks[0..m],
            start_pos,
            if (opts.compute_logits) 1 else 0,
            true,
            true,
        );
        self.seq_len = @max(self.seq_len, start_pos + m_u32);
        try config_loader.retireExcessCompletedChunks(self);
        return if (opts.compute_logits) cands[0].token_id else 0;
    }
    const vr = try self.verifyTree(tokens, positions[0..m], masks[0..m], start_pos, opts.compute_logits);
    try self.commitTreeKv(start_pos, accepted[0..m]);
    return if (opts.compute_logits) vr.argmax_tokens[m - 1] else 0;
}

fn encodeLayerAttentionDecode(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    l: usize,
    pos: u32,
    cur_seq_len: u32,
    chunk_idx: usize,
    barrier_before: bool,
) StepError!void {
    const layer = self.layers[l];
    const h = self.config.hidden_size;
    try self.attn_pipes.encodeRmsNorm(frame, .{
        .x = self.x_bind,
        .w = layer.input_layernorm.binding,
        .y = self.x_norm_bind,
        .num_rows = 1,
        .hidden_dim = h,
        .eps = self.config.rms_norm_eps,
        .w_dtype = layer.input_layernorm.dtype,
    }, barrier_before);
    try self.encodeQkvProj(frame, layer.q_proj, layer.k_proj, layer.v_proj, self.x_norm_bind, self.q_bind, self.k_bind, self.v_bind, 1, .batched_gemv, true);

    try encodeStepQkNormRopeKvWrite(self, frame, layer, l, chunk_idx, pos, true);

    try encodeLayerGqaDecode(self, frame, l, cur_seq_len, true);

    try encodeProjResidualAndPostNorm(
        self,
        frame,
        layer.o_proj,
        layer.post_attention_layernorm,
        self.attn_out_bind,
        self.x_bind,
        self.proj_out_bind,
        self.x_norm_bind,
        1,
        .batched_gemv,
        true,
    );
}

fn encodeLayerAttentionTree(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    l: usize,
    m: u32,
    base_pos: u32,
    barrier_before: bool,
) StepError!void {
    const layer = self.layers[l];
    const h = self.config.hidden_size;
    try self.attn_pipes.encodeRmsNorm(frame, .{
        .x = self.x_bind,
        .w = layer.input_layernorm.binding,
        .y = self.x_norm_bind,
        .num_rows = m,
        .hidden_dim = h,
        .eps = self.config.rms_norm_eps,
        .w_dtype = layer.input_layernorm.dtype,
    }, barrier_before);

    try self.encodeQkvProj(frame, layer.q_proj, layer.k_proj, layer.v_proj, self.x_norm_bind, self.q_bind, self.k_bind, self.v_bind, m, .batched_gemv, true);

    const k_tree_bind = treeKBinding(self, l);
    const v_tree_bind = treeVBinding(self, l);
    try self.attn_pipes.encodeTreeQkNormRope(frame, .{
        .q = self.q_bind,
        .k = self.k_bind,
        .v = self.v_bind,
        .q_norm = layer.q_norm,
        .k_norm = layer.k_norm,
        .positions = self.tree_positions_bind,
        .k_tree_out = k_tree_bind,
        .v_tree_out = v_tree_bind,
        .num_nodes = m,
        .num_q_heads = self.config.num_attention_heads,
        .num_kv_heads = self.config.num_key_value_heads,
        .head_dim = self.config.head_dim,
        .rms_eps = self.config.rms_norm_eps,
        .rope_theta = self.config.rope_theta,
        .norm_dtype = layer.qk_norm_dtype,
    }, true);

    try encodeLayerGqaTreeVerify(self, frame, l, m, base_pos, k_tree_bind, v_tree_bind, true);

    try encodeProjResidualAndPostNorm(
        self,
        frame,
        layer.o_proj,
        layer.post_attention_layernorm,
        self.attn_out_bind,
        self.x_bind,
        self.proj_out_bind,
        self.x_norm_bind,
        m,
        .batched_gemv,
        true,
    );
}

pub fn encodeLayerRouter(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    l: usize,
    ws: *const moe.MoeWorkspace,
    ws_buf: metal.Buffer,
    x_norm: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) moe.EncodeError!void {
    const layer = self.layers[l];
    const logits_bind = ws.routerLogitsBinding(ws_buf);
    switch (layer.router) {
        .weights => |w| try self.moe_pipes.encodeRouterProj(frame, w.dtype, .{
            .x = x_norm,
            .router_weights = w.binding,
            .logits = logits_bind,
            .m = m,
            .num_experts = self.config.num_experts,
            .hidden_size = self.config.hidden_size,
        }, barrier_before),
        .quant_weights => |q| try self.moe_pipes.encodeRouterProjQuant(frame, q.bits, .{
            .x = x_norm,
            .qweight = q.qweight,
            .scale_bias = q.scale_bias,
            .logits = logits_bind,
            .m = m,
            .num_experts = self.config.num_experts,
            .hidden_size = self.config.hidden_size,
        }, barrier_before),
        .quant_format => |qfr| {
            if (m == 1) {
                try qfr.qf_pipes.encodeGemv(frame, qfr.dtype, qfr.group_size, .{
                    .x = x_norm,
                    .qweight = qfr.qweight,
                    .params = qfr.params,
                    .y = logits_bind,
                    .n = self.config.num_experts,
                    .k = self.config.hidden_size,
                    .tensor_scale_per_row = qfr.tensor_scale_per_row,
                }, barrier_before);
            } else {
                try qfr.qf_pipes.encodeGemvBatch(frame, qfr.dtype, qfr.group_size, .{
                    .x = x_norm,
                    .qweight = qfr.qweight,
                    .params = qfr.params,
                    .y = logits_bind,
                    .m = m,
                    .n = self.config.num_experts,
                    .k = self.config.hidden_size,
                    .tensor_scale_per_row = qfr.tensor_scale_per_row,
                }, barrier_before);
            }
        },
        .logits => return error.InvalidArgument,
    }
    const r_logits_dt: moe.LogitsDType = if (layer.router == .quant_format) .f16 else .f32;
    if (layer.is_heterogeneous_moe) {
        try self.moe_pipes.encodeRouteTopKBucketed(frame, r_logits_dt, .{
            .logits = logits_bind,
            .expert_schemes = layer.expert_schemes_bind,
            .workspace = ws,
            .workspace_buf = ws_buf,
            .m = m,
            .num_experts = self.config.num_experts,
            .top_k = self.config.num_experts_per_tok,
            .norm_topk_prob = self.config.norm_topk_prob,
        }, true);
    } else {
        try self.moe_pipes.encodeRouteTopK(frame, r_logits_dt, .{
            .logits = logits_bind,
            .workspace = ws,
            .workspace_buf = ws_buf,
            .m = m,
            .num_experts = self.config.num_experts,
            .top_k = self.config.num_experts_per_tok,
            .norm_topk_prob = self.config.norm_topk_prob,
        }, true);
    }
}

fn encodeMoEGateUpDown(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    l: usize,
    weights_buf: metal.Buffer,
    ws: *const moe.MoeWorkspace,
    ws_buf: metal.Buffer,
    x_norm: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) moe.EncodeError!void {
    const layer = self.layers[l];
    if (layer.is_heterogeneous_moe) {
        const base: moe.MoELayerArgs = .{
            .x = x_norm,
            .router = layer.router,
            .weights_base = .{ .buffer = weights_buf, .offset = 0 },
            .expert_table = layer.expert_table,
            .workspace = ws,
            .workspace_buf = ws_buf,
            .residual = null,
            .out = x_norm,
            .m = m,
            .num_experts = self.config.num_experts,
            .top_k = self.config.num_experts_per_tok,
            .hidden_size = self.config.hidden_size,
            .intermediate_size = self.config.moe_intermediate_size,
            .norm_topk_prob = self.config.norm_topk_prob,
        };
        try self.moe_pipes.encodeGateUpDownHetero(frame, base, layer.expert_scheme_counts, true, barrier_before);
        return;
    }
    // Homogeneous ColdRuntime two-pass CSR patches `num_unique_experts` on host
    // without re-encoding indirect grid buffers; keep direct dispatch here to
    // match `encodeGateUpDownHetero(..., skip_empty_from_host = true)`.
    const gu_args: moe.GateUpSwigluArgs = .{
        .x = x_norm,
        .weights_base = .{ .buffer = weights_buf, .offset = 0 },
        .expert_table = layer.expert_table,
        .workspace = ws,
        .workspace_buf = ws_buf,
        .m = m,
        .num_experts = self.config.num_experts,
        .top_k = self.config.num_experts_per_tok,
        .hidden_size = self.config.hidden_size,
        .intermediate_size = self.config.moe_intermediate_size,
        .use_indirect = false,
    };
    const dp_args: moe.DownProjArgs = .{
        .weights_base = .{ .buffer = weights_buf, .offset = 0 },
        .expert_table = layer.expert_table,
        .workspace = ws,
        .workspace_buf = ws_buf,
        .m = m,
        .num_experts = self.config.num_experts,
        .top_k = self.config.num_experts_per_tok,
        .hidden_size = self.config.hidden_size,
        .intermediate_size = self.config.moe_intermediate_size,
        .use_indirect = false,
    };
    switch (layer.expert_dtype) {
        .q2_affine => {
            try self.moe_pipes.encodeGateUpSwiglu(frame, .q2, gu_args, barrier_before);
            try self.moe_pipes.encodeDownProj(frame, .q2, dp_args, true);
        },
        .q3_affine => {
            try self.moe_pipes.encodeGateUpSwiglu(frame, .q3, gu_args, barrier_before);
            try self.moe_pipes.encodeDownProj(frame, .q3, dp_args, true);
        },
        .q4_affine => {
            try self.moe_pipes.encodeGateUpSwiglu(frame, .q4, gu_args, barrier_before);
            try self.moe_pipes.encodeDownProj(frame, .q4, dp_args, true);
        },
        .f16 => {
            try self.moe_pipes.encodeGateUpSwigluFloat(frame, .f16, gu_args, barrier_before);
            try self.moe_pipes.encodeDownProjFloat(frame, .f16, dp_args, true);
        },
        .bf16 => {
            try self.moe_pipes.encodeGateUpSwigluFloat(frame, .bf16, gu_args, barrier_before);
            try self.moe_pipes.encodeDownProjFloat(frame, .bf16, dp_args, true);
        },
    }
}

fn drainAnePrefetch(self: *Qwen3Model, crt: *ColdRuntime, cur_layer: usize, m: u32) StepError!void {
    _ = self;
    if (!crt.ane_inflight) return;
    const pred = crt.ane_predictor orelse {
        crt.ane_inflight = false;
        return;
    };
    const top_m: u32 = if (m == 1)
        @min(@as(u32, 8), @max(@as(u32, 1), crt.pool.numSlots() / 4))
    else
        @min(m * 4, @max(@as(u32, 1), crt.pool.numSlots() / 2));
    const ares = try pred.waitAsync(top_m, crt.cold_masks_by_layer, &crt.pred_bitsets, &crt.pred_cands);
    crt.ane_inflight = false;
    for (crt.pred_cands[0..ares.result.prefetch_count]) |cand| {
        if (cand.layer <= cur_layer) continue;
        _ = crt.expert_cache.prefetch(cand.layer, cand.expert) catch |err| switch (err) {
            error.QueueFull, error.NoEvictableSlot => break,
            else => return err,
        };
    }
}

/// Resolves & pins all active experts in `ws` for `layer l`, running a
/// pre-pass on `layer.expert_weights_buf` ONLY when the slot pool lives in
/// a separate `MTLBuffer` (multi-shard cold edge case). In the normal
/// single-shard layout (`pool_buf == layer.expert_weights_buf`), all hot
/// and pinned cold experts run together in ONE zero-copy dispatch!
fn prepareColdLayerExperts(
    self: *Qwen3Model,
    crt: *ColdRuntime,
    l: usize,
    ws: *moe.MoeWorkspace,
    ws_buf: metal.Buffer,
    x_norm: metal.BufferBinding,
    m: u32,
) StepError!struct { weights_buf: metal.Buffer, num_unique: u32 } {
    const layer = self.layers[l];
    if (self.cold_expert_min_weight > 0.0) {
        const n_exp_f: usize = self.config.num_experts;
        const ed_opt: ?[]const quant.WeightDType = if (layer.is_heterogeneous_moe)
            self.expert_dtypes[l * n_exp_f .. (l + 1) * n_exp_f]
        else
            null;
        _ = crt.expert_cache.filterColdTailWorkspace(
            @intCast(l),
            ws,
            m,
            self.config.num_experts_per_tok,
            self.config.hidden_size,
            self.config.norm_topk_prob,
            self.cold_expert_min_weight,
            ed_opt,
        );
    }
    const num_unique: u32 = ws.schedule_header.num_unique_experts;
    const active = ws.unique_experts[0..num_unique];

    const pool_buf = crt.pool.metal_buffer.?;
    var has_hot = false;
    var has_cold = false;
    for (active) |eid| {
        const pin = try crt.expert_cache.acquirePinned(@intCast(l), @intCast(eid));
        layer.expert_table_host[eid] = pin.weights;
        if (pin.is_hot) {
            has_hot = true;
        } else {
            has_cold = true;
        }
    }

    // Fast path: hot weights and cold slot pool live in the same `MTLBuffer`,
    // OR all active experts live in one buffer -> single zero-copy dispatch!
    if (pool_buf.handle == layer.expert_weights_buf.handle or !has_cold) {
        return .{ .weights_buf = layer.expert_weights_buf, .num_unique = num_unique };
    }
    if (!has_hot) {
        return .{ .weights_buf = pool_buf, .num_unique = num_unique };
    }

    // Multi-shard mixed hot + cold fallback: split CSR into hot pass (writes
    // hot `(tok, slot_k)` slots of `ws.down_out`) then leave cold-only CSR in
    // `ws` for the caller's main frame (`pool_buf`) + `encodeReduce`.
    var orig_u: [moe.MAX_EXPERTS]u32 = undefined;
    var orig_off: [moe.MAX_EXPERTS + 1]u32 = undefined;
    const orig_tok = &crt.csr_orig_tok;
    const orig_rw = &crt.csr_orig_rw;
    const orig_sk = &crt.csr_orig_sk;
    const total_a: usize = ws.schedule_header.total_assignments;
    @memcpy(orig_u[0..num_unique], ws.unique_experts[0..num_unique]);
    @memcpy(orig_off[0 .. num_unique + 1], ws.expert_token_offsets[0 .. num_unique + 1]);
    @memcpy(orig_tok[0..total_a], ws.token_indices[0..total_a]);
    @memcpy(orig_rw[0..total_a], ws.routing_weights[0..total_a]);
    @memcpy(orig_sk[0..total_a], ws.slot_k_indices[0..total_a]);

    // Pass 1: hot-only CSR -> `layer.expert_weights_buf`
    var hot_u: u32 = 0;
    var hot_a: u32 = 0;
    ws.expert_token_offsets[0] = 0;
    for (0..num_unique) |ui| {
        const eid = orig_u[ui];
        if (crt.cold_masks_by_layer[l].contains(eid)) continue;
        ws.unique_experts[hot_u] = eid;
        const s0 = orig_off[ui];
        const s1 = orig_off[ui + 1];
        for (s0..s1) |ai| {
            ws.token_indices[hot_a] = orig_tok[ai];
            ws.routing_weights[hot_a] = orig_rw[ai];
            ws.slot_k_indices[hot_a] = orig_sk[ai];
            hot_a += 1;
        }
        hot_u += 1;
        ws.expert_token_offsets[hot_u] = hot_a;
    }
    ws.schedule_header.num_unique_experts = hot_u;
    ws.schedule_header.total_assignments = hot_a;
    const n_exp: usize = self.config.num_experts;
    if (layer.is_heterogeneous_moe) {
        ws.rebuildSchemeBucketsCpu(self.expert_dtypes[l * n_exp .. (l + 1) * n_exp]);
    }

    var hot_frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer hot_frame.abort();
    try encodeMoEGateUpDown(self, &hot_frame, l, layer.expert_weights_buf, ws, ws_buf, x_norm, m, false);
    const hot_sig = try hot_frame.commit();
    try self.compute.wait(hot_sig, self.timeout_ms);
    if (self.imatrix_collector) |ic| {
        const actual_hot_u: usize = ws.schedule_header.num_unique_experts;
        if (actual_hot_u > 0) {
            ic.recordMoeRouted(
                l,
                self.x_norm_host,
                m,
                ws.unique_experts[0..actual_hot_u],
                ws.expert_token_offsets[0 .. actual_hot_u + 1],
                ws.token_indices,
                ws.inter,
            );
        }
    }

    // Pass 2: cold-only CSR left in `ws` for caller's frame on `pool_buf`
    var cold_u: u32 = 0;
    var cold_a: u32 = 0;
    ws.expert_token_offsets[0] = 0;
    for (0..num_unique) |ui| {
        const eid = orig_u[ui];
        if (!crt.cold_masks_by_layer[l].contains(eid)) continue;
        ws.unique_experts[cold_u] = eid;
        const s0 = orig_off[ui];
        const s1 = orig_off[ui + 1];
        for (s0..s1) |ai| {
            ws.token_indices[cold_a] = orig_tok[ai];
            ws.routing_weights[cold_a] = orig_rw[ai];
            ws.slot_k_indices[cold_a] = orig_sk[ai];
            cold_a += 1;
        }
        cold_u += 1;
        ws.expert_token_offsets[cold_u] = cold_a;
    }
    ws.schedule_header.num_unique_experts = cold_u;
    ws.schedule_header.total_assignments = cold_a;
    if (layer.is_heterogeneous_moe) {
        ws.rebuildSchemeBucketsCpu(self.expert_dtypes[l * n_exp .. (l + 1) * n_exp]);
    }
    return .{ .weights_buf = pool_buf, .num_unique = num_unique };
}

fn runStepCold(self: *Qwen3Model, token_id: u32, pos: u32, skip_lm_head: bool) StepError!u32 {
    if (token_id >= self.config.vocab_size) return error.TokenOutOfRange;
    if (pos >= self.max_seq_len) return error.PositionOutOfRange;

    const crt = self.cold_rt.?;
    const ws = &(self.moe_ws.?);
    const h = self.config.hidden_size;
    const cur_seq_len: u32 = pos + 1;
    const chunk_idx: usize = @intCast(pos / self.chunk_tokens);

    defer {
        if (crt.ane_inflight) {
            if (crt.ane_predictor) |pred| {
                _ = pred.waitAsync(0, null, &crt.pred_bitsets, &crt.pred_cands) catch |err| {
                    std.debug.panic("runStepCold unwind waitAsync failed: {}", .{err});
                };
            }
            crt.ane_inflight = false;
        }
        crt.expert_cache.releasePins();
    }
    var gpu_sig_pending: ?u64 = null;
    errdefer if (gpu_sig_pending) |sig| {
        self.compute.wait(sig, self.timeout_ms) catch |err| {
            std.debug.panic("runStepCold unwind GPU wait failed: {}", .{err});
        };
    };

    // Frame 0: embed + layer 0 attention + layer 0 router.
    {
        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try encodeStepInitialInput(self, &frame, token_id, false);
        try encodeLayerAttentionDecode(self, &frame, 0, pos, cur_seq_len, chunk_idx, true);
        try encodeLayerRouter(self, &frame, 0, ws, self.scratch_buf, self.x_norm_bind, 1, true);
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
    }

    for (0..self.layers.len) |l| {
        // Submit async ANE lookahead prediction for `l + 1 .. l + lookahead`
        // from layer `l`'s post-attention residual `x_host[0..h]`.
        if (crt.ane_predictor) |pred| {
            if (l + 1 < self.layers.len) {
                try pred.writeInputHiddenF16(self.x_host[0..h], 1);
                const pushed = try pred.submitAsync(crt.ane_req_seq, @intCast(l), 1);
                if (pushed) {
                    crt.ane_req_seq += 1;
                    crt.ane_inflight = true;
                }
            }
        }

        // Pin active experts for layer `l` and update `expert_table_host` offsets.
        const prep = try prepareColdLayerExperts(self, crt, l, ws, self.scratch_buf, self.x_norm_bind, 1);
        if (self.router_trace_enabled) {
            const tk: usize = self.config.num_experts_per_tok;
            @memcpy(self.router_trace_host[l * moe.MAX_TOP_K ..][0..tk], ws.scratch_topk_experts[0..tk]);
        }

        // Frame `l + 1`: layer `l` MoE FFN + aux tap + layer `l + 1` attn/router (or head).
        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try encodeMoEGateUpDown(self, &frame, l, prep.weights_buf, ws, self.scratch_buf, self.x_norm_bind, 1, false);
        try self.moe_pipes.encodeReduce(&frame, .{
            .workspace = ws,
            .workspace_buf = self.scratch_buf,
            .residual = self.x_bind,
            .out = self.x_bind,
            .m = 1,
            .hidden_size = h,
            .top_k = self.config.num_experts_per_tok,
        }, true);
        try encodeAuxTapIfMatched(self, &frame, l, 1);

        if (l + 1 < self.layers.len) {
            try encodeLayerAttentionDecode(self, &frame, l + 1, pos, cur_seq_len, chunk_idx, true);
            try encodeLayerRouter(self, &frame, l + 1, ws, self.scratch_buf, self.x_norm_bind, 1, true);
        } else if (!skip_lm_head) {
            try self.attn_pipes.encodeRmsNorm(&frame, .{
                .x = self.x_bind,
                .w = self.final_norm.binding,
                .y = self.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
            }, true);
            try self.encodeLinearGemv(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, true);
            try self.moe_pipes.encodeArgmax(&frame, .{
                .logits = self.logits_bind,
                .out_token_id = self.out_token_id_bind,
                .vocab_size = self.config.vocab_size,
            }, true);
        }

        const sig = try frame.commit();
        gpu_sig_pending = sig;

        // While GPU executes layer `l` FFN + layer `l + 1` attn/router, reap
        // ANE's cross-layer prediction and kick off async NVMe prefetches for
        // upcoming layers (`l + 1 .. l + lookahead`) into unpinned slots!
        try drainAnePrefetch(self, crt, l, 1);

        try self.compute.wait(sig, self.timeout_ms);
        gpu_sig_pending = null;
        crt.expert_cache.releasePins();
    }

    self.seq_len = cur_seq_len;
    if (!skip_lm_head) self.last_logits_row = 0;
    return if (skip_lm_head) 0 else self.out_token_id_host.*;
}

fn verifyTreeCold(
    self: *Qwen3Model,
    token_ids: []const u32,
    positions: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
    compute_logits: bool,
) StepError!VerifyTreeResult {
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (token_ids.len == 0 or token_ids.len != positions.len or token_ids.len != ancestor_masks.len) {
        return error.InvalidArgument;
    }
    if (token_ids.len > self.max_tree_nodes) return error.TreeTooLarge;
    if (base_pos > self.max_seq_len) return error.PositionOutOfRange;

    const m: u32 = @intCast(token_ids.len);
    for (0..m) |i| {
        if (token_ids[i] >= self.config.vocab_size) return error.TokenOutOfRange;
        if (positions[i] >= self.max_seq_len) return error.PositionOutOfRange;
    }
    @memcpy(self.tree_token_ids_host[0..m], token_ids);
    @memcpy(self.tree_positions_host[0..m], positions);
    @memcpy(self.tree_ancestor_masks_host[0..m], ancestor_masks);

    const crt = self.cold_rt.?;
    const ws = &(self.moe_ws.?);
    const h = self.config.hidden_size;

    defer {
        if (crt.ane_inflight) {
            if (crt.ane_predictor) |pred| {
                _ = pred.waitAsync(0, null, &crt.pred_bitsets, &crt.pred_cands) catch |err| {
                    std.debug.panic("verifyTreeCold unwind waitAsync failed: {}", .{err});
                };
            }
            crt.ane_inflight = false;
        }
        crt.expert_cache.releasePins();
    }
    var gpu_sig_pending: ?u64 = null;
    errdefer if (gpu_sig_pending) |sig| {
        self.compute.wait(sig, self.timeout_ms) catch |err| {
            std.debug.panic("verifyTreeCold unwind GPU wait failed: {}", .{err});
        };
    };

    // Frame 0: embed + layer 0 tree attention + layer 0 router.
    {
        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try self.encodeEmbedLookupUnified(&frame, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_ids = self.tree_token_ids_bind },
            .out = self.x_bind,
            .m = m,
            .vocab_size = self.config.vocab_size,
            .hidden_size = h,
        }, self.tree_token_ids_host, self.x_host, false);
        try encodeLayerAttentionTree(self, &frame, 0, m, base_pos, true);
        try encodeLayerRouter(self, &frame, 0, ws, self.scratch_buf, self.x_norm_bind, m, true);
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
    }

    var total_unique: u64 = 0;
    for (0..self.layers.len) |l| {
        if (crt.ane_predictor) |pred| {
            if (l + 1 < self.layers.len) {
                const pred_m: u32 = @min(m, pred.config.max_tokens);
                try pred.writeInputHiddenF16(self.x_host[0 .. @as(usize, pred_m) * h], pred_m);
                const pushed = try pred.submitAsync(crt.ane_req_seq, @intCast(l), pred_m);
                if (pushed) {
                    crt.ane_req_seq += 1;
                    crt.ane_inflight = true;
                }
            }
        }

        const prep = try prepareColdLayerExperts(self, crt, l, ws, self.scratch_buf, self.x_norm_bind, m);
        total_unique += prep.num_unique;

        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try encodeMoEGateUpDown(self, &frame, l, prep.weights_buf, ws, self.scratch_buf, self.x_norm_bind, m, false);
        try self.moe_pipes.encodeReduce(&frame, .{
            .workspace = ws,
            .workspace_buf = self.scratch_buf,
            .residual = self.x_bind,
            .out = self.x_bind,
            .m = m,
            .hidden_size = h,
            .top_k = self.config.num_experts_per_tok,
        }, true);
        try encodeAuxTapIfMatched(self, &frame, l, m);

        if (l + 1 < self.layers.len) {
            try encodeLayerAttentionTree(self, &frame, l + 1, m, base_pos, true);
            try encodeLayerRouter(self, &frame, l + 1, ws, self.scratch_buf, self.x_norm_bind, m, true);
        } else if (compute_logits) {
            try self.attn_pipes.encodeRmsNorm(&frame, .{
                .x = self.x_bind,
                .w = self.final_norm.binding,
                .y = self.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
            }, true);
            try self.encodeLinearBatched(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, m, true);
            try self.moe_pipes.encodeArgmaxRows(&frame, .{
                .logits = self.logits_bind,
                .out_token_ids = self.out_token_id_bind,
                .num_rows = m,
                .vocab_size = self.config.vocab_size,
                .logits_dtype = .f16,
            }, true);
        }

        const sig = try frame.commit();
        gpu_sig_pending = sig;

        try drainAnePrefetch(self, crt, l, m);

        try self.compute.wait(sig, self.timeout_ms);
        gpu_sig_pending = null;
        crt.expert_cache.releasePins();
    }

    if (compute_logits) self.last_logits_row = @as(usize, m) - 1;
    const avg_unique: f64 = @as(f64, @floatFromInt(total_unique)) / @as(f64, @floatFromInt(self.layers.len));
    const kv_per_layer: u64 =
        2 * @as(u64, self.config.num_key_value_heads) * (@as(u64, base_pos) + m) * self.config.head_dim * @sizeOf(f16);
    const kv_total: u64 = @as(u64, self.config.num_hidden_layers) * kv_per_layer;
    const head_bytes: u64 = if (compute_logits)
        @as(u64, m) * self.embed_row_alg_bytes + (self.global_head_bytes - self.embed_row_alg_bytes)
    else
        @as(u64, m) * self.embed_row_alg_bytes;
    const layer_weight_bytes: u64 = self.total_layers_non_expert_bytes + total_unique * self.single_expert_bytes;

    return .{
        .num_nodes = m,
        .argmax_tokens = self.out_token_ids_host[0..m],
        .logits_f16 = self.logits_host[0 .. @as(usize, m) * self.config.vocab_size],
        .total_unique_experts = total_unique,
        .avg_unique_experts_per_layer = avg_unique,
        .actual_bytes_moved = layer_weight_bytes + kv_total + head_bytes,
    };
}

// -----------------------------------------------------------------------
// D4 Small Draft Model Batched Tree Expansion & KV Sync
// -----------------------------------------------------------------------

/// Executes a batched draft-tree forward pass for `m = token_ids.len` new
/// tokens placed at tree KV slots `slot_start .. slot_start + m`, attending
/// over committed prefix KV `0..kv_base_pos` and tree KV `0..slot_start + m`
/// via `slot_ancestor_masks`, and returning GPU-computed `[rows, top_k]`
/// softmax top-K token candidates (`encodeTopKLogitsRows`).
///
/// When `commit_kv == true` (`slot_start == 0`), also commits slots `0..m`
/// straight into committed IOSurface `KvTile`s at `kv_base_pos .. +m` in
/// the same Metal 4 command buffer and updates `self.seq_len = kv_base_pos + m`.
/// Zero dynamic heap allocation.
pub fn stepDraftTreeBatch(
    self: *Qwen3Model,
    token_ids: []const u32,
    positions: []const u32,
    slot_start: u32,
    slot_ancestor_masks: []const u64,
    kv_base_pos: u32,
    top_k: u32,
    logits_last_row_only: bool,
    commit_kv: bool,
    ane_o_proj_hook: ?*const AneOProjHook,
) StepError![]const moe.TopKCandidate {
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (token_ids.len == 0 or token_ids.len != positions.len) return error.InvalidArgument;
    if (top_k == 0 or top_k > moe.MAX_TOP_K) return error.InvalidArgument;
    const m: u32 = @intCast(token_ids.len);
    const total_slots: u32 = slot_start + m;
    if (total_slots > self.max_tree_nodes) return error.TreeTooLarge;
    if (slot_ancestor_masks.len < total_slots) return error.InvalidArgument;
    if (commit_kv and (slot_start != 0 or kv_base_pos + m > self.max_seq_len)) return error.PositionOutOfRange;
    if (kv_base_pos > self.max_seq_len) return error.PositionOutOfRange;

    for (0..m) |i| {
        if (token_ids[i] >= self.config.vocab_size) return error.TokenOutOfRange;
        if (positions[i] >= self.max_seq_len) return error.PositionOutOfRange;
    }
    if (self.has_pure_cpu_sme2_dense and ane_o_proj_hook == null) {
        return sme2_lora.stepDraftTreeBatchSme2(
            self,
            token_ids,
            positions,
            slot_start,
            slot_ancestor_masks,
            kv_base_pos,
            top_k,
            logits_last_row_only,
            commit_kv,
        );
    }
    @memcpy(self.tree_token_ids_host[0..m], token_ids);
    @memcpy(self.tree_positions_host[0..m], positions);
    @memcpy(self.tree_ancestor_masks_host[0..total_slots], slot_ancestor_masks[0..total_slots]);

    const h = self.config.hidden_size;
    const q_dim = self.config.qDim();
    const kv_dim = self.config.kvDim();
    const q_slot_off: u64 = @as(u64, slot_start) * q_dim * @sizeOf(f16);
    const kv_slot_off: u64 = @as(u64, slot_start) * kv_dim * @sizeOf(f16);
    const q_sub_bind: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = self.q_bind.offset + q_slot_off };
    const attn_out_sub_bind: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = self.attn_out_bind.offset + q_slot_off };

    if (commit_kv) {
        try config_loader.retireBeforeCommitRange(self, kv_base_pos, m);
    }

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();

    try self.encodeEmbedLookupUnified(&frame, .{
        .weight = self.embed.weight,
        .scale_bias = self.embed.scale_bias,
        .tokens = .{ .token_ids = self.tree_token_ids_bind },
        .out = self.x_bind,
        .m = m,
        .vocab_size = self.config.vocab_size,
        .hidden_size = h,
    }, self.tree_token_ids_host, self.x_host, false);

    for (self.layers, 0..) |layer, l| {
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.x_bind,
            .w = layer.input_layernorm.binding,
            .y = self.x_norm_bind,
            .num_rows = m,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = layer.input_layernorm.dtype,
        }, true);

        try self.encodeQkvProj(&frame, layer.q_proj, layer.k_proj, layer.v_proj, self.x_norm_bind, q_sub_bind, self.k_bind, self.v_bind, m, .batched_gemv, true);

        const k_tree_base = treeKBinding(self, l);
        const v_tree_base = treeVBinding(self, l);
        const k_tree_sub: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = k_tree_base.offset + kv_slot_off };
        const v_tree_sub: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = v_tree_base.offset + kv_slot_off };

        try self.attn_pipes.encodeTreeQkNormRope(&frame, .{
            .q = q_sub_bind,
            .k = self.k_bind,
            .v = self.v_bind,
            .q_norm = layer.q_norm,
            .k_norm = layer.k_norm,
            .positions = self.tree_positions_bind,
            .k_tree_out = k_tree_sub,
            .v_tree_out = v_tree_sub,
            .num_nodes = m,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .rms_eps = self.config.rms_norm_eps,
            .rope_theta = self.config.rope_theta,
            .norm_dtype = layer.qk_norm_dtype,
        }, true);

        try encodeLayerGqaTreeVerify(self, &frame, l, total_slots, kv_base_pos, k_tree_base, v_tree_base, true);

        // Optional ANE placement override for layer 0 `o_proj` (D5).
        const used_ane_o_proj = if (ane_o_proj_hook) |hook| blk: {
            if (l == 0 and m <= hook.max_batch_rows and q_dim == hook.c_in and h == hook.c_out) {
                try self.moe_pipes.encodeCopyStrided(&frame, .{
                    .src = attn_out_sub_bind,
                    .dst = hook.in_bind,
                    .num_rows = m,
                    .copy_cols = q_dim,
                    .src_stride = q_dim,
                    .src_col_off = 0,
                    .dst_stride = q_dim,
                    .dst_col_off = 0,
                }, true);
                const sig0 = try frame.commit();
                try self.compute.wait(sig0, self.timeout_ms);

                const pinfo = try hook.model.predict(hook.plan);
                hook.last_zero_copy_ok.* = pinfo.allOutputsZeroCopy();

                frame = try self.compute.beginFrame(self.timeout_ms);
                try encodeResidualThenRmsNorm(self, &frame, self.x_bind, hook.out_bind, layer.post_attention_layernorm, self.x_norm_bind, m, false);
                break :blk true;
            }
            break :blk false;
        } else false;

        if (!used_ane_o_proj) {
            try encodeProjResidualAndPostNorm(
                self,
                &frame,
                layer.o_proj,
                layer.post_attention_layernorm,
                attn_out_sub_bind,
                self.x_bind,
                self.proj_out_bind,
                self.x_norm_bind,
                m,
                .batched_gemv,
                true,
            );
        }

        switch (self.config.arch) {
            .qwen3_dense => {
                try encodeDenseGateUpAct(
                    self,
                    &frame,
                    layer,
                    self.x_norm_bind,
                    self.dense_gate_bind,
                    self.dense_up_bind,
                    self.dense_act_bind,
                    m,
                    .batched_gemv,
                    true,
                );
                try encodeDownResidual(
                    self,
                    &frame,
                    layer.dense_down,
                    self.dense_act_bind,
                    self.x_bind,
                    self.proj_out_bind,
                    m,
                    .batched_gemv,
                    true,
                );
            },
            .qwen3_moe => {
                const ws = &(self.moe_ws.?);
                const moe_args: moe.MoELayerArgs = .{
                    .x = self.x_norm_bind,
                    .router = layer.router,
                    .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                    .expert_table = layer.expert_table,
                    .workspace = ws,
                    .workspace_buf = self.scratch_buf,
                    .residual = self.x_bind,
                    .out = self.x_bind,
                    .m = m,
                    .num_experts = self.config.num_experts,
                    .top_k = self.config.num_experts_per_tok,
                    .hidden_size = h,
                    .intermediate_size = self.config.moe_intermediate_size,
                    .norm_topk_prob = self.config.norm_topk_prob,
                };
                try self.encodeMoELayerDispatch(&frame, layer, moe_args, true);
            },
        }
    }

    // Optionally commit accepted KV rows straight into IOSurface `KvTile`s
    // inside the same command buffer (eliminates a separate sync roundtrip).
    if (commit_kv) {
        var acc_nodes: [attention.MAX_TREE_NODES]u16 = undefined;
        for (0..m) |i| acc_nodes[i] = @intCast(i);
        var offset: u32 = 0;
        while (offset < m) {
            const cur_base = kv_base_pos + offset;
            const chunk0: u32 = cur_base / self.chunk_tokens;
            const max_end: u32 = (chunk0 + 2) * self.chunk_tokens;
            const take: u32 = @min(m - offset, max_end - cur_base);
            const crosses = ((cur_base + take - 1) / self.chunk_tokens) > chunk0;
            for (0..self.layers.len) |l| {
                const t0 = kvTileAt(self, l, @intCast(chunk0));
                const t1 = if (crosses) kvTileAt(self, l, @intCast(chunk0 + 1)) else null;
                try self.attn_pipes.encodeKvTreeCommit(&frame, .{
                    .k_tree = treeKBinding(self, l),
                    .v_tree = treeVBinding(self, l),
                    .accepted_nodes = .{ .inline_u16 = acc_nodes[offset .. offset + take] },
                    .accepted_count = take,
                    .k_tile0 = t0.k,
                    .v_tile0 = t0.v,
                    .k_tile1 = if (t1) |p| p.k else null,
                    .v_tile1 = if (t1) |p| p.v else null,
                    .num_kv_heads = self.config.num_key_value_heads,
                    .head_dim = self.config.head_dim,
                    .base_pos = cur_base,
                    .chunk_tokens = self.chunk_tokens,
                }, false);
            }
            offset += take;
        }
    }

    const out_rows: u32 = if (logits_last_row_only) 1 else m;
    if (logits_last_row_only) {
        const last_x_bind: metal.BufferBinding = .{
            .buffer = self.scratch_buf,
            .offset = self.x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
        };
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = last_x_bind,
            .w = self.final_norm.binding,
            .y = self.x_norm_bind,
            .num_rows = 1,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = self.final_norm.dtype,
        }, true);
        try self.encodeLinearGemv(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, true);
    } else {
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.x_bind,
            .w = self.final_norm.binding,
            .y = self.x_norm_bind,
            .num_rows = m,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = self.final_norm.dtype,
        }, true);
        try self.encodeLinearBatched(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, m, true);
    }
    try self.moe_pipes.encodeTopKLogitsRows(&frame, .{
        .logits = self.logits_bind,
        .out_candidates = self.topk_bind,
        .num_rows = out_rows,
        .vocab_size = self.config.vocab_size,
        .top_k = top_k,
        .logits_dtype = .f16,
    }, true);

    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);
    if (commit_kv) {
        self.seq_len = kv_base_pos + m;
        try config_loader.retireExcessCompletedChunks(self);
    }
    return self.topk_host[0 .. @as(usize, out_rows) * top_k];
}

// -----------------------------------------------------------------------
// Pure-CPU ARMv9 SME2 Off-GPU Draft Tree Execution (C12, C13, D8 PEARL)
// -----------------------------------------------------------------------

/// GPU FFN half of hybrid wavefront prefill (`G6`): optional attention residual
/// add (`x_in_out += attn_out`), `post_attention_layernorm`, and batched
/// `m`-token Dense SwiGLU (`encodeLinearGemm`) or CSR-deduplicated MoE FFN
/// + residual add directly over zero-copy IOSurface / `WiredArena` buffers.
/// Zero dynamic heap allocation.
pub fn runLayerFfnChunk(
    self: *const Qwen3Model,
    frame: *metal.Compute.Frame,
    layer_idx: usize,
    x_in_out: metal.BufferBinding,
    attn_out: ?metal.BufferBinding,
    m: u32,
    insert_barrier_before: bool,
) StepError!void {
    if (layer_idx >= self.layers.len or m == 0) return error.InvalidArgument;
    const layer = self.layers[layer_idx];
    const h = self.config.hidden_size;

    // Select preallocated 512-token chunk workspace when hybrid prefill is initialized,
    // otherwise reuse the standard tree/decode scratch workspace for `m <= max_tree_nodes`.
    const use_hybrid_ws = if (self.hybrid_rt) |hrt| m <= hrt.chunk_tokens else false;
    if (!use_hybrid_ws and m > self.max_tree_nodes) return error.TreeTooLarge;

    const x_norm_b = if (use_hybrid_ws) self.hybrid_rt.?.x_norm_chunk_bind else self.x_norm_bind;
    const proj_out_b = if (use_hybrid_ws) self.hybrid_rt.?.proj_out_chunk_bind else self.proj_out_bind;
    const ws_buf = if (use_hybrid_ws) self.hybrid_rt.?.ffn_buf else self.scratch_buf;

    if (attn_out) |ao| {
        try encodeResidualThenRmsNorm(self, frame, x_in_out, ao, layer.post_attention_layernorm, x_norm_b, m, insert_barrier_before);
    } else {
        try self.attn_pipes.encodeRmsNorm(frame, .{
            .x = x_in_out,
            .w = layer.post_attention_layernorm.binding,
            .y = x_norm_b,
            .num_rows = m,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = layer.post_attention_layernorm.dtype,
        }, insert_barrier_before);
    }

    switch (self.config.arch) {
        .qwen3_dense => {
            const dg_b = if (use_hybrid_ws) self.hybrid_rt.?.dense_gate_chunk_bind else self.dense_gate_bind;
            const du_b = if (use_hybrid_ws) self.hybrid_rt.?.dense_up_chunk_bind else self.dense_up_bind;
            const da_b = if (use_hybrid_ws) self.hybrid_rt.?.dense_act_chunk_bind else self.dense_act_bind;
            try encodeDenseGateUpAct(self, frame, layer, x_norm_b, dg_b, du_b, da_b, m, .gemm_wide, true);
            try encodeDownResidual(self, frame, layer.dense_down, da_b, x_in_out, proj_out_b, m, .gemm_wide, true);
        },
        .qwen3_moe => {
            const ws_ptr: *const moe.MoeWorkspace = if (use_hybrid_ws)
                &(self.hybrid_rt.?.moe_ws_chunk.?)
            else
                &(self.moe_ws.?);
            const moe_args: moe.MoELayerArgs = .{
                .x = x_norm_b,
                .router = layer.router,
                .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                .expert_table = layer.expert_table,
                .workspace = ws_ptr,
                .workspace_buf = ws_buf,
                .residual = x_in_out,
                .out = x_in_out,
                .m = m,
                .num_experts = self.config.num_experts,
                .top_k = self.config.num_experts_per_tok,
                .hidden_size = h,
                .intermediate_size = self.config.moe_intermediate_size,
                .norm_topk_prob = self.config.norm_topk_prob,
            };
            try self.encodeMoELayerDispatch(frame, layer, moe_args, true);
        },
    }
}

/// Initializes the reusable 2-chunk Hybrid ANE/GPU Wavefront Prefill runtime
/// (`A1`, `A3`, `G6`, `ADR-0010`), compiling static power-of-two KV-bucket ANE
/// attention graphs per layer and preallocating double-buffered IOSurface
/// activation tiles + 512-token GPU FFN chunk scratch.
pub fn initHybridPrefill(
    self: *Qwen3Model,
    allocator: std.mem.Allocator,
    opts: HybridPrefillOptions,
) LoadError!void {
    if (self.hybrid_rt != null) return;
    const c_tok = self.chunk_tokens;
    const h = self.config.hidden_size;
    const hd = self.config.head_dim;
    if ((c_tok % metal.KV_TILE_ROW_ALIGN_F16) != 0 or
        (h % metal.KV_TILE_ROW_ALIGN_F16) != 0 or
        (hd % metal.KV_TILE_ROW_ALIGN_F16) != 0)
    {
        return error.HybridPrefillUnsupported;
    }
    const geom: wavefront.AneAttentionGeometry = .{
        .hidden_size = h,
        .num_q_heads = self.config.num_attention_heads,
        .num_kv_heads = self.config.num_key_value_heads,
        .head_dim = hd,
        .chunk_tokens = c_tok,
    };
    if (!geom.validate()) return error.HybridPrefillUnsupported;

    // Build ascending power-of-two static KV buckets starting at `chunk_tokens`.
    const max_cap: u32 = @min(opts.max_bucket, self.num_chunks * c_tok);
    var buckets: [wavefront.MAX_STATIC_BUCKETS]u32 = @splat(0);
    var num_buckets: usize = 0;
    var b_len: u32 = c_tok;
    while (num_buckets < wavefront.MAX_STATIC_BUCKETS) {
        buckets[num_buckets] = b_len;
        num_buckets += 1;
        if (b_len >= max_cap) break;
        const next_b = std.math.mul(u32, b_len, 2) catch break;
        if (next_b > opts.max_bucket * 2) break;
        b_len = next_b;
    }
    if (num_buckets == 0) return error.HybridPrefillUnsupported;

    const num_layers: usize = self.layers.len;
    const num_chunks: usize = self.num_chunks;

    // Compute GPU FFN chunk arena footprint (preallocated once for `chunk_tokens`).
    const c_usize: usize = c_tok;
    const moe_ws_bytes: usize = if (self.config.arch == .qwen3_moe)
        try moe.MoeWorkspace.requiredBytes(.{
            .max_tokens = c_tok,
            .num_experts = self.config.num_experts,
            .top_k = self.config.num_experts_per_tok,
            .hidden_size = h,
            .intermediate_size = self.config.moe_intermediate_size,
        })
    else
        0;
    const dense_bytes: usize = if (self.config.arch == .qwen3_dense)
        3 * amf.align64(c_usize * @as(usize, self.config.intermediate_size) * @sizeOf(f16))
    else
        0;
    const ffn_raw: usize =
        amf.align64(c_usize * @sizeOf(u32)) + // chunk_token_ids
        2 * amf.align64(c_usize * @as(usize, h) * @sizeOf(f16)) + // x_norm_chunk, proj_out_chunk
        moe_ws_bytes +
        dense_bytes +
        4 * page.APPLE_PAGE_SIZE;
    const ffn_arena_bytes = try page.alignUp(ffn_raw);

    // Estimate IOSurface tile bytes and verify total wired budget.
    var iosurface_bytes: u64 = 0;
    iosurface_bytes += 6 * @as(u64, try page.alignUp(c_usize * @as(usize, h) * @sizeOf(f16)));
    for (0..num_buckets) |bi| {
        const bl: usize = buckets[bi];
        iosurface_bytes += 2 * @as(u64, try page.alignUp(c_usize * bl * @sizeOf(f16)));
        if (bl > c_tok) {
            const past_rows: usize = @as(usize, self.config.num_key_value_heads) * (bl - c_usize);
            iosurface_bytes += 4 * @as(u64, try page.alignUp(past_rows * @as(usize, hd) * @sizeOf(f16)));
        }
    }
    const extra_wired: u64 = ffn_arena_bytes + iosurface_bytes;
    const rem_limit = self.wired_budget_bytes -| self.total_wired_bytes;
    const rem_budget: budget_mod.Budget = .{
        .limit_bytes = rem_limit,
        .binding_limit = .configured_cap,
        .raw_limit_bytes = rem_limit,
    };
    try rem_budget.checkPlan(extra_wired);

    var ffn_arena = try arena_mod.WiredArena.init(ffn_arena_bytes, rem_budget);
    errdefer ffn_arena.deinit();
    const ffn_buf = try metal.Buffer.wrap(self.device, ffn_arena.bytes());
    errdefer ffn_buf.close();

    const tok_raw = try ffn_arena.allocAligned(c_usize * @sizeOf(u32), 64);
    const xn_raw = try ffn_arena.allocAligned(c_usize * @as(usize, h) * @sizeOf(f16), 64);
    const po_raw = try ffn_arena.allocAligned(c_usize * @as(usize, h) * @sizeOf(f16), 64);
    @memset(tok_raw, 0);
    const moe_ws_chunk: ?moe.MoeWorkspace = if (self.config.arch == .qwen3_moe)
        try moe.MoeWorkspace.init(&ffn_arena, .{
            .max_tokens = c_tok,
            .num_experts = self.config.num_experts,
            .top_k = self.config.num_experts_per_tok,
            .hidden_size = h,
            .intermediate_size = self.config.moe_intermediate_size,
        })
    else
        null;
    var dg_b: metal.BufferBinding = .{ .buffer = ffn_buf, .offset = 0 };
    var du_b: metal.BufferBinding = .{ .buffer = ffn_buf, .offset = 0 };
    var da_b: metal.BufferBinding = .{ .buffer = ffn_buf, .offset = 0 };
    if (self.config.arch == .qwen3_dense) {
        const inter_b = c_usize * @as(usize, self.config.intermediate_size) * @sizeOf(f16);
        const dg = try ffn_arena.allocAligned(inter_b, 64);
        const du = try ffn_arena.allocAligned(inter_b, 64);
        const da = try ffn_arena.allocAligned(inter_b, 64);
        dg_b = .{ .buffer = ffn_buf, .offset = ffn_arena.offsetOf(dg.ptr) };
        du_b = .{ .buffer = ffn_buf, .offset = ffn_arena.offsetOf(du.ptr) };
        da_b = .{ .buffer = ffn_buf, .offset = ffn_arena.offsetOf(da.ptr) };
    }

    // Allocate double-buffered zero-copy IOSurface tiles.
    var x_tiles: [2]metal.KvTile = undefined;
    var x_norm_tiles: [2]metal.KvTile = undefined;
    var attn_out_tiles: [2]metal.KvTile = undefined;
    var mask_tiles: [2][wavefront.MAX_STATIC_BUCKETS]metal.KvTile = undefined;
    var k_past_tiles: [2][wavefront.MAX_STATIC_BUCKETS]?metal.KvTile = @splat(@splat(null));
    var v_past_tiles: [2][wavefront.MAX_STATIC_BUCKETS]?metal.KvTile = @splat(@splat(null));
    var slots_inited: usize = 0;
    errdefer {
        for (0..slots_inited) |s| {
            for (0..num_buckets) |bi| {
                if (v_past_tiles[s][bi]) |t| t.close();
                if (k_past_tiles[s][bi]) |t| t.close();
                mask_tiles[s][bi].close();
            }
            attn_out_tiles[s].close();
            x_norm_tiles[s].close();
            x_tiles[s].close();
        }
    }
    for (0..2) |s| {
        x_tiles[s] = try metal.KvTile.init(self.device, h, c_tok, .{ .alias_buffer = true });
        errdefer x_tiles[s].close();
        x_norm_tiles[s] = try metal.KvTile.init(self.device, h, c_tok, .{ .alias_buffer = true });
        errdefer x_norm_tiles[s].close();
        attn_out_tiles[s] = try metal.KvTile.init(self.device, h, c_tok, .{ .alias_buffer = true });
        errdefer attn_out_tiles[s].close();
        var b_done: usize = 0;
        errdefer {
            for (0..b_done) |bi| {
                if (v_past_tiles[s][bi]) |t| t.close();
                if (k_past_tiles[s][bi]) |t| t.close();
                mask_tiles[s][bi].close();
            }
        }
        for (0..num_buckets) |bi| {
            const bl = buckets[bi];
            mask_tiles[s][bi] = try metal.KvTile.init(self.device, bl, c_tok, .{});
            errdefer mask_tiles[s][bi].close();
            if (bl > c_tok) {
                const past_rows = self.config.num_key_value_heads * (bl - c_tok);
                k_past_tiles[s][bi] = try metal.KvTile.init(self.device, hd, past_rows, .{});
                errdefer if (k_past_tiles[s][bi]) |t| t.close();
                v_past_tiles[s][bi] = try metal.KvTile.init(self.device, hd, past_rows, .{});
            }
            b_done += 1;
        }
        slots_inited += 1;
    }

    // Compile static-shape ANE attention buckets per layer from model weights.
    const ane_buckets = try allocator.alloc(wavefront.AneAttentionBucket, num_layers * num_buckets);
    var ab_done: usize = 0;
    errdefer {
        for (0..ab_done) |i| ane_buckets[i].close();
        allocator.free(ane_buckets);
    }
    for (0..num_layers) |l| {
        const layer = self.layers[l];
        const w_q = try self.extractLinearWeightsF16(allocator, layer.shard_idx, layer.q_proj);
        defer allocator.free(w_q);
        const w_k = try self.extractLinearWeightsF16(allocator, layer.shard_idx, layer.k_proj);
        defer allocator.free(w_k);
        const w_v = try self.extractLinearWeightsF16(allocator, layer.shard_idx, layer.v_proj);
        defer allocator.free(w_v);
        const w_o = try self.extractLinearWeightsF16(allocator, layer.shard_idx, layer.o_proj);
        defer allocator.free(w_o);

        for (0..num_buckets) |bi| {
            ane_buckets[l * num_buckets + bi] = try wavefront.AneAttentionBucket.initFromWeights(
                allocator,
                geom,
                buckets[bi],
                w_q,
                w_k,
                w_v,
                w_o,
                .cpu_and_neural_engine,
            );
            ab_done += 1;
        }
    }

    // Pre-bind zero-copy `AnePlan`s for every `(layer, chunk)` writing K/V
    // straight into committed IOSurface `self.kv_tiles`.
    const bound_bucket_idx = try allocator.alloc(usize, num_chunks);
    errdefer allocator.free(bound_bucket_idx);
    const bound_uses_direct_past = try allocator.alloc(bool, num_chunks);
    errdefer allocator.free(bound_uses_direct_past);
    const bound_plans = try allocator.alloc(wavefront.AneAttentionBucket.BoundPlan, num_layers * num_chunks);
    var bp_done: usize = 0;
    errdefer {
        for (0..bp_done) |i| bound_plans[i].close();
        allocator.free(bound_plans);
    }

    for (0..num_chunks) |c_idx| {
        const total_toks: u32 = @intCast((c_idx + 1) * c_usize);
        const bi = wavefront.selectBucketIndex(total_toks, buckets[0..num_buckets]) orelse (num_buckets - 1);
        bound_bucket_idx[c_idx] = bi;
        bound_uses_direct_past[c_idx] = (c_idx == 1 and buckets[bi] == 2 * c_tok);
    }

    for (0..num_layers) |l| {
        for (0..num_chunks) |c_idx| {
            const bi = bound_bucket_idx[c_idx];
            const slot: usize = c_idx & 1;
            const ab = ane_buckets[l * num_buckets + bi];
            const out_kv = kvTileAt(self, l, c_idx);
            const k_past: ?metal.KvTile = if (buckets[bi] == c_tok)
                null
            else if (bound_uses_direct_past[c_idx])
                kvTileAt(self, l, 0).k
            else
                k_past_tiles[slot][bi];
            const v_past: ?metal.KvTile = if (buckets[bi] == c_tok)
                null
            else if (bound_uses_direct_past[c_idx])
                kvTileAt(self, l, 0).v
            else
                v_past_tiles[slot][bi];

            bound_plans[l * num_chunks + c_idx] = try ab.bindTiles(
                x_norm_tiles[slot],
                k_past,
                v_past,
                mask_tiles[slot][bi],
                attn_out_tiles[slot],
                out_kv.k,
                out_kv.v,
            );
            bp_done += 1;
        }
    }

    // Register FFN chunk buffer and activation alias tiles in Metal 4 residency set.
    try self.compute.makeResident(&.{ffn_buf});
    try self.compute.makeTilesResident(&.{
        x_tiles[0],        x_tiles[1],
        x_norm_tiles[0],   x_norm_tiles[1],
        attn_out_tiles[0], attn_out_tiles[1],
    });

    const wf_sched = try wavefront.WavefrontPrefill.init(allocator);
    errdefer wf_sched.deinit(allocator);

    const hrt = try allocator.create(HybridPrefillRuntime);
    hrt.* = .{
        .strategy = opts.strategy,
        .chunk_tokens = c_tok,
        .num_layers = @intCast(num_layers),
        .num_chunks = @intCast(num_chunks),
        .num_buckets = num_buckets,
        .buckets = buckets,
        .wavefront_sched = wf_sched,
        .ane_buckets = ane_buckets,
        .bound_plans = bound_plans,
        .bound_bucket_idx = bound_bucket_idx,
        .bound_uses_direct_past = bound_uses_direct_past,
        .x_tiles = x_tiles,
        .x_norm_tiles = x_norm_tiles,
        .attn_out_tiles = attn_out_tiles,
        .mask_tiles = mask_tiles,
        .k_past_tiles = k_past_tiles,
        .v_past_tiles = v_past_tiles,
        .ffn_arena = ffn_arena,
        .ffn_buf = ffn_buf,
        .chunk_token_ids_host = @alignCast(std.mem.bytesAsSlice(u32, tok_raw)),
        .chunk_token_ids_bind = .{ .buffer = ffn_buf, .offset = ffn_arena.offsetOf(tok_raw.ptr) },
        .x_norm_chunk_bind = .{ .buffer = ffn_buf, .offset = ffn_arena.offsetOf(xn_raw.ptr) },
        .proj_out_chunk_bind = .{ .buffer = ffn_buf, .offset = ffn_arena.offsetOf(po_raw.ptr) },
        .moe_ws_chunk = moe_ws_chunk,
        .dense_gate_chunk_bind = dg_b,
        .dense_up_chunk_bind = du_b,
        .dense_act_chunk_bind = da_b,
        .total_wired_bytes = extra_wired,
    };
    self.hybrid_rt = hrt;
    self.total_wired_bytes += extra_wired;
}

fn encodeEmbedChunkForHybrid(
    self: *Qwen3Model,
    hrt: *HybridPrefillRuntime,
    frame: *metal.Compute.Frame,
    tokens: []const u32,
    chunk_idx: u32,
    slot: u1,
    barrier_before: bool,
) StepError!void {
    const c_tok: usize = hrt.chunk_tokens;
    const start: usize = @as(usize, chunk_idx) * c_tok;
    const valid: usize = @min(c_tok, tokens.len -| start);
    for (0..c_tok) |i| {
        hrt.chunk_token_ids_host[i] = if (i < valid) tokens[start + i] else 0;
    }
    const x_b: metal.BufferBinding = .{ .buffer = hrt.x_tiles[slot].aliasBuffer().?, .offset = 0 };
    const xn_b: metal.BufferBinding = .{ .buffer = hrt.x_norm_tiles[slot].aliasBuffer().?, .offset = 0 };
    try self.encodeEmbedLookupUnified(frame, .{
        .weight = self.embed.weight,
        .scale_bias = self.embed.scale_bias,
        .tokens = .{ .token_ids = hrt.chunk_token_ids_bind },
        .out = x_b,
        .m = hrt.chunk_tokens,
        .vocab_size = self.config.vocab_size,
        .hidden_size = self.config.hidden_size,
    }, hrt.chunk_token_ids_host, null, barrier_before);
    try self.attn_pipes.encodeRmsNorm(frame, .{
        .x = x_b,
        .w = self.layers[0].input_layernorm.binding,
        .y = xn_b,
        .num_rows = hrt.chunk_tokens,
        .hidden_dim = self.config.hidden_size,
        .eps = self.config.rms_norm_eps,
        .w_dtype = self.layers[0].input_layernorm.dtype,
    }, true);
}

/// Executes 2-chunk overlapping Hybrid ANE/GPU Wavefront Prefill (`A1`, `G6`,
/// `ADR-0010`) over `tokens`, overlapping ANE attention `A(l, c_next)` (writing
/// K/V directly into IOSurface `KvTile`s) with GPU FFN/MoE `F(l, c_cur)`
/// (`runLayerFfnChunk`). Zero dynamic heap allocation on the hot path.
pub fn prefillHybridWavefront(
    self: *Qwen3Model,
    tokens: []const u32,
    compute_logits: bool,
) StepError!HybridPrefillResult {
    const hrt = self.hybrid_rt orelse return error.HybridPrefillNotEnabled;
    if (tokens.len == 0 or tokens.len > self.max_seq_len) return error.PositionOutOfRange;
    for (tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }

    const c_tok: u32 = hrt.chunk_tokens;
    const num_chunks: u32 = @intCast((tokens.len + c_tok - 1) / c_tok);
    if (num_chunks > hrt.num_chunks) return error.PositionOutOfRange;

    // Embed chunk 0 (and chunk 1 if >= 2 chunks) into slots 0 & 1 before wavefront starts.
    {
        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try encodeEmbedChunkForHybrid(self, hrt, &frame, tokens, 0, 0, false);
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
    }
    if (num_chunks >= 2) {
        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try encodeEmbedChunkForHybrid(self, hrt, &frame, tokens, 1, 1, false);
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
    }

    const Ctx = struct {
        model: *Qwen3Model,
        hrt: *HybridPrefillRuntime,
        tokens: []const u32,
        num_chunks: u32,
        compute_logits: bool,
        all_zero_copy: bool = true,
        all_use_ane: bool = true,

        fn copyPastKv(c: *@This(), layer_idx: usize, chunk_idx: u32, slot: u1, bi: usize) !void {
            const c_u: usize = c.hrt.chunk_tokens;
            const hd: usize = c.model.config.head_dim;
            const n_kv: usize = c.model.config.num_key_value_heads;
            const past_cap: usize = c.hrt.buckets[bi] - c_u;

            var kg = try c.hrt.k_past_tiles[slot][bi].?.lock(false);
            defer kg.release();
            var vg = try c.hrt.v_past_tiles[slot][bi].?.lock(false);
            defer vg.release();
            const k_dst = kg.f16Slice();
            const v_dst = vg.f16Slice();

            for (0..chunk_idx) |pc| {
                const pair = kvTileAt(c.model, layer_idx, pc);
                var sk = try pair.k.lock(true);
                defer sk.release();
                var sv = try pair.v.lock(true);
                defer sv.release();
                const ks = sk.f16Slice();
                const vs = sv.f16Slice();
                for (0..n_kv) |h_idx| {
                    const src_off = h_idx * c_u * hd;
                    const dst_off = (h_idx * past_cap + pc * c_u) * hd;
                    @memcpy(k_dst[dst_off .. dst_off + c_u * hd], ks[src_off .. src_off + c_u * hd]);
                    @memcpy(v_dst[dst_off .. dst_off + c_u * hd], vs[src_off .. src_off + c_u * hd]);
                }
            }
        }

        fn aneStep(c: *@This(), task: wavefront.StepTask) anyerror!void {
            const bi = c.hrt.bound_bucket_idx[task.chunk];
            const bucket_len = c.hrt.buckets[bi];
            const valid_past: u32 = task.chunk * c.hrt.chunk_tokens;
            const valid_chunk: u32 = @intCast(@min(@as(usize, c.hrt.chunk_tokens), c.tokens.len - valid_past));

            {
                var mg = try c.hrt.mask_tiles[task.slot][bi].lock(false);
                errdefer mg.release();
                wavefront.fillCausalBucketMask(mg.f16Slice(), c.hrt.chunk_tokens, bucket_len, valid_past, valid_chunk);
                try mg.unlock();
            }

            if (task.chunk > 0 and !c.hrt.bound_uses_direct_past[task.chunk]) {
                try c.copyPastKv(task.layer, task.chunk, task.slot, bi);
            }

            const ab = c.hrt.ane_buckets[@as(usize, task.layer) * c.hrt.num_buckets + bi];
            const bp = c.hrt.bound_plans[@as(usize, task.layer) * c.hrt.num_chunks + task.chunk];
            const pinfo = try ab.run(bp);
            if (!pinfo.allOutputsZeroCopy()) c.all_zero_copy = false;
            if (!ab.model_info.usesNeuralEngine()) c.all_use_ane = false;
        }

        fn gpuStep(c: *@This(), task: wavefront.StepTask) anyerror!void {
            const m = c.hrt.chunk_tokens;
            const h = c.model.config.hidden_size;
            const x_b: metal.BufferBinding = .{ .buffer = c.hrt.x_tiles[task.slot].aliasBuffer().?, .offset = 0 };
            const xn_b: metal.BufferBinding = .{ .buffer = c.hrt.x_norm_tiles[task.slot].aliasBuffer().?, .offset = 0 };
            const ao_b: metal.BufferBinding = .{ .buffer = c.hrt.attn_out_tiles[task.slot].aliasBuffer().?, .offset = 0 };

            var frame = try c.model.compute.beginFrame(c.model.timeout_ms);
            errdefer frame.abort();

            try c.model.runLayerFfnChunk(&frame, task.layer, x_b, ao_b, m, false);

            if (task.layer + 1 < c.hrt.num_layers) {
                try c.model.attn_pipes.encodeRmsNorm(&frame, .{
                    .x = x_b,
                    .w = c.model.layers[task.layer + 1].input_layernorm.binding,
                    .y = xn_b,
                    .num_rows = m,
                    .hidden_dim = h,
                    .eps = c.model.config.rms_norm_eps,
                    .w_dtype = c.model.layers[task.layer + 1].input_layernorm.dtype,
                }, true);
            } else {
                if (c.compute_logits and task.chunk + 1 == c.num_chunks) {
                    const valid_past: usize = @as(usize, task.chunk) * m;
                    const last_row: u64 = (c.tokens.len - valid_past) - 1;
                    const last_x: metal.BufferBinding = .{
                        .buffer = x_b.buffer,
                        .offset = last_row * h * @sizeOf(f16),
                    };
                    try c.model.attn_pipes.encodeRmsNorm(&frame, .{
                        .x = last_x,
                        .w = c.model.final_norm.binding,
                        .y = c.model.x_norm_bind,
                        .num_rows = 1,
                        .hidden_dim = h,
                        .eps = c.model.config.rms_norm_eps,
                        .w_dtype = c.model.final_norm.dtype,
                    }, true);
                    try c.model.encodeLinearGemv(&frame, c.model.lm_head, c.model.x_norm_bind, c.model.logits_bind, true);
                    try c.model.moe_pipes.encodeArgmax(&frame, .{
                        .logits = c.model.logits_bind,
                        .out_token_id = c.model.out_token_id_bind,
                        .vocab_size = c.model.config.vocab_size,
                    }, true);
                }
                // Prepare chunk `task.chunk + 2` in `task.slot` (guaranteed free
                // before `A(0, task.chunk + 2)` by the 2-chunk wavefront schedule).
                if (task.chunk + 2 < c.num_chunks) {
                    try encodeEmbedChunkForHybrid(c.model, c.hrt, &frame, c.tokens, task.chunk + 2, task.slot, true);
                }
            }

            const sig = try frame.commit();
            try c.model.compute.wait(sig, c.model.timeout_ms);
        }
    };

    var ctx: Ctx = .{
        .model = self,
        .hrt = hrt,
        .tokens = tokens,
        .num_chunks = num_chunks,
        .compute_logits = compute_logits,
    };
    const wf_stats = hrt.wavefront_sched.runWavefrontTyped(
        Ctx,
        num_chunks,
        hrt.num_layers,
        &ctx,
        Ctx.aneStep,
        Ctx.gpuStep,
    ) catch return error.WavefrontFailed;

    self.seq_len = @intCast(tokens.len);
    if (compute_logits) self.last_logits_row = 0;
    return .{
        .tokens_prefilled = @intCast(tokens.len),
        .argmax_token = if (compute_logits) self.out_token_id_host.* else 0,
        .wavefront_stats = wf_stats,
        .all_outputs_zero_copy = ctx.all_zero_copy,
        .all_buckets_use_ane = ctx.all_use_ane,
    };
}

/// Evaluates whether ANE hybrid wavefront prefill should handle a prompt of
/// `prompt_tokens` tokens under this model's `prefill_mode`, compiled
/// `hybrid_rt`, and resolved `chip_profile` (`C16`, `ADR-0021`).
pub fn shouldUseHybridWavefront(
    self: *const Qwen3Model,
    prompt_tokens: u32,
    measured_gpu_chunk_ms: ?f64,
    measured_ane_wavefront_chunk_ms: ?f64,
) bool {
    if (self.prefill_mode == .gpu or self.hybrid_rt == null or prompt_tokens <= self.chunk_tokens) {
        return false;
    }
    if (self.prefill_mode == .hybrid) {
        return true;
    }
    return wavefront.shouldUseWavefront(
        self.chip_profile,
        prompt_tokens,
        true,
        measured_gpu_chunk_ms,
        measured_ane_wavefront_chunk_ms,
    );
}

/// Prefills `tokens[0..tokens.len]` using Hybrid ANE/GPU Wavefront Prefill
/// when `shouldUseHybridWavefront` selects ANE wavefront (`A1`, `C16`),
/// otherwise using GPU causal chunked prefill (`prefillChunk` / `prefillToken`).
/// Returns the greedy argmax next token when `compute_logits == true`, else `0`.
pub fn prefillPrompt(
    self: *Qwen3Model,
    tokens: []const u32,
    compute_logits: bool,
) StepError!u32 {
    if (tokens.len == 0) return error.InvalidArgument;
    const prompt_len_u32: u32 = @intCast(@min(tokens.len, std.math.maxInt(u32)));
    if (self.shouldUseHybridWavefront(prompt_len_u32, null, null)) {
        const res = try self.prefillHybridWavefront(tokens, compute_logits);
        return res.argmax_token;
    }
    if (self.usesWideGpuPrefill()) {
        return self.prefillChunkWithOptions(tokens, 0, .{
            .compute_logits = compute_logits,
            .preserve_all_top_hidden = false,
        });
    }
    if (self.max_tree_nodes > 1) {
        var pos: usize = 0;
        var last_tok: u32 = 0;
        while (pos < tokens.len) {
            const take = @min(@as(usize, self.max_tree_nodes), tokens.len - pos);
            const is_last = (pos + take == tokens.len);
            last_tok = try self.prefillChunk(tokens[pos .. pos + take], @intCast(pos), compute_logits and is_last);
            pos += take;
        }
        return last_tok;
    }
    for (tokens[0 .. tokens.len - 1], 0..) |tid, i| {
        try self.prefillToken(tid, @intCast(i));
    }
    if (compute_logits) {
        return self.stepDecode(tokens[tokens.len - 1], @intCast(tokens.len - 1));
    }
    try self.prefillToken(tokens[tokens.len - 1], @intCast(tokens.len - 1));
    return 0;
}

// -----------------------------------------------------------------------
// Weight Extraction Helpers (Startup Only) & Real-Checkpoint A2 Capture
// -----------------------------------------------------------------------

/// Extracts a row-major `[lin.n, lin.k]` fp16 copy of a linear weight from
/// wired shard memory (dequantizing Q3/Q4 or converting BF16 -> F16 at startup).
pub fn extractLinearWeightsF16(
    self: *const Qwen3Model,
    allocator: std.mem.Allocator,
    shard_idx: u16,
    lin: LinearBinding,
) LoadError![]f16 {
    const shard_bytes = self.shards[shard_idx].arena.bytes();
    const n: usize = lin.n;
    const k: usize = lin.k;
    const out = try allocator.alloc(f16, n * k);
    errdefer allocator.free(out);
    if (lin.layout == .sme2_panel64) {
        try sme2_lora.unpackPanel64ToF16(
            lin.panelDType(),
            sme2_lora.amfParamKindToSme(lin.param_kind),
            lin.sme_packed.?,
            n,
            k,
            out,
        );
        return out;
    }
    const w_off: usize = @intCast(lin.weight.offset);

    switch (lin.dtype) {
        .f16 => {
            const src: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, shard_bytes[w_off .. w_off + n * k * 2]));
            @memcpy(out, src);
        },
        .bf16 => {
            const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, shard_bytes[w_off .. w_off + n * k * 2]));
            for (src, 0..) |bits, i| out[i] = @floatCast(quant.bf16ToF32(bits));
        },
        .q4_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q4, .group_size = 64 });
            const groups = try Ops.groupsPerRow(k);
            const rb = try Ops.rowWeightBytes(k);
            const sb_off: usize = @intCast(lin.scale_bias.?.offset);
            const sb: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                quant.ScaleBias,
                shard_bytes[sb_off .. sb_off + n * groups * @sizeOf(quant.ScaleBias)],
            ));
            var gbuf: [64]f32 = undefined;
            for (0..n) |row| {
                for (0..groups) |g| {
                    const goff = w_off + row * rb + g * Ops.groupWeightBytes();
                    Ops.dequantizeGroup(shard_bytes[goff..][0..Ops.groupWeightBytes()], sb[row * groups + g], &gbuf);
                    for (0..64) |j| out[row * k + g * 64 + j] = @floatCast(gbuf[j]);
                }
            }
        },
        .q3_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q3, .group_size = 64 });
            const groups = try Ops.groupsPerRow(k);
            const rb = try Ops.rowWeightBytes(k);
            const sb_off: usize = @intCast(lin.scale_bias.?.offset);
            const sb: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                quant.ScaleBias,
                shard_bytes[sb_off .. sb_off + n * groups * @sizeOf(quant.ScaleBias)],
            ));
            var gbuf: [64]f32 = undefined;
            for (0..n) |row| {
                for (0..groups) |g| {
                    const goff = w_off + row * rb + g * Ops.groupWeightBytes();
                    Ops.dequantizeGroup(shard_bytes[goff..][0..Ops.groupWeightBytes()], sb[row * groups + g], &gbuf);
                    for (0..64) |j| out[row * k + g * 64 + j] = @floatCast(gbuf[j]);
                }
            }
        },
        .q2_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q2, .group_size = 64 });
            const groups = try Ops.groupsPerRow(k);
            const rb = try Ops.rowWeightBytes(k);
            const sb_off: usize = @intCast(lin.scale_bias.?.offset);
            const sb: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                quant.ScaleBias,
                shard_bytes[sb_off .. sb_off + n * groups * @sizeOf(quant.ScaleBias)],
            ));
            var gbuf: [64]f32 = undefined;
            for (0..n) |row| {
                for (0..groups) |g| {
                    const goff = w_off + row * rb + g * Ops.groupWeightBytes();
                    Ops.dequantizeGroup(shard_bytes[goff..][0..Ops.groupWeightBytes()], sb[row * groups + g], &gbuf);
                    for (0..64) |j| out[row * k + g * 64 + j] = @floatCast(gbuf[j]);
                }
            }
        },
    }
    return out;
}

/// Extracts all layers' MoE router gate weights (`[num_experts, hidden_size]`
/// fp16 per layer), optionally folding each layer's `post_attention_layernorm`
/// channel scales (`W_eff[e, c] = W_router[e, c] * ln[c]`) so ANE cross-layer
/// prediction over unnormalized residual `x_l` preserves exact target channel scaling.
pub fn extractRouterWeightsF16(
    self: *const Qwen3Model,
    allocator: std.mem.Allocator,
    fold_post_attn_norm: bool,
) LoadError![][]f16 {
    if (self.config.arch != .qwen3_moe) return error.InvalidConfig;
    const num_layers: usize = self.layers.len;
    const n_exp: usize = self.config.num_experts;
    const h: usize = self.config.hidden_size;

    const out = try allocator.alloc([]f16, num_layers);
    var built: usize = 0;
    errdefer {
        for (0..built) |i| allocator.free(out[i]);
        allocator.free(out);
    }

    const ln_f32 = try allocator.alloc(f32, h);
    defer allocator.free(ln_f32);

    for (0..num_layers) |l| {
        const layer = self.layers[l];
        const shard_bytes = self.shards[layer.shard_idx].arena.bytes();

        if (fold_post_attn_norm) {
            const ln_off: usize = @intCast(layer.post_attention_layernorm.binding.offset);
            const raw_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, shard_bytes[ln_off .. ln_off + h * 2]));
            for (0..h) |c| ln_f32[c] = quant.floatBitsToF32(layer.post_attention_layernorm.dtype, raw_u16[c]);
        } else {
            @memset(ln_f32, 1.0);
        }

        const w_f16 = try allocator.alloc(f16, n_exp * h);
        errdefer allocator.free(w_f16);
        if (layer.router_layout == .sme2_panel64) {
            try sme2_lora.unpackPanel64ToF16(
                layer.router_panel_dtype orelse return error.UnexpectedTensorDType,
                sme2_lora.amfParamKindToSme(layer.router_param_kind),
                layer.router_sme_packed.?,
                n_exp,
                h,
                w_f16,
            );
            if (fold_post_attn_norm) {
                for (0..n_exp) |e| {
                    for (0..h) |c| {
                        w_f16[e * h + c] = @floatCast(@as(f32, @floatCast(w_f16[e * h + c])) * ln_f32[c]);
                    }
                }
            }
        } else switch (layer.router) {
            .weights => |rw| {
                const r_off: usize = @intCast(rw.binding.offset);
                switch (rw.dtype) {
                    .f16 => {
                        const src: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, shard_bytes[r_off .. r_off + n_exp * h * 2]));
                        for (0..n_exp) |e| {
                            for (0..h) |c| w_f16[e * h + c] = @floatCast(@as(f32, @floatCast(src[e * h + c])) * ln_f32[c]);
                        }
                    },
                    .bf16 => {
                        const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, shard_bytes[r_off .. r_off + n_exp * h * 2]));
                        for (0..n_exp) |e| {
                            for (0..h) |c| w_f16[e * h + c] = @floatCast(quant.bf16ToF32(src[e * h + c]) * ln_f32[c]);
                        }
                    },
                    .f32 => {
                        const src: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, shard_bytes[r_off .. r_off + n_exp * h * 4]));
                        for (0..n_exp) |e| {
                            for (0..h) |c| w_f16[e * h + c] = @floatCast(src[e * h + c] * ln_f32[c]);
                        }
                    },
                }
            },
            .quant_weights => |rq| {
                const w_lin: LinearBinding = .{
                    .weight = rq.qweight,
                    .scale_bias = rq.scale_bias,
                    .n = self.config.num_experts,
                    .k = self.config.hidden_size,
                    .dtype = quant.WeightDType.fromQuant(rq.bits),
                    .alg_bytes = 0,
                };
                const raw_f16 = try self.extractLinearWeightsF16(allocator, layer.shard_idx, w_lin);
                defer allocator.free(raw_f16);
                for (0..n_exp) |e| {
                    for (0..h) |c| w_f16[e * h + c] = @floatCast(@as(f32, @floatCast(raw_f16[e * h + c])) * ln_f32[c]);
                }
            },
            .quant_format => return error.InvalidConfig,
            .logits => return error.InvalidConfig,
        }
        out[l] = w_f16;
        built += 1;
    }
    return out;
}

/// Builds an `AneExpertPredictor` (`A2`) for this MoE model either from an
/// offline W7 `.mlpackage` (`path_opt`) or by compiling folded router weights
/// in memory onto ANE.
pub fn buildAnePredictor(
    self: *const Qwen3Model,
    allocator: std.mem.Allocator,
    lookahead_layers: u32,
    max_tokens: u32,
    enable_async_thread: bool,
    fold_post_attn_norm: bool,
    path_opt: ?[:0]const u8,
) LoadError!*predictor_mod.AneExpertPredictor {
    if (self.config.arch != .qwen3_moe or self.config.num_hidden_layers < 2) {
        return error.InvalidConfig;
    }
    const clamped_la: u32 = @min(lookahead_layers, self.config.num_hidden_layers - 1);
    const pcfg: predictor_mod.PredictorConfig = .{
        .num_layers = self.config.num_hidden_layers,
        .num_experts = self.config.num_experts,
        .hidden_size = self.config.hidden_size,
        .lookahead_layers = clamped_la,
        .max_tokens = max_tokens,
        .top_k = self.config.num_experts_per_tok,
        .compute_units = .cpu_and_neural_engine,
        .enable_async_thread = enable_async_thread,
    };
    if (path_opt) |p| {
        return predictor_mod.AneExpertPredictor.loadAllLayersFromPath(allocator, self.device, pcfg, p);
    }
    const routers = try self.extractRouterWeightsF16(allocator, fold_post_attn_norm);
    defer {
        for (routers) |r| allocator.free(r);
        allocator.free(routers);
    }
    const ro_slices = try allocator.alloc([]const f16, routers.len);
    defer allocator.free(ro_slices);
    for (routers, 0..) |r, i| ro_slices[i] = r;
    return predictor_mod.AneExpertPredictor.initFromRouterWeights(allocator, self.device, pcfg, ro_slices);
}

/// Runs one exact decode step while capturing every layer's post-attention
/// hidden state (`out_hidden_per_layer[l * H .. +H]`) and exact GPU-routed
/// top-K expert IDs (`out_topk_per_layer[l * top_k .. +top_k]`) for real-model
/// `A2` cross-layer recall evaluation (`aminfer bench-a2`).
pub fn stepDecodeCaptureLayerRouting(
    self: *Qwen3Model,
    token_id: u32,
    pos: u32,
    out_hidden_per_layer: []f16,
    out_topk_per_layer: []u32,
) StepError!u32 {
    if (self.config.arch != .qwen3_moe) return error.InvalidArgument;
    if (token_id >= self.config.vocab_size) return error.TokenOutOfRange;
    if (pos >= self.max_seq_len) return error.PositionOutOfRange;
    const h: usize = self.config.hidden_size;
    const top_k: usize = self.config.num_experts_per_tok;
    if (out_hidden_per_layer.len < self.layers.len * h or
        out_topk_per_layer.len < self.layers.len * top_k)
    {
        return error.InvalidArgument;
    }

    const ws = &(self.moe_ws.?);
    const cur_seq_len: u32 = pos + 1;
    const chunk_idx: usize = @intCast(pos / self.chunk_tokens);

    {
        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try self.encodeEmbedLookupUnified(&frame, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_id = token_id },
            .out = self.x_bind,
            .m = 1,
            .vocab_size = self.config.vocab_size,
            .hidden_size = self.config.hidden_size,
        }, null, null, false);
        try encodeLayerAttentionDecode(self, &frame, 0, pos, cur_seq_len, chunk_idx, true);
        try encodeLayerRouter(self, &frame, 0, ws, self.scratch_buf, self.x_norm_bind, 1, true);
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
    }

    for (0..self.layers.len) |l| {
        @memcpy(out_hidden_per_layer[l * h .. (l + 1) * h], self.x_host[0..h]);
        @memcpy(out_topk_per_layer[l * top_k .. (l + 1) * top_k], ws.scratch_topk_experts[0..top_k]);

        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try encodeMoEGateUpDown(self, &frame, l, self.layers[l].expert_weights_buf, ws, self.scratch_buf, self.x_norm_bind, 1, false);
        try self.moe_pipes.encodeReduce(&frame, .{
            .workspace = ws,
            .workspace_buf = self.scratch_buf,
            .residual = self.x_bind,
            .out = self.x_bind,
            .m = 1,
            .hidden_size = self.config.hidden_size,
            .top_k = self.config.num_experts_per_tok,
        }, true);
        if (l + 1 < self.layers.len) {
            try encodeLayerAttentionDecode(self, &frame, l + 1, pos, cur_seq_len, chunk_idx, true);
            try encodeLayerRouter(self, &frame, l + 1, ws, self.scratch_buf, self.x_norm_bind, 1, true);
        } else {
            try self.attn_pipes.encodeRmsNorm(&frame, .{
                .x = self.x_bind,
                .w = self.final_norm.binding,
                .y = self.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = self.config.hidden_size,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
            }, true);
            try self.encodeLinearGemv(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, true);
            try self.moe_pipes.encodeArgmax(&frame, .{
                .logits = self.logits_bind,
                .out_token_id = self.out_token_id_bind,
                .vocab_size = self.config.vocab_size,
            }, true);
        }
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
    }

    self.seq_len = cur_seq_len;
    return self.out_token_id_host.*;
}

/// Benchmarks GPU single-token router gate lookahead (`post_attention_layernorm`
/// + quantized/fp16 router proj + top-K) for `delta` layers ahead (`l + 1 .. l + lookahead`)
/// from `hidden_f16[0..H]` (`A2` GPU baseline).
pub fn evalGpuRouterLookahead(
    self: *Qwen3Model,
    hidden_f16: []const f16,
    current_layer: u32,
    lookahead_layers: u32,
    out_logits_per_delta: [][]f32,
) StepError!u64 {
    if (self.config.arch != .qwen3_moe) return error.InvalidArgument;
    const h: usize = self.config.hidden_size;
    const n_exp: usize = self.config.num_experts;
    if (hidden_f16.len < h) return error.InvalidArgument;
    const pred_layers: u32 = @min(lookahead_layers, self.config.num_hidden_layers -| (current_layer + 1));
    if (pred_layers == 0 or out_logits_per_delta.len < pred_layers) return error.InvalidArgument;

    @memcpy(self.x_host[0..h], hidden_f16[0..h]);
    const ws = &(self.moe_ws.?);
    var total_ns: u64 = 0;

    for (0..pred_layers) |d| {
        const target_l: usize = @as(usize, current_layer) + 1 + d;
        const layer = self.layers[target_l];
        const t0 = vmstat.nowNs() catch 0;
        var frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer frame.abort();
        try self.attn_pipes.encodeRmsNorm(&frame, .{
            .x = self.x_bind,
            .w = layer.post_attention_layernorm.binding,
            .y = self.x_norm_bind,
            .num_rows = 1,
            .hidden_dim = self.config.hidden_size,
            .eps = self.config.rms_norm_eps,
            .w_dtype = layer.post_attention_layernorm.dtype,
        }, false);
        try encodeLayerRouter(self, &frame, target_l, ws, self.scratch_buf, self.x_norm_bind, 1, true);
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
        const t1 = vmstat.nowNs() catch t0;
        total_ns += t1 -| t0;
        @memcpy(out_logits_per_delta[d][0..n_exp], ws.router_logits[0..n_exp]);
    }
    return total_ns;
}
