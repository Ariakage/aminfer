//! Family-specific hybrid execution paths: Mega-mHC / Sinkhorn-20, Qwen4 4-stream HC/PLE, QSA real-HF indexer, DeepSeek-V4.1 Engram/Attn/CED, KDA, MLA+DSA/CSA2, and Cluster MoE.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const quant = @import("../../quant/spec.zig");
const amf = @import("../../format/amf.zig");
const moe = @import("../../gpu/moe.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const ple_mod = @import("../../storage/ple.zig");
const qwen3 = @import("../qwen3.zig");

const model_types_mod = @import("model_types.zig");
const multimodal_lora_mod = @import("multimodal_lora.zig");

const GraphStepError = model_types_mod.GraphStepError;
const MhcLayerWeights = model_types_mod.MhcLayerWeights;
const KdaLayerWeights = model_types_mod.KdaLayerWeights;
const MlaDsaLayerWeights = model_types_mod.MlaDsaLayerWeights;
const MlaCsa2LayerWeights = model_types_mod.MlaCsa2LayerWeights;
const Qwen4HcSublayerWeights = model_types_mod.Qwen4HcSublayerWeights;
const Qwen4PleLayerWeights = model_types_mod.Qwen4PleLayerWeights;
const DsV41AttnLayerWeights = model_types_mod.DsV41AttnLayerWeights;
const DsV41EngramLayerWeights = model_types_mod.DsV41EngramLayerWeights;
const QsaLayerWeights = model_types_mod.QsaLayerWeights;
const GraphLayerWeights = model_types_mod.GraphLayerWeights;
const PleRuntime = model_types_mod.PleRuntime;
const GraphModel = model_types_mod.GraphModel;
const floatToScalarDType = multimodal_lora_mod.floatToScalarDType;
pub fn encodeMhcInitStreams(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    streams: metal.BufferBinding,
    x_in: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    const h: u32 = self.config.hidden_size;
    const s_cnt: u32 = self.config.mhc_num_streams;
    var barrier = barrier_before;
    for (0..s_cnt) |s| {
        try self.moe_pipes.encodeCopyStrided(frame, .{
            .src = x_in,
            .dst = streams,
            .num_rows = m,
            .copy_cols = h,
            .src_stride = h,
            .dst_stride = s_cnt * h,
            .dst_col_off = @as(u32, @intCast(s)) * h,
        }, barrier);
        barrier = false;
    }
}

pub fn encodeMhcCollapseStreams(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    streams: metal.BufferBinding,
    x_out: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    try self.hybrid_pipes.encodeMegaMhc(frame, .{
        .config = .{
            .num_streams = self.config.mhc_num_streams,
            .hidden_size = self.config.hidden_size,
            .stream_dtype = .f16,
            .act_dtype = .f16,
            .norm_dtype = .f16,
            .rms_eps = self.config.rms_norm_eps,
            .sinkhorn_iters = 0,
            .activate_coeffs = false,
            .shared_coeffs = true,
            .apply_h_res_pre = false,
            .apply_h_res_post = false,
        },
        .streams = streams,
        .h_pre = self.mhc_uniform_pre_bind,
        .h_res = null,
        .norm_w = null,
        .branch_out = x_out,
        .m = m,
    }, barrier_before);
}

pub fn encodeMhcPre(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    streams: metal.BufferBinding,
    mhc_w: MhcLayerWeights,
    norm: qwen3.NormBinding,
    branch_out: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    try self.hybrid_pipes.encodeMegaMhc(frame, .{
        .config = .{
            .num_streams = self.config.mhc_num_streams,
            .hidden_size = self.config.hidden_size,
            .stream_dtype = .f16,
            .act_dtype = .f16,
            .norm_dtype = norm.dtype,
            .rms_eps = self.config.rms_norm_eps,
            .sinkhorn_iters = 4,
            .activate_coeffs = true,
            .shared_coeffs = true,
            .apply_h_res_pre = false,
            .apply_h_res_post = true,
            .post_scale = 2.0,
        },
        .streams = streams,
        .h_pre = mhc_w.h_pre_bind,
        .h_res = null,
        .norm_w = norm.binding,
        .branch_out = branch_out,
        .m = m,
    }, barrier_before);
}

pub fn encodeMhcPost(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    streams: metal.BufferBinding,
    sublayer_out: metal.BufferBinding,
    mhc_w: MhcLayerWeights,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    try self.hybrid_pipes.encodeMegaMhcPostMix(frame, .{
        .config = .{
            .num_streams = self.config.mhc_num_streams,
            .hidden_size = self.config.hidden_size,
            .stream_dtype = .f16,
            .act_dtype = .f16,
            .norm_dtype = .f16,
            .rms_eps = self.config.rms_norm_eps,
            .sinkhorn_iters = 4,
            .activate_coeffs = true,
            .shared_coeffs = true,
            .apply_h_res_pre = false,
            .apply_h_res_post = true,
            .post_scale = 2.0,
        },
        .streams = streams,
        .sublayer_out = sublayer_out,
        .h_post = mhc_w.h_post_bind,
        .h_res = mhc_w.h_res_bind,
        .m = m,
    }, barrier_before);
}

pub fn encodeLayerMhcPre(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    streams: metal.BufferBinding,
    layer: *const GraphLayerWeights,
    is_ffn: bool,
    is_wide: bool,
    norm: qwen3.NormBinding,
    branch_out: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    if (layer.mhc_s20) |s20| {
        const sub = if (is_ffn) s20.ffn else s20.attn;
        const coeffs_bind = if (is_wide) self.wp_g27_mhc_coeffs_bind else self.g27_mhc_coeffs_bind;
        if (self.uses_ds_mhc_handoff) {
            const pre_a = if (is_wide) self.wp_ds_mhc_pre_mix_a else self.ds_mhc_pre_mix_a;
            const pre_b = if (is_wide) self.wp_ds_mhc_pre_mix_b else self.ds_mhc_pre_mix_b;
            const cur_pre = if (self.ds_mhc_pre_mix_parity) pre_b else pre_a;
            const nxt_pre = if (self.ds_mhc_pre_mix_parity) pre_a else pre_b;
            try self.hybrid_pipes.encodeM94MhcPreSinkhornHandoff(frame, .{
                .streams = streams,
                .fn_w = sub.fn_w,
                .base_w = sub.base_f32,
                .scale_w = sub.scale_f32,
                .norm_w = norm.binding,
                .branch_out = branch_out,
                .coeffs_out = coeffs_bind,
                .pre_mix_in = cur_pre,
                .pre_mix_out = nxt_pre,
                .m = m,
                .hidden_size = self.config.hidden_size,
                .sinkhorn_iters = self.config.mhc_sinkhorn_iters,
                .stream_dtype = .f16,
                .act_dtype = .f16,
                .fn_dtype = sub.fn_dtype,
                .norm_dtype = floatToScalarDType(norm.dtype),
                .rms_eps = self.config.rms_norm_eps,
                .hc_eps = self.config.mhc_hc_eps,
            }, barrier_before);
            return;
        }
        try self.hybrid_pipes.encodeG27MhcPreSinkhorn(frame, .{
            .streams = streams,
            .fn_w = sub.fn_w,
            .base_w = sub.base_f32,
            .scale_w = sub.scale_f32,
            .norm_w = norm.binding,
            .branch_out = branch_out,
            .coeffs_out = coeffs_bind,
            .m = m,
            .hidden_size = self.config.hidden_size,
            .sinkhorn_iters = self.config.mhc_sinkhorn_iters,
            .stream_dtype = .f16,
            .act_dtype = .f16,
            .fn_dtype = sub.fn_dtype,
            .norm_dtype = floatToScalarDType(norm.dtype),
            .rms_eps = self.config.rms_norm_eps,
            .hc_eps = self.config.mhc_hc_eps,
        }, barrier_before);
        return;
    }
    try self.encodeMhcPre(frame, streams, layer.mhc.?, norm, branch_out, m, barrier_before);
}

pub fn encodeLayerMhcPost(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    streams: metal.BufferBinding,
    sublayer_out: metal.BufferBinding,
    layer: *const GraphLayerWeights,
    is_ffn: bool,
    is_wide: bool,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    _ = is_ffn;
    if (layer.mhc_s20 != null) {
        const coeffs_bind = if (is_wide) self.wp_g27_mhc_coeffs_bind else self.g27_mhc_coeffs_bind;
        try self.hybrid_pipes.encodeG27MhcPostMix(frame, .{
            .streams = streams,
            .sublayer_out = sublayer_out,
            .coeffs = coeffs_bind,
            .m = m,
            .hidden_size = self.config.hidden_size,
            .stream_dtype = .f16,
            .act_dtype = .f16,
        }, barrier_before);
        if (self.uses_ds_mhc_handoff) {
            self.ds_mhc_pre_mix_parity = !self.ds_mhc_pre_mix_parity;
        }
        return;
    }
    try self.encodeMhcPost(frame, streams, sublayer_out, layer.mhc.?, m, barrier_before);
}

// -----------------------------------------------------------------------
// M9.4 Helpers: Qwen3.8 Real-HF HC / Dense PLE / QSA Real Indexer &
// DeepSeek-V4.1 Real-HF mHC Handoff / Shared-KV Latent Attn / Engram
// -----------------------------------------------------------------------

pub fn encodeLinearByWide(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    lin: qwen3.LinearBinding,
    x_bind: metal.BufferBinding,
    y_bind: metal.BufferBinding,
    m: u32,
    is_wide: bool,
    barrier_before: bool,
) GraphStepError!void {
    if (is_wide) {
        try self.encodeLinearGemmWithTile(frame, lin, x_bind, y_bind, m, true, barrier_before);
    } else {
        try self.encodeLinearBatched(frame, lin, x_bind, y_bind, m, barrier_before);
    }
}

pub fn encodeDsMhcInitIfNeeded(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    is_wide: bool,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    if (!self.uses_ds_mhc_handoff) return;
    const pre_a = if (is_wide) self.wp_ds_mhc_pre_mix_a else self.ds_mhc_pre_mix_a;
    try self.hybrid_pipes.encodeM94MhcInitPreMix(frame, pre_a, m, self.config.mhc_num_streams, barrier_before);
    self.ds_mhc_pre_mix_parity = false;
}

pub fn encodeMhcCollapseAny(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    streams: metal.BufferBinding,
    x_out: metal.BufferBinding,
    is_wide: bool,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    if (self.uses_ds_mhc_handoff) {
        const pre_a = if (is_wide) self.wp_ds_mhc_pre_mix_a else self.ds_mhc_pre_mix_a;
        const pre_b = if (is_wide) self.wp_ds_mhc_pre_mix_b else self.ds_mhc_pre_mix_b;
        const cur_pre = if (self.ds_mhc_pre_mix_parity) pre_b else pre_a;
        try self.hybrid_pipes.encodeM94MhcCollapsePreMix(frame, .{
            .streams = streams,
            .pre_mix = cur_pre,
            .norm_w = null,
            .out = x_out,
            .m = m,
            .hidden_size = self.config.hidden_size,
            .stream_dtype = .f16,
            .rms_eps = self.config.rms_norm_eps,
        }, barrier_before);
        return;
    }
    try self.encodeMhcCollapseStreams(frame, streams, x_out, m, barrier_before);
}

pub fn encodeQwen4HcInitStreams(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    x_in: metal.BufferBinding,
    is_wide: bool,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    const sc = if (is_wide) &self.wp_qwen4_hc_scratch else &self.qwen4_hc_scratch;
    sc.stream_parity = 0;
    sc.inj_parity = 0;
    sc.pending_post = false;
    const h: u32 = self.config.hidden_size;
    if (self.enable_g18_fusion) {
        try self.hybrid_pipes.encodeQwen4HcInitStreams(frame, .{
            .x_in = x_in,
            .stream_out = sc.stream_bind,
            .m = m,
            .hidden_size = h,
        }, barrier_before);
        return;
    }
    var barrier = barrier_before;
    for (0..4) |b| {
        try self.moe_pipes.encodeCopyStrided(frame, .{
            .src = x_in,
            .dst = sc.stream_bind,
            .num_rows = m,
            .copy_cols = h,
            .src_stride = h,
            .dst_stride = 4 * h,
            .dst_col_off = @as(u32, @intCast(b)) * h,
        }, barrier);
        barrier = false;
    }
}

pub fn flushPendingQwen4HcPost(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    is_wide: bool,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    const sc = if (is_wide) &self.wp_qwen4_hc_scratch else &self.qwen4_hc_scratch;
    if (!sc.pending_post) return;
    try self.hybrid_pipes.encodeQwen4HcInject(frame, .{
        .h_streams = sc.activeStreamBind(),
        .sub_out = sc.pending_sub_out,
        .inj = sc.activeInjBind(),
        .m = m,
        .hc_count = 4,
        .hidden_size = self.config.hidden_size,
    }, barrier_before);
    sc.pending_post = false;
}

pub fn encodeQwen4HcPre(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    sub: Qwen4HcSublayerWeights,
    is_wide: bool,
    m: u32,
    out_bind: metal.BufferBinding,
    barrier_before: bool,
) GraphStepError!void {
    const sc = if (is_wide) &self.wp_qwen4_hc_scratch else &self.qwen4_hc_scratch;
    const h: u32 = self.config.hidden_size;
    const norm_w_dtype = floatToScalarDType(sub.hc_norm.dtype);

    const dn_amf = sub.in_mix_dn.effectiveAmfDType();
    const up_amf = sub.in_mix_up.effectiveAmfDType();
    const bi_amf: ?amf.DType = if (sub.blk_inj) |bi| bi.effectiveAmfDType() else null;
    const bi_gs: u16 = if (sub.blk_inj) |bi| bi.group_size else 64;
    const norm_align: usize = if (norm_w_dtype == .f32) 16 else 8;
    const can_fuse_small = self.enable_g18_fusion and
        !self.act_quant_policy.isEnabled() and
        m < 16 and
        (sub.hc_norm.binding.offset % norm_align) == 0 and
        hybrid.canFuseQwen4Hc(.{
            .hidden_size = h,
            .lowrank_dim = sub.in_mix_dn.n,
            .dn_dtype = dn_amf,
            .dn_group_size = sub.in_mix_dn.group_size,
            .up_dtype = up_amf,
            .up_group_size = sub.in_mix_up.group_size,
            .blk_inj_dtype = bi_amf,
            .blk_inj_group_size = bi_gs,
        });

    if (can_fuse_small) {
        const has_post = sc.pending_post;
        const has_inj = (sub.blk_inj != null);
        try self.hybrid_pipes.encodeQwen4HcStage1(frame, .{
            .stream_in = sc.activeStreamBind(),
            .hc_norm_w = sub.hc_norm.binding,
            .w_dn = sub.in_mix_dn.weight,
            .sb_dn = sub.in_mix_dn.scale_bias,
            .w_inj = if (sub.blk_inj) |bi| bi.weight else null,
            .sb_inj = if (sub.blk_inj) |bi| bi.scale_bias else null,
            .sub_out = if (has_post) sc.pending_sub_out else null,
            .prev_inj = if (has_post) sc.activeInjBind() else null,
            .stream_out = if (has_post) sc.altStreamBind() else null,
            .h_normed_out = sc.normed_bind,
            .lowrank_u_out = sc.lowrank_u_bind,
            .inj_f32_out = if (has_inj) sc.altInjBind() else null,
            .m = m,
            .hidden_size = h,
            .lowrank_dim = sub.in_mix_dn.n,
            .weight_dtype = dn_amf,
            .group_size = sub.in_mix_dn.group_size,
            .norm_w_dtype = norm_w_dtype,
            .unit_offset = true,
            .rms_eps = self.config.rms_norm_eps,
        }, barrier_before);
        if (has_post) {
            sc.stream_parity ^= 1;
            sc.pending_post = false;
        }
        if (has_inj) {
            sc.inj_parity ^= 1;
        }
        try self.hybrid_pipes.encodeQwen4HcStage2(frame, .{
            .lowrank_u = sc.lowrank_u_bind,
            .w_up = sub.in_mix_up.weight,
            .sb_up = sub.in_mix_up.scale_bias,
            .h_normed = sc.normed_bind,
            .mixed_out = out_bind,
            .m = m,
            .hidden_size = h,
            .lowrank_dim = sub.in_mix_dn.n,
            .weight_dtype = up_amf,
            .group_size = sub.in_mix_up.group_size,
        }, true);
        return;
    }

    if (self.enable_g18_fusion and sc.pending_post and m >= 16) {
        try self.hybrid_pipes.encodeQwen4HcPostNorm(frame, .{
            .h_streams = sc.activeStreamBind(),
            .sub_out = sc.pending_sub_out,
            .inj = sc.activeInjBind(),
            .hc_norm_w = sub.hc_norm.binding,
            .h_normed_out = sc.normed_bind,
            .m = m,
            .hidden_size = h,
            .w_dtype = norm_w_dtype,
            .unit_offset = true,
            .rms_eps = self.config.rms_norm_eps,
        }, barrier_before);
        sc.pending_post = false;
    } else {
        var norm_barrier = barrier_before;
        if (sc.pending_post) {
            try self.flushPendingQwen4HcPost(frame, is_wide, m, barrier_before);
            norm_barrier = true;
        }
        try self.hybrid_pipes.encodeQwen4HcNorm(frame, .{
            .x = sc.activeStreamBind(),
            .w = sub.hc_norm.binding,
            .y = sc.normed_bind,
            .m = m,
            .num_groups = 4,
            .group_size = h,
            .w_dtype = norm_w_dtype,
            .unit_offset = true,
            .rms_eps = self.config.rms_norm_eps,
        }, norm_barrier);
    }
    try self.encodeLinearByWide(frame, sub.in_mix_dn, sc.normed_bind, sc.lowrank_u_bind, m, is_wide, true);
    if (sub.blk_inj) |bi| {
        try self.encodeLinearByWide(frame, bi, sc.normed_bind, sc.inj_raw_bind, m, is_wide, false);
    }
    try self.hybrid_pipes.encodeQwen4HcScaleSilu(frame, sc.lowrank_u_bind, m * sub.in_mix_dn.n, 0.25, true);
    try self.encodeLinearByWide(frame, sub.in_mix_up, sc.lowrank_u_bind, sc.wmix_bind, m, is_wide, true);
    try self.hybrid_pipes.encodeQwen4HcMixReduce(frame, .{
        .h_normed = sc.normed_bind,
        .w_mix = sc.wmix_bind,
        .inj_raw = if (sub.blk_inj != null) sc.inj_raw_bind else null,
        .mixed_out = out_bind,
        .inj_out = if (sub.blk_inj != null) sc.activeInjBind() else null,
        .m = m,
        .hc_count = 4,
        .hidden_size = h,
    }, true);
}

pub fn encodeQwen4HcPost(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    is_wide: bool,
    m: u32,
    sub_out: metal.BufferBinding,
    barrier_before: bool,
) GraphStepError!void {
    const sc = if (is_wide) &self.wp_qwen4_hc_scratch else &self.qwen4_hc_scratch;
    if (self.enable_g18_fusion) {
        if (sc.pending_post) {
            try self.flushPendingQwen4HcPost(frame, is_wide, m, barrier_before);
        }
        sc.pending_post = true;
        sc.pending_sub_out = sub_out;
        return;
    }
    try self.hybrid_pipes.encodeQwen4HcInject(frame, .{
        .h_streams = sc.activeStreamBind(),
        .sub_out = sub_out,
        .inj = sc.activeInjBind(),
        .m = m,
        .hc_count = 4,
        .hidden_size = self.config.hidden_size,
    }, barrier_before);
}

pub fn resolvePleStoreLayer(store: *const ple_mod.PleStore, l: usize) ?u16 {
    if (store.hasLayer(@intCast(l))) return @intCast(l);
    if (store.hasLayer(@intCast(l + 1))) return @intCast(l + 1);
    if (store.hasLayer(0)) return 0;
    return null;
}

pub fn buildNodeCausalContext(
    self: *const GraphModel,
    token_ids: []const u32,
    ancestor_masks_opt: ?[]const u64,
    base_pos: u32,
    node: usize,
    max_hist: usize,
    out_prev: []u32,
) []const u32 {
    var rev_buf: [ple_mod.PLE_MAX_NGRAM_SIZE]u32 = undefined;
    var collected: usize = 0;
    const limit = @min(max_hist, @min(rev_buf.len, out_prev.len));
    if (ancestor_masks_opt) |masks| {
        const mask = masks[node];
        if (node > 0) {
            var cand: isize = @as(isize, @intCast(node)) - 1;
            while (cand >= 0 and collected < limit) : (cand -= 1) {
                if (((mask >> @intCast(cand)) & 1) != 0) {
                    rev_buf[collected] = token_ids[@intCast(cand)];
                    collected += 1;
                }
            }
        }
    } else {
        var back: usize = 1;
        while (collected < limit and back <= node) : (back += 1) {
            rev_buf[collected] = token_ids[node - back];
            collected += 1;
        }
    }
    var past_back: u32 = 1;
    while (collected < limit and base_pos >= past_back) : (past_back += 1) {
        rev_buf[collected] = self.token_history[base_pos - past_back];
        collected += 1;
    }
    for (0..collected) |k| {
        out_prev[k] = rev_buf[collected - 1 - k];
    }
    return out_prev[0..collected];
}

pub fn fillQwen4PleRowIds(
    self: *const GraphModel,
    ple_w: Qwen4PleLayerWeights,
    layer_rows: u64,
    token_ids: []const u32,
    ancestor_masks_opt: ?[]const u64,
    base_pos: u32,
    m: u32,
    out_row_ids: []u64,
) GraphStepError!usize {
    const num_heads: usize = ple_w.num_heads;
    if (num_heads == 0 or ple_w.mult_len < 2 or layer_rows == 0 or m == 0) return 0;
    const total_ids: usize = @as(usize, m) * num_heads;
    if (out_row_ids.len < total_ids) return 0;
    const max_hist: usize = ple_w.mult_len - 1;
    var win_storage: [ple_mod.PLE_MAX_NGRAM_SIZE]u32 = undefined;
    for (0..m) |node| {
        const prev_slice = self.buildNodeCausalContext(token_ids, ancestor_masks_opt, base_pos, node, max_hist, win_storage[0..max_hist]);
        win_storage[prev_slice.len] = token_ids[node];
        const tok_window = win_storage[0 .. prev_slice.len + 1];
        const dst_rows = out_row_ids[node * num_heads ..][0..num_heads];
        try ple_mod.computeQwen4PleRowIds(
            tok_window,
            self.config.eos_token_id,
            ple_w.layer_mult[0..ple_w.mult_len],
            ple_w.ngram_offsets[0..num_heads],
            ple_w.ngram_vocabs[0..num_heads],
            layer_rows,
            dst_rows,
        );
    }
    return total_ids;
}

pub fn prepareQwen4PleLayer(
    self: *GraphModel,
    prt: *PleRuntime,
    l: usize,
    ple_w: Qwen4PleLayerWeights,
    token_ids: []const u32,
    ancestor_masks_opt: ?[]const u64,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    is_wide: bool,
) GraphStepError!bool {
    const store_layer = resolvePleStoreLayer(&prt.store, l) orelse return false;
    const sc = if (is_wide) &self.wp_qwen4_ple_scratch else &self.qwen4_ple_scratch;
    if (loop_step >= 1 and is_wide) {
        self.loop_stats.ple_r_ge1_reuses += 1;
        return true;
    }
    const num_heads: usize = ple_w.num_heads;
    if (num_heads == 0 or ple_w.mult_len < 2) return false;
    const layer_rows = try prt.store.layerTotalRows(store_layer);
    if (layer_rows == 0) return false;

    const total_ids = try self.fillQwen4PleRowIds(
        ple_w,
        layer_rows,
        token_ids,
        ancestor_masks_opt,
        base_pos,
        m,
        self.qwen4_ple_row_ids_host,
    );
    if (total_ids == 0) return false;
    const row_ids_all = self.qwen4_ple_row_ids_host[0..total_ids];

    const shard_dim: usize = prt.store.embed_dim;
    const raw_row_dim: usize = num_heads * shard_dim;
    const need_f32: usize = @as(usize, m) * raw_row_dim;
    const f32_slice = prt.f32_tmp[0..need_f32];
    @memset(f32_slice, 0.0);

    const before_nvme = prt.store.stats().nvme_reads;
    try prt.store.lookupMultiHeadRawForLoopStep(
        store_layer,
        row_ids_all,
        m,
        num_heads,
        loop_step,
        &prt.scratch,
        f32_slice,
    );
    const after_nvme = prt.store.stats().nvme_reads;
    if (loop_step == 0) {
        self.loop_stats.ple_r0_fills += 1;
    } else {
        self.loop_stats.ple_r_ge1_reuses += 1;
        self.loop_stats.ple_r_ge1_nvme_reads += (after_nvme - before_nvme);
    }

    const ple_in: usize = ple_w.ple_in_dim;
    const copy_cols: usize = @min(raw_row_dim, ple_in);
    for (0..m) |tok| {
        const src_row = f32_slice[tok * raw_row_dim ..][0..raw_row_dim];
        const dst_row = sc.emb_host[tok * ple_in ..][0..ple_in];
        for (0..copy_cols) |d| dst_row[d] = @floatCast(src_row[d]);
        for (copy_cols..ple_in) |d| dst_row[d] = 0;
    }

    // P3.3: On `loop_step == 0`, immediately overlap NVMe prefetch of the NEXT
    // Qwen4 PLE layer while intermediate GPU layers execute.
    if (loop_step == 0) {
        var next_l: usize = l + 1;
        while (next_l < self.layers.len) : (next_l += 1) {
            if (self.layers[next_l].qwen4_ple) |next_ple_w| {
                if (resolvePleStoreLayer(&prt.store, next_l)) |next_store_layer| {
                    const next_rows = try prt.store.layerTotalRows(next_store_layer);
                    const next_ids = try self.fillQwen4PleRowIds(
                        next_ple_w,
                        next_rows,
                        token_ids,
                        ancestor_masks_opt,
                        base_pos,
                        m,
                        self.qwen4_ple_row_ids_host,
                    );
                    if (next_ids > 0) {
                        _ = try prt.store.prefetchRows(next_store_layer, self.qwen4_ple_row_ids_host[0..next_ids]);
                    }
                }
                break;
            }
        }
    }
    return true;
}

pub fn execQwen4PleLayer(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    ple_w: Qwen4PleLayerWeights,
    m: u32,
    is_wide: bool,
    is_tree: bool,
    commit_state: bool,
    barrier_before: bool,
) GraphStepError!void {
    const sc = if (is_wide) &self.wp_qwen4_ple_scratch else &self.qwen4_ple_scratch;
    const hc_sc = if (is_wide) &self.wp_qwen4_hc_scratch else &self.qwen4_hc_scratch;
    const h: u32 = self.config.hidden_size;
    const gv_norm_bind: metal.BufferBinding = if (is_wide)
        sc.gv_norm_bind
    else
        .{ .buffer = self.scratch_buf, .offset = ple_w.tree_gv_norm_off };

    try self.encodeLinearByWide(frame, ple_w.key_proj, sc.emb_bind, sc.k_raw_bind, m, is_wide, barrier_before);
    try self.encodeLinearByWide(frame, ple_w.value_proj, sc.emb_bind, sc.val_bind, m, is_wide, false);
    try self.hybrid_pipes.encodeQwen4PleGate(frame, .{
        .h_streams = hc_sc.activeStreamBind(),
        .k_raw = sc.k_raw_bind,
        .value_in = sc.val_bind,
        .norm_key_w = ple_w.norm_key.binding,
        .norm_query_w = ple_w.norm_query.binding,
        .norm_conv_w = ple_w.norm_conv.binding,
        .gv_out = sc.gv_bind,
        .gv_normed_out = gv_norm_bind,
        .m = m,
        .hc_count = 4,
        .hidden_size = h,
        .norm_dtype = floatToScalarDType(ple_w.norm_key.dtype),
        .rms_eps = self.config.rms_norm_eps,
    }, true);
    try self.hybrid_pipes.encodeQwen4PleDilatedConvAdd(frame, .{
        .h_streams = hc_sc.activeStreamBind(),
        .gv_in = sc.gv_bind,
        .gv_normed = gv_norm_bind,
        .conv_w = ple_w.conv1d_w,
        .conv_state_in = .{ .buffer = self.scratch_buf, .offset = ple_w.conv_state_off },
        .ancestor_masks = if (is_tree) self.ancestor_masks_bind else null,
        .m = m,
        .channels = 4 * h,
        .kernel_size = ple_w.conv_k,
        .dilation = ple_w.dilation,
        .w_dtype = ple_w.conv1d_dtype,
        .is_tree = is_tree,
    }, true);
    if (commit_state and ple_w.state_len > 0) {
        const take: u32 = @min(m, @min(ple_w.state_len, hybrid.MAX_TREE_NODES));
        const start_tok: u32 = m - take;
        var chain: [hybrid.MAX_TREE_NODES]u16 = undefined;
        for (0..take) |i| chain[i] = @intCast(i);
        const gv_tail: metal.BufferBinding = .{
            .buffer = gv_norm_bind.buffer,
            .offset = gv_norm_bind.offset + @as(u64, start_tok) * 4 * h * @sizeOf(f16),
        };
        try self.hybrid_pipes.encodeQwen4PleConvCommit(frame, .{
            .gv_normed = gv_tail,
            .conv_state = .{ .buffer = self.scratch_buf, .offset = ple_w.conv_state_off },
            .accepted_nodes = chain[0..take],
            .channels = 4 * h,
            .state_len = ple_w.state_len,
        }, true);
    }
}

pub fn qsaIdxMrope(self: *const GraphModel, idx_hd: u32) struct { sec: hybrid.MropeSection, rot: u32 } {
    const mrope_rot: u32 = (self.config.mrope_section.section[0] + self.config.mrope_section.section[1] + self.config.mrope_section.section[2]) * 2;
    if (mrope_rot > 0 and mrope_rot <= idx_hd) {
        return .{ .sec = self.config.mrope_section, .rot = mrope_rot };
    }
    const eff = idx_hd & ~@as(u32, 1);
    return .{ .sec = hybrid.MropeSection.text1d(eff), .rot = eff };
}

pub fn execQsaRealIdxPrepAndSelect(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    qsa: *const QsaLayerWeights,
    x_norm_bind: metal.BufferBinding,
    pos3d_bind: metal.BufferBinding,
    base_pos: u32,
    m: u32,
    is_wide: bool,
    loop_step: u32,
    barrier_before: bool,
) GraphStepError!void {
    const qk_proj = qsa.real_idx_qk_proj orelse return;
    const q_norm = qsa.real_idx_q_norm orelse return;
    const k_norm = qsa.real_idx_k_norm orelse return;
    if (loop_step >= 1) return;

    const qk_raw = if (is_wide) self.wp_qsa_idx_qk_raw_bind else self.qsa_idx_qk_raw_bind;
    const q_idx = if (is_wide) self.wp_qsa_idx_q_bind else self.qsa_idx_q_bind;
    const raw_k_dst: metal.BufferBinding = if (is_wide)
        .{ .buffer = self.scratch_buf, .offset = qsa.idx_raw_k_cache_off }
    else
        .{ .buffer = self.scratch_buf, .offset = qsa.idx_tree_raw_k_off };
    const mr = self.qsaIdxMrope(qsa.idx_head_dim);

    try self.encodeLinearByWide(frame, qk_proj, x_norm_bind, qk_raw, m, is_wide, barrier_before);
    try self.hybrid_pipes.encodeQsaRealIdxPrep(frame, .{
        .qk_in = qk_raw,
        .q_norm = q_norm.binding,
        .positions_3d = pos3d_bind,
        .q_idx_out = q_idx,
        .raw_k_dst = raw_k_dst,
        .num_tokens = m,
        .idx_n_heads = qsa.idx_n_heads,
        .idx_head_dim = qsa.idx_head_dim,
        .rotary_dim = mr.rot,
        .start_pos = base_pos,
        .write_raw_to_cache = is_wide,
        .mrope = mr.sec,
        .yarn = self.config.yarn,
        .norm_dtype = floatToScalarDType(q_norm.dtype),
        .unit_offset = true,
        .rms_eps = self.config.rms_norm_eps,
        .rope_theta = self.config.rope_theta,
    }, true);

    const ratio = @max(@as(u32, 1), qsa.idx_compress_ratio);
    if (is_wide) {
        const start_blk: u32 = base_pos / ratio;
        const end_blk: u32 = (base_pos + m) / ratio;
        if (end_blk > start_blk) {
            try self.hybrid_pipes.encodeQsaRealIdxPoolCommit(frame, .{
                .raw_k_cache = .{ .buffer = self.scratch_buf, .offset = qsa.idx_raw_k_cache_off },
                .k_norm = k_norm.binding,
                .pooled_k_cache = .{ .buffer = self.scratch_buf, .offset = qsa.idx_pooled_k_cache_off },
                .start_block = start_blk,
                .num_blocks = end_blk - start_blk,
                .compress_ratio = ratio,
                .idx_head_dim = qsa.idx_head_dim,
                .rotary_dim = mr.rot,
                .mrope = mr.sec,
                .yarn = self.config.yarn,
                .norm_dtype = floatToScalarDType(k_norm.dtype),
                .unit_offset = true,
                .rms_eps = self.config.rms_norm_eps,
                .rope_theta = self.config.rope_theta,
            }, true);
        }
        try self.hybrid_pipes.encodeQsaRealIdxSelect(frame, .{
            .q_idx = q_idx,
            .pooled_k_cache = .{ .buffer = self.scratch_buf, .offset = qsa.idx_pooled_k_cache_off },
            .index_buf = &(qsa.wp_index_buf.?),
            .index_metal_buf = self.scratch_buf,
            .num_nodes = m,
            .idx_n_heads = qsa.idx_n_heads,
            .idx_head_dim = qsa.idx_head_dim,
            .num_kv_heads = self.config.num_key_value_heads,
            .kv_len = base_pos + m,
            .compress_ratio = ratio,
            .block_topk = qsa.idx_block_topk,
            .causal_q_start_pos = base_pos,
        }, true);
    } else if (base_pos > 0) {
        try self.hybrid_pipes.encodeQsaRealIdxSelect(frame, .{
            .q_idx = q_idx,
            .pooled_k_cache = .{ .buffer = self.scratch_buf, .offset = qsa.idx_pooled_k_cache_off },
            .index_buf = &qsa.index_buf,
            .index_metal_buf = self.scratch_buf,
            .num_nodes = m,
            .idx_n_heads = qsa.idx_n_heads,
            .idx_head_dim = qsa.idx_head_dim,
            .num_kv_heads = self.config.num_key_value_heads,
            .kv_len = base_pos,
            .compress_ratio = ratio,
            .block_topk = qsa.idx_block_topk,
            .causal_q_start_pos = null,
        }, true);
    }
}

pub fn commitQsaRealIdxAccepted(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    qsa: *const QsaLayerWeights,
    base_pos: u32,
    accepted_nodes: []const u16,
    barrier_before: bool,
) GraphStepError!void {
    const k_norm = qsa.real_idx_k_norm orelse return;
    if (qsa.real_idx_qk_proj == null or accepted_nodes.len == 0) return;
    const d: u32 = qsa.idx_head_dim;
    const row_bytes: u64 = @as(u64, d) * @sizeOf(f16);
    var is_contig = true;
    for (accepted_nodes, 0..) |nid, i| {
        if (nid != i) {
            is_contig = false;
            break;
        }
    }
    if (is_contig) {
        try self.moe_pipes.encodeCopyStrided(frame, .{
            .src = .{ .buffer = self.scratch_buf, .offset = qsa.idx_tree_raw_k_off },
            .dst = .{ .buffer = self.scratch_buf, .offset = qsa.idx_raw_k_cache_off + @as(u64, base_pos) * row_bytes },
            .num_rows = @intCast(accepted_nodes.len),
            .copy_cols = d,
            .src_stride = d,
            .dst_stride = d,
        }, barrier_before);
    } else {
        var first = barrier_before;
        for (accepted_nodes, 0..) |nid, i| {
            try self.moe_pipes.encodeCopyStrided(frame, .{
                .src = .{ .buffer = self.scratch_buf, .offset = qsa.idx_tree_raw_k_off + @as(u64, nid) * row_bytes },
                .dst = .{ .buffer = self.scratch_buf, .offset = qsa.idx_raw_k_cache_off + @as(u64, base_pos + @as(u32, @intCast(i))) * row_bytes },
                .num_rows = 1,
                .copy_cols = d,
                .src_stride = d,
                .dst_stride = d,
            }, first);
            first = false;
        }
    }
    const ratio = @max(@as(u32, 1), qsa.idx_compress_ratio);
    const start_blk: u32 = base_pos / ratio;
    const end_blk: u32 = (base_pos + @as(u32, @intCast(accepted_nodes.len))) / ratio;
    if (end_blk > start_blk) {
        const mr = self.qsaIdxMrope(d);
        try self.hybrid_pipes.encodeQsaRealIdxPoolCommit(frame, .{
            .raw_k_cache = .{ .buffer = self.scratch_buf, .offset = qsa.idx_raw_k_cache_off },
            .k_norm = k_norm.binding,
            .pooled_k_cache = .{ .buffer = self.scratch_buf, .offset = qsa.idx_pooled_k_cache_off },
            .start_block = start_blk,
            .num_blocks = end_blk - start_blk,
            .compress_ratio = ratio,
            .idx_head_dim = d,
            .rotary_dim = mr.rot,
            .mrope = mr.sec,
            .yarn = self.config.yarn,
            .norm_dtype = floatToScalarDType(k_norm.dtype),
            .unit_offset = true,
            .rms_eps = self.config.rms_norm_eps,
            .rope_theta = self.config.rope_theta,
        }, true);
    }
}

pub fn prepareDsV41EngramLayer(
    self: *GraphModel,
    prt: *PleRuntime,
    l: usize,
    eng_w: DsV41EngramLayerWeights,
    token_ids: []const u32,
    ancestor_masks_opt: ?[]const u64,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    is_wide: bool,
) GraphStepError!bool {
    const store_layer = resolvePleStoreLayer(&prt.store, l) orelse return false;
    if (loop_step >= 1 and is_wide) {
        self.loop_stats.ple_r_ge1_reuses += 1;
        return true;
    }
    const shard_dim: usize = @max(@as(usize, 1), prt.store.embed_dim);
    const num_cols: usize = @min(@as(usize, ple_mod.PLE_MAX_NGRAM_HEADS), @max(@as(usize, 1), @as(usize, eng_w.emb_dim) / shard_dim));
    const max_ngram: u8 = @max(@as(u8, 2), self.config.engram_max_ngram_size);
    const n_orders: usize = max_ngram - 1;
    const n_heads: u8 = @intCast(@max(@as(usize, 1), (num_cols + n_orders - 1) / n_orders));
    const layer_rows = try prt.store.layerTotalRows(store_layer);
    if (layer_rows == 0) return false;
    const vocab_sz: u64 = if (self.config.engram_vocab_size > 0) self.config.engram_vocab_size else layer_rows;

    const max_hist: usize = max_ngram - 1;
    var win_storage: [ple_mod.PLE_MAX_NGRAM_SIZE]u32 = undefined;
    var full_row_ids: [ple_mod.PLE_MAX_NGRAM_HEADS]u64 = undefined;
    const row_ids_all = self.qwen4_ple_row_ids_host[0 .. @as(usize, m) * num_cols];
    const gen_cols: usize = n_orders * @as(usize, n_heads);
    for (0..m) |node| {
        const prev_slice = self.buildNodeCausalContext(token_ids, ancestor_masks_opt, base_pos, node, max_hist, win_storage[0..max_hist]);
        win_storage[prev_slice.len] = token_ids[node];
        const tok_window = win_storage[0 .. prev_slice.len + 1];
        try ple_mod.computeDeepSeek41EngramRowIds(
            tok_window,
            self.config.engram_pad_id,
            @intCast(l),
            max_ngram,
            n_heads,
            vocab_sz,
            layer_rows,
            full_row_ids[0..gen_cols],
        );
        const dst = row_ids_all[node * num_cols ..][0..num_cols];
        for (0..num_cols) |c| dst[c] = full_row_ids[c] % layer_rows;
    }

    const raw_row_dim: usize = num_cols * shard_dim;
    const f32_slice = prt.f32_tmp[0 .. @as(usize, m) * raw_row_dim];
    @memset(f32_slice, 0.0);

    const before_nvme = prt.store.stats().nvme_reads;
    try prt.store.lookupMultiHeadRawForLoopStep(
        store_layer,
        row_ids_all,
        m,
        num_cols,
        loop_step,
        &prt.scratch,
        f32_slice,
    );
    const after_nvme = prt.store.stats().nvme_reads;
    if (loop_step == 0) {
        self.loop_stats.ple_r0_fills += 1;
    } else {
        self.loop_stats.ple_r_ge1_reuses += 1;
        self.loop_stats.ple_r_ge1_nvme_reads += (after_nvme - before_nvme);
    }

    const dst_host = if (is_wide) self.wp_ds_engram_emb_host else self.ds_engram_emb_host;
    const emb_dim: usize = eng_w.emb_dim;
    const copy_cols: usize = @min(raw_row_dim, emb_dim);
    for (0..m) |tok| {
        const src_row = f32_slice[tok * raw_row_dim ..][0..raw_row_dim];
        const dst_row = dst_host[tok * emb_dim ..][0..emb_dim];
        for (0..copy_cols) |d| dst_row[d] = @floatCast(src_row[d]);
        for (copy_cols..emb_dim) |d| dst_row[d] = 0;
    }
    return true;
}

pub fn execDsV41EngramLayer(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    eng_w: DsV41EngramLayerWeights,
    streams: metal.BufferBinding,
    m: u32,
    is_wide: bool,
    barrier_before: bool,
) GraphStepError!void {
    const emb_bind = if (is_wide) self.wp_ds_engram_emb_bind else self.ds_engram_emb_bind;
    const wkv_out = if (is_wide) self.wp_ds_engram_wkv_out_bind else self.ds_engram_wkv_out_bind;
    try self.encodeLinearByWide(frame, eng_w.wkv, emb_bind, wkv_out, m, is_wide, barrier_before);
    try self.hybrid_pipes.encodeM94DsEngramGateAdd(frame, .{
        .streams = streams,
        .wkv_out = wkv_out,
        .emb_in = emb_bind,
        .q_weight = eng_w.q_weight,
        .k_weight = eng_w.k_weight,
        .m = m,
        .hidden_size = self.config.hidden_size,
        .wkv_out_dim = eng_w.wkv_out_dim,
        .emb_dim = eng_w.emb_dim,
        .k_dim = eng_w.k_dim,
        .stream_dtype = .f16,
        .qk_dtype = eng_w.qk_dtype,
        .rms_eps = self.config.rms_norm_eps,
    }, true);
}

pub fn encodeDsV41WindowKvWriteLinear(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    src_kv: metal.BufferBinding,
    ds: *const DsV41AttnLayerWeights,
    base_pos: u32,
    count: u32,
    barrier_before: bool,
) GraphStepError!void {
    if (count == 0 or ds.window_size == 0) return;
    const win = ds.window_size;
    const d = ds.kv_dim;
    const row_bytes: u64 = @as(u64, d) * @sizeOf(f16);
    const start_tok: u32 = if (count > win) (count - win) else 0;
    var rem: u32 = count - start_tok;
    var cur_src_tok: u32 = start_tok;
    var cur_pos: u32 = base_pos + start_tok;
    var first = barrier_before;
    while (rem > 0) {
        const slot = cur_pos % win;
        const take = @min(rem, win - slot);
        try self.moe_pipes.encodeCopyStrided(frame, .{
            .src = .{ .buffer = src_kv.buffer, .offset = src_kv.offset + @as(u64, cur_src_tok) * row_bytes },
            .dst = .{ .buffer = self.scratch_buf, .offset = ds.window_kv_cache_off + @as(u64, slot) * row_bytes },
            .num_rows = take,
            .copy_cols = d,
            .src_stride = d,
            .dst_stride = d,
        }, first);
        first = false;
        rem -= take;
        cur_src_tok += take;
        cur_pos += take;
    }
}

pub fn execDsV41AttnForward(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    ds: *const DsV41AttnLayerWeights,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    commit_kv: bool,
    is_wide: bool,
    is_tree: bool,
) GraphStepError!void {
    const f = try self.ensureFrame(frame_opt);
    const sc = if (is_wide) &self.wp_ds_attn_scratch else &self.ds_attn_scratch;
    const x_norm_bind = if (is_wide) self.wp_x_norm_bind else self.x_norm_bind;
    const proj_out_bind = if (is_wide) self.wp_proj_out_bind else self.proj_out_bind;
    const n_heads: u32 = self.config.num_attention_heads;
    const kv_owner = &self.layers[ds.kv_owner_layer].attn.ds_v41_mla;
    const idx_owner = &self.layers[ds.index_owner_layer].attn.ds_v41_mla;
    const pos_bind_opt: ?metal.BufferBinding = if (is_tree) self.positions_bind else null;

    // 1. Q projection: `wq_a -> q_norm -> wq_b -> complex RoPE`.
    try self.encodeLinearByWide(f, ds.wq_a, x_norm_bind, sc.q_a_bind, m, is_wide, true);
    if (self.hasActiveLoraFor(l, .q_a_proj)) {
        _ = try self.encodeLoraSingle(f, l, .q_a_proj, x_norm_bind, sc.q_a_bind, m, ds.wq_a.k, ds.wq_a.n, true);
    }
    try self.attn_pipes.encodeRmsNorm(f, .{
        .x = sc.q_a_bind,
        .w = ds.q_norm.binding,
        .y = sc.q_a_norm_bind,
        .num_rows = m,
        .hidden_dim = ds.wq_a.n,
        .eps = self.config.rms_norm_eps,
        .w_dtype = ds.q_norm.dtype,
        .unit_offset = false,
    }, true);
    try self.encodeLinearByWide(f, ds.wq_b, sc.q_a_norm_bind, sc.q_full_bind, m, is_wide, true);
    if (self.hasActiveLoraFor(l, .q_b_proj)) {
        _ = try self.encodeLoraSingle(f, l, .q_b_proj, sc.q_a_norm_bind, sc.q_full_bind, m, ds.wq_b.k, ds.wq_b.n, true);
    }
    if (ds.rope_dim >= 2 and ds.q_head_dim >= ds.rope_dim) {
        try self.hybrid_pipes.encodeM94RopeComplex(f, .{
            .x = sc.q_full_bind,
            .positions = pos_bind_opt,
            .num_tokens = m,
            .num_heads = n_heads,
            .head_stride = ds.q_head_dim,
            .rot_offset = ds.q_head_dim - ds.rope_dim,
            .rot_dim = ds.rope_dim,
            .base_pos = base_pos,
            .rope_theta = self.config.rope_theta,
            .rope_factor = self.config.yarn.factor,
            .beta_fast = self.config.yarn.beta_fast,
            .beta_slow = self.config.yarn.beta_slow,
            .original_seq_len = self.config.yarn.original_max_pos,
        }, true);
    }

    // 2. Shared KV projection (`wkv -> kv_norm -> complex RoPE`) + optional Compressor + Indexer K.
    const win_kv_cur: metal.BufferBinding = if (is_wide and kv_owner.owns_kv and ds.kv_owner_layer == l)
        sc.kv_norm_bind
    else
        .{ .buffer = self.scratch_buf, .offset = kv_owner.tree_kv_off };

    if (ds.owns_kv and loop_step == 0) {
        const wkv = ds.wkv.?;
        const kv_norm = ds.kv_norm.?;
        try self.encodeLinearByWide(f, wkv, x_norm_bind, sc.kv_raw_bind, m, is_wide, false);
        if (self.hasActiveLoraFor(l, .kv_a_proj)) {
            _ = try self.encodeLoraSingle(f, l, .kv_a_proj, x_norm_bind, sc.kv_raw_bind, m, wkv.k, wkv.n, true);
        }
        if (ds.kv_norm_dim == ds.kv_dim) {
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = sc.kv_raw_bind,
                .w = kv_norm.binding,
                .y = win_kv_cur,
                .num_rows = m,
                .hidden_dim = ds.kv_dim,
                .eps = self.config.rms_norm_eps,
                .w_dtype = kv_norm.dtype,
                .unit_offset = false,
            }, true);
        } else {
            // Synth layout: norm prefix `[0 .. kv_norm_dim)`, keep rope tail `[kv_norm_dim .. kv_dim)`.
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.kv_raw_bind,
                .dst = sc.comp_kv_in_bind,
                .num_rows = m,
                .copy_cols = ds.kv_norm_dim,
                .src_stride = ds.kv_dim,
                .dst_stride = ds.kv_norm_dim,
            }, true);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = sc.comp_kv_in_bind,
                .w = kv_norm.binding,
                .y = sc.comp_out_bind,
                .num_rows = m,
                .hidden_dim = ds.kv_norm_dim,
                .eps = self.config.rms_norm_eps,
                .w_dtype = kv_norm.dtype,
                .unit_offset = false,
            }, true);
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.comp_out_bind,
                .dst = win_kv_cur,
                .num_rows = m,
                .copy_cols = ds.kv_norm_dim,
                .src_stride = ds.kv_norm_dim,
                .dst_stride = ds.kv_dim,
                .dst_col_off = 0,
            }, true);
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.kv_raw_bind,
                .dst = win_kv_cur,
                .num_rows = m,
                .copy_cols = ds.kv_dim - ds.kv_norm_dim,
                .src_stride = ds.kv_dim,
                .src_col_off = ds.kv_norm_dim,
                .dst_stride = ds.kv_dim,
                .dst_col_off = ds.kv_norm_dim,
            }, false);
        }
        if (ds.rope_dim >= 2 and ds.kv_dim >= ds.rope_dim) {
            try self.hybrid_pipes.encodeM94RopeComplex(f, .{
                .x = win_kv_cur,
                .positions = pos_bind_opt,
                .num_tokens = m,
                .num_heads = 1,
                .head_stride = ds.kv_dim,
                .rot_offset = ds.kv_dim - ds.rope_dim,
                .rot_dim = ds.rope_dim,
                .base_pos = base_pos,
                .rope_theta = self.config.rope_theta,
                .rope_factor = self.config.yarn.factor,
                .beta_fast = self.config.yarn.beta_fast,
                .beta_slow = self.config.yarn.beta_slow,
                .original_seq_len = self.config.yarn.original_max_pos,
            }, true);
        }
        // Optional Compressor (`compress_ratios[l] > 0`).
        if (ds.compress_ratio > 0) {
            const ratio = ds.compress_ratio;
            const end_pos = base_pos + m;
            const out_start = base_pos / ratio;
            const out_count = (end_pos / ratio) - out_start;
            if (ds.compressor) |comp| {
                const comp_in = if (comp.input_is_kv) sc.kv_raw_bind else x_norm_bind;
                const kv_in_b: metal.BufferBinding = if (!commit_kv)
                    .{ .buffer = self.scratch_buf, .offset = comp.tree_kv_in_off }
                else
                    sc.comp_kv_in_bind;
                const gate_in_b: metal.BufferBinding = if (!commit_kv)
                    .{ .buffer = self.scratch_buf, .offset = comp.tree_gate_in_off }
                else
                    sc.comp_gate_in_bind;
                try self.encodeLinearByWide(f, comp.wkv, comp_in, kv_in_b, m, is_wide, true);
                try self.encodeLinearByWide(f, comp.wgate, comp_in, gate_in_b, m, is_wide, false);
                if (commit_kv or (out_count > 0 and out_start + out_count <= ds.max_comp_len)) {
                    const lat_dst: metal.BufferBinding = if (out_count > 0 and out_start + out_count <= ds.max_comp_len)
                        .{ .buffer = self.scratch_buf, .offset = ds.compress_kv_cache_off + @as(u64, out_start) * ds.kv_dim * @sizeOf(f16) }
                    else
                        .{ .buffer = self.scratch_buf, .offset = ds.tree_comp_out_off };
                    try self.hybrid_pipes.encodeM94DsCompressorPool(f, .{
                        .kv_in = kv_in_b,
                        .gate_in = gate_in_b,
                        .norm_w = comp.norm.binding,
                        .kv_state = .{ .buffer = self.scratch_buf, .offset = comp.kv_state_off },
                        .score_state = .{ .buffer = self.scratch_buf, .offset = comp.score_state_off },
                        .latent_out = lat_dst,
                        .num_tokens = m,
                        .start_pos = base_pos,
                        .head_dim = ds.kv_dim,
                        .ratio = ratio,
                        .gate_dim = comp.wgate.n,
                        .norm_dtype = floatToScalarDType(comp.norm.dtype),
                        .rms_eps = self.config.rms_norm_eps,
                        .write_state = commit_kv,
                    }, true);
                    if (out_count > 0 and ds.rope_dim >= 2 and ds.kv_dim >= ds.rope_dim) {
                        try self.hybrid_pipes.encodeM94RopeComplex(f, .{
                            .x = lat_dst,
                            .positions = null,
                            .num_tokens = out_count,
                            .num_heads = 1,
                            .head_stride = ds.kv_dim,
                            .rot_offset = ds.kv_dim - ds.rope_dim,
                            .rot_dim = ds.rope_dim,
                            .base_pos = out_start,
                            .rope_theta = self.config.compress_rope_theta,
                            .rope_factor = self.config.yarn.factor,
                            .beta_fast = self.config.yarn.beta_fast,
                            .beta_slow = self.config.yarn.beta_slow,
                            .original_seq_len = self.config.yarn.original_max_pos,
                        }, true);
                    }
                }
            } else if (ratio == 1 and base_pos + m <= ds.max_comp_len) {
                // `ratio == 1` without a separate compressor module: mirror normalized KV into
                // compressed cache (for `!commit_kv`, writes only dead tail `[base_pos .. base_pos + m)`
                // which `commitDsV41AttnAccepted` overwrites with the accepted branch).
                try self.moe_pipes.encodeCopyStrided(f, .{
                    .src = win_kv_cur,
                    .dst = .{ .buffer = self.scratch_buf, .offset = ds.compress_kv_cache_off + @as(u64, base_pos) * ds.kv_dim * @sizeOf(f16) },
                    .num_rows = m,
                    .copy_cols = ds.kv_dim,
                    .src_stride = ds.kv_dim,
                    .dst_stride = ds.kv_dim,
                }, true);
            }
        }
        // Optional Indexer K update.
        if (ds.indexer) |idx| {
            const idx_k_dst: metal.BufferBinding = if (is_wide)
                sc.idx_k_bind
            else
                .{ .buffer = self.scratch_buf, .offset = ds.tree_idx_k_off };
            try self.encodeLinearByWide(f, idx.wk, x_norm_bind, sc.idx_k_bind, m, is_wide, false);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = sc.idx_k_bind,
                .w = idx.k_norm.binding,
                .y = idx_k_dst,
                .num_rows = m,
                .hidden_dim = idx.idx_head_dim,
                .eps = self.config.rms_norm_eps,
                .w_dtype = idx.k_norm.dtype,
                .unit_offset = false,
            }, true);
            const idx_rot = @min(ds.rope_dim, idx.idx_head_dim);
            if (idx_rot >= 2) {
                try self.hybrid_pipes.encodeM94RopeComplex(f, .{
                    .x = idx_k_dst,
                    .positions = pos_bind_opt,
                    .num_tokens = m,
                    .num_heads = 1,
                    .head_stride = idx.idx_head_dim,
                    .rot_offset = idx.idx_head_dim - idx_rot,
                    .rot_dim = idx_rot,
                    .base_pos = base_pos,
                    .rope_theta = if (ds.compress_ratio > 0) self.config.compress_rope_theta else self.config.rope_theta,
                    .rope_factor = self.config.yarn.factor,
                    .beta_fast = self.config.yarn.beta_fast,
                    .beta_slow = self.config.yarn.beta_slow,
                    .original_seq_len = self.config.yarn.original_max_pos,
                }, true);
            }
            {
                const ratio: u32 = if (ds.compress_ratio > 0) ds.compress_ratio else 1;
                const row_b: u64 = @as(u64, idx.idx_head_dim) * @sizeOf(f16);
                if (ratio == 1 and base_pos + m <= ds.max_comp_len) {
                    try self.moe_pipes.encodeCopyStrided(f, .{
                        .src = idx_k_dst,
                        .dst = .{ .buffer = self.scratch_buf, .offset = ds.index_k_cache_off + @as(u64, base_pos) * row_b },
                        .num_rows = m,
                        .copy_cols = idx.idx_head_dim,
                        .src_stride = idx.idx_head_dim,
                        .dst_stride = idx.idx_head_dim,
                    }, true);
                } else if (ratio > 1) {
                    var first_ic = true;
                    for (0..m) |i| {
                        const gpos = base_pos + @as(u32, @intCast(i));
                        if (((gpos + 1) % ratio) == 0) {
                            const cslot = gpos / ratio;
                            if (cslot < ds.max_comp_len) {
                                try self.moe_pipes.encodeCopyStrided(f, .{
                                    .src = .{ .buffer = idx_k_dst.buffer, .offset = idx_k_dst.offset + @as(u64, @intCast(i)) * row_b },
                                    .dst = .{ .buffer = self.scratch_buf, .offset = ds.index_k_cache_off + @as(u64, cslot) * row_b },
                                    .num_rows = 1,
                                    .copy_cols = idx.idx_head_dim,
                                    .src_stride = idx.idx_head_dim,
                                    .dst_stride = idx.idx_head_dim,
                                }, first_ic);
                                first_ic = false;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Optional compressed-latent Indexer top-k selection.
    const eff_ratio: u32 = kv_owner.compress_ratio;
    const comp_avail: u32 = if (eff_ratio > 0) @min((base_pos + m) / eff_ratio, kv_owner.max_comp_len) else 0;
    var active_comp_topk: u32 = 0;
    if (eff_ratio > 0 and comp_avail > 0) {
        if (idx_owner.indexer) |idx| {
            const idx_topk = @min(comp_avail, @min(self.config.index_topk, hybrid.M94_DS_INDEXER_MAX_TOPK));
            if (idx_topk > 0) {
                if (ds.index_owner_layer == l and loop_step == 0) {
                    try self.encodeLinearByWide(f, idx.wq_b, sc.q_a_norm_bind, sc.idx_q_bind, m, is_wide, true);
                    const idx_rot = @min(ds.rope_dim, idx.idx_head_dim);
                    if (idx_rot >= 2) {
                        try self.hybrid_pipes.encodeM94RopeComplex(f, .{
                            .x = sc.idx_q_bind,
                            .positions = pos_bind_opt,
                            .num_tokens = m,
                            .num_heads = idx.idx_n_heads,
                            .head_stride = idx.idx_head_dim,
                            .rot_offset = idx.idx_head_dim - idx_rot,
                            .rot_dim = idx_rot,
                            .base_pos = base_pos,
                            .rope_theta = self.config.compress_rope_theta,
                            .rope_factor = self.config.yarn.factor,
                            .beta_fast = self.config.yarn.beta_fast,
                            .beta_slow = self.config.yarn.beta_slow,
                            .original_seq_len = self.config.yarn.original_max_pos,
                        }, true);
                    }
                    try self.encodeLinearByWide(f, idx.weights_proj, x_norm_bind, sc.idx_weights_bind, m, is_wide, false);
                    const is_cand_src = if (self.config.candidate_source_layer_id) |cid| (cid == @as(u32, @intCast(l))) else false;
                    const uses_cands = if (self.config.candidate_source_layer_id) |cid| (@as(u32, @intCast(l)) > cid) else false;
                    const cand_blk_sz = @max(@as(u32, 1), self.config.candidate_block_size);
                    const cand_num_blks = (comp_avail + cand_blk_sz - 1) / cand_blk_sz;
                    try self.hybrid_pipes.encodeM94DsIndexerSelect(f, .{
                        .q_idx = sc.idx_q_bind,
                        .index_k_cache = .{ .buffer = self.scratch_buf, .offset = idx_owner.index_k_cache_off },
                        .weights = sc.idx_weights_bind,
                        .candidate_mask = if (is_cand_src or uses_cands) sc.idx_cand_mask_bind else null,
                        .topk_idxs_out = sc.idx_topk_bind,
                        .scores_scratch = sc.idx_scores_bind,
                        .num_tokens = m,
                        .start_pos = base_pos,
                        .idx_n_heads = idx.idx_n_heads,
                        .idx_head_dim = idx.idx_head_dim,
                        .ratio = eff_ratio,
                        .total_comp_len = comp_avail,
                        .index_topk = idx_topk,
                        .offset = 0,
                        .is_candidate_source = is_cand_src,
                        .uses_candidates = uses_cands,
                        .cand_topk_blocks = self.config.candidate_topk_blocks,
                        .cand_block_size = cand_blk_sz,
                        .cand_num_blocks = cand_num_blks,
                        .is_causal_prefill = (m > 1),
                    }, true);
                }
                active_comp_topk = idx_topk;
            }
        }
    }

    // 4. Shared-KV sparse latent attention (`attn_sink` + fused inverse complex RoPE).
    try self.hybrid_pipes.encodeM94DsLatentAttn(f, .{
        .q = sc.q_full_bind,
        .win_kv_cache = .{ .buffer = self.scratch_buf, .offset = kv_owner.window_kv_cache_off },
        .win_kv_cur = win_kv_cur,
        .comp_kv_cache = if (active_comp_topk > 0) .{ .buffer = self.scratch_buf, .offset = kv_owner.compress_kv_cache_off } else null,
        .topk_idxs = if (active_comp_topk > 0) sc.idx_topk_bind else null,
        .attn_sink = ds.attn_sink,
        .ancestor_masks = if (is_tree) self.ancestor_masks_bind else null,
        .out = sc.attn_out_bind,
        .num_q = m,
        .n_heads = n_heads,
        .q_head_dim = ds.q_head_dim,
        .kv_dim = ds.kv_dim,
        .v_head_dim = ds.v_head_dim,
        .nope_dim = ds.nope_dim,
        .rope_dim = ds.rope_dim,
        .window_size = kv_owner.window_size,
        .start_pos = base_pos,
        .compress_topk = active_comp_topk,
        .apply_inv_rope = ds.apply_inv_rope,
        .original_seq_len = self.config.yarn.original_max_pos,
        .rope_theta = self.config.rope_theta,
        .rope_factor = self.config.yarn.factor,
        .beta_fast = self.config.yarn.beta_fast,
        .beta_slow = self.config.yarn.beta_slow,
    }, true);

    // 5. Grouped low-rank output projection (`wo_a -> wo_b`) + W30 LoRA hook.
    if (ds.wo_a_groups.len > 0) {
        const g_cnt = ds.wo_a_groups.len;
        const total_attn_cols: u32 = n_heads * ds.v_head_dim;
        const g_in_cols: u32 = total_attn_cols / @as(u32, @intCast(g_cnt));
        const g_out_cols: u32 = ds.o_lora_rank;
        const total_mid_cols: u32 = @as(u32, @intCast(g_cnt)) * g_out_cols;
        for (0..g_cnt) |g| {
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.attn_out_bind,
                .dst = sc.wo_group_in_bind,
                .num_rows = m,
                .copy_cols = g_in_cols,
                .src_stride = total_attn_cols,
                .src_col_off = @as(u32, @intCast(g)) * g_in_cols,
                .dst_stride = g_in_cols,
            }, true);
            try self.encodeLinearByWide(f, ds.wo_a_groups[g], sc.wo_group_in_bind, sc.wo_group_out_bind, m, is_wide, true);
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.wo_group_out_bind,
                .dst = sc.wo_mid_bind,
                .num_rows = m,
                .copy_cols = g_out_cols,
                .src_stride = g_out_cols,
                .dst_stride = total_mid_cols,
                .dst_col_off = @as(u32, @intCast(g)) * g_out_cols,
            }, true);
        }
        try self.encodeLinearByWide(f, ds.wo_b, sc.wo_mid_bind, proj_out_bind, m, is_wide, true);
        if (self.hasActiveLoraFor(l, .o_proj)) {
            _ = try self.encodeLoraSingle(f, l, .o_proj, sc.wo_mid_bind, proj_out_bind, m, ds.wo_b.k, ds.wo_b.n, true);
        }
    } else {
        try self.encodeLinearByWide(f, ds.wo_a, sc.attn_out_bind, sc.wo_mid_bind, m, is_wide, true);
        if (ds.wo_a.n == ds.wo_b.k) {
            try self.encodeLinearByWide(f, ds.wo_b, sc.wo_mid_bind, proj_out_bind, m, is_wide, true);
            if (self.hasActiveLoraFor(l, .o_proj)) {
                _ = try self.encodeLoraSingle(f, l, .o_proj, sc.wo_mid_bind, proj_out_bind, m, ds.wo_b.k, ds.wo_b.n, true);
            }
        } else {
            // Synth compact grouped fold: sum `wo_a.n / wo_b.k` slices into `wo_b.k`.
            const sub_k: u32 = ds.wo_b.k;
            const slices: u32 = @max(@as(u32, 1), ds.wo_a.n / sub_k);
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.wo_mid_bind,
                .dst = sc.wo_group_out_bind,
                .num_rows = m,
                .copy_cols = sub_k,
                .src_stride = ds.wo_a.n,
                .src_col_off = 0,
                .dst_stride = sub_k,
            }, true);
            var s_i: u32 = 1;
            while (s_i < slices) : (s_i += 1) {
                try self.moe_pipes.encodeCopyStrided(f, .{
                    .src = sc.wo_mid_bind,
                    .dst = sc.wo_group_in_bind,
                    .num_rows = m,
                    .copy_cols = sub_k,
                    .src_stride = ds.wo_a.n,
                    .src_col_off = s_i * sub_k,
                    .dst_stride = sub_k,
                }, true);
                try self.moe_pipes.encodeResidualAdd(f, .{
                    .x = sc.wo_group_out_bind,
                    .delta = sc.wo_group_in_bind,
                    .count = m * sub_k,
                }, true);
            }
            try self.encodeLinearByWide(f, ds.wo_b, sc.wo_group_out_bind, proj_out_bind, m, is_wide, true);
            if (self.hasActiveLoraFor(l, .o_proj)) {
                _ = try self.encodeLoraSingle(f, l, .o_proj, sc.wo_group_out_bind, proj_out_bind, m, ds.wo_b.k, ds.wo_b.n, true);
            }
        }
    }

    // 6. Commit sliding-window KV directly on linear prefill / single-token decode.
    if (ds.owns_kv and commit_kv) {
        try self.encodeDsV41WindowKvWriteLinear(f, win_kv_cur, ds, base_pos, m, true);
    }
}

pub fn commitDsV41AttnAccepted(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    ds: *const DsV41AttnLayerWeights,
    base_pos: u32,
    accepted_nodes: []const u16,
    barrier_before: bool,
) GraphStepError!void {
    if (!ds.owns_kv or accepted_nodes.len == 0) return;
    const d = ds.kv_dim;
    const row_b: u64 = @as(u64, d) * @sizeOf(f16);
    const win = @max(@as(u32, 1), ds.window_size);
    var first = barrier_before;
    for (accepted_nodes, 0..) |nid, i| {
        const gpos = base_pos + @as(u32, @intCast(i));
        const slot = gpos % win;
        try self.moe_pipes.encodeCopyStrided(frame, .{
            .src = .{ .buffer = self.scratch_buf, .offset = ds.tree_kv_off + @as(u64, nid) * row_b },
            .dst = .{ .buffer = self.scratch_buf, .offset = ds.window_kv_cache_off + @as(u64, slot) * row_b },
            .num_rows = 1,
            .copy_cols = d,
            .src_stride = d,
            .dst_stride = d,
        }, first);
        first = false;
    }
    if (ds.compress_ratio > 0) {
        const ratio = ds.compress_ratio;
        if (ds.compressor) |comp| {
            const sc = &self.ds_attn_scratch;
            {
                const n_acc: u32 = @intCast(accepted_nodes.len);
                const g_cols: u32 = comp.wgate.n;
                const g_row_b: u64 = @as(u64, g_cols) * @sizeOf(f16);
                var first_cg = true;
                for (accepted_nodes, 0..) |nid, i| {
                    try self.moe_pipes.encodeCopyStrided(frame, .{
                        .src = .{ .buffer = self.scratch_buf, .offset = comp.tree_kv_in_off + @as(u64, nid) * row_b },
                        .dst = .{ .buffer = sc.comp_kv_in_bind.buffer, .offset = sc.comp_kv_in_bind.offset + @as(u64, @intCast(i)) * row_b },
                        .num_rows = 1,
                        .copy_cols = d,
                        .src_stride = d,
                        .dst_stride = d,
                    }, first_cg);
                    try self.moe_pipes.encodeCopyStrided(frame, .{
                        .src = .{ .buffer = self.scratch_buf, .offset = comp.tree_gate_in_off + @as(u64, nid) * g_row_b },
                        .dst = .{ .buffer = sc.comp_gate_in_bind.buffer, .offset = sc.comp_gate_in_bind.offset + @as(u64, @intCast(i)) * g_row_b },
                        .num_rows = 1,
                        .copy_cols = g_cols,
                        .src_stride = g_cols,
                        .dst_stride = g_cols,
                    }, false);
                    first_cg = false;
                }
                const end_pos = base_pos + n_acc;
                const out_start = base_pos / ratio;
                const out_count = (end_pos / ratio) - out_start;
                const lat_dst: metal.BufferBinding = if (out_count > 0 and out_start + out_count <= ds.max_comp_len)
                    .{ .buffer = self.scratch_buf, .offset = ds.compress_kv_cache_off + @as(u64, out_start) * row_b }
                else
                    .{ .buffer = self.scratch_buf, .offset = ds.tree_comp_out_off };
                try self.hybrid_pipes.encodeM94DsCompressorPool(frame, .{
                    .kv_in = sc.comp_kv_in_bind,
                    .gate_in = sc.comp_gate_in_bind,
                    .norm_w = comp.norm.binding,
                    .kv_state = .{ .buffer = self.scratch_buf, .offset = comp.kv_state_off },
                    .score_state = .{ .buffer = self.scratch_buf, .offset = comp.score_state_off },
                    .latent_out = lat_dst,
                    .num_tokens = n_acc,
                    .start_pos = base_pos,
                    .head_dim = d,
                    .ratio = ratio,
                    .gate_dim = g_cols,
                    .norm_dtype = floatToScalarDType(comp.norm.dtype),
                    .rms_eps = self.config.rms_norm_eps,
                    .write_state = true,
                }, true);
                if (out_count > 0 and ds.rope_dim >= 2 and d >= ds.rope_dim) {
                    try self.hybrid_pipes.encodeM94RopeComplex(frame, .{
                        .x = lat_dst,
                        .positions = null,
                        .num_tokens = out_count,
                        .num_heads = 1,
                        .head_stride = d,
                        .rot_offset = d - ds.rope_dim,
                        .rot_dim = ds.rope_dim,
                        .base_pos = out_start,
                        .rope_theta = self.config.compress_rope_theta,
                        .rope_factor = self.config.yarn.factor,
                        .beta_fast = self.config.yarn.beta_fast,
                        .beta_slow = self.config.yarn.beta_slow,
                        .original_seq_len = self.config.yarn.original_max_pos,
                    }, true);
                }
            }
        } else if (ratio == 1) {
            for (accepted_nodes, 0..) |nid, i| {
                const gpos = base_pos + @as(u32, @intCast(i));
                if (gpos < ds.max_comp_len) {
                    try self.moe_pipes.encodeCopyStrided(frame, .{
                        .src = .{ .buffer = self.scratch_buf, .offset = ds.tree_kv_off + @as(u64, nid) * row_b },
                        .dst = .{ .buffer = self.scratch_buf, .offset = ds.compress_kv_cache_off + @as(u64, gpos) * row_b },
                        .num_rows = 1,
                        .copy_cols = d,
                        .src_stride = d,
                        .dst_stride = d,
                    }, false);
                }
            }
        }
    }
    if (ds.indexer) |idx| {
        const idx_b: u64 = @as(u64, idx.idx_head_dim) * @sizeOf(f16);
        const ratio: u32 = if (ds.compress_ratio > 0) ds.compress_ratio else 1;
        for (accepted_nodes, 0..) |nid, i| {
            const gpos = base_pos + @as(u32, @intCast(i));
            if (ratio == 1) {
                try self.moe_pipes.encodeCopyStrided(frame, .{
                    .src = .{ .buffer = self.scratch_buf, .offset = ds.tree_idx_k_off + @as(u64, nid) * idx_b },
                    .dst = .{ .buffer = self.scratch_buf, .offset = ds.index_k_cache_off + @as(u64, gpos) * idx_b },
                    .num_rows = 1,
                    .copy_cols = idx.idx_head_dim,
                    .src_stride = idx.idx_head_dim,
                    .dst_stride = idx.idx_head_dim,
                }, false);
            } else if (((gpos + 1) % ratio) == 0) {
                const cslot = gpos / ratio;
                if (cslot < ds.max_comp_len) {
                    try self.moe_pipes.encodeCopyStrided(frame, .{
                        .src = .{ .buffer = self.scratch_buf, .offset = ds.tree_idx_k_off + @as(u64, nid) * idx_b },
                        .dst = .{ .buffer = self.scratch_buf, .offset = ds.index_k_cache_off + @as(u64, cslot) * idx_b },
                        .num_rows = 1,
                        .copy_cols = idx.idx_head_dim,
                        .src_stride = idx.idx_head_dim,
                        .dst_stride = idx.idx_head_dim,
                    }, false);
                }
            }
        }
    }
}

pub fn updateCedEncoderSummaryNoBridge(self: *GraphModel, base_pos: u32, m: u32, is_wide: bool) void {
    const h: usize = self.config.hidden_size;
    if (self.ced_encoder_sum_host.len != h or self.ced_encoder_summary_host.len != h) return;
    const src_host = if (is_wide) self.wp_x_host else self.x_host;
    if (base_pos == 0) @memset(self.ced_encoder_sum_host, 0.0);
    for (0..m) |tok| {
        const row = src_host[tok * h ..][0..h];
        for (0..h) |d| self.ced_encoder_sum_host[d] += @as(f32, @floatCast(row[d]));
    }
    const inv_len: f32 = 1.0 / @as(f32, @floatFromInt(base_pos + m));
    for (0..h) |d| self.ced_encoder_summary_host[d] = self.ced_encoder_sum_host[d] * inv_len;
}

pub fn execKdaLayerForward(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    kda: KdaLayerWeights,
    m: u32,
    loop_step: u32,
    commit_state: bool,
    is_wide: bool,
) GraphStepError!void {
    const cfg = self.config;
    const ka = &(self.kda_arena.?);
    const qkv_dim: u32 = cfg.kdaQkvDim();
    const n_heads: u32 = cfg.kda_num_heads;
    const head_dim: u32 = cfg.kda_head_dim;
    const lora_rank: u32 = kda.lora_rank;
    const has_conv = (kda.q_conv_w != null and kda.conv_k > 1);

    const x_norm_bind = if (is_wide) self.wp_x_norm_bind else self.x_norm_bind;
    const attn_out_bind = if (is_wide) self.wp_attn_out_bind else self.attn_out_bind;
    const proj_out_bind = if (is_wide) self.wp_proj_out_bind else self.proj_out_bind;
    const z_bind = if (is_wide) self.wp_gdn_z_bind else self.gdn_z_bind;
    const ksc = if (is_wide) self.wp_g27_kda_scratch else self.g27_kda_scratch;

    const q_raw_bind: metal.BufferBinding = if (is_wide)
        self.wp_q_bind
    else
        .{ .buffer = self.scratch_buf, .offset = kda.tree_q_raw_off };
    const k_raw_bind: metal.BufferBinding = if (is_wide)
        self.wp_k_bind
    else if (has_conv)
        .{ .buffer = self.scratch_buf, .offset = kda.tree_k_raw_off }
    else
        .{ .buffer = self.scratch_buf, .offset = kda.tree_k_off };
    const v_raw_bind: metal.BufferBinding = if (is_wide)
        self.wp_v_bind
    else if (has_conv)
        .{ .buffer = self.scratch_buf, .offset = kda.tree_v_raw_off }
    else
        .{ .buffer = self.scratch_buf, .offset = kda.tree_v_off };

    const q_eff_bind: metal.BufferBinding = if (has_conv)
        (if (is_wide) self.wp_q_conv_bind else self.q_conv_bind)
    else
        q_raw_bind;
    const k_eff_bind: metal.BufferBinding = if (has_conv)
        (if (is_wide) self.wp_k_conv_bind else .{ .buffer = self.scratch_buf, .offset = kda.tree_k_off })
    else
        k_raw_bind;
    const v_eff_bind: metal.BufferBinding = if (has_conv)
        (if (is_wide) self.wp_v_conv_bind else .{ .buffer = self.scratch_buf, .offset = kda.tree_v_off })
    else
        v_raw_bind;

    const g_out_bind: metal.BufferBinding = if (is_wide)
        ksc.g_out_bind
    else
        .{ .buffer = self.scratch_buf, .offset = kda.tree_g_off };
    const beta_out_bind: metal.BufferBinding = if (is_wide)
        ksc.beta_out_bind
    else
        .{ .buffer = self.scratch_buf, .offset = kda.tree_beta_off };

    const encodeMatmul = struct {
        fn call(
            gm: *GraphModel,
            f: *metal.Compute.Frame,
            lin: qwen3.LinearBinding,
            x: metal.BufferBinding,
            y: metal.BufferBinding,
            rows: u32,
            wide: bool,
            barrier: bool,
        ) GraphStepError!void {
            if (wide) {
                try gm.encodeLinearGemmWithTile(f, lin, x, y, rows, true, barrier);
            } else {
                try gm.encodeLinearBatched(f, lin, x, y, rows, barrier);
            }
        }
    }.call;

    const f = try self.ensureFrame(frame_opt);

    // 1. Q, K, V, b_proj, plus either dense `{f,g}_proj` (`no_kda_lora = true`) or low-rank `{f,g}_{a,b}_proj`
    if (kda.no_kda_lora) {
        const fp = kda.f_proj.?;
        const gp = kda.g_proj.?;
        try encodeMatmul(self, f, kda.q_proj, x_norm_bind, q_raw_bind, m, is_wide, true);
        try encodeMatmul(self, f, kda.k_proj, x_norm_bind, k_raw_bind, m, is_wide, false);
        try encodeMatmul(self, f, kda.v_proj, x_norm_bind, v_raw_bind, m, is_wide, false);
        try encodeMatmul(self, f, kda.b_proj, x_norm_bind, ksc.b_raw_bind, m, is_wide, false);
        try encodeMatmul(self, f, fp, x_norm_bind, ksc.f_raw_bind, m, is_wide, false);
        try encodeMatmul(self, f, gp, x_norm_bind, z_bind, m, is_wide, false);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .q_proj, x_norm_bind, q_raw_bind, m, kda.q_proj.k, kda.q_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .k_proj, x_norm_bind, k_raw_bind, m, kda.k_proj.k, kda.k_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .v_proj, x_norm_bind, v_raw_bind, m, kda.v_proj.k, kda.v_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .b_proj, x_norm_bind, ksc.b_raw_bind, m, kda.b_proj.k, kda.b_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .f_proj, x_norm_bind, ksc.f_raw_bind, m, fp.k, fp.n, true);
            _ = try self.encodeLoraSingle(f, l, .gate_attn, x_norm_bind, z_bind, m, gp.k, gp.n, true);
        }
    } else {
        if (kda.fused_qkvbfg_a_proj) |fused| {
            const total_cols: u32 = 3 * qkv_dim + n_heads + 2 * lora_rank;
            try encodeMatmul(self, f, fused, x_norm_bind, ksc.fused_qkvbfg_out_bind, m, is_wide, true);
            try self.moe_pipes.encodeCopyStrided(f, .{ .src = ksc.fused_qkvbfg_out_bind, .dst = q_raw_bind, .num_rows = m, .copy_cols = qkv_dim, .src_stride = total_cols, .src_col_off = 0, .dst_stride = qkv_dim }, true);
            try self.moe_pipes.encodeCopyStrided(f, .{ .src = ksc.fused_qkvbfg_out_bind, .dst = k_raw_bind, .num_rows = m, .copy_cols = qkv_dim, .src_stride = total_cols, .src_col_off = qkv_dim, .dst_stride = qkv_dim }, false);
            try self.moe_pipes.encodeCopyStrided(f, .{ .src = ksc.fused_qkvbfg_out_bind, .dst = v_raw_bind, .num_rows = m, .copy_cols = qkv_dim, .src_stride = total_cols, .src_col_off = 2 * qkv_dim, .dst_stride = qkv_dim }, false);
            try self.moe_pipes.encodeCopyStrided(f, .{ .src = ksc.fused_qkvbfg_out_bind, .dst = ksc.b_raw_bind, .num_rows = m, .copy_cols = n_heads, .src_stride = total_cols, .src_col_off = 3 * qkv_dim, .dst_stride = n_heads }, false);
            try self.moe_pipes.encodeCopyStrided(f, .{ .src = ksc.fused_qkvbfg_out_bind, .dst = ksc.f_mid_bind, .num_rows = m, .copy_cols = lora_rank, .src_stride = total_cols, .src_col_off = 3 * qkv_dim + n_heads, .dst_stride = lora_rank }, false);
            try self.moe_pipes.encodeCopyStrided(f, .{ .src = ksc.fused_qkvbfg_out_bind, .dst = ksc.g_mid_bind, .num_rows = m, .copy_cols = lora_rank, .src_stride = total_cols, .src_col_off = 3 * qkv_dim + n_heads + lora_rank, .dst_stride = lora_rank }, false);
        } else {
            try encodeMatmul(self, f, kda.q_proj, x_norm_bind, q_raw_bind, m, is_wide, true);
            try encodeMatmul(self, f, kda.k_proj, x_norm_bind, k_raw_bind, m, is_wide, false);
            try encodeMatmul(self, f, kda.v_proj, x_norm_bind, v_raw_bind, m, is_wide, false);
            try encodeMatmul(self, f, kda.b_proj, x_norm_bind, ksc.b_raw_bind, m, is_wide, false);
            try encodeMatmul(self, f, kda.f_a_proj, x_norm_bind, ksc.f_mid_bind, m, is_wide, false);
            try encodeMatmul(self, f, kda.g_a_proj, x_norm_bind, ksc.g_mid_bind, m, is_wide, false);
        }
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .q_proj, x_norm_bind, q_raw_bind, m, kda.q_proj.k, kda.q_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .k_proj, x_norm_bind, k_raw_bind, m, kda.k_proj.k, kda.k_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .v_proj, x_norm_bind, v_raw_bind, m, kda.v_proj.k, kda.v_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .b_proj, x_norm_bind, ksc.b_raw_bind, m, kda.b_proj.k, kda.b_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .f_a_proj, x_norm_bind, ksc.f_mid_bind, m, kda.f_a_proj.k, kda.f_a_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .g_a_proj, x_norm_bind, ksc.g_mid_bind, m, kda.g_a_proj.k, kda.g_a_proj.n, true);
        }

        // 2. Low-rank forget & output gates: `f_b(f_a(x))` and `g_b(g_a(x))`
        try encodeMatmul(self, f, kda.f_b_proj, ksc.f_mid_bind, ksc.f_raw_bind, m, is_wide, true);
        try encodeMatmul(self, f, kda.g_b_proj, ksc.g_mid_bind, z_bind, m, is_wide, false);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .f_b_proj, ksc.f_mid_bind, ksc.f_raw_bind, m, kda.f_b_proj.k, kda.f_b_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .g_b_proj, ksc.g_mid_bind, z_bind, m, kda.g_b_proj.k, kda.g_b_proj.n, true);
        }
    }

    // 3. Per-key-element decay `g` and scalar-per-head `beta`
    try self.hybrid_pipes.encodeKdaComputeGates(f, .{
        .f_raw = ksc.f_raw_bind,
        .b_raw = ksc.b_raw_bind,
        .a_log = kda.a_log,
        .dt_bias = kda.dt_bias,
        .g_out = g_out_bind,
        .beta_out = beta_out_bind,
        .m = m,
        .num_heads = n_heads,
        .head_dim = head_dim,
        .lower_bound = cfg.kda_lower_bound,
        .a_log_dtype = kda.a_log_dtype,
        .dt_bias_dtype = kda.dt_bias_dtype,
    }, true);

    // 4. Separate `{q,k,v}` causal depthwise Conv1d + SiLU
    const is_tree = (!is_wide and !commit_state);
    if (has_conv) {
        try self.hybrid_pipes.encodeKdaConv1dSilu(f, .{
            .q_in = q_raw_bind,
            .k_in = k_raw_bind,
            .v_in = v_raw_bind,
            .q_conv_w = kda.q_conv_w.?,
            .k_conv_w = kda.k_conv_w.?,
            .v_conv_w = kda.v_conv_w.?,
            .conv_state_in = .{ .buffer = self.scratch_buf, .offset = kda.conv_state_off },
            .conv_state_out = .{ .buffer = self.scratch_buf, .offset = kda.conv_state_off },
            .ancestor_masks = if (is_tree) self.ancestor_masks_bind else null,
            .q_out = q_eff_bind,
            .k_out = k_eff_bind,
            .v_out = v_eff_bind,
            .m = m,
            .qkv_dim = qkv_dim,
            .conv_k = kda.conv_k,
            .write_state = (commit_state and loop_step == 0),
            .is_tree = is_tree,
            .w_dtype = kda.conv_w_dtype,
        }, false);
    }

    // 5. KDA recurrent state update + output RMSNorm * sigmoid(z)
    const state_bind = try ka.committedBinding(self.scratch_buf, kda.kda_idx);
    const norm_w_bind: ?metal.BufferBinding = if (kda.o_norm) |on| on.binding else null;
    const norm_w_dt: quant.FloatDType = if (kda.o_norm) |on| on.dtype else .bf16;
    if (commit_state and loop_step == 0 and m == 1) {
        try self.hybrid_pipes.encodeKdaDecode(f, .{
            .q = q_eff_bind,
            .k = k_eff_bind,
            .v = v_eff_bind,
            .g = g_out_bind,
            .beta = beta_out_bind,
            .z = z_bind,
            .norm_w = norm_w_bind,
            .norm_dtype = norm_w_dt,
            .state_in = state_bind,
            .state_out = state_bind,
            .out = attn_out_bind,
            .num_heads = n_heads,
            .head_k_dim = head_dim,
            .head_v_dim = head_dim,
            .l2_eps = 1e-6,
            .rms_eps = cfg.rms_norm_eps,
            .apply_l2_norm = true,
            .per_head_norm = false,
            .beta_apply_sigmoid = false,
        }, true);
    } else if (commit_state and loop_step == 0) {
        try self.hybrid_pipes.encodeKdaPrefill(f, .{
            .q = q_eff_bind,
            .k = k_eff_bind,
            .v = v_eff_bind,
            .g = g_out_bind,
            .beta = beta_out_bind,
            .z = z_bind,
            .norm_w = norm_w_bind,
            .norm_dtype = norm_w_dt,
            .state_in = state_bind,
            .state_out = state_bind,
            .out = attn_out_bind,
            .seq_len = m,
            .num_heads = n_heads,
            .head_k_dim = head_dim,
            .head_v_dim = head_dim,
            .l2_eps = 1e-6,
            .rms_eps = cfg.rms_norm_eps,
            .apply_l2_norm = true,
            .per_head_norm = false,
            .beta_apply_sigmoid = false,
        }, true);
    } else {
        try self.hybrid_pipes.encodeKdaTreeVerify(f, .{
            .q = q_eff_bind,
            .k = k_eff_bind,
            .v = v_eff_bind,
            .g = g_out_bind,
            .beta = beta_out_bind,
            .z = z_bind,
            .norm_w = norm_w_bind,
            .norm_dtype = norm_w_dt,
            .ancestor_masks = self.ancestor_masks_bind,
            .state_in = state_bind,
            .state_out = null,
            .out = attn_out_bind,
            .num_nodes = m,
            .num_heads = n_heads,
            .head_k_dim = head_dim,
            .head_v_dim = head_dim,
            .l2_eps = 1e-6,
            .rms_eps = cfg.rms_norm_eps,
            .apply_l2_norm = true,
            .per_head_norm = false,
            .beta_apply_sigmoid = false,
        }, true);
    }

    // 6. Output projection
    try encodeMatmul(self, f, kda.o_proj, attn_out_bind, proj_out_bind, m, is_wide, true);
    if (self.hasActiveLora()) {
        _ = try self.encodeLoraSingle(f, l, .o_proj, attn_out_bind, proj_out_bind, m, kda.o_proj.k, kda.o_proj.n, true);
    }
}

pub fn execMlaDsaLayerForward(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    mla: MlaDsaLayerWeights,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    commit_state: bool,
    is_wide: bool,
) GraphStepError!void {
    const cfg = self.config;
    const n_heads: u32 = cfg.num_attention_heads;
    const q_rank: u32 = cfg.q_lora_rank;
    const kv_rank: u32 = cfg.kv_lora_rank;
    const d_nope: u32 = cfg.qk_nope_head_dim;
    const d_rope: u32 = cfg.qk_rope_head_dim;
    const d_v: u32 = cfg.v_head_dim;
    const q_head_stride: u32 = d_nope + d_rope;
    const q_full_dim: u32 = n_heads * q_head_stride;
    const kv_a_dim: u32 = kv_rank + d_rope;
    const kpool: u32 = @max(cfg.index_kpool, 1);

    const sc = if (is_wide) &self.wp_mla_scratch else &self.mla_scratch;
    const dsc = if (is_wide) &self.wp_g27_dsa_scratch else &self.g27_dsa_scratch;
    const idx_buf_opt: ?*const hybrid.G27DsaIndexBuffer = if (is_wide)
        (if (self.wp_g27_dsa_idx_buf) |*b| b else null)
    else
        (if (self.g27_dsa_idx_buf) |*b| b else null);
    const x_norm_bind = if (is_wide) self.wp_x_norm_bind else self.x_norm_bind;
    const attn_out_bind = if (is_wide) self.wp_attn_out_bind else self.attn_out_bind;
    const proj_out_bind = if (is_wide) self.wp_proj_out_bind else self.proj_out_bind;
    const pos_bind: ?metal.BufferBinding = if (is_wide) null else self.positions_bind;

    const encodeMatmul = struct {
        fn call(
            gm: *GraphModel,
            f: *metal.Compute.Frame,
            lin: qwen3.LinearBinding,
            x: metal.BufferBinding,
            y: metal.BufferBinding,
            rows: u32,
            wide: bool,
            barrier: bool,
        ) GraphStepError!void {
            if (wide) {
                try gm.encodeLinearGemmWithTile(f, lin, x, y, rows, true, barrier);
            } else {
                try gm.encodeLinearBatched(f, lin, x, y, rows, barrier);
            }
        }
    }.call;

    const kv_arena = &(self.g27_mla_kv_arena.?);
    const kv_cache_bind = try kv_arena.layerBinding(self.scratch_buf, mla.mla_idx);
    const is_tree = (!is_wide and !commit_state);
    const lat_dst: metal.BufferBinding = if (is_tree)
        .{ .buffer = self.scratch_buf, .offset = mla.tree_latent_off }
    else
        sc.latent_norm_bind;
    const rope_dst: metal.BufferBinding = if (is_tree)
        .{ .buffer = self.scratch_buf, .offset = mla.tree_rope_off }
    else
        sc.rope_rot_bind;

    const f = try self.ensureFrame(frame_opt);

    // 1. Q path: `q_a_proj -> q_a_layernorm -> q_b_proj -> W_UK^T absorb` (+ optional `q_pe` split)
    try encodeMatmul(self, f, mla.q_a_proj, x_norm_bind, sc.q_a_bind, m, is_wide, true);
    if (self.hasActiveLora()) {
        _ = try self.encodeLoraSingle(f, l, .q_a_proj, x_norm_bind, sc.q_a_bind, m, mla.q_a_proj.k, mla.q_a_proj.n, true);
    }
    try self.attn_pipes.encodeRmsNorm(f, .{
        .x = sc.q_a_bind,
        .w = mla.q_a_norm.binding,
        .y = sc.q_a_norm_bind,
        .num_rows = m,
        .hidden_dim = q_rank,
        .eps = cfg.rms_norm_eps,
        .w_dtype = mla.q_a_norm.dtype,
    }, true);
    try encodeMatmul(self, f, mla.q_b_proj, sc.q_a_norm_bind, sc.q_full_bind, m, is_wide, true);
    if (self.hasActiveLora()) {
        _ = try self.encodeLoraSingle(f, l, .q_b_proj, sc.q_a_norm_bind, sc.q_full_bind, m, mla.q_b_proj.k, mla.q_b_proj.n, true);
    }

    for (0..n_heads) |hd| {
        const hd_u32: u32 = @intCast(hd);
        try self.moe_pipes.encodeCopyStrided(f, .{
            .src = sc.q_full_bind,
            .dst = sc.head_in_bind,
            .num_rows = m,
            .copy_cols = d_nope,
            .src_stride = q_full_dim,
            .src_col_off = hd_u32 * q_head_stride,
            .dst_stride = d_nope,
        }, true);
        try encodeMatmul(self, f, mla.w_uk_t_heads[hd], sc.head_in_bind, sc.head_out_bind, m, is_wide, true);
        try self.moe_pipes.encodeCopyStrided(f, .{
            .src = sc.head_out_bind,
            .dst = sc.q_nope_bind,
            .num_rows = m,
            .copy_cols = kv_rank,
            .src_stride = kv_rank,
            .dst_stride = n_heads * kv_rank,
            .dst_col_off = hd_u32 * kv_rank,
        }, true);
        if (d_rope > 0) {
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.q_full_bind,
                .dst = sc.q_pe_bind,
                .num_rows = m,
                .copy_cols = d_rope,
                .src_stride = q_full_dim,
                .src_col_off = hd_u32 * q_head_stride + d_nope,
                .dst_stride = n_heads * d_rope,
                .dst_col_off = hd_u32 * d_rope,
            }, false);
        }
    }

    // 2. Per-layer KV latent (+ optional RoPE) projection: EVERY `mla_dsa` layer owns its KV cache!
    try encodeMatmul(self, f, mla.kv_a_proj, x_norm_bind, sc.kv_a_bind, m, is_wide, true);
    if (self.hasActiveLora()) {
        _ = try self.encodeLoraSingle(f, l, .kv_a_proj, x_norm_bind, sc.kv_a_bind, m, mla.kv_a_proj.k, mla.kv_a_proj.n, true);
    }
    if (d_rope == 0) {
        try self.attn_pipes.encodeRmsNorm(f, .{
            .x = sc.kv_a_bind,
            .w = mla.kv_a_norm.binding,
            .y = lat_dst,
            .num_rows = m,
            .hidden_dim = kv_rank,
            .eps = cfg.rms_norm_eps,
            .w_dtype = mla.kv_a_norm.dtype,
        }, true);
    } else {
        try self.moe_pipes.encodeCopyStrided(f, .{
            .src = sc.kv_a_bind,
            .dst = sc.latent_raw_bind,
            .num_rows = m,
            .copy_cols = kv_rank,
            .src_stride = kv_a_dim,
            .src_col_off = 0,
            .dst_stride = kv_rank,
        }, true);
        try self.moe_pipes.encodeCopyStrided(f, .{
            .src = sc.kv_a_bind,
            .dst = rope_dst,
            .num_rows = m,
            .copy_cols = d_rope,
            .src_stride = kv_a_dim,
            .src_col_off = kv_rank,
            .dst_stride = d_rope,
        }, false);
        try self.attn_pipes.encodeRmsNorm(f, .{
            .x = sc.latent_raw_bind,
            .w = mla.kv_a_norm.binding,
            .y = lat_dst,
            .num_rows = m,
            .hidden_dim = kv_rank,
            .eps = cfg.rms_norm_eps,
            .w_dtype = mla.kv_a_norm.dtype,
        }, true);

        // 3. Interleaved RoPE on `q_pe` and `k_pe` (skipped completely when `d_rope == 0`, NoPE MLA!)
        try self.hybrid_pipes.encodeG27RopeInterleave(f, .{
            .x = sc.q_pe_bind,
            .positions = pos_bind,
            .num_tokens = m,
            .num_heads = n_heads,
            .head_stride = d_rope,
            .rot_dim = d_rope,
            .rot_offset = 0,
            .base_pos = base_pos,
            .rope_theta = cfg.rope_theta,
        }, true);
        try self.hybrid_pipes.encodeG27RopeInterleave(f, .{
            .x = rope_dst,
            .positions = pos_bind,
            .num_tokens = m,
            .num_heads = 1,
            .head_stride = d_rope,
            .rot_dim = d_rope,
            .rot_offset = 0,
            .base_pos = base_pos,
            .rope_theta = cfg.rope_theta,
        }, false);
    }

    // 4. Commit compressed KV on non-tree passes (`loop_step == 0`)
    if (commit_state and loop_step == 0) {
        try self.hybrid_pipes.encodeG27MlaKvWrite(f, .{
            .latent_in = lat_dst,
            .rope_in = if (d_rope > 0) rope_dst else null,
            .kv_cache = kv_cache_bind,
            .num_tokens = m,
            .kv_lora_rank = kv_rank,
            .qk_rope_head_dim = d_rope,
            .start_pos = base_pos,
        }, true);
    }

    // 5. DSA Indexer (`"full"` runs indexer + updates shared Top-K cache; `"shared"` = 0 indexer dispatches!)
    const committed_len_for_attn: u32 = if (commit_state) (base_pos + m) else base_pos;
    if (mla.indexer_mode == .full) {
        const idx_n_heads = cfg.index_n_heads;
        const idx_head_dim = cfg.index_head_dim;
        const k_idx_dst: metal.BufferBinding = if (is_tree)
            .{ .buffer = self.scratch_buf, .offset = mla.tree_idx_k_off }
        else
            dsc.k_idx_bind;
        const gate_dst: metal.BufferBinding = if (is_tree)
            .{ .buffer = self.scratch_buf, .offset = mla.tree_idx_gate_off }
        else
            dsc.idx_gate_bind;

        try encodeMatmul(self, f, mla.idx_wq_b.?, sc.q_a_norm_bind, dsc.q_idx_bind, m, is_wide, true);
        try encodeMatmul(self, f, mla.idx_wk.?, x_norm_bind, dsc.k_idx_raw_bind, m, is_wide, false);
        try encodeMatmul(self, f, mla.idx_weights_proj.?, x_norm_bind, dsc.idx_weights_bind, m, is_wide, false);
        if (kpool > 1) {
            try encodeMatmul(self, f, mla.idx_kpool_gate.?, x_norm_bind, gate_dst, m, is_wide, false);
        }
        try self.hybrid_pipes.encodeG27LayerNorm(f, .{
            .x = dsc.k_idx_raw_bind,
            .weight = mla.idx_k_norm_w.?,
            .bias = mla.idx_k_norm_b,
            .y = k_idx_dst,
            .num_rows = m,
            .dim = idx_head_dim,
            .w_dtype = mla.idx_k_norm_w_dtype,
            .b_dtype = mla.idx_k_norm_b_dtype,
            .eps = 1e-6,
        }, true);

        if (d_rope > 0) {
            try self.hybrid_pipes.encodeG27RopeInterleave(f, .{
                .x = dsc.q_idx_bind,
                .positions = pos_bind,
                .num_tokens = m,
                .num_heads = idx_n_heads,
                .head_stride = idx_head_dim,
                .rot_dim = d_rope,
                .rot_offset = 0,
                .base_pos = base_pos,
                .rope_theta = cfg.rope_theta,
            }, true);
            try self.hybrid_pipes.encodeG27RopeInterleave(f, .{
                .x = k_idx_dst,
                .positions = pos_bind,
                .num_tokens = m,
                .num_heads = 1,
                .head_stride = idx_head_dim,
                .rot_dim = d_rope,
                .rot_offset = 0,
                .base_pos = base_pos,
                .rope_theta = cfg.rope_theta,
            }, false);
        }

        const idx_kv = &(self.g27_dsa_idx_kv_arena.?);
        const k_cache_bind = try idx_kv.kBinding(self.scratch_buf, mla.full_idx_slot);
        const gate_cache_opt: ?metal.BufferBinding = if (kpool > 1)
            try idx_kv.gateBinding(self.scratch_buf, mla.full_idx_slot)
        else
            null;
        const pool_cache_opt: ?metal.BufferBinding = if (kpool > 1)
            try idx_kv.poolBinding(self.scratch_buf, mla.full_idx_slot)
        else
            null;

        if (commit_state and loop_step == 0) {
            try self.hybrid_pipes.encodeG27DsaIdxKvWrite(f, .{
                .k_in = k_idx_dst,
                .gate_in = if (kpool > 1) gate_dst else null,
                .k_cache = k_cache_bind,
                .gate_cache = gate_cache_opt,
                .num_tokens = m,
                .index_head_dim = idx_head_dim,
                .start_pos = base_pos,
            }, true);
            if (kpool > 1) {
                const start_pool = base_pos / kpool;
                const end_pool = (base_pos + m) / kpool;
                if (end_pool > start_pool) {
                    try self.hybrid_pipes.encodeG27DsaKpoolBuild(f, .{
                        .k_cache = k_cache_bind,
                        .gate_cache = gate_cache_opt.?,
                        .kpool_ape = mla.idx_kpool_ape.?,
                        .pool_k_cache = pool_cache_opt.?,
                        .start_pool = start_pool,
                        .end_pool = end_pool,
                        .index_head_dim = idx_head_dim,
                        .kpool = kpool,
                        .ape_dtype = mla.idx_kpool_ape_dtype,
                    }, true);
                }
            }
        }

        const idx_buf = idx_buf_opt.?;
        try self.hybrid_pipes.encodeG27DsaScoresAndTopK(f, .{
            .q_idx = dsc.q_idx_bind,
            .weights = dsc.idx_weights_bind,
            .k_cand_cache = if (kpool > 1) pool_cache_opt.? else k_cache_bind,
            .k_raw_cache = if (kpool > 1) k_cache_bind else null,
            .k_tree = if (is_tree) k_idx_dst else null,
            .gate_cache = gate_cache_opt,
            .gate_tree = if (is_tree and kpool > 1) gate_dst else null,
            .kpool_ape = mla.idx_kpool_ape,
            .ancestor_masks = if (is_tree) self.ancestor_masks_bind else null,
            .scores_scratch = idx_buf.scoresBinding(self.scratch_buf),
            .out_indices = idx_buf.indicesBinding(self.scratch_buf),
            .out_counts = idx_buf.countsBinding(self.scratch_buf),
            .num_rows = m,
            .index_n_heads = idx_n_heads,
            .index_head_dim = idx_head_dim,
            .committed_kv_len = committed_len_for_attn,
            .index_topk = cfg.index_topk,
            .max_out_k = idx_buf.spec.max_out_k,
            .kpool = kpool,
            .always_select_tail = cfg.index_kpool_always_select_tail,
            .causal_base_pos = base_pos,
            .is_tree = is_tree,
            .weights_f16 = true,
            .ape_dtype = mla.idx_kpool_ape_dtype,
        }, true);

        self.dsa_full_index_dispatches += 1;
        self.last_dsa_valid = true;
        self.last_dsa_num_rows = m;
        self.last_dsa_selected_row = m - 1;
        self.last_dsa_is_wide = is_wide;
    } else if (mla.indexer_mode == .shared) {
        // `"shared"` DSA layer (`3/4` of MoE layers on GLM-5.2/5.3): strictly 0 indexer dispatches!
        self.dsa_shared_reuse_hits += 1;
    }

    // 6. Absorbed MLA attention (full-causal when `indexer_mode == .none`, or sparse Top-K over DSA indices)
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_nope + d_rope)));
    if (mla.indexer_mode == .none) {
        try self.hybrid_pipes.encodeG28MlaFullAttn(f, .{
            .q_nope = sc.q_nope_bind,
            .q_pe = if (d_rope > 0) sc.q_pe_bind else null,
            .kv_cache = kv_cache_bind,
            .kv_tree_latent = if (is_tree) lat_dst else null,
            .kv_tree_rope = if (is_tree and d_rope > 0) rope_dst else null,
            .ancestor_masks = if (is_tree) self.ancestor_masks_bind else null,
            .out = sc.attn_latent_bind,
            .num_rows = m,
            .num_q_heads = n_heads,
            .kv_lora_rank = kv_rank,
            .qk_rope_head_dim = d_rope,
            .committed_kv_len = committed_len_for_attn,
            .causal_base_pos = base_pos,
            .is_tree = is_tree,
            .scale = attn_scale,
        }, true);
    } else {
        const idx_buf = idx_buf_opt.?;
        try self.hybrid_pipes.encodeG27MlaSparseAttn(f, .{
            .q_nope = sc.q_nope_bind,
            .q_pe = if (d_rope > 0) sc.q_pe_bind else null,
            .kv_cache = kv_cache_bind,
            .kv_tree_latent = if (is_tree) lat_dst else null,
            .kv_tree_rope = if (is_tree and d_rope > 0) rope_dst else null,
            .selected_indices = idx_buf.indicesBinding(self.scratch_buf),
            .selected_counts = idx_buf.countsBinding(self.scratch_buf),
            .out = sc.attn_latent_bind,
            .num_rows = m,
            .num_q_heads = n_heads,
            .kv_lora_rank = kv_rank,
            .qk_rope_head_dim = d_rope,
            .committed_kv_len = committed_len_for_attn,
            .max_out_k = idx_buf.spec.max_out_k,
            .scale = attn_scale,
        }, true);
    }

    // 7. Unabsorb per-head `W_UV` (`[m, n_heads, kv_rank]` -> `[m, n_heads, d_v]`),
    // optional `g_proj` sigmoid gate (`BailingMoeV3MultiLatentAttention`), and `o_proj`.
    for (0..n_heads) |hd| {
        const hd_u32: u32 = @intCast(hd);
        try self.moe_pipes.encodeCopyStrided(f, .{
            .src = sc.attn_latent_bind,
            .dst = sc.head_out_bind,
            .num_rows = m,
            .copy_cols = kv_rank,
            .src_stride = n_heads * kv_rank,
            .src_col_off = hd_u32 * kv_rank,
            .dst_stride = kv_rank,
        }, true);
        try encodeMatmul(self, f, mla.w_uv_heads[hd], sc.head_out_bind, sc.head_in_bind, m, is_wide, true);
        try self.moe_pipes.encodeCopyStrided(f, .{
            .src = sc.head_in_bind,
            .dst = attn_out_bind,
            .num_rows = m,
            .copy_cols = d_v,
            .src_stride = d_v,
            .dst_stride = n_heads * d_v,
            .dst_col_off = hd_u32 * d_v,
        }, true);
    }

    if (mla.g_proj) |gp| {
        try encodeMatmul(self, f, gp, x_norm_bind, sc.mla_gate_bind, m, is_wide, false);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .gate_attn, x_norm_bind, sc.mla_gate_bind, m, gp.k, gp.n, true);
        }
        try self.hybrid_pipes.encodeG28MlaOutGate(f, .{
            .attn_out = attn_out_bind,
            .gate = sc.mla_gate_bind,
            .num_rows = m,
            .num_heads = n_heads,
            .v_head_dim = d_v,
            .head_wise = mla.g_proj_head_wise,
        }, true);
    }

    try encodeMatmul(self, f, mla.o_proj, attn_out_bind, proj_out_bind, m, is_wide, true);
    if (self.hasActiveLora()) {
        _ = try self.encodeLoraSingle(f, l, .o_proj, attn_out_bind, proj_out_bind, m, mla.o_proj.k, mla.o_proj.n, true);
    }
}

pub fn encodeMhcAddResidual(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    streams: metal.BufferBinding,
    delta: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    try self.hybrid_pipes.encodeMegaMhcPostMix(frame, .{
        .config = .{
            .num_streams = self.config.mhc_num_streams,
            .hidden_size = self.config.hidden_size,
            .stream_dtype = .f16,
            .act_dtype = .f16,
            .norm_dtype = .f16,
            .rms_eps = self.config.rms_norm_eps,
            .sinkhorn_iters = 0,
            .activate_coeffs = false,
            .shared_coeffs = true,
            .apply_h_res_pre = false,
            .apply_h_res_post = false,
            .post_scale = 1.0,
        },
        .streams = streams,
        .sublayer_out = delta,
        .h_post = self.mhc_uniform_pre_bind,
        .h_res = null,
        .m = m,
    }, barrier_before);
}

/// M7 `C10` 196B Engram conditional memory lookup (`ADR-0019` Isolation #2):
/// `loop_step == 0` fetches multi-head `(k_h, v_h)` rows once via `F_NOCACHE` +
/// `PlePageCache`; `loop_step >= 1` reuses `LoopPleScratch` with strictly `0` NVMe
/// reads while dynamically re-gating against the current `hidden_norm_host`.
pub fn prepareEngramLayer(
    self: *GraphModel,
    prt: *PleRuntime,
    l: usize,
    token_ids: []const u32,
    ancestor_masks: ?[]const u64,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    hidden_norm_host: []const f16,
    is_wide: bool,
) GraphStepError!void {
    const orders = self.config.engramOrdersSlice();
    var max_order: usize = 2;
    for (orders) |ord| {
        if (ord > max_order) max_order = ord;
    }
    const h: usize = self.config.hidden_size;

    for (0..m) |node| {
        var rev: [ple_mod.ENGRAM_MAX_ORDER]u32 = undefined;
        var collected: usize = 0;
        rev[0] = token_ids[node];
        collected = 1;

        if (ancestor_masks) |masks| {
            var anc_nodes: [ple_mod.ENGRAM_MAX_ORDER]u32 = undefined;
            var n_anc: usize = 0;
            const mask = masks[node];
            if (node > 0) {
                var cand: isize = @as(isize, @intCast(node)) - 1;
                while (cand >= 0 and n_anc < max_order - 1) : (cand -= 1) {
                    if (((mask >> @intCast(cand)) & 1) != 0) {
                        anc_nodes[n_anc] = @intCast(cand);
                        n_anc += 1;
                    }
                }
            }
            for (0..n_anc) |a| {
                rev[collected] = token_ids[anc_nodes[a]];
                collected += 1;
            }
        } else {
            var back: usize = 1;
            while (collected < max_order and back <= node) : (back += 1) {
                rev[collected] = token_ids[node - back];
                collected += 1;
            }
        }
        var past_back: u32 = 1;
        while (collected < max_order and base_pos >= past_back) : (past_back += 1) {
            rev[collected] = self.token_history[base_pos - past_back];
            collected += 1;
        }
        for (0..collected) |k| {
            prt.engram_win_storage[node][k] = rev[collected - 1 - k];
        }
        prt.engram_windows[node] = prt.engram_win_storage[node][0..collected];
    }

    const dst_stride = if (is_wide) @as(usize, self.wide_prefill_max_tokens) * h else @as(usize, self.max_tree_nodes) * h;
    const dst_f16 = if (is_wide)
        self.wp_ple_f16_host[l * dst_stride ..][0 .. @as(usize, m) * h]
    else
        self.ple_f16_host[l * dst_stride ..][0 .. @as(usize, m) * h];

    const before_nvme = prt.store.stats().nvme_reads;
    try prt.store.lookupEngramConditional(
        @intCast(l),
        prt.engram_windows[0..m],
        orders,
        hidden_norm_host[0 .. @as(usize, m) * h],
        loop_step,
        &prt.scratch,
        dst_f16,
    );
    const after_nvme = prt.store.stats().nvme_reads;
    if (loop_step == 0) {
        self.loop_stats.ple_r0_fills += 1;
    } else {
        self.loop_stats.ple_r_ge1_reuses += 1;
        self.loop_stats.ple_r_ge1_nvme_reads += (after_nvme - before_nvme);
    }
    self.m7_stats.engram_lookups += m;
}

pub fn applyRopeHostF16(
    data: []f16,
    num_tokens: u32,
    num_heads: u32,
    d_rope: u32,
    positions: ?[]const u32,
    start_pos: u32,
    rope_theta: f32,
) void {
    const half_d: usize = d_rope / 2;
    const inv_d: f32 = 2.0 / @as(f32, @floatFromInt(d_rope));
    for (0..num_tokens) |t| {
        const pos_f: f32 = @floatFromInt(if (positions) |ps| ps[t] else (start_pos + @as(u32, @intCast(t))));
        for (0..num_heads) |hd| {
            const row = data[(t * num_heads + hd) * d_rope ..][0..d_rope];
            for (0..half_d) |j| {
                const freq = 1.0 / std.math.pow(f32, rope_theta, @as(f32, @floatFromInt(j)) * inv_d);
                const angle = pos_f * freq;
                const c = @cos(angle);
                const s = @sin(angle);
                const x0: f32 = @floatCast(row[j]);
                const x1: f32 = @floatCast(row[j + half_d]);
                row[j] = @floatCast(x0 * c - x1 * s);
                row[j + half_d] = @floatCast(x1 * c + x0 * s);
            }
        }
    }
}

/// Unified M7 (`R7`/`G11`) MLA + CSA2 (`Full`/`Reindex`/`Reuse`) + FP4 KV + SWA replay
/// attention executor shared across decode, `verifyTree`, and wide prefill.
pub fn execMlaCsa2LayerForward(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    mla: *MlaCsa2LayerWeights,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    commit_kv: bool,
    is_wide: bool,
    kv_len_override: ?u32,
) GraphStepError!void {
    const cfg = self.config;
    const n_heads: u32 = cfg.num_attention_heads;
    const kv_rank: u32 = cfg.kv_lora_rank;
    const q_rank: u32 = cfg.q_lora_rank;
    const d_nope: u32 = cfg.qk_nope_head_dim;
    const d_rope: u32 = cfg.qk_rope_head_dim;
    const d_v: u32 = cfg.v_head_dim;
    const q_head_stride: u32 = d_nope + d_rope;
    const q_full_dim: u32 = n_heads * q_head_stride;
    const kv_a_dim: u32 = kv_rank + d_rope;
    const v_total_dim: u32 = n_heads * d_v;

    const sc = if (is_wide) &self.wp_mla_scratch else &self.mla_scratch;
    const x_norm_bind = if (is_wide) self.wp_x_norm_bind else self.x_norm_bind;
    const pos3d_bind = if (is_wide) self.wp_pos3d_bind else self.pos3d_bind;
    const attn_out_bind = if (is_wide) self.wp_attn_out_bind else self.attn_out_bind;
    const proj_out_bind = if (is_wide) self.wp_proj_out_bind else self.proj_out_bind;

    const encodeMatmul = struct {
        fn call(
            gm: *const GraphModel,
            f: *metal.Compute.Frame,
            lin: qwen3.LinearBinding,
            x: metal.BufferBinding,
            y: metal.BufferBinding,
            rows: u32,
            wide: bool,
            barrier: bool,
        ) GraphStepError!void {
            if (wide) {
                try gm.encodeLinearGemmWithTile(f, lin, x, y, rows, true, barrier);
            } else {
                try gm.encodeLinearBatched(f, lin, x, y, rows, barrier);
            }
        }
    }.call;

    const kv_owner_mla = &self.layers[mla.kv_owner_layer].attn.mla_csa2;
    const idx_owner_mla = &self.layers[mla.index_owner_layer].attn.mla_csa2;
    const idx_buf = if (is_wide) &(idx_owner_mla.wp_index_buf.?) else &(idx_owner_mla.index_buf.?);
    const need_kv_proj = (mla.mode == .full and loop_step == 0 and kv_len_override == null);

    const lat_dst: metal.BufferBinding = if (!is_wide and mla.mode == .full)
        .{ .buffer = self.scratch_buf, .offset = mla.tree_latent_off }
    else
        sc.latent_norm_bind;
    const rope_dst: metal.BufferBinding = if (!is_wide and need_kv_proj)
        .{ .buffer = self.scratch_buf, .offset = mla.tree_rope_off }
    else
        sc.rope_rot_bind;

    {
        const f = try self.ensureFrame(frame_opt);

        // 1. Q path: `q_a_proj -> q_a_layernorm -> q_b_proj`.
        try encodeMatmul(self, f, mla.q_a_proj, x_norm_bind, sc.q_a_bind, m, is_wide, true);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .q_a_proj, x_norm_bind, sc.q_a_bind, m, mla.q_a_proj.k, mla.q_a_proj.n, true);
        }
        try self.attn_pipes.encodeRmsNorm(f, .{
            .x = sc.q_a_bind,
            .w = mla.q_a_norm.binding,
            .y = sc.q_a_norm_bind,
            .num_rows = m,
            .hidden_dim = q_rank,
            .eps = cfg.rms_norm_eps,
            .w_dtype = mla.q_a_norm.dtype,
        }, true);
        try encodeMatmul(self, f, mla.q_b_proj, sc.q_a_norm_bind, sc.q_full_bind, m, is_wide, true);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .q_b_proj, sc.q_a_norm_bind, sc.q_full_bind, m, mla.q_b_proj.k, mla.q_b_proj.n, true);
        }

        // 2. Absorb per-head `q_nope` via `W_UK^T` -> `[m, n_heads, kv_lora_rank]` and extract `q_pe`.
        for (0..n_heads) |hd| {
            const hd_u32: u32 = @intCast(hd);
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.q_full_bind,
                .dst = sc.head_in_bind,
                .num_rows = m,
                .copy_cols = d_nope,
                .src_stride = q_full_dim,
                .src_col_off = hd_u32 * q_head_stride,
                .dst_stride = d_nope,
            }, true);
            try encodeMatmul(self, f, mla.w_uk_t_heads[hd], sc.head_in_bind, sc.head_out_bind, m, is_wide, true);
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.head_out_bind,
                .dst = sc.q_nope_bind,
                .num_rows = m,
                .copy_cols = kv_rank,
                .src_stride = kv_rank,
                .dst_stride = n_heads * kv_rank,
                .dst_col_off = hd_u32 * kv_rank,
            }, true);
            if (d_rope > 0) {
                try self.moe_pipes.encodeCopyStrided(f, .{
                    .src = sc.q_full_bind,
                    .dst = sc.q_pe_bind,
                    .num_rows = m,
                    .copy_cols = d_rope,
                    .src_stride = q_full_dim,
                    .src_col_off = hd_u32 * q_head_stride + d_nope,
                    .dst_stride = n_heads * d_rope,
                    .dst_col_off = hd_u32 * d_rope,
                }, false);
            }
        }

        // 3. KV path (`Full` layers on `loop_step == 0` only): `kv_a_proj_with_mqa -> split -> kv_a_norm`.
        if (need_kv_proj) {
            try encodeMatmul(self, f, mla.kv_a_proj, x_norm_bind, sc.kv_a_bind, m, is_wide, true);
            if (self.hasActiveLora()) {
                _ = try self.encodeLoraSingle(f, l, .kv_a_proj, x_norm_bind, sc.kv_a_bind, m, mla.kv_a_proj.k, mla.kv_a_proj.n, true);
            }
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.kv_a_bind,
                .dst = sc.latent_raw_bind,
                .num_rows = m,
                .copy_cols = kv_rank,
                .src_stride = kv_a_dim,
                .src_col_off = 0,
                .dst_stride = kv_rank,
            }, true);
            if (d_rope > 0) {
                try self.moe_pipes.encodeCopyStrided(f, .{
                    .src = sc.kv_a_bind,
                    .dst = rope_dst,
                    .num_rows = m,
                    .copy_cols = d_rope,
                    .src_stride = kv_a_dim,
                    .src_col_off = kv_rank,
                    .dst_stride = d_rope,
                }, false);
            }
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = sc.latent_raw_bind,
                .w = mla.kv_a_norm.binding,
                .y = lat_dst,
                .num_rows = m,
                .hidden_dim = kv_rank,
                .eps = cfg.rms_norm_eps,
                .w_dtype = mla.kv_a_norm.dtype,
            }, true);
        }
    }

    // 4. Apply RoPE to `q_pe` (`[m, n_heads, d_rope]`) and (ONLY when `need_kv_proj`) `rope_dst` (`[m, 1, d_rope]`).
    //    When `need_kv_proj == false` (`loop_step >= 1` or `Reindex`/`Reuse`), pass throwaway `sc.rope_raw_bind`
    //    so `mla.tree_rope_off` from `loop_step == 0` is NEVER double-rotated in-place during `verifyTree`.
    if (d_rope > 0) {
        if ((d_rope % 4) == 0 and d_rope <= hybrid.MAX_QSA_HEAD_DIM) {
            const f = try self.ensureFrame(frame_opt);
            try self.hybrid_pipes.encodeQsaPrefillRope(f, .{
                .q = sc.q_pe_bind,
                .k = if (need_kv_proj) rope_dst else sc.rope_raw_bind,
                .v = sc.rope_raw_bind,
                .q_norm = null,
                .k_norm = null,
                .norm_dtype = .f16,
                .positions_3d = pos3d_bind,
                .kv_tiles = null,
                .num_tokens = m,
                .num_q_heads = n_heads,
                .num_kv_heads = 1,
                .head_dim = d_rope,
                .rotary_dim = d_rope,
                .start_pos = base_pos,
                .mrope = hybrid.MropeSection.text1d(d_rope),
                .yarn = cfg.yarn,
                .chunk_tokens = self.chunk_tokens,
                .kv_only = false,
                .write_to_tiles = false,
                .rms_eps = cfg.rms_norm_eps,
                .rope_theta = cfg.rope_theta,
            }, true);
        } else {
            try self.flushFrame(frame_opt);
            const pos_slice: ?[]const u32 = if (!is_wide) self.positions_host[0..m] else null;
            applyRopeHostF16(sc.q_pe_host, m, n_heads, d_rope, pos_slice, base_pos, cfg.rope_theta);
            if (need_kv_proj) {
                const rope_host: []f16 = if (!is_wide) blk: {
                    const raw = self.scratch_arena.bytes()[@intCast(mla.tree_rope_off)..][0 .. @as(usize, m) * d_rope * 2];
                    break :blk @alignCast(std.mem.bytesAsSlice(f16, raw));
                } else sc.rope_rot_host;
                applyRopeHostF16(rope_host, m, 1, d_rope, pos_slice, base_pos, cfg.rope_theta);
            }
        }
    }

    // 5. MLA + CSA2 (`Full` / `Reindex` / `Reuse`) + FP4 KV + SWA bounded replay.
    //    Non-wide path (`stepDecode`, `tree64` prefill, `verifyTree`) ALWAYS attends over
    //    committed `[0, base_pos)` + uncommitted `tree_latent_off`/`tree_rope_off` via
    //    `ancestor_masks`, deferring FP4 KV/SWA commit to end-of-pass (`commit_state_on_final`)
    //    or `commitTreeKv` so `R >= 2` loops and `stepDecode` vs `verifyTree` match bit-for-bit.
    _ = commit_kv;
    {
        const f = try self.ensureFrame(frame_opt);
        const kv_arena = &(self.mla_kv_arena.?);
        const sum_arena = &(self.csa2_summary_arena.?);
        const is_decoder_layer = cfg.isCausalEncDec() and (l >= cfg.num_encoder_layers);
        const enc_prefix: u32 = if (is_decoder_layer) self.ced_encoder_prefix_len else 0;
        const use_tree_path = (!is_wide and kv_len_override == null);
        const eff_kv_len: u32 = kv_len_override orelse (if (use_tree_path) base_pos else base_pos + m);
        const causal_start: ?u32 = if (is_wide and kv_len_override == null) base_pos else null;
        const owner_tree_lat: ?metal.BufferBinding = if (use_tree_path)
            .{ .buffer = self.scratch_buf, .offset = kv_owner_mla.tree_latent_off }
        else
            null;
        const owner_tree_rope: ?metal.BufferBinding = if (use_tree_path and d_rope > 0)
            .{ .buffer = self.scratch_buf, .offset = kv_owner_mla.tree_rope_off }
        else
            null;
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_nope + d_rope)));

        const disp = try self.hybrid_pipes.encodeMlaCsa2Layer(f, .{
            .mode = mla.mode,
            .shared_kv_owner = mla.shared_kv_owner,
            .loop_step = loop_step,
            .write_latent_in = if (is_wide and need_kv_proj) lat_dst else null,
            .write_rope_in = if (is_wide and need_kv_proj and d_rope > 0) rope_dst else null,
            .write_start_pos = base_pos,
            .write_num_tokens = if (is_wide and need_kv_proj) m else 0,
            .is_encoder_projection = false,
            .q_nope = sc.q_nope_bind,
            .q_pe = if (d_rope > 0) sc.q_pe_bind else null,
            .kv_arena = kv_arena,
            .kv_metal_buf = self.mla_kv_buf,
            .swa_ring = if (self.mla_swa_arena) |*sa| sa else null,
            .swa_metal_buf = if (self.mla_swa_arena != null) self.mla_kv_buf else null,
            .summary_arena = sum_arena,
            .summary_metal_buf = self.mla_kv_buf,
            .index_buf = idx_buf,
            .index_metal_buf = self.scratch_buf,
            .kv_tree_latent = owner_tree_lat,
            .kv_tree_rope = owner_tree_rope,
            .ancestor_masks = if (use_tree_path) self.ancestor_masks_bind else null,
            .out = sc.attn_latent_bind,
            .num_nodes = m,
            .num_q_heads = n_heads,
            .kv_len = eff_kv_len,
            .encoder_prefix_len = enc_prefix,
            .causal_q_start_pos = causal_start,
            .swa_window = cfg.swa_window,
            .block_tokens = cfg.csa2_block_tokens,
            .top_k_blocks = cfg.csa2_top_k_blocks,
            .scale = q_scale,
        }, true);
        self.m7_stats.csa2_kv_writes += disp.kv_writes;
        self.m7_stats.csa2_summary_updates += disp.summary_updates;
        self.m7_stats.csa2_index_dispatches += disp.index_dispatches;
        self.m7_stats.csa2_attn_dispatches += disp.attn_dispatches;

        // 6. Unabsorb per-head latent attention output via `W_UV` -> `[m, n_heads * v_head_dim]`.
        for (0..n_heads) |hd| {
            const hd_u32: u32 = @intCast(hd);
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.attn_latent_bind,
                .dst = sc.head_out_bind,
                .num_rows = m,
                .copy_cols = kv_rank,
                .src_stride = n_heads * kv_rank,
                .src_col_off = hd_u32 * kv_rank,
                .dst_stride = kv_rank,
            }, true);
            try encodeMatmul(self, f, mla.w_uv_heads[hd], sc.head_out_bind, sc.head_in_bind, m, is_wide, true);
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = sc.head_in_bind,
                .dst = attn_out_bind,
                .num_rows = m,
                .copy_cols = d_v,
                .src_stride = d_v,
                .dst_stride = v_total_dim,
                .dst_col_off = hd_u32 * d_v,
            }, true);
        }

        // 7. Output projection `o_proj` -> `proj_out_bind`.
        try encodeMatmul(self, f, mla.o_proj, attn_out_bind, proj_out_bind, m, is_wide, true);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .o_proj, attn_out_bind, proj_out_bind, m, mla.o_proj.k, mla.o_proj.n, true);
        }
    }
}

/// CED Phase 1 bridge: takes final causal-encoder hidden states (`x_bind` or `wp_x_bind`),
/// applies `enc_dec.norm`, updates the running `ced_encoder_summary_host` for `DSpark`,
/// projects `enc_dec.global_kv_a_proj -> enc_dec.global_kv_norm` + RoPE, and writes
/// FP4 latent KV + CSA2 hierarchical summaries into EVERY decoder `Full` layer.
pub fn projectCedEncoderToDecoderKv(
    self: *GraphModel,
    base_pos: u32,
    m: u32,
    is_wide: bool,
) GraphStepError!void {
    const bridge = self.ced_bridge orelse return;
    const cfg = self.config;
    const h: u32 = cfg.hidden_size;
    const kv_rank: u32 = cfg.kv_lora_rank;
    const d_rope: u32 = cfg.qk_rope_head_dim;
    const kv_a_dim: u32 = kv_rank + d_rope;
    const sc = if (is_wide) &self.wp_mla_scratch else &self.mla_scratch;
    const x_bind = if (is_wide) self.wp_x_bind else self.x_bind;
    const x_norm_bind = if (is_wide) self.wp_x_norm_bind else self.x_norm_bind;
    const x_norm_host = if (is_wide) self.wp_x_norm_host else self.x_norm_host;
    const pos3d_bind = if (is_wide) self.wp_pos3d_bind else self.pos3d_bind;

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();

    try self.attn_pipes.encodeRmsNorm(&frame, .{
        .x = x_bind,
        .w = bridge.norm.binding,
        .y = x_norm_bind,
        .num_rows = m,
        .hidden_dim = h,
        .eps = cfg.rms_norm_eps,
        .w_dtype = bridge.norm.dtype,
    }, false);
    if (is_wide) {
        try self.encodeLinearGemmWithTile(&frame, bridge.global_kv_a_proj, x_norm_bind, sc.kv_a_bind, m, true, true);
    } else {
        try self.encodeLinearBatched(&frame, bridge.global_kv_a_proj, x_norm_bind, sc.kv_a_bind, m, true);
    }
    try self.moe_pipes.encodeCopyStrided(&frame, .{
        .src = sc.kv_a_bind,
        .dst = sc.latent_raw_bind,
        .num_rows = m,
        .copy_cols = kv_rank,
        .src_stride = kv_a_dim,
        .src_col_off = 0,
        .dst_stride = kv_rank,
    }, true);
    if (d_rope > 0) {
        try self.moe_pipes.encodeCopyStrided(&frame, .{
            .src = sc.kv_a_bind,
            .dst = sc.rope_rot_bind,
            .num_rows = m,
            .copy_cols = d_rope,
            .src_stride = kv_a_dim,
            .src_col_off = kv_rank,
            .dst_stride = d_rope,
        }, false);
    }
    try self.attn_pipes.encodeRmsNorm(&frame, .{
        .x = sc.latent_raw_bind,
        .w = bridge.global_kv_norm.binding,
        .y = sc.latent_norm_bind,
        .num_rows = m,
        .hidden_dim = kv_rank,
        .eps = cfg.rms_norm_eps,
        .w_dtype = bridge.global_kv_norm.dtype,
    }, true);

    if (d_rope > 0 and (d_rope % 4) == 0 and d_rope <= hybrid.MAX_QSA_HEAD_DIM) {
        try self.hybrid_pipes.encodeQsaPrefillRope(&frame, .{
            .q = sc.q_pe_bind,
            .k = sc.rope_rot_bind,
            .v = sc.rope_raw_bind,
            .q_norm = null,
            .k_norm = null,
            .norm_dtype = .f16,
            .positions_3d = pos3d_bind,
            .kv_tiles = null,
            .num_tokens = m,
            .num_q_heads = 1,
            .num_kv_heads = 1,
            .head_dim = d_rope,
            .rotary_dim = d_rope,
            .start_pos = base_pos,
            .mrope = hybrid.MropeSection.text1d(d_rope),
            .yarn = cfg.yarn,
            .chunk_tokens = self.chunk_tokens,
            .kv_only = true,
            .write_to_tiles = false,
            .rms_eps = cfg.rms_norm_eps,
            .rope_theta = cfg.rope_theta,
        }, true);
    } else if (d_rope > 0) {
        const sig_r = try frame.commit();
        try self.compute.wait(sig_r, self.timeout_ms);
        applyRopeHostF16(sc.rope_rot_host, m, 1, d_rope, null, base_pos, cfg.rope_theta);
        frame = try self.compute.beginFrame(self.timeout_ms);
    }

    const kv_arena = &(self.mla_kv_arena.?);
    const sum_arena = &(self.csa2_summary_arena.?);
    const coarse_span = sum_arena.spec.block_tokens * sum_arena.spec.coarse_group_blocks;
    const new_prefix_len: u32 = base_pos + m;
    for (self.layers[cfg.num_encoder_layers..]) |layer| {
        switch (layer.attn) {
            .mla_csa2 => |mla| {
                if (mla.mode != .full) continue;
                try self.hybrid_pipes.encodeMlaFp4KvWrite(&frame, .{
                    .latent_in = sc.latent_norm_bind,
                    .rope_in = if (d_rope > 0) sc.rope_rot_bind else null,
                    .kv_arena = kv_arena,
                    .kv_metal_buf = self.mla_kv_buf,
                    .kv_slot = mla.shared_kv_owner,
                    .swa_ring = if (self.mla_swa_arena) |*sa| sa else null,
                    .swa_metal_buf = if (self.mla_swa_arena != null) self.mla_kv_buf else null,
                    .num_tokens = m,
                    .start_pos = base_pos,
                    .is_encoder_projection = true,
                }, true);
                try self.hybrid_pipes.encodeCsa2UpdateSummaries(&frame, .{
                    .kv_arena = kv_arena,
                    .kv_metal_buf = self.mla_kv_buf,
                    .summary_arena = sum_arena,
                    .summary_metal_buf = self.mla_kv_buf,
                    .kv_slot = mla.shared_kv_owner,
                    .kv_len = new_prefix_len,
                    .start_coarse_block = base_pos / coarse_span,
                }, true);
                self.m7_stats.csa2_kv_writes += 1;
                self.m7_stats.csa2_summary_updates += 1;
            },
            else => {},
        }
    }

    const sig = try frame.commit();
    try self.waitWithTimeoutDrain(sig);

    // Update chunk-invariant running mean `ced_encoder_summary_host` over `[0 .. new_prefix_len)`.
    if (self.ced_encoder_sum_host.len == h and self.ced_encoder_summary_host.len == h) {
        if (base_pos == 0) @memset(self.ced_encoder_sum_host, 0.0);
        for (0..m) |tok| {
            const row = x_norm_host[tok * h ..][0..h];
            for (0..h) |d| {
                self.ced_encoder_sum_host[d] += @as(f32, @floatCast(row[d]));
            }
        }
        const inv_len: f32 = 1.0 / @as(f32, @floatFromInt(new_prefix_len));
        for (0..h) |d| {
            self.ced_encoder_summary_host[d] = self.ced_encoder_sum_host[d] * inv_len;
        }
    }
}

/// CED Phase 1 final step: executes ONLY decoder layers `[N_enc .. N_enc + N_dec)` on
/// the final prompt token (`M = 1`) attending over `[0, ced_encoder_prefix_len)` without
/// duplicating position `last_pos` in the decoder KV cache, producing initial next-token logits.
pub fn runCedDecoderInitialStep(self: *GraphModel, last_token: u32, last_pos: u32) GraphStepError!u32 {
    const tok = [_]u32{last_token};
    const p = [_]u32{last_pos};
    const mask = [_]u64{1};
    const vr = try self.runForwardInternalEx(
        &tok,
        &p,
        &mask,
        last_pos,
        self.effective_max_loops,
        true,
        0,
        null,
        true,
        null,
        null,
        .ced_decoder_only,
        self.ced_encoder_prefix_len,
    );
    return vr.argmax_tokens[0];
}

/// M7 (`X2`/`X3`) Expert-Parallel MoE execution: runs GPU router + top-k schedule,
/// dispatches routed assignments through `ExpertParallelCoordinator` (non-blocking remote
/// RPC overlapped with local eval), adds optional GPU `shared_expert`, and fuses residual.
pub fn execClusterMoeFfn(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    layer: *GraphLayerWeights,
    layer_ws: *moe.MoeWorkspace,
    router_src: moe.RouterSource,
    x_norm_bind: metal.BufferBinding,
    x_norm_host: []const f16,
    proj_out_bind: metal.BufferBinding,
    proj_out_host: []f16,
    x_bind: metal.BufferBinding,
    m: u32,
    layer_top_k: u32,
    needs_proj_out: bool,
) GraphStepError!void {
    const coord = self.cluster_coordinator.?;
    const h: u32 = self.config.hidden_size;
    const logits_bind = layer_ws.routerLogitsBinding(self.scratch_buf);

    // 1. Run exact GPU router projection + top-k softmax selection.
    {
        const f = try self.ensureFrame(frame_opt);
        switch (router_src) {
            .weights => |w| try self.moe_pipes.encodeRouterProj(f, w.dtype, .{
                .x = x_norm_bind,
                .router_weights = w.binding,
                .logits = logits_bind,
                .m = m,
                .num_experts = self.config.num_experts,
                .hidden_size = h,
            }, true),
            .quant_weights => |qw| try self.moe_pipes.encodeRouterProjQuant(f, qw.bits, .{
                .x = x_norm_bind,
                .qweight = qw.qweight,
                .scale_bias = qw.scale_bias,
                .logits = logits_bind,
                .m = m,
                .num_experts = self.config.num_experts,
                .hidden_size = h,
            }, true),
            .quant_format => |qfr| {
                if (m == 1) {
                    try qfr.qf_pipes.encodeGemv(f, qfr.dtype, qfr.group_size, .{
                        .x = x_norm_bind,
                        .qweight = qfr.qweight,
                        .params = qfr.params,
                        .y = logits_bind,
                        .n = self.config.num_experts,
                        .k = h,
                        .tensor_scale_per_row = qfr.tensor_scale_per_row,
                    }, true);
                } else {
                    try qfr.qf_pipes.encodeGemvBatch(f, qfr.dtype, qfr.group_size, .{
                        .x = x_norm_bind,
                        .qweight = qfr.qweight,
                        .params = qfr.params,
                        .y = logits_bind,
                        .m = m,
                        .n = self.config.num_experts,
                        .k = h,
                        .tensor_scale_per_row = qfr.tensor_scale_per_row,
                    }, true);
                }
            },
            .logits => {},
        }
        const r_logits_dt: moe.LogitsDType = if (router_src == .quant_format) .f16 else .f32;
        try self.moe_pipes.encodeRouteTopK(f, r_logits_dt, .{
            .logits = logits_bind,
            .workspace = layer_ws,
            .workspace_buf = self.scratch_buf,
            .m = m,
            .num_experts = self.config.num_experts,
            .top_k = layer_top_k,
            .norm_topk_prob = self.config.norm_topk_prob,
        }, true);
    }
    try self.flushFrame(frame_opt);

    // 2. Pack routed `(token_idx, expert_id, weight)` into preallocated flat buffer (0 allocs).
    const top_k: usize = layer_top_k;
    const n_assign: usize = @as(usize, m) * top_k;
    for (0..m) |tok| {
        for (0..top_k) |k| {
            const idx = tok * top_k + k;
            self.cluster_assignments[idx] = .{
                .token_idx = @intCast(tok),
                .expert_id = @intCast(layer_ws.scratch_topk_experts[idx]),
                .weight = layer_ws.scratch_topk_weights[idx],
            };
        }
    }

    // 3. Overlapped remote RPC + local expert evaluation via `ExpertParallelCoordinator`.
    const total_elems: usize = @as(usize, m) * h;
    const dstats = try coord.dispatchLayerExperts(
        @intCast(l),
        @intCast(m),
        x_norm_host[0..total_elems],
        self.cluster_assignments[0..n_assign],
        self.cluster_accum_f32[0..total_elems],
    );
    self.m7_stats.cluster_dispatches += 1;
    self.m7_stats.cluster_local_assignments += dstats.local_assignments;
    self.m7_stats.cluster_remote_assignments += dstats.remote_assignments;
    self.m7_stats.cluster_bytes_transferred += dstats.bytes_transferred;
    self.m7_stats.cluster_remote_rpc_ns += dstats.remote_rpc_ns;

    for (0..total_elems) |i| {
        proj_out_host[i] = @floatCast(self.cluster_accum_f32[i]);
    }

    // 4. Optional unconditional GPU `shared_expert` accumulation + single-stream residual.
    if (layer.shared_expert != null or !needs_proj_out) {
        const f = try self.ensureFrame(frame_opt);
        if (layer.shared_expert != null) {
            const se_dtype = layer.shared_expert_dtype orelse layer.expert_weight_dtype;
            try self.moe_pipes.encodeSharedExpertAccum(f, se_dtype, .{
                .x = x_norm_bind,
                .router = router_src,
                .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                .expert_table = layer.expert_table,
                .workspace = layer_ws,
                .workspace_buf = self.scratch_buf,
                .residual = null,
                .out = proj_out_bind,
                .m = m,
                .num_experts = self.config.num_experts,
                .top_k = layer_top_k,
                .hidden_size = h,
                .intermediate_size = self.config.moe_intermediate_size,
                .norm_topk_prob = self.config.norm_topk_prob,
                .shared_expert = layer.shared_expert,
                .shared_weights_base = if (layer.shared_expert_buf) |sb| .{ .buffer = sb, .offset = 0 } else null,
                .shared_expert_dtype = layer.shared_expert_dtype,
                .shared_intermediate_size = self.config.shared_expert_intermediate_size,
                .shared_gate_weight = layer.shared_gate_weight,
                .shared_gate_dtype = layer.shared_gate_dtype,
                .swiglu_limit = self.config.layerExpertSwigluLimit(l),
                .shared_swiglu_limit = self.config.layerSharedSwigluLimit(l),
            }, false);
        }
        if (!needs_proj_out) {
            try self.moe_pipes.encodeResidualAdd(f, .{
                .x = x_bind,
                .delta = proj_out_bind,
                .count = m * h,
            }, layer.shared_expert != null);
        }
    }
}
