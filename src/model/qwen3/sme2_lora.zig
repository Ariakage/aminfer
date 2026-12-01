//! ARMv9.2 SME2 dense/MoE execution, pure-CPU draft tree batching,
//! L2-resident SME2 router prediction & calibration, `W19` multi-LoRA
//! single-request paths, and `.amf` `sme2_panel64` repacking for `Qwen3Model`.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const arena_mod = @import("../../mem/arena.zig");
const quant = @import("../../quant/spec.zig");
const amf = @import("../../format/amf.zig");
const dequant = @import("../../gpu/dequant.zig");
const quant_formats = @import("../../gpu/quant_formats.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const vmstat = @import("../../platform/vmstat.zig");
const tree_mod = @import("../../spec/tree.zig");
const sme = @import("../../cpu/sme.zig");
const lora = @import("../lora.zig");
const config_loader = @import("config_loader.zig");
const MAX_EXPERT_PRED_LAYERS = config_loader.MAX_EXPERT_PRED_LAYERS;
const LoadError = config_loader.LoadError;
const StepError = config_loader.StepError;
const VerifyTreeResult = config_loader.VerifyTreeResult;
const LinearBinding = config_loader.LinearBinding;
const NormBinding = config_loader.NormBinding;
const LayerWeights = config_loader.LayerWeights;
const LM_HEAD_MAX_TILES = config_loader.LM_HEAD_MAX_TILES;
const LmHeadTileState = config_loader.LmHeadTileState;
const SmeRuntime = config_loader.SmeRuntime;
const Qwen3Model = config_loader.Qwen3Model;
const gpu_ane_exec = @import("gpu_ane_exec.zig");

/// Evaluates one `sme2_panel64` SwiGLU expert (`gate_proj`, `up_proj`, `down_proj`)
/// on CPU SME2 with explicit `cache_hint` (`.non_temporal` emits `ldnt1*` to avoid
/// evicting hot L2 routers/activations during one-shot cold-expert digestion, `C12`/`C13`)
/// and fused `EpilogueOp.swiglu_gate_up` + optional `add_residual`. Zero heap allocations.
pub fn evalSwiGluExpertSme2(
    dispatcher: *sme.SmeDispatcher,
    dtype: sme.PanelDType,
    param_kind: sme.QuantParamKind,
    cache_hint: sme.CacheHint,
    gate_packed: []const u8,
    up_packed: []const u8,
    down_packed: []const u8,
    x_u16: []const u16,
    up_f32_scratch: []f32,
    inter_u16_scratch: []u16,
    out_f32: []f32,
    residual_f32: ?[]const f32,
    m: usize,
    hidden_size: usize,
    inter_size: usize,
) sme.Error!void {
    const inter_out_dt: sme.OutputDType = if (dtype.activationIsBf16()) .bf16 else .f16;
    try dispatcher.gemmF32(.{
        .dtype = dtype,
        .param_kind = param_kind,
        .cache_hint = cache_hint,
        .epilogue = .none,
    }, x_u16, up_packed, null, up_f32_scratch, m, inter_size, hidden_size);

    try dispatcher.gemm(.{
        .dtype = dtype,
        .param_kind = param_kind,
        .cache_hint = cache_hint,
        .epilogue = .swiglu_gate_up,
        .out_dtype = inter_out_dt,
    }, x_u16, gate_packed, up_f32_scratch[0 .. m * inter_size], std.mem.sliceAsBytes(inter_u16_scratch[0 .. m * inter_size]), m, inter_size, hidden_size);

    try dispatcher.gemmF32(.{
        .dtype = dtype,
        .param_kind = param_kind,
        .cache_hint = cache_hint,
        .epilogue = if (residual_f32 != null) .add_residual else .none,
    }, inter_u16_scratch[0 .. m * inter_size], down_packed, residual_f32, out_f32, m, hidden_size, inter_size);
}

/// Single-token forward pass with an active `W19` LoRA adapter (`active_adapters > 0`).
/// Strictly isolated from base `runStep` so `active_adapters == 0` executes zero extra
/// instructions inside the layer loop. Splits the Metal 4 frame only on layers/projections
/// targeted by the active adapter, applying `scale * (x @ A^T) @ B^T` zero-copy in shared RAM.
pub fn runStepWithLora(self: *Qwen3Model, token_id: u32, pos: u32, skip_lm_head: bool) StepError!u32 {
    const reg = self.lora_registry.?;
    const lora_slot = self.active_lora_slot;
    const cur_seq_len: u32 = pos + 1;
    const chunk_idx: usize = @intCast(pos / self.chunk_tokens);
    const h = self.config.hidden_size;

    const qkv_mask = lora.TargetProjection.q_proj.bit() |
        lora.TargetProjection.k_proj.bit() |
        lora.TargetProjection.v_proj.bit();
    const o_mask = lora.TargetProjection.o_proj.bit();
    const gate_up_mask = lora.TargetProjection.gate_proj.bit() | lora.TargetProjection.up_proj.bit();
    const down_mask = lora.TargetProjection.down_proj.bit();

    var frame_opt: ?metal.Compute.Frame = null;
    errdefer if (frame_opt) |*f| f.abort();

    {
        const f = try ensureOptionalFrame(self, &frame_opt);
        try self.encodeEmbedLookupUnified(f, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_id = token_id },
            .out = self.x_bind,
            .m = 1,
            .vocab_size = self.config.vocab_size,
            .hidden_size = h,
        }, null, null, false);
    }

    for (self.layers, 0..) |layer, l| {
        const qkv_has_lora = reg.slotTargetsLayerMask(lora_slot, l, qkv_mask);
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = layer.input_layernorm.binding,
                .y = self.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
            }, had);
            if (!qkv_has_lora) {
                try self.encodeQkvProj(f, layer.q_proj, layer.k_proj, layer.v_proj, self.x_norm_bind, self.q_bind, self.k_bind, self.v_bind, 1, .batched_gemv, true);
            } else {
                try self.encodeLinearGemv(f, layer.q_proj, self.x_norm_bind, self.q_bind, true);
                try self.encodeLinearGemv(f, layer.k_proj, self.x_norm_bind, self.k_bind, false);
                try self.encodeLinearGemv(f, layer.v_proj, self.x_norm_bind, self.v_bind, false);
            }
        }

        if (qkv_has_lora) {
            try flushOptionalFrame(self, &frame_opt);
            try reg.applySingleAdapterProjectionF16(lora_slot, l, .q_proj, self.x_norm_host, self.q_host, 1);
            try reg.applySingleAdapterProjectionF16(lora_slot, l, .k_proj, self.x_norm_host, self.k_host, 1);
            try reg.applySingleAdapterProjectionF16(lora_slot, l, .v_proj, self.x_norm_host, self.v_host, 1);
        }

        const o_has_lora = reg.slotTargetsLayerMask(lora_slot, l, o_mask);
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            const kv_pair = gpu_ane_exec.kvTileAt(self, l, chunk_idx);
            try self.attn_pipes.encodeQkNormRopeKvWrite(f, .{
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
            }, had);
            try gpu_ane_exec.encodeLayerGqaDecode(self, f, l, cur_seq_len, true);
            if (!o_has_lora) {
                try gpu_ane_exec.encodeProjResidualAndPostNorm(
                    self,
                    f,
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
            } else {
                try self.encodeLinearGemv(f, layer.o_proj, self.attn_out_bind, self.proj_out_bind, true);
            }
        }

        if (o_has_lora) {
            try flushOptionalFrame(self, &frame_opt);
            try reg.applySingleAdapterProjectionF16(lora_slot, l, .o_proj, self.attn_out_host, self.proj_out_host, 1);
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try gpu_ane_exec.encodeResidualThenRmsNorm(self, f, self.x_bind, self.proj_out_bind, layer.post_attention_layernorm, self.x_norm_bind, 1, had);
        }

        switch (self.config.arch) {
            .qwen3_moe => {
                const f = try ensureOptionalFrame(self, &frame_opt);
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
                    .hidden_size = h,
                    .intermediate_size = self.config.moe_intermediate_size,
                    .norm_topk_prob = self.config.norm_topk_prob,
                };
                try self.encodeMoELayerDispatch(f, layer, moe_args, true);
            },
            .qwen3_dense => {
                const gu_has_lora = reg.slotTargetsLayerMask(lora_slot, l, gate_up_mask);
                const dn_has_lora = reg.slotTargetsLayerMask(lora_slot, l, down_mask);
                if (!gu_has_lora) {
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    try gpu_ane_exec.encodeDenseGateUpAct(
                        self,
                        f,
                        layer,
                        self.x_norm_bind,
                        self.dense_gate_bind,
                        self.dense_up_bind,
                        self.dense_act_bind,
                        1,
                        .batched_gemv,
                        true,
                    );
                } else {
                    {
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try self.encodeLinearGemv(f, layer.dense_gate, self.x_norm_bind, self.dense_gate_bind, true);
                        try self.encodeLinearGemv(f, layer.dense_up, self.x_norm_bind, self.dense_up_bind, false);
                    }
                    try flushOptionalFrame(self, &frame_opt);
                    try reg.applySingleAdapterProjectionF16(lora_slot, l, .gate_proj, self.x_norm_host, self.dense_gate_host, 1);
                    try reg.applySingleAdapterProjectionF16(lora_slot, l, .up_proj, self.x_norm_host, self.dense_up_host, 1);
                    {
                        const had = (frame_opt != null);
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try self.moe_pipes.encodeSiluMul(f, .{
                            .gate = self.dense_gate_bind,
                            .up = self.dense_up_bind,
                            .out = self.dense_act_bind,
                            .count = self.config.intermediate_size,
                        }, had);
                    }
                }
                if (!dn_has_lora) {
                    const had = (frame_opt != null);
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    try gpu_ane_exec.encodeDownResidual(self, f, layer.dense_down, self.dense_act_bind, self.x_bind, self.proj_out_bind, 1, .batched_gemv, had);
                } else {
                    {
                        const had = (frame_opt != null);
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try self.encodeLinearGemv(f, layer.dense_down, self.dense_act_bind, self.proj_out_bind, had);
                    }
                    try flushOptionalFrame(self, &frame_opt);
                    try reg.applySingleAdapterProjectionF16(lora_slot, l, .down_proj, self.dense_act_host, self.proj_out_host, 1);
                    {
                        const had = (frame_opt != null);
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try self.moe_pipes.encodeResidualAdd(f, .{
                            .x = self.x_bind,
                            .delta = self.proj_out_bind,
                            .count = h,
                        }, had);
                    }
                }
            },
        }

        {
            const f = try ensureOptionalFrame(self, &frame_opt);
            try gpu_ane_exec.encodeAuxTapIfMatched(self, f, l, 1);
        }
    }

    if (!skip_lm_head) {
        const had = (frame_opt != null);
        const f = try ensureOptionalFrame(self, &frame_opt);
        try self.attn_pipes.encodeRmsNorm(f, .{
            .x = self.x_bind,
            .w = self.final_norm.binding,
            .y = self.x_norm_bind,
            .num_rows = 1,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = self.final_norm.dtype,
        }, had);
        try self.encodeLinearGemv(f, self.lm_head, self.x_norm_bind, self.logits_bind, true);
        try self.moe_pipes.encodeArgmax(f, .{
            .logits = self.logits_bind,
            .out_token_id = self.out_token_id_bind,
            .vocab_size = self.config.vocab_size,
        }, true);
    }

    try flushOptionalFrame(self, &frame_opt);
    self.seq_len = cur_seq_len;
    if (!skip_lm_head) self.last_logits_row = 0;
    return if (skip_lm_head) 0 else self.out_token_id_host.*;
}

/// Wide GPU prefill path when a `W19` LoRA adapter is active (`active_adapters > 0`).
/// Strictly bypassed outside the layer loop when no adapter is active.
pub fn prefillWideChunkWithLora(
    self: *Qwen3Model,
    tokens: []const u32,
    start_pos: u32,
    is_final_chunk: bool,
    compute_logits: bool,
    preserve_all_top_hidden: bool,
) StepError!u32 {
    const reg = self.lora_registry.?;
    const lora_slot = self.active_lora_slot;
    const m: u32 = @intCast(tokens.len);
    const m_usize: usize = tokens.len;
    @memcpy(self.wp_token_ids_host[0..m], tokens);
    const h = self.config.hidden_size;
    const qkv_mask = lora.TargetProjection.q_proj.bit() |
        lora.TargetProjection.k_proj.bit() |
        lora.TargetProjection.v_proj.bit();
    const o_mask = lora.TargetProjection.o_proj.bit();
    const gate_up_mask = lora.TargetProjection.gate_proj.bit() | lora.TargetProjection.up_proj.bit();
    const down_mask = lora.TargetProjection.down_proj.bit();

    const has_retired = (self.retired_kv_pool != null and self.num_retired_chunks > 0);
    const rpool_bind: ?metal.BufferBinding = if (has_retired) self.retired_kv_pool.?.binding(self.scratch_buf) else null;
    const ret_plane_stride: u32 = if (has_retired) self.retired_kv_pool.?.plane_stride_bytes else 0;
    const ret_chunk_stride: u32 = if (has_retired) self.retired_kv_pool.?.chunk_stride_bytes else 0;
    const kv_len_after: u32 = start_pos + m;

    var frame_opt: ?metal.Compute.Frame = null;
    errdefer if (frame_opt) |*f| f.abort();

    {
        const f = try ensureOptionalFrame(self, &frame_opt);
        try self.encodeEmbedLookupUnified(f, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_ids = self.wp_token_ids_bind },
            .out = self.wp_x_bind,
            .m = m,
            .vocab_size = self.config.vocab_size,
            .hidden_size = h,
        }, self.wp_token_ids_host, self.wp_x_host, false);
    }

    for (self.layers, 0..) |layer, l| {
        const qkv_has_lora = reg.slotTargetsLayerMask(lora_slot, l, qkv_mask);
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.wp_x_bind,
                .w = layer.input_layernorm.binding,
                .y = self.wp_x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
            }, had);
            if (!qkv_has_lora) {
                try self.encodeQkvProj(f, layer.q_proj, layer.k_proj, layer.v_proj, self.wp_x_norm_bind, self.wp_q_bind, self.wp_k_bind, self.wp_v_bind, m, .gemm_wide, true);
            } else {
                try self.encodeLinearGemmWithTile(f, layer.q_proj, self.wp_x_norm_bind, self.wp_q_bind, m, true, true);
                try self.encodeLinearGemmWithTile(f, layer.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, false);
                try self.encodeLinearGemmWithTile(f, layer.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
            }
        }
        if (qkv_has_lora) {
            try flushOptionalFrame(self, &frame_opt);
            try reg.applySingleAdapterProjectionF16(lora_slot, l, .q_proj, self.wp_x_norm_host, self.wp_q_host, m_usize);
            try reg.applySingleAdapterProjectionF16(lora_slot, l, .k_proj, self.wp_x_norm_host, self.wp_k_host, m_usize);
            try reg.applySingleAdapterProjectionF16(lora_slot, l, .v_proj, self.wp_x_norm_host, self.wp_v_host, m_usize);
        }
        const o_has_lora = reg.slotTargetsLayerMask(lora_slot, l, o_mask);
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.attn_pipes.encodePrefillQkNormRopeKvWrite(f, .{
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
            }, had);
            try self.attn_pipes.encodeGqaCausalPrefillFlashAttn(f, .{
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
            if (!o_has_lora) {
                try gpu_ane_exec.encodeProjResidualAndPostNorm(
                    self,
                    f,
                    layer.o_proj,
                    layer.post_attention_layernorm,
                    self.wp_attn_out_bind,
                    self.wp_x_bind,
                    self.wp_proj_out_bind,
                    self.wp_x_norm_bind,
                    m,
                    .gemm_wide,
                    true,
                );
            } else {
                try self.encodeLinearGemmWithTile(f, layer.o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, m, true, true);
            }
        }
        if (o_has_lora) {
            try flushOptionalFrame(self, &frame_opt);
            try reg.applySingleAdapterProjectionF16(lora_slot, l, .o_proj, self.wp_attn_out_host, self.wp_proj_out_host, m_usize);
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try gpu_ane_exec.encodeResidualThenRmsNorm(self, f, self.wp_x_bind, self.wp_proj_out_bind, layer.post_attention_layernorm, self.wp_x_norm_bind, m, had);
        }
        switch (self.config.arch) {
            .qwen3_moe => {
                const f = try ensureOptionalFrame(self, &frame_opt);
                const ws_ptr = &(self.wp_moe_ws.?);
                const moe_args: moe.MoELayerArgs = .{
                    .x = self.wp_x_norm_bind,
                    .router = layer.router,
                    .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                    .expert_table = layer.expert_table,
                    .workspace = ws_ptr,
                    .workspace_buf = self.scratch_buf,
                    .residual = self.wp_x_bind,
                    .out = self.wp_x_bind,
                    .m = m,
                    .num_experts = self.config.num_experts,
                    .top_k = self.config.num_experts_per_tok,
                    .hidden_size = h,
                    .intermediate_size = self.config.moe_intermediate_size,
                    .norm_topk_prob = self.config.norm_topk_prob,
                };
                try self.encodeMoELayerDispatch(f, layer, moe_args, true);
            },
            .qwen3_dense => {
                const gu_has_lora = reg.slotTargetsLayerMask(lora_slot, l, gate_up_mask);
                const dn_has_lora = reg.slotTargetsLayerMask(lora_slot, l, down_mask);
                if (!gu_has_lora) {
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    try gpu_ane_exec.encodeDenseGateUpAct(
                        self,
                        f,
                        layer,
                        self.wp_x_norm_bind,
                        self.wp_dense_gate_bind,
                        self.wp_dense_up_bind,
                        self.wp_dense_act_bind,
                        m,
                        .gemm_wide,
                        true,
                    );
                } else {
                    {
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try self.encodeLinearGemmWithTile(f, layer.dense_gate, self.wp_x_norm_bind, self.wp_dense_gate_bind, m, true, true);
                        try self.encodeLinearGemmWithTile(f, layer.dense_up, self.wp_x_norm_bind, self.wp_dense_up_bind, m, true, false);
                    }
                    try flushOptionalFrame(self, &frame_opt);
                    try reg.applySingleAdapterProjectionF16(lora_slot, l, .gate_proj, self.wp_x_norm_host, self.wp_dense_gate_host, m_usize);
                    try reg.applySingleAdapterProjectionF16(lora_slot, l, .up_proj, self.wp_x_norm_host, self.wp_dense_up_host, m_usize);
                    {
                        const had = (frame_opt != null);
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try self.moe_pipes.encodeSiluMul(f, .{
                            .gate = self.wp_dense_gate_bind,
                            .up = self.wp_dense_up_bind,
                            .out = self.wp_dense_act_bind,
                            .count = m * self.config.intermediate_size,
                        }, had);
                    }
                }
                if (!dn_has_lora) {
                    const had = (frame_opt != null);
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    try gpu_ane_exec.encodeDownResidual(self, f, layer.dense_down, self.wp_dense_act_bind, self.wp_x_bind, self.wp_proj_out_bind, m, .gemm_wide, had);
                } else {
                    {
                        const had = (frame_opt != null);
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try self.encodeLinearGemmWithTile(f, layer.dense_down, self.wp_dense_act_bind, self.wp_proj_out_bind, m, true, had);
                    }
                    try flushOptionalFrame(self, &frame_opt);
                    try reg.applySingleAdapterProjectionF16(lora_slot, l, .down_proj, self.wp_dense_act_host, self.wp_proj_out_host, m_usize);
                    {
                        const had = (frame_opt != null);
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try self.moe_pipes.encodeResidualAdd(f, .{
                            .x = self.wp_x_bind,
                            .delta = self.wp_proj_out_bind,
                            .count = m * h,
                        }, had);
                    }
                }
            },
        }
    }

    if (self.enable_feature_taps and preserve_all_top_hidden) {
        const had = (frame_opt != null);
        const f = try ensureOptionalFrame(self, &frame_opt);
        try self.moe_pipes.encodeCopyStrided(f, .{
            .src = self.wp_x_bind,
            .dst = self.accepted_top_bind,
            .num_rows = m,
            .copy_cols = h,
            .src_stride = h,
            .dst_stride = h,
        }, had);
    }

    var logits_rows_computed: u32 = 0;
    if (compute_logits and (is_final_chunk or self.compute_all_logits)) {
        const had = (frame_opt != null);
        const f = try ensureOptionalFrame(self, &frame_opt);
        const last_x_bind: metal.BufferBinding = .{
            .buffer = self.scratch_buf,
            .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
        };
        try self.attn_pipes.encodeRmsNorm(f, .{
            .x = last_x_bind,
            .w = self.final_norm.binding,
            .y = self.wp_x_norm_bind,
            .num_rows = 1,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = self.final_norm.dtype,
        }, had);
        try self.encodeLinearGemv(f, self.lm_head, self.wp_x_norm_bind, self.logits_bind, true);
        try self.moe_pipes.encodeArgmaxRows(f, .{
            .logits = self.logits_bind,
            .out_token_ids = self.out_token_id_bind,
            .num_rows = 1,
            .vocab_size = self.config.vocab_size,
            .logits_dtype = .f16,
        }, true);
        logits_rows_computed = 1;
    }

    try flushOptionalFrame(self, &frame_opt);
    if (kv_len_after > self.seq_len) self.seq_len = kv_len_after;
    try config_loader.retireExcessCompletedChunks(self);
    if (logits_rows_computed > 0) {
        self.last_logits_row = 0;
        return self.out_token_ids_host[0];
    }
    return 0;
}

// -----------------------------------------------------------------------
// C21: Final-RMSNorm Hidden-State Tap, Embeddings & Cross-Encoder Rerank
// -----------------------------------------------------------------------

fn runPredictMoEExpertsFrame(
    self: *Qwen3Model,
    frame: *metal.Compute.Frame,
    hidden_bind: metal.BufferBinding,
    num_nodes: u32,
    sampled: u32,
    initial_barrier: bool,
) StepError!void {
    const n_layers = self.config.num_hidden_layers;
    const h = self.config.hidden_size;
    const top_k = self.config.num_experts_per_tok;
    const base_ws = self.moe_ws.?;

    for (0..sampled) |s| {
        const l_idx: usize = if (sampled == n_layers)
            s
        else
            (@as(usize, s) * (n_layers - 1)) / (sampled - 1);
        const layer = self.layers[l_idx];

        try self.attn_pipes.encodeRmsNorm(frame, .{
            .x = hidden_bind,
            .w = layer.post_attention_layernorm.binding,
            .y = self.x_norm_bind,
            .num_rows = num_nodes,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = layer.post_attention_layernorm.dtype,
        }, initial_barrier or s > 0);

        var ws = base_ws;
        ws.scratch_topk_experts_off = self.pred_topk_base_off + @as(u64, s) * self.pred_topk_layer_stride;
        const logits_bind = ws.routerLogitsBinding(self.scratch_buf);
        switch (layer.router) {
            .weights => |w| try self.moe_pipes.encodeRouterProj(frame, w.dtype, .{
                .x = self.x_norm_bind,
                .router_weights = w.binding,
                .logits = logits_bind,
                .m = num_nodes,
                .num_experts = self.config.num_experts,
                .hidden_size = h,
            }, true),
            .quant_weights => |q| try self.moe_pipes.encodeRouterProjQuant(frame, q.bits, .{
                .x = self.x_norm_bind,
                .qweight = q.qweight,
                .scale_bias = q.scale_bias,
                .logits = logits_bind,
                .m = num_nodes,
                .num_experts = self.config.num_experts,
                .hidden_size = h,
            }, true),
            .quant_format => |qfr| {
                if (num_nodes == 1) {
                    try qfr.qf_pipes.encodeGemv(frame, qfr.dtype, qfr.group_size, .{
                        .x = self.x_norm_bind,
                        .qweight = qfr.qweight,
                        .params = qfr.params,
                        .y = logits_bind,
                        .n = self.config.num_experts,
                        .k = h,
                        .tensor_scale_per_row = qfr.tensor_scale_per_row,
                    }, true);
                } else {
                    try qfr.qf_pipes.encodeGemvBatch(frame, qfr.dtype, qfr.group_size, .{
                        .x = self.x_norm_bind,
                        .qweight = qfr.qweight,
                        .params = qfr.params,
                        .y = logits_bind,
                        .m = num_nodes,
                        .n = self.config.num_experts,
                        .k = h,
                        .tensor_scale_per_row = qfr.tensor_scale_per_row,
                    }, true);
                }
            },
            .logits => return error.InvalidArgument,
        }
        const pred_logits_dt: moe.LogitsDType = if (layer.router == .quant_format) .f16 else .f32;
        try self.moe_pipes.encodeRouteTopK(frame, pred_logits_dt, .{
            .logits = logits_bind,
            .workspace = &ws,
            .workspace_buf = self.scratch_buf,
            .m = num_nodes,
            .num_experts = self.config.num_experts,
            .top_k = top_k,
            .norm_topk_prob = self.config.norm_topk_prob,
        }, true);
    }
}

fn unpackPredictedBitsets(
    self: *const Qwen3Model,
    num_nodes: u32,
    sampled: u32,
    out_bitsets: []tree_mod.ExpertBitset,
) void {
    const top_k = self.config.num_experts_per_tok;
    const stride_u32: usize = @intCast(self.pred_topk_layer_stride / @sizeOf(u32));
    for (0..num_nodes) |v| {
        for (0..sampled) |s| {
            var bs = tree_mod.ExpertBitset.empty();
            const row_base = s * stride_u32 + v * @as(usize, top_k);
            for (0..top_k) |k_idx| {
                const eid = self.pred_topk_host[row_base + k_idx];
                if (eid < tree_mod.ExpertBitset.MAX_EXPERTS) {
                    bs.set(eid);
                }
            }
            out_bitsets[v * sampled + s] = bs;
        }
    }
}

/// Predicts per-node MoE expert bitsets across up to `MAX_EXPERT_PRED_LAYERS`
/// evenly spaced target layers by applying the target model's own
/// `post_attention_layernorm` + router gate to `hidden_bind [num_nodes, H]`
/// inside a single tiny Metal 4 frame (D7 / ADR-0009).
///
/// Writes `out_bitsets[v * sampled_layers + s]` and returns `sampled_layers`
/// (`0` for dense models). Zero dynamic heap allocation.
pub fn predictMoEExperts(
    self: *Qwen3Model,
    hidden_bind: metal.BufferBinding,
    num_nodes: u32,
    out_bitsets: []tree_mod.ExpertBitset,
) StepError!u32 {
    if (self.config.arch != .qwen3_moe or num_nodes == 0) return 0;
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (num_nodes > self.max_tree_nodes) return error.TreeTooLarge;

    const sampled: u32 = @min(self.config.num_hidden_layers, MAX_EXPERT_PRED_LAYERS);
    if (out_bitsets.len < @as(usize, num_nodes) * sampled) return error.InvalidArgument;

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();
    try runPredictMoEExpertsFrame(self, &frame, hidden_bind, num_nodes, sampled, false);
    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);

    unpackPredictedBitsets(self, num_nodes, sampled, out_bitsets);
    return sampled;
}

/// Embedding-based expert prediction for tree token IDs across up to
/// `MAX_EXPERT_PRED_LAYERS` evenly spaced target layers (`D7`, `C13`).
/// Dispatches to the L2-resident ARMv9 SME2 router bank (zero Metal 4
/// command-buffer round-trip) when calibrated/enabled, otherwise runs in a
/// single Metal 4 GPU frame. Zero dynamic heap allocation.
pub fn predictMoEExpertsForTokens(
    self: *Qwen3Model,
    token_ids: []const u32,
    out_bitsets: []tree_mod.ExpertBitset,
) StepError!u32 {
    if (self.sme_rt) |srt| {
        if (srt.router_pred_backend != .gpu) {
            return self.predictMoEExpertsForTokensSme2(token_ids, out_bitsets);
        }
    }
    return self.predictMoEExpertsForTokensGpu(token_ids, out_bitsets);
}

/// Explicit GPU Metal 4 path for `predictMoEExpertsForTokens` (baseline & M1–M3 fallback).
pub fn predictMoEExpertsForTokensGpu(
    self: *Qwen3Model,
    token_ids: []const u32,
    out_bitsets: []tree_mod.ExpertBitset,
) StepError!u32 {
    if (self.config.arch != .qwen3_moe or token_ids.len == 0) return 0;
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (token_ids.len > self.max_tree_nodes) return error.TreeTooLarge;
    const m: u32 = @intCast(token_ids.len);
    const sampled: u32 = @min(self.config.num_hidden_layers, MAX_EXPERT_PRED_LAYERS);
    if (out_bitsets.len < @as(usize, m) * sampled) return error.InvalidArgument;
    for (token_ids) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }
    @memcpy(self.tree_token_ids_host[0..m], token_ids);

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();
    try self.encodeEmbedLookupUnified(&frame, .{
        .weight = self.embed.weight,
        .scale_bias = self.embed.scale_bias,
        .tokens = .{ .token_ids = self.tree_token_ids_bind },
        .out = self.x_bind,
        .m = m,
        .vocab_size = self.config.vocab_size,
        .hidden_size = self.config.hidden_size,
    }, self.tree_token_ids_host, self.x_host, false);
    try runPredictMoEExpertsFrame(self, &frame, self.x_bind, m, sampled, true);
    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);

    unpackPredictedBitsets(self, m, sampled, out_bitsets);
    return sampled;
}

fn lookupEmbeddingsCpuF32(self: *const Qwen3Model, token_ids: []const u32, out_f32: []f32) StepError!void {
    const h: usize = self.config.hidden_size;
    const emb_amf = self.embed.effectiveAmfDType();
    if (dequant.usesQuantFormats(emb_amf, self.embed.group_size)) {
        const qf_dt = quant_formats.DType.fromAmf(emb_amf) orelse return error.InvalidArgument;
        const p_bytes: []const u8 = self.embed.scale_bias_host orelse &.{};
        for (token_ids, 0..) |tid, r| {
            quant_formats.dequantRowCpuRef(
                qf_dt,
                self.embed.group_size,
                self.embed.weight_host,
                p_bytes,
                tid,
                self.embed.n,
                h,
                out_f32[r * h .. (r + 1) * h],
            ) catch return error.InvalidArgument;
        }
        return;
    }
    const shard_bytes = self.shards[self.embed_shard_idx].arena.bytes();
    const w_off: usize = @intCast(self.embed.weight.offset);

    switch (self.embed.dtype) {
        .f16 => {
            for (token_ids, 0..) |tid, r| {
                const row_off = w_off + @as(usize, tid) * h * @sizeOf(f16);
                const src: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, shard_bytes[row_off .. row_off + h * 2]));
                const dst = out_f32[r * h .. (r + 1) * h];
                for (0..h) |c| dst[c] = @floatCast(src[c]);
            }
        },
        .bf16 => {
            for (token_ids, 0..) |tid, r| {
                const row_off = w_off + @as(usize, tid) * h * @sizeOf(u16);
                const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, shard_bytes[row_off .. row_off + h * 2]));
                const dst = out_f32[r * h .. (r + 1) * h];
                for (0..h) |c| dst[c] = quant.bf16ToF32(src[c]);
            }
        },
        .q4_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q4, .group_size = 64 });
            const groups = h / 64;
            const row_bytes = groups * Ops.groupWeightBytes();
            const sb_off: usize = @intCast(self.embed.scale_bias.?.offset);
            for (token_ids, 0..) |tid, r| {
                const row_w = w_off + @as(usize, tid) * row_bytes;
                const row_sb = sb_off + @as(usize, tid) * groups * @sizeOf(quant.ScaleBias);
                const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                    quant.ScaleBias,
                    shard_bytes[row_sb .. row_sb + groups * @sizeOf(quant.ScaleBias)],
                ));
                const dst = out_f32[r * h .. (r + 1) * h];
                for (0..groups) |g| {
                    const goff = row_w + g * Ops.groupWeightBytes();
                    Ops.dequantizeGroup(shard_bytes[goff..][0..Ops.groupWeightBytes()], sbs[g], dst[g * 64 ..][0..64]);
                }
            }
        },
        .q3_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q3, .group_size = 64 });
            const groups = h / 64;
            const row_bytes = groups * Ops.groupWeightBytes();
            const sb_off: usize = @intCast(self.embed.scale_bias.?.offset);
            for (token_ids, 0..) |tid, r| {
                const row_w = w_off + @as(usize, tid) * row_bytes;
                const row_sb = sb_off + @as(usize, tid) * groups * @sizeOf(quant.ScaleBias);
                const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                    quant.ScaleBias,
                    shard_bytes[row_sb .. row_sb + groups * @sizeOf(quant.ScaleBias)],
                ));
                const dst = out_f32[r * h .. (r + 1) * h];
                for (0..groups) |g| {
                    const goff = row_w + g * Ops.groupWeightBytes();
                    Ops.dequantizeGroup(shard_bytes[goff..][0..Ops.groupWeightBytes()], sbs[g], dst[g * 64 ..][0..64]);
                }
            }
        },
        .q2_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q2, .group_size = 64 });
            const groups = h / 64;
            const row_bytes = groups * Ops.groupWeightBytes();
            const sb_off: usize = @intCast(self.embed.scale_bias.?.offset);
            for (token_ids, 0..) |tid, r| {
                const row_w = w_off + @as(usize, tid) * row_bytes;
                const row_sb = sb_off + @as(usize, tid) * groups * @sizeOf(quant.ScaleBias);
                const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                    quant.ScaleBias,
                    shard_bytes[row_sb .. row_sb + groups * @sizeOf(quant.ScaleBias)],
                ));
                const dst = out_f32[r * h .. (r + 1) * h];
                for (0..groups) |g| {
                    const goff = row_w + g * Ops.groupWeightBytes();
                    Ops.dequantizeGroup(shard_bytes[goff..][0..Ops.groupWeightBytes()], sbs[g], dst[g * 64 ..][0..64]);
                }
            }
        },
    }
}

fn selectTopKBitset(logits: []const f32, top_k: u32) tree_mod.ExpertBitset {
    var best_idx: [moe.MAX_TOP_K]u32 = @splat(0);
    var best_val: [moe.MAX_TOP_K]f32 = @splat(-std.math.inf(f32));
    const k: usize = @intCast(@min(top_k, moe.MAX_TOP_K));
    for (logits, 0..) |v, ei| {
        if (v > best_val[k - 1]) {
            var pos: usize = k - 1;
            while (pos > 0 and v > best_val[pos - 1]) : (pos -= 1) {
                best_val[pos] = best_val[pos - 1];
                best_idx[pos] = best_idx[pos - 1];
            }
            best_val[pos] = v;
            best_idx[pos] = @intCast(ei);
        }
    }
    var bs = tree_mod.ExpertBitset.empty();
    for (0..k) |j| {
        if (best_idx[j] < tree_mod.ExpertBitset.MAX_EXPERTS) {
            bs.set(best_idx[j]);
        }
    }
    return bs;
}

/// L2-resident ARMv9 SME2 path for `predictMoEExpertsForTokens` (`C13`):
/// reads token embeddings directly from unified wired RAM, normalizes in registers,
/// and executes the sampled layers' router gates on P-core SME2 with ZERO Metal 4
/// command-buffer round-trip and ZERO dynamic heap allocation.
pub fn predictMoEExpertsForTokensSme2(
    self: *Qwen3Model,
    token_ids: []const u32,
    out_bitsets: []tree_mod.ExpertBitset,
) StepError!u32 {
    if (self.config.arch != .qwen3_moe or token_ids.len == 0) return 0;
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (token_ids.len > self.max_tree_nodes) return error.TreeTooLarge;
    const srt = self.sme_rt orelse return self.predictMoEExpertsForTokensGpu(token_ids, out_bitsets);
    const m: usize = token_ids.len;
    const sampled: u32 = @min(self.config.num_hidden_layers, MAX_EXPERT_PRED_LAYERS);
    if (out_bitsets.len < m * sampled) return error.InvalidArgument;
    for (token_ids) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }

    const h: usize = self.config.hidden_size;
    const n_exp: usize = self.config.num_experts;
    const top_k: u32 = self.config.num_experts_per_tok;
    const n_layers: usize = self.layers.len;

    const x_f32 = srt.x_f32_scratch[0 .. m * h];
    try lookupEmbeddingsCpuF32(self, token_ids, x_f32);

    var inv_rms_buf: [attention.MAX_TREE_NODES]f32 = undefined;
    const inv_h: f32 = 1.0 / @as(f32, @floatFromInt(h));
    for (0..m) |r| {
        const row = x_f32[r * h .. (r + 1) * h];
        var sum_sq: f32 = 0.0;
        for (row) |v| sum_sq += v * v;
        inv_rms_buf[r] = 1.0 / @sqrt(sum_sq * inv_h + self.config.rms_norm_eps);
    }

    if (!srt.router_bank_single_owner and srt.router_bank_packed.len > 0) {
        // Single stacked `[sampled * num_experts, H]` f16/bf16 `sme2_panel64` GEMM across
        // all sampled layers (post_attention_layernorm folded into weights).
        const x_act = srt.x_act_u16_scratch[0 .. m * h];
        const act_fdt: quant.FloatDType = if (srt.router_bank_dtype.activationIsBf16()) .bf16 else .f16;
        for (0..m) |r| {
            const row = x_f32[r * h .. (r + 1) * h];
            const dst = x_act[r * h .. (r + 1) * h];
            const scale = inv_rms_buf[r];
            for (0..h) |c| dst[c] = quant.f32ToFloatBits(act_fdt, row[c] * scale);
        }
        const total_n: usize = @as(usize, sampled) * n_exp;
        const logits_out = srt.router_logits_f32[0 .. m * total_n];
        try srt.dispatcher.gemmF32(.{
            .dtype = srt.router_bank_dtype,
            .param_kind = .affine_scale_bias,
            .cache_hint = .temporal,
        }, x_act, srt.router_bank_packed, null, logits_out, m, total_n, h);

        for (0..m) |r| {
            for (0..sampled) |s| {
                const row_logits = logits_out[(r * sampled + s) * n_exp ..][0..n_exp];
                out_bitsets[r * sampled + s] = selectTopKBitset(row_logits, top_k);
            }
        }
        return sampled;
    }

    // Single-owner `sme2_panel64` router path: read each sampled layer's `.amf` router
    // blob directly from `WiredArena` with ZERO duplicate RAM copies!
    const logits_out = srt.router_logits_f32[0 .. m * n_exp];
    const x_act = srt.x_act_u16_scratch[0 .. m * h];
    for (0..sampled) |s| {
        const l_idx: usize = if (sampled == n_layers) s else (s * (n_layers - 1)) / (sampled - 1);
        const layer = self.layers[l_idx];
        const pdt = layer.router_panel_dtype orelse return error.InvalidDType;
        const packed_w = layer.router_sme_packed orelse return error.InvalidArgument;
        const act_fdt: quant.FloatDType = if (pdt.activationIsBf16()) .bf16 else .f16;

        const shard_bytes = self.shards[layer.shard_idx].arena.bytes();
        const ln_off: usize = @intCast(layer.post_attention_layernorm.binding.offset);
        const ln_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, shard_bytes[ln_off .. ln_off + h * 2]));

        for (0..m) |r| {
            const row = x_f32[r * h .. (r + 1) * h];
            const dst = x_act[r * h .. (r + 1) * h];
            const scale = inv_rms_buf[r];
            for (0..h) |c| {
                const w_ln = quant.floatBitsToF32(layer.post_attention_layernorm.dtype, ln_u16[c]);
                dst[c] = quant.f32ToFloatBits(act_fdt, row[c] * scale * w_ln);
            }
        }

        try srt.dispatcher.gemmF32(.{
            .dtype = pdt,
            .param_kind = amfParamKindToSme(layer.router_param_kind),
            .cache_hint = .temporal,
        }, x_act, packed_w, null, logits_out, m, n_exp, h);

        for (0..m) |r| {
            out_bitsets[r * sampled + s] = selectTopKBitset(logits_out[r * n_exp ..][0..n_exp], top_k);
        }
    }
    return sampled;
}

// -----------------------------------------------------------------------
// M4.5 Single-Owner Heterogeneous CPU SME2 + Metal GPU Execution (W15, C12-C13)
// -----------------------------------------------------------------------

fn runLinearSme2(
    self: *Qwen3Model,
    lin: LinearBinding,
    x_f16: []const f16,
    y_f16: []f16,
    m: u32,
    cache_hint: sme.CacheHint,
) StepError!void {
    const srt = self.sme_rt.?;
    const pdt = lin.panelDType();
    const packed_w = lin.sme_packed.?;
    const m_u: usize = m;
    const k_u: usize = lin.k;
    const n_u: usize = lin.n;
    const a_u16: []const u16 = if (pdt.activationIsBf16()) blk: {
        const dst = srt.x_act_u16_scratch[0 .. m_u * k_u];
        for (0..m_u * k_u) |i| {
            dst[i] = quant.f32ToBf16(@floatCast(x_f16[i]));
        }
        break :blk dst;
    } else @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(x_f16[0 .. m_u * k_u])));

    try srt.dispatcher.gemm(.{
        .dtype = pdt,
        .param_kind = amfParamKindToSme(lin.param_kind),
        .cache_hint = cache_hint,
        .epilogue = .none,
        .out_dtype = .f16,
    }, a_u16, packed_w, null, std.mem.sliceAsBytes(y_f16[0 .. m_u * n_u]), m_u, n_u, k_u);
}

fn runRouterSme2(
    self: *Qwen3Model,
    layer: LayerWeights,
    x_f16: []const f16,
    out_logits_f32: []f32,
    m: u32,
) StepError!void {
    const srt = self.sme_rt.?;
    const pdt = layer.router_panel_dtype.?;
    const packed_w = layer.router_sme_packed.?;
    const m_u: usize = m;
    const h: usize = self.config.hidden_size;
    const n_exp: usize = self.config.num_experts;
    const a_u16: []const u16 = if (pdt.activationIsBf16()) blk: {
        const dst = srt.x_act_u16_scratch[0 .. m_u * h];
        for (0..m_u * h) |i| {
            dst[i] = quant.f32ToBf16(@floatCast(x_f16[i]));
        }
        break :blk dst;
    } else @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(x_f16[0 .. m_u * h])));

    try srt.dispatcher.gemmF32(.{
        .dtype = pdt,
        .param_kind = amfParamKindToSme(layer.router_param_kind),
        .cache_hint = .temporal,
    }, a_u16, packed_w, null, out_logits_f32[0 .. m_u * n_exp], m_u, n_exp, h);
}

/// Executes `sme2_panel64` MoE experts directly on CPU SME2 over unified shared
/// memory using `.temporal` (`ld1*`) for hot experts and `.non_temporal` (`ldnt1*`)
/// for cold experts (`C12`/`C13`), adding the weighted SwiGLU sum into `self.x_host`.
/// Returns the measured unique active expert count across the `m` tokens.
fn runMoeExpertsSme2(
    self: *Qwen3Model,
    layer: LayerWeights,
    router_logits_f32: []const f32,
    x_norm_f16: []const f16,
    x_residual_io: []f16,
    m: u32,
    trace_out: ?[]u32,
) StepError!u32 {
    const srt = self.sme_rt.?;
    const experts = layer.expert_sme_blobs.?;
    const pdt = sme.panelDTypeFromAmf(layer.expert_amf_dtype) catch weightDTypeToPanelDType(layer.expert_dtype);
    const pkind = amfParamKindToSme(layer.expert_param_kind);
    const m_u: usize = m;
    const h: usize = self.config.hidden_size;
    const inter: usize = self.config.moe_intermediate_size;
    const n_exp: usize = self.config.num_experts;
    const top_k: usize = self.config.num_experts_per_tok;

    var used_mask = tree_mod.ExpertBitset.empty();
    var tok_top_e: [attention.MAX_TREE_NODES][moe.MAX_TOP_K]u32 = undefined;
    var tok_top_w: [attention.MAX_TREE_NODES][moe.MAX_TOP_K]f32 = undefined;

    for (0..m_u) |r| {
        const row = router_logits_f32[r * n_exp ..][0..n_exp];
        var max_v: f32 = -std.math.inf(f32);
        for (row) |v| {
            if (v > max_v) max_v = v;
        }
        var sum_exp: f64 = 0.0;
        var probs: [moe.MAX_EXPERTS]f32 = undefined;
        for (row, 0..) |v, e| {
            const p = @exp(@as(f64, v - max_v));
            probs[e] = @floatCast(p);
            sum_exp += p;
        }
        const inv_sum: f64 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
        for (0..n_exp) |e| probs[e] = @floatCast(@as(f64, probs[e]) * inv_sum);

        var best_e: [moe.MAX_TOP_K]u32 = @splat(0);
        var best_p: [moe.MAX_TOP_K]f32 = @splat(-std.math.inf(f32));
        for (0..n_exp) |e| {
            const p = probs[e];
            if (p > best_p[top_k - 1]) {
                var pos: usize = top_k - 1;
                while (pos > 0 and p > best_p[pos - 1]) : (pos -= 1) {
                    best_p[pos] = best_p[pos - 1];
                    best_e[pos] = best_e[pos - 1];
                }
                best_p[pos] = p;
                best_e[pos] = @intCast(e);
            }
        }
        if (self.config.norm_topk_prob) {
            var w_sum: f64 = 0.0;
            for (0..top_k) |j| w_sum += @as(f64, best_p[j]);
            const inv_w: f64 = if (w_sum > 0.0) 1.0 / w_sum else 0.0;
            for (0..top_k) |j| best_p[j] = @floatCast(@as(f64, best_p[j]) * inv_w);
        }
        for (0..top_k) |j| {
            tok_top_e[r][j] = best_e[j];
            tok_top_w[r][j] = best_p[j];
            used_mask.set(best_e[j]);
        }
    }
    if (m_u == 1) {
        if (trace_out) |dst| {
            const n_copy = @min(top_k, dst.len);
            @memcpy(dst[0..n_copy], tok_top_e[0][0..n_copy]);
        }
    }

    // Convert `x_norm_f16` once into the activation dtype expected by `pdt`,
    // and initialize FP32 residual accumulator from `x_residual_io`.
    const x_act_all = srt.x_act_u16_scratch[0 .. m_u * h];
    const act_fdt: quant.FloatDType = if (pdt.activationIsBf16()) .bf16 else .f16;
    for (0..m_u * h) |i| {
        x_act_all[i] = quant.f32ToFloatBits(act_fdt, @floatCast(x_norm_f16[i]));
        srt.expert_acc_f32[i] = @floatCast(x_residual_io[i]);
    }

    // Deduplicated per-expert evaluation: each unique active expert is streamed ONCE!
    var active_rows: [attention.MAX_TREE_NODES]usize = undefined;
    var active_weights: [attention.MAX_TREE_NODES]f32 = undefined;
    for (0..n_exp) |eid| {
        if (!used_mask.contains(@intCast(eid))) continue;
        var cnt: usize = 0;
        for (0..m_u) |r| {
            for (0..top_k) |j| {
                if (tok_top_e[r][j] == eid) {
                    active_rows[cnt] = r;
                    active_weights[cnt] = tok_top_w[r][j];
                    cnt += 1;
                }
            }
        }
        if (cnt == 0) continue;

        // Gather this expert's rows into contiguous `x_f32_scratch` (reinterpreted as u16)
        // or slice directly when `cnt == 1` and activation dtype matches (`M = 1` zero-copy fast path!).
        const e_triple = experts[eid];
        const e_pdt = if (layer.is_heterogeneous_moe)
            (sme.panelDTypeFromAmf(e_triple.amf_dtype) catch weightDTypeToPanelDType(e_triple.dtype))
        else
            pdt;
        const e_pkind = if (layer.is_heterogeneous_moe) amfParamKindToSme(e_triple.param_kind) else pkind;
        const e_act_matches = (e_pdt.activationIsBf16() == pdt.activationIsBf16());
        const hint: sme.CacheHint = if (e_triple.is_cold) .non_temporal else .temporal;
        if (cnt == 1 and e_act_matches) {
            const r = active_rows[0];
            try evalSwiGluExpertSme2(
                &srt.dispatcher,
                e_pdt,
                e_pkind,
                hint,
                e_triple.gate,
                e_triple.up,
                e_triple.down,
                x_act_all[r * h .. (r + 1) * h],
                srt.expert_up_f32[0..inter],
                srt.expert_inter_u16[0..inter],
                srt.expert_down_f32[0..h],
                null,
                1,
                h,
                inter,
            );
            const w = active_weights[0];
            const acc_row = srt.expert_acc_f32[r * h .. (r + 1) * h];
            for (0..h) |c| acc_row[c] += w * srt.expert_down_f32[c];
        } else {
            // Pack `cnt` active token rows into `srt.x_f32_scratch` raw bytes (`cnt * h * 2 <= m * h * 4`).
            const x_gather: []u16 = @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(srt.x_f32_scratch))[0 .. cnt * h]);
            if (e_act_matches) {
                for (0..cnt) |ci| {
                    const r = active_rows[ci];
                    @memcpy(x_gather[ci * h .. (ci + 1) * h], x_act_all[r * h .. (r + 1) * h]);
                }
            } else {
                const e_act_fdt: quant.FloatDType = if (e_pdt.activationIsBf16()) .bf16 else .f16;
                for (0..cnt) |ci| {
                    const r = active_rows[ci];
                    const src_row = x_norm_f16[r * h .. (r + 1) * h];
                    const dst_row = x_gather[ci * h .. (ci + 1) * h];
                    for (0..h) |c| dst_row[c] = quant.f32ToFloatBits(e_act_fdt, @floatCast(src_row[c]));
                }
            }
            try evalSwiGluExpertSme2(
                &srt.dispatcher,
                e_pdt,
                e_pkind,
                hint,
                e_triple.gate,
                e_triple.up,
                e_triple.down,
                x_gather,
                srt.expert_up_f32[0 .. cnt * inter],
                srt.expert_inter_u16[0 .. cnt * inter],
                srt.expert_down_f32[0 .. cnt * h],
                null,
                cnt,
                h,
                inter,
            );
            for (0..cnt) |ci| {
                const r = active_rows[ci];
                const w = active_weights[ci];
                const acc_row = srt.expert_acc_f32[r * h .. (r + 1) * h];
                const dn_row = srt.expert_down_f32[ci * h .. (ci + 1) * h];
                for (0..h) |c| acc_row[c] += w * dn_row[c];
            }
        }
    }

    for (0..m_u * h) |i| {
        x_residual_io[i] = @floatCast(srt.expert_acc_f32[i]);
    }
    return used_mask.count();
}

pub fn flushOptionalFrame(self: *Qwen3Model, frame_opt: *?metal.Compute.Frame) StepError!void {
    if (frame_opt.*) |*f| {
        const sig = try f.commit();
        frame_opt.* = null;
        try self.compute.wait(sig, self.timeout_ms);
    }
}

pub fn ensureOptionalFrame(self: *Qwen3Model, frame_opt: *?metal.Compute.Frame) StepError!*metal.Compute.Frame {
    if (frame_opt.* == null) {
        frame_opt.* = try self.compute.beginFrame(self.timeout_ms);
    }
    return &(frame_opt.*.?);
}

pub fn execLinearHetero(
    self: *Qwen3Model,
    frame_opt: *?metal.Compute.Frame,
    lin: LinearBinding,
    x_bind: metal.BufferBinding,
    x_host: []const f16,
    y_bind: metal.BufferBinding,
    y_host: []f16,
    m: u32,
    barrier_if_gpu: bool,
) StepError!bool {
    if (lin.layout == .sme2_panel64) {
        try flushOptionalFrame(self, frame_opt);
        try runLinearSme2(self, lin, x_host, y_host, m, .temporal);
        return false;
    }
    const had_frame = (frame_opt.* != null);
    const f = try ensureOptionalFrame(self, frame_opt);
    try self.encodeLinearBatched(f, lin, x_bind, y_bind, m, had_frame and barrier_if_gpu);
    return true;
}

pub fn runStepHeterogeneous(self: *Qwen3Model, token_id: u32, pos: u32, skip_lm_head: bool) StepError!u32 {
    if (token_id >= self.config.vocab_size) return error.TokenOutOfRange;
    if (pos >= self.max_seq_len) return error.PositionOutOfRange;

    const cur_seq_len: u32 = pos + 1;
    const chunk_idx: usize = @intCast(pos / self.chunk_tokens);
    const h: u32 = self.config.hidden_size;

    var frame_opt: ?metal.Compute.Frame = null;
    errdefer if (frame_opt) |*f| f.abort();

    {
        const f = try ensureOptionalFrame(self, &frame_opt);
        try self.encodeEmbedLookupUnified(f, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_id = token_id },
            .out = self.x_bind,
            .m = 1,
            .vocab_size = self.config.vocab_size,
            .hidden_size = h,
        }, null, null, false);
    }

    for (self.layers, 0..) |layer, l| {
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = layer.input_layernorm.binding,
                .y = self.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
            }, had);
        }

        _ = try execLinearHetero(self, &frame_opt, layer.q_proj, self.x_norm_bind, self.x_norm_host, self.q_bind, self.q_host, 1, true);
        _ = try execLinearHetero(self, &frame_opt, layer.k_proj, self.x_norm_bind, self.x_norm_host, self.k_bind, self.k_host, 1, false);
        _ = try execLinearHetero(self, &frame_opt, layer.v_proj, self.x_norm_bind, self.x_norm_host, self.v_bind, self.v_host, 1, false);

        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            const kv_pair = gpu_ane_exec.kvTileAt(self, l, chunk_idx);
            try self.attn_pipes.encodeQkNormRopeKvWrite(f, .{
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
            }, had);
            try gpu_ane_exec.encodeLayerGqaDecode(self, f, l, cur_seq_len, true);
        }

        _ = try execLinearHetero(self, &frame_opt, layer.o_proj, self.attn_out_bind, self.attn_out_host, self.proj_out_bind, self.proj_out_host, 1, true);
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.moe_pipes.encodeResidualAdd(f, .{
                .x = self.x_bind,
                .delta = self.proj_out_bind,
                .count = h,
            }, had);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = layer.post_attention_layernorm.binding,
                .y = self.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.post_attention_layernorm.dtype,
            }, true);
        }

        switch (self.config.arch) {
            .qwen3_moe => {
                var layer_ws = self.moe_ws.?;
                if (self.router_trace_enabled) {
                    layer_ws.scratch_topk_experts_off = self.router_trace_base_off + @as(u64, l) * 64;
                }
                const router_src: moe.RouterSource = if (layer.router_layout == .sme2_panel64) blk: {
                    try flushOptionalFrame(self, &frame_opt);
                    try runRouterSme2(self, layer, self.x_norm_host, layer_ws.router_logits, 1);
                    break :blk .{ .logits = .{ .binding = layer_ws.routerLogitsBinding(self.scratch_buf), .dtype = .f32 } };
                } else layer.router;

                if (layer.expert_layout == .sme2_panel64) {
                    if (layer.router_layout == .row_major) {
                        const had = (frame_opt != null);
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try gpu_ane_exec.encodeLayerRouter(self, f, l, &layer_ws, self.scratch_buf, self.x_norm_bind, 1, had);
                        try flushOptionalFrame(self, &frame_opt);
                    }
                    const trace_dst: ?[]u32 = if (self.router_trace_enabled)
                        self.router_trace_host[l * moe.MAX_TOP_K ..][0..self.config.num_experts_per_tok]
                    else
                        null;
                    _ = try runMoeExpertsSme2(self, layer, layer_ws.router_logits, self.x_norm_host, self.x_host, 1, trace_dst);
                } else {
                    const had = (frame_opt != null);
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    const moe_args: moe.MoELayerArgs = .{
                        .x = self.x_norm_bind,
                        .router = router_src,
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
                    try self.encodeMoELayerDispatch(f, layer, moe_args, had);
                }
            },
            .qwen3_dense => {
                _ = try execLinearHetero(self, &frame_opt, layer.dense_gate, self.x_norm_bind, self.x_norm_host, self.dense_gate_bind, self.dense_gate_host, 1, true);
                _ = try execLinearHetero(self, &frame_opt, layer.dense_up, self.x_norm_bind, self.x_norm_host, self.dense_up_bind, self.dense_up_host, 1, false);
                {
                    const had = (frame_opt != null);
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    try self.moe_pipes.encodeSiluMul(f, .{
                        .gate = self.dense_gate_bind,
                        .up = self.dense_up_bind,
                        .out = self.dense_act_bind,
                        .count = self.config.intermediate_size,
                    }, had);
                }
                _ = try execLinearHetero(self, &frame_opt, layer.dense_down, self.dense_act_bind, self.dense_act_host, self.proj_out_bind, self.proj_out_host, 1, true);
                {
                    const had = (frame_opt != null);
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    try self.moe_pipes.encodeResidualAdd(f, .{
                        .x = self.x_bind,
                        .delta = self.proj_out_bind,
                        .count = h,
                    }, had);
                }
            },
        }

        if (gpu_ane_exec.matchesAuxTap(self, l)) {
            const f = try ensureOptionalFrame(self, &frame_opt);
            try gpu_ane_exec.encodeAuxTapIfMatched(self, f, l, 1);
        }
    }

    if (!skip_lm_head) {
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = self.final_norm.binding,
                .y = self.x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
            }, had);
        }
        _ = try execLinearHetero(self, &frame_opt, self.lm_head, self.x_norm_bind, self.x_norm_host, self.logits_bind, self.logits_mut_host, 1, true);
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.moe_pipes.encodeArgmax(f, .{
                .logits = self.logits_bind,
                .out_token_id = self.out_token_id_bind,
                .vocab_size = self.config.vocab_size,
            }, had);
        }
    }

    try flushOptionalFrame(self, &frame_opt);
    self.seq_len = cur_seq_len;
    if (!skip_lm_head) self.last_logits_row = 0;
    return if (skip_lm_head) 0 else self.out_token_id_host.*;
}

pub fn verifyTreeHeterogeneous(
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

    const h = self.config.hidden_size;
    var frame_opt: ?metal.Compute.Frame = null;
    errdefer if (frame_opt) |*f| f.abort();

    {
        const f = try ensureOptionalFrame(self, &frame_opt);
        try self.encodeEmbedLookupUnified(f, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_ids = self.tree_token_ids_bind },
            .out = self.x_bind,
            .m = m,
            .vocab_size = self.config.vocab_size,
            .hidden_size = h,
        }, self.tree_token_ids_host, self.x_host, false);
    }

    var total_unique: u64 = 0;
    for (self.layers, 0..) |layer, l| {
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = layer.input_layernorm.binding,
                .y = self.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
            }, had);
        }

        _ = try execLinearHetero(self, &frame_opt, layer.q_proj, self.x_norm_bind, self.x_norm_host, self.q_bind, self.q_host, m, true);
        _ = try execLinearHetero(self, &frame_opt, layer.k_proj, self.x_norm_bind, self.x_norm_host, self.k_bind, self.k_host, m, false);
        _ = try execLinearHetero(self, &frame_opt, layer.v_proj, self.x_norm_bind, self.x_norm_host, self.v_bind, self.v_host, m, false);

        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            const k_tree_bind = gpu_ane_exec.treeKBinding(self, l);
            const v_tree_bind = gpu_ane_exec.treeVBinding(self, l);
            try self.attn_pipes.encodeTreeQkNormRope(f, .{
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
            }, had);
            try gpu_ane_exec.encodeLayerGqaTreeVerify(self, f, l, m, base_pos, k_tree_bind, v_tree_bind, true);
        }

        _ = try execLinearHetero(self, &frame_opt, layer.o_proj, self.attn_out_bind, self.attn_out_host, self.proj_out_bind, self.proj_out_host, m, true);
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.moe_pipes.encodeResidualAdd(f, .{
                .x = self.x_bind,
                .delta = self.proj_out_bind,
                .count = m * h,
            }, had);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = layer.post_attention_layernorm.binding,
                .y = self.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.post_attention_layernorm.dtype,
            }, true);
        }

        switch (self.config.arch) {
            .qwen3_moe => {
                var layer_ws = self.moe_ws.?;
                layer_ws.schedule_header_off = self.layer_sched_hdr_base_off + @as(u64, l) * 64;
                const router_src: moe.RouterSource = if (layer.router_layout == .sme2_panel64) blk: {
                    try flushOptionalFrame(self, &frame_opt);
                    try runRouterSme2(self, layer, self.x_norm_host, layer_ws.router_logits, m);
                    break :blk .{ .logits = .{ .binding = layer_ws.routerLogitsBinding(self.scratch_buf), .dtype = .f32 } };
                } else layer.router;

                if (layer.expert_layout == .sme2_panel64) {
                    if (layer.router_layout == .row_major) {
                        const had = (frame_opt != null);
                        const f = try ensureOptionalFrame(self, &frame_opt);
                        try gpu_ane_exec.encodeLayerRouter(self, f, l, &layer_ws, self.scratch_buf, self.x_norm_bind, m, had);
                        try flushOptionalFrame(self, &frame_opt);
                    }
                    const uniq = try runMoeExpertsSme2(self, layer, layer_ws.router_logits, self.x_norm_host, self.x_host, m, null);
                    const hdr: *moe.ScheduleHeader = @ptrCast(@alignCast(self.layer_sched_hdr_raw.ptr + l * 64));
                    hdr.num_unique_experts = uniq;
                    total_unique += uniq;
                } else {
                    const had = (frame_opt != null);
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    const moe_args: moe.MoELayerArgs = .{
                        .x = self.x_norm_bind,
                        .router = router_src,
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
                    try self.encodeMoELayerDispatch(f, layer, moe_args, had);
                }
            },
            .qwen3_dense => {
                _ = try execLinearHetero(self, &frame_opt, layer.dense_gate, self.x_norm_bind, self.x_norm_host, self.dense_gate_bind, self.dense_gate_host, m, true);
                _ = try execLinearHetero(self, &frame_opt, layer.dense_up, self.x_norm_bind, self.x_norm_host, self.dense_up_bind, self.dense_up_host, m, false);
                {
                    const had = (frame_opt != null);
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    try self.moe_pipes.encodeSiluMul(f, .{
                        .gate = self.dense_gate_bind,
                        .up = self.dense_up_bind,
                        .out = self.dense_act_bind,
                        .count = m * self.config.intermediate_size,
                    }, had);
                }
                _ = try execLinearHetero(self, &frame_opt, layer.dense_down, self.dense_act_bind, self.dense_act_host, self.proj_out_bind, self.proj_out_host, m, true);
                {
                    const had = (frame_opt != null);
                    const f = try ensureOptionalFrame(self, &frame_opt);
                    try self.moe_pipes.encodeResidualAdd(f, .{
                        .x = self.x_bind,
                        .delta = self.proj_out_bind,
                        .count = m * h,
                    }, had);
                }
            },
        }

        if (gpu_ane_exec.matchesAuxTap(self, l)) {
            const f = try ensureOptionalFrame(self, &frame_opt);
            try gpu_ane_exec.encodeAuxTapIfMatched(self, f, l, m);
        }
    }

    if (compute_logits) {
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = self.final_norm.binding,
                .y = self.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
            }, had);
        }
        _ = try execLinearHetero(self, &frame_opt, self.lm_head, self.x_norm_bind, self.x_norm_host, self.logits_bind, self.logits_mut_host, m, true);
        {
            const had = (frame_opt != null);
            const f = try ensureOptionalFrame(self, &frame_opt);
            try self.moe_pipes.encodeArgmaxRows(f, .{
                .logits = self.logits_bind,
                .out_token_ids = self.out_token_id_bind,
                .num_rows = m,
                .vocab_size = self.config.vocab_size,
                .logits_dtype = .f16,
            }, had);
        }
    }

    try flushOptionalFrame(self, &frame_opt);
    if (compute_logits) self.last_logits_row = @as(usize, m) - 1;

    if (self.config.arch == .qwen3_moe) {
        total_unique = 0;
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

// -----------------------------------------------------------------------
// M4 Cold-Expert NVMe Streaming + ANE Cross-Layer Prefetch (C3-C5, A2)
// -----------------------------------------------------------------------

fn runLinearSme2Ex(
    self: *Qwen3Model,
    lin: LinearBinding,
    x_f16: []const f16,
    aux_f32: ?[]const f32,
    out_bytes: []u8,
    out_dtype: sme.OutputDType,
    epilogue: sme.EpilogueOp,
    m: u32,
    cache_hint: sme.CacheHint,
) StepError!void {
    const srt = self.sme_rt.?;
    const pdt = lin.panelDType();
    const packed_w = lin.sme_packed.?;
    const m_u: usize = m;
    const k_u: usize = lin.k;
    const n_u: usize = lin.n;
    const a_u16: []const u16 = if (pdt.activationIsBf16()) blk: {
        const dst = srt.x_act_u16_scratch[0 .. m_u * k_u];
        for (0..m_u * k_u) |i| {
            dst[i] = quant.f32ToBf16(@floatCast(x_f16[i]));
        }
        break :blk dst;
    } else @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(x_f16[0 .. m_u * k_u])));

    try srt.dispatcher.gemm(.{
        .dtype = pdt,
        .param_kind = amfParamKindToSme(lin.param_kind),
        .cache_hint = cache_hint,
        .epilogue = epilogue,
        .out_dtype = out_dtype,
    }, a_u16, packed_w, aux_f32, out_bytes, m_u, n_u, k_u);
}

fn cpuEmbedLookup(self: *Qwen3Model, token_ids: []const u32) StepError!void {
    const h: usize = self.config.hidden_size;
    const vocab_limit: u32 = @min(self.config.vocab_size, self.embed.n);
    for (token_ids) |tid| {
        if (tid >= vocab_limit) return error.TokenOutOfRange;
    }
    const w_bytes = self.embed.weight_host;
    const emb_amf = self.embed.effectiveAmfDType();
    if (dequant.usesQuantFormats(emb_amf, self.embed.group_size)) {
        const qf_dt = quant_formats.DType.fromAmf(emb_amf) orelse return error.InvalidArgument;
        const p_bytes: []const u8 = self.embed.scale_bias_host orelse &.{};
        const tmp_f32 = self.embed_dequant_f32 orelse return error.InvalidArgument;
        for (token_ids, 0..) |tid, r| {
            quant_formats.dequantRowCpuRef(
                qf_dt,
                self.embed.group_size,
                w_bytes,
                p_bytes,
                tid,
                self.embed.n,
                h,
                tmp_f32,
            ) catch return error.InvalidArgument;
            const row_dst = self.x_host[r * h ..][0..h];
            for (0..h) |c| row_dst[c] = @floatCast(tmp_f32[c]);
        }
        return;
    }
    switch (self.embed.dtype) {
        .f16 => {
            const src: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, w_bytes));
            for (token_ids, 0..) |tid, r| {
                @memcpy(self.x_host[r * h ..][0..h], src[@as(usize, tid) * h ..][0..h]);
            }
        },
        .bf16 => {
            const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, w_bytes));
            for (token_ids, 0..) |tid, r| {
                const row_src = src[@as(usize, tid) * h ..][0..h];
                const row_dst = self.x_host[r * h ..][0..h];
                for (0..h) |c| row_dst[c] = @floatCast(quant.bf16ToF32(row_src[c]));
            }
        },
        .q4_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q4 });
            const groups = h / 64;
            const row_w_bytes = groups * Ops.groupWeightBytes();
            const sb_all: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, self.embed.scale_bias_host.?));
            var tmp: [64]f32 = undefined;
            for (token_ids, 0..) |tid, r| {
                const row_w = w_bytes[@as(usize, tid) * row_w_bytes ..][0..row_w_bytes];
                const row_sb = sb_all[@as(usize, tid) * groups ..][0..groups];
                const row_dst = self.x_host[r * h ..][0..h];
                for (0..groups) |g| {
                    Ops.dequantizeGroup(row_w[g * 32 ..][0..32], row_sb[g], &tmp);
                    for (0..64) |j| row_dst[g * 64 + j] = @floatCast(tmp[j]);
                }
            }
        },
        .q3_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q3 });
            const groups = h / 64;
            const row_w_bytes = groups * Ops.groupWeightBytes();
            const sb_all: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, self.embed.scale_bias_host.?));
            var tmp: [64]f32 = undefined;
            for (token_ids, 0..) |tid, r| {
                const row_w = w_bytes[@as(usize, tid) * row_w_bytes ..][0..row_w_bytes];
                const row_sb = sb_all[@as(usize, tid) * groups ..][0..groups];
                const row_dst = self.x_host[r * h ..][0..h];
                for (0..groups) |g| {
                    Ops.dequantizeGroup(row_w[g * 24 ..][0..24], row_sb[g], &tmp);
                    for (0..64) |j| row_dst[g * 64 + j] = @floatCast(tmp[j]);
                }
            }
        },
        .q2_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q2 });
            const groups = h / 64;
            const row_w_bytes = groups * Ops.groupWeightBytes();
            const sb_all: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, self.embed.scale_bias_host.?));
            var tmp: [64]f32 = undefined;
            for (token_ids, 0..) |tid, r| {
                const row_w = w_bytes[@as(usize, tid) * row_w_bytes ..][0..row_w_bytes];
                const row_sb = sb_all[@as(usize, tid) * groups ..][0..groups];
                const row_dst = self.x_host[r * h ..][0..h];
                for (0..groups) |g| {
                    Ops.dequantizeGroup(row_w[g * 16 ..][0..16], row_sb[g], &tmp);
                    for (0..64) |j| row_dst[g * 64 + j] = @floatCast(tmp[j]);
                }
            }
        },
    }
}

fn cpuRmsNorm(
    x: []const f16,
    norm: NormBinding,
    y: []f16,
    num_rows: usize,
    hidden_dim: usize,
    eps: f32,
) void {
    const w_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, norm.host_bytes));
    const inv_dim: f32 = 1.0 / @as(f32, @floatFromInt(hidden_dim));
    for (0..num_rows) |r| {
        const x_row = x[r * hidden_dim ..][0..hidden_dim];
        const y_row = y[r * hidden_dim ..][0..hidden_dim];
        var ss: f32 = 0.0;
        var i: usize = 0;
        while (i + 8 <= hidden_dim) : (i += 8) {
            const v: @Vector(8, f32) = .{
                @floatCast(x_row[i + 0]), @floatCast(x_row[i + 1]),
                @floatCast(x_row[i + 2]), @floatCast(x_row[i + 3]),
                @floatCast(x_row[i + 4]), @floatCast(x_row[i + 5]),
                @floatCast(x_row[i + 6]), @floatCast(x_row[i + 7]),
            };
            ss += @reduce(.Add, v * v);
        }
        while (i < hidden_dim) : (i += 1) {
            const vf: f32 = @floatCast(x_row[i]);
            ss += vf * vf;
        }
        const inv_rms: f32 = 1.0 / @sqrt(ss * inv_dim + eps);
        switch (norm.dtype) {
            .f16 => {
                for (0..hidden_dim) |c| {
                    const xf: f32 = @floatCast(x_row[c]);
                    const wf: f32 = @floatCast(@as(f16, @bitCast(w_u16[c])));
                    y_row[c] = @floatCast(xf * inv_rms * wf);
                }
            },
            .bf16 => {
                for (0..hidden_dim) |c| {
                    const xf: f32 = @floatCast(x_row[c]);
                    const wf: f32 = quant.bf16ToF32(w_u16[c]);
                    y_row[c] = @floatCast(xf * inv_rms * wf);
                }
            },
        }
    }
}

fn cpuApplyHeadNormRope(
    vec_io: []f16,
    norm_opt: ?[]const u8,
    norm_dtype: quant.FloatDType,
    inv_freq: []const f32,
    pos: u32,
    rms_eps: f32,
    out_opt: ?[]f16,
) void {
    const d_dim = vec_io.len;
    const half_dim = d_dim / 2;
    var buf: [256]f32 = undefined;
    if (norm_opt) |nw_bytes| {
        const w_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, nw_bytes));
        var ss: f32 = 0.0;
        for (0..d_dim) |d| {
            const v: f32 = @floatCast(vec_io[d]);
            buf[d] = v;
            ss += v * v;
        }
        const inv_rms: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(d_dim)) + rms_eps);
        switch (norm_dtype) {
            .f16 => {
                for (0..d_dim) |d| {
                    const wf: f32 = @floatCast(@as(f16, @bitCast(w_u16[d])));
                    buf[d] = buf[d] * inv_rms * wf;
                }
            },
            .bf16 => {
                for (0..d_dim) |d| {
                    buf[d] = buf[d] * inv_rms * quant.bf16ToF32(w_u16[d]);
                }
            },
        }
    } else {
        for (0..d_dim) |d| buf[d] = @floatCast(vec_io[d]);
    }

    const fpos: f32 = @floatFromInt(pos);
    const dst = out_opt orelse vec_io;
    for (0..half_dim) |j| {
        const angle = fpos * inv_freq[j];
        const c = @cos(angle);
        const s = @sin(angle);
        const x0 = buf[j];
        const x1 = buf[j + half_dim];
        dst[j] = @floatCast(x0 * c - x1 * s);
        dst[j + half_dim] = @floatCast(x1 * c + x0 * s);
    }
}

const CpuGqaChunkView = struct {
    k_f16: []const f16,
    v_f16: []const f16,
    k_row_stride_f16: usize,
    v_row_stride_f16: usize,
};

const CpuGqaAttnCtx = struct {
    q_host: []const f16,
    attn_out_host: []f16,
    tree_k: []const f16,
    tree_v: []const f16,
    chunks: []const CpuGqaChunkView,
    ancestor_masks: []const u64,
    slot_start: u32,
    total_slots: u32,
    kv_base_pos: u32,
    chunk_tokens: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    scale: f32,
};

fn cpuGqaAttnTask(ctx_ptr: *anyopaque, task_idx: u32) void {
    const ctx: *const CpuGqaAttnCtx = @ptrCast(@alignCast(ctx_ptr));
    const nqh: usize = ctx.num_q_heads;
    const hd: usize = ctx.head_dim;
    const q_dim: usize = nqh * hd;
    const kv_dim: usize = @as(usize, ctx.num_kv_heads) * hd;
    const q_groups: usize = ctx.num_q_heads / ctx.num_kv_heads;

    const r: usize = @as(usize, task_idx) / nqh;
    const qh: usize = @as(usize, task_idx) % nqh;
    const kvh: usize = qh / q_groups;
    const slot: usize = @as(usize, ctx.slot_start) + r;
    const mask: u64 = ctx.ancestor_masks[slot];

    const q_row = ctx.q_host[r * q_dim + qh * hd ..][0..hd];
    var q_f32: [256]f32 = undefined;
    var acc: [256]f32 = @splat(0.0);
    for (0..hd) |d| q_f32[d] = @floatCast(q_row[d]);

    var max_score: f32 = -std.math.inf(f32);
    var sum_exp: f32 = 0.0;
    const ct: usize = ctx.chunk_tokens;

    // 1. Committed IOSurface KV chunks (`0 .. kv_base_pos`).
    var rem_pos: usize = ctx.kv_base_pos;
    var c_idx: usize = 0;
    while (rem_pos > 0) : (c_idx += 1) {
        const take = @min(ct, rem_pos);
        const cv = ctx.chunks[c_idx];
        const k_head_base = kvh * ct * cv.k_row_stride_f16;
        const v_head_base = kvh * ct * cv.v_row_stride_f16;
        for (0..take) |s_in_c| {
            const k_row = cv.k_f16[k_head_base + s_in_c * cv.k_row_stride_f16 ..][0..hd];
            const v_row = cv.v_f16[v_head_base + s_in_c * cv.v_row_stride_f16 ..][0..hd];
            var dot: f32 = 0.0;
            var d: usize = 0;
            while (d + 8 <= hd) : (d += 8) {
                const qv: @Vector(8, f32) = q_f32[d..][0..8].*;
                const kv: @Vector(8, f32) = .{
                    @floatCast(k_row[d + 0]), @floatCast(k_row[d + 1]),
                    @floatCast(k_row[d + 2]), @floatCast(k_row[d + 3]),
                    @floatCast(k_row[d + 4]), @floatCast(k_row[d + 5]),
                    @floatCast(k_row[d + 6]), @floatCast(k_row[d + 7]),
                };
                dot += @reduce(.Add, qv * kv);
            }
            while (d < hd) : (d += 1) {
                dot += q_f32[d] * @as(f32, @floatCast(k_row[d]));
            }
            const score = dot * ctx.scale;
            if (score > max_score) {
                const rescale = if (max_score == -std.math.inf(f32)) 0.0 else @exp(max_score - score);
                sum_exp = sum_exp * rescale + 1.0;
                d = 0;
                while (d + 8 <= hd) : (d += 8) {
                    const av: @Vector(8, f32) = acc[d..][0..8].*;
                    const vv: @Vector(8, f32) = .{
                        @floatCast(v_row[d + 0]), @floatCast(v_row[d + 1]),
                        @floatCast(v_row[d + 2]), @floatCast(v_row[d + 3]),
                        @floatCast(v_row[d + 4]), @floatCast(v_row[d + 5]),
                        @floatCast(v_row[d + 6]), @floatCast(v_row[d + 7]),
                    };
                    acc[d..][0..8].* = av * @as(@Vector(8, f32), @splat(rescale)) + vv;
                }
                while (d < hd) : (d += 1) {
                    acc[d] = acc[d] * rescale + @as(f32, @floatCast(v_row[d]));
                }
                max_score = score;
            } else {
                const w = @exp(score - max_score);
                sum_exp += w;
                d = 0;
                while (d + 8 <= hd) : (d += 8) {
                    const av: @Vector(8, f32) = acc[d..][0..8].*;
                    const vv: @Vector(8, f32) = .{
                        @floatCast(v_row[d + 0]), @floatCast(v_row[d + 1]),
                        @floatCast(v_row[d + 2]), @floatCast(v_row[d + 3]),
                        @floatCast(v_row[d + 4]), @floatCast(v_row[d + 5]),
                        @floatCast(v_row[d + 6]), @floatCast(v_row[d + 7]),
                    };
                    acc[d..][0..8].* = av + vv * @as(@Vector(8, f32), @splat(w));
                }
                while (d < hd) : (d += 1) {
                    acc[d] += w * @as(f32, @floatCast(v_row[d]));
                }
            }
        }
        rem_pos -= take;
    }

    // 2. Temporary tree slots (`0 .. total_slots`, masked by `ancestor_masks[slot]`).
    for (0..ctx.total_slots) |s| {
        if ((mask & (@as(u64, 1) << @as(u6, @intCast(s)))) == 0) continue;
        const k_row = ctx.tree_k[s * kv_dim + kvh * hd ..][0..hd];
        const v_row = ctx.tree_v[s * kv_dim + kvh * hd ..][0..hd];
        var dot: f32 = 0.0;
        var d: usize = 0;
        while (d + 8 <= hd) : (d += 8) {
            const qv: @Vector(8, f32) = q_f32[d..][0..8].*;
            const kv: @Vector(8, f32) = .{
                @floatCast(k_row[d + 0]), @floatCast(k_row[d + 1]),
                @floatCast(k_row[d + 2]), @floatCast(k_row[d + 3]),
                @floatCast(k_row[d + 4]), @floatCast(k_row[d + 5]),
                @floatCast(k_row[d + 6]), @floatCast(k_row[d + 7]),
            };
            dot += @reduce(.Add, qv * kv);
        }
        while (d < hd) : (d += 1) {
            dot += q_f32[d] * @as(f32, @floatCast(k_row[d]));
        }
        const score = dot * ctx.scale;
        if (score > max_score) {
            const rescale = if (max_score == -std.math.inf(f32)) 0.0 else @exp(max_score - score);
            sum_exp = sum_exp * rescale + 1.0;
            d = 0;
            while (d + 8 <= hd) : (d += 8) {
                const av: @Vector(8, f32) = acc[d..][0..8].*;
                const vv: @Vector(8, f32) = .{
                    @floatCast(v_row[d + 0]), @floatCast(v_row[d + 1]),
                    @floatCast(v_row[d + 2]), @floatCast(v_row[d + 3]),
                    @floatCast(v_row[d + 4]), @floatCast(v_row[d + 5]),
                    @floatCast(v_row[d + 6]), @floatCast(v_row[d + 7]),
                };
                acc[d..][0..8].* = av * @as(@Vector(8, f32), @splat(rescale)) + vv;
            }
            while (d < hd) : (d += 1) {
                acc[d] = acc[d] * rescale + @as(f32, @floatCast(v_row[d]));
            }
            max_score = score;
        } else {
            const w = @exp(score - max_score);
            sum_exp += w;
            d = 0;
            while (d + 8 <= hd) : (d += 8) {
                const av: @Vector(8, f32) = acc[d..][0..8].*;
                const vv: @Vector(8, f32) = .{
                    @floatCast(v_row[d + 0]), @floatCast(v_row[d + 1]),
                    @floatCast(v_row[d + 2]), @floatCast(v_row[d + 3]),
                    @floatCast(v_row[d + 4]), @floatCast(v_row[d + 5]),
                    @floatCast(v_row[d + 6]), @floatCast(v_row[d + 7]),
                };
                acc[d..][0..8].* = av + vv * @as(@Vector(8, f32), @splat(w));
            }
            while (d < hd) : (d += 1) {
                acc[d] += w * @as(f32, @floatCast(v_row[d]));
            }
        }
    }

    const inv_sum: f32 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
    const out_row = ctx.attn_out_host[r * q_dim + qh * hd ..][0..hd];
    for (0..hd) |d| out_row[d] = @floatCast(acc[d] * inv_sum);
}

const CpuLmHeadCtx = struct {
    lm_head: LinearBinding,
    x_f32: []const f32,
    x_group_sums: []const f32,
    tile_stats: []LmHeadTileState,
    out_rows: usize,
    vocab_size: usize,
    hidden_dim: usize,
    top_k: usize,
    rows_per_tile: usize,
    num_tiles: usize,
};

inline fn insertTopKLocal(st: *LmHeadTileState, top_k: usize, tok_id: u32, score: f32) void {
    if (st.count < top_k) {
        var pos: usize = st.count;
        st.count += 1;
        while (pos > 0 and score > st.top_vals[pos - 1]) : (pos -= 1) {
            st.top_vals[pos] = st.top_vals[pos - 1];
            st.top_ids[pos] = st.top_ids[pos - 1];
        }
        st.top_vals[pos] = score;
        st.top_ids[pos] = tok_id;
    } else if (score > st.top_vals[top_k - 1]) {
        var pos: usize = top_k - 1;
        while (pos > 0 and score > st.top_vals[pos - 1]) : (pos -= 1) {
            st.top_vals[pos] = st.top_vals[pos - 1];
            st.top_ids[pos] = st.top_ids[pos - 1];
        }
        st.top_vals[pos] = score;
        st.top_ids[pos] = tok_id;
    }
}

inline fn updateLmState(st: *LmHeadTileState, top_k: usize, tok_id: u32, score: f32) void {
    if (score > st.max_val) {
        const diff = st.max_val - score;
        st.sum_exp = (if (diff > -20.0) st.sum_exp * @exp(diff) else 0.0) + 1.0;
        st.max_val = score;
        insertTopKLocal(st, top_k, tok_id, score);
    } else {
        const diff = score - st.max_val;
        if (diff > -18.0) {
            st.sum_exp += @exp(diff);
        }
        if (st.count < top_k or score > st.top_vals[top_k - 1]) {
            insertTopKLocal(st, top_k, tok_id, score);
        }
    }
}

fn cpuLmHeadTask(ctx_ptr: *anyopaque, tile_idx: u32) void {
    const ctx: *const CpuLmHeadCtx = @ptrCast(@alignCast(ctx_ptr));
    const v_start = @as(usize, tile_idx) * ctx.rows_per_tile;
    if (v_start >= ctx.vocab_size) return;
    const v_end = @min(ctx.vocab_size, v_start + ctx.rows_per_tile);
    const h = ctx.hidden_dim;
    const groups = h / 64;
    const out_rows = ctx.out_rows;
    const top_k = ctx.top_k;

    var local: [attention.MAX_TREE_NODES]LmHeadTileState = undefined;
    for (0..out_rows) |r| local[r] = .{};

    switch (ctx.lm_head.dtype) {
        .q4_affine => {
            const row_w_bytes = groups * 32;
            const w_bytes = ctx.lm_head.weight_host;
            const sb_all: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, ctx.lm_head.scale_bias_host.?));
            const mask_lo: @Vector(8, u8) = @splat(0x0F);
            const shift_hi: @Vector(8, u3) = @splat(4);
            if (out_rows == 1) {
                const x0 = ctx.x_f32[0..h];
                const gs0 = ctx.x_group_sums[0..groups];
                var st0: LmHeadTileState = .{};
                for (v_start..v_end) |v| {
                    const w_row = w_bytes[v * row_w_bytes ..][0..row_w_bytes];
                    const sb_row = sb_all[v * groups ..][0..groups];
                    var dot: f32 = 0.0;
                    for (0..groups) |g| {
                        const sb = sb_row[g];
                        const scale: f32 = @floatCast(sb.scale);
                        const bias: f32 = @floatCast(sb.bias);
                        const gw = w_row[g * 32 ..][0..32];
                        const xe_base = x0[g * 64 ..][0..32];
                        const xo_base = x0[g * 64 + 32 ..][0..32];
                        var gd: @Vector(8, f32) = @splat(0.0);
                        inline for (0..4) |u| {
                            const b8: @Vector(8, u8) = gw[u * 8 ..][0..8].*;
                            const lo: @Vector(8, f32) = @floatFromInt(b8 & mask_lo);
                            const hi: @Vector(8, f32) = @floatFromInt(b8 >> shift_hi);
                            const xe: @Vector(8, f32) = xe_base[u * 8 ..][0..8].*;
                            const xo: @Vector(8, f32) = xo_base[u * 8 ..][0..8].*;
                            gd += lo * xe + hi * xo;
                        }
                        dot += scale * @reduce(.Add, gd) + bias * gs0[g];
                    }
                    updateLmState(&st0, top_k, @intCast(v), dot);
                }
                ctx.tile_stats[@as(usize, tile_idx)] = st0;
                return;
            }
            for (v_start..v_end) |v| {
                const w_row = w_bytes[v * row_w_bytes ..][0..row_w_bytes];
                const sb_row = sb_all[v * groups ..][0..groups];
                var dots: [attention.MAX_TREE_NODES]f32 = @splat(0.0);
                for (0..groups) |g| {
                    const sb = sb_row[g];
                    const scale: f32 = @floatCast(sb.scale);
                    const bias: f32 = @floatCast(sb.bias);
                    const gw = w_row[g * 32 ..][0..32];
                    var lo_arr: [4]@Vector(8, f32) = undefined;
                    var hi_arr: [4]@Vector(8, f32) = undefined;
                    inline for (0..4) |u| {
                        const b8: @Vector(8, u8) = gw[u * 8 ..][0..8].*;
                        lo_arr[u] = @floatFromInt(b8 & mask_lo);
                        hi_arr[u] = @floatFromInt(b8 >> shift_hi);
                    }
                    for (0..out_rows) |r| {
                        const xe_base = ctx.x_f32[r * h + g * 64 ..][0..32];
                        const xo_base = ctx.x_f32[r * h + g * 64 + 32 ..][0..32];
                        var gd: @Vector(8, f32) = @splat(0.0);
                        inline for (0..4) |u| {
                            const xe: @Vector(8, f32) = xe_base[u * 8 ..][0..8].*;
                            const xo: @Vector(8, f32) = xo_base[u * 8 ..][0..8].*;
                            gd += lo_arr[u] * xe + hi_arr[u] * xo;
                        }
                        dots[r] += scale * @reduce(.Add, gd) + bias * ctx.x_group_sums[r * groups + g];
                    }
                }
                for (0..out_rows) |r| {
                    updateLmState(&local[r], top_k, @intCast(v), dots[r]);
                }
            }
        },
        .q3_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q3 });
            const row_w_bytes = groups * 24;
            const w_bytes = ctx.lm_head.weight_host;
            const sb_all: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, ctx.lm_head.scale_bias_host.?));
            var w_f: [64]f32 = undefined;
            for (v_start..v_end) |v| {
                const w_row = w_bytes[v * row_w_bytes ..][0..row_w_bytes];
                const sb_row = sb_all[v * groups ..][0..groups];
                var dots: [attention.MAX_TREE_NODES]f32 = @splat(0.0);
                for (0..groups) |g| {
                    Ops.dequantizeGroup(w_row[g * 24 ..][0..24], sb_row[g], &w_f);
                    for (0..out_rows) |r| {
                        const x_g = ctx.x_f32[r * h + g * 64 ..][0..64];
                        var gd: @Vector(8, f32) = @splat(0.0);
                        inline for (0..8) |u| {
                            const wv: @Vector(8, f32) = w_f[u * 8 ..][0..8].*;
                            const xv: @Vector(8, f32) = x_g[u * 8 ..][0..8].*;
                            gd += wv * xv;
                        }
                        dots[r] += @reduce(.Add, gd);
                    }
                }
                for (0..out_rows) |r| {
                    updateLmState(&local[r], top_k, @intCast(v), dots[r]);
                }
            }
        },
        .q2_affine => {
            const Ops = quant.QuantOps(.{ .bits = .q2 });
            const row_w_bytes = groups * 16;
            const w_bytes = ctx.lm_head.weight_host;
            const sb_all: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, ctx.lm_head.scale_bias_host.?));
            var w_f: [64]f32 = undefined;
            for (v_start..v_end) |v| {
                const w_row = w_bytes[v * row_w_bytes ..][0..row_w_bytes];
                const sb_row = sb_all[v * groups ..][0..groups];
                var dots: [attention.MAX_TREE_NODES]f32 = @splat(0.0);
                for (0..groups) |g| {
                    Ops.dequantizeGroup(w_row[g * 16 ..][0..16], sb_row[g], &w_f);
                    for (0..out_rows) |r| {
                        const x_g = ctx.x_f32[r * h + g * 64 ..][0..64];
                        var gd: @Vector(8, f32) = @splat(0.0);
                        inline for (0..8) |u| {
                            const wv: @Vector(8, f32) = w_f[u * 8 ..][0..8].*;
                            const xv: @Vector(8, f32) = x_g[u * 8 ..][0..8].*;
                            gd += wv * xv;
                        }
                        dots[r] += @reduce(.Add, gd);
                    }
                }
                for (0..out_rows) |r| {
                    updateLmState(&local[r], top_k, @intCast(v), dots[r]);
                }
            }
        },
        .bf16, .f16 => {
            const w_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, ctx.lm_head.weight_host));
            const is_bf16 = (ctx.lm_head.dtype == .bf16);
            for (v_start..v_end) |v| {
                const w_row = w_u16[v * h ..][0..h];
                var dots: [attention.MAX_TREE_NODES]f32 = @splat(0.0);
                var c: usize = 0;
                while (c + 8 <= h) : (c += 8) {
                    const wv: @Vector(8, f32) = if (is_bf16) .{
                        quant.bf16ToF32(w_row[c + 0]), quant.bf16ToF32(w_row[c + 1]),
                        quant.bf16ToF32(w_row[c + 2]), quant.bf16ToF32(w_row[c + 3]),
                        quant.bf16ToF32(w_row[c + 4]), quant.bf16ToF32(w_row[c + 5]),
                        quant.bf16ToF32(w_row[c + 6]), quant.bf16ToF32(w_row[c + 7]),
                    } else .{
                        @floatCast(@as(f16, @bitCast(w_row[c + 0]))), @floatCast(@as(f16, @bitCast(w_row[c + 1]))),
                        @floatCast(@as(f16, @bitCast(w_row[c + 2]))), @floatCast(@as(f16, @bitCast(w_row[c + 3]))),
                        @floatCast(@as(f16, @bitCast(w_row[c + 4]))), @floatCast(@as(f16, @bitCast(w_row[c + 5]))),
                        @floatCast(@as(f16, @bitCast(w_row[c + 6]))), @floatCast(@as(f16, @bitCast(w_row[c + 7]))),
                    };
                    for (0..out_rows) |r| {
                        const xv: @Vector(8, f32) = ctx.x_f32[r * h + c ..][0..8].*;
                        dots[r] += @reduce(.Add, wv * xv);
                    }
                }
                while (c < h) : (c += 1) {
                    const wf: f32 = if (is_bf16) quant.bf16ToF32(w_row[c]) else @floatCast(@as(f16, @bitCast(w_row[c])));
                    for (0..out_rows) |r| dots[r] += wf * ctx.x_f32[r * h + c];
                }
                for (0..out_rows) |r| {
                    updateLmState(&local[r], top_k, @intCast(v), dots[r]);
                }
            }
        },
    }

    for (0..out_rows) |r| {
        ctx.tile_stats[@as(usize, tile_idx) * out_rows + r] = local[r];
    }
}

pub fn stepDraftTreeBatchSme2(
    self: *Qwen3Model,
    token_ids: []const u32,
    positions: []const u32,
    slot_start: u32,
    slot_ancestor_masks: []const u64,
    kv_base_pos: u32,
    top_k: u32,
    logits_last_row_only: bool,
    commit_kv: bool,
) StepError![]const moe.TopKCandidate {
    const total_slots_u64 = @as(u64, slot_start) + token_ids.len;
    if (total_slots_u64 > self.max_tree_nodes) return error.TreeTooLarge;
    if (token_ids.len == 0 or positions.len != token_ids.len or slot_ancestor_masks.len < total_slots_u64) {
        return error.InvalidArgument;
    }
    if (commit_kv and (slot_start != 0 or @as(u64, kv_base_pos) + token_ids.len > self.max_seq_len)) return error.PositionOutOfRange;
    if (kv_base_pos > self.max_seq_len) return error.PositionOutOfRange;
    for (token_ids, positions) |tid, p| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
        if (p >= self.max_seq_len) return error.PositionOutOfRange;
    }
    const srt = self.sme_rt.?;
    const m: u32 = @intCast(token_ids.len);
    const m_u: usize = m;
    const total_slots: u32 = slot_start + m;
    const h: usize = self.config.hidden_size;
    const q_dim: usize = self.config.qDim();
    const kv_dim: usize = self.config.kvDim();
    const hd: usize = self.config.head_dim;
    const inter: usize = self.config.intermediate_size;
    const ct: usize = self.chunk_tokens;
    const active_chunks: usize = if (kv_base_pos > 0) (kv_base_pos + self.chunk_tokens - 1) / self.chunk_tokens else 0;
    if (active_chunks > 64) return error.PositionOutOfRange;

    try cpuEmbedLookup(self, token_ids);

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const scratch_bytes = self.scratch_arena.bytes();

    for (self.layers, 0..) |layer, l| {
        cpuRmsNorm(self.x_host, layer.input_layernorm, self.x_norm_host, m_u, h, self.config.rms_norm_eps);

        try runLinearSme2Ex(
            self,
            layer.q_proj,
            self.x_norm_host,
            null,
            std.mem.sliceAsBytes(self.q_host[0 .. m_u * q_dim]),
            .f16,
            .none,
            m,
            .non_temporal,
        );
        try runLinearSme2Ex(
            self,
            layer.k_proj,
            self.x_norm_host,
            null,
            std.mem.sliceAsBytes(self.k_host[0 .. m_u * kv_dim]),
            .f16,
            .none,
            m,
            .non_temporal,
        );
        try runLinearSme2Ex(
            self,
            layer.v_proj,
            self.x_norm_host,
            null,
            std.mem.sliceAsBytes(self.v_host[0 .. m_u * kv_dim]),
            .f16,
            .none,
            m,
            .non_temporal,
        );

        const tk_off: usize = @intCast(self.tree_k_base_off + @as(u64, l) * self.tree_kv_layer_stride);
        const tv_off: usize = @intCast(self.tree_v_base_off + @as(u64, l) * self.tree_kv_layer_stride);
        const tree_k: []f16 = @alignCast(std.mem.bytesAsSlice(f16, scratch_bytes[tk_off..][0 .. @as(usize, self.max_tree_nodes) * kv_dim * @sizeOf(f16)]));
        const tree_v: []f16 = @alignCast(std.mem.bytesAsSlice(f16, scratch_bytes[tv_off..][0 .. @as(usize, self.max_tree_nodes) * kv_dim * @sizeOf(f16)]));

        // QK-Norm + NeoX RoPE + write new tree_k / tree_v slots (`slot_start .. total_slots`).
        for (0..m_u) |r| {
            const pos = positions[r];
            const slot = @as(usize, slot_start) + r;
            for (0..self.config.num_attention_heads) |qh| {
                cpuApplyHeadNormRope(
                    self.q_host[r * q_dim + qh * hd ..][0..hd],
                    layer.q_norm_host,
                    layer.qk_norm_dtype,
                    srt.rope_inv_freq,
                    pos,
                    self.config.rms_norm_eps,
                    null,
                );
            }
            for (0..self.config.num_key_value_heads) |kvh| {
                cpuApplyHeadNormRope(
                    self.k_host[r * kv_dim + kvh * hd ..][0..hd],
                    layer.k_norm_host,
                    layer.qk_norm_dtype,
                    srt.rope_inv_freq,
                    pos,
                    self.config.rms_norm_eps,
                    tree_k[slot * kv_dim + kvh * hd ..][0..hd],
                );
            }
            @memcpy(tree_v[slot * kv_dim ..][0..kv_dim], self.v_host[r * kv_dim ..][0..kv_dim]);
        }

        // Lock active committed IOSurface KV chunks read-only and run parallel GQA tree attention.
        var k_guards: [64]metal.KvTile.LockGuard = undefined;
        var v_guards: [64]metal.KvTile.LockGuard = undefined;
        var chunk_views: [64]CpuGqaChunkView = undefined;
        var locked_chunks: usize = 0;
        errdefer {
            for (0..locked_chunks) |ci| {
                v_guards[ci].release();
                k_guards[ci].release();
            }
        }
        for (0..active_chunks) |ci| {
            const pair = gpu_ane_exec.kvTileAt(self, l, ci);
            k_guards[ci] = try pair.k.lock(true);
            errdefer k_guards[ci].release();
            v_guards[ci] = try pair.v.lock(true);
            chunk_views[ci] = .{
                .k_f16 = k_guards[ci].f16Slice(),
                .v_f16 = v_guards[ci].f16Slice(),
                .k_row_stride_f16 = k_guards[ci].bytes_per_row / @sizeOf(f16),
                .v_row_stride_f16 = v_guards[ci].bytes_per_row / @sizeOf(f16),
            };
            locked_chunks += 1;
        }

        var attn_ctx: CpuGqaAttnCtx = .{
            .q_host = self.q_host,
            .attn_out_host = self.attn_out_host,
            .tree_k = tree_k,
            .tree_v = tree_v,
            .chunks = chunk_views[0..active_chunks],
            .ancestor_masks = slot_ancestor_masks,
            .slot_start = slot_start,
            .total_slots = total_slots,
            .kv_base_pos = kv_base_pos,
            .chunk_tokens = self.chunk_tokens,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .scale = attn_scale,
        };
        const attn_tasks: u32 = m * self.config.num_attention_heads;
        srt.dispatcher.parallelFor(attn_tasks, null, @ptrCast(&attn_ctx), cpuGqaAttnTask);

        while (locked_chunks > 0) {
            locked_chunks -= 1;
            try v_guards[locked_chunks].unlock();
            try k_guards[locked_chunks].unlock();
        }

        // If committing KV (`slot_start == 0`), write `tree_k[0..m]` & `tree_v[0..m]` directly
        // into the zero-copy IOSurface `KvTile`s (`row = kvh * chunk_tokens + slot_in_chunk`).
        if (commit_kv) {
            var off: usize = 0;
            while (off < m_u) {
                const pos0 = @as(usize, kv_base_pos) + off;
                const ci = pos0 / ct;
                if (ci < self.num_retired_chunks or ci - self.num_retired_chunks >= self.active_kv_chunks) {
                    return error.PositionOutOfRange;
                }
                const s_in_c = pos0 % ct;
                const take = @min(m_u - off, ct - s_in_c);
                const pair = gpu_ane_exec.kvTileAt(self, l, ci);
                var kg = try pair.k.lock(false);
                errdefer kg.release();
                var vg = try pair.v.lock(false);
                errdefer vg.release();
                const k_dst = kg.f16Slice();
                const v_dst = vg.f16Slice();
                const k_rs = kg.bytes_per_row / @sizeOf(f16);
                const v_rs = vg.bytes_per_row / @sizeOf(f16);
                for (0..take) |t_i| {
                    const src_slot = off + t_i;
                    for (0..self.config.num_key_value_heads) |kvh| {
                        const row_idx = kvh * ct + s_in_c + t_i;
                        @memcpy(k_dst[row_idx * k_rs ..][0..hd], tree_k[src_slot * kv_dim + kvh * hd ..][0..hd]);
                        @memcpy(v_dst[row_idx * v_rs ..][0..hd], tree_v[src_slot * kv_dim + kvh * hd ..][0..hd]);
                    }
                }
                try vg.unlock();
                try kg.unlock();
                off += take;
            }
        }

        // O projection + fused residual add (`x += o_proj(attn_out)`).
        for (0..m_u * h) |i| srt.x_res_f32[i] = @floatCast(self.x_host[i]);
        try runLinearSme2Ex(
            self,
            layer.o_proj,
            self.attn_out_host,
            srt.x_res_f32[0 .. m_u * h],
            std.mem.sliceAsBytes(self.x_host[0 .. m_u * h]),
            .f16,
            .add_residual,
            m,
            .non_temporal,
        );

        // Post-attention RMSNorm + fused SwiGLU FFN (`up` -> `gate * silu` -> `down + residual`).
        cpuRmsNorm(self.x_host, layer.post_attention_layernorm, self.x_norm_host, m_u, h, self.config.rms_norm_eps);

        try runLinearSme2Ex(
            self,
            layer.dense_up,
            self.x_norm_host,
            null,
            std.mem.sliceAsBytes(srt.dense_up_f32[0 .. m_u * inter]),
            .f32,
            .none,
            m,
            .non_temporal,
        );
        try runLinearSme2Ex(
            self,
            layer.dense_gate,
            self.x_norm_host,
            srt.dense_up_f32[0 .. m_u * inter],
            std.mem.sliceAsBytes(self.dense_act_host[0 .. m_u * inter]),
            .f16,
            .swiglu_gate_up,
            m,
            .non_temporal,
        );
        for (0..m_u * h) |i| srt.x_res_f32[i] = @floatCast(self.x_host[i]);
        try runLinearSme2Ex(
            self,
            layer.dense_down,
            self.dense_act_host,
            srt.x_res_f32[0 .. m_u * h],
            std.mem.sliceAsBytes(self.x_host[0 .. m_u * h]),
            .f16,
            .add_residual,
            m,
            .non_temporal,
        );
    }

    if (commit_kv) {
        self.seq_len = kv_base_pos + m;
    }
    if (top_k == 0) {
        return self.topk_host[0..0];
    }

    const out_rows: usize = if (logits_last_row_only) 1 else m_u;
    const row_off: usize = if (logits_last_row_only) m_u - 1 else 0;
    cpuRmsNorm(
        self.x_host[row_off * h ..],
        self.final_norm,
        self.x_norm_host,
        out_rows,
        h,
        self.config.rms_norm_eps,
    );

    const vocab: usize = self.config.vocab_size;
    const eff_k: usize = @min(@as(usize, top_k), moe.MAX_TOP_K);

    if (self.lm_head.layout == .sme2_panel64) {
        const pdt = self.lm_head.panelDType();
        const packed_w = self.lm_head.sme_packed.?;
        const ps = sme.panelStrideBytes(pdt, h) catch return error.InvalidArgument;
        const a_u16: []const u16 = if (pdt.activationIsBf16()) blk: {
            const dst = srt.x_act_u16_scratch[0 .. out_rows * h];
            for (0..out_rows * h) |i| {
                dst[i] = quant.f32ToBf16(@floatCast(self.x_norm_host[i]));
            }
            break :blk dst;
        } else @alignCast(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(self.x_norm_host[0 .. out_rows * h])));

        const chunk_panels: usize = 64; // 1024 vocab rows per SME2 strip
        const chunk_rows_cap: usize = chunk_panels * sme.PANEL_COLS;
        const total_panels = sme.panelCount(vocab);
        var chunk_buf: [attention.MAX_TREE_NODES * 1024]f32 = undefined;

        var row_states: [attention.MAX_TREE_NODES]LmHeadTileState = undefined;
        for (0..out_rows) |r| row_states[r] = .{};

        var p_off: usize = 0;
        while (p_off < total_panels) : (p_off += chunk_panels) {
            const p_cnt = @min(chunk_panels, total_panels - p_off);
            const v_start = p_off * sme.PANEL_COLS;
            const v_cnt = @min(p_cnt * sme.PANEL_COLS, vocab - v_start);
            const w_slice = packed_w[p_off * ps .. (p_off + p_cnt) * ps];
            const out_slice = chunk_buf[0 .. out_rows * v_cnt];
            try srt.dispatcher.gemmF32(.{
                .dtype = pdt,
                .param_kind = amfParamKindToSme(self.lm_head.param_kind),
                .cache_hint = .non_temporal,
            }, a_u16, w_slice, null, out_slice, out_rows, v_cnt, h);
            for (0..out_rows) |r| {
                const logits_r = out_slice[r * v_cnt ..][0..v_cnt];
                for (0..v_cnt) |j| {
                    updateLmState(&row_states[r], eff_k, @intCast(v_start + j), logits_r[j]);
                }
            }
        }
        _ = chunk_rows_cap;

        for (0..out_rows) |r| {
            const st = &row_states[r];
            const inv_sum: f32 = if (st.sum_exp > 0.0) 1.0 / st.sum_exp else 0.0;
            const log_sum: f32 = if (st.sum_exp > 0.0) @log(st.sum_exp) else 0.0;
            for (0..eff_k) |ki| {
                const logit = st.top_vals[ki];
                const valid = (ki < st.count and st.sum_exp > 0.0);
                const prob: f32 = if (valid) @exp(logit - st.max_val) * inv_sum else 0.0;
                const log_prob: f32 = if (valid) (logit - st.max_val - log_sum) else -std.math.inf(f32);
                self.topk_host[r * eff_k + ki] = .{
                    .token_id = if (ki < st.count) st.top_ids[ki] else 0,
                    .prob = prob,
                    .log_prob = log_prob,
                };
            }
        }
        return self.topk_host[0 .. out_rows * eff_k];
    }

    const groups = h / 64;
    var x_group_sums: [attention.MAX_TREE_NODES * 128]f32 = undefined;
    const split_even_odd = (self.lm_head.dtype == .q4_affine);
    for (0..out_rows) |r| {
        const x_row = self.x_norm_host[r * h ..][0..h];
        const dst_row = srt.x_f32_scratch[r * h ..][0..h];
        for (0..groups) |g| {
            var gs: f32 = 0.0;
            if (split_even_odd) {
                for (0..32) |j| {
                    const ve: f32 = @floatCast(x_row[g * 64 + 2 * j]);
                    const vo: f32 = @floatCast(x_row[g * 64 + 2 * j + 1]);
                    dst_row[g * 64 + j] = ve;
                    dst_row[g * 64 + 32 + j] = vo;
                    gs += ve + vo;
                }
            } else {
                for (0..64) |j| {
                    const vf: f32 = @floatCast(x_row[g * 64 + j]);
                    dst_row[g * 64 + j] = vf;
                    gs += vf;
                }
            }
            x_group_sums[r * groups + g] = gs;
        }
    }

    const num_tiles: usize = @min(LM_HEAD_MAX_TILES, @max(@as(usize, 1), (vocab + 2047) / 2048));
    const rows_per_tile: usize = (vocab + num_tiles - 1) / num_tiles;

    var lm_ctx: CpuLmHeadCtx = .{
        .lm_head = self.lm_head,
        .x_f32 = srt.x_f32_scratch[0 .. out_rows * h],
        .x_group_sums = x_group_sums[0 .. out_rows * groups],
        .tile_stats = srt.lm_tile_stats[0 .. num_tiles * out_rows],
        .out_rows = out_rows,
        .vocab_size = vocab,
        .hidden_dim = h,
        .top_k = eff_k,
        .rows_per_tile = rows_per_tile,
        .num_tiles = num_tiles,
    };
    srt.dispatcher.parallelFor(@intCast(num_tiles), null, @ptrCast(&lm_ctx), cpuLmHeadTask);

    // Merge per-tile online softmax & local top-K into `self.topk_host[0 .. out_rows * eff_k]`.
    for (0..out_rows) |r| {
        var g_max: f32 = -std.math.inf(f32);
        for (0..num_tiles) |ti| {
            const st = &srt.lm_tile_stats[ti * out_rows + r];
            if (st.max_val > g_max) g_max = st.max_val;
        }
        var g_sum: f32 = 0.0;
        var merged: LmHeadTileState = .{};
        for (0..num_tiles) |ti| {
            const st = &srt.lm_tile_stats[ti * out_rows + r];
            if (st.max_val > -std.math.inf(f32)) {
                g_sum += st.sum_exp * @exp(st.max_val - g_max);
            }
            for (0..st.count) |ki| {
                insertTopKLocal(&merged, eff_k, st.top_ids[ki], st.top_vals[ki]);
            }
        }
        const inv_sum: f32 = if (g_sum > 0.0) 1.0 / g_sum else 0.0;
        const log_sum: f32 = if (g_sum > 0.0) @log(g_sum) else 0.0;
        for (0..eff_k) |ki| {
            const logit = merged.top_vals[ki];
            const valid = (ki < merged.count and g_sum > 0.0);
            const prob: f32 = if (valid) @exp(logit - g_max) * inv_sum else 0.0;
            const log_prob: f32 = if (valid) (logit - g_max - log_sum) else -std.math.inf(f32);
            self.topk_host[r * eff_k + ki] = .{
                .token_id = if (ki < merged.count) merged.top_ids[ki] else 0,
                .prob = prob,
                .log_prob = log_prob,
            };
        }
    }
    return self.topk_host[0 .. out_rows * eff_k];
}

// -----------------------------------------------------------------------
// G6 + A1 Hybrid ANE/GPU Wavefront Prefill (ADR-0010)
// -----------------------------------------------------------------------

fn extractRouterLayerFoldedF32(
    self: *const Qwen3Model,
    allocator: std.mem.Allocator,
    layer_idx: usize,
    out_f32: []f32,
) LoadError!void {
    const layer = self.layers[layer_idx];
    const shard_bytes = self.shards[layer.shard_idx].arena.bytes();
    const n_exp: usize = self.config.num_experts;
    const h: usize = self.config.hidden_size;

    const ln_f32 = try allocator.alloc(f32, h);
    defer allocator.free(ln_f32);
    const ln_off: usize = @intCast(layer.post_attention_layernorm.binding.offset);
    const raw_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, shard_bytes[ln_off .. ln_off + h * 2]));
    for (0..h) |c| ln_f32[c] = quant.floatBitsToF32(layer.post_attention_layernorm.dtype, raw_u16[c]);

    if (layer.router_layout == .sme2_panel64) {
        const tmp = try allocator.alloc(f16, n_exp * h);
        defer allocator.free(tmp);
        try unpackPanel64ToF16(
            layer.router_panel_dtype orelse return error.UnexpectedTensorDType,
            amfParamKindToSme(layer.router_param_kind),
            layer.router_sme_packed.?,
            n_exp,
            h,
            tmp,
        );
        for (0..n_exp) |e| {
            for (0..h) |c| out_f32[e * h + c] = @as(f32, @floatCast(tmp[e * h + c])) * ln_f32[c];
        }
        return;
    }

    switch (layer.router) {
        .weights => |rw| {
            const r_off: usize = @intCast(rw.binding.offset);
            switch (rw.dtype) {
                .f16 => {
                    const src: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, shard_bytes[r_off .. r_off + n_exp * h * 2]));
                    for (0..n_exp) |e| {
                        for (0..h) |c| out_f32[e * h + c] = @as(f32, @floatCast(src[e * h + c])) * ln_f32[c];
                    }
                },
                .bf16 => {
                    const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, shard_bytes[r_off .. r_off + n_exp * h * 2]));
                    for (0..n_exp) |e| {
                        for (0..h) |c| out_f32[e * h + c] = quant.bf16ToF32(src[e * h + c]) * ln_f32[c];
                    }
                },
                .f32 => {
                    const src: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, shard_bytes[r_off .. r_off + n_exp * h * 4]));
                    for (0..n_exp) |e| {
                        for (0..h) |c| out_f32[e * h + c] = src[e * h + c] * ln_f32[c];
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
            const tmp = try self.extractLinearWeightsF16(allocator, layer.shard_idx, w_lin);
            defer allocator.free(tmp);
            for (0..n_exp) |e| {
                for (0..h) |c| out_f32[e * h + c] = @as(f32, @floatCast(tmp[e * h + c])) * ln_f32[c];
            }
        },
        .quant_format => return error.InvalidConfig,
        .logits => return error.InvalidConfig,
    }
}

fn calibrateSmeRouter(self: *Qwen3Model, srt: *SmeRuntime, any_sampled_sme2: bool) StepError!void {
    const cal_m: usize = @min(@as(usize, self.max_tree_nodes), 8);
    var cal_tokens: [8]u32 = undefined;
    for (0..cal_m) |i| {
        cal_tokens[i] = @intCast((i * 13 + 1) % self.config.vocab_size);
    }
    var cal_bs: [8 * MAX_EXPERT_PRED_LAYERS]tree_mod.ExpertBitset = undefined;

    // Warmup + 3 timed reps on L2-resident SME2 router bank.
    _ = try self.predictMoEExpertsForTokensSme2(cal_tokens[0..cal_m], &cal_bs);
    var sme_times: [3]u64 = undefined;
    for (0..3) |rep| {
        const t0 = vmstat.nowNs() catch 0;
        _ = try self.predictMoEExpertsForTokensSme2(cal_tokens[0..cal_m], &cal_bs);
        const t1 = vmstat.nowNs() catch t0;
        sme_times[rep] = t1 -| t0;
    }
    std.mem.sort(u64, &sme_times, {}, comptime std.sort.asc(u64));
    srt.router_pred_sme2_us = @as(f64, @floatFromInt(sme_times[1])) / 1_000.0;

    if (srt.router_bank_single_owner) {
        srt.router_pred_gpu_us = 0.0;
        srt.router_pred_backend = .sme2_single_owner;
        return;
    }
    if (any_sampled_sme2) {
        srt.router_pred_gpu_us = 0.0;
        srt.router_pred_backend = .sme2;
        return;
    }

    // Measure GPU baseline for telemetry & `auto` startup gate (`C13`).
    _ = try self.predictMoEExpertsForTokensGpu(cal_tokens[0..cal_m], &cal_bs);
    var gpu_times: [3]u64 = undefined;
    for (0..3) |rep| {
        const t0 = vmstat.nowNs() catch 0;
        _ = try self.predictMoEExpertsForTokensGpu(cal_tokens[0..cal_m], &cal_bs);
        const t1 = vmstat.nowNs() catch t0;
        gpu_times[rep] = t1 -| t0;
    }
    std.mem.sort(u64, &gpu_times, {}, comptime std.sort.asc(u64));
    srt.router_pred_gpu_us = @as(f64, @floatFromInt(gpu_times[1])) / 1_000.0;

    srt.router_pred_backend = switch (self.sme_router_mode) {
        .sme2 => .sme2,
        .gpu => .gpu,
        .auto => if (srt.router_pred_sme2_us <= srt.router_pred_gpu_us) .sme2 else .gpu,
    };
}

pub fn initSmeRuntime(self: *Qwen3Model, allocator: std.mem.Allocator) LoadError!void {
    if (self.sme_rt != null) return;
    const caps = try sme.SmeCaps.probe();
    if (self.sme_router_mode == .sme2 and !caps.supportsSme2() and !self.has_sme2_weights) {
        return error.Sme2Unsupported;
    }

    const is_moe = (self.config.arch == .qwen3_moe);
    const sampled: u32 = if (is_moe) @min(self.config.num_hidden_layers, MAX_EXPERT_PRED_LAYERS) else 0;
    const h: usize = self.config.hidden_size;
    const can_sme_router_pred = is_moe and self.max_tree_nodes > 1 and (h % sme.GROUP_SIZE) == 0 and sampled > 0;

    var all_sampled_sme2 = can_sme_router_pred;
    var any_sampled_sme2 = false;
    if (can_sme_router_pred) {
        for (0..sampled) |s| {
            const l_idx: usize = if (sampled == self.layers.len)
                s
            else
                (s * (self.layers.len - 1)) / (sampled - 1);
            if (self.layers[l_idx].router_layout == .sme2_panel64) {
                any_sampled_sme2 = true;
            } else {
                all_sampled_sme2 = false;
            }
        }
    }

    const want_router_pred = can_sme_router_pred and
        (all_sampled_sme2 or (self.sme_router_mode != .gpu and caps.supportsSme2()));
    if (!self.has_sme2_weights and !want_router_pred) return;

    const q_dim: usize = self.config.qDim();
    const max_k: usize = @max(h, @max(q_dim, @max(self.config.intermediate_size, self.config.moe_intermediate_size)));
    const m_cap: usize = self.max_tree_nodes;

    const srt = try allocator.create(SmeRuntime);
    errdefer allocator.destroy(srt);

    var dispatcher = try sme.SmeDispatcher.init(allocator, .{
        .a_pack_u16_cap = 32 * @max(max_k, sme.GROUP_SIZE),
        .x_sums_f32_cap = @max(@as(usize, 64), 4 * (@max(max_k, sme.GROUP_SIZE) / sme.GROUP_SIZE)),
    });
    errdefer dispatcher.deinit();

    const x_f32_scratch = try allocator.alloc(f32, m_cap * h);
    errdefer allocator.free(x_f32_scratch);

    const x_act_u16_scratch = try allocator.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), m_cap * max_k);
    errdefer allocator.free(x_act_u16_scratch);

    const router_logits_f32: []align(sme.SVL_BYTES) f32 = if (is_moe)
        try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m_cap * @max(@as(usize, 1), @as(usize, sampled)) * self.config.num_experts)
    else
        &.{};
    errdefer if (router_logits_f32.len > 0) allocator.free(router_logits_f32);

    var any_sme2_experts = false;
    for (self.layers) |layer| {
        if (layer.expert_layout == .sme2_panel64) {
            any_sme2_experts = true;
            break;
        }
    }
    const moe_inter: usize = self.config.moe_intermediate_size;
    const expert_up_f32: []align(sme.SVL_BYTES) f32 = if (any_sme2_experts)
        try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m_cap * moe_inter)
    else
        &.{};
    errdefer if (expert_up_f32.len > 0) allocator.free(expert_up_f32);

    const expert_inter_u16: []align(sme.SVL_BYTES) u16 = if (any_sme2_experts)
        try allocator.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), m_cap * moe_inter)
    else
        &.{};
    errdefer if (expert_inter_u16.len > 0) allocator.free(expert_inter_u16);

    const expert_down_f32: []align(sme.SVL_BYTES) f32 = if (any_sme2_experts)
        try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m_cap * h)
    else
        &.{};
    errdefer if (expert_down_f32.len > 0) allocator.free(expert_down_f32);

    const expert_acc_f32: []align(sme.SVL_BYTES) f32 = if (any_sme2_experts)
        try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m_cap * h)
    else
        &.{};
    errdefer if (expert_acc_f32.len > 0) allocator.free(expert_acc_f32);

    var all_dense_sme2 = (self.config.arch == .qwen3_dense and
        self.max_tree_nodes > 1 and
        self.embed.layout == .row_major and
        self.layers.len > 0 and
        self.config.head_dim <= 256 and
        (self.config.head_dim % 2) == 0);
    if (all_dense_sme2) {
        for (self.layers) |layer| {
            if (layer.q_proj.layout != .sme2_panel64 or
                layer.k_proj.layout != .sme2_panel64 or
                layer.v_proj.layout != .sme2_panel64 or
                layer.o_proj.layout != .sme2_panel64 or
                layer.dense_gate.layout != .sme2_panel64 or
                layer.dense_up.layout != .sme2_panel64 or
                layer.dense_down.layout != .sme2_panel64)
            {
                all_dense_sme2 = false;
                break;
            }
        }
    }
    const dense_inter: usize = self.config.intermediate_size;
    const dense_up_f32: []align(sme.SVL_BYTES) f32 = if (all_dense_sme2)
        try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m_cap * dense_inter)
    else
        &.{};
    errdefer if (dense_up_f32.len > 0) allocator.free(dense_up_f32);

    const x_res_f32: []align(sme.SVL_BYTES) f32 = if (all_dense_sme2)
        try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m_cap * h)
    else
        &.{};
    errdefer if (x_res_f32.len > 0) allocator.free(x_res_f32);

    const rope_inv_freq: []f32 = if (all_dense_sme2) blk: {
        const half_dim: usize = self.config.head_dim / 2;
        const buf = try allocator.alloc(f32, half_dim);
        const log_theta: f32 = @log(self.config.rope_theta);
        const inv_d: f32 = 2.0 / @as(f32, @floatFromInt(self.config.head_dim));
        for (0..half_dim) |j| {
            buf[j] = @exp(-log_theta * (@as(f32, @floatFromInt(j)) * inv_d));
        }
        break :blk buf;
    } else &.{};
    errdefer if (rope_inv_freq.len > 0) allocator.free(rope_inv_freq);

    const lm_tile_stats: []LmHeadTileState = if (all_dense_sme2)
        try allocator.alloc(LmHeadTileState, LM_HEAD_MAX_TILES * m_cap)
    else
        &.{};
    errdefer if (lm_tile_stats.len > 0) allocator.free(lm_tile_stats);

    // Optional L2-resident folded router bank (`<= 8 MiB`) when `.amf` routers are
    // `row_major`. Single-owner `sme2_panel64` routers consume ZERO extra bytes.
    var bank_arena: ?arena_mod.WiredArena = null;
    errdefer if (bank_arena) |*a| a.deinit();
    var bank_packed: []const u8 = &.{};
    var bank_dtype: sme.PanelDType = .bf16;
    var bank_arena_added: u64 = 0;

    if (want_router_pred and !all_sampled_sme2) {
        const total_n: usize = @as(usize, sampled) * self.config.num_experts;
        const payload_bytes = try sme.packedBlobBytes(.bf16, total_n, h);
        const l2_bank_cap: usize = 8 * 1024 * 1024;
        if (payload_bytes <= l2_bank_cap) {
            const arena_bytes = try page.alignUp(payload_bytes);
            const rem_limit = self.wired_budget_bytes -| self.total_wired_bytes;
            if (arena_bytes <= rem_limit) {
                const rem_budget: budget_mod.Budget = .{
                    .limit_bytes = rem_limit,
                    .binding_limit = .configured_cap,
                    .raw_limit_bytes = rem_limit,
                };
                var ba = try arena_mod.WiredArena.init(arena_bytes, rem_budget);
                errdefer ba.deinit();

                const folded_f32 = try allocator.alloc(f32, total_n * h);
                defer allocator.free(folded_f32);
                const layer_elems = @as(usize, self.config.num_experts) * h;
                for (0..sampled) |s| {
                    const l_idx: usize = if (sampled == self.layers.len)
                        s
                    else
                        (s * (self.layers.len - 1)) / (sampled - 1);
                    try extractRouterLayerFoldedF32(self, allocator, l_idx, folded_f32[s * layer_elems ..][0..layer_elems]);
                }

                var max_abs: f32 = 0.0;
                for (folded_f32) |v| {
                    const av = @abs(v);
                    if (av > max_abs) max_abs = av;
                }
                bank_dtype = if (caps.has_sme_f16f32 and max_abs <= 32768.0) .f16 else .bf16;

                const dst = try ba.allocAligned(payload_bytes, sme.SVL_BYTES);
                try sme.packDenseFromF32Panel64(bank_dtype, folded_f32, total_n, h, dst);
                bank_packed = dst;
                bank_arena = ba;
                bank_arena_added = arena_bytes;
            }
        }
    }

    srt.* = .{
        .dispatcher = dispatcher,
        .x_f32_scratch = x_f32_scratch,
        .x_act_u16_scratch = x_act_u16_scratch,
        .router_logits_f32 = router_logits_f32,
        .expert_up_f32 = expert_up_f32,
        .expert_inter_u16 = expert_inter_u16,
        .expert_down_f32 = expert_down_f32,
        .expert_acc_f32 = expert_acc_f32,
        .dense_up_f32 = dense_up_f32,
        .x_res_f32 = x_res_f32,
        .rope_inv_freq = rope_inv_freq,
        .lm_tile_stats = lm_tile_stats,
        .router_bank_arena = bank_arena,
        .router_bank_packed = bank_packed,
        .router_bank_dtype = bank_dtype,
        .router_bank_sampled = if (want_router_pred) sampled else 0,
        .router_bank_single_owner = all_sampled_sme2,
        .router_pred_backend = if (all_sampled_sme2) .sme2_single_owner else .gpu,
        .router_pred_sme2_us = 0.0,
        .router_pred_gpu_us = 0.0,
    };
    // Ownership transferred into `srt`; clear local errdefer handle.
    bank_arena = null;
    self.sme_rt = srt;
    self.has_pure_cpu_sme2_dense = all_dense_sme2;
    self.total_wired_bytes += bank_arena_added;

    if (want_router_pred and (all_sampled_sme2 or srt.router_bank_packed.len > 0)) {
        calibrateSmeRouter(self, srt, any_sampled_sme2) catch return error.SmeCalibrationFailed;
        if (srt.router_pred_backend == .gpu) {
            if (srt.router_bank_arena) |*a| {
                const reclaimed: u64 = a.bytes().len;
                a.deinit();
                srt.router_bank_arena = null;
                srt.router_bank_packed = &.{};
                self.total_wired_bytes -|= reclaimed;
            }
        }
    }
}

pub fn weightDTypeToPanelDType(wdt: quant.WeightDType) sme.PanelDType {
    return switch (wdt) {
        .f16 => .f16,
        .bf16 => .bf16,
        .q4_affine => .q4_affine,
        .q3_affine => .q3_affine,
        .q2_affine => .q2_affine,
    };
}

pub fn amfDTypeToPanelDType(dt: amf.DType) LoadError!sme.PanelDType {
    return sme.panelDTypeFromAmf(dt) catch return error.UnexpectedTensorDType;
}

pub fn amfParamKindToSme(pk: amf.QuantParamKind) sme.QuantParamKind {
    return switch (pk) {
        .affine_scale_bias => .affine_scale_bias,
        .lut16_codebook => .lut16_codebook,
    };
}

/// Startup-only unpacker from `sme2_panel64` `[n, k]` into row-major `[]f16`
/// (used by optional ANE / hybrid prefill startup extractors).
pub fn unpackPanel64ToF16(
    dtype: sme.PanelDType,
    param_kind: sme.QuantParamKind,
    w_packed: []const u8,
    n: usize,
    k: usize,
    out: []f16,
) LoadError!void {
    const need = try sme.packedBlobBytes(dtype, n, k);
    if (w_packed.len < need or out.len < n * k) return error.UnexpectedTensorShape;
    const panels = sme.panelCount(n);
    const groups = k / sme.GROUP_SIZE;
    const g_bytes = sme.groupBytes(dtype);
    const ps = groups * g_bytes;

    for (0..panels) |p| {
        const col_base = p * sme.PANEL_COLS;
        const valid_cols = @min(sme.PANEL_COLS, n -| col_base);
        for (0..groups) |g| {
            const grp = w_packed[p * ps + g * g_bytes ..][0..g_bytes];
            const k_base = g * sme.GROUP_SIZE;
            switch (dtype) {
                .f16, .bf16 => {
                    const w_dt: quant.FloatDType = if (dtype == .bf16) .bf16 else .f16;
                    for (0..32) |kp| {
                        const c_off = kp * 64;
                        for (0..valid_cols) |c| {
                            const row = col_base + c;
                            const b0 = std.mem.readInt(u16, grp[c_off + c * 4 + 0 ..][0..2], .little);
                            const b1 = std.mem.readInt(u16, grp[c_off + c * 4 + 2 ..][0..2], .little);
                            out[row * k + k_base + 2 * kp] = @floatCast(quant.floatBitsToF32(w_dt, b0));
                            out[row * k + k_base + 2 * kp + 1] = @floatCast(quant.floatBitsToF32(w_dt, b1));
                        }
                    }
                },
                .q4_affine, .q3_affine, .q2_affine => {
                    var scales: [sme.PANEL_COLS]f32 = undefined;
                    var biases: [sme.PANEL_COLS]f32 = undefined;
                    var lut: [16]f32 = undefined;
                    for (0..16) |idx| {
                        const h_bits = std.mem.readInt(u16, grp[idx * 4 ..][0..2], .little);
                        const v: f32 = @floatCast(@as(f16, @bitCast(h_bits)));
                        scales[idx] = v;
                        lut[idx] = v;
                    }
                    for (0..sme.PANEL_COLS) |c| {
                        const b_bits = std.mem.readInt(u16, grp[64 + c * 4 ..][0..2], .little);
                        biases[c] = @floatCast(@as(f16, @bitCast(b_bits)));
                    }
                    const codes = grp[sme.QUANT_HEADER_BYTES..];
                    switch (dtype) {
                        .q4_affine => {
                            for (0..32) |kp| {
                                for (0..valid_cols) |c| {
                                    const row = col_base + c;
                                    const byte = codes[kp * 16 + c];
                                    const q0 = byte & 0x0F;
                                    const q1 = byte >> 4;
                                    const w0 = if (param_kind == .affine_scale_bias) @as(f32, @floatFromInt(q0)) * scales[c] + biases[c] else lut[q0] + biases[c];
                                    const w1 = if (param_kind == .affine_scale_bias) @as(f32, @floatFromInt(q1)) * scales[c] + biases[c] else lut[q1] + biases[c];
                                    out[row * k + k_base + 2 * kp] = @floatCast(w0);
                                    out[row * k + k_base + 2 * kp + 1] = @floatCast(w1);
                                }
                            }
                        },
                        .q3_affine => {
                            for (0..2) |half| {
                                const h_off = half * 192;
                                var quads: [4][64]u8 = undefined;
                                for (0..64) |i| {
                                    const b0 = codes[h_off + 0 + i];
                                    const b1 = codes[h_off + 64 + i];
                                    const b2 = codes[h_off + 128 + i];
                                    quads[0][i] = b0 & 0x77;
                                    quads[1][i] = b1 & 0x77;
                                    quads[2][i] = b2 & 0x77;
                                    quads[3][i] = ((b0 & 0x88) >> 3) | ((b1 & 0x88) >> 2) | ((b2 & 0x88) >> 1);
                                }
                                for (0..4) |q| {
                                    for (0..4) |kp_sub| {
                                        const kp = half * 16 + q * 4 + kp_sub;
                                        for (0..valid_cols) |c| {
                                            const row = col_base + c;
                                            const byte = quads[q][kp_sub * 16 + c];
                                            const q0 = byte & 0x07;
                                            const q1 = (byte >> 4) & 0x07;
                                            const w0 = if (param_kind == .affine_scale_bias) @as(f32, @floatFromInt(q0)) * scales[c] + biases[c] else lut[q0] + biases[c];
                                            const w1 = if (param_kind == .affine_scale_bias) @as(f32, @floatFromInt(q1)) * scales[c] + biases[c] else lut[q1] + biases[c];
                                            out[row * k + k_base + 2 * kp] = @floatCast(w0);
                                            out[row * k + k_base + 2 * kp + 1] = @floatCast(w1);
                                        }
                                    }
                                }
                            }
                        },
                        .q2_affine => {
                            for (0..32) |kp| {
                                for (0..8) |b| {
                                    const byte = codes[kp * 8 + b];
                                    const c0 = 2 * b;
                                    const c1 = c0 + 1;
                                    if (c0 < valid_cols) {
                                        const row0 = col_base + c0;
                                        const q00 = byte & 0x03;
                                        const q01 = (byte >> 2) & 0x03;
                                        const w00 = if (param_kind == .affine_scale_bias) @as(f32, @floatFromInt(q00)) * scales[c0] + biases[c0] else lut[q00] + biases[c0];
                                        const w01 = if (param_kind == .affine_scale_bias) @as(f32, @floatFromInt(q01)) * scales[c0] + biases[c0] else lut[q01] + biases[c0];
                                        out[row0 * k + k_base + 2 * kp] = @floatCast(w00);
                                        out[row0 * k + k_base + 2 * kp + 1] = @floatCast(w01);
                                    }
                                    if (c1 < valid_cols) {
                                        const row1 = col_base + c1;
                                        const q10 = (byte >> 4) & 0x03;
                                        const q11 = (byte >> 6) & 0x03;
                                        const w10 = if (param_kind == .affine_scale_bias) @as(f32, @floatFromInt(q10)) * scales[c1] + biases[c1] else lut[q10] + biases[c1];
                                        const w11 = if (param_kind == .affine_scale_bias) @as(f32, @floatFromInt(q11)) * scales[c1] + biases[c1] else lut[q11] + biases[c1];
                                        out[row1 * k + k_base + 2 * kp] = @floatCast(w10);
                                        out[row1 * k + k_base + 2 * kp + 1] = @floatCast(w11);
                                    }
                                }
                            }
                        },
                        else => unreachable,
                    }
                },
                else => return error.UnexpectedTensorDType,
            }
        }
    }
}

pub const RepackTargets = enum { routers, all_linear };

pub fn repackAmfBytesToSme2(
    allocator: std.mem.Allocator,
    src_bytes: []const u8,
    targets: RepackTargets,
    mark_cold_expert_from: ?u16,
) ![]u8 {
    var parsed = try amf.Parsed.parseBytes(allocator, src_bytes);
    defer parsed.deinit(allocator);

    const n_entries = parsed.entries.len;
    const new_entries = try allocator.alloc(amf.TensorEntry, n_entries);
    defer allocator.free(new_entries);
    const payloads = try allocator.alloc([]u8, n_entries);
    var built: usize = 0;
    defer {
        for (0..built) |i| allocator.free(payloads[i]);
        allocator.free(payloads);
    }

    for (parsed.entries, 0..) |e, i| {
        var ne = e;
        const kind = try e.tensorKind();
        const dt = try e.dataType();
        const should_pack: bool = switch (targets) {
            .routers => kind == .router,
            .all_linear => switch (kind) {
                .router, .dense, .hot_expert, .cold_expert, .lm_head, .shared_expert, .loop_adapter => true,
                .embedding, .norm, .sparse_table, .metadata => false,
            },
        };
        if (mark_cold_expert_from) |cold_from| {
            if (kind == .hot_expert and e.expert != amf.NO_EXPERT and e.expert >= cold_from) {
                ne.kind = @backingInt(amf.TensorKind.cold_expert);
            }
        }

        const src_off: usize = @intCast(e.blob_offset);
        const src_len: usize = @intCast(e.blob_bytes);
        const src_blob = src_bytes[src_off .. src_off + src_len];

        if (should_pack and e.rank == 2 and dt != .f32 and dt != .u32) {
            const n: usize = e.shape[0];
            const k: usize = e.shape[1];
            const pdt = try amfDTypeToPanelDType(dt);
            const packed_len = try sme.packedBlobBytes(pdt, n, k);
            const aligned_len = try page.alignUp(packed_len);
            const dst = try allocator.alloc(u8, aligned_len);
            @memset(dst, 0);
            switch (dt) {
                .f16, .bf16 => {
                    const src_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, src_blob[0 .. n * k * 2]));
                    try sme.packDensePanel64(pdt, src_u16, n, k, dst[0..packed_len]);
                },
                .q4_affine => {
                    const sb_off: usize = @intCast(e.params_offset);
                    const sb_len: usize = @intCast(e.params_bytes);
                    const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, src_blob[sb_off .. sb_off + sb_len]));
                    try sme.packMlxQuantPanel64(.q4, src_blob[0..@intCast(e.data_bytes)], sbs, n, k, dst[0..packed_len]);
                },
                .q3_affine => {
                    const sb_off: usize = @intCast(e.params_offset);
                    const sb_len: usize = @intCast(e.params_bytes);
                    const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, src_blob[sb_off .. sb_off + sb_len]));
                    try sme.packMlxQuantPanel64(.q3, src_blob[0..@intCast(e.data_bytes)], sbs, n, k, dst[0..packed_len]);
                },
                .q2_affine => {
                    const sb_off: usize = @intCast(e.params_offset);
                    const sb_len: usize = @intCast(e.params_bytes);
                    const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, src_blob[sb_off .. sb_off + sb_len]));
                    try sme.packMlxQuantPanel64(.q2, src_blob[0..@intCast(e.data_bytes)], sbs, n, k, dst[0..packed_len]);
                },
                else => unreachable,
            }
            ne.setLayoutAndParamKind(.sme2_panel64, .affine_scale_bias);
            ne.data_bytes = packed_len;
            ne.params_offset = 0;
            ne.params_bytes = 0;
            ne.blob_bytes = aligned_len;
            ne.blob_crc32 = std.hash.Crc32.hash(dst);
            payloads[i] = dst;
        } else {
            const dst = try allocator.dupe(u8, src_blob);
            ne.blob_crc32 = std.hash.Crc32.hash(dst);
            payloads[i] = dst;
        }
        new_entries[i] = ne;
        built += 1;
    }

    const dir_raw_bytes: u64 = @as(u64, n_entries) * @sizeOf(amf.TensorEntry);
    const dir_page_bytes: u64 = try page.alignUp(@intCast(dir_raw_bytes));
    const dir_off: u64 = page.APPLE_PAGE_SIZE;
    const blobs_start: u64 = dir_off + dir_page_bytes;

    var cur_off: u64 = blobs_start;
    for (new_entries, 0..) |*ne, i| {
        ne.blob_offset = cur_off;
        ne.blob_bytes = payloads[i].len;
        cur_off += payloads[i].len;
    }

    const out = try allocator.alloc(u8, @intCast(cur_off));
    @memset(out, 0);
    for (new_entries, 0..) |ne, i| {
        const off: usize = @intCast(ne.blob_offset);
        @memcpy(out[off .. off + payloads[i].len], payloads[i]);
    }
    const dir_slice = std.mem.sliceAsBytes(new_entries);
    @memcpy(out[@intCast(dir_off)..@intCast(dir_off + dir_raw_bytes)], dir_slice);

    var hdr = parsed.header;
    hdr.directory_offset = dir_off;
    hdr.directory_bytes = dir_page_bytes;
    hdr.directory_crc32 = std.hash.Crc32.hash(dir_slice);
    hdr.header_crc32 = amf.computeHeaderCrc32(&hdr);
    @memcpy(out[0..@sizeOf(amf.Header)], std.mem.asBytes(&hdr));
    return out;
}
