//! Wide GPU prefill execution (`prefillChunk`, `prefillChunkWithOptions`, `prefillWideChunk`, `execLayerWide`).

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const quant = @import("../../quant/spec.zig");
const dequant = @import("../../gpu/dequant.zig");
const quant_formats = @import("../../gpu/quant_formats.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const cache_mod = @import("../../storage/cache.zig");
const ple_mod = @import("../../storage/ple.zig");
const qwen3 = @import("../qwen3.zig");
const lora = @import("../lora.zig");

const model_types_mod = @import("model_types.zig");

const GraphStepError = model_types_mod.GraphStepError;
const GraphLayerWeights = model_types_mod.GraphLayerWeights;
const PleRuntime = model_types_mod.PleRuntime;
const ColdRuntime = model_types_mod.ColdRuntime;
const GraphModel = model_types_mod.GraphModel;
const WIDE_FRAME_DISPATCH_FLUSH_LIMIT = GraphModel.WIDE_FRAME_DISPATCH_FLUSH_LIMIT;
pub fn usesWideGpuPrefill(self: *const GraphModel) bool {
    return self.m82 == null and
        self.gpu_prefill_mode == .wide and
        self.wide_prefill_max_tokens > 0 and
        self.supports_wide_prefill and
        (self.cold_rt == null or self.effective_max_loops <= 1) and
        self.adapter_rt == null and
        !self.enable_loop_early_exit;
}

pub fn prefillChunkCap(self: *const GraphModel) u32 {
    if (self.usesWideGpuPrefill()) {
        return if (self.retired_kv_pool != null)
            @min(self.wide_prefill_max_tokens, self.retire_chunk_tokens)
        else
            self.wide_prefill_max_tokens;
    }
    return @max(@as(u32, 1), self.max_tree_nodes);
}

// -----------------------------------------------------------------------
// Public Inference Entrypoints: Prefill, Decode, VerifyTree, CommitTree, DraftShallow
// -----------------------------------------------------------------------

/// Batched prompt prefill across `tokens` starting at `start_pos`:
/// uses wide-chunk GPU prefill (`G15` + `P0-B1` tail pruning) when
/// `gpu_prefill_mode == .wide`, or legacy `<= max_tree_nodes` chunked
/// `verifyTree`-style prefill when `.tree64`.
pub fn prefillChunk(
    self: *GraphModel,
    tokens: []const u32,
    start_pos: u32,
    compute_logits: bool,
) GraphStepError!u32 {
    return self.prefillChunkWithOptions(tokens, start_pos, .{
        .compute_logits = compute_logits,
        .preserve_all_top_hidden = self.enable_feature_taps or self.compute_all_logits,
    });
}

pub fn waitWithTimeoutDrain(self: *GraphModel, sig: u64) metal.Error!void {
    self.compute.wait(sig, self.timeout_ms) catch |err| {
        if (err == error.Timeout) {
            const drain_ms: u64 = @max(self.timeout_ms, 5_000);
            self.compute.wait(sig, drain_ms) catch |drain_err| {
                self.gpu_timeout_drain_failures += 1;
                self.last_gpu_drain_error = drain_err;
            };
        }
        return err;
    };
}

pub fn estimateWideLayerDispatches(self: *const GraphModel, l: usize, m: u32) u32 {
    var est: u32 = 48;
    if (self.hasActiveLora()) {
        if (self.lora_registry) |reg| {
            if (reg.adapterAt(self.active_lora_slot)) |adp| {
                if (adp.layerAdapters(l)) |la| {
                    const targets: u32 = @popCount(la.target_mask);
                    const ws_rows: u32 = if (self.lora_ws) |ws| @max(ws.max_rows, 1) else 64;
                    const chunks: u32 = (m + ws_rows - 1) / ws_rows;
                    est += targets * chunks * 2;
                }
            }
        }
    }
    return est;
}

pub fn maybeFlushWideFrame(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    frame_active: *bool,
    est_dispatches: *u32,
    next_layer_est: u32,
) GraphStepError!void {
    if (est_dispatches.* > 0 and est_dispatches.* + next_layer_est >= WIDE_FRAME_DISPATCH_FLUSH_LIMIT) {
        const flush_sig = try frame.commit();
        frame_active.* = false;
        try self.waitWithTimeoutDrain(flush_sig);
        self.releasePendingColdPins();
        frame.* = try self.compute.beginFrame(self.timeout_ms);
        frame_active.* = true;
        self.beginLoraFrame(frame.slot);
        est_dispatches.* = 0;
    }
}

pub fn prefillChunkWithOptions(
    self: *GraphModel,
    tokens: []const u32,
    start_pos: u32,
    opts: qwen3.PrefillChunkOptions,
) GraphStepError!u32 {
    if (tokens.len == 0) return error.InvalidBatchSize;
    if (@as(u64, start_pos) + tokens.len > self.max_seq_len) return error.SequenceFull;
    for (tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }

    if (self.usesWideGpuPrefill()) {
        const cap: usize = self.prefillChunkCap();
        var offset: usize = 0;
        var last_argmax: u32 = 0;
        while (offset < tokens.len) {
            const take: usize = @min(cap, tokens.len - offset);
            const cur_base: u32 = start_pos + @as(u32, @intCast(offset));
            const is_last_chunk = (offset + take == tokens.len);
            last_argmax = try self.prefillWideChunk(
                tokens[offset .. offset + take],
                cur_base,
                is_last_chunk,
                opts.compute_logits and is_last_chunk,
                opts.preserve_all_top_hidden,
            );
            offset += take;
        }
        return last_argmax;
    }

    const chunk_cap: usize = @max(@as(usize, 1), @as(usize, self.max_tree_nodes));
    var offset: usize = 0;
    var last_argmax: u32 = 0;
    while (offset < tokens.len) {
        const take: usize = @min(chunk_cap, tokens.len - offset);
        const cur_base: u32 = start_pos + @as(u32, @intCast(offset));
        const is_last_chunk = (offset + take == tokens.len);

        var pos_buf: [hybrid.MAX_TREE_NODES]u32 = undefined;
        var mask_buf: [hybrid.MAX_TREE_NODES]u64 = undefined;
        var accept_nodes: [hybrid.MAX_TREE_NODES]u16 = undefined;
        for (0..take) |i| {
            pos_buf[i] = cur_base + @as(u32, @intCast(i));
            // Causal chain within the chunk: node `i` attends to `0..=i`.
            mask_buf[i] = if (i == 63) std.math.maxInt(u64) else ((@as(u64, 1) << @intCast(i + 1)) - 1);
            accept_nodes[i] = @intCast(i);
        }

        if (self.config.isCausalEncDec()) {
            // CED Phase 1 (`tree64` path): execute ONLY causal encoder layers `[0 .. N_enc)`.
            _ = try self.runForwardInternalEx(
                tokens[offset .. offset + take],
                pos_buf[0..take],
                mask_buf[0..take],
                cur_base,
                self.effective_max_loops,
                false,
                0,
                null,
                true,
                null,
                null,
                .ced_encoder_only,
                null,
            );
            if (self.ced_bridge != null) {
                try self.projectCedEncoderToDecoderKv(cur_base, @intCast(take), false);
                for (0..take) |i| {
                    self.token_history[cur_base + @as(u32, @intCast(i))] = tokens[offset + i];
                }
                self.ced_encoder_prefix_len = cur_base + @as(u32, @intCast(take));
                self.seq_len = self.ced_encoder_prefix_len;
                self.mrope_next_pos = self.seq_len;
                if (is_last_chunk and opts.compute_logits) {
                    last_argmax = try self.runCedDecoderInitialStep(tokens[tokens.len - 1], self.ced_encoder_prefix_len - 1);
                }
            } else {
                // Real-HF DeepSeek-V4.1 CED without `enc_dec.*` bridge: capture encoder summary
                // and populate decoder KV caches directly across `[N_enc .. N_enc + N_dec)`.
                self.updateCedEncoderSummaryNoBridge(cur_base, @intCast(take), false);
                const vr_dec = try self.runForwardInternalEx(
                    tokens[offset .. offset + take],
                    pos_buf[0..take],
                    mask_buf[0..take],
                    cur_base,
                    self.effective_max_loops,
                    is_last_chunk and opts.compute_logits,
                    0,
                    null,
                    true,
                    null,
                    null,
                    .ced_decoder_only,
                    null,
                );
                for (0..take) |i| {
                    self.token_history[cur_base + @as(u32, @intCast(i))] = tokens[offset + i];
                }
                self.ced_encoder_prefix_len = cur_base + @as(u32, @intCast(take));
                self.seq_len = self.ced_encoder_prefix_len;
                self.mrope_next_pos = self.seq_len;
                if (is_last_chunk and opts.compute_logits) {
                    last_argmax = vr_dec.argmax_tokens[take - 1];
                }
            }
            offset += take;
            continue;
        }

        try self.retireBeforeCommitRange(cur_base, @intCast(take));
        const vr = try self.runForwardInternal(
            tokens[offset .. offset + take],
            pos_buf[0..take],
            mask_buf[0..take],
            cur_base,
            self.effective_max_loops,
            is_last_chunk and opts.compute_logits,
            0,
            null,
            true, // commit state on final loop step
            null,
            null,
        );
        // Record committed token history for subsequent PLE N-gram lookups.
        for (0..take) |i| {
            self.token_history[cur_base + @as(u32, @intCast(i))] = tokens[offset + i];
        }
        if (self.enable_feature_taps) {
            try self.commitFeatureTaps(accept_nodes[0..take]);
        }
        self.seq_len = cur_base + @as(u32, @intCast(take));
        self.mrope_next_pos = self.seq_len;
        try self.retireExcessCompletedChunks();
        if (is_last_chunk and opts.compute_logits) {
            last_argmax = vr.argmax_tokens[take - 1];
        }
        offset += take;
    }
    return last_argmax;
}

pub fn preparePleLayerWide(
    self: *GraphModel,
    prt: *PleRuntime,
    l: usize,
    token_ids: []const u32,
    base_pos: u32,
    m: u32,
    loop_step: u32,
) GraphStepError!void {
    if (loop_step >= 1) {
        // ADR-0019 Isolation #2: `wp_ple_f16_host[l * layer_stride ..]` was already
        // populated on `loop_step == 0` for this layer and chunk (`tokens[0..m]`),
        // and all `r = 0..R-1` passes encode into the same uncommitted `Compute.Frame`.
        // Reusing the `r = 0` binding directly avoids overwriting host-mapped memory
        // before `frame.commit()` and guarantees zero NVMe reads on `r >= 1`.
        self.loop_stats.ple_r_ge1_reuses += 1;
        return;
    }
    const layer_rows = try prt.store.layerTotalRows(@intCast(l));
    const h: usize = self.config.hidden_size;

    self.fillPleNgramRowIds(layer_rows, token_ids, null, base_pos, m, self.ple_row_indices_host);

    const f32_slice = prt.f32_tmp[0 .. @as(usize, m) * h];
    @memset(f32_slice, 0.0);

    const before_nvme = prt.store.stats().nvme_reads;
    try prt.store.lookupForLoopStep(
        @intCast(l),
        self.ple_row_indices_host[0..m],
        1.0,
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

    const layer_stride = @as(usize, self.wide_prefill_max_tokens) * h;
    const dst_f16 = self.wp_ple_f16_host[l * layer_stride ..][0 .. @as(usize, m) * h];
    for (0..@as(usize, m) * h) |i| {
        dst_f16[i] = @floatCast(f32_slice[i]);
    }
}

pub fn wpPleLayerBinding(self: *const GraphModel, l: usize) metal.BufferBinding {
    const stride = @as(u64, self.wide_prefill_max_tokens) * self.config.hidden_size * 2;
    return .{ .buffer = self.scratch_buf, .offset = self.wp_ple_f16_base_off + @as(u64, l) * stride };
}

pub fn prefillWideChunk(
    self: *GraphModel,
    tokens: []const u32,
    base_pos: u32,
    is_final_chunk: bool,
    compute_logits: bool,
    preserve_all_top_hidden: bool,
) GraphStepError!u32 {
    return prefillWideChunkEx(
        self,
        tokens,
        base_pos,
        is_final_chunk,
        compute_logits,
        preserve_all_top_hidden,
        null,
        null,
    );
}

pub fn prefillWideChunkEx(
    self: *GraphModel,
    tokens: []const u32,
    base_pos: u32,
    is_final_chunk: bool,
    compute_logits: bool,
    preserve_all_top_hidden: bool,
    pos3d_override: ?[]const hybrid.Pos3D,
    vis_ov: ?GraphModel.VisualEmbedOverride,
) GraphStepError!u32 {
    const m: u32 = @intCast(tokens.len);
    if (m == 0 or m > self.wide_prefill_max_tokens) return error.InvalidBatchSize;
    if (@as(u64, base_pos) + m > self.max_seq_len) return error.SequenceFull;
    if (pos3d_override) |p3d| {
        if (p3d.len != tokens.len) return error.InvalidBatchSize;
    }
    if (vis_ov) |vov| {
        if (@as(u64, vov.local_start) + vov.count > m) return error.InvalidBatchSize;
    }
    for (tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }
    try self.retireBeforeCommitRange(base_pos, m);

    const has_custom_pos3d = (pos3d_override != null);
    const is_ced = self.config.isCausalEncDec();
    const active_end_layer: u32 = if (is_ced) self.config.num_encoder_layers else self.config.num_hidden_layers;
    const h: u32 = self.config.hidden_size;
    const w_stride: u32 = self.wide_prefill_max_tokens;
    const ls = self.config.axes.loop_schedule;
    const R: u32 = @max(@as(u32, 1), self.effective_max_loops);
    const core_start: u32 = if (R > 1) @min(ls.start_layer, active_end_layer) else 0;
    const core_end: u32 = if (R > 1)
        @min(if (ls.end_layer > ls.start_layer) ls.end_layer else active_end_layer, active_end_layer)
    else
        active_end_layer;
    const last_l: usize = active_end_layer - 1;
    const aux_needs_last = self.enable_feature_taps and self.enable_aux_taps and
        (self.aux_layer_ids[0] == last_l or self.aux_layer_ids[1] == last_l or self.aux_layer_ids[2] == last_l);
    const allow_tail_prune = (!is_ced) and self.enable_prompt_tail_pruning and !self.compute_all_logits and
        !preserve_all_top_hidden and !aux_needs_last and !self.hasDFlareCtxHistory() and
        self.dflare_tap_count == 0 and
        self.wp_mhc_arena == null and !self.has_qwen4_hc and !self.is_ds_v41_attn and
        !self.config.axes.hasMlaDsa() and !self.config.axes.hasKda();
    const prune_non_final_last = allow_tail_prune and (!is_final_chunk or !compute_logits);
    const prune_final_last_to_m1 = allow_tail_prune and is_final_chunk and compute_logits and (m > 1);

    for (0..m) |i| {
        self.wp_token_ids_host[i] = tokens[i];
        self.wp_pos3d_host[i] = if (pos3d_override) |p3d|
            p3d[i]
        else
            hybrid.Pos3D.text(base_pos + @as(u32, @intCast(i)));
    }
    if (self.ple_rt) |prt| {
        prt.scratch.resetStep();
        try self.prefetchInitialPleLayers(tokens, null, base_pos, m, 0, active_end_layer);
    }
    self.ds_active_multimodal = (vis_ov != null);

    var frame = try self.compute.beginFrame(self.timeout_ms);
    var frame_active = true;
    errdefer {
        if (frame_active) frame.abort();
        self.releasePendingColdPins();
    }
    self.beginLoraFrame(frame.slot);
    var frame_est_dispatches: u32 = 8;

    try self.encodeEmbedLookupUnified(&frame, .{
        .weight = self.embed.weight,
        .scale_bias = self.embed.scale_bias,
        .tokens = .{ .token_ids = self.wp_token_ids_bind },
        .out = self.wp_x_bind,
        .m = m,
        .vocab_size = self.config.vocab_size,
        .hidden_size = h,
    }, self.wp_token_ids_host, self.wp_x_host, false);

    if (vis_ov) |vov| {
        if (vov.count > 0) {
            const row_bytes: u64 = @as(u64, h) * @sizeOf(f16);
            const src_bind: metal.BufferBinding = .{
                .buffer = vov.src_bind.buffer,
                .offset = vov.src_bind.offset + @as(u64, vov.src_row_offset) * row_bytes,
            };
            const dst_bind: metal.BufferBinding = .{
                .buffer = self.wp_x_bind.buffer,
                .offset = self.wp_x_bind.offset + @as(u64, vov.local_start) * row_bytes,
            };
            try self.moe_pipes.encodeCopyStrided(&frame, .{
                .src = src_bind,
                .dst = dst_bind,
                .num_rows = vov.count,
                .copy_cols = h,
                .src_stride = h,
                .dst_stride = h,
            }, true);
        }
    }

    if (self.has_qwen4_hc) {
        try self.encodeQwen4HcInitStreams(&frame, self.wp_x_bind, true, m, true);
    } else if (self.wp_gr_arena) |*gr| {
        try self.hybrid_pipes.encodeGrInitStream0(&frame, .{
            .x0 = self.wp_x_bind,
            .stream = gr.binding(self.scratch_buf),
            .m = m,
            .hidden_dim = h,
            .branch_token_stride = w_stride,
        }, true);
    } else if (self.wp_mhc_arena) |*mhc| {
        try self.encodeMhcInitStreams(&frame, mhc.binding(self.scratch_buf), self.wp_x_bind, m, true);
        try self.encodeDsMhcInitIfNeeded(&frame, true, m, false);
    }

    // Prelude layers `[0 .. core_start)`.
    for (0..core_start) |l| {
        const layer_est = self.estimateWideLayerDispatches(l, m);
        try self.maybeFlushWideFrame(&frame, &frame_active, &frame_est_dispatches, layer_est);
        try execLayerWideImpl(self, &frame, l, tokens, base_pos, m, 0, R, true, false, false, has_custom_pos3d);
        frame_est_dispatches += layer_est;
    }

    // Save `x_init` after Prelude when `R > 1 and ls.inject_x_init`.
    if (R > 1 and ls.inject_x_init) {
        try self.maybeFlushWideFrame(&frame, &frame_active, &frame_est_dispatches, 8);
        if (self.has_qwen4_hc) {
            try self.flushPendingQwen4HcPost(&frame, true, m, true);
        }
        if (self.wp_gr_arena) |*gr| {
            try self.hybrid_pipes.encodeGrCollapse(&frame, .{
                .stream = gr.binding(self.scratch_buf),
                .out = self.wp_x_init_bind,
                .mode = .stream0,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = w_stride,
            }, true);
        } else if (self.wp_mhc_arena) |*mhc| {
            try self.encodeMhcCollapseStreams(&frame, mhc.binding(self.scratch_buf), self.wp_x_init_bind, m, true);
        } else {
            try self.moe_pipes.encodeCopyStrided(&frame, .{
                .src = self.wp_x_bind,
                .dst = self.wp_x_init_bind,
                .num_rows = m,
                .copy_cols = h,
                .src_stride = h,
                .dst_stride = h,
            }, true);
        }
        frame_est_dispatches += 4;
    }

    // Core recurrent block `[core_start .. core_end) x R`.
    const has_coda = (core_end < active_end_layer);
    var r: u32 = 0;
    while (r < R) : (r += 1) {
        self.loop_stats.total_loop_steps += 1;
        if (r >= 1 and ls.inject_x_init) {
            try self.maybeFlushWideFrame(&frame, &frame_active, &frame_est_dispatches, 8);
            if (self.wp_gr_arena) |*gr| {
                try self.hybrid_pipes.encodeBlendF16(&frame, .{
                    .dst = gr.binding(self.scratch_buf),
                    .src = self.wp_x_init_bind,
                    .count = m * h,
                    .a = 0.5,
                    .b = 0.5,
                }, true);
            } else if (self.wp_mhc_arena) |*mhc| {
                try self.encodeMhcCollapseStreams(&frame, mhc.binding(self.scratch_buf), self.wp_x_bind, m, true);
                try self.hybrid_pipes.encodeBlendF16(&frame, .{
                    .dst = self.wp_x_bind,
                    .src = self.wp_x_init_bind,
                    .count = m * h,
                    .a = 0.5,
                    .b = 0.5,
                }, true);
                try self.encodeMhcInitStreams(&frame, mhc.binding(self.scratch_buf), self.wp_x_bind, m, true);
            } else {
                try self.hybrid_pipes.encodeBlendF16(&frame, .{
                    .dst = self.wp_x_bind,
                    .src = self.wp_x_init_bind,
                    .count = m * h,
                    .a = 0.5,
                    .b = 0.5,
                }, true);
            }
            frame_est_dispatches += 4;
        }
        const is_final_pass = (r == R - 1);
        for (core_start..core_end) |l| {
            const layer_est = self.estimateWideLayerDispatches(l, m);
            try self.maybeFlushWideFrame(&frame, &frame_active, &frame_est_dispatches, layer_est);
            const is_terminal_exec = (!has_coda) and is_final_pass and (l == last_l);
            try execLayerWideImpl(
                self,
                &frame,
                l,
                tokens,
                base_pos,
                m,
                r,
                R,
                is_final_pass,
                is_terminal_exec and prune_non_final_last,
                is_terminal_exec and prune_final_last_to_m1,
                has_custom_pos3d,
            );
            frame_est_dispatches += layer_est;
        }
    }

    // Coda layers `[core_end .. active_end_layer)`.
    for (core_end..active_end_layer) |l| {
        const layer_est = self.estimateWideLayerDispatches(l, m);
        try self.maybeFlushWideFrame(&frame, &frame_active, &frame_est_dispatches, layer_est);
        const is_terminal_exec = (l == last_l);
        try execLayerWideImpl(
            self,
            &frame,
            l,
            tokens,
            base_pos,
            m,
            0,
            1,
            true,
            is_terminal_exec and prune_non_final_last,
            is_terminal_exec and prune_final_last_to_m1,
            has_custom_pos3d,
        );
        frame_est_dispatches += layer_est;
    }

    try self.maybeFlushWideFrame(&frame, &frame_active, &frame_est_dispatches, 16);

    if (!prune_non_final_last) {
        if (self.has_qwen4_hc) {
            if (self.qwen4_hc_mixer) |mixer| {
                try self.encodeQwen4HcPre(&frame, mixer, true, m, self.wp_x_bind, true);
            } else {
                try self.flushPendingQwen4HcPost(&frame, true, m, true);
            }
            // Capture terminal Qwen4 HC DFlash2 tap (`tap_l == layers.len - 1`) right after
            // the single post-loop `hc_mixer` runs once (avoiding duplicate `hc_mixer` dispatch).
            if (!is_ced and self.dflare_tap_count > 0 and (self.hasDFlareCtxHistory() or self.dflare_taps_gpu_off > 0)) {
                const terminal_l: u32 = @intCast(self.layers.len - 1);
                const tap_slot_bytes: u64 = @as(u64, self.max_tree_nodes) * h * @sizeOf(f16);
                for (self.dflare_target_layers[0..self.dflare_tap_count], 0..) |tap_l, slot| {
                    if (tap_l != terminal_l) continue;
                    if (self.hasDFlareCtxHistory()) {
                        try self.hybrid_pipes.encodeG26CaptureTapRing(&frame, .{
                            .src = self.wp_x_bind,
                            .ring = .{ .buffer = self.scratch_buf, .offset = self.dflare_ctx_hist_off },
                            .num_rows = m,
                            .hidden_size = h,
                            .base_pos = base_pos,
                            .ring_cap = self.dflare_ctx_hist_cap,
                            .num_taps = @intCast(self.dflare_tap_count),
                            .tap_idx = @intCast(slot),
                        }, true);
                    } else if (self.dflare_taps_gpu_off > 0) {
                        const last_src: metal.BufferBinding = .{
                            .buffer = self.wp_x_bind.buffer,
                            .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
                        };
                        try self.moe_pipes.encodeCopyStrided(&frame, .{
                            .src = last_src,
                            .dst = .{ .buffer = self.scratch_buf, .offset = self.dflare_taps_gpu_off + @as(u64, @intCast(slot)) * tap_slot_bytes },
                            .num_rows = 1,
                            .copy_cols = h,
                            .src_stride = h,
                            .dst_stride = h,
                        }, true);
                    }
                }
            }
        } else if (self.wp_gr_arena) |*gr| {
            if (prune_final_last_to_m1) {
                const stream_last: metal.BufferBinding = .{
                    .buffer = self.scratch_buf,
                    .offset = gr.base_offset + @as(u64, m - 1) * h * @sizeOf(f16),
                };
                const last_x_bind: metal.BufferBinding = .{
                    .buffer = self.scratch_buf,
                    .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
                };
                try self.hybrid_pipes.encodeGrCollapse(&frame, .{
                    .stream = stream_last,
                    .out = last_x_bind,
                    .mode = .mean,
                    .m = 1,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                }, true);
            } else {
                try self.hybrid_pipes.encodeGrCollapse(&frame, .{
                    .stream = gr.binding(self.scratch_buf),
                    .out = self.wp_x_bind,
                    .mode = .mean,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                }, true);
            }
        } else if (self.wp_mhc_arena) |*mhc| {
            try self.encodeMhcCollapseAny(&frame, mhc.binding(self.scratch_buf), self.wp_x_bind, true, m, true);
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
            if (self.has_qwen4_hc and self.accepted_top_hc_host.len > 0) {
                std.debug.assert(!self.wp_qwen4_hc_scratch.pending_post);
                try self.moe_pipes.encodeCopyStrided(&frame, .{
                    .src = self.wp_qwen4_hc_scratch.activeStreamBind(),
                    .dst = self.accepted_top_hc_bind,
                    .num_rows = m,
                    .copy_cols = 4 * h,
                    .src_stride = 4 * h,
                    .dst_stride = 4 * h,
                }, false);
            }
        }
    }

    if (is_ced) {
        const sig = try frame.commit();
        frame_active = false;
        try self.waitWithTimeoutDrain(sig);
        self.releasePendingColdPins();
        if (self.ced_bridge != null) {
            try self.projectCedEncoderToDecoderKv(base_pos, m, true);
            for (0..m) |i| {
                self.token_history[base_pos + @as(u32, @intCast(i))] = tokens[i];
            }
            self.ced_encoder_prefix_len = base_pos + m;
            self.seq_len = self.ced_encoder_prefix_len;
            if (!has_custom_pos3d) {
                self.mrope_next_pos = self.seq_len;
            }
            if (compute_logits and is_final_chunk) {
                return try self.runCedDecoderInitialStep(tokens[tokens.len - 1], self.ced_encoder_prefix_len - 1);
            }
            return 0;
        }
        // Real-HF DeepSeek-V4.1 CED without `enc_dec.*` bridge: update encoder summary and run
        // decoder layers `[N_enc .. N_total)` in a second wide pass to populate decoder KV caches.
        self.updateCedEncoderSummaryNoBridge(base_pos, m, true);
        var dec_frame = try self.compute.beginFrame(self.timeout_ms);
        var dec_frame_active = true;
        errdefer {
            if (dec_frame_active) dec_frame.abort();
            self.releasePendingColdPins();
        }
        self.beginLoraFrame(dec_frame.slot);
        var dec_est_dispatches: u32 = 8;
        try self.encodeEmbedLookupUnified(&dec_frame, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_ids = self.wp_token_ids_bind },
            .out = self.wp_x_bind,
            .m = m,
            .vocab_size = self.config.vocab_size,
            .hidden_size = h,
        }, self.wp_token_ids_host, self.wp_x_host, false);
        if (vis_ov) |vov| {
            if (vov.count > 0) {
                const row_bytes: u64 = @as(u64, h) * @sizeOf(f16);
                const src_bind: metal.BufferBinding = .{
                    .buffer = vov.src_bind.buffer,
                    .offset = vov.src_bind.offset + @as(u64, vov.src_row_offset) * row_bytes,
                };
                const dst_bind: metal.BufferBinding = .{
                    .buffer = self.wp_x_bind.buffer,
                    .offset = self.wp_x_bind.offset + @as(u64, vov.local_start) * row_bytes,
                };
                try self.moe_pipes.encodeCopyStrided(&dec_frame, .{
                    .src = src_bind,
                    .dst = dst_bind,
                    .num_rows = vov.count,
                    .copy_cols = h,
                    .src_stride = h,
                    .dst_stride = h,
                }, true);
            }
        }
        if (self.wp_mhc_arena) |*mhc| {
            try self.encodeMhcInitStreams(&dec_frame, mhc.binding(self.scratch_buf), self.wp_x_bind, m, true);
            try self.encodeDsMhcInitIfNeeded(&dec_frame, true, m, false);
        }
        for (self.config.num_encoder_layers..self.config.num_hidden_layers) |dl| {
            const layer_est = self.estimateWideLayerDispatches(dl, m);
            try self.maybeFlushWideFrame(&dec_frame, &dec_frame_active, &dec_est_dispatches, layer_est);
            try execLayerWideImpl(self, &dec_frame, dl, tokens, base_pos, m, 0, 1, true, false, false, has_custom_pos3d);
            dec_est_dispatches += layer_est;
        }
        try self.maybeFlushWideFrame(&dec_frame, &dec_frame_active, &dec_est_dispatches, 16);
        if (self.wp_mhc_arena) |*mhc| {
            try self.encodeMhcCollapseAny(&dec_frame, mhc.binding(self.scratch_buf), self.wp_x_bind, true, m, true);
        }
        var dec_logits_rows: u32 = 0;
        if (compute_logits and (is_final_chunk or self.compute_all_logits)) {
            const last_x_bind: metal.BufferBinding = .{
                .buffer = self.scratch_buf,
                .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
            };
            try self.attn_pipes.encodeRmsNorm(&dec_frame, .{
                .x = last_x_bind,
                .w = self.final_norm.binding,
                .y = self.wp_x_norm_bind,
                .num_rows = 1,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
                .unit_offset = self.config.rmsnorm_unit_offset,
            }, true);
            try self.encodeLinearGemv(&dec_frame, self.lm_head, self.wp_x_norm_bind, self.logits_bind, true);
            try self.moe_pipes.encodeArgmaxRows(&dec_frame, .{
                .logits = self.logits_bind,
                .out_token_ids = self.out_token_id_bind,
                .num_rows = 1,
                .vocab_size = self.config.vocab_size,
                .logits_dtype = .f16,
            }, true);
            dec_logits_rows = 1;
        }
        const dec_sig = try dec_frame.commit();
        dec_frame_active = false;
        try self.waitWithTimeoutDrain(dec_sig);
        self.releasePendingColdPins();
        for (0..m) |i| {
            self.token_history[base_pos + @as(u32, @intCast(i))] = tokens[i];
        }
        self.ced_encoder_prefix_len = base_pos + m;
        self.seq_len = self.ced_encoder_prefix_len;
        if (!has_custom_pos3d) {
            self.mrope_next_pos = self.seq_len;
        }
        if (self.ced_last_decoder_hidden_host.len == h) {
            const last_row = self.wp_x_host[@as(usize, m - 1) * h ..][0..h];
            for (0..h) |d| self.ced_last_decoder_hidden_host[d] = @floatCast(last_row[d]);
        }
        if (dec_logits_rows > 0) {
            self.last_logits_row = 0;
            return self.out_token_ids_host[0];
        }
        return 0;
    }

    var logits_rows_computed: u32 = 0;
    if (compute_logits and (is_final_chunk or self.compute_all_logits)) {
        if (self.compute_all_logits) {
            const head_in: metal.BufferBinding = if (self.qwen4_hc_mixer != null)
                self.wp_x_bind
            else blk_fn: {
                try self.attn_pipes.encodeRmsNorm(&frame, .{
                    .x = self.wp_x_bind,
                    .w = self.final_norm.binding,
                    .y = self.wp_x_norm_bind,
                    .num_rows = m,
                    .hidden_dim = h,
                    .eps = self.config.rms_norm_eps,
                    .w_dtype = self.final_norm.dtype,
                    .unit_offset = self.config.rmsnorm_unit_offset,
                }, true);
                break :blk_fn self.wp_x_norm_bind;
            };
            try self.encodeLinearGemmWithTile(&frame, self.lm_head, head_in, self.logits_bind, m, true, true);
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
            const head_in: metal.BufferBinding = if (self.qwen4_hc_mixer != null)
                last_x_bind
            else blk_fn1: {
                try self.attn_pipes.encodeRmsNorm(&frame, .{
                    .x = last_x_bind,
                    .w = self.final_norm.binding,
                    .y = self.wp_x_norm_bind,
                    .num_rows = 1,
                    .hidden_dim = h,
                    .eps = self.config.rms_norm_eps,
                    .w_dtype = self.final_norm.dtype,
                    .unit_offset = self.config.rmsnorm_unit_offset,
                }, true);
                break :blk_fn1 self.wp_x_norm_bind;
            };
            try self.encodeLinearGemv(&frame, self.lm_head, head_in, self.logits_bind, true);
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

    if (self.has_qwen4_hc and self.wp_qwen4_hc_scratch.pending_post) {
        try self.flushPendingQwen4HcPost(&frame, true, m, true);
    }

    const sig = try frame.commit();
    frame_active = false;
    try self.waitWithTimeoutDrain(sig);
    self.releasePendingColdPins();

    if (self.has_qwen4_hc and self.last_four_stream_hidden_host.len == 4 * @as(usize, h)) {
        const st_last = self.wp_qwen4_hc_scratch.activeStreamHost()[@as(usize, m - 1) * 4 * h ..][0 .. 4 * h];
        for (0..4 * @as(usize, h)) |d| self.last_four_stream_hidden_host[d] = @floatCast(st_last[d]);
    }
    if (self.ced_last_decoder_hidden_host.len == h and !prune_non_final_last) {
        const last_row = self.wp_x_host[@as(usize, m - 1) * h ..][0..h];
        for (0..h) |d| self.ced_last_decoder_hidden_host[d] = @floatCast(last_row[d]);
    }

    for (0..m) |i| {
        self.token_history[base_pos + @as(u32, @intCast(i))] = tokens[i];
    }
    self.seq_len = base_pos + m;
    if (!has_custom_pos3d) {
        self.mrope_next_pos = self.seq_len;
    }
    if (self.hasDFlareCtxHistory()) {
        self.dflare_ctx_hist_len = @max(self.dflare_ctx_hist_len, base_pos + m);
        self.syncDFlareTapsFromRingPos(base_pos + m - 1);
    } else if (self.dflare_tap_count > 0 and self.dflare_taps_gpu_off > 0) {
        self.syncDFlareTapsFromTreeNode(0);
    }
    try self.retireExcessCompletedChunks();

    if (logits_rows_computed > 0) {
        self.last_logits_row = @as(usize, logits_rows_computed) - 1;
        return self.out_token_ids_host[self.last_logits_row];
    }
    return 0;
}

pub fn execLayerWide(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    l: usize,
    tokens: []const u32,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    total_loops: u32,
    is_final_pass: bool,
    skip_last_rest: bool,
    tail_m1_last: bool,
) GraphStepError!void {
    return execLayerWideImpl(
        self,
        frame,
        l,
        tokens,
        base_pos,
        m,
        loop_step,
        total_loops,
        is_final_pass,
        skip_last_rest,
        tail_m1_last,
        false,
    );
}

fn execLayerWideImpl(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    l: usize,
    tokens: []const u32,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    total_loops: u32,
    is_final_pass: bool,
    skip_last_rest: bool,
    tail_m1_last: bool,
    custom_pos3d: bool,
) GraphStepError!void {
    const layer = &self.layers[l];
    const h: u32 = self.config.hidden_size;
    const w_stride: u32 = self.wide_prefill_max_tokens;
    const multi_loop = (total_loops > 1);
    const kv_len_after: u32 = base_pos + m;
    if (self.config.isCausalEncDec()) {
        if (l < self.config.num_encoder_layers) {
            self.m7_stats.encoder_layer_dispatches_prefill += 1;
        } else {
            self.m7_stats.decoder_layer_dispatches_prefill += 1;
        }
    }

    if (self.ple_rt) |prt| {
        if (self.config.axes.memory_lookup_kind == .ple_ngram and !self.has_qwen4_ple) {
            try self.preparePleLayerWide(prt, l, tokens, base_pos, m, loop_step);
        }
    }

    // Pre-attention residual read + input RMSNorm (`M9.4` Qwen3.8 HC/PLE, `G10` Mega-mHC, `G27` 20-step Sinkhorn mHC, 4-branch GR, or single-stream).
    if (self.has_qwen4_hc) {
        if (layer.qwen4_ple) |ple_w| {
            if (self.ple_rt) |prt| {
                if (try self.prepareQwen4PleLayer(prt, l, ple_w, tokens, null, base_pos, m, loop_step, true)) {
                    try self.flushPendingQwen4HcPost(frame, true, m, true);
                    try self.execQwen4PleLayer(frame, ple_w, m, true, false, is_final_pass, true);
                }
            }
        }
        try self.encodeQwen4HcPre(frame, layer.qwen4_hc.?.attn, true, m, self.wp_x_norm_bind, true);
        // Qwen4 HC DFlash2 tap capture (SGLang PR #55681 `qwen4_exp.py` / `qwen3_5_text.py`):
        // `target_layer_ids` (`tap_l`) maps to `capture_layer = tap_l + 1`, capturing the
        // collapsed hidden state produced by `layers[tap_l + 1].attn_hc` (`attn_boundary.prepare`,
        // written directly into `wp_x_norm_bind`; Qwen4 HC layers have no separate `input_layernorm`).
        if (is_final_pass and !tail_m1_last and self.dflare_tap_count > 0) {
            const tap_slot_bytes: u64 = @as(u64, self.max_tree_nodes) * h * @sizeOf(f16);
            for (self.dflare_target_layers[0..self.dflare_tap_count], 0..) |tap_l, slot| {
                const capture_l: usize = @as(usize, tap_l) + 1;
                if (capture_l < self.layers.len and capture_l == l) {
                    if (self.hasDFlareCtxHistory()) {
                        try self.hybrid_pipes.encodeG26CaptureTapRing(frame, .{
                            .src = self.wp_x_norm_bind,
                            .ring = .{ .buffer = self.scratch_buf, .offset = self.dflare_ctx_hist_off },
                            .num_rows = m,
                            .hidden_size = h,
                            .base_pos = base_pos,
                            .ring_cap = self.dflare_ctx_hist_cap,
                            .num_taps = @intCast(self.dflare_tap_count),
                            .tap_idx = @intCast(slot),
                        }, true);
                    } else if (self.dflare_taps_gpu_off > 0) {
                        const last_src: metal.BufferBinding = .{
                            .buffer = self.wp_x_norm_bind.buffer,
                            .offset = self.wp_x_norm_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
                        };
                        try self.moe_pipes.encodeCopyStrided(frame, .{
                            .src = last_src,
                            .dst = .{ .buffer = self.scratch_buf, .offset = self.dflare_taps_gpu_off + @as(u64, @intCast(slot)) * tap_slot_bytes },
                            .num_rows = 1,
                            .copy_cols = h,
                            .src_stride = h,
                            .dst_stride = h,
                        }, true);
                    }
                }
            }
        }
    } else if (self.wp_mhc_arena) |*mhc| {
        if (layer.ds_engram) |eng_w| {
            if (self.ple_rt) |prt| {
                if (try self.prepareDsV41EngramLayer(prt, l, eng_w, tokens, null, base_pos, m, loop_step, true)) {
                    try self.execDsV41EngramLayer(frame, eng_w, mhc.binding(self.scratch_buf), m, true, true);
                }
            }
        }
        try self.encodeLayerMhcPre(frame, mhc.binding(self.scratch_buf), layer, false, true, layer.input_layernorm, self.wp_x_norm_bind, m, true);
        if (self.ple_rt) |prt| {
            if (self.config.axes.memory_lookup_kind == .engram and !self.has_ds_engram) {
                try self.flushAndReopenWideFrame(frame);
                try self.prepareEngramLayer(prt, l, tokens, null, base_pos, m, loop_step, self.wp_x_norm_host, true);
                try self.encodeMhcAddResidual(frame, mhc.binding(self.scratch_buf), self.wpPleLayerBinding(l), m, false);
                try self.encodeLayerMhcPre(frame, mhc.binding(self.scratch_buf), layer, false, true, layer.input_layernorm, self.wp_x_norm_bind, m, true);
            }
        }
    } else {
        if (self.wp_gr_arena) |*gr| {
            const gr_w = layer.gr.?;
            try self.hybrid_pipes.encodeGrComputeGates(frame, .{
                .stream = gr.binding(self.scratch_buf),
                .w_read = gr_w.read_gate,
                .w_write = gr_w.write_gate,
                .w_decay = gr_w.decay_gate,
                .g_read_out = self.wp_gr_g_read_bind,
                .g_write_out = self.wp_gr_g_write_bind,
                .decay_out = self.wp_gr_decay_bind,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = w_stride,
                .weight_dtype = gr_w.dtype,
            }, true);
            try self.hybrid_pipes.encodeGrReadGate(frame, .{
                .stream = gr.binding(self.scratch_buf),
                .g_read = self.wp_gr_g_read_bind,
                .x_in = self.wp_x_bind,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = w_stride,
            }, true);
        }

        if (self.ple_rt != null and self.config.axes.memory_lookup_kind == .ple_ngram and !self.has_qwen4_ple) {
            try self.moe_pipes.encodeResidualAdd(frame, .{
                .x = self.wp_x_bind,
                .delta = self.wpPleLayerBinding(l),
                .count = m * h,
            }, true);
        }

        try self.attn_pipes.encodeRmsNorm(frame, .{
            .x = self.wp_x_bind,
            .w = layer.input_layernorm.binding,
            .y = self.wp_x_norm_bind,
            .num_rows = m,
            .hidden_dim = h,
            .eps = self.config.rms_norm_eps,
            .w_dtype = layer.input_layernorm.dtype,
            .unit_offset = self.config.rmsnorm_unit_offset,
        }, true);

        if (self.ple_rt) |prt| {
            if (self.config.axes.memory_lookup_kind == .engram and !self.has_ds_engram) {
                try self.flushAndReopenWideFrame(frame);
                try self.prepareEngramLayer(prt, l, tokens, null, base_pos, m, loop_step, self.wp_x_norm_host, true);
                try self.moe_pipes.encodeResidualAdd(frame, .{
                    .x = self.wp_x_bind,
                    .delta = self.wpPleLayerBinding(l),
                    .count = m * h,
                }, false);
                try self.attn_pipes.encodeRmsNorm(frame, .{
                    .x = self.wp_x_bind,
                    .w = layer.input_layernorm.binding,
                    .y = self.wp_x_norm_bind,
                    .num_rows = m,
                    .hidden_dim = h,
                    .eps = self.config.rms_norm_eps,
                    .w_dtype = layer.input_layernorm.dtype,
                    .unit_offset = self.config.rmsnorm_unit_offset,
                }, true);
            }
        }
    }

    const last_x_bind: metal.BufferBinding = .{
        .buffer = self.scratch_buf,
        .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
    };
    const last_x_norm_bind: metal.BufferBinding = .{
        .buffer = self.scratch_buf,
        .offset = self.wp_x_norm_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
    };
    const eff_m: u32 = if (tail_m1_last) 1 else m;
    const eff_x_bind: metal.BufferBinding = if (tail_m1_last) last_x_bind else self.wp_x_bind;

    switch (layer.attn) {
        .gdn => |g| {
            const ga = &(self.gdn_arena.?);
            const qk_dim = self.config.gdnQkDim();
            const v_dim = self.config.gdnVDim();
            const k_eff_bind: metal.BufferBinding = if (multi_loop)
                .{ .buffer = self.scratch_buf, .offset = g.wp_k_off }
            else
                self.wp_k_conv_bind;
            const v_eff_bind: metal.BufferBinding = if (multi_loop)
                .{ .buffer = self.scratch_buf, .offset = g.wp_v_off }
            else
                self.wp_v_conv_bind;
            const g_bind: metal.BufferBinding = if (multi_loop)
                .{ .buffer = self.scratch_buf, .offset = g.wp_g_off }
            else
                self.wp_gdn_g_bind;
            const beta_bind: metal.BufferBinding = if (multi_loop)
                .{ .buffer = self.scratch_buf, .offset = g.wp_beta_off }
            else
                self.wp_gdn_beta_bind;
            const q_raw_r0_bind: metal.BufferBinding = if (multi_loop and g.conv1d_w != null)
                .{ .buffer = self.scratch_buf, .offset = g.wp_q_raw_off }
            else
                self.wp_q_bind;
            const k_raw_r0_bind: metal.BufferBinding = if (g.conv1d_w != null) self.wp_k_bind else k_eff_bind;
            const v_raw_r0_bind: metal.BufferBinding = if (g.conv1d_w != null) self.wp_v_bind else v_eff_bind;
            const q_eff_bind: metal.BufferBinding = if (g.conv1d_w != null) self.wp_q_conv_bind else (if (loop_step == 0) q_raw_r0_bind else self.wp_q_bind);

            if (loop_step == 0) {
                if (!skip_last_rest and !tail_m1_last) {
                    try self.encodeQuadProj(
                        frame,
                        .{ .lin = g.q_proj, .y = q_raw_r0_bind },
                        .{ .lin = g.k_proj, .y = k_raw_r0_bind },
                        .{ .lin = g.v_proj, .y = v_raw_r0_bind },
                        .{ .lin = g.g_proj, .y = self.wp_gdn_z_bind },
                        self.wp_x_norm_bind,
                        m,
                        .gemm_wide,
                        true,
                    );
                    try self.hybrid_pipes.encodeGdnComputeGates(frame, .{
                        .x = self.wp_x_norm_bind,
                        .w_a = g.a_proj,
                        .w_b = g.b_proj,
                        .a_log = g.a_log,
                        .dt_bias = g.dt_bias,
                        .g_out = g_bind,
                        .beta_out = beta_bind,
                        .m = m,
                        .hidden_dim = h,
                        .num_v_heads = self.config.linear_num_value_heads,
                        .weight_dtype = g.ab_dtype,
                    }, false);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .q_proj, self.wp_x_norm_bind, q_raw_r0_bind, m, g.q_proj.k, g.q_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, k_raw_r0_bind, m, g.k_proj.k, g.k_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, v_raw_r0_bind, m, g.v_proj.k, g.v_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .gate_attn, self.wp_x_norm_bind, self.wp_gdn_z_bind, m, g.g_proj.k, g.g_proj.n, true);
                    }
                } else {
                    const need_q_r0 = (!skip_last_rest) or (g.conv1d_w != null);
                    if (need_q_r0) {
                        try self.encodeLinearGemmWithTile(frame, g.q_proj, self.wp_x_norm_bind, q_raw_r0_bind, m, true, true);
                        try self.encodeLinearGemmWithTile(frame, g.k_proj, self.wp_x_norm_bind, k_raw_r0_bind, m, true, false);
                    } else {
                        try self.encodeLinearGemmWithTile(frame, g.k_proj, self.wp_x_norm_bind, k_raw_r0_bind, m, true, true);
                    }
                    try self.encodeLinearGemmWithTile(frame, g.v_proj, self.wp_x_norm_bind, v_raw_r0_bind, m, true, false);
                    try self.hybrid_pipes.encodeGdnComputeGates(frame, .{
                        .x = self.wp_x_norm_bind,
                        .w_a = g.a_proj,
                        .w_b = g.b_proj,
                        .a_log = g.a_log,
                        .dt_bias = g.dt_bias,
                        .g_out = g_bind,
                        .beta_out = beta_bind,
                        .m = m,
                        .hidden_dim = h,
                        .num_v_heads = self.config.linear_num_value_heads,
                        .weight_dtype = g.ab_dtype,
                    }, false);
                    if (!skip_last_rest) {
                        const last_z_bind: metal.BufferBinding = .{
                            .buffer = self.scratch_buf,
                            .offset = self.wp_gdn_z_bind.offset + @as(u64, m - 1) * v_dim * @sizeOf(f16),
                        };
                        try self.encodeLinearGemv(frame, g.g_proj, last_x_norm_bind, last_z_bind, false);
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .gate_attn, last_x_norm_bind, last_z_bind, 1, g.g_proj.k, g.g_proj.n, true);
                        }
                    }
                    if (self.hasActiveLora()) {
                        if (need_q_r0) {
                            _ = try self.encodeLoraSingle(frame, l, .q_proj, self.wp_x_norm_bind, q_raw_r0_bind, m, g.q_proj.k, g.q_proj.n, true);
                        }
                        _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, k_raw_r0_bind, m, g.k_proj.k, g.k_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, v_raw_r0_bind, m, g.v_proj.k, g.v_proj.n, true);
                    }
                }
                if (g.conv1d_w) |cw| {
                    try self.hybrid_pipes.encodeGdnConv1dSilu(frame, .{
                        .q_in = q_raw_r0_bind,
                        .k_in = k_raw_r0_bind,
                        .v_in = v_raw_r0_bind,
                        .conv_w = cw,
                        .conv_state_in = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                        .conv_state_out = .{ .buffer = self.scratch_buf, .offset = g.conv_state_tmp_off },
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
            } else {
                if (!skip_last_rest) {
                    if (tail_m1_last) {
                        try self.encodeLinearGemmWithTile(frame, g.q_proj, self.wp_x_norm_bind, self.wp_q_bind, m, true, true);
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .q_proj, self.wp_x_norm_bind, self.wp_q_bind, m, g.q_proj.k, g.q_proj.n, true);
                        }
                        const last_z_bind: metal.BufferBinding = .{
                            .buffer = self.scratch_buf,
                            .offset = self.wp_gdn_z_bind.offset + @as(u64, m - 1) * v_dim * @sizeOf(f16),
                        };
                        try self.encodeLinearGemv(frame, g.g_proj, last_x_norm_bind, last_z_bind, false);
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .gate_attn, last_x_norm_bind, last_z_bind, 1, g.g_proj.k, g.g_proj.n, true);
                        }
                    } else {
                        try self.encodeQuadProj(
                            frame,
                            .{ .lin = g.q_proj, .y = self.wp_q_bind },
                            .{ .lin = g.g_proj, .y = self.wp_gdn_z_bind },
                            null,
                            null,
                            self.wp_x_norm_bind,
                            m,
                            .gemm_wide,
                            true,
                        );
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .q_proj, self.wp_x_norm_bind, self.wp_q_bind, m, g.q_proj.k, g.q_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .gate_attn, self.wp_x_norm_bind, self.wp_gdn_z_bind, m, g.g_proj.k, g.g_proj.n, true);
                        }
                    }
                    if (g.conv1d_w) |cw| {
                        try self.hybrid_pipes.encodeGdnConv1dQSilu(frame, .{
                            .q_cur = self.wp_q_bind,
                            .q_hist_r0 = q_raw_r0_bind,
                            .conv_w = cw,
                            .conv_state_in = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                            .q_out = q_eff_bind,
                            .m = m,
                            .gdn_qk = qk_dim,
                            .gdn_v = v_dim,
                            .conv_k = g.conv_k,
                            .is_tree = false,
                        }, true);
                    }
                }
            }
            if (is_final_pass and g.conv1d_w != null and g.conv_k > 1) {
                const conv_hist = g.conv_k - 1;
                const conv_d = 2 * qk_dim + v_dim;
                try self.moe_pipes.encodeCopyStrided(frame, .{
                    .src = .{ .buffer = self.scratch_buf, .offset = g.conv_state_tmp_off },
                    .dst = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                    .num_rows = conv_hist,
                    .copy_cols = conv_d,
                    .src_stride = conv_d,
                    .dst_stride = conv_d,
                }, true);
            }

            const committed_s = try ga.committedBinding(self.scratch_buf, g.gdn_idx);
            const scratch_s = try ga.scratchBinding(self.scratch_buf, g.gdn_idx);
            try self.hybrid_pipes.encodeGdnPrefill(frame, .{
                .q = q_eff_bind,
                .k = k_eff_bind,
                .v = v_eff_bind,
                .g = g_bind,
                .beta = beta_bind,
                .z = self.wp_gdn_z_bind,
                .norm_w = if (g.out_norm) |n| n.binding else null,
                .norm_dtype = if (g.out_norm) |n| n.dtype else .f16,
                .state_in = committed_s,
                .state_out = scratch_s,
                .out = self.wp_attn_out_bind,
                .seq_len = m,
                .num_k_heads = self.config.linear_num_key_heads,
                .num_v_heads = self.config.linear_num_value_heads,
                .head_k_dim = self.config.linear_key_head_dim,
                .head_v_dim = self.config.linear_value_head_dim,
                .rms_eps = self.config.rms_norm_eps,
                .out_gate_sigmoid = self.config.gdn_output_gate_sigmoid,
                .write_state_only = skip_last_rest,
                .out_start_token = if (tail_m1_last) m - 1 else 0,
            }, true);
            if (is_final_pass) {
                try self.hybrid_pipes.encodeCommitScratchState(frame, ga, self.scratch_buf, g.gdn_idx, true);
                self.loop_stats.gdn_final_commits += 1;
            } else {
                self.loop_stats.gdn_scratch_evals += 1;
            }

            if (skip_last_rest) return;
            try self.encodeLinearGemmWithTile(frame, g.o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, true, true);
            if (self.hasActiveLora()) {
                _ = try self.encodeLoraSingle(frame, l, .o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, g.o_proj.k, g.o_proj.n, true);
            }
        },
        .qsa => |*qsa| {
            const mrope_rot: u32 = (self.config.mrope_section.section[0] + self.config.mrope_section.section[1] + self.config.mrope_section.section[2]) * 2;
            const eff_rot_dim: u32 = if (mrope_rot > 0 and mrope_rot <= self.config.head_dim) mrope_rot else self.config.head_dim;
            const is_circular_swa = (qsa.kv_ring.ring_capacity > 0);
            const use_qsa_tiered = (qsa.supports_retire_q8 and self.retired_kv_pool != null);
            const write_kv_tiles: metal.BufferBinding = if (use_qsa_tiered)
                .{ .buffer = self.scratch_buf, .offset = qsa.full_tile_table_off }
            else
                qsa.kv_ring.tileTableBinding(self.scratch_buf);
            const blk_tok = self.config.qsa_block_size;

            if (is_circular_swa) {
                var q_gate_hoisted = false;
                const k_chunk_bind: metal.BufferBinding = if (multi_loop)
                    .{ .buffer = self.scratch_buf, .offset = qsa.wp_k_off }
                else
                    self.wp_k_bind;
                const v_chunk_bind: metal.BufferBinding = if (multi_loop)
                    .{ .buffer = self.scratch_buf, .offset = qsa.wp_v_off }
                else
                    self.wp_v_bind;

                if (loop_step == 0) {
                    if (skip_last_rest) {
                        try self.encodeLinearGemmWithTile(frame, qsa.k_proj, self.wp_x_norm_bind, k_chunk_bind, m, true, true);
                        try self.encodeLinearGemmWithTile(frame, qsa.v_proj, self.wp_x_norm_bind, v_chunk_bind, m, true, false);
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, k_chunk_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, v_chunk_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                        }
                        try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                            .q = self.wp_q_bind,
                            .k = k_chunk_bind,
                            .v = v_chunk_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .positions_3d = self.wp_pos3d_bind,
                            .num_tokens = m,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = self.config.mrope_section,
                            .yarn = self.config.yarn,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .ring_capacity = qsa.kv_ring.ring_capacity,
                            .kv_only = true,
                            .write_to_tiles = false,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                        }, true);
                    } else if (tail_m1_last) {
                        try self.encodeLinearGemmWithTile(frame, qsa.k_proj, self.wp_x_norm_bind, k_chunk_bind, m, true, true);
                        try self.encodeLinearGemmWithTile(frame, qsa.v_proj, self.wp_x_norm_bind, v_chunk_bind, m, true, false);
                        try self.encodeLinearGemv(frame, qsa.q_proj, last_x_norm_bind, self.wp_q_bind, false);
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, k_chunk_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, v_chunk_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .q_proj, last_x_norm_bind, self.wp_q_bind, 1, qsa.q_proj.k, qsa.q_proj.n, true);
                        }
                        try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                            .q = self.wp_q_bind,
                            .k = k_chunk_bind,
                            .v = v_chunk_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .positions_3d = self.wp_pos3d_bind,
                            .num_tokens = m - 1,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = self.config.mrope_section,
                            .yarn = self.config.yarn,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .ring_capacity = qsa.kv_ring.ring_capacity,
                            .kv_only = true,
                            .write_to_tiles = false,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                        }, true);
                        const kv_d = self.config.kvDim();
                        const last_k_bind: metal.BufferBinding = .{
                            .buffer = self.scratch_buf,
                            .offset = k_chunk_bind.offset + @as(u64, m - 1) * kv_d * @sizeOf(f16),
                        };
                        const last_v_bind: metal.BufferBinding = .{
                            .buffer = self.scratch_buf,
                            .offset = v_chunk_bind.offset + @as(u64, m - 1) * kv_d * @sizeOf(f16),
                        };
                        const last_p3d_bind: metal.BufferBinding = .{
                            .buffer = self.scratch_buf,
                            .offset = self.wp_pos3d_bind.offset + @as(u64, m - 1) * @sizeOf(hybrid.Pos3D),
                        };
                        try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                            .q = self.wp_q_bind,
                            .k = last_k_bind,
                            .v = last_v_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .positions_3d = last_p3d_bind,
                            .num_tokens = 1,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos + m - 1,
                            .mrope = self.config.mrope_section,
                            .yarn = self.config.yarn,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .ring_capacity = qsa.kv_ring.ring_capacity,
                            .kv_only = false,
                            .write_to_tiles = false,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                        }, false);
                    } else {
                        if (qsa.q_gate_proj) |qg_p| {
                            try self.encodeQuadProj(
                                frame,
                                .{ .lin = qsa.q_proj, .y = self.wp_q_bind },
                                .{ .lin = qsa.k_proj, .y = k_chunk_bind },
                                .{ .lin = qsa.v_proj, .y = v_chunk_bind },
                                .{ .lin = qg_p, .y = self.wp_gdn_z_bind },
                                self.wp_x_norm_bind,
                                m,
                                .gemm_wide,
                                true,
                            );
                            q_gate_hoisted = true;
                        } else {
                            try self.encodeQuadProj(
                                frame,
                                .{ .lin = qsa.q_proj, .y = self.wp_q_bind },
                                .{ .lin = qsa.k_proj, .y = k_chunk_bind },
                                .{ .lin = qsa.v_proj, .y = v_chunk_bind },
                                null,
                                self.wp_x_norm_bind,
                                m,
                                .gemm_wide,
                                true,
                            );
                        }
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .q_proj, self.wp_x_norm_bind, self.wp_q_bind, m, qsa.q_proj.k, qsa.q_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, k_chunk_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, v_chunk_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                        }
                        try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                            .q = self.wp_q_bind,
                            .k = k_chunk_bind,
                            .v = v_chunk_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .positions_3d = self.wp_pos3d_bind,
                            .num_tokens = m,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = self.config.mrope_section,
                            .yarn = self.config.yarn,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .ring_capacity = qsa.kv_ring.ring_capacity,
                            .kv_only = false,
                            .write_to_tiles = false,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                        }, true);
                    }
                } else if (!skip_last_rest) {
                    const q_src = if (tail_m1_last) last_x_norm_bind else self.wp_x_norm_bind;
                    const p3d_src: metal.BufferBinding = if (tail_m1_last)
                        .{ .buffer = self.scratch_buf, .offset = self.wp_pos3d_bind.offset + @as(u64, m - 1) * @sizeOf(hybrid.Pos3D) }
                    else
                        self.wp_pos3d_bind;
                    try self.encodeLinearGemmWithTile(frame, qsa.q_proj, q_src, self.wp_q_bind, eff_m, true, true);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .q_proj, q_src, self.wp_q_bind, eff_m, qsa.q_proj.k, qsa.q_proj.n, true);
                    }
                    try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                        .q = self.wp_q_bind,
                        .k = self.wp_k_bind,
                        .v = self.wp_v_bind,
                        .q_norm = qsa.q_norm,
                        .k_norm = qsa.k_norm,
                        .norm_dtype = qsa.qk_norm_dtype,
                        .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                        .positions_3d = p3d_src,
                        .num_tokens = eff_m,
                        .num_q_heads = self.config.num_attention_heads,
                        .num_kv_heads = self.config.num_key_value_heads,
                        .head_dim = self.config.head_dim,
                        .rotary_dim = eff_rot_dim,
                        .start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                        .mrope = self.config.mrope_section,
                        .yarn = self.config.yarn,
                        .chunk_tokens = qsa.kv_ring.chunk_tokens,
                        .ring_capacity = qsa.kv_ring.ring_capacity,
                        .kv_only = false,
                        .write_to_tiles = false,
                        .rms_eps = self.config.rms_norm_eps,
                        .rope_theta = self.config.rope_theta,
                    }, true);
                }

                if (!skip_last_rest) {
                    try self.hybrid_pipes.encodeQsaSwaPrefillAttn(frame, .{
                        .q = self.wp_q_bind,
                        .kv_tiles = if (base_pos > 0) write_kv_tiles else null,
                        .k_chunk = k_chunk_bind,
                        .v_chunk = v_chunk_bind,
                        .out = self.wp_attn_out_bind,
                        .num_q = eff_m,
                        .q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                        .chunk_start_pos = base_pos,
                        .kv_len = kv_len_after,
                        .num_q_heads = self.config.num_attention_heads,
                        .num_kv_heads = self.config.num_key_value_heads,
                        .head_dim = self.config.head_dim,
                        .window_size = qsa.kv_ring.window_size,
                        .ring_capacity = qsa.kv_ring.ring_capacity,
                        .chunk_tokens = qsa.kv_ring.chunk_tokens,
                    }, true);
                }

                if (is_final_pass) {
                    try self.hybrid_pipes.encodeQsaPrefillKvRingCommit(frame, .{
                        .k = k_chunk_bind,
                        .v = v_chunk_bind,
                        .kv_tiles = write_kv_tiles,
                        .num_tokens = m,
                        .num_kv_heads = self.config.num_key_value_heads,
                        .head_dim = self.config.head_dim,
                        .start_pos = base_pos,
                        .chunk_tokens = qsa.kv_ring.chunk_tokens,
                        .ring_capacity = qsa.kv_ring.ring_capacity,
                    }, true);
                    const win_start: u32 = if (qsa.kv_ring.window_size > 0 and kv_len_after > qsa.kv_ring.window_size)
                        (kv_len_after - qsa.kv_ring.window_size)
                    else
                        0;
                    const start_block: u32 = win_start / blk_tok;
                    const end_block: u32 = (kv_len_after + blk_tok - 1) / blk_tok;
                    const raw_blocks: u32 = if (end_block > start_block) (end_block - start_block) else 1;
                    const ring_blocks: u32 = if (qsa.kv_ring.ring_capacity > 0) @max(@as(u32, 1), qsa.kv_ring.ring_capacity / blk_tok) else raw_blocks;
                    try self.hybrid_pipes.encodeQsaUpdateBlockSummary(frame, .{
                        .kv_tiles = write_kv_tiles,
                        .block_keys = .{ .buffer = self.scratch_buf, .offset = qsa.block_keys_off },
                        .num_kv_heads = self.config.num_key_value_heads,
                        .head_dim = self.config.head_dim,
                        .kv_len = kv_len_after,
                        .window_size = qsa.kv_ring.window_size,
                        .ring_capacity = qsa.kv_ring.ring_capacity,
                        .chunk_tokens = qsa.kv_ring.chunk_tokens,
                        .block_tokens = blk_tok,
                        .start_block = start_block,
                        .num_blocks = @min(raw_blocks, ring_blocks),
                    }, true);
                }
                if (skip_last_rest) return;
                if (qsa.q_gate_proj) |qg_p| {
                    const qg_src = if (tail_m1_last) last_x_norm_bind else self.wp_x_norm_bind;
                    if (!q_gate_hoisted) {
                        try self.encodeLinearGemmWithTile(frame, qg_p, qg_src, self.wp_gdn_z_bind, eff_m, true, false);
                    }
                    if (self.hasActiveLoraFor(l, .gate_attn)) {
                        _ = try self.encodeLoraSingle(frame, l, .gate_attn, qg_src, self.wp_gdn_z_bind, eff_m, qg_p.k, qg_p.n, true);
                    }
                    try self.hybrid_pipes.encodeG28MlaOutGate(frame, .{
                        .attn_out = self.wp_attn_out_bind,
                        .gate = self.wp_gdn_z_bind,
                        .num_rows = eff_m,
                        .num_heads = self.config.num_attention_heads,
                        .v_head_dim = self.config.head_dim,
                        .head_wise = false,
                    }, true);
                }
                try self.encodeLinearGemmWithTile(frame, qsa.o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, qsa.o_proj.k, qsa.o_proj.n, true);
                }
            } else {
                // Full-context QSA (`ring_capacity == 0`): write K/V directly to KvTiles at r == 0.
                var q_gate_hoisted = false;
                if (loop_step == 0) {
                    if (skip_last_rest) {
                        try self.encodeLinearGemmWithTile(frame, qsa.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, true);
                        try self.encodeLinearGemmWithTile(frame, qsa.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                        }
                        try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .positions_3d = self.wp_pos3d_bind,
                            .kv_tiles = write_kv_tiles,
                            .num_tokens = m,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = self.config.mrope_section,
                            .yarn = self.config.yarn,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .num_retired_chunks = 0,
                            .ring_capacity = 0,
                            .kv_only = true,
                            .write_to_tiles = true,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                        }, true);
                    } else if (tail_m1_last) {
                        try self.encodeLinearGemmWithTile(frame, qsa.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, true);
                        try self.encodeLinearGemmWithTile(frame, qsa.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
                        try self.encodeLinearGemv(frame, qsa.q_proj, last_x_norm_bind, self.wp_q_bind, false);
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .q_proj, last_x_norm_bind, self.wp_q_bind, 1, qsa.q_proj.k, qsa.q_proj.n, true);
                        }
                        try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .positions_3d = self.wp_pos3d_bind,
                            .kv_tiles = write_kv_tiles,
                            .num_tokens = m - 1,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = self.config.mrope_section,
                            .yarn = self.config.yarn,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .num_retired_chunks = 0,
                            .ring_capacity = 0,
                            .kv_only = true,
                            .write_to_tiles = true,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                        }, true);
                        const kv_d = self.config.kvDim();
                        const last_k_bind: metal.BufferBinding = .{
                            .buffer = self.scratch_buf,
                            .offset = self.wp_k_bind.offset + @as(u64, m - 1) * kv_d * @sizeOf(f16),
                        };
                        const last_v_bind: metal.BufferBinding = .{
                            .buffer = self.scratch_buf,
                            .offset = self.wp_v_bind.offset + @as(u64, m - 1) * kv_d * @sizeOf(f16),
                        };
                        const last_p3d_bind: metal.BufferBinding = .{
                            .buffer = self.scratch_buf,
                            .offset = self.wp_pos3d_bind.offset + @as(u64, m - 1) * @sizeOf(hybrid.Pos3D),
                        };
                        try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                            .q = self.wp_q_bind,
                            .k = last_k_bind,
                            .v = last_v_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .positions_3d = last_p3d_bind,
                            .kv_tiles = write_kv_tiles,
                            .num_tokens = 1,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos + m - 1,
                            .mrope = self.config.mrope_section,
                            .yarn = self.config.yarn,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .num_retired_chunks = 0,
                            .ring_capacity = 0,
                            .kv_only = false,
                            .write_to_tiles = true,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                        }, false);
                    } else {
                        if (qsa.q_gate_proj) |qg_p| {
                            try self.encodeQuadProj(
                                frame,
                                .{ .lin = qsa.q_proj, .y = self.wp_q_bind },
                                .{ .lin = qsa.k_proj, .y = self.wp_k_bind },
                                .{ .lin = qsa.v_proj, .y = self.wp_v_bind },
                                .{ .lin = qg_p, .y = self.wp_gdn_z_bind },
                                self.wp_x_norm_bind,
                                m,
                                .gemm_wide,
                                true,
                            );
                            q_gate_hoisted = true;
                        } else {
                            try self.encodeQuadProj(
                                frame,
                                .{ .lin = qsa.q_proj, .y = self.wp_q_bind },
                                .{ .lin = qsa.k_proj, .y = self.wp_k_bind },
                                .{ .lin = qsa.v_proj, .y = self.wp_v_bind },
                                null,
                                self.wp_x_norm_bind,
                                m,
                                .gemm_wide,
                                true,
                            );
                        }
                        if (self.hasActiveLora()) {
                            _ = try self.encodeLoraSingle(frame, l, .q_proj, self.wp_x_norm_bind, self.wp_q_bind, m, qsa.q_proj.k, qsa.q_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                            _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                        }
                        try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = qsa.q_norm,
                            .k_norm = qsa.k_norm,
                            .norm_dtype = qsa.qk_norm_dtype,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .positions_3d = self.wp_pos3d_bind,
                            .kv_tiles = write_kv_tiles,
                            .num_tokens = m,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .rotary_dim = eff_rot_dim,
                            .start_pos = base_pos,
                            .mrope = self.config.mrope_section,
                            .yarn = self.config.yarn,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .num_retired_chunks = 0,
                            .ring_capacity = 0,
                            .kv_only = false,
                            .write_to_tiles = true,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                        }, true);
                    }

                    if (qsa.real_idx_qk_proj != null) {
                        try self.execQsaRealIdxPrepAndSelect(frame, qsa, self.wp_x_norm_bind, self.wp_pos3d_bind, base_pos, m, true, loop_step, true);
                    } else {
                        const start_block: u32 = base_pos / blk_tok;
                        const total_blocks: u32 = (kv_len_after + blk_tok - 1) / blk_tok;
                        try self.hybrid_pipes.encodeQsaUpdateBlockSummary(frame, .{
                            .kv_tiles = write_kv_tiles,
                            .block_keys = .{ .buffer = self.scratch_buf, .offset = qsa.block_keys_off },
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .kv_len = kv_len_after,
                            .window_size = 0,
                            .ring_capacity = 0,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .block_tokens = blk_tok,
                            .start_block = start_block,
                            .num_blocks = if (total_blocks > start_block) (total_blocks - start_block) else 1,
                        }, true);
                    }
                } else if (!skip_last_rest) {
                    const q_src = if (tail_m1_last) last_x_norm_bind else self.wp_x_norm_bind;
                    const p3d_src: metal.BufferBinding = if (tail_m1_last)
                        .{ .buffer = self.scratch_buf, .offset = self.wp_pos3d_bind.offset + @as(u64, m - 1) * @sizeOf(hybrid.Pos3D) }
                    else
                        self.wp_pos3d_bind;
                    try self.encodeLinearGemmWithTile(frame, qsa.q_proj, q_src, self.wp_q_bind, eff_m, true, true);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .q_proj, q_src, self.wp_q_bind, eff_m, qsa.q_proj.k, qsa.q_proj.n, true);
                    }
                    try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                        .q = self.wp_q_bind,
                        .k = self.wp_k_bind,
                        .v = self.wp_v_bind,
                        .q_norm = qsa.q_norm,
                        .k_norm = qsa.k_norm,
                        .norm_dtype = qsa.qk_norm_dtype,
                        .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                        .positions_3d = p3d_src,
                        .num_tokens = eff_m,
                        .num_q_heads = self.config.num_attention_heads,
                        .num_kv_heads = self.config.num_key_value_heads,
                        .head_dim = self.config.head_dim,
                        .rotary_dim = eff_rot_dim,
                        .start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                        .mrope = self.config.mrope_section,
                        .yarn = self.config.yarn,
                        .chunk_tokens = qsa.kv_ring.chunk_tokens,
                        .ring_capacity = 0,
                        .kv_only = false,
                        .write_to_tiles = false,
                        .rms_eps = self.config.rms_norm_eps,
                        .rope_theta = self.config.rope_theta,
                    }, true);
                }

                if (skip_last_rest) return;

                const reuse_idx = (loop_step >= 1);
                if (reuse_idx) {
                    self.loop_stats.qsa_index_reuses += 1;
                } else {
                    self.loop_stats.qsa_index_computes += 1;
                }
                const has_real_idx = (qsa.real_idx_qk_proj != null);
                var tail_idx_view: hybrid.QsaIndexBuffer = undefined;
                const idx_buf_ptr: *const hybrid.QsaIndexBuffer = if ((reuse_idx or has_real_idx) and tail_m1_last) blk: {
                    tail_idx_view = try qsa.wp_index_buf.?.nodeSlice(m - 1, 1);
                    break :blk &tail_idx_view;
                } else &(qsa.wp_index_buf.?);
                const qsa_kv_tiles_bind: metal.BufferBinding = if (use_qsa_tiered)
                    .{
                        .buffer = self.scratch_buf,
                        .offset = qsa.full_tile_table_off + @as(u64, self.num_retired_chunks) * @sizeOf(attention.KvTilePair),
                    }
                else
                    qsa.kv_ring.tileTableBinding(self.scratch_buf);
                const qsa_ret_pool_bind: ?metal.BufferBinding = if (use_qsa_tiered and self.num_retired_chunks > 0)
                    self.retired_kv_pool.?.binding(self.scratch_buf)
                else
                    null;
                try self.hybrid_pipes.encodeQsaAttention(frame, .{
                    .q = self.wp_q_bind,
                    .kv_tiles = qsa_kv_tiles_bind,
                    .block_keys = .{ .buffer = self.scratch_buf, .offset = qsa.block_keys_off },
                    .index_buf = idx_buf_ptr,
                    .index_metal_buf = self.scratch_buf,
                    .out = self.wp_attn_out_bind,
                    .retired_pool = qsa_ret_pool_bind,
                    .retired_chunk_ids = if (qsa_ret_pool_bind != null) qsa.retired_ids_binding else null,
                    .num_nodes = eff_m,
                    .num_q_heads = self.config.num_attention_heads,
                    .num_kv_heads = self.config.num_key_value_heads,
                    .head_dim = self.config.head_dim,
                    .kv_len = kv_len_after,
                    .window_size = 0,
                    .ring_capacity = 0,
                    .chunk_tokens = qsa.kv_ring.chunk_tokens,
                    .block_tokens = if (has_real_idx) qsa.idx_compress_ratio else blk_tok,
                    .top_k_blocks = if (has_real_idx) qsa.idx_block_topk else self.config.qsa_top_k_blocks,
                    .num_retired_chunks = if (qsa_ret_pool_bind != null) self.num_retired_chunks else 0,
                    .retired_plane_stride_bytes = if (qsa_ret_pool_bind != null) self.retired_kv_pool.?.plane_stride_bytes else 0,
                    .retired_chunk_stride_bytes = if (qsa_ret_pool_bind != null) self.retired_kv_pool.?.chunk_stride_bytes else 0,
                    .reuse_block_indices = reuse_idx or has_real_idx,
                    .causal_q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                }, true);
                if (qsa.q_gate_proj) |qg_p| {
                    const qg_src = if (tail_m1_last) last_x_norm_bind else self.wp_x_norm_bind;
                    if (!q_gate_hoisted) {
                        try self.encodeLinearGemmWithTile(frame, qg_p, qg_src, self.wp_gdn_z_bind, eff_m, true, false);
                    }
                    if (self.hasActiveLoraFor(l, .gate_attn)) {
                        _ = try self.encodeLoraSingle(frame, l, .gate_attn, qg_src, self.wp_gdn_z_bind, eff_m, qg_p.k, qg_p.n, true);
                    }
                    try self.hybrid_pipes.encodeG28MlaOutGate(frame, .{
                        .attn_out = self.wp_attn_out_bind,
                        .gate = self.wp_gdn_z_bind,
                        .num_rows = eff_m,
                        .num_heads = self.config.num_attention_heads,
                        .v_head_dim = self.config.head_dim,
                        .head_wise = false,
                    }, true);
                }
                try self.encodeLinearGemmWithTile(frame, qsa.o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, qsa.o_proj.k, qsa.o_proj.n, true);
                }
            }
        },
        .gqa => |gqa| {
            const kv_d = self.config.kvDim();
            const v_d = self.config.globalVDim();
            const has_retired = (self.retired_kv_pool != null and self.num_retired_chunks > 0);
            const rpool_bind: ?metal.BufferBinding = if (has_retired) self.retired_kv_pool.?.binding(self.scratch_buf) else null;
            const ret_plane_stride: u32 = if (has_retired) self.retired_kv_pool.?.plane_stride_bytes else 0;
            const ret_chunk_stride: u32 = if (has_retired) self.retired_kv_pool.?.chunk_stride_bytes else 0;
            const use_g26 = self.config.usesG26GlobalGqa() or gqa.sink_bias != null or
                gqa.k_head_dim != gqa.v_head_dim or gqa.rotary_dim != gqa.k_head_dim or gqa.k_head_dim > 128;
            const mrope_ms = self.config.mrope_section;
            const mrope_sum2 = (mrope_ms.section[0] + mrope_ms.section[1] + mrope_ms.section[2]) * 2;
            const eff_mrope: hybrid.MropeSection = if ((mrope_ms.section[1] > 0 or mrope_ms.section[2] > 0) and mrope_sum2 == gqa.rotary_dim)
                mrope_ms
            else
                hybrid.MropeSection.text1d(gqa.rotary_dim);
            const last_p3d_bind: metal.BufferBinding = .{
                .buffer = self.scratch_buf,
                .offset = self.wp_pos3d_bind.offset + @as(u64, m - 1) * @sizeOf(hybrid.Pos3D),
            };

            if (loop_step == 0) {
                if (skip_last_rest) {
                    try self.encodeLinearGemmWithTile(frame, gqa.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, true);
                    try self.encodeLinearGemmWithTile(frame, gqa.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
                    }
                    if (use_g26) {
                        try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .norm_dtype = gqa.qk_norm_dtype,
                            .positions_3d = self.wp_pos3d_bind,
                            .k_out = self.wp_k_bind,
                            .v_out = self.wp_v_bind,
                            .kv_tiles = gqa.kv_tiles_binding,
                            .num_tokens = m,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .k_head_dim = gqa.k_head_dim,
                            .v_head_dim = gqa.v_head_dim,
                            .rotary_dim = gqa.rotary_dim,
                            .start_pos = base_pos,
                            .mrope = eff_mrope,
                            .yarn = self.config.yarn,
                            .chunk_tokens = self.chunk_tokens,
                            .num_retired_chunks = self.num_retired_chunks,
                            .kv_only = true,
                            .write_to_tiles = !custom_pos3d,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                            .v_scale = self.config.attention_value_scale,
                        }, true);
                        if (custom_pos3d) {
                            // `ami_g26_qknorm_rope_kv` indexes direct tile writes by `pos_t`, which collides on 3D MRoPE
                            // visual tokens; commit rotated K and scaled V to linear KV slots `[base_pos .. base_pos + m)`.
                            try self.hybrid_pipes.encodeG26KvCommit(frame, .{
                                .k_src = self.wp_k_bind,
                                .v_src = self.wp_v_bind,
                                .kv_tiles = gqa.kv_tiles_binding,
                                .num_kv_heads = self.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .num_tokens = m,
                                .start_pos = base_pos,
                                .chunk_tokens = self.chunk_tokens,
                                .num_retired_chunks = self.num_retired_chunks,
                                .ring_capacity = 0,
                            }, true);
                        }
                    } else {
                        try self.attn_pipes.encodePrefillQkNormRopeKvWrite(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .kv_tiles = gqa.kv_tiles_binding,
                            .num_tokens = m,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .start_pos = base_pos,
                            .chunk_tokens = self.chunk_tokens,
                            .num_retired_chunks = self.num_retired_chunks,
                            .kv_only = true,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                            .norm_dtype = gqa.qk_norm_dtype,
                        }, true);
                    }
                    return;
                } else if (tail_m1_last) {
                    try self.encodeLinearGemmWithTile(frame, gqa.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, true);
                    try self.encodeLinearGemmWithTile(frame, gqa.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
                    try self.encodeLinearGemv(frame, gqa.q_proj, last_x_norm_bind, self.wp_q_bind, false);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .q_proj, last_x_norm_bind, self.wp_q_bind, 1, gqa.q_proj.k, gqa.q_proj.n, true);
                    }
                    const last_k_bind: metal.BufferBinding = .{
                        .buffer = self.scratch_buf,
                        .offset = self.wp_k_bind.offset + @as(u64, m - 1) * kv_d * @sizeOf(f16),
                    };
                    const last_v_bind: metal.BufferBinding = .{
                        .buffer = self.scratch_buf,
                        .offset = self.wp_v_bind.offset + @as(u64, m - 1) * v_d * @sizeOf(f16),
                    };
                    if (use_g26) {
                        try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .norm_dtype = gqa.qk_norm_dtype,
                            .positions_3d = self.wp_pos3d_bind,
                            .k_out = self.wp_k_bind,
                            .v_out = self.wp_v_bind,
                            .kv_tiles = gqa.kv_tiles_binding,
                            .num_tokens = m - 1,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .k_head_dim = gqa.k_head_dim,
                            .v_head_dim = gqa.v_head_dim,
                            .rotary_dim = gqa.rotary_dim,
                            .start_pos = base_pos,
                            .mrope = eff_mrope,
                            .yarn = self.config.yarn,
                            .chunk_tokens = self.chunk_tokens,
                            .num_retired_chunks = self.num_retired_chunks,
                            .kv_only = true,
                            .write_to_tiles = !custom_pos3d,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                            .v_scale = self.config.attention_value_scale,
                        }, true);
                        try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                            .q = self.wp_q_bind,
                            .k = last_k_bind,
                            .v = last_v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .norm_dtype = gqa.qk_norm_dtype,
                            .positions_3d = last_p3d_bind,
                            .k_out = last_k_bind,
                            .v_out = last_v_bind,
                            .kv_tiles = gqa.kv_tiles_binding,
                            .num_tokens = 1,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .k_head_dim = gqa.k_head_dim,
                            .v_head_dim = gqa.v_head_dim,
                            .rotary_dim = gqa.rotary_dim,
                            .start_pos = base_pos + m - 1,
                            .mrope = eff_mrope,
                            .yarn = self.config.yarn,
                            .chunk_tokens = self.chunk_tokens,
                            .num_retired_chunks = self.num_retired_chunks,
                            .kv_only = false,
                            .write_to_tiles = !custom_pos3d,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                            .v_scale = self.config.attention_value_scale,
                        }, false);
                        if (custom_pos3d) {
                            try self.hybrid_pipes.encodeG26KvCommit(frame, .{
                                .k_src = self.wp_k_bind,
                                .v_src = self.wp_v_bind,
                                .kv_tiles = gqa.kv_tiles_binding,
                                .num_kv_heads = self.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .num_tokens = m,
                                .start_pos = base_pos,
                                .chunk_tokens = self.chunk_tokens,
                                .num_retired_chunks = self.num_retired_chunks,
                                .ring_capacity = 0,
                            }, true);
                        }
                    } else {
                        try self.attn_pipes.encodePrefillQkNormRopeKvWrite(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .kv_tiles = gqa.kv_tiles_binding,
                            .num_tokens = m - 1,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .start_pos = base_pos,
                            .chunk_tokens = self.chunk_tokens,
                            .num_retired_chunks = self.num_retired_chunks,
                            .kv_only = true,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                            .norm_dtype = gqa.qk_norm_dtype,
                        }, true);
                        try self.attn_pipes.encodePrefillQkNormRopeKvWrite(frame, .{
                            .q = self.wp_q_bind,
                            .k = last_k_bind,
                            .v = last_v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .kv_tiles = gqa.kv_tiles_binding,
                            .num_tokens = 1,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .start_pos = base_pos + m - 1,
                            .chunk_tokens = self.chunk_tokens,
                            .num_retired_chunks = self.num_retired_chunks,
                            .kv_only = false,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                            .norm_dtype = gqa.qk_norm_dtype,
                        }, false);
                    }
                } else {
                    try self.encodeQkvProj(frame, gqa.q_proj, gqa.k_proj, gqa.v_proj, self.wp_x_norm_bind, self.wp_q_bind, self.wp_k_bind, self.wp_v_bind, m, .gemm_wide, true);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .q_proj, self.wp_x_norm_bind, self.wp_q_bind, m, gqa.q_proj.k, gqa.q_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
                    }
                    if (use_g26) {
                        try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .norm_dtype = gqa.qk_norm_dtype,
                            .positions_3d = self.wp_pos3d_bind,
                            .k_out = self.wp_k_bind,
                            .v_out = self.wp_v_bind,
                            .kv_tiles = gqa.kv_tiles_binding,
                            .num_tokens = m,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .k_head_dim = gqa.k_head_dim,
                            .v_head_dim = gqa.v_head_dim,
                            .rotary_dim = gqa.rotary_dim,
                            .start_pos = base_pos,
                            .mrope = eff_mrope,
                            .yarn = self.config.yarn,
                            .chunk_tokens = self.chunk_tokens,
                            .num_retired_chunks = self.num_retired_chunks,
                            .kv_only = false,
                            .write_to_tiles = !custom_pos3d,
                            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                            .v_scale = self.config.attention_value_scale,
                        }, true);
                        if (custom_pos3d) {
                            try self.hybrid_pipes.encodeG26KvCommit(frame, .{
                                .k_src = self.wp_k_bind,
                                .v_src = self.wp_v_bind,
                                .kv_tiles = gqa.kv_tiles_binding,
                                .num_kv_heads = self.config.num_key_value_heads,
                                .k_head_dim = gqa.k_head_dim,
                                .v_head_dim = gqa.v_head_dim,
                                .num_tokens = m,
                                .start_pos = base_pos,
                                .chunk_tokens = self.chunk_tokens,
                                .num_retired_chunks = self.num_retired_chunks,
                                .ring_capacity = 0,
                            }, true);
                        }
                    } else {
                        try self.attn_pipes.encodePrefillQkNormRopeKvWrite(frame, .{
                            .q = self.wp_q_bind,
                            .k = self.wp_k_bind,
                            .v = self.wp_v_bind,
                            .q_norm = gqa.q_norm,
                            .k_norm = gqa.k_norm,
                            .kv_tiles = gqa.kv_tiles_binding,
                            .num_tokens = m,
                            .num_q_heads = self.config.num_attention_heads,
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .start_pos = base_pos,
                            .chunk_tokens = self.chunk_tokens,
                            .num_retired_chunks = self.num_retired_chunks,
                            .kv_only = false,
                            .rms_eps = self.config.rms_norm_eps,
                            .rope_theta = self.config.rope_theta,
                            .norm_dtype = gqa.qk_norm_dtype,
                        }, true);
                    }
                }
            } else {
                if (skip_last_rest) return;
                const q_src = if (tail_m1_last) last_x_norm_bind else self.wp_x_norm_bind;
                try self.encodeLinearGemmWithTile(frame, gqa.q_proj, q_src, self.wp_q_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .q_proj, q_src, self.wp_q_bind, eff_m, gqa.q_proj.k, gqa.q_proj.n, true);
                }
                if (use_g26) {
                    try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                        .q = self.wp_q_bind,
                        .k = self.wp_k_bind,
                        .v = self.wp_v_bind,
                        .q_norm = gqa.q_norm,
                        .k_norm = gqa.k_norm,
                        .norm_dtype = gqa.qk_norm_dtype,
                        .positions_3d = if (tail_m1_last) last_p3d_bind else self.wp_pos3d_bind,
                        .num_tokens = eff_m,
                        .num_q_heads = self.config.num_attention_heads,
                        .num_kv_heads = self.config.num_key_value_heads,
                        .k_head_dim = gqa.k_head_dim,
                        .v_head_dim = gqa.v_head_dim,
                        .rotary_dim = gqa.rotary_dim,
                        .start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                        .mrope = eff_mrope,
                        .yarn = self.config.yarn,
                        .chunk_tokens = self.chunk_tokens,
                        .kv_only = false,
                        .write_to_tiles = false,
                        .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                        .rms_eps = self.config.rms_norm_eps,
                        .rope_theta = self.config.rope_theta,
                        .v_scale = self.config.attention_value_scale,
                    }, true);
                } else {
                    // Rotate Q in-place without overwriting committed r = 0 KvTiles using QsaPrefillRope (write_to_tiles = false, 1D RoPE).
                    try self.hybrid_pipes.encodeQsaPrefillRope(frame, .{
                        .q = self.wp_q_bind,
                        .k = self.wp_k_bind,
                        .v = self.wp_v_bind,
                        .q_norm = gqa.q_norm,
                        .k_norm = gqa.k_norm,
                        .norm_dtype = gqa.qk_norm_dtype,
                        .num_tokens = eff_m,
                        .num_q_heads = self.config.num_attention_heads,
                        .num_kv_heads = self.config.num_key_value_heads,
                        .head_dim = self.config.head_dim,
                        .start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                        .mrope = .{ .section = .{ self.config.head_dim / 2, 0, 0 } },
                        .chunk_tokens = self.chunk_tokens,
                        .kv_only = false,
                        .write_to_tiles = false,
                        .rms_eps = self.config.rms_norm_eps,
                        .rope_theta = self.config.rope_theta,
                    }, true);
                }
            }

            if (use_g26) {
                try self.attn_pipes.encodeG26GqaPrefill(frame, .{
                    .q = self.wp_q_bind,
                    .kv_tiles = gqa.kv_tiles_binding,
                    .sink_bias = gqa.sink_bias,
                    .sink_dtype = @backingInt(gqa.sink_bias_dtype),
                    .out = self.wp_attn_out_bind,
                    .num_q = eff_m,
                    .q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                    .kv_len = kv_len_after,
                    .num_q_heads = self.config.num_attention_heads,
                    .num_kv_heads = self.config.num_key_value_heads,
                    .k_head_dim = gqa.k_head_dim,
                    .v_head_dim = gqa.v_head_dim,
                    .chunk_tokens = self.chunk_tokens,
                    .num_retired_chunks = if (has_retired) self.num_retired_chunks else 0,
                }, true);
            } else {
                try self.attn_pipes.encodeGqaCausalPrefillFlashAttn(frame, .{
                    .q = self.wp_q_bind,
                    .kv_tiles = gqa.kv_tiles_binding,
                    .retired_pool = rpool_bind,
                    .retired_chunk_ids = if (has_retired) gqa.retired_ids_binding else null,
                    .out = self.wp_attn_out_bind,
                    .num_q = eff_m,
                    .q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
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
            if (gqa.q_gate_proj) |qgp| {
                const q_src = if (tail_m1_last) last_x_norm_bind else self.wp_x_norm_bind;
                try self.encodeLinearGemmWithTile(frame, qgp, q_src, self.wp_gdn_z_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .gate_attn, q_src, self.wp_gdn_z_bind, eff_m, qgp.k, qgp.n, true);
                }
                try self.attn_pipes.encodeMulSigmoidF16(frame, .{
                    .out = self.wp_attn_out_bind,
                    .gate = self.wp_gdn_z_bind,
                    .count = eff_m * self.config.globalAttnOutDim(),
                }, true);
            }
            try self.encodeLinearGemmWithTile(frame, gqa.o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, true, true);
            if (self.hasActiveLora()) {
                _ = try self.encodeLoraSingle(frame, l, .o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, gqa.o_proj.k, gqa.o_proj.n, true);
            }
        },
        .swa => |*swa| {
            const swa_k_dim = swa.num_kv_heads * swa.k_head_dim;
            const swa_v_dim = swa.num_kv_heads * swa.v_head_dim;
            const k_chunk_bind: metal.BufferBinding = if (multi_loop)
                .{ .buffer = self.scratch_buf, .offset = swa.wp_k_off }
            else
                self.wp_k_bind;
            const v_chunk_bind: metal.BufferBinding = if (multi_loop)
                .{ .buffer = self.scratch_buf, .offset = swa.wp_v_off }
            else
                self.wp_v_bind;
            const mrope_ms = self.config.mrope_section;
            const mrope_sum2 = (mrope_ms.section[0] + mrope_ms.section[1] + mrope_ms.section[2]) * 2;
            const eff_mrope: hybrid.MropeSection = if ((mrope_ms.section[1] > 0 or mrope_ms.section[2] > 0) and mrope_sum2 == swa.rotary_dim)
                mrope_ms
            else
                hybrid.MropeSection.text1d(swa.rotary_dim);
            const last_p3d_bind: metal.BufferBinding = .{
                .buffer = self.scratch_buf,
                .offset = self.wp_pos3d_bind.offset + @as(u64, m - 1) * @sizeOf(hybrid.Pos3D),
            };

            if (loop_step == 0) {
                if (skip_last_rest) {
                    try self.encodeLinearGemmWithTile(frame, swa.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, true);
                    try self.encodeLinearGemmWithTile(frame, swa.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
                    }
                    try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                        .q = self.wp_q_bind,
                        .k = self.wp_k_bind,
                        .v = self.wp_v_bind,
                        .q_norm = swa.q_norm,
                        .k_norm = swa.k_norm,
                        .norm_dtype = swa.qk_norm_dtype,
                        .positions_3d = self.wp_pos3d_bind,
                        .k_out = k_chunk_bind,
                        .v_out = v_chunk_bind,
                        .num_tokens = m,
                        .num_q_heads = swa.num_q_heads,
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .rotary_dim = swa.rotary_dim,
                        .start_pos = base_pos,
                        .mrope = eff_mrope,
                        .yarn = self.config.yarn,
                        .chunk_tokens = swa.kv_ring.chunk_tokens,
                        .ring_capacity = swa.kv_ring.ring_capacity,
                        .kv_only = true,
                        .write_to_tiles = false,
                        .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                        .rms_eps = self.config.rms_norm_eps,
                        .rope_theta = swa.rope_theta,
                        .v_scale = self.config.attention_value_scale,
                    }, true);
                    try self.hybrid_pipes.encodeG26KvCommit(frame, .{
                        .k_src = k_chunk_bind,
                        .v_src = v_chunk_bind,
                        .kv_tiles = swa.kv_ring.tileTableBinding(self.scratch_buf),
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .num_tokens = m,
                        .start_pos = base_pos,
                        .chunk_tokens = swa.kv_ring.chunk_tokens,
                        .ring_capacity = swa.kv_ring.ring_capacity,
                    }, true);
                    return;
                } else if (tail_m1_last) {
                    try self.encodeLinearGemmWithTile(frame, swa.k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, true, true);
                    try self.encodeLinearGemmWithTile(frame, swa.v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, true, false);
                    try self.encodeLinearGemv(frame, swa.q_proj, last_x_norm_bind, self.wp_q_bind, false);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .q_proj, last_x_norm_bind, self.wp_q_bind, 1, swa.q_proj.k, swa.q_proj.n, true);
                    }
                    try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                        .q = self.wp_q_bind,
                        .k = self.wp_k_bind,
                        .v = self.wp_v_bind,
                        .q_norm = swa.q_norm,
                        .k_norm = swa.k_norm,
                        .norm_dtype = swa.qk_norm_dtype,
                        .positions_3d = self.wp_pos3d_bind,
                        .k_out = k_chunk_bind,
                        .v_out = v_chunk_bind,
                        .num_tokens = m - 1,
                        .num_q_heads = swa.num_q_heads,
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .rotary_dim = swa.rotary_dim,
                        .start_pos = base_pos,
                        .mrope = eff_mrope,
                        .yarn = self.config.yarn,
                        .chunk_tokens = swa.kv_ring.chunk_tokens,
                        .ring_capacity = swa.kv_ring.ring_capacity,
                        .kv_only = true,
                        .write_to_tiles = false,
                        .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                        .rms_eps = self.config.rms_norm_eps,
                        .rope_theta = swa.rope_theta,
                        .v_scale = self.config.attention_value_scale,
                    }, true);
                    const last_k_in: metal.BufferBinding = .{
                        .buffer = self.scratch_buf,
                        .offset = self.wp_k_bind.offset + @as(u64, m - 1) * swa_k_dim * @sizeOf(f16),
                    };
                    const last_v_in: metal.BufferBinding = .{
                        .buffer = self.scratch_buf,
                        .offset = self.wp_v_bind.offset + @as(u64, m - 1) * swa_v_dim * @sizeOf(f16),
                    };
                    const last_k_out: metal.BufferBinding = .{
                        .buffer = self.scratch_buf,
                        .offset = k_chunk_bind.offset + @as(u64, m - 1) * swa_k_dim * @sizeOf(f16),
                    };
                    const last_v_out: metal.BufferBinding = .{
                        .buffer = self.scratch_buf,
                        .offset = v_chunk_bind.offset + @as(u64, m - 1) * swa_v_dim * @sizeOf(f16),
                    };
                    try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                        .q = self.wp_q_bind,
                        .k = last_k_in,
                        .v = last_v_in,
                        .q_norm = swa.q_norm,
                        .k_norm = swa.k_norm,
                        .norm_dtype = swa.qk_norm_dtype,
                        .positions_3d = last_p3d_bind,
                        .k_out = last_k_out,
                        .v_out = last_v_out,
                        .num_tokens = 1,
                        .num_q_heads = swa.num_q_heads,
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .rotary_dim = swa.rotary_dim,
                        .start_pos = base_pos + m - 1,
                        .mrope = eff_mrope,
                        .yarn = self.config.yarn,
                        .chunk_tokens = swa.kv_ring.chunk_tokens,
                        .ring_capacity = swa.kv_ring.ring_capacity,
                        .kv_only = false,
                        .write_to_tiles = false,
                        .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                        .rms_eps = self.config.rms_norm_eps,
                        .rope_theta = swa.rope_theta,
                        .v_scale = self.config.attention_value_scale,
                    }, false);
                } else {
                    try self.encodeQkvProj(frame, swa.q_proj, swa.k_proj, swa.v_proj, self.wp_x_norm_bind, self.wp_q_bind, self.wp_k_bind, self.wp_v_bind, m, .gemm_wide, true);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(frame, l, .q_proj, self.wp_x_norm_bind, self.wp_q_bind, m, swa.q_proj.k, swa.q_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .k_proj, self.wp_x_norm_bind, self.wp_k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
                        _ = try self.encodeLoraSingle(frame, l, .v_proj, self.wp_x_norm_bind, self.wp_v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
                    }
                    try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                        .q = self.wp_q_bind,
                        .k = self.wp_k_bind,
                        .v = self.wp_v_bind,
                        .q_norm = swa.q_norm,
                        .k_norm = swa.k_norm,
                        .norm_dtype = swa.qk_norm_dtype,
                        .positions_3d = self.wp_pos3d_bind,
                        .k_out = k_chunk_bind,
                        .v_out = v_chunk_bind,
                        .num_tokens = m,
                        .num_q_heads = swa.num_q_heads,
                        .num_kv_heads = swa.num_kv_heads,
                        .k_head_dim = swa.k_head_dim,
                        .v_head_dim = swa.v_head_dim,
                        .rotary_dim = swa.rotary_dim,
                        .start_pos = base_pos,
                        .mrope = eff_mrope,
                        .yarn = self.config.yarn,
                        .chunk_tokens = swa.kv_ring.chunk_tokens,
                        .ring_capacity = swa.kv_ring.ring_capacity,
                        .kv_only = false,
                        .write_to_tiles = false,
                        .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                        .rms_eps = self.config.rms_norm_eps,
                        .rope_theta = swa.rope_theta,
                        .v_scale = self.config.attention_value_scale,
                    }, true);
                }
            } else {
                if (skip_last_rest) return;
                const q_src = if (tail_m1_last) last_x_norm_bind else self.wp_x_norm_bind;
                try self.encodeLinearGemmWithTile(frame, swa.q_proj, q_src, self.wp_q_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .q_proj, q_src, self.wp_q_bind, eff_m, swa.q_proj.k, swa.q_proj.n, true);
                }
                try self.hybrid_pipes.encodeG26QkNormRopeKv(frame, .{
                    .q = self.wp_q_bind,
                    .k = self.wp_k_bind,
                    .v = self.wp_v_bind,
                    .q_norm = swa.q_norm,
                    .k_norm = swa.k_norm,
                    .norm_dtype = swa.qk_norm_dtype,
                    .positions_3d = if (tail_m1_last) last_p3d_bind else self.wp_pos3d_bind,
                    .num_tokens = eff_m,
                    .num_q_heads = swa.num_q_heads,
                    .num_kv_heads = swa.num_kv_heads,
                    .k_head_dim = swa.k_head_dim,
                    .v_head_dim = swa.v_head_dim,
                    .rotary_dim = swa.rotary_dim,
                    .start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                    .mrope = eff_mrope,
                    .yarn = self.config.yarn,
                    .chunk_tokens = swa.kv_ring.chunk_tokens,
                    .ring_capacity = swa.kv_ring.ring_capacity,
                    .kv_only = false,
                    .write_to_tiles = false,
                    .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                    .rms_eps = self.config.rms_norm_eps,
                    .rope_theta = swa.rope_theta,
                    .v_scale = self.config.attention_value_scale,
                }, true);
            }

            try self.hybrid_pipes.encodeG26SwaAttn(frame, .{
                .q = self.wp_q_bind,
                .kv_tiles = if (base_pos > 0) swa.kv_ring.tileTableBinding(self.scratch_buf) else null,
                .k_extra = k_chunk_bind,
                .v_extra = v_chunk_bind,
                .sink_bias = swa.sink_bias,
                .sink_dtype = swa.sink_bias_dtype,
                .out = self.wp_attn_out_bind,
                .num_q = eff_m,
                .q_start_pos = if (tail_m1_last) base_pos + m - 1 else base_pos,
                .chunk_start_pos = base_pos,
                .kv_len = kv_len_after,
                .num_q_heads = swa.num_q_heads,
                .num_kv_heads = swa.num_kv_heads,
                .k_head_dim = swa.k_head_dim,
                .v_head_dim = swa.v_head_dim,
                .window_size = swa.kv_ring.window_size,
                .ring_capacity = swa.kv_ring.ring_capacity,
                .chunk_tokens = swa.kv_ring.chunk_tokens,
                .is_prefill = true,
            }, true);
            if (loop_step == 0) {
                try self.hybrid_pipes.encodeG26KvCommit(frame, .{
                    .k_src = k_chunk_bind,
                    .v_src = v_chunk_bind,
                    .kv_tiles = swa.kv_ring.tileTableBinding(self.scratch_buf),
                    .num_kv_heads = swa.num_kv_heads,
                    .k_head_dim = swa.k_head_dim,
                    .v_head_dim = swa.v_head_dim,
                    .num_tokens = m,
                    .start_pos = base_pos,
                    .chunk_tokens = swa.kv_ring.chunk_tokens,
                    .ring_capacity = swa.kv_ring.ring_capacity,
                }, true);
            }
            try self.encodeLinearGemmWithTile(frame, swa.o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, true, true);
            if (self.hasActiveLora()) {
                _ = try self.encodeLoraSingle(frame, l, .o_proj, self.wp_attn_out_bind, self.wp_proj_out_bind, eff_m, swa.o_proj.k, swa.o_proj.n, true);
            }
        },
        .mla_csa2 => |*mla| {
            var f_opt: ?metal.Compute.Frame = frame.*;
            try self.execMlaCsa2LayerForward(&f_opt, l, mla, base_pos, m, loop_step, true, true, null);
            if (f_opt) |fo| {
                frame.* = fo;
            } else {
                frame.* = try self.compute.beginFrame(self.timeout_ms);
                self.beginLoraFrame(frame.slot);
            }
        },
        .kda => |kda| {
            var f_opt: ?metal.Compute.Frame = frame.*;
            try self.execKdaLayerForward(&f_opt, l, kda, m, loop_step, true, true);
            if (f_opt) |fo| {
                frame.* = fo;
            } else {
                frame.* = try self.compute.beginFrame(self.timeout_ms);
                self.beginLoraFrame(frame.slot);
            }
        },
        .mla_dsa => |mla| {
            var f_opt: ?metal.Compute.Frame = frame.*;
            try self.execMlaDsaLayerForward(&f_opt, l, mla, base_pos, m, loop_step, true, true);
            if (f_opt) |fo| {
                frame.* = fo;
            } else {
                frame.* = try self.compute.beginFrame(self.timeout_ms);
                self.beginLoraFrame(frame.slot);
            }
        },
        .ds_v41_mla => |*ds| {
            var f_opt: ?metal.Compute.Frame = frame.*;
            try self.execDsV41AttnForward(&f_opt, l, ds, base_pos, m, loop_step, is_final_pass, true, false);
            if (f_opt) |fo| {
                frame.* = fo;
            } else {
                frame.* = try self.compute.beginFrame(self.timeout_ms);
                self.beginLoraFrame(frame.slot);
            }
        },
    }

    // Post-attention residual update & post-attention RMSNorm (`M9.4` Qwen3.8 HC, `G10` Mega-mHC, `G27` 20-step Sinkhorn mHC, 4-branch GR, or single-stream).
    if (self.has_qwen4_hc) {
        try self.encodeQwen4HcPost(frame, true, eff_m, self.wp_proj_out_bind, true);
        try self.encodeQwen4HcPre(frame, layer.qwen4_hc.?.mlp, true, eff_m, self.wp_x_norm_bind, true);
    } else if (self.wp_mhc_arena) |*mhc| {
        try self.encodeLayerMhcPost(frame, mhc.binding(self.scratch_buf), self.wp_proj_out_bind, layer, false, true, eff_m, true);
        try self.encodeLayerMhcPre(frame, mhc.binding(self.scratch_buf), layer, true, true, layer.post_attention_layernorm, self.wp_x_norm_bind, eff_m, true);
    } else {
        if (self.wp_gr_arena) |*gr| {
            const stream_eff: metal.BufferBinding = if (tail_m1_last)
                .{ .buffer = self.scratch_buf, .offset = gr.base_offset + @as(u64, m - 1) * h * @sizeOf(f16) }
            else
                gr.binding(self.scratch_buf);
            const decay_eff: metal.BufferBinding = if (tail_m1_last)
                .{ .buffer = self.scratch_buf, .offset = self.wp_gr_decay_bind.offset + @as(u64, m - 1) * 4 * 4 }
            else
                self.wp_gr_decay_bind;
            const gwrite_eff: metal.BufferBinding = if (tail_m1_last)
                .{ .buffer = self.scratch_buf, .offset = self.wp_gr_g_write_bind.offset + @as(u64, m - 1) * 4 * 4 }
            else
                self.wp_gr_g_write_bind;
            const gread_eff: metal.BufferBinding = if (tail_m1_last)
                .{ .buffer = self.scratch_buf, .offset = self.wp_gr_g_read_bind.offset + @as(u64, m - 1) * 4 * 4 }
            else
                self.wp_gr_g_read_bind;
            try self.hybrid_pipes.encodeGrWriteGate(frame, .{
                .stream = stream_eff,
                .y_delta = self.wp_proj_out_bind,
                .decay = decay_eff,
                .g_write = gwrite_eff,
                .m = eff_m,
                .hidden_dim = h,
                .branch_token_stride = w_stride,
            }, true);
            try self.hybrid_pipes.encodeGrReadGate(frame, .{
                .stream = stream_eff,
                .g_read = gread_eff,
                .x_in = eff_x_bind,
                .m = eff_m,
                .hidden_dim = h,
                .branch_token_stride = w_stride,
            }, true);
            try self.attn_pipes.encodeRmsNorm(frame, .{
                .x = eff_x_bind,
                .w = layer.post_attention_layernorm.binding,
                .y = self.wp_x_norm_bind,
                .num_rows = eff_m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.post_attention_layernorm.dtype,
                .unit_offset = self.config.rmsnorm_unit_offset,
            }, true);
        } else {
            try self.encodeResidualThenRmsNorm(
                frame,
                eff_x_bind,
                self.wp_proj_out_bind,
                layer.post_attention_layernorm,
                self.wp_x_norm_bind,
                eff_m,
                true,
            );
        }
    }

    switch (self.config.layerFfnKind(l)) {
        .dense_swiglu => {
            const gu_lora_mask = lora.TargetProjection.gate_proj.bit() | lora.TargetProjection.up_proj.bit();
            if (self.hasActiveLoraMask(l, gu_lora_mask)) {
                try self.encodeLinearGemmWithTile(frame, layer.dense_gate, self.wp_x_norm_bind, self.wp_dense_gate_bind, eff_m, true, true);
                try self.encodeLinearGemmWithTile(frame, layer.dense_up, self.wp_x_norm_bind, self.wp_dense_up_bind, eff_m, true, false);
                _ = try self.encodeLoraSingle(frame, l, .gate_proj, self.wp_x_norm_bind, self.wp_dense_gate_bind, eff_m, layer.dense_gate.k, layer.dense_gate.n, true);
                _ = try self.encodeLoraSingle(frame, l, .up_proj, self.wp_x_norm_bind, self.wp_dense_up_bind, eff_m, layer.dense_up.k, layer.dense_up.n, true);
                try self.moe_pipes.encodeSiluMul(frame, .{
                    .gate = self.wp_dense_gate_bind,
                    .up = self.wp_dense_up_bind,
                    .out = self.wp_dense_act_bind,
                    .count = eff_m * self.config.intermediate_size,
                    .swiglu_limit = self.config.layerExpertSwigluLimit(l),
                }, true);
            } else {
                try self.encodeDenseGateUpAct(
                    frame,
                    layer.dense_gate,
                    layer.dense_up,
                    self.wp_x_norm_bind,
                    self.wp_dense_gate_bind,
                    self.wp_dense_up_bind,
                    self.wp_dense_act_bind,
                    eff_m,
                    .gemm_wide,
                    self.config.layerExpertSwigluLimit(l),
                    true,
                );
            }
            if (self.has_qwen4_hc) {
                try self.encodeLinearGemmWithTile(frame, layer.dense_down, self.wp_dense_act_bind, self.wp_proj_out_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .down_proj, self.wp_dense_act_bind, self.wp_proj_out_bind, eff_m, layer.dense_down.k, layer.dense_down.n, true);
                }
                try self.encodeQwen4HcPost(frame, true, eff_m, self.wp_proj_out_bind, true);
            } else if (self.wp_mhc_arena) |*mhc| {
                try self.encodeLinearGemmWithTile(frame, layer.dense_down, self.wp_dense_act_bind, self.wp_proj_out_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .down_proj, self.wp_dense_act_bind, self.wp_proj_out_bind, eff_m, layer.dense_down.k, layer.dense_down.n, true);
                }
                try self.encodeLayerMhcPost(frame, mhc.binding(self.scratch_buf), self.wp_proj_out_bind, layer, true, true, eff_m, true);
            } else if (self.wp_gr_arena) |*gr| {
                try self.encodeLinearGemmWithTile(frame, layer.dense_down, self.wp_dense_act_bind, self.wp_proj_out_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .down_proj, self.wp_dense_act_bind, self.wp_proj_out_bind, eff_m, layer.dense_down.k, layer.dense_down.n, true);
                }
                const stream_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = self.scratch_buf, .offset = gr.base_offset + @as(u64, m - 1) * h * @sizeOf(f16) }
                else
                    gr.binding(self.scratch_buf);
                const decay_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = self.scratch_buf, .offset = self.wp_gr_decay_bind.offset + @as(u64, m - 1) * 4 * 4 }
                else
                    self.wp_gr_decay_bind;
                const gwrite_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = self.scratch_buf, .offset = self.wp_gr_g_write_bind.offset + @as(u64, m - 1) * 4 * 4 }
                else
                    self.wp_gr_g_write_bind;
                try self.hybrid_pipes.encodeGrWriteGate(frame, .{
                    .stream = stream_eff,
                    .y_delta = self.wp_proj_out_bind,
                    .decay = decay_eff,
                    .g_write = gwrite_eff,
                    .m = eff_m,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                }, true);
            } else if (self.enable_g18_fusion and (eff_m == 1 or eff_m >= 64) and !self.hasActiveLoraFor(l, .down_proj)) {
                try self.encodeLinearGemmWithTileResidual(frame, layer.dense_down, self.wp_dense_act_bind, eff_x_bind, eff_x_bind, eff_m, true, true);
            } else {
                try self.encodeLinearGemmWithTile(frame, layer.dense_down, self.wp_dense_act_bind, self.wp_proj_out_bind, eff_m, true, true);
                if (self.hasActiveLora()) {
                    _ = try self.encodeLoraSingle(frame, l, .down_proj, self.wp_dense_act_bind, self.wp_proj_out_bind, eff_m, layer.dense_down.k, layer.dense_down.n, true);
                }
                try self.moe_pipes.encodeResidualAdd(frame, .{
                    .x = eff_x_bind,
                    .delta = self.wp_proj_out_bind,
                    .count = eff_m * h,
                }, true);
            }
        },
        .moe_swiglu => {
            const ws_ptr = &(self.wp_moe_ws.?);
            const layer_top_k = self.config.layerTopK(l);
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
            const needs_proj_out = (self.wp_gr_arena != null or self.wp_mhc_arena != null or self.has_qwen4_hc);
            const residual_bind: ?metal.BufferBinding = if (needs_proj_out) null else eff_x_bind;
            const out_bind: metal.BufferBinding = if (needs_proj_out) self.wp_proj_out_bind else eff_x_bind;
            const moe_args: moe.MoELayerArgs = .{
                .x = self.wp_x_norm_bind,
                .router = router_src,
                .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
                .expert_table = layer.expert_table,
                .workspace = ws_ptr,
                .workspace_buf = self.scratch_buf,
                .residual = residual_bind,
                .out = out_bind,
                .m = eff_m,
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
            };
            if (layer.has_remote_experts and self.cluster_coordinator != null) {
                var f_opt: ?metal.Compute.Frame = frame.*;
                try self.execClusterMoeFfn(&f_opt, l, layer, ws_ptr, router_src, self.wp_x_norm_bind, self.wp_x_norm_host, self.wp_proj_out_bind, self.wp_proj_out_host, eff_x_bind, eff_m, layer_top_k, needs_proj_out);
                frame.* = f_opt orelse try self.compute.beginFrame(self.timeout_ms);
                self.beginLoraFrame(frame.slot);
            } else if (layer.has_cold_experts and self.cold_rt != null) {
                try self.execWideColdMoeFfn(frame, l, layer, ws_ptr, router_src, moe_args);
            } else {
                try self.encodeMoELayerDispatch(frame, layer, moe_args, true);
            }
            if (self.has_qwen4_hc) {
                try self.encodeQwen4HcPost(frame, true, eff_m, self.wp_proj_out_bind, true);
            } else if (self.wp_mhc_arena) |*mhc| {
                try self.encodeLayerMhcPost(frame, mhc.binding(self.scratch_buf), self.wp_proj_out_bind, layer, true, true, eff_m, true);
            } else if (self.wp_gr_arena) |*gr| {
                const stream_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = self.scratch_buf, .offset = gr.base_offset + @as(u64, m - 1) * h * @sizeOf(f16) }
                else
                    gr.binding(self.scratch_buf);
                const decay_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = self.scratch_buf, .offset = self.wp_gr_decay_bind.offset + @as(u64, m - 1) * 4 * 4 }
                else
                    self.wp_gr_decay_bind;
                const gwrite_eff: metal.BufferBinding = if (tail_m1_last)
                    .{ .buffer = self.scratch_buf, .offset = self.wp_gr_g_write_bind.offset + @as(u64, m - 1) * 4 * 4 }
                else
                    self.wp_gr_g_write_bind;
                try self.hybrid_pipes.encodeGrWriteGate(frame, .{
                    .stream = stream_eff,
                    .y_delta = self.wp_proj_out_bind,
                    .decay = decay_eff,
                    .g_write = gwrite_eff,
                    .m = eff_m,
                    .hidden_dim = h,
                    .branch_token_stride = w_stride,
                }, true);
            }
        },
    }

    // Capture EAGLE-3 aux taps on final loop pass if enabled.
    if (self.enable_feature_taps and self.enable_aux_taps and is_final_pass and !tail_m1_last) {
        for (self.aux_layer_ids, 0..) |tap_l, slot| {
            if (tap_l == @as(u32, @intCast(l))) {
                if (self.has_qwen4_hc) {
                    if (self.qwen4_hc_mixer) |mixer| {
                        try self.encodeQwen4HcPre(frame, mixer, true, m, self.wp_x_bind, true);
                    } else {
                        try self.flushPendingQwen4HcPost(frame, true, m, true);
                    }
                } else if (self.wp_gr_arena) |*gr| {
                    try self.hybrid_pipes.encodeGrCollapse(frame, .{
                        .stream = gr.binding(self.scratch_buf),
                        .out = self.wp_x_bind,
                        .mode = .mean,
                        .m = m,
                        .hidden_dim = h,
                        .branch_token_stride = w_stride,
                    }, true);
                } else if (self.wp_mhc_arena) |*mhc| {
                    try self.encodeMhcCollapseAny(frame, mhc.binding(self.scratch_buf), self.wp_x_bind, true, m, true);
                }
                try self.moe_pipes.encodeCopyStrided(frame, .{
                    .src = self.wp_x_bind,
                    .dst = self.accepted_aux_bind,
                    .num_rows = m,
                    .copy_cols = h,
                    .src_stride = h,
                    .dst_stride = 3 * h,
                    .dst_col_off = @as(u32, @intCast(slot)) * h,
                }, true);
            }
        }
    }

    // Capture pure-GraphModel `DFlash` target hidden taps into circular GPU ring (or last-token staging).
    // For Qwen4 HC (`post_next_hc_mix`), `tap_l + 1 < layers.len` is captured at pre-attention of
    // `layers[tap_l + 1].attn_hc`, and `tap_l == layers.len - 1` is captured right after the
    // single post-loop `hc_mixer` in `prefillWideChunk`.
    if (!self.has_qwen4_hc and is_final_pass and !tail_m1_last and self.dflare_tap_count > 0 and (self.hasDFlareCtxHistory() or self.dflare_taps_gpu_off > 0)) {
        const tap_slot_bytes: u64 = @as(u64, self.max_tree_nodes) * h * @sizeOf(f16);
        for (self.dflare_target_layers[0..self.dflare_tap_count], 0..) |tap_l, slot| {
            if (tap_l == @as(u32, @intCast(l))) {
                if (self.wp_gr_arena) |*gr| {
                    try self.hybrid_pipes.encodeGrCollapse(frame, .{
                        .stream = gr.binding(self.scratch_buf),
                        .out = self.wp_x_bind,
                        .mode = .mean,
                        .m = m,
                        .hidden_dim = h,
                        .branch_token_stride = w_stride,
                    }, true);
                } else if (self.wp_mhc_arena) |*mhc| {
                    try self.encodeMhcCollapseAny(frame, mhc.binding(self.scratch_buf), self.wp_x_bind, true, m, true);
                }
                if (self.hasDFlareCtxHistory()) {
                    try self.hybrid_pipes.encodeG26CaptureTapRing(frame, .{
                        .src = self.wp_x_bind,
                        .ring = .{ .buffer = self.scratch_buf, .offset = self.dflare_ctx_hist_off },
                        .num_rows = m,
                        .hidden_size = h,
                        .base_pos = base_pos,
                        .ring_cap = self.dflare_ctx_hist_cap,
                        .num_taps = @intCast(self.dflare_tap_count),
                        .tap_idx = @intCast(slot),
                    }, true);
                } else if (self.dflare_taps_gpu_off > 0) {
                    const last_src: metal.BufferBinding = .{
                        .buffer = self.wp_x_bind.buffer,
                        .offset = self.wp_x_bind.offset + @as(u64, m - 1) * h * @sizeOf(f16),
                    };
                    try self.moe_pipes.encodeCopyStrided(frame, .{
                        .src = last_src,
                        .dst = .{ .buffer = self.scratch_buf, .offset = self.dflare_taps_gpu_off + @as(u64, @intCast(slot)) * tap_slot_bytes },
                        .num_rows = 1,
                        .copy_cols = h,
                        .src_stride = h,
                        .dst_stride = h,
                    }, true);
                }
            }
        }
    }
}

fn computeMaxColdWindowEnd(
    crt: *const ColdRuntime,
    layer: usize,
    unique_experts: []const u32,
    start: usize,
    cap_ge: [cache_mod.MAX_SLOT_CLASSES]u32,
) usize {
    const class_count: usize = crt.pool.class_count;
    const row_base: usize = layer * @as(usize, crt.expert_cache.num_experts);
    var need_ge: [cache_mod.MAX_SLOT_CLASSES]u32 = @splat(0);
    var end: usize = start;
    while (end < unique_experts.len) : (end += 1) {
        const eid: usize = unique_experts[end];
        if (eid >= crt.expert_cache.num_experts) break;
        const placement = crt.expert_cache.records[row_base + eid].placement orelse break;
        switch (placement) {
            .local_wired_ram => continue,
            .thunderbolt_peer => break,
            .local_nvme_ssd => |cold| {
                const needed_bytes: usize = @intCast(cold.totalBlobBytes());
                const c_opt = crt.pool.classForBytes(needed_bytes);
                if (c_opt == null) break;
                const c: usize = c_opt.?;
                var fits = true;
                for (0..@min(c + 1, class_count)) |ci| {
                    if (need_ge[ci] + 1 > cap_ge[ci]) {
                        fits = false;
                        break;
                    }
                }
                if (!fits) break;
                for (0..@min(c + 1, class_count)) |ci| {
                    need_ge[ci] += 1;
                }
            },
        }
    }
    return end;
}

/// P4: Windowed cold-capable wide-prefill MoE FFN (`M <= 256`).
/// Encodes RouterProj + RouteTopK into the open `frame`, flushes & waits (releasing
/// any prior layer's `pending_frame_pins`), reopens `frame` (+ `beginLoraFrame`),
/// optionally applies `filterColdTailWorkspace`, and acquires active cold experts via
/// `acquireLayerBatchPinned`. When all `num_unique` experts fit in one window, runs
/// a single `encodeMoEFfnOnlyDispatch` leaving `frame` open; when slots are tighter
/// than `num_unique` (e.g. `--cold-slots 32`), partitions into zero-alloc class-safe
/// sub-windows accumulating disjoint `(tok, k)` FP32 rows into `ws.down_out` and
/// running `encodeReduce` + `shared_expert` ONCE on the final sub-window so
/// `error.NoEvictableSlot` is structurally impossible.
pub fn execWideColdMoeFfn(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    l: usize,
    layer: *GraphLayerWeights,
    ws_ptr: *moe.MoeWorkspace,
    router_src_in: moe.RouterSource,
    moe_args: moe.MoELayerArgs,
) GraphStepError!void {
    const crt = self.cold_rt.?;
    const h: u32 = self.config.hidden_size;
    const eff_m: u32 = moe_args.m;
    const layer_top_k: u32 = moe_args.top_k;
    const logits_bind: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = ws_ptr.router_logits_off };

    var resolved_router = router_src_in;
    const router_uses_qf = dequant.usesQuantFormats(layer.router_amf_dtype, layer.router_group_size);
    if (router_uses_qf and resolved_router != .logits) {
        const qfp = if (self.qf_pipes) |*p| p else return error.PipelineNotInitialized;
        const r_dt = quant_formats.DType.fromAmf(layer.router_amf_dtype) orelse return error.InvalidBatchSize;
        resolved_router = .{ .quant_format = .{
            .dtype = r_dt,
            .group_size = layer.router_group_size,
            .tensor_scale_per_row = layer.router_tensor_scale_per_row,
            .qweight = layer.router_binding,
            .params = layer.router_scale_bias,
            .qf_pipes = qfp,
        } };
    }

    // 1. Router projection -> `ws_ptr.router_logits` (`barrier_before = true`).
    switch (resolved_router) {
        .weights => |w| try self.moe_pipes.encodeRouterProj(frame, w.dtype, .{
            .x = moe_args.x,
            .router_weights = w.binding,
            .logits = logits_bind,
            .m = eff_m,
            .num_experts = self.config.num_experts,
            .hidden_size = h,
        }, true),
        .quant_weights => |qw| try self.moe_pipes.encodeRouterProjQuant(frame, qw.bits, .{
            .x = moe_args.x,
            .qweight = qw.qweight,
            .scale_bias = qw.scale_bias,
            .logits = logits_bind,
            .m = eff_m,
            .num_experts = self.config.num_experts,
            .hidden_size = h,
        }, true),
        .quant_format => |qfr| {
            if (eff_m == 1) {
                try qfr.qf_pipes.encodeGemv(frame, qfr.dtype, qfr.group_size, .{
                    .x = moe_args.x,
                    .qweight = qfr.qweight,
                    .params = qfr.params,
                    .y = logits_bind,
                    .n = self.config.num_experts,
                    .k = h,
                    .tensor_scale_per_row = qfr.tensor_scale_per_row,
                }, true);
            } else {
                try qfr.qf_pipes.encodeGemvBatch(frame, qfr.dtype, qfr.group_size, .{
                    .x = moe_args.x,
                    .qweight = qfr.qweight,
                    .params = qfr.params,
                    .y = logits_bind,
                    .m = eff_m,
                    .n = self.config.num_experts,
                    .k = h,
                    .tensor_scale_per_row = qfr.tensor_scale_per_row,
                }, true);
            }
        },
        .logits => {},
    }

    // 2. RouteTopK into `ws_ptr` (`barrier_before = true`, same Metal 4 frame).
    const router_is_f16 = (resolved_router == .quant_format);
    const route_logits_dt: moe.LogitsDType = if (router_is_f16) .f16 else .f32;
    const use_bkt = layer.is_hetero_moe and layer.expert_dtypes_binding != null;
    if (self.config.moe_scoring_sigmoid or self.config.moe_scoring_sqrtsoftplus or layer.router_bias != null) {
        const active_bias = if (self.ds_active_multimodal and layer.router_bias_vl != null) layer.router_bias_vl else layer.router_bias;
        const active_bias_dt = if (self.ds_active_multimodal and layer.router_bias_vl != null) layer.router_bias_vl_dtype else layer.router_bias_dtype;
        try self.hybrid_pipes.encodeG26MoeRouteSigmoid(frame, .{
            .logits = logits_bind,
            .logits_f16 = router_is_f16,
            .bias = active_bias,
            .bias_dtype = active_bias_dt,
            .sched_hdr = .{ .buffer = self.scratch_buf, .offset = ws_ptr.schedule_header_off },
            .unique_experts = .{ .buffer = self.scratch_buf, .offset = ws_ptr.unique_experts_off },
            .expert_token_offsets = .{ .buffer = self.scratch_buf, .offset = ws_ptr.expert_token_offsets_off },
            .token_indices = .{ .buffer = self.scratch_buf, .offset = ws_ptr.token_indices_off },
            .routing_weights = .{ .buffer = self.scratch_buf, .offset = ws_ptr.routing_weights_off },
            .slot_k_indices = .{ .buffer = self.scratch_buf, .offset = ws_ptr.slot_k_indices_off },
            .scratch_topk_experts = .{ .buffer = self.scratch_buf, .offset = ws_ptr.scratch_topk_experts_off },
            .scratch_topk_weights = .{ .buffer = self.scratch_buf, .offset = ws_ptr.scratch_topk_weights_off },
            .expert_schemes = if (use_bkt) layer.expert_dtypes_binding else null,
            .bucket_headers = if (use_bkt) .{ .buffer = self.scratch_buf, .offset = ws_ptr.bucket_headers_off } else null,
            .bucket_unique_experts = if (use_bkt) .{ .buffer = self.scratch_buf, .offset = ws_ptr.bucket_unique_experts_off } else null,
            .bucket_expert_token_offsets = if (use_bkt) .{ .buffer = self.scratch_buf, .offset = ws_ptr.bucket_expert_token_offsets_off } else null,
            .is_bucketed = use_bkt,
            .bucket_unique_stride = ws_ptr.bucket_unique_stride_u32,
            .bucket_offsets_stride = ws_ptr.bucket_offsets_stride_u32,
            .m = eff_m,
            .num_experts = self.config.num_experts,
            .top_k = layer_top_k,
            .norm_topk_prob = self.config.norm_topk_prob,
            .n_group = self.config.moe_n_group,
            .topk_group = self.config.moe_topk_group,
            .group_score_topk = self.config.moe_group_score_topk,
            .routed_scaling_factor = self.config.moe_routed_scaling_factor,
            .score_mode = if (self.config.moe_scoring_sqrtsoftplus) 1 else 0,
            .gate_up_groups_x_q = moe.gateUpGroupsXQ(self.config.moe_intermediate_size),
            .gate_up_groups_x_f = moe.gateUpGroupsXF(self.config.moe_intermediate_size),
            .down_groups_x = moe.downGroupsX(h),
            .down_groups_x_q8 = moe.downGroupsXQ8(h),
        }, true);
    } else if (use_bkt) {
        try self.moe_pipes.encodeRouteTopKBucketed(frame, route_logits_dt, .{
            .logits = logits_bind,
            .expert_schemes = layer.expert_dtypes_binding.?,
            .workspace = ws_ptr,
            .workspace_buf = self.scratch_buf,
            .m = eff_m,
            .num_experts = self.config.num_experts,
            .top_k = layer_top_k,
            .norm_topk_prob = self.config.norm_topk_prob,
            .hidden_size = h,
            .intermediate_size = self.config.moe_intermediate_size,
        }, true);
    } else {
        try self.moe_pipes.encodeRouteTopK(frame, route_logits_dt, .{
            .logits = logits_bind,
            .workspace = ws_ptr,
            .workspace_buf = self.scratch_buf,
            .m = eff_m,
            .num_experts = self.config.num_experts,
            .top_k = layer_top_k,
            .norm_topk_prob = self.config.norm_topk_prob,
        }, true);
    }

    // 3. Commit & wait `frame.*` (releasing any prior `pending_frame_pins`), then
    //    immediately reopen `frame.*` + `beginLoraFrame(frame.slot)`.
    try self.flushAndReopenWideFrame(frame);

    // 4. Optional opt-in `C27` cold-tail skipping (`0.0` default = 100% lossless).
    if (self.cold_expert_min_weight > 0.0) {
        const ed_opt: ?[]const quant.WeightDType = if (layer.is_hetero_moe and layer.expert_dtypes_host.len >= self.config.num_experts)
            layer.expert_dtypes_host
        else
            null;
        _ = crt.expert_cache.filterColdTailWorkspace(
            @intCast(l),
            ws_ptr,
            eff_m,
            layer_top_k,
            h,
            self.config.norm_topk_prob,
            self.cold_expert_min_weight,
            ed_opt,
        );
    }

    var ffn_args = moe_args;
    ffn_args.router = .{ .logits = .{ .binding = logits_bind, .dtype = route_logits_dt } };
    ffn_args.skip_routing = true;

    const orig_num_u: usize = ws_ptr.schedule_header.num_unique_experts;
    if (orig_num_u == 0) {
        try self.encodeMoEFfnOnlyDispatch(frame, layer, ffn_args, false);
        return;
    }

    var cap_ge: [cache_mod.MAX_SLOT_CLASSES]u32 = @splat(0);
    for (0..crt.pool.class_count) |ci| {
        cap_ge[ci] = crt.expert_cache.countUnpinnedEligibleSlots(crt.pool.class_specs[ci].slot_bytes);
    }

    // 5a. Common fast path: all `orig_num_u` experts fit inside a single batch window.
    if (computeMaxColdWindowEnd(crt, l, ws_ptr.unique_experts[0..orig_num_u], 0, cap_ge) == orig_num_u) {
        var single_ok = true;
        crt.expert_cache.acquireLayerBatchPinned(
            @intCast(l),
            ws_ptr.unique_experts[0..orig_num_u],
            ws_ptr.expert_token_offsets[0 .. orig_num_u + 1],
            layer.expert_table_host,
        ) catch |err| {
            if (err == error.NoEvictableSlot and orig_num_u > 1) {
                single_ok = false;
            } else {
                return err;
            }
        };
        if (single_ok) {
            crt.pending_frame_pins = true;
            // All active routed experts for layer `l` are pinned inside unified
            // `layer.expert_weights_buf` (shard 0), so `G30` short-suffix SRAM-MMA
            // can execute directly over the pre-routed CSR schedule (`ADR-0032` D2).
            var single_ffn_args = ffn_args;
            single_ffn_args.allow_short_suffix_mma_skip_routing = true;
            try self.encodeMoEFfnOnlyDispatch(frame, layer, single_ffn_args, false);
            return;
        }
    }

    // 5b. Tight-slot sub-windowing fallback (`0` heap allocs): partition `unique_experts`
    //     into contiguous class-safe sub-windows, run GateUp+DownProj on non-final windows
    //     (accumulating disjoint FP32 `(tok, k)` rows in `ws_ptr.down_out`), flush + release
    //     pins + reopen frame between windows, and run full `encodeMoEFfnOnlyDispatch`
    //     (GateUp+DownProj + single FP32 `encodeReduce` + single `shared_expert`) on the
    //     final sub-window.
    std.debug.assert(orig_num_u <= moe.MAX_EXPERTS);
    var orig_u: [moe.MAX_EXPERTS]u32 = undefined;
    var orig_off: [moe.MAX_EXPERTS + 1]u32 = undefined;
    @memcpy(orig_u[0..orig_num_u], ws_ptr.unique_experts[0..orig_num_u]);
    @memcpy(orig_off[0 .. orig_num_u + 1], ws_ptr.expert_token_offsets[0 .. orig_num_u + 1]);
    const use_bkt_host = use_bkt and layer.expert_dtypes_host.len >= self.config.num_experts;

    var u_start: usize = 0;
    while (u_start < orig_num_u) {
        for (0..crt.pool.class_count) |ci| {
            cap_ge[ci] = crt.expert_cache.countUnpinnedEligibleSlots(crt.pool.class_specs[ci].slot_bytes);
        }
        var u_end = computeMaxColdWindowEnd(crt, l, orig_u[0..orig_num_u], u_start, cap_ge);
        if (u_end <= u_start) return error.NoEvictableSlot;

        while (true) {
            const win_u = orig_u[u_start..u_end];
            const win_off = orig_off[u_start .. u_end + 1];
            crt.expert_cache.acquireLayerBatchPinned(@intCast(l), win_u, win_off, layer.expert_table_host) catch |err| {
                if (err == error.NoEvictableSlot and (u_end - u_start) > 1) {
                    u_end = u_start + (u_end - u_start) / 2;
                    continue;
                }
                return err;
            };
            break;
        }
        crt.pending_frame_pins = true;

        const win_len: usize = u_end - u_start;
        @memcpy(ws_ptr.unique_experts[0..win_len], orig_u[u_start..u_end]);
        @memcpy(ws_ptr.expert_token_offsets[0 .. win_len + 1], orig_off[u_start .. u_end + 1]);
        ws_ptr.schedule_header.* = .{
            .num_unique_experts = @intCast(win_len),
            .total_assignments = orig_off[u_end] - orig_off[u_start],
            .m = eff_m,
            .top_k = layer_top_k,
        };
        if (use_bkt_host) {
            for (0..moe.NUM_SCHEME_BUCKETS) |s_idx| {
                const scheme: quant.WeightDType = @fromBackingInt(@intCast(s_idx));
                const u_base: usize = s_idx * ws_ptr.bucket_unique_stride_u32;
                const o_base: usize = s_idx * ws_ptr.bucket_offsets_stride_u32;
                var u_s: u32 = 0;
                var a_s: u32 = 0;
                var last_end: u32 = 0;
                for (u_start..u_end) |u| {
                    const eid = orig_u[u];
                    if (layer.expert_dtypes_host[eid] != scheme) continue;
                    ws_ptr.bucket_unique_experts[u_base + u_s] = eid;
                    ws_ptr.bucket_expert_token_offsets[o_base + u_s] = orig_off[u];
                    last_end = orig_off[u + 1];
                    a_s += (orig_off[u + 1] - orig_off[u]);
                    u_s += 1;
                }
                ws_ptr.bucket_expert_token_offsets[o_base + u_s] = last_end;
                ws_ptr.bucketHeaderMut(scheme).* = .{
                    .num_unique_experts = u_s,
                    .total_assignments = a_s,
                    .m = eff_m,
                    .top_k = layer_top_k,
                };
            }
        }

        // Every expert in this class-safe sub-window is pinned inside unified
        // `layer.expert_weights_buf` (shard 0) and writes disjoint `(tok, k)` rows
        // into `ws_ptr.down_out`, keeping multi-window fallback bit-identical to
        // single-window cold-pinned `G30` and all-hot wide prefill.
        var win_ffn_args = ffn_args;
        win_ffn_args.allow_short_suffix_mma_skip_routing = true;
        if (u_end < orig_num_u) {
            try self.encodeMoERoutedDownOnlyDispatch(frame, layer, win_ffn_args, false);
            try self.flushAndReopenWideFrame(frame);
        } else {
            try self.encodeMoEFfnOnlyDispatch(frame, layer, win_ffn_args, false);
        }
        u_start = u_end;
    }
}

test "M9.20.1 D2: single-window cold-pinned wide prefill unlocks G30 SRAM-MMA with bit-exact multi-window fallback" {
    const synth_fixtures_mod = @import("synth_fixtures.zig");
    const allocator = std.testing.allocator;
    const tmp_dir = try synth_fixtures_mod.makeTestTempDir(allocator, "m9201_d2_cold_wide_g30");
    defer {
        synth_fixtures_mod.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // Part A: Homogeneous Q4 affine (`24` experts, `20` cold, `top_k = 4`, `M = 32` -> G30 eligible).
    {
        var bundle_hot = try synth_fixtures_mod.buildSynthQwen4Bundle(allocator, .{
            .hidden_size = 64,
            .vocab_size = 128,
            .moe_inter = 64,
            .shared_inter = 64,
            .num_experts = 24,
            .top_k = 4,
            .cold_experts_per_layer = 0,
            .max_loops = 1,
            .use_q4_experts = true,
        });
        defer bundle_hot.deinit(allocator);

        var bundle_cold = try synth_fixtures_mod.buildSynthQwen4Bundle(allocator, .{
            .hidden_size = 64,
            .vocab_size = 128,
            .moe_inter = 64,
            .shared_inter = 64,
            .num_experts = 24,
            .top_k = 4,
            .cold_experts_per_layer = 20,
            .max_loops = 1,
            .use_q4_experts = true,
            .tmp_dir = tmp_dir,
        });
        defer {
            if (bundle_cold.amf_file_path) |p| synth_fixtures_mod.removeTestFile(p);
            bundle_cold.deinit(allocator);
        }

        var m_hot = try GraphModel.loadFromBytes(allocator, bundle_hot.amf_bytes, bundle_hot.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 32,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 64,
            .startup_canary = false,
        });
        defer m_hot.deinit(allocator);

        var m_single = try GraphModel.loadFromFile(allocator, bundle_cold.amf_file_path.?, bundle_cold.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 32,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 64,
            .cold_slot_count = 32,
            .startup_canary = false,
        });
        defer m_single.deinit(allocator);

        var m_ref = try GraphModel.loadFromFile(allocator, bundle_cold.amf_file_path.?, bundle_cold.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 32,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 64,
            .cold_slot_count = 32,
            .startup_canary = false,
        });
        defer m_ref.deinit(allocator);
        m_ref.setShortSuffixMmaEnabled(false);

        // Tight slot pool (`6` slots < `20` cold experts) forces multi-window fallback.
        var m_multi = try GraphModel.loadFromFile(allocator, bundle_cold.amf_file_path.?, bundle_cold.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 1,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 64,
            .cold_slot_count = 6,
            .startup_canary = false,
        });
        defer m_multi.deinit(allocator);

        m_hot.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles = 0;
        m_single.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles = 0;
        m_ref.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles = 0;
        m_multi.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles = 0;

        var prompt: [32]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % bundle_cold.cfg.vocab_size);

        const t_hot = try m_hot.prefillChunk(&prompt, 0, true);
        const t_single = try m_single.prefillChunk(&prompt, 0, true);
        const t_ref = try m_ref.prefillChunk(&prompt, 0, true);
        const t_multi = try m_multi.prefillChunk(&prompt, 0, true);

        // G30 actually executed on all-hot, single-window cold, and multi-window cold; skipped on disabled ref!
        try std.testing.expect(m_hot.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles > 0);
        try std.testing.expect(m_single.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles > 0);
        try std.testing.expect(m_multi.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles > 0);
        try std.testing.expectEqual(@as(u32, 0), m_ref.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles);

        try std.testing.expectEqual(t_hot, t_single);
        try std.testing.expectEqual(t_hot, t_ref);
        try std.testing.expectEqual(t_hot, t_multi);

        // Zero leaked pins across all cold paths.
        for ([_]*GraphModel{ &m_single, &m_ref, &m_multi }) |cm| {
            try std.testing.expect(!cm.cold_rt.?.pending_frame_pins);
            try std.testing.expectEqual(@as(usize, 0), cm.cold_rt.?.expert_cache.pinned_slot_count);
        }

        const v = bundle_cold.cfg.vocab_size;
        const l_hot = m_hot.readLastLogitsF16();
        const l_single = m_single.readLastLogitsF16();
        const l_ref = m_ref.readLastLogitsF16();
        const l_multi = m_multi.readLastLogitsF16();
        var f_single: [128]f32 = undefined;
        var f_ref: [128]f32 = undefined;
        for (0..v) |i| {
            // Single-window cold-pinned G30 matches all-hot G30 AND multi-window cold G30 bit-for-bit (`0 ULP`)!
            try std.testing.expectEqual(@as(u16, @bitCast(l_hot[i])), @as(u16, @bitCast(l_single[i])));
            try std.testing.expectEqual(@as(u16, @bitCast(l_single[i])), @as(u16, @bitCast(l_multi[i])));
            f_single[i] = @floatCast(l_single[i]);
            f_ref[i] = @floatCast(l_ref[i]);
        }
        try std.testing.expect(synth_fixtures_mod.cosSimF32(f_single[0..v], f_ref[0..v]) >= 0.9999);
    }

    // Part B: Mixed-3bit heterogeneous (`q3_affine` + `q4_affine` + `q6_affine`) cold wide prefill.
    {
        var b_cold = try synth_fixtures_mod.buildSynthQwen4Bundle(allocator, .{
            .hidden_size = 256,
            .vocab_size = 128,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .gdn_kh = 4,
            .gdn_vh = 4,
            .gdn_kd = 64,
            .gdn_vd = 64,
            .moe_inter = 256,
            .shared_inter = 256,
            .num_experts = 12,
            .top_k = 2,
            .cold_experts_per_layer = 10,
            .max_loops = 1,
            .mixed_q3_q4_q6_experts = true,
            .tmp_dir = tmp_dir,
        });
        defer {
            if (b_cold.amf_file_path) |p| synth_fixtures_mod.removeTestFile(p);
            b_cold.deinit(allocator);
        }

        var m_single = try GraphModel.loadFromFile(allocator, b_cold.amf_file_path.?, b_cold.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 4,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 64,
            .cold_slot_count = 36,
            .startup_canary = false,
        });
        defer m_single.deinit(allocator);

        var m_ref = try GraphModel.loadFromFile(allocator, b_cold.amf_file_path.?, b_cold.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 4,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 64,
            .cold_slot_count = 36,
            .startup_canary = false,
        });
        defer m_ref.deinit(allocator);
        m_ref.setShortSuffixMmaEnabled(false);

        var m_multi = try GraphModel.loadFromFile(allocator, b_cold.amf_file_path.?, b_cold.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 1,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 64,
            .cold_slot_count = 8,
            .startup_canary = false,
        });
        defer m_multi.deinit(allocator);

        m_single.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles = 0;
        m_ref.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles = 0;

        var prompt: [32]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7 + 5) % b_cold.cfg.vocab_size);

        const t_single = try m_single.prefillChunk(&prompt, 0, true);
        const t_ref = try m_ref.prefillChunk(&prompt, 0, true);
        const t_multi = try m_multi.prefillChunk(&prompt, 0, true);

        try std.testing.expect(m_single.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles > 0);
        try std.testing.expectEqual(@as(u32, 0), m_ref.wp_moe_ws.?.short_suffix_worklist_hdr.total_tiles);
        try std.testing.expectEqual(t_single, t_ref);
        try std.testing.expectEqual(t_single, t_multi);

        const v = b_cold.cfg.vocab_size;
        const l_single = m_single.readLastLogitsF16();
        const l_ref = m_ref.readLastLogitsF16();
        const l_multi = m_multi.readLastLogitsF16();
        var f_single: [128]f32 = undefined;
        var f_ref: [128]f32 = undefined;
        for (0..v) |i| {
            try std.testing.expectEqual(@as(u16, @bitCast(l_single[i])), @as(u16, @bitCast(l_multi[i])));
            f_single[i] = @floatCast(l_single[i]);
            f_ref[i] = @floatCast(l_ref[i]);
        }
        try std.testing.expect(synth_fixtures_mod.cosSimF32(f_single[0..v], f_ref[0..v]) >= 0.9999);

        for ([_]*GraphModel{ &m_single, &m_ref, &m_multi }) |cm| {
            try std.testing.expect(!cm.cold_rt.?.pending_frame_pins);
            try std.testing.expectEqual(@as(usize, 0), cm.cold_rt.?.expert_cache.pinned_slot_count);
        }
    }
}
