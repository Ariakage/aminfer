//! Single-request execution (`prefillToken`, `stepDecode`, `verifyTree`, `commitTreeKv`), LoopCD, KV retirement, DFlare taps, and core GDN/QSA/GQA/SWA/MoE dispatch.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const vmstat = @import("../../platform/vmstat.zig");
const quant = @import("../../quant/spec.zig");
const imatrix_mod = @import("../../quant/imatrix.zig");
const dequant = @import("../../gpu/dequant.zig");
const quant_formats = @import("../../gpu/quant_formats.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const ple_mod = @import("../../storage/ple.zig");
const sme = @import("../../cpu/sme.zig");
const accept_mod = @import("../../spec/accept.zig");
const qwen3 = @import("../qwen3.zig");
const lora = @import("../lora.zig");
const dflare_dfly = @import("../../spec/dflare_dfly.zig");
const loop_cd_mod = @import("../../spec/loop_cd.zig");
const m82_rt = @import("../m82_runtime.zig");

const config_mod = @import("config.zig");
const loader_mod = @import("loader.zig");
const graph_predictor = @import("predictor.zig");
const model_types_mod = @import("model_types.zig");
const disk_prefix = @import("disk_prefix.zig");

const AdapterProjKind = config_mod.AdapterProjKind;
const M7Stats = model_types_mod.M7Stats;
const DecodePhaseTimings = model_types_mod.DecodePhaseTimings;
const LoopIsolationStats = model_types_mod.LoopIsolationStats;
const GraphStepError = model_types_mod.GraphStepError;
const GdnLayerWeights = model_types_mod.GdnLayerWeights;
const QsaLayerWeights = model_types_mod.QsaLayerWeights;
const GqaLayerWeights = model_types_mod.GqaLayerWeights;
const SwaLayerWeights = model_types_mod.SwaLayerWeights;
const GraphLayerWeights = model_types_mod.GraphLayerWeights;
const PleRuntime = model_types_mod.PleRuntime;
const GraphModel = model_types_mod.GraphModel;
const readFloatWeightAt = loader_mod.readFloatWeightAt;
const SharedMtpSparseIndices = GraphModel.SharedMtpSparseIndices;
const VisualEmbedOverride = GraphModel.VisualEmbedOverride;
const ForwardPhase = GraphModel.ForwardPhase;

fn monotonicNowNs() ?u64 {
    return vmstat.nowNs() catch null;
}
pub fn sharedMtpSparseIndices(self: *const GraphModel) SharedMtpSparseIndices {
    const zero_bind: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = 0 };
    if (!self.last_dsa_valid) {
        return .{
            .gpu_buf = zero_bind,
            .host_indices = &.{},
            .k_selected = 0,
            .max_k = 0,
            .num_rows = 0,
            .valid = false,
        };
    }
    const idx_buf: *const hybrid.G27DsaIndexBuffer = if (self.last_dsa_is_wide)
        (if (self.wp_g27_dsa_idx_buf) |*b| b else return .{
            .gpu_buf = zero_bind,
            .host_indices = &.{},
            .k_selected = 0,
            .max_k = 0,
            .num_rows = 0,
            .valid = false,
        })
    else
        (if (self.g27_dsa_idx_buf) |*b| b else return .{
            .gpu_buf = zero_bind,
            .host_indices = &.{},
            .k_selected = 0,
            .max_k = 0,
            .num_rows = 0,
            .valid = false,
        });
    const nrows: u32 = @min(self.last_dsa_num_rows, idx_buf.spec.max_rows);
    const max_k: u32 = idx_buf.spec.max_out_k;
    const sel_row: usize = if (nrows > 0) @min(@as(usize, self.last_dsa_selected_row), nrows - 1) else 0;
    const k_sel: u32 = if (nrows > 0 and sel_row < idx_buf.counts_host.len)
        @min(idx_buf.counts_host[sel_row], max_k)
    else
        0;
    const host_slice: []const u32 = if (nrows > 0 and k_sel > 0)
        idx_buf.indices_host[sel_row * max_k ..][0..k_sel]
    else
        &.{};
    const base_bind = idx_buf.indicesBinding(self.scratch_buf);
    const row_byte_off: u64 = @as(u64, sel_row) * max_k * @sizeOf(u32);
    return .{
        .gpu_buf = .{ .buffer = base_bind.buffer, .offset = base_bind.offset + row_byte_off },
        .host_indices = host_slice,
        .k_selected = k_sel,
        .max_k = max_k,
        .num_rows = if (nrows > 0) 1 else 0,
        .valid = (nrows > 0 and k_sel > 0),
    };
}

pub fn m82Runtime(self: *const GraphModel) ?*m82_rt.M82Runtime {
    return self.m82;
}

pub fn m82Stats(self: *const GraphModel) ?m82_rt.M82Stats {
    return if (self.m82) |rt| rt.stats else null;
}

pub fn resetM82Stats(self: *GraphModel) void {
    if (self.m82) |rt| rt.stats.resetCounters();
}

pub fn m82EffectiveSteps(self: *const GraphModel) u32 {
    return if (self.m82) |rt| rt.effective_steps else self.config.num_hidden_layers;
}

pub fn m82PhysicalLayerForStep(self: *const GraphModel, eff_step: u32) usize {
    if (self.m82) |rt| return rt.physicalLayerForStepPublic(eff_step, &self.config);
    return @min(eff_step, self.config.num_hidden_layers -| 1);
}

pub fn lastStepRouterTopKForStep(self: *const GraphModel, eff_step: u32) ?[]const u32 {
    if (self.m82) |rt| return rt.lastStepRouterTopKForStep(eff_step);
    // `qwen4`/non-`M82` per-layer capture: `eff_step` is the physical layer
    // index here (no loop folding), valid only when the last decode step
    // actually routed through this layer's MoE FFN at `m == 1`.
    if (!self.router_trace_enabled) return null;
    const layer_idx: usize = @intCast(eff_step);
    if (layer_idx >= self.config.num_hidden_layers) return null;
    if (!self.router_trace_valid[layer_idx]) return null;
    const top_k: usize = @intCast(self.config.layerTopK(layer_idx));
    return self.router_trace_host[layer_idx * moe.MAX_TOP_K ..][0..@min(top_k, moe.MAX_TOP_K)];
}

/// Most recent decode step's captured MoE router input (`x_norm` row 0,
/// `[hidden_size]` fp16) for physical layer `layer_idx` (`bench-a2` cross-layer
/// predictor validation; `m == 1` capture only). Valid only after the step's
/// final frame flush.
pub fn lastStepHiddenCaptureForLayer(self: *const GraphModel, layer_idx: u32) ?[]const f16 {
    if (!self.hidden_capture_enabled) return null;
    const l: usize = @intCast(layer_idx);
    if (l >= self.config.num_hidden_layers) return null;
    if (!self.hidden_capture_valid[l]) return null;
    const h: usize = self.config.hidden_size;
    return self.hidden_capture_host[l * h ..][0..h];
}

pub fn logitsHostMut(self: *GraphModel) []f16 {
    return self.logits_host_mut;
}

pub fn setLoopCdConfig(self: *GraphModel, cfg: loop_cd_mod.LoopCdConfig) loop_cd_mod.LoopCdConfig.ValidationError!void {
    try cfg.validate();
    self.loop_cd = cfg;
    self.effective_max_loops = cfg.effectiveMaxLoops(self.configured_max_loops);
    if (self.m82) |rt| {
        try rt.setLoopCdConfig(cfg);
    }
}

pub fn getLoopCdConfig(self: *const GraphModel) loop_cd_mod.LoopCdConfig {
    return self.loop_cd;
}

pub fn seedLoopCdPromptBytes(self: *GraphModel, prompt: []const u8) void {
    self.loop_cd_think.seedFromPromptBytes(prompt);
    if (self.m82) |rt| rt.seedLoopCdPromptBytes(prompt);
}

pub fn seedLoopCdAssistantPrefixBytes(self: *GraphModel, assistant_prefix: []const u8) void {
    self.loop_cd_think.seedFromAssistantPrefixBytes(assistant_prefix);
    if (self.m82) |rt| rt.seedLoopCdAssistantPrefixBytes(assistant_prefix);
}

pub fn seedLoopCdStartInThink(self: *GraphModel, start_in_think: bool) void {
    self.loop_cd_think.seedStartInThink(start_in_think);
    if (self.m82) |rt| rt.seedLoopCdStartInThink(start_in_think);
}

pub fn observeLoopCdBytes(self: *GraphModel, bytes: []const u8) void {
    self.loop_cd_think.observeBytes(bytes);
    if (self.m82) |rt| rt.observeLoopCdBytes(bytes);
}

pub fn setLoopCdRowMaskOverride(
    self: *GraphModel,
    row_mask: ?u64,
    allowed_mask_cb: ?loop_cd_mod.AllowedMaskCallback,
) void {
    self.loop_cd_row_mask_override = row_mask;
    self.loop_cd_allowed_mask_cb = allowed_mask_cb;
    if (self.m82) |rt| rt.setLoopCdRowMaskOverride(row_mask, allowed_mask_cb);
}

/// Optional per-row `LoopCdConfig` override slice (non-owning, zero hot-path alloc)
/// forwarding to `M82Runtime` and pure-`GraphModel` `LoopSchedule` execution (`H3`).
pub fn setLoopCdRowConfigsOverride(
    self: *GraphModel,
    row_configs: ?[]const loop_cd_mod.LoopCdConfig,
) void {
    self.loop_cd_row_configs_override = row_configs;
    if (self.m82) |rt| rt.setLoopCdRowConfigsOverride(row_configs);
}

pub fn loopCdActiveSteps(self: *const GraphModel) u64 {
    if (self.m82) |rt| return rt.stats.loop_cd_active_steps;
    return self.loop_cd_active_steps;
}

pub fn loopCdSkippedThinkingSteps(self: *const GraphModel) u64 {
    if (self.m82) |rt| return rt.stats.loop_cd_skipped_thinking_steps;
    return self.loop_cd_skipped_thinking_steps;
}

pub fn setShortSuffixMmaEnabled(self: *GraphModel, enabled: bool) void {
    self.enable_short_suffix_mma = enabled;
    if (self.m82) |rt| rt.setShortSuffixMmaEnabled(enabled);
}

pub fn shortSuffixMmaEnabled(self: *const GraphModel) bool {
    if (self.m82) |rt| return rt.shortSuffixMmaEnabled();
    return self.enable_short_suffix_mma;
}

pub fn shortSuffixMmaDispatches(self: *const GraphModel) u64 {
    if (self.m82) |rt| return rt.shortSuffixMmaDispatches();
    return 0;
}

pub fn setGlobalSplitKvMinLen(self: *GraphModel, min_len: u32) void {
    self.global_split_kv_min_len = min_len;
    if (self.m82) |rt| rt.setGlobalSplitKvMinLen(min_len);
}

pub fn globalSplitKvMinLen(self: *const GraphModel) u32 {
    if (self.m82) |rt| return rt.globalSplitKvMinLen();
    return self.global_split_kv_min_len;
}

pub fn globalSplitKvDispatches(self: *const GraphModel) u64 {
    if (self.m82) |rt| return rt.globalSplitKvDispatches();
    return 0;
}

pub fn loopCdGpuContrastDispatches(self: *const GraphModel) u64 {
    if (self.m82) |rt| return rt.loopCdGpuContrastDispatches();
    return 0;
}

/// Combines strong logits (`self.logits_host_mut`) with pass-0 auxiliary weak logits
/// (`self.loop_cd_weak_logits_host`) on pure `GraphModel` (`LoopSchedule` `R >= 2`)
/// active rows, updating `self.out_token_ids_host`.
pub fn contrastLoopCdLogits(
    self: *GraphModel,
    m: u32,
    row_apply_mask: u64,
) void {
    if (row_apply_mask == 0 or m == 0) return;
    const v: usize = self.config.vocab_size;
    if (v == 0 or self.loop_cd_strong_f32.len < v or self.loop_cd_weak_f32.len < v) return;
    if (self.logits_host_mut.len < @as(usize, m) * v or self.loop_cd_weak_logits_host.len < @as(usize, m) * v) return;

    for (0..m) |row_idx| {
        if (row_idx >= 64 or ((row_apply_mask >> @intCast(row_idx)) & 1) == 0) continue;
        const row_cfg = if (self.loop_cd_row_configs_override) |cfgs|
            (if (row_idx < cfgs.len) cfgs[row_idx] else self.loop_cd)
        else
            self.loop_cd;
        if (!row_cfg.enabled) continue;
        const strong_row = self.logits_host_mut[row_idx * v ..][0..v];
        const weak_row = self.loop_cd_weak_logits_host[row_idx * v ..][0..v];
        const allowed_mask: ?[]const u32 = if (self.loop_cd_allowed_mask_cb) |cb|
            cb.getRowMask(@intCast(row_idx))
        else
            null;
        const new_argmax = loop_cd_mod.applyLoopCdContrastRowF16(
            strong_row,
            weak_row,
            self.loop_cd_strong_f32[0..v],
            self.loop_cd_weak_f32[0..v],
            row_cfg,
            allowed_mask,
        );
        self.out_token_ids_host[row_idx] = new_argmax;
    }
}

pub fn resetKvCache(self: *GraphModel) void {
    if (self.m82) |rt| rt.resetKvCache();
    self.loop_cd_think.reset();
    self.loop_cd_row_mask_override = null;
    self.loop_cd_allowed_mask_cb = null;
    self.loop_cd_row_configs_override = null;
    self.seq_len = 0;
    self.ced_encoder_prefix_len = 0;
    self.mrope_next_pos = 0;
    self.last_logits_row = 0;
    self.last_verified_nodes = 0;
    self.num_retired_chunks = 0;
    self.kv_retire_events = 0;
    self.dflare_ctx_hist_len = 0;
    self.dflare_ctx_hist_epoch +%= 1;
    if (self.ced_encoder_sum_host.len > 0) @memset(self.ced_encoder_sum_host, 0.0);
    if (self.ced_encoder_summary_host.len > 0) @memset(self.ced_encoder_summary_host, 0.0);
    if (self.ced_last_decoder_hidden_host.len > 0) @memset(self.ced_last_decoder_hidden_host, 0.0);
    if (self.mla_kv_arena) |*ka| @memset(ka.backing, 0);
    if (self.mla_swa_arena) |*sa| @memset(sa.backing, 0);
    if (self.csa2_summary_arena) |*csa| @memset(csa.backing, 0);
    if (self.g27_mla_kv_arena) |*gka| @memset(gka.backing, 0);
    if (self.g27_dsa_idx_kv_arena) |*ika| @memset(ika.backing, 0);
    self.last_dsa_valid = false;
    self.last_dsa_num_rows = 0;
    self.last_dsa_selected_row = 0;
    self.last_dsa_is_wide = false;
    if (self.retired_kv_pool) |*pool| pool.reset();
    for (0..self.active_tile_phys_ring.len) |i| {
        self.active_tile_phys_ring[i] = @intCast(i);
    }
    self.syncActiveKvTileTables();
    if (self.gdn_arena) |*ga| ga.resetAll();
    if (self.kda_arena) |*ka| ka.resetAll();
    for (self.layers) |layer| {
        switch (layer.attn) {
            .gdn => |g| {
                if (g.conv_k > 1) {
                    const conv_dim = 2 * self.config.gdnQkDim() + self.config.gdnVDim();
                    const state_bytes = @as(usize, g.conv_k - 1) * conv_dim * @sizeOf(f16);
                    const base = self.scratch_arena.bytes();
                    @memset(base[@intCast(g.conv_state_off)..][0..state_bytes], 0);
                    @memset(base[@intCast(g.conv_state_tmp_off)..][0..state_bytes], 0);
                }
            },
            .kda => |kda| {
                if (kda.conv_k > 1) {
                    const conv_dim = 3 * self.config.kdaQkvDim();
                    const state_bytes = @as(usize, kda.conv_k - 1) * conv_dim * @sizeOf(f16);
                    const base = self.scratch_arena.bytes();
                    @memset(base[@intCast(kda.conv_state_off)..][0..state_bytes], 0);
                    @memset(base[@intCast(kda.conv_state_tmp_off)..][0..state_bytes], 0);
                }
            },
            .qsa => |qsa| {
                if (qsa.real_idx_qk_proj != null and qsa.idx_head_dim > 0) {
                    const base = self.scratch_arena.bytes();
                    const raw_bytes = @as(usize, self.max_seq_len) * qsa.idx_head_dim * @sizeOf(f16);
                    const max_blks: usize = (@as(usize, self.max_seq_len) + qsa.idx_compress_ratio - 1) / qsa.idx_compress_ratio;
                    const pool_bytes = @max(max_blks, 1) * qsa.idx_head_dim * @sizeOf(f16);
                    @memset(base[@intCast(qsa.idx_raw_k_cache_off)..][0..raw_bytes], 0);
                    @memset(base[@intCast(qsa.idx_pooled_k_cache_off)..][0..pool_bytes], 0);
                }
            },
            .ds_v41_mla => |ds| {
                const base = self.scratch_arena.bytes();
                if (ds.owns_kv) {
                    const win_bytes = @as(usize, ds.window_size) * ds.kv_dim * @sizeOf(f16);
                    @memset(base[@intCast(ds.window_kv_cache_off)..][0..win_bytes], 0);
                    if (ds.compress_ratio > 0 and ds.max_comp_len > 0) {
                        const comp_bytes = @as(usize, ds.max_comp_len) * ds.kv_dim * @sizeOf(f16);
                        @memset(base[@intCast(ds.compress_kv_cache_off)..][0..comp_bytes], 0);
                    }
                    if (ds.compressor) |comp| {
                        const st_bytes = @as(usize, ds.compress_ratio) * ds.kv_dim * @sizeOf(f32);
                        @memset(base[@intCast(comp.kv_state_off)..][0..st_bytes], 0);
                        @memset(base[@intCast(comp.score_state_off)..][0..st_bytes], 0);
                    }
                    if (ds.indexer) |idx| {
                        const idx_len: usize = if (ds.compress_ratio > 0 and ds.max_comp_len > 0) ds.max_comp_len else self.max_seq_len;
                        const idx_bytes = idx_len * idx.idx_head_dim * @sizeOf(f16);
                        @memset(base[@intCast(ds.index_k_cache_off)..][0..idx_bytes], 0);
                    }
                }
            },
            else => {},
        }
        if (layer.qwen4_ple) |ple_w| {
            const base = self.scratch_arena.bytes();
            const state_bytes = @as(usize, ple_w.state_len) * 4 * self.config.hidden_size * @sizeOf(f16);
            @memset(base[@intCast(ple_w.conv_state_off)..][0..state_bytes], 0);
        }
    }
    if (self.last_four_stream_hidden_host.len > 0) @memset(self.last_four_stream_hidden_host, 0.0);
    if (self.accepted_top_hc_host.len > 0) @memset(self.accepted_top_hc_host, @as(f16, 0.0));
    self.ds_mhc_pre_mix_parity = false;
    if (self.ple_rt) |prt| {
        prt.scratch.resetStep();
    }
    self.serial_prefix_media_digest = 0;
    self.serial_prefix_lora_slot = self.active_lora_slot;
    self.serial_prefix_lora_dirty = false;
    self.serial_prefix_max_written_seq_len = 0;
    self.invalidateSerialPrefixSnapshots();
}

// ---------------------------------------------------------------------------
// M9.23 (`R11`, ADR-0033): Serial Prefix Reuse (Tier 1 LCP + Tier 2 Snapshots)
// ---------------------------------------------------------------------------

pub fn serialPrefixStats(self: *const GraphModel) GraphModel.SerialPrefixStats {
    return self.serial_prefix_stats;
}

pub fn resetSerialPrefixStats(self: *GraphModel) void {
    self.serial_prefix_stats = .{};
}

pub fn serialPrefixMediaDigest(self: *const GraphModel) u64 {
    return self.serial_prefix_media_digest;
}

pub fn setSerialPrefixMediaDigest(self: *GraphModel, digest: u64) void {
    self.serial_prefix_media_digest = digest;
}

pub fn serialPrefixSnapshotCapacity(self: *const GraphModel) u8 {
    return self.serial_prefix_snapshot_slots;
}

pub fn hashSerialPrefixTokens(tokens: []const u32) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (std.mem.sliceAsBytes(tokens)) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

fn serialPrefixSupported(self: *const GraphModel) bool {
    if (self.config.isCausalEncDec()) return false;
    if (self.enable_loop_early_exit and self.effective_max_loops > 1) return false;
    return true;
}

pub fn invalidateSerialPrefixSnapshots(self: *GraphModel) void {
    for (&self.serial_prefix_snapshots) |*snap| {
        snap.* = .{};
    }
    if (self.m82) |rt| {
        rt.invalidateSerialPrefixSnapshots();
    }
}

pub fn invalidateSerialPrefixSnapshotsFrom(self: *GraphModel, pos: u32) void {
    for (&self.serial_prefix_snapshots) |*snap| {
        if (snap.valid and snap.seq_len > pos) {
            snap.* = .{};
        }
    }
    if (self.m82) |rt| {
        rt.invalidateSerialPrefixSnapshotsAbove(pos);
    }
}

/// Records an imminent write into committed KV / `token_history` at `[base_pos .. base_pos + count)`.
/// Enforces snapshot soundness: any write at `base_pos < snap.seq_len` invalidates that snapshot,
/// LoRA adapter switches mid-sequence taint reuse, and `serial_prefix_max_written_seq_len`
/// tracks the high-water mark for circular SWA/ring wraparound guards.
pub fn recordSerialPrefixCommitRange(self: *GraphModel, base_pos: u32, count: u32) void {
    if (count == 0) return;
    if (base_pos == 0) {
        self.serial_prefix_lora_slot = self.active_lora_slot;
        self.serial_prefix_lora_dirty = false;
        self.invalidateSerialPrefixSnapshots();
    } else {
        if (self.active_lora_slot != self.serial_prefix_lora_slot) {
            self.serial_prefix_lora_dirty = true;
            self.invalidateSerialPrefixSnapshots();
        }
        self.invalidateSerialPrefixSnapshotsFrom(base_pos);
    }
    const end_pos: u32 = base_pos +| count;
    if (end_pos > self.serial_prefix_max_written_seq_len) {
        self.serial_prefix_max_written_seq_len = end_pos;
    }
}

/// Tier 1 (`0 B` extra wired RAM): returns the exact longest common prefix length
/// between `tokens` and `self.token_history[0..self.seq_len]`, guarded by `media_digest`,
/// active LoRA slot, model soundness invariants, and `R5` retired KV chunk boundaries.
pub fn matchSerialPrefixLcp(
    self: *const GraphModel,
    tokens: []const u32,
    media_digest: u64,
) u32 {
    if (!serialPrefixSupported(self)) return 0;
    if (self.seq_len == 0 or tokens.len == 0) return 0;
    if (media_digest != self.serial_prefix_media_digest) return 0;
    if (self.serial_prefix_lora_dirty or self.active_lora_slot != self.serial_prefix_lora_slot) return 0;
    if (self.m82) |rt| {
        if (rt.family.isInkling2() and rt.sconv_pos != self.seq_len) return 0;
    }

    const limit: usize = @min(@as(usize, self.seq_len), @min(tokens.len, self.token_history.len));
    var lcp: u32 = 0;
    while (lcp < limit and self.token_history[lcp] == tokens[lcp]) : (lcp += 1) {}

    // Guard against `R5` KV retirement: monotonic append (`lcp == self.seq_len`) is
    // always safe because retired chunks stay intact; rewinding into retired chunks is forbidden.
    if (self.num_retired_chunks > 0) {
        const retired_floor: u64 = @as(u64, self.num_retired_chunks) * @as(u64, self.retire_chunk_tokens);
        if (lcp < self.seq_len and @as(u64, lcp) < retired_floor) {
            return 0;
        }
    }
    return lcp;
}

fn canRestoreSerialPrefixSnapshotAt(self: *const GraphModel, snap: GraphModel.SerialPrefixSnapshot) bool {
    if (!snap.valid or snap.seq_len == 0 or snap.seq_len > self.token_history.len) return false;
    if (self.serial_prefix_lora_dirty or snap.lora_slot != self.active_lora_slot) return false;
    if (self.num_retired_chunks != snap.retired_chunks) return false;

    const max_w: u32 = @max(self.serial_prefix_max_written_seq_len, self.seq_len);
    if (self.m82) |rt| {
        if (!snap.m82_slot_valid) return false;
        return rt.canRestoreSerialPrefixSnapshot(snap.seq_len, max_w);
    }

    if (self.is_ds_v41_attn or self.mla_kv_arena != null) return false;
    for (self.layers) |layer| {
        switch (layer.attn) {
            .swa => |swa| {
                const cap = swa.kv_ring.ring_capacity;
                if (cap > 0) {
                    const safe_limit: u64 = @as(u64, snap.seq_len -| swa.kv_ring.window_size) + @as(u64, cap);
                    if (max_w > snap.seq_len and @as(u64, max_w) > safe_limit) return false;
                }
            },
            .qsa => |qsa| {
                const cap = qsa.kv_ring.ring_capacity;
                if (cap > 0) {
                    const safe_limit: u64 = @as(u64, snap.seq_len -| qsa.kv_ring.window_size) + @as(u64, cap);
                    if (max_w > snap.seq_len and @as(u64, max_w) > safe_limit) return false;
                }
            },
            else => {},
        }
    }
    if (self.hasDFlareCtxHistory() and self.dflare_ctx_hist_cap > 0) {
        if (!snap.has_dflare_ctx_hist) return false;
        const safe_limit: u64 = @as(u64, snap.seq_len -| self.dflare_ctx_hist_cap) + @as(u64, self.dflare_ctx_hist_cap);
        if (max_w > snap.seq_len and @as(u64, max_w) > safe_limit) return false;
    }
    return true;
}

/// Tier 2: captures recurrent/window/metadata boundary state into startup-preallocated
/// wired snapshot slot `slot_idx` (`0` extra full-attention KV tile RAM, `0` hot-path allocs).
/// Returns `true` if the snapshot was saved, or `false` if skipped gracefully (unsupported
/// architecture, `seq_len == 0`, or insufficient preallocated snapshot slots).
pub fn saveSerialPrefixSnapshot(self: *GraphModel, slot_idx: u8) GraphStepError!bool {
    if (!serialPrefixSupported(self)) return false;
    if (self.seq_len == 0 or self.seq_len > self.token_history.len) return false;
    if (slot_idx >= self.serial_prefix_snapshot_slots or slot_idx >= GraphModel.SERIAL_PREFIX_MAX_SNAPSHOTS) {
        return false;
    }
    if (self.serial_prefix_lora_dirty or self.active_lora_slot != self.serial_prefix_lora_slot) return false;

    // Drain any asynchronous decode frame before reading/cloning GPU state.
    var drain_frame: ?metal.Compute.Frame = null;
    try self.flushFrame(&drain_frame);

    if (self.m82) |rt| {
        if (!rt.saveSerialPrefixSnapshot(slot_idx, self.seq_len)) return false;
    } else {
        if (self.is_ds_v41_attn or self.mla_kv_arena != null) return false;
        if (self.gdn_arena != null and self.serial_gdn_snapshot_pool == null) return false;
        if (self.kda_arena != null and self.serial_kda_snapshot_pool == null) return false;
        if (self.has_qwen4_ple and (slot_idx >= self.serial_qwen4_ple_snap_slots or self.serial_qwen4_ple_snap_off == 0)) {
            return false;
        }

        var frame_opt: ?metal.Compute.Frame = null;
        errdefer if (frame_opt) |*f| f.abort();
        var has_prior_dispatch = false;

        if (self.gdn_arena) |*ga| {
            const pool = &(self.serial_gdn_snapshot_pool.?);
            const f = try self.ensureFrame(&frame_opt);
            const dst_state = pool.stateBinding(self.scratch_buf, slot_idx) catch return error.InvalidArgument;
            const dst_conv = pool.convBinding(self.scratch_buf, slot_idx) catch return error.InvalidArgument;
            const has_conv = (self.gdn_conv_f16_per_layer > 0 and self.gdn_conv_base_off > 0 and dst_conv != null);
            try self.hybrid_pipes.encodeGdnCloneState(f, .{
                .src_state = .{ .buffer = self.scratch_buf, .offset = ga.base_offset },
                .dst_state = dst_state,
                .src_conv = if (has_conv) .{ .buffer = self.scratch_buf, .offset = self.gdn_conv_base_off } else null,
                .dst_conv = if (has_conv) dst_conv else null,
                .num_gdn_layers = ga.spec.num_gdn_layers,
                .state_f32_per_layer = @intCast(ga.layer_state_elems),
                .src_state_layer_stride_f32 = @intCast(ga.layer_stride_bytes / @sizeOf(f32)),
                .dst_state_layer_stride_f32 = pool.stateLayerStrideF32(),
                .conv_f16_per_layer = if (has_conv) self.gdn_conv_f16_per_layer else 0,
                .src_conv_layer_stride_f16 = if (has_conv) self.gdn_conv_layer_stride_f16 else 0,
                .dst_conv_layer_stride_f16 = if (has_conv) pool.convLayerStrideF16() else 0,
            }, has_prior_dispatch);
            has_prior_dispatch = true;
        }
        if (self.kda_arena) |*ka| {
            const pool = &(self.serial_kda_snapshot_pool.?);
            const f = try self.ensureFrame(&frame_opt);
            const dst_state = pool.stateBinding(self.scratch_buf, slot_idx) catch return error.InvalidArgument;
            const dst_conv = pool.convBinding(self.scratch_buf, slot_idx) catch return error.InvalidArgument;
            const has_conv = (self.kda_conv_f16_per_layer > 0 and self.kda_conv_base_off > 0 and dst_conv != null);
            try self.hybrid_pipes.encodeGdnCloneState(f, .{
                .src_state = .{ .buffer = self.scratch_buf, .offset = ka.base_offset },
                .dst_state = dst_state,
                .src_conv = if (has_conv) .{ .buffer = self.scratch_buf, .offset = self.kda_conv_base_off } else null,
                .dst_conv = if (has_conv) dst_conv else null,
                .num_gdn_layers = ka.spec.num_gdn_layers,
                .state_f32_per_layer = @intCast(ka.layer_state_elems),
                .src_state_layer_stride_f32 = @intCast(ka.layer_stride_bytes / @sizeOf(f32)),
                .dst_state_layer_stride_f32 = pool.stateLayerStrideF32(),
                .conv_f16_per_layer = if (has_conv) self.kda_conv_f16_per_layer else 0,
                .src_conv_layer_stride_f16 = if (has_conv) self.kda_conv_layer_stride_f16 else 0,
                .dst_conv_layer_stride_f16 = if (has_conv) pool.convLayerStrideF16() else 0,
            }, has_prior_dispatch);
            has_prior_dispatch = true;
        }
        if (frame_opt != null) {
            try self.flushFrame(&frame_opt);
        }

        if (self.has_qwen4_ple) {
            const base = self.scratch_arena.bytes();
            const slot_base: usize = @as(usize, @intCast(self.serial_qwen4_ple_snap_off)) +
                @as(usize, slot_idx) * self.serial_qwen4_ple_snap_slot_bytes;
            var cursor: usize = 0;
            for (self.layers) |layer| {
                const ple_w = layer.qwen4_ple orelse continue;
                const state_bytes = @as(usize, ple_w.state_len) * 4 * self.config.hidden_size * @sizeOf(f16);
                const aligned_step = std.mem.alignForward(usize, state_bytes, 64);
                if (cursor + state_bytes > self.serial_qwen4_ple_snap_slot_bytes) return false;
                const src_off: usize = @intCast(ple_w.conv_state_off);
                @memcpy(base[slot_base + cursor ..][0..state_bytes], base[src_off..][0..state_bytes]);
                cursor += aligned_step;
            }
        }
    }

    self.serial_prefix_snapshots[slot_idx] = .{
        .valid = true,
        .seq_len = self.seq_len,
        .mrope_next_pos = self.mrope_next_pos,
        .retired_chunks = self.num_retired_chunks,
        .media_digest = self.serial_prefix_media_digest,
        .lora_slot = self.active_lora_slot,
        .token_hash = hashSerialPrefixTokens(self.token_history[0..self.seq_len]),
        .has_dflare_ctx_hist = self.hasDFlareCtxHistory(),
        .dflare_ctx_hist_len = self.dflare_ctx_hist_len,
        .m82_slot_valid = (self.m82 != null),
    };
    self.serial_prefix_stats.snapshot_saves += 1;
    return true;
}

/// Tier 2: selects the deepest valid boundary snapshot with `snap.seq_len < tokens.len`
/// matching `media_digest`, active LoRA slot, rolling token hash, and exact `token_history`,
/// restores recurrent/window/MRoPE state with `0` hot-path heap allocations, sets
/// `self.seq_len = snap.seq_len`, and returns `snap.seq_len` (or `null` on miss).
pub fn restoreSerialPrefixSnapshot(
    self: *GraphModel,
    tokens: []const u32,
    media_digest: u64,
) GraphStepError!?u32 {
    if (!serialPrefixSupported(self) or tokens.len == 0) return null;
    const cap: usize = @min(@as(usize, self.serial_prefix_snapshot_slots), GraphModel.SERIAL_PREFIX_MAX_SNAPSHOTS);
    if (cap == 0) return null;

    var drain_frame: ?metal.Compute.Frame = null;
    try self.flushFrame(&drain_frame);

    var best_slot: ?u8 = null;
    var best_len: u32 = 0;
    for (0..cap) |si| {
        const snap = self.serial_prefix_snapshots[si];
        if (!snap.valid) continue;
        if (snap.seq_len == 0 or snap.seq_len >= tokens.len) continue;
        if (snap.seq_len <= best_len) continue;
        if (snap.media_digest != media_digest) continue;
        if (!canRestoreSerialPrefixSnapshotAt(self, snap)) continue;
        if (snap.token_hash != hashSerialPrefixTokens(tokens[0..snap.seq_len])) continue;
        if (!std.mem.eql(u32, self.token_history[0..snap.seq_len], tokens[0..snap.seq_len])) continue;
        best_slot = @intCast(si);
        best_len = snap.seq_len;
    }

    const slot_idx = best_slot orelse return null;
    const snap = self.serial_prefix_snapshots[slot_idx];
    const max_w: u32 = @max(self.serial_prefix_max_written_seq_len, self.seq_len);

    if (self.m82) |rt| {
        if (!rt.restoreSerialPrefixSnapshot(slot_idx, snap.seq_len, max_w)) return null;
    } else {
        var frame_opt: ?metal.Compute.Frame = null;
        errdefer if (frame_opt) |*f| f.abort();
        var has_prior_dispatch = false;

        if (self.gdn_arena) |*ga| {
            const pool = &(self.serial_gdn_snapshot_pool orelse return null);
            const f = try self.ensureFrame(&frame_opt);
            const src_state = pool.stateBinding(self.scratch_buf, slot_idx) catch return error.InvalidArgument;
            const src_conv = pool.convBinding(self.scratch_buf, slot_idx) catch return error.InvalidArgument;
            const has_conv = (self.gdn_conv_f16_per_layer > 0 and self.gdn_conv_base_off > 0 and src_conv != null);
            try self.hybrid_pipes.encodeGdnCloneState(f, .{
                .src_state = src_state,
                .dst_state = .{ .buffer = self.scratch_buf, .offset = ga.base_offset },
                .src_conv = if (has_conv) src_conv else null,
                .dst_conv = if (has_conv) .{ .buffer = self.scratch_buf, .offset = self.gdn_conv_base_off } else null,
                .num_gdn_layers = ga.spec.num_gdn_layers,
                .state_f32_per_layer = @intCast(ga.layer_state_elems),
                .src_state_layer_stride_f32 = pool.stateLayerStrideF32(),
                .dst_state_layer_stride_f32 = @intCast(ga.layer_stride_bytes / @sizeOf(f32)),
                .conv_f16_per_layer = if (has_conv) self.gdn_conv_f16_per_layer else 0,
                .src_conv_layer_stride_f16 = if (has_conv) pool.convLayerStrideF16() else 0,
                .dst_conv_layer_stride_f16 = if (has_conv) self.gdn_conv_layer_stride_f16 else 0,
            }, has_prior_dispatch);
            has_prior_dispatch = true;
        }
        if (self.kda_arena) |*ka| {
            const pool = &(self.serial_kda_snapshot_pool orelse return null);
            const f = try self.ensureFrame(&frame_opt);
            const src_state = pool.stateBinding(self.scratch_buf, slot_idx) catch return error.InvalidArgument;
            const src_conv = pool.convBinding(self.scratch_buf, slot_idx) catch return error.InvalidArgument;
            const has_conv = (self.kda_conv_f16_per_layer > 0 and self.kda_conv_base_off > 0 and src_conv != null);
            try self.hybrid_pipes.encodeGdnCloneState(f, .{
                .src_state = src_state,
                .dst_state = .{ .buffer = self.scratch_buf, .offset = ka.base_offset },
                .src_conv = if (has_conv) src_conv else null,
                .dst_conv = if (has_conv) .{ .buffer = self.scratch_buf, .offset = self.kda_conv_base_off } else null,
                .num_gdn_layers = ka.spec.num_gdn_layers,
                .state_f32_per_layer = @intCast(ka.layer_state_elems),
                .src_state_layer_stride_f32 = pool.stateLayerStrideF32(),
                .dst_state_layer_stride_f32 = @intCast(ka.layer_stride_bytes / @sizeOf(f32)),
                .conv_f16_per_layer = if (has_conv) self.kda_conv_f16_per_layer else 0,
                .src_conv_layer_stride_f16 = if (has_conv) pool.convLayerStrideF16() else 0,
                .dst_conv_layer_stride_f16 = if (has_conv) self.kda_conv_layer_stride_f16 else 0,
            }, has_prior_dispatch);
            has_prior_dispatch = true;
        }

        // Refresh any partial QSA micro-block summary touched by tokens `>= snap.seq_len`
        // so `ami_qsa_index_blocks` sees bit-exact summaries for `[0 .. snap.seq_len)`.
        if (max_w > snap.seq_len) {
            const blk_tok = @max(@as(u32, 1), self.config.qsa_block_size);
            for (self.layers) |layer| {
                switch (layer.attn) {
                    .qsa => |qsa| {
                        if (qsa.real_idx_qk_proj != null) continue;
                        if (qsa.kv_ring.window_size == 0 and (snap.seq_len % blk_tok) == 0) continue;
                        const f = try self.ensureFrame(&frame_opt);
                        const win_start: u32 = if (qsa.kv_ring.window_size > 0 and snap.seq_len > qsa.kv_ring.window_size)
                            (snap.seq_len - qsa.kv_ring.window_size)
                        else
                            0;
                        const start_block: u32 = if (qsa.kv_ring.window_size > 0) (win_start / blk_tok) else (snap.seq_len / blk_tok);
                        const end_block: u32 = (snap.seq_len + blk_tok - 1) / blk_tok;
                        const raw_blocks: u32 = if (qsa.kv_ring.window_size > 0)
                            (if (end_block > start_block) (end_block - start_block) else 1)
                        else
                            1;
                        const ring_blocks: u32 = if (qsa.kv_ring.ring_capacity > 0) @max(@as(u32, 1), qsa.kv_ring.ring_capacity / blk_tok) else raw_blocks;
                        const num_blocks: u32 = @min(raw_blocks, ring_blocks);
                        const summary_kv_tiles: metal.BufferBinding = if (qsa.supports_retire_q8 and self.retired_kv_pool != null)
                            .{ .buffer = self.scratch_buf, .offset = qsa.full_tile_table_off }
                        else
                            qsa.kv_ring.tileTableBinding(self.scratch_buf);
                        try self.hybrid_pipes.encodeQsaUpdateBlockSummary(f, .{
                            .kv_tiles = summary_kv_tiles,
                            .block_keys = .{ .buffer = self.scratch_buf, .offset = qsa.block_keys_off },
                            .num_kv_heads = self.config.num_key_value_heads,
                            .head_dim = self.config.head_dim,
                            .kv_len = snap.seq_len,
                            .window_size = qsa.kv_ring.window_size,
                            .ring_capacity = qsa.kv_ring.ring_capacity,
                            .chunk_tokens = qsa.kv_ring.chunk_tokens,
                            .block_tokens = blk_tok,
                            .start_block = start_block,
                            .num_blocks = num_blocks,
                        }, has_prior_dispatch);
                        has_prior_dispatch = true;
                    },
                    else => {},
                }
            }
        }
        if (frame_opt != null) {
            try self.flushFrame(&frame_opt);
        }

        if (self.has_qwen4_ple) {
            if (slot_idx >= self.serial_qwen4_ple_snap_slots or self.serial_qwen4_ple_snap_off == 0) return null;
            const base = self.scratch_arena.bytes();
            const slot_base: usize = @as(usize, @intCast(self.serial_qwen4_ple_snap_off)) +
                @as(usize, slot_idx) * self.serial_qwen4_ple_snap_slot_bytes;
            var cursor: usize = 0;
            for (self.layers) |layer| {
                const ple_w = layer.qwen4_ple orelse continue;
                const state_bytes = @as(usize, ple_w.state_len) * 4 * self.config.hidden_size * @sizeOf(f16);
                const aligned_step = std.mem.alignForward(usize, state_bytes, 64);
                if (cursor + state_bytes > self.serial_qwen4_ple_snap_slot_bytes) return null;
                const dst_off: usize = @intCast(ple_w.conv_state_off);
                @memcpy(base[dst_off..][0..state_bytes], base[slot_base + cursor ..][0..state_bytes]);
                cursor += aligned_step;
            }
        }
    }

    self.seq_len = snap.seq_len;
    self.mrope_next_pos = snap.mrope_next_pos;
    self.serial_prefix_media_digest = snap.media_digest;
    self.serial_prefix_lora_slot = snap.lora_slot;
    self.serial_prefix_lora_dirty = false;
    self.dflare_ctx_hist_len = snap.dflare_ctx_hist_len;
    self.dflare_ctx_hist_epoch +%= 1;
    self.last_logits_row = 0;
    self.last_verified_nodes = 0;
    self.last_dsa_valid = false;
    self.last_dsa_num_rows = 0;
    self.last_dsa_selected_row = 0;
    self.last_dsa_is_wide = false;
    self.loop_cd_think.reset();
    if (self.ple_rt) |prt| {
        prt.scratch.resetStep();
    }
    // Invalidate any deeper snapshots whose KV slots (`>= snap.seq_len`) will be overwritten.
    self.invalidateSerialPrefixSnapshotsFrom(snap.seq_len);
    self.serial_prefix_stats.snapshot_restores += 1;
    return snap.seq_len;
}

/// Returns a deterministic 64-bit identity for the active LoRA adapter used to
/// isolate persistent `M9.25` serial disk-prefix artifacts across adapter switches.
/// Returns `0` for plain base model (`NO_ADAPTER`), `maxInt(u64)` if adapter state
/// is dirty or unresolved, and a non-zero non-sentinel Wyhash otherwise.
pub fn serialPrefixAdapterIdentity(self: *const GraphModel) u64 {
    if (self.serial_prefix_lora_dirty) return std.math.maxInt(u64);
    if (self.active_lora_slot == lora.NO_ADAPTER) return 0;
    const reg = self.lora_registry orelse return std.math.maxInt(u64);
    const adp = reg.adapterAt(self.active_lora_slot) orelse return std.math.maxInt(u64);

    var h = std.hash.Wyhash.init(0x4144_4150_5445_5231);
    var meta_buf: [28]u8 = undefined;
    std.mem.writeInt(u32, meta_buf[0..4], self.active_lora_slot, .little);
    std.mem.writeInt(u32, meta_buf[4..8], adp.rank, .little);
    std.mem.writeInt(u32, meta_buf[8..12], @bitCast(adp.scale), .little);
    std.mem.writeInt(u64, meta_buf[12..20], @intCast(adp.wired_bytes), .little);
    std.mem.writeInt(u32, meta_buf[20..24], adp.target_mask, .little);
    std.mem.writeInt(u32, meta_buf[24..28], @intFromBool(adp.use_dora), .little);
    h.update(&meta_buf);
    h.update(adp.nameSlice());
    const digest = h.final();
    if (digest == 0 or digest == std.math.maxInt(u64)) return 1;
    return digest;
}

/// Unified serial prefix preparation helper for `GraphChatEngineRunner`, `ServeRunner`,
/// and `SpecEngine`:
/// 1. Tier 1: monotonic LCP continuation (`lcp == self.seq_len` and `lcp < tokens.len`),
/// 2. Tier 2: deepest valid boundary snapshot restore (`snap.seq_len < tokens.len`),
/// 3. Tier 3 (`M9.25`): persistent 512-token boundary chain restore from `serial_disk_cache`,
/// 4. Miss: full `resetKvCache()`, stamping `media_digest` and active LoRA slot.
pub fn prepareSerialPrefix(
    self: *GraphModel,
    tokens: []const u32,
    media_digest: u64,
) GraphStepError!GraphModel.SerialPrefixPrepareResult {
    return self.prepareSerialPrefixEx(tokens, media_digest, true);
}

pub fn prepareSerialPrefixEx(
    self: *GraphModel,
    tokens: []const u32,
    media_digest: u64,
    allow_spec_disk: bool,
) GraphStepError!GraphModel.SerialPrefixPrepareResult {
    const lcp = self.matchSerialPrefixLcp(tokens, media_digest);
    if (lcp > 0 and lcp == self.seq_len and lcp < tokens.len) {
        self.serial_prefix_stats.hits += 1;
        self.serial_prefix_stats.reused_tokens += lcp;
        if (self.serial_disk_cache) |cache| {
            if (lcp >= disk_prefix.BOUNDARY_TOKENS) {
                const adapter_id = self.serialPrefixAdapterIdentity();
                if (adapter_id != std.math.maxInt(u64)) {
                    cache.noteRamReuse(tokens[0..lcp], media_digest, adapter_id);
                }
            }
        }
        return .{ .start_pos = lcp, .mode = .lcp_continuation };
    }
    if (try self.restoreSerialPrefixSnapshot(tokens, media_digest)) |snap_len| {
        self.serial_prefix_stats.hits += 1;
        self.serial_prefix_stats.reused_tokens += snap_len;
        if (self.serial_disk_cache) |cache| {
            if (snap_len >= disk_prefix.BOUNDARY_TOKENS) {
                const adapter_id = self.serialPrefixAdapterIdentity();
                if (adapter_id != std.math.maxInt(u64)) {
                    cache.noteRamReuse(tokens[0..snap_len], media_digest, adapter_id);
                }
            }
        }
        return .{ .start_pos = snap_len, .mode = .snapshot_restore };
    }
    if (self.serial_disk_cache) |cache| {
        const spec_ok = allow_spec_disk or !cache.hasSpecCodec();
        if (spec_ok and serialPrefixSupported(self) and tokens.len > disk_prefix.BOUNDARY_TOKENS) {
            if (disk_prefix.restoreSerialDiskPrefix(self, tokens, media_digest)) |restored| {
                self.serial_prefix_stats.hits += 1;
                self.serial_prefix_stats.reused_tokens += restored;
                return .{ .start_pos = restored, .mode = .disk_restore };
            }
        }
    }
    self.resetKvCache();
    self.serial_prefix_media_digest = media_digest;
    self.serial_prefix_lora_slot = self.active_lora_slot;
    self.serial_prefix_lora_dirty = false;
    self.serial_prefix_stats.misses += 1;
    return .{ .start_pos = 0, .mode = .full_reset };
}

/// Zero-allocation incremental prompt prefill helper that lands cleanly on
/// optional Tier 2 snapshot boundaries (`boundary_snapshot_pos`, `pre_last_snapshot_slot`)
/// and, when non-spec `serial_disk_cache` is attached, on every exact 512-token
/// boundary `< prompt_tokens.len` to enqueue SARIA-gated persistent disk spills.
pub fn prefillWithSerialDiskBoundaries(
    self: *GraphModel,
    prompt_tokens: []const u32,
    start_pos: usize,
    compute_final_logits: bool,
    boundary_snapshot_pos: ?usize,
    pre_last_snapshot_slot: ?u8,
) GraphStepError!u32 {
    if (prompt_tokens.len == 0 or start_pos > prompt_tokens.len) return error.InvalidBatchSize;
    if (prompt_tokens.len > self.max_seq_len) return error.SequenceFull;
    if (start_pos == prompt_tokens.len) {
        return if (compute_final_logits and self.last_logits_row < self.out_token_ids_host.len)
            self.out_token_ids_host[self.last_logits_row]
        else
            0;
    }

    const chunk_cap: usize = @max(@as(usize, 1), @as(usize, self.prefillChunkCap()));
    const spill_disk = (self.serial_disk_cache != null and !self.serial_disk_cache.?.hasSpecCodec());
    const pre_last_pos: ?usize = if (pre_last_snapshot_slot != null and prompt_tokens.len >= 2)
        prompt_tokens.len - 1
    else
        null;

    var p_pos: usize = start_pos;
    var first_tok: u32 = 0;
    while (p_pos < prompt_tokens.len) {
        var p_end: usize = @min(prompt_tokens.len, p_pos + chunk_cap);
        if (boundary_snapshot_pos) |b_pos| {
            if (b_pos > p_pos and b_pos < p_end) {
                p_end = b_pos;
            }
        }
        if (pre_last_pos) |pl_pos| {
            if (pl_pos > p_pos and pl_pos < p_end) {
                p_end = pl_pos;
            }
        }
        if (spill_disk) {
            const next_disk_bndry: usize = ((p_pos / disk_prefix.BOUNDARY_TOKENS) + 1) * disk_prefix.BOUNDARY_TOKENS;
            if (next_disk_bndry < prompt_tokens.len and next_disk_bndry < p_end) {
                p_end = next_disk_bndry;
            }
        }
        const is_last = (p_end == prompt_tokens.len);
        first_tok = try self.prefillChunk(
            prompt_tokens[p_pos..p_end],
            @intCast(p_pos),
            is_last and compute_final_logits,
        );

        if (boundary_snapshot_pos) |b_pos| {
            if (p_end == b_pos and b_pos < prompt_tokens.len) {
                _ = try self.saveSerialPrefixSnapshot(0);
            }
        }
        if (pre_last_snapshot_slot) |slot| {
            if (pre_last_pos) |pl_pos| {
                if (p_end == pl_pos and (boundary_snapshot_pos == null or pl_pos != boundary_snapshot_pos.? or slot != 0)) {
                    _ = try self.saveSerialPrefixSnapshot(slot);
                }
            }
        }
        if (spill_disk and (p_end % disk_prefix.BOUNDARY_TOKENS) == 0 and p_end < prompt_tokens.len) {
            disk_prefix.maybeSpillSerialDiskBoundary(self, prompt_tokens[p_end]);
        }
        p_pos = p_end;
    }
    return first_tok;
}

pub fn kvRetireEnabled(self: *const GraphModel) bool {
    return self.retired_kv_pool != null;
}

pub fn retiredKvChunks(self: *const GraphModel) u32 {
    return self.num_retired_chunks;
}

pub fn kvRetireEvents(self: *const GraphModel) u64 {
    return self.kv_retire_events;
}

pub fn activeKvWiredBytes(self: *const GraphModel) u64 {
    return self.active_kv_wired_bytes;
}

pub fn retiredKvWiredBytes(self: *const GraphModel) u64 {
    return self.retired_kv_wired_bytes;
}

pub fn syncActiveKvTileTables(self: *GraphModel) void {
    if (self.active_tile_phys_ring.len == 0) return;
    const active_n: usize = self.active_kv_chunks;
    for (self.layers) |*layer| {
        switch (layer.attn) {
            .gqa => |*gqa| {
                if (gqa.kv_tiles_host.len == 0) continue;
                for (0..active_n) |slot| {
                    const phys: usize = self.active_tile_phys_ring[slot];
                    const idx = gqa.kv_tile_start + phys * 2;
                    gqa.kv_tiles_host[slot] = attention.KvTilePair.fromTiles(
                        self.gqa_kv_tiles[idx],
                        self.gqa_kv_tiles[idx + 1],
                        .rgba16f,
                    );
                }
            },
            .qsa => |*qsa| {
                if (!qsa.supports_retire_q8 or qsa.full_tile_table_host.len == 0) continue;
                for (0..active_n) |slot| {
                    const c = self.num_retired_chunks + @as(u32, @intCast(slot));
                    if (c >= qsa.full_tile_table_host.len) break;
                    const phys: usize = self.active_tile_phys_ring[slot];
                    qsa.full_tile_table_host[c] = attention.KvTilePair.fromTiles(
                        qsa.kv_ring.k_tiles[phys],
                        qsa.kv_ring.v_tiles[phys],
                        .rgba16f,
                    );
                }
            },
            .gdn, .swa, .mla_csa2, .kda, .mla_dsa, .ds_v41_mla => {},
        }
    }
}

pub fn retireOldestActiveChunk(self: *GraphModel) GraphStepError!void {
    var pool = &(self.retired_kv_pool.?);
    std.debug.assert(self.num_retired_chunks < self.max_retired_per_layer);
    const retired_idx: usize = self.num_retired_chunks;
    const phys_oldest: usize = self.active_tile_phys_ring[0];
    const active_n: usize = self.active_kv_chunks;

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();
    var dispatched = false;

    for (self.layers) |*layer| {
        switch (layer.attn) {
            .gqa => |*gqa| {
                const dst_slot = try pool.acquireSlot();
                gqa.retired_ids_host[retired_idx] = dst_slot;
                const idx = gqa.kv_tile_start + phys_oldest * 2;
                try self.attn_pipes.encodeKvRetireTileToQ8(&frame, .{
                    .k_tile = self.gqa_kv_tiles[idx],
                    .v_tile = self.gqa_kv_tiles[idx + 1],
                    .pool = pool,
                    .pool_buf = self.scratch_buf,
                    .dst_slot = dst_slot,
                }, false);
                dispatched = true;
            },
            .qsa => |*qsa| {
                if (!qsa.supports_retire_q8) continue;
                const dst_slot = try pool.acquireSlot();
                qsa.retired_ids_host[retired_idx] = dst_slot;
                try self.attn_pipes.encodeKvRetireTileToQ8(&frame, .{
                    .k_tile = qsa.kv_ring.k_tiles[phys_oldest],
                    .v_tile = qsa.kv_ring.v_tiles[phys_oldest],
                    .pool = pool,
                    .pool_buf = self.scratch_buf,
                    .dst_slot = dst_slot,
                }, false);
                dispatched = true;
            },
            .gdn, .swa, .mla_csa2, .kda, .mla_dsa, .ds_v41_mla => {},
        }
    }

    if (dispatched) {
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
    } else {
        frame.abort();
    }

    if (active_n > 1) {
        for (0..active_n - 1) |i| {
            self.active_tile_phys_ring[i] = self.active_tile_phys_ring[i + 1];
        }
        self.active_tile_phys_ring[active_n - 1] = @intCast(phys_oldest);
    }
    self.num_retired_chunks += 1;
    self.kv_retire_events += 1;
    self.syncActiveKvTileTables();
}

pub fn retireBeforeCommitRange(self: *GraphModel, base_pos: u32, count: u32) GraphStepError!void {
    self.recordSerialPrefixCommitRange(base_pos, count);
    if (self.retired_kv_pool == null or count == 0) return;
    const last_chunk: u32 = (base_pos + count - 1) / self.retire_chunk_tokens;
    while (last_chunk >= self.num_retired_chunks + self.active_kv_chunks and
        self.num_retired_chunks < self.max_retired_per_layer and
        base_pos >= (self.num_retired_chunks + 1) * self.retire_chunk_tokens)
    {
        try self.retireOldestActiveChunk();
    }
}

pub fn retireExcessCompletedChunks(self: *GraphModel) GraphStepError!void {
    if (self.retired_kv_pool == null or self.seq_len == 0) return;
    const total_live_chunks: u32 = (self.seq_len + self.retire_chunk_tokens - 1) / self.retire_chunk_tokens;
    while (total_live_chunks > self.num_retired_chunks + self.kv_retire_after_chunks and
        self.num_retired_chunks < self.max_retired_per_layer and
        self.seq_len >= (self.num_retired_chunks + 1) * self.retire_chunk_tokens)
    {
        try self.retireOldestActiveChunk();
    }
}

pub fn resetLoopIsolationStats(self: *GraphModel) void {
    self.loop_stats = .{};
}

pub fn loopIsolationStats(self: *const GraphModel) LoopIsolationStats {
    return self.loop_stats;
}

pub fn pleStats(self: *const GraphModel) ?ple_mod.Stats {
    const prt = self.ple_rt orelse return null;
    return prt.store.stats();
}

pub fn resetPleStats(self: *GraphModel) void {
    if (self.ple_rt) |prt| {
        prt.store.resetStats();
    }
}

pub fn decodePhaseTimings(self: *const GraphModel) DecodePhaseTimings {
    return self.decode_phase_timings;
}

pub fn resetDecodePhaseTimings(self: *GraphModel) void {
    self.decode_phase_timings = .{};
}

pub fn aneAdmitRanks(self: *const GraphModel) u32 {
    if (self.cold_rt) |crt| return crt.ane_admit_ranks;
    return self.ane_admit_ranks;
}

pub fn anePolicy(self: *const GraphModel) graph_predictor.AnePolicy {
    if (self.cold_rt) |crt| return crt.ane_gate.policy;
    return self.ane_policy;
}

pub fn aneAutoBypassed(self: *const GraphModel) bool {
    if (self.cold_rt) |crt| return crt.ane_gate.bypassed;
    return false;
}

pub fn hasColdExperts(self: *const GraphModel) bool {
    return self.cold_rt != null;
}

pub fn setColdExpertMinWeight(self: *GraphModel, min_weight: f32) void {
    const clamped = @max(@as(f32, 0.0), min_weight);
    self.cold_expert_min_weight = clamped;
    if (self.m82) |rt| rt.setColdExpertMinWeight(clamped);
}

pub fn coldExpertMinWeight(self: *const GraphModel) f32 {
    return self.cold_expert_min_weight;
}

pub fn coldExpertStats(self: *const GraphModel) ?qwen3.ColdExpertStats {
    const crt = self.cold_rt orelse return null;
    var total_cold: u32 = 0;
    for (self.layers) |l| total_cold += l.cold_expert_count;
    return .{
        .total_cold_experts = total_cold,
        .slot_count = crt.slot_count,
        .io_backend = crt.reader.activeBackend(),
        .ane_predictor_active = crt.ane_predictor != null,
        .ane_predictor_uses_ne = if (crt.ane_predictor) |p| p.usesNeuralEngine() else false,
        .ane_predictor_compile_ms = if (crt.ane_predictor) |p| p.totalCompileMs() else 0.0,
        .cache_telemetry = crt.expert_cache.telemetry(),
    };
}

pub fn totalWiredBytes(self: *const GraphModel) u64 {
    return self.total_wired_bytes + if (self.lora_ws) |*ws| ws.arena.bytes().len else 0;
}

pub fn shardCount(self: *const GraphModel) usize {
    return self.weight_shards.len;
}

pub fn resetColdTelemetry(self: *GraphModel) void {
    if (self.cold_rt) |crt| {
        crt.expert_cache.resetTelemetry();
        crt.ane_gate.reset();
    }
}

pub fn singleExpertBytes(self: *const GraphModel) u64 {
    return self.single_expert_bytes;
}

pub fn totalLayersNonExpertBytes(self: *const GraphModel) u64 {
    return self.total_layers_non_expert_bytes;
}

pub fn m7Stats(self: *const GraphModel) M7Stats {
    return self.m7_stats;
}

pub fn resetM7Stats(self: *GraphModel) void {
    self.m7_stats = .{};
}

/// Mean-pooled final encoder hidden summary (`[hidden_size]` FP32) for `DSpark` (`D10`)
/// on `BackboneKind.causal_enc_dec` models (returns `null` on decoder-only models or
/// before CED prefill has encoded any prompt tokens).
pub fn encoderSummaryF32(self: *const GraphModel) ?[]const f32 {
    if (!self.config.isCausalEncDec() or self.ced_encoder_prefix_len == 0 or self.ced_encoder_summary_host.len == 0) {
        return null;
    }
    return self.ced_encoder_summary_host;
}

/// Most recently accepted decoder top hidden state (`[hidden_size]` FP32) for `DSpark` (`D10`).
pub fn lastDecoderHiddenF32(self: *const GraphModel) []const f32 {
    if (self.m82) |rt| return rt.lastHiddenF32(0, self.config.hidden_size);
    return self.ced_last_decoder_hidden_host;
}

/// Most recent 4-stream pre-collapse hidden state (`[4 * hidden_size]` FP32) for `1L` `qwen4_exp_mtp`
/// (returns `null` when real-HF Qwen3.8 4-stream HC is not active).
pub fn lastFourStreamHiddenF32(self: *const GraphModel) ?[]const f32 {
    if (!self.has_qwen4_hc or self.last_four_stream_hidden_host.len == 0) return null;
    return self.last_four_stream_hidden_host;
}

/// Evaluates the target model's `lm_head` on `[block_width, hidden_size]` FP32 hidden
/// states on GPU and writes `[block_width, vocab_size]` FP32 logits into `out_logits`.
/// Zero dynamic heap allocations; wired as `dspark.LmHeadHook.callback` for `D10`.
pub fn evalLmHeadBatchF32(
    self: *GraphModel,
    slot_hiddens: []const f32,
    block_width: u8,
    out_logits: []f32,
) GraphStepError!void {
    const w: u32 = block_width;
    const h: usize = self.config.hidden_size;
    const v: usize = self.config.vocab_size;
    if (w == 0 or w > self.max_tree_nodes) return error.InvalidBatchSize;
    if (slot_hiddens.len < @as(usize, w) * h or out_logits.len < @as(usize, w) * v) {
        return error.InvalidBatchSize;
    }
    for (0..@as(usize, w) * h) |i| {
        self.x_norm_host[i] = @floatCast(slot_hiddens[i]);
    }
    var frame = try self.compute.beginFrame(self.timeout_ms);
    var frame_active = true;
    errdefer if (frame_active) frame.abort();
    try self.encodeLinearBatched(&frame, self.lm_head, self.x_norm_bind, self.logits_bind, w, false);
    const sig = try frame.commit();
    frame_active = false;
    try self.waitWithTimeoutDrain(sig);
    for (0..@as(usize, w) * v) |i| {
        out_logits[i] = @floatCast(self.logits_host[i]);
    }
}

/// Reads one row of `embed_tokens` directly from wired weight memory into `out_f32`
/// with zero GPU dispatches and zero dynamic heap allocations (shared by `DFlare` / `DFly2`).
pub fn readTokenEmbedF32(
    self: *const GraphModel,
    token_id: u32,
    out_f32: []f32,
) GraphStepError!void {
    const h: usize = self.config.hidden_size;
    const v: usize = self.config.vocab_size;
    if (token_id >= v or out_f32.len < h) return error.TokenOutOfRange;

    var shard_bytes: ?[]const u8 = null;
    for (self.weight_shards) |*ws| {
        if (ws.buffer.handle == self.embed.weight.buffer.handle) {
            shard_bytes = ws.arena.bytes();
            break;
        }
    }
    const bytes = shard_bytes orelse return error.InvalidBatchSize;
    const base: usize = @intCast(self.embed.weight.offset);
    const dt = self.embed.effectiveAmfDType();
    switch (dt) {
        .f32 => {
            const row_off = base + @as(usize, token_id) * h * 4;
            const row: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, bytes[row_off..][0 .. h * 4]));
            @memcpy(out_f32[0..h], row);
        },
        .f16 => {
            const row_off = base + @as(usize, token_id) * h * 2;
            const row: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, bytes[row_off..][0 .. h * 2]));
            for (row, 0..) |val, i| out_f32[i] = @floatCast(val);
        },
        .bf16 => {
            const row_off = base + @as(usize, token_id) * h * 2;
            const row: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, bytes[row_off..][0 .. h * 2]));
            for (row, 0..) |bits, i| out_f32[i] = @bitCast(@as(u32, bits) << 16);
        },
        else => {
            const qf_dt = quant_formats.DType.fromAmf(dt) orelse return error.UnsupportedDType;
            const gs: u16 = if (self.embed.group_size > 0) self.embed.group_size else 64;
            const params_slice: []const u8 = if (self.embed.scale_bias) |sb| blk: {
                const p_off: usize = @intCast(sb.offset);
                break :blk if (p_off < bytes.len) bytes[p_off..] else &.{};
            } else &.{};
            quant_formats.dequantRowCpuRef(
                qf_dt,
                gs,
                bytes[base..],
                params_slice,
                token_id,
                v,
                h,
                out_f32[0..h],
            ) catch return error.UnsupportedDType;
        },
    }
    if (self.m82) |rt| {
        if (rt.hasDFlareCtxHistory()) {
            dflare_dfly.registerContextHistoryProvider(self, graphDFlareContextHistoryCb);
        }
        if (rt.ink_embed_norm_f32) |enw| {
            var sq: f32 = 0.0;
            for (out_f32[0..h]) |val| sq += val * val;
            const inv_rms = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(h)) + self.config.rms_norm_eps);
            for (0..h) |i| {
                out_f32[i] = out_f32[i] * inv_rms * enw[i];
            }
        }
    } else if (self.hasDFlareCtxHistory()) {
        dflare_dfly.registerContextHistoryProvider(self, graphDFlareContextHistoryCb);
    }
}

pub fn hasDFlareCtxHistory(self: *const GraphModel) bool {
    if (self.m82) |rt| return rt.hasDFlareCtxHistory();
    return self.dflare_tap_count > 0 and self.dflare_ctx_hist_cap > 0 and self.dflare_ctx_hist_off > 0;
}

pub fn dflareTapCount(self: *const GraphModel) usize {
    if (self.m82) |rt| return rt.dflare_tap_count;
    return self.dflare_tap_count;
}

pub fn dflareTargetLayerIds(self: *const GraphModel) []const u16 {
    return self.dflare_target_layers[0..self.dflare_tap_count];
}

pub fn dflareTargetTaps(self: *const GraphModel) []const []const f32 {
    if (self.m82) |rt| return rt.dflareTargetTaps();
    return self.dflare_tap_slices[0..self.dflare_tap_count];
}

pub fn dflareGpuTargetTaps(self: *const GraphModel) ?dflare_dfly.GpuTargetTaps {
    if (self.m82) |rt| return rt.dflareGpuTargetTaps();
    if (self.dflare_tap_count == 0 or self.dflare_taps_gpu_off == 0) return null;
    return .{
        .taps = self.dflare_tap_gpu_binds[0..self.dflare_tap_count],
    };
}

pub fn dflareGpuContextHistory(self: *const GraphModel) ?dflare_dfly.GpuContextHistory {
    if (self.m82) |rt| return rt.dflareGpuContextHistory();
    if (!self.hasDFlareCtxHistory()) return null;
    return .{
        .taps_ring = .{ .buffer = self.scratch_buf, .offset = self.dflare_ctx_hist_off },
        .dtype = .f16,
        .cap = self.dflare_ctx_hist_cap,
        .len = self.dflare_ctx_hist_len,
        .epoch = self.dflare_ctx_hist_epoch,
    };
}

pub fn readDFlareCtxTapF32(self: *const GraphModel, pos: u32, tap_idx: usize, dst_f32: []f32) bool {
    if (self.m82) |rt| return rt.readDFlareCtxTapF32(pos, tap_idx, dst_f32);
    if (!self.hasDFlareCtxHistory() or tap_idx >= self.dflare_tap_count) return false;
    if (pos >= self.dflare_ctx_hist_len) return false;
    if (self.dflare_ctx_hist_len > self.dflare_ctx_hist_cap and pos + self.dflare_ctx_hist_cap < self.dflare_ctx_hist_len) {
        return false;
    }
    const h: usize = self.config.hidden_size;
    if (dst_f32.len < h) return false;
    const taps: usize = self.dflare_tap_count;
    const slot: usize = @intCast(pos % self.dflare_ctx_hist_cap);
    const total_elems: usize = @as(usize, self.dflare_ctx_hist_cap) * taps * h;
    const base = self.scratch_arena.bytes()[@intCast(self.dflare_ctx_hist_off)..][0 .. total_elems * @sizeOf(f16)];
    const hist_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, base));
    const src = hist_f16[(slot * taps + tap_idx) * h ..][0..h];
    for (0..h) |d| dst_f32[d] = @floatCast(src[d]);
    return true;
}

pub fn syncDFlareTapsFromTreeNode(self: *GraphModel, node_idx: usize) void {
    if (self.dflare_tap_count == 0 or self.dflare_taps_gpu_off == 0) return;
    const h: usize = self.config.hidden_size;
    const max_m: usize = self.max_tree_nodes;
    if (node_idx >= max_m) return;
    const stride_elems: usize = max_m * h;
    const stride_bytes: u64 = @as(u64, stride_elems) * @sizeOf(f16);
    const row_bytes: u64 = @as(u64, node_idx) * h * @sizeOf(f16);
    const all_bytes = self.scratch_arena.bytes()[@intCast(self.dflare_taps_gpu_off)..][0 .. self.dflare_tap_count * stride_elems * @sizeOf(f16)];
    const all_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, all_bytes));
    for (0..self.dflare_tap_count) |ti| {
        self.dflare_tap_gpu_binds[ti] = .{
            .buffer = self.scratch_buf,
            .offset = self.dflare_taps_gpu_off + @as(u64, ti) * stride_bytes + row_bytes,
        };
        if (self.dflare_tap_storage.len >= (ti + 1) * h) {
            const src = all_f16[(ti * max_m + node_idx) * h ..][0..h];
            const dst = self.dflare_tap_storage[ti * h ..][0..h];
            for (0..h) |d| dst[d] = @floatCast(src[d]);
            self.dflare_tap_slices[ti] = dst;
        }
    }
}

pub fn syncDFlareTapsFromRingPos(self: *GraphModel, pos: u32) void {
    if (!self.hasDFlareCtxHistory()) return;
    const h: usize = self.config.hidden_size;
    const taps: usize = self.dflare_tap_count;
    const slot: usize = @intCast(pos % self.dflare_ctx_hist_cap);
    const total_elems: usize = @as(usize, self.dflare_ctx_hist_cap) * taps * h;
    const ring_bytes = self.scratch_arena.bytes()[@intCast(self.dflare_ctx_hist_off)..][0 .. total_elems * @sizeOf(f16)];
    const hist_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, ring_bytes));
    const max_m: usize = self.max_tree_nodes;
    const stride_elems: usize = max_m * h;
    const stride_bytes: u64 = @as(u64, stride_elems) * @sizeOf(f16);
    const taps_bytes = self.scratch_arena.bytes()[@intCast(self.dflare_taps_gpu_off)..][0 .. taps * stride_elems * @sizeOf(f16)];
    const taps_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, taps_bytes));
    for (0..taps) |ti| {
        const src = hist_f16[(slot * taps + ti) * h ..][0..h];
        // Mirror into node 0 of `dflare_taps_gpu_off` so `dflareGpuTargetTaps` points to contiguous f16.
        @memcpy(taps_f16[ti * stride_elems ..][0..h], src);
        self.dflare_tap_gpu_binds[ti] = .{
            .buffer = self.scratch_buf,
            .offset = self.dflare_taps_gpu_off + @as(u64, ti) * stride_bytes,
        };
        if (self.dflare_tap_storage.len >= (ti + 1) * h) {
            const dst = self.dflare_tap_storage[ti * h ..][0..h];
            for (0..h) |d| dst[d] = @floatCast(src[d]);
            self.dflare_tap_slices[ti] = dst;
        }
    }
}

pub fn graphDFlareContextHistoryCb(
    ctx: *const anyopaque,
    out_len: *u32,
    out_epoch: *u64,
    pos: u32,
    tap_idx: usize,
    dst_f32: []f32,
) bool {
    const gm: *const GraphModel = @ptrCast(@alignCast(ctx));
    if (gm.m82) |rt| {
        out_len.* = rt.dflare_ctx_hist_len;
        out_epoch.* = rt.dflare_ctx_hist_epoch;
        if (dst_f32.len == 0) return rt.hasDFlareCtxHistory();
        return rt.readDFlareCtxTapF32(pos, tap_idx, dst_f32);
    }
    out_len.* = gm.dflare_ctx_hist_len;
    out_epoch.* = gm.dflare_ctx_hist_epoch;
    if (dst_f32.len == 0) return gm.hasDFlareCtxHistory();
    return gm.readDFlareCtxTapF32(pos, tap_idx, dst_f32);
}

pub fn bytesPerDecodeToken(self: *const GraphModel, seq_len: u32) u64 {
    if (self.m82) |rt| {
        return rt.activeDecodeBytes(&self.config, seq_len) + self.global_head_bytes;
    }
    const loops: u64 = self.effective_max_loops;
    var kv_bytes: u64 = 0;
    const dec_start: usize = if (self.config.isCausalEncDec()) self.config.num_encoder_layers else 0;
    for (self.layers[dec_start..]) |layer| {
        switch (layer.attn) {
            .gqa => |gqa| {
                kv_bytes += @as(u64, self.config.num_key_value_heads) * seq_len * (@as(u64, gqa.k_head_dim) + gqa.v_head_dim) * @sizeOf(f16);
            },
            .qsa => |qsa| {
                const vis_tok: u64 = if (qsa.kv_ring.window_size > 0)
                    @min(@as(u64, seq_len), qsa.kv_ring.window_size)
                else
                    @min(@as(u64, seq_len), @as(u64, self.config.qsa_top_k_blocks) * self.config.qsa_block_size);
                kv_bytes += 2 * @as(u64, self.config.num_key_value_heads) * vis_tok * self.config.head_dim * @sizeOf(f16);
            },
            .swa => |swa| {
                const vis_tok: u64 = @min(@as(u64, seq_len), swa.kv_ring.window_size);
                kv_bytes += @as(u64, swa.num_kv_heads) * vis_tok * (@as(u64, swa.k_head_dim) + swa.v_head_dim) * @sizeOf(f16);
            },
            .gdn => {
                const state_b = @as(u64, self.config.linear_num_value_heads) *
                    self.config.linear_key_head_dim * self.config.linear_value_head_dim * @sizeOf(f32);
                kv_bytes += 2 * state_b; // read + write recurrent state
            },
            .mla_csa2 => |mla| {
                const tok_b: u64 = if (self.mla_kv_arena) |*ka| ka.spec.bytesPerToken() else 890;
                const vis_sparse: u64 = @min(@as(u64, seq_len), @as(u64, self.config.csa2_top_k_blocks) * self.config.csa2_block_tokens);
                const vis_swa: u64 = @min(@as(u64, seq_len), self.config.swa_window);
                kv_bytes += vis_sparse * tok_b + vis_swa * (@as(u64, self.config.kv_lora_rank) + self.config.qk_rope_head_dim) * @sizeOf(f16);
                if (mla.mode == .full) kv_bytes += tok_b;
            },
            .kda => {
                const state_b = @as(u64, self.config.kda_num_heads) *
                    self.config.kda_head_dim * self.config.kda_head_dim * @sizeOf(f32);
                kv_bytes += 2 * state_b;
            },
            .mla_dsa => |mla| {
                const tok_b: u64 = (@as(u64, self.config.kv_lora_rank) + self.config.qk_rope_head_dim) * @sizeOf(f16);
                const vis_kv: u64 = if (mla.indexer_mode == .none) seq_len else @min(@as(u64, seq_len), self.config.index_topk);
                kv_bytes += vis_kv * tok_b + tok_b;
                if (mla.indexer_mode == .full) {
                    const cand_len: u64 = if (self.config.index_kpool > 1)
                        (@as(u64, seq_len) / self.config.index_kpool) + self.config.index_kpool
                    else
                        seq_len;
                    kv_bytes += cand_len * self.config.index_head_dim * @sizeOf(f16);
                }
            },
            .ds_v41_mla => |ds| {
                const tok_b: u64 = @as(u64, ds.kv_dim) * @sizeOf(f16);
                const win_vis: u64 = @min(@as(u64, seq_len), ds.window_size);
                kv_bytes += win_vis * tok_b + (if (ds.owns_kv) tok_b else 0);
                if (ds.compress_ratio > 0) {
                    const comp_vis: u64 = @min(@as(u64, seq_len) / ds.compress_ratio, self.config.index_topk);
                    kv_bytes += comp_vis * tok_b;
                }
            },
        }
    }
    const active_layers: u64 = @intCast(self.layers.len - dec_start);
    const active_top_k: u64 = if (self.config.isCausalEncDec()) self.config.layerTopK(dec_start) else self.config.num_experts_per_tok;
    const layer_bytes: u64 = if (self.config.axes.ffn_kind == .moe_swiglu)
        (self.total_layers_non_expert_bytes * active_layers / self.config.num_hidden_layers) +
            active_layers * active_top_k * self.single_expert_bytes
    else
        self.total_layers_static_bytes * active_layers / self.config.num_hidden_layers;
    const ls = self.config.axes.loop_schedule;
    const core_layers: u64 = if (ls.end_layer > ls.start_layer) (ls.end_layer - ls.start_layer) else self.config.num_hidden_layers;
    const extra_loop_bytes: u64 = if (loops > 1)
        (loops - 1) * (layer_bytes * core_layers / self.config.num_hidden_layers)
    else
        0;
    return layer_bytes + extra_loop_bytes + kv_bytes + self.global_head_bytes;
}

pub fn readLogitsF16(self: *const GraphModel) []const f16 {
    return self.logits_host[0..self.config.vocab_size];
}

pub fn readLastLogitsF16(self: *const GraphModel) []const f16 {
    const v: usize = self.config.vocab_size;
    return self.logits_host[self.last_logits_row * v .. (self.last_logits_row + 1) * v];
}

/// Base device `BufferBinding` backing `logits_host` (`[max_rows, vocab_size]f16`).
pub fn logitsBaseBinding(self: *const GraphModel) metal.BufferBinding {
    return self.logits_bind;
}

/// Device `BufferBinding` for the row returned by `readLastLogitsF16()` (`G21`).
pub fn lastLogitsBinding(self: *const GraphModel) metal.BufferBinding {
    const byte_off = @as(u64, self.last_logits_row) * @as(u64, self.config.vocab_size) * @sizeOf(f16);
    return .{
        .buffer = self.logits_bind.buffer,
        .offset = self.logits_bind.offset + byte_off,
    };
}

pub fn readTopHiddenF16(self: *const GraphModel, num_nodes: u32) []const f16 {
    return self.accepted_top_host[0 .. @as(usize, num_nodes) * self.config.hidden_size];
}

pub fn readAuxConcatF16(self: *const GraphModel, num_nodes: u32) []const f16 {
    return self.accepted_aux_host[0 .. @as(usize, num_nodes) * 3 * self.config.hidden_size];
}

pub fn sampleFromLastLogits(
    self: *const GraphModel,
    temperature: f32,
    rng: std.Random,
    p_res: []f32,
) accept_mod.VerifyError!u32 {
    try accept_mod.softmaxRow(f16, self.readLastLogitsF16(), temperature, p_res);
    return accept_mod.sampleCategorical(p_res[0..self.config.vocab_size], rng);
}

// -----------------------------------------------------------------------
// GPU Linear Encoding Helpers (Compatible with `DraftHead` / `Qwen3Model`)
// -----------------------------------------------------------------------

pub fn encodeLinearGemv(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    lin: qwen3.LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    barrier_before: bool,
) dequant.EncodeError!void {
    return self.encodeLinearGemvResidual(frame, lin, x, y, null, barrier_before);
}

pub fn encodeLinearGemvResidual(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    lin: qwen3.LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    residual: ?metal.BufferBinding,
    barrier_before: bool,
) dequant.EncodeError!void {
    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
    const eff_dt = lin.effectiveAmfDType();
    const eff_barrier = barrier_before or
        (self.act_quant_policy.resolveForTensor(eff_dt, lin.k) != .none);
    return self.dequant_pipes.encodeLinearUnified(frame, .{
        .amf_dtype = eff_dt,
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
    }, eff_barrier);
}

pub fn encodeLinearBatched(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    lin: qwen3.LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) dequant.EncodeError!void {
    return self.encodeLinearBatchedResidual(frame, lin, x, y, null, m, barrier_before);
}

pub fn encodeLinearBatchedResidual(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    lin: qwen3.LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    residual: ?metal.BufferBinding,
    m: u32,
    barrier_before: bool,
) dequant.EncodeError!void {
    if (m == 1) {
        return self.encodeLinearGemvResidual(frame, lin, x, y, residual, barrier_before);
    }
    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
    const eff_dt = lin.effectiveAmfDType();
    const eff_barrier = barrier_before or
        (self.act_quant_policy.resolveForTensor(eff_dt, lin.k) != .none) or
        (m >= 16 and self.qf_tile_buf != null);
    return self.dequant_pipes.encodeLinearUnified(frame, .{
        .amf_dtype = eff_dt,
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
    }, eff_barrier);
}

pub fn encodeLinearGemmWithTile(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    lin: qwen3.LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    m: u32,
    wide_tile: bool,
    barrier_before: bool,
) dequant.EncodeError!void {
    return self.encodeLinearGemmWithTileResidual(frame, lin, x, y, null, m, wide_tile, barrier_before);
}

pub fn encodeLinearGemmWithTileResidual(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    lin: qwen3.LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    residual: ?metal.BufferBinding,
    m: u32,
    wide_tile: bool,
    barrier_before: bool,
) dequant.EncodeError!void {
    if (m < 16) {
        return self.encodeLinearBatchedResidual(frame, lin, x, y, residual, m, barrier_before);
    }
    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
    const tile_b: ?metal.BufferBinding = if (self.qf_tile_buf) |tb| .{ .buffer = tb, .offset = 0 } else null;
    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
    const eff_dt = lin.effectiveAmfDType();
    const eff_barrier = barrier_before or
        (self.act_quant_policy.resolveForTensor(eff_dt, lin.k) != .none) or
        (tile_b != null);
    return self.dequant_pipes.encodeLinearUnified(frame, .{
        .amf_dtype = eff_dt,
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
    }, eff_barrier);
}

pub fn encodeLinearByModeResidual(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    lin: qwen3.LinearBinding,
    x: metal.BufferBinding,
    y: metal.BufferBinding,
    residual: ?metal.BufferBinding,
    m: u32,
    mode: qwen3.Qwen3Model.LinearDispatchMode,
    barrier_before: bool,
) dequant.EncodeError!void {
    return switch (mode) {
        .batched_gemv => self.encodeLinearBatchedResidual(frame, lin, x, y, residual, m, barrier_before),
        .gemm32 => self.encodeLinearGemmWithTileResidual(frame, lin, x, y, residual, m, false, barrier_before),
        .gemm_wide => self.encodeLinearGemmWithTileResidual(frame, lin, x, y, residual, m, true, barrier_before),
    };
}

pub fn qkvProjBinding(lin: qwen3.LinearBinding, y: metal.BufferBinding) dequant.QkvProjBinding {
    return .{
        .dtype = dequant.weightDTypeToAmf(lin.dtype),
        .weight = lin.weight,
        .scale_bias = lin.scale_bias,
        .y = y,
        .n = lin.n,
    };
}

pub fn encodeQkvProj(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    q_proj: qwen3.LinearBinding,
    k_proj: qwen3.LinearBinding,
    v_proj: qwen3.LinearBinding,
    x: metal.BufferBinding,
    q_out: metal.BufferBinding,
    k_out: metal.BufferBinding,
    v_out: metal.BufferBinding,
    m: u32,
    mode: qwen3.Qwen3Model.LinearDispatchMode,
    barrier_before: bool,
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
                }, barrier_before) catch |err| switch (err) {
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
            }, barrier_before) catch |err| switch (err) {
                error.HeterogeneousDType, error.UnsupportedDType => dequant.FusionPath.unfused_heterogeneous,
                else => |e| return e,
            };
            if (path == .fused) return;
        }
    }
    const seq_barrier = self.act_quant_policy.isEnabled() or (any_qf and m >= 16);
    try self.encodeLinearByModeResidual(frame, q_proj, x, q_out, null, m, mode, barrier_before);
    try self.encodeLinearByModeResidual(frame, k_proj, x, k_out, null, m, mode, seq_barrier);
    try self.encodeLinearByModeResidual(frame, v_proj, x, v_out, null, m, mode, seq_barrier);
}

pub const QuadLinearOut = struct {
    lin: qwen3.LinearBinding,
    y: metal.BufferBinding,
};

pub fn quadProjBinding(lin: qwen3.LinearBinding, y: metal.BufferBinding) dequant.QuadProjBinding {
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

/// Multi-pointer 2/3/4-way homogeneous projection dispatcher (`M9.15` `G31`, `G18`).
/// Routes `m == 1` -> `encodeFusedQuadGemv`, `2 <= m < g18_qkv_gemm_min_m` ->
/// `encodeFusedQuadGemvBatch`, and `m >= g18_qkv_gemm_min_m` (when `!use_nax_wide`)
/// -> `encodeFusedQuadGemm`, falling back cleanly to individual
/// `encodeLinearByModeResidual` dispatches when guards are not met.
pub fn encodeQuadProj(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    p0: QuadLinearOut,
    p1: QuadLinearOut,
    p2: ?QuadLinearOut,
    p3: ?QuadLinearOut,
    x: metal.BufferBinding,
    m: u32,
    mode: qwen3.Qwen3Model.LinearDispatchMode,
    barrier_before: bool,
) dequant.EncodeError!void {
    const b0 = quadProjBinding(p0.lin, p0.y);
    const b1 = quadProjBinding(p1.lin, p1.y);
    const b2: ?dequant.QuadProjBinding = if (p2) |s2| quadProjBinding(s2.lin, s2.y) else null;
    const b3: ?dequant.QuadProjBinding = if (p3) |s3| quadProjBinding(s3.lin, s3.y) else null;

    const k = p0.lin.k;
    const s0 = dequant.QuadProjSpec.fromBinding(b0, k);
    const s1 = dequant.QuadProjSpec.fromBinding(b1, k);
    const s2: ?dequant.QuadProjSpec = if (b2) |bb2| dequant.QuadProjSpec.fromBinding(bb2, k) else null;
    const s3: ?dequant.QuadProjSpec = if (b3) |bb3| dequant.QuadProjSpec.fromBinding(bb3, k) else null;

    const use_nax_wide = mode == .gemm_wide and m >= 64 and self.dequant_pipes.activeBackend().isNax();
    const x_align_mask: u64 = if ((k & 3) == 0) 7 else 1;
    const x_aligned = (x.offset & x_align_mask) == 0;
    const can_fuse = self.enable_g18_fusion and
        !self.act_quant_policy.isEnabled() and
        x_aligned and
        dequant.canFuseQuad(s0, s1, s2, s3);

    if (can_fuse) {
        if (m == 1) {
            const path = self.dequant_pipes.encodeFusedQuadGemv(frame, .{
                .x = x,
                .p0 = b0,
                .p1 = b1,
                .p2 = b2,
                .p3 = b3,
                .k = k,
                .allow_unfused_fallback = false,
            }, barrier_before) catch |err| switch (err) {
                error.HeterogeneousDType, error.UnsupportedDType => dequant.FusionPath.unfused_heterogeneous,
                else => |e| return e,
            };
            if (path == .fused) return;
        } else if (mode == .batched_gemv or m < self.g18_qkv_gemm_min_m) {
            const path = self.dequant_pipes.encodeFusedQuadGemvBatch(frame, .{
                .x = x,
                .p0 = b0,
                .p1 = b1,
                .p2 = b2,
                .p3 = b3,
                .m = m,
                .k = k,
                .allow_unfused_fallback = false,
            }, barrier_before) catch |err| switch (err) {
                error.HeterogeneousDType, error.UnsupportedDType => dequant.FusionPath.unfused_heterogeneous,
                else => |e| return e,
            };
            if (path == .fused) return;
        } else if (!use_nax_wide) {
            const path = self.dequant_pipes.encodeFusedQuadGemm(frame, .{
                .x = x,
                .p0 = b0,
                .p1 = b1,
                .p2 = b2,
                .p3 = b3,
                .m = m,
                .k = k,
                .allow_unfused_fallback = false,
            }, barrier_before) catch |err| switch (err) {
                error.HeterogeneousDType, error.UnsupportedDType => dequant.FusionPath.unfused_heterogeneous,
                else => |e| return e,
            };
            if (path == .fused) return;
        }
    }

    var any_qf = dequant.usesQuantFormats(b0.dtype, b0.group_size) or
        dequant.usesQuantFormats(b1.dtype, b1.group_size);
    if (b2) |bb2| any_qf = any_qf or dequant.usesQuantFormats(bb2.dtype, bb2.group_size);
    if (b3) |bb3| any_qf = any_qf or dequant.usesQuantFormats(bb3.dtype, bb3.group_size);
    const seq_barrier = self.act_quant_policy.isEnabled() or (any_qf and m >= 16);

    try self.encodeLinearByModeResidual(frame, p0.lin, x, p0.y, null, m, mode, barrier_before);
    try self.encodeLinearByModeResidual(frame, p1.lin, x, p1.y, null, m, mode, seq_barrier);
    if (p2) |l2| try self.encodeLinearByModeResidual(frame, l2.lin, x, l2.y, null, m, mode, seq_barrier);
    if (p3) |l3| try self.encodeLinearByModeResidual(frame, l3.lin, x, l3.y, null, m, mode, seq_barrier);
}

pub fn encodeDenseGateUpAct(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    gate_proj: qwen3.LinearBinding,
    up_proj: qwen3.LinearBinding,
    x_norm: metal.BufferBinding,
    gate_out: metal.BufferBinding,
    up_out: metal.BufferBinding,
    act_out: metal.BufferBinding,
    m: u32,
    mode: qwen3.Qwen3Model.LinearDispatchMode,
    swiglu_limit: f32,
    barrier_before: bool,
) GraphStepError!void {
    const g_amf = gate_proj.effectiveAmfDType();
    const u_amf = up_proj.effectiveAmfDType();
    const any_qf = dequant.usesQuantFormats(g_amf, gate_proj.group_size) or
        dequant.usesQuantFormats(u_amf, up_proj.group_size);
    const allow_fused_m = (mode != .batched_gemv and m >= self.g18_swiglu_gemm_min_m);
    if (swiglu_limit == 0.0 and self.enable_g18_fusion and !self.act_quant_policy.isEnabled() and !any_qf and allow_fused_m and dequant.canFuseGateUp(g_amf, u_amf)) {
        var used_fused = true;
        self.dequant_pipes.encodeDenseGateUpSwiglu(frame, .{
            .x = x_norm,
            .gate_dtype = g_amf,
            .w_gate = gate_proj.weight,
            .sb_gate = gate_proj.scale_bias,
            .up_dtype = u_amf,
            .w_up = up_proj.weight,
            .sb_up = up_proj.scale_bias,
            .y = act_out,
            .m = m,
            .n = gate_proj.n,
            .k = gate_proj.k,
        }, barrier_before) catch |err| switch (err) {
            error.HeterogeneousDType, error.UnsupportedDType => {
                used_fused = false;
            },
            else => |e| return e,
        };
        if (used_fused) return;
    }
    const seq_barrier = self.act_quant_policy.isEnabled() or (any_qf and m >= 16);
    try self.encodeLinearByModeResidual(frame, gate_proj, x_norm, gate_out, null, m, mode, barrier_before);
    try self.encodeLinearByModeResidual(frame, up_proj, x_norm, up_out, null, m, mode, seq_barrier);
    try self.moe_pipes.encodeSiluMul(frame, .{
        .gate = gate_out,
        .up = up_out,
        .out = act_out,
        .count = m * self.config.intermediate_size,
        .swiglu_limit = swiglu_limit,
    }, true);
}

pub fn encodeResidualThenRmsNorm(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    x: metal.BufferBinding,
    delta: metal.BufferBinding,
    norm: qwen3.NormBinding,
    x_norm: metal.BufferBinding,
    m: u32,
    barrier_before: bool,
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
            .unit_offset = self.config.rmsnorm_unit_offset,
        }, barrier_before);
        return;
    }
    try self.moe_pipes.encodeResidualAdd(frame, .{
        .x = x,
        .delta = delta,
        .count = m * self.config.hidden_size,
    }, barrier_before);
    try self.attn_pipes.encodeRmsNorm(frame, .{
        .x = x,
        .w = norm.binding,
        .y = x_norm,
        .num_rows = m,
        .hidden_dim = self.config.hidden_size,
        .eps = self.config.rms_norm_eps,
        .w_dtype = norm.dtype,
        .unit_offset = self.config.rmsnorm_unit_offset,
    }, true);
}

pub fn prefillToken(self: *GraphModel, token_id: u32, pos: u32) GraphStepError!void {
    const single = [_]u32{token_id};
    _ = try self.prefillChunk(&single, pos, false);
}

/// Single-step decode at `pos` with full `LoopSchedule` (`R = effective_max_loops`),
/// enforcing all four `ADR-0019` loop isolations and committing KV/GDN state once at `r = R - 1`.
pub fn stepDecode(self: *GraphModel, token_id: u32, pos: u32) GraphStepError!u32 {
    if (pos >= self.max_seq_len) return error.SequenceFull;
    if (token_id >= self.config.vocab_size) return error.TokenOutOfRange;

    try self.retireBeforeCommitRange(pos, 1);
    const tok = [_]u32{token_id};
    const p = [_]u32{pos};
    const mask = [_]u64{1};
    const use_custom_p3d = (self.mrope_next_pos > 0 and self.mrope_next_pos != pos);
    const custom_p3d = [_]hybrid.Pos3D{hybrid.Pos3D.text(if (use_custom_p3d) self.mrope_next_pos else pos)};
    const vr = try self.runForwardInternal(
        &tok,
        &p,
        &mask,
        pos,
        self.effective_max_loops,
        true,
        0,
        null,
        true, // commit state on final pass `r == R - 1`
        if (use_custom_p3d) &custom_p3d else null,
        null,
    );
    self.token_history[pos] = token_id;
    if (self.enable_feature_taps) {
        const acc = [_]u16{0};
        try self.commitFeatureTaps(&acc);
    }
    self.seq_len = pos + 1;
    self.mrope_next_pos = if (use_custom_p3d) (custom_p3d[0].t + 1) else self.seq_len;
    try self.retireExcessCompletedChunks();
    return vr.argmax_tokens[0];
}

/// Builds an offline `ImatrixCollector` sized to this `GraphModel`'s exact per-layer
/// attention, FFN, shared-expert, and MoE dimensions (`W35`, ADR-0035 Stage `3A-0`).
/// Allocated strictly in normal heap RAM (never wired).
pub fn initImatrixCollector(
    self: *const GraphModel,
    allocator: std.mem.Allocator,
) imatrix_mod.Error!imatrix_mod.ImatrixCollector {
    return initImatrixCollectorWithOptions(self, allocator, true, 4.0);
}

pub fn initImatrixCollectorWithOptions(
    self: *const GraphModel,
    allocator: std.mem.Allocator,
    collect_per_expert_ffn_in: bool,
    expert_shrinkage_prior: f64,
) imatrix_mod.Error!imatrix_mod.ImatrixCollector {
    if (self.m82 != null or self.layers.len == 0) return error.InvalidConfig;
    const specs = try allocator.alloc(imatrix_mod.LayerSpec, self.layers.len);
    defer allocator.free(specs);

    for (self.layers, 0..) |layer, l| {
        const attn_kind: imatrix_mod.AttnKind = switch (layer.attn) {
            .gqa => .gqa,
            .swa => .swa,
            .qsa => .qsa,
            .gdn => .gdn,
            .kda => .kda,
            .mla_csa2, .mla_dsa, .ds_v41_mla => .mla_other,
        };
        const attn_o_in_dim: u32 = switch (layer.attn) {
            .gqa => |gqa| gqa.o_proj.k,
            .swa => |swa| swa.o_proj.k,
            .qsa => |qsa| qsa.o_proj.k,
            .gdn => |gdn| gdn.o_proj.k,
            .kda => |kda| kda.o_proj.k,
            .mla_csa2 => |mla| mla.o_proj.k,
            .mla_dsa => |mla| mla.o_proj.k,
            .ds_v41_mla => 0,
        };
        const has_q_gate_proj: bool = switch (layer.attn) {
            .gqa => |gqa| gqa.q_gate_proj != null,
            .qsa => |qsa| qsa.q_gate_proj != null,
            else => false,
        };
        const is_moe = (self.config.layerFfnKind(l) == .moe_swiglu);
        const shared_i: u32 = if (is_moe and layer.shared_expert != null)
            (if (self.config.shared_expert_intermediate_size > 0) self.config.shared_expert_intermediate_size else self.config.moe_intermediate_size)
        else
            0;
        specs[l] = .{
            .attn_kind = attn_kind,
            .attn_o_in_dim = attn_o_in_dim,
            .has_q_gate_proj = has_q_gate_proj,
            .has_gdn_ab_proj = (layer.attn == .gdn),
            .is_moe = is_moe,
            .num_experts = if (is_moe) self.config.num_experts else 0,
            .moe_intermediate_size = if (is_moe) self.config.moe_intermediate_size else 0,
            .dense_intermediate_size = if (!is_moe) self.config.intermediate_size else 0,
            .shared_intermediate_size = shared_i,
        };
    }

    return imatrix_mod.ImatrixCollector.init(allocator, .{
        .hidden_size = self.config.hidden_size,
        .layers = specs,
        .collect_per_expert_ffn_in = collect_per_expert_ffn_in,
        .expert_shrinkage_prior = expert_shrinkage_prior,
    });
}

/// Runs one calibration prompt through `execLayerEx` in causal chunks of
/// `m <= min(chunk_tokens, max_tree_nodes, 64)` with `commit_state_on_final = true`
/// and `compute_logits = true` so every token's attention, FFN/MoE, shared-expert,
/// and `lm_head` input norms are accumulated into `self.imatrix_collector` (`W35`).
pub fn collectImatrixPrompt(
    self: *GraphModel,
    prompt_tokens: []const u32,
    chunk_tokens: u32,
) GraphStepError!void {
    const ic = self.imatrix_collector orelse return error.InvalidArgument;
    if (self.m82 != null or self.layers.len == 0) return error.InvalidArgument;
    if (prompt_tokens.len == 0) return;
    if (prompt_tokens.len > self.max_seq_len) return error.SequenceFull;
    for (prompt_tokens) |tid| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
    }

    self.resetKvCache();
    const req_chunk: u32 = if (chunk_tokens == 0) self.max_tree_nodes else chunk_tokens;
    const eff_chunk: u32 = @max(@as(u32, 1), @min(req_chunk, @min(self.max_tree_nodes, @as(u32, hybrid.MAX_TREE_NODES))));

    var positions: [hybrid.MAX_TREE_NODES]u32 = undefined;
    var masks: [hybrid.MAX_TREE_NODES]u64 = undefined;

    var pos: u32 = 0;
    while (pos < prompt_tokens.len) {
        const take: u32 = @intCast(@min(@as(usize, eff_chunk), prompt_tokens.len - pos));
        for (0..take) |i| {
            positions[i] = pos + @as(u32, @intCast(i));
            masks[i] = if (i + 1 >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(i + 1)) - 1;
        }
        try self.retireBeforeCommitRange(pos, take);
        _ = try self.runForwardInternal(
            prompt_tokens[pos .. pos + take],
            positions[0..take],
            masks[0..take],
            pos,
            self.effective_max_loops,
            true,
            0,
            null,
            true,
            null,
            null,
        );
        for (0..take) |i| {
            self.token_history[pos + @as(u32, @intCast(i))] = prompt_tokens[pos + i];
        }
        pos += take;
        self.seq_len = pos;
        self.mrope_next_pos = pos;
        try self.retireExcessCompletedChunks();
    }

    ic.notePrompt(prompt_tokens.len);
}

/// Single-token verify-and-commit fast path (`P5.4`):
/// evaluates `token_id` at `pos` with `commit_state_on_final = true` so KV tiles,
/// GDN state (in-place when `m == 1`), Qwen4 PLE conv state, and DFlare context
/// taps commit inside one forward pass with zero separate `commitTreeKv` frame,
/// then runs all post-accept host state updates identically to `commitTreeKv(&.{0})`.
pub fn verifySingleAndCommit(
    self: *GraphModel,
    token_id: u32,
    pos: u32,
) GraphStepError!qwen3.VerifyTreeResult {
    if (pos >= self.max_seq_len) return error.SequenceFull;
    if (token_id >= self.config.vocab_size) return error.TokenOutOfRange;

    try self.retireBeforeCommitRange(pos, 1);
    const tok = [_]u32{token_id};
    const p = [_]u32{pos};
    const mask = [_]u64{1};
    const vr = try self.runForwardInternal(
        &tok,
        &p,
        &mask,
        pos,
        self.effective_max_loops,
        true,
        0,
        null,
        true, // commit_state_on_final = true: KV + GDN in-place in one pass
        null,
        null,
    );
    self.token_history[pos] = token_id;
    if (self.enable_feature_taps) {
        const acc = [_]u16{0};
        try self.commitFeatureTaps(&acc);
    }
    self.seq_len = pos + 1;
    self.mrope_next_pos = @max(self.mrope_next_pos, pos + 1);
    self.last_verified_nodes = 0;
    if (self.last_dsa_valid) {
        self.last_dsa_selected_row = 0;
    }
    try self.retireExcessCompletedChunks();
    return vr;
}

/// Evaluates an `M = 1..64` speculative candidate tree under full `Core x R`
/// without mutating committed KV tiles or committed `GDN` state `S_t`.
/// Intermediate loop steps `r < R - 1` skip full-vocabulary `lm_head`.
pub fn verifyTree(
    self: *GraphModel,
    token_ids: []const u32,
    positions: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
) GraphStepError!qwen3.VerifyTreeResult {
    return self.verifyTreeWithLoops(token_ids, positions, ancestor_masks, base_pos, self.effective_max_loops);
}

pub fn verifyTreeWithLoops(
    self: *GraphModel,
    token_ids: []const u32,
    positions: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
    num_loops: u32,
) GraphStepError!qwen3.VerifyTreeResult {
    if (self.max_tree_nodes <= 1) return error.TreeNotEnabled;
    if (token_ids.len == 0 or token_ids.len > self.max_tree_nodes) return error.TreeTooLarge;
    if (positions.len != token_ids.len or ancestor_masks.len != token_ids.len) return error.InvalidBatchSize;
    for (token_ids, positions) |tid, pos| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
        if (pos >= self.max_seq_len) return error.SequenceFull;
    }
    const vr = try self.runForwardInternal(
        token_ids,
        positions,
        ancestor_masks,
        base_pos,
        num_loops,
        true,
        0,
        null,
        false, // NEVER mutate committed KV / GDN state during tree verification
        null,
        null,
    );
    self.last_verified_nodes = @intCast(token_ids.len);
    for (token_ids, 0..) |tid, i| {
        self.last_verified_tokens[i] = tid;
        self.last_verified_masks[i] = ancestor_masks[i];
    }
    return vr;
}

/// Commits the accepted path `accepted_nodes[0..k]` from the most recent
/// `verifyTree` pass into committed `KvTile`s, `HybridKvRing` + `block_keys`,
/// `GDN` committed `S_t` + `conv_state`, feature taps, and PLE `token_history`.
pub fn commitTree(self: *GraphModel, base_pos: u32, accepted_nodes: []const u16) GraphStepError!void {
    return self.commitTreeKv(base_pos, accepted_nodes);
}

pub fn commitTreeKv(self: *GraphModel, base_pos: u32, accepted_nodes: []const u16) GraphStepError!void {
    if (accepted_nodes.len == 0) return;
    if (accepted_nodes.len > self.max_tree_nodes) return error.TreeTooLarge;
    if (@as(u64, base_pos) + accepted_nodes.len > self.max_seq_len) return error.SequenceFull;
    for (accepted_nodes) |nid| {
        if (nid >= self.max_tree_nodes or nid >= self.last_verified_nodes) {
            return error.NodeOutOfRange;
        }
    }
    if (self.m82) |rt| {
        self.recordSerialPrefixCommitRange(base_pos, @intCast(accepted_nodes.len));
        try rt.commitTreeKv(self, base_pos, accepted_nodes);
        for (accepted_nodes, 0..) |nid, i| {
            self.token_history[base_pos + @as(u32, @intCast(i))] = self.last_verified_tokens[nid];
        }
        self.seq_len = base_pos + @as(u32, @intCast(accepted_nodes.len));
        self.mrope_next_pos = self.seq_len;
        self.last_verified_nodes = 0;
        return;
    }
    try self.retireBeforeCommitRange(base_pos, @intCast(accepted_nodes.len));

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();
    var had_dispatch = false;

    const commit_layer_start: usize = if (self.config.isCausalEncDec()) self.config.num_encoder_layers else 0;
    const mla_k: u32 = @intCast(accepted_nodes.len);
    const mla_new_kv_len: u32 = base_pos + mla_k;
    for (self.layers[commit_layer_start..]) |*layer| {
        switch (layer.attn) {
            .gdn => |g| {
                const ga = &(self.gdn_arena.?);
                try self.hybrid_pipes.encodeCommitTreeState(&frame, .{
                    .k_tree = .{ .buffer = self.scratch_buf, .offset = g.tree_k_off },
                    .v_tree = .{ .buffer = self.scratch_buf, .offset = g.tree_v_off },
                    .g_tree = .{ .buffer = self.scratch_buf, .offset = g.tree_g_off },
                    .beta_tree = .{ .buffer = self.scratch_buf, .offset = g.tree_beta_off },
                    .accepted_nodes = .{ .inline_u16 = accepted_nodes },
                    .accepted_count = @intCast(accepted_nodes.len),
                    .state_in = try ga.committedBinding(self.scratch_buf, g.gdn_idx),
                    .state_out = try ga.committedBinding(self.scratch_buf, g.gdn_idx),
                    .num_k_heads = self.config.linear_num_key_heads,
                    .num_v_heads = self.config.linear_num_value_heads,
                    .head_k_dim = self.config.linear_key_head_dim,
                    .head_v_dim = self.config.linear_value_head_dim,
                }, had_dispatch);
                had_dispatch = true;
                if (g.conv1d_w != null and g.conv_k > 1) {
                    try self.hybrid_pipes.encodeGdnConv1dCommit(&frame, .{
                        .q_raw = .{ .buffer = self.scratch_buf, .offset = g.tree_q_raw_off },
                        .k_raw = .{ .buffer = self.scratch_buf, .offset = g.tree_k_raw_off },
                        .v_raw = .{ .buffer = self.scratch_buf, .offset = g.tree_v_raw_off },
                        .conv_state_in = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                        .conv_state_out = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                        .accepted_nodes = accepted_nodes,
                        .gdn_qk = self.config.gdnQkDim(),
                        .gdn_v = self.config.gdnVDim(),
                        .conv_k = g.conv_k,
                    }, true);
                }
            },
            .qsa => |*qsa| {
                try self.encodeQsaCommitAccepted(&frame, qsa, base_pos, accepted_nodes, had_dispatch);
                had_dispatch = true;
            },
            .gqa => |gqa| {
                try self.encodeGqaCommitAccepted(&frame, gqa, base_pos, accepted_nodes, had_dispatch);
                had_dispatch = true;
            },
            .swa => |*swa| {
                try self.encodeSwaCommitAccepted(&frame, swa, base_pos, accepted_nodes, had_dispatch);
                had_dispatch = true;
            },
            .mla_csa2 => |mla| {
                if (mla.mode == .full) {
                    // Gather accepted rows from this layer's uncommitted `tree_latent_off` / `tree_rope_off`
                    // into contiguous per-layer commit slice, then write FP4 KV + update CSA2 summaries.
                    // Flush any prior dispatches before host gather if another Full layer already used commit scratch.
                    if (had_dispatch) {
                        const sig_prev = try frame.commit();
                        try self.compute.wait(sig_prev, self.timeout_ms);
                        frame = try self.compute.beginFrame(self.timeout_ms);
                        had_dispatch = false;
                    }
                    const kv_rank: usize = self.config.kv_lora_rank;
                    const d_rope: usize = self.config.qk_rope_head_dim;
                    const scratch_raw = self.scratch_arena.bytes();
                    const src_lat: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, scratch_raw[@intCast(mla.tree_latent_off)..][0 .. @as(usize, self.max_tree_nodes) * kv_rank * 2]));
                    for (accepted_nodes, 0..) |nid, idx| {
                        @memcpy(
                            self.mla_commit_latent_host[idx * kv_rank ..][0..kv_rank],
                            src_lat[@as(usize, nid) * kv_rank ..][0..kv_rank],
                        );
                    }
                    if (d_rope > 0) {
                        const src_rope: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, scratch_raw[@intCast(mla.tree_rope_off)..][0 .. @as(usize, self.max_tree_nodes) * d_rope * 2]));
                        for (accepted_nodes, 0..) |nid, idx| {
                            @memcpy(
                                self.mla_commit_rope_host[idx * d_rope ..][0..d_rope],
                                src_rope[@as(usize, nid) * d_rope ..][0..d_rope],
                            );
                        }
                    }
                    const kv_arena = &(self.mla_kv_arena.?);
                    const sum_arena = &(self.csa2_summary_arena.?);
                    try self.hybrid_pipes.encodeMlaFp4KvWrite(&frame, .{
                        .latent_in = self.mla_commit_latent_bind,
                        .rope_in = if (d_rope > 0) self.mla_commit_rope_bind else null,
                        .kv_arena = kv_arena,
                        .kv_metal_buf = self.mla_kv_buf,
                        .kv_slot = mla.shared_kv_owner,
                        .swa_ring = if (self.mla_swa_arena) |*sa| sa else null,
                        .swa_metal_buf = if (self.mla_swa_arena != null) self.mla_kv_buf else null,
                        .num_tokens = mla_k,
                        .start_pos = base_pos,
                        .is_encoder_projection = false,
                    }, had_dispatch);
                    const coarse_span = sum_arena.spec.block_tokens * sum_arena.spec.coarse_group_blocks;
                    try self.hybrid_pipes.encodeCsa2UpdateSummaries(&frame, .{
                        .kv_arena = kv_arena,
                        .kv_metal_buf = self.mla_kv_buf,
                        .summary_arena = sum_arena,
                        .summary_metal_buf = self.mla_kv_buf,
                        .kv_slot = mla.shared_kv_owner,
                        .kv_len = mla_new_kv_len,
                        .start_coarse_block = base_pos / coarse_span,
                    }, true);
                    self.m7_stats.csa2_kv_writes += 1;
                    self.m7_stats.csa2_summary_updates += 1;
                    had_dispatch = true;
                }
            },
            .kda => |kda| {
                const ka = &(self.kda_arena.?);
                try self.hybrid_pipes.encodeKdaCommitTree(&frame, .{
                    .k_tree = .{ .buffer = self.scratch_buf, .offset = kda.tree_k_off },
                    .v_tree = .{ .buffer = self.scratch_buf, .offset = kda.tree_v_off },
                    .g_tree = .{ .buffer = self.scratch_buf, .offset = kda.tree_g_off },
                    .beta_tree = .{ .buffer = self.scratch_buf, .offset = kda.tree_beta_off },
                    .accepted_nodes = accepted_nodes,
                    .state_in = try ka.committedBinding(self.scratch_buf, kda.kda_idx),
                    .state_out = try ka.committedBinding(self.scratch_buf, kda.kda_idx),
                    .num_heads = self.config.kda_num_heads,
                    .head_k_dim = self.config.kda_head_dim,
                    .head_v_dim = self.config.kda_head_dim,
                    .l2_eps = 1e-6,
                    .apply_l2_norm = true,
                    .beta_apply_sigmoid = false,
                }, had_dispatch);
                had_dispatch = true;
                if (kda.q_conv_w != null and kda.conv_k > 1) {
                    const qkv_d = self.config.kdaQkvDim();
                    try self.hybrid_pipes.encodeGdnConv1dCommit(&frame, .{
                        .q_raw = .{ .buffer = self.scratch_buf, .offset = kda.tree_q_raw_off },
                        .k_raw = .{ .buffer = self.scratch_buf, .offset = kda.tree_k_raw_off },
                        .v_raw = .{ .buffer = self.scratch_buf, .offset = kda.tree_v_raw_off },
                        .conv_state_in = .{ .buffer = self.scratch_buf, .offset = kda.conv_state_off },
                        .conv_state_out = .{ .buffer = self.scratch_buf, .offset = kda.conv_state_off },
                        .accepted_nodes = accepted_nodes,
                        .gdn_qk = qkv_d,
                        .gdn_v = qkv_d,
                        .conv_k = kda.conv_k,
                    }, true);
                }
            },
            .mla_dsa => |mla| {
                const kv_arena = &(self.g27_mla_kv_arena.?);
                const d_rope = self.config.qk_rope_head_dim;
                try self.hybrid_pipes.encodeG27MlaKvWrite(&frame, .{
                    .latent_in = .{ .buffer = self.scratch_buf, .offset = mla.tree_latent_off },
                    .rope_in = if (d_rope > 0) .{ .buffer = self.scratch_buf, .offset = mla.tree_rope_off } else null,
                    .kv_cache = try kv_arena.layerBinding(self.scratch_buf, mla.mla_idx),
                    .num_tokens = mla_k,
                    .kv_lora_rank = self.config.kv_lora_rank,
                    .qk_rope_head_dim = d_rope,
                    .start_pos = base_pos,
                    .accepted_nodes = accepted_nodes,
                }, had_dispatch);
                had_dispatch = true;
                if (mla.indexer_mode == .full) {
                    const idx_kv = &(self.g27_dsa_idx_kv_arena.?);
                    const kpool = self.config.index_kpool;
                    try self.hybrid_pipes.encodeG27DsaIdxKvWrite(&frame, .{
                        .k_in = .{ .buffer = self.scratch_buf, .offset = mla.tree_idx_k_off },
                        .gate_in = if (kpool > 1) .{ .buffer = self.scratch_buf, .offset = mla.tree_idx_gate_off } else null,
                        .k_cache = try idx_kv.kBinding(self.scratch_buf, mla.full_idx_slot),
                        .gate_cache = if (kpool > 1) try idx_kv.gateBinding(self.scratch_buf, mla.full_idx_slot) else null,
                        .num_tokens = mla_k,
                        .index_head_dim = self.config.index_head_dim,
                        .start_pos = base_pos,
                        .accepted_nodes = accepted_nodes,
                    }, true);
                    if (kpool > 1) {
                        const start_pool = base_pos / kpool;
                        const end_pool = mla_new_kv_len / kpool;
                        if (end_pool > start_pool) {
                            try self.hybrid_pipes.encodeG27DsaKpoolBuild(&frame, .{
                                .k_cache = try idx_kv.kBinding(self.scratch_buf, mla.full_idx_slot),
                                .gate_cache = try idx_kv.gateBinding(self.scratch_buf, mla.full_idx_slot),
                                .kpool_ape = mla.idx_kpool_ape.?,
                                .pool_k_cache = try idx_kv.poolBinding(self.scratch_buf, mla.full_idx_slot),
                                .start_pool = start_pool,
                                .end_pool = end_pool,
                                .index_head_dim = self.config.index_head_dim,
                                .kpool = kpool,
                                .ape_dtype = mla.idx_kpool_ape_dtype,
                            }, true);
                        }
                    }
                }
            },
            .ds_v41_mla => |*ds| {
                if (ds.owns_kv) {
                    try self.commitDsV41AttnAccepted(&frame, ds, base_pos, accepted_nodes, had_dispatch);
                    had_dispatch = true;
                }
            },
        }
        if (layer.qwen4_ple) |ple_w| {
            if (ple_w.state_len > 0) {
                try self.hybrid_pipes.encodeQwen4PleConvCommit(&frame, .{
                    .gv_normed = .{ .buffer = self.scratch_buf, .offset = ple_w.tree_gv_norm_off },
                    .conv_state = .{ .buffer = self.scratch_buf, .offset = ple_w.conv_state_off },
                    .accepted_nodes = accepted_nodes,
                    .channels = 4 * self.config.hidden_size,
                    .state_len = ple_w.state_len,
                }, had_dispatch);
                had_dispatch = true;
            }
        }
    }

    if (self.enable_feature_taps) {
        try self.encodeCommitFeatureTaps(&frame, accepted_nodes, had_dispatch);
        had_dispatch = true;
    }
    if (self.hasDFlareCtxHistory()) {
        try self.hybrid_pipes.encodeG26CaptureTapRing(&frame, .{
            .src = .{ .buffer = self.scratch_buf, .offset = self.dflare_taps_gpu_off },
            .ring = .{ .buffer = self.scratch_buf, .offset = self.dflare_ctx_hist_off },
            .num_rows = @intCast(accepted_nodes.len),
            .hidden_size = self.config.hidden_size,
            .base_pos = base_pos,
            .ring_cap = self.dflare_ctx_hist_cap,
            .num_taps = @intCast(self.dflare_tap_count),
            .tap_idx = 0,
            .src_stride_rows = self.max_tree_nodes,
            .accepted_nodes = accepted_nodes,
        }, had_dispatch);
        had_dispatch = true;
    }

    if (had_dispatch) {
        const sig = try frame.commit();
        try self.compute.wait(sig, self.timeout_ms);
    } else {
        frame.abort();
    }

    if (self.hasDFlareCtxHistory()) {
        self.dflare_ctx_hist_len = base_pos + @as(u32, @intCast(accepted_nodes.len));
        const last_acc = accepted_nodes[accepted_nodes.len - 1];
        if (last_acc < self.max_tree_nodes) {
            self.syncDFlareTapsFromTreeNode(last_acc);
        }
    } else if (self.dflare_tap_count > 0 and self.dflare_taps_gpu_off > 0) {
        const last_acc = accepted_nodes[accepted_nodes.len - 1];
        if (last_acc < self.max_tree_nodes) {
            self.syncDFlareTapsFromTreeNode(last_acc);
        }
    }

    // Update DSpark `last_decoder_hidden` to the last accepted node's top hidden state.
    if (self.ced_last_decoder_hidden_host.len == self.config.hidden_size and
        self.ced_tree_top_hidden_host.len >= @as(usize, self.max_tree_nodes) * self.config.hidden_size)
    {
        const last_acc = accepted_nodes[accepted_nodes.len - 1];
        if (last_acc < self.last_verified_nodes) {
            const h: usize = self.config.hidden_size;
            const src = self.ced_tree_top_hidden_host[@as(usize, last_acc) * h ..][0..h];
            for (0..h) |d| self.ced_last_decoder_hidden_host[d] = @floatCast(src[d]);
        }
    }

    // Advance committed token history for PLE N-gram hashes.
    for (accepted_nodes, 0..) |nid, i| {
        if (nid < self.last_verified_nodes) {
            self.token_history[base_pos + @as(u32, @intCast(i))] = self.last_verified_tokens[nid];
        }
    }
    self.seq_len = base_pos + @as(u32, @intCast(accepted_nodes.len));
    self.mrope_next_pos = self.seq_len;
    self.last_verified_nodes = 0;
    if (self.last_dsa_valid and accepted_nodes.len > 0) {
        const last_acc: u32 = accepted_nodes[accepted_nodes.len - 1];
        const max_row: u32 = if (self.last_dsa_num_rows > 0) self.last_dsa_num_rows - 1 else 0;
        self.last_dsa_selected_row = @min(last_acc, max_row);
    }
    try self.retireExcessCompletedChunks();
}

/// `D12` `SelfSpecRecurrent` shallow drafting primitive (`0` extra draft-model RAM):
/// evaluates `token_ids[0..m]` with `loops = 1` (`r = 0` only, without mutating
/// committed KV/GDN state) and fills `out_candidates[0 .. m * eff_k]` via a single
/// GPU softmax top-K dispatch.
pub fn draftShallowBatch(
    self: *GraphModel,
    token_ids: []const u32,
    positions: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
    top_k: u32,
    out_candidates: []moe.TopKCandidate,
) GraphStepError!u32 {
    if (token_ids.len == 0 or token_ids.len > self.max_tree_nodes) return error.TreeTooLarge;
    if (positions.len != token_ids.len or ancestor_masks.len != token_ids.len) return error.InvalidBatchSize;
    if (top_k == 0 or top_k > moe.MAX_TOP_K) return error.InvalidBatchSize;
    const eff_k = @min(top_k, self.config.vocab_size);
    if (out_candidates.len < token_ids.len * eff_k) return error.InvalidBatchSize;
    for (token_ids, positions) |tid, pos| {
        if (tid >= self.config.vocab_size) return error.TokenOutOfRange;
        if (pos >= self.max_seq_len) return error.SequenceFull;
    }

    _ = try self.runForwardInternal(
        token_ids,
        positions,
        ancestor_masks,
        base_pos,
        1, // shallow r = 1 / r = 0 pass (0 extra draft-model RAM)
        true,
        eff_k,
        out_candidates[0 .. token_ids.len * eff_k],
        false, // NEVER mutate committed state while drafting
        null,
        null,
    );
    return eff_k;
}

pub fn runForwardInternal(
    self: *GraphModel,
    token_ids: []const u32,
    positions: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
    num_loops: u32,
    compute_logits: bool,
    topk_k: u32,
    topk_out: ?[]moe.TopKCandidate,
    commit_state_on_final: bool,
    custom_pos3d: ?[]const hybrid.Pos3D,
    vis_override: ?VisualEmbedOverride,
) GraphStepError!qwen3.VerifyTreeResult {
    return self.runForwardInternalEx(
        token_ids,
        positions,
        ancestor_masks,
        base_pos,
        num_loops,
        compute_logits,
        topk_k,
        topk_out,
        commit_state_on_final,
        custom_pos3d,
        vis_override,
        .auto,
        null,
    );
}

pub fn runForwardInternalEx(
    self: *GraphModel,
    token_ids: []const u32,
    positions: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
    num_loops: u32,
    compute_logits: bool,
    topk_k: u32,
    topk_out: ?[]moe.TopKCandidate,
    commit_state_on_final: bool,
    custom_pos3d: ?[]const hybrid.Pos3D,
    vis_override: ?VisualEmbedOverride,
    phase: ForwardPhase,
    kv_len_override: ?u32,
) GraphStepError!qwen3.VerifyTreeResult {
    if (self.m82) |rt| {
        return rt.forward(
            self,
            token_ids,
            positions,
            ancestor_masks,
            base_pos,
            num_loops,
            compute_logits,
            commit_state_on_final,
            if (vis_override) |v| v.src_bind else null,
            if (vis_override) |v| v.src_row_offset else 0,
            if (vis_override) |v| v.local_start else 0,
            if (vis_override) |v| v.count else 0,
        );
    }
    const m: u32 = @intCast(token_ids.len);
    const h: u32 = self.config.hidden_size;
    const ls = self.config.axes.loop_schedule;
    const R: u32 = if (ls.isRecurrent())
        @min(self.configured_max_loops, self.loop_cd.effectiveMaxLoops(num_loops))
    else
        @max(@as(u32, 1), num_loops);
    var has_row_cfg_enabled = false;
    if (self.loop_cd_row_configs_override) |cfgs| {
        const limit: usize = @min(@as(usize, m), @min(cfgs.len, @as(usize, 64)));
        for (0..limit) |ri| {
            if (cfgs[ri].enabled) {
                has_row_cfg_enabled = true;
                break;
            }
        }
    }
    const can_loop_cd = ls.isRecurrent() and R >= 2 and compute_logits and
        (self.loop_cd.enabled or has_row_cfg_enabled) and self.loop_cd_max_m > 0 and m <= self.loop_cd_max_m and
        self.loop_cd_weak_logits_host.len >= @as(usize, m) * self.config.vocab_size;
    var loop_cd_row_mask: u64 = 0;
    if (can_loop_cd) {
        const mask_m = loop_cd_mod.lowBitsMask(m);
        if (self.loop_cd_row_configs_override) |cfgs| {
            var cfg_mask: u64 = 0;
            const limit: usize = @min(@as(usize, m), @as(usize, 64));
            for (0..limit) |ri| {
                const rcfg = if (ri < cfgs.len) cfgs[ri] else self.loop_cd;
                if (rcfg.enabled) {
                    cfg_mask |= (@as(u64, 1) << @intCast(ri));
                }
            }
            loop_cd_row_mask = if (self.loop_cd_row_mask_override) |ov|
                (ov & cfg_mask & mask_m)
            else
                (cfg_mask & mask_m);
        } else {
            loop_cd_row_mask = if (self.loop_cd_row_mask_override) |ov|
                (ov & mask_m)
            else if (self.loop_cd_think.shouldApplyLoopCd(self.loop_cd))
                mask_m
            else
                0;
        }
        const active_rows: u32 = @popCount(loop_cd_row_mask);
        self.loop_cd_active_steps += active_rows;
        self.loop_cd_skipped_thinking_steps += m - active_rows;
    }
    const run_loop_cd = (loop_cd_row_mask != 0);
    const is_ced = self.config.isCausalEncDec();
    const phase_start: u32 = if (!is_ced)
        0
    else switch (phase) {
        .ced_encoder_only => 0,
        .auto, .ced_decoder_only => self.config.num_encoder_layers,
    };
    const phase_end: u32 = if (!is_ced)
        self.config.num_hidden_layers
    else switch (phase) {
        .ced_encoder_only => self.config.num_encoder_layers,
        .auto, .ced_decoder_only => self.config.num_hidden_layers,
    };
    const core_start: u32 = if (R > 1) @min(@max(ls.start_layer, phase_start), phase_end) else phase_start;
    const core_end: u32 = if (R > 1)
        @min(@max(if (ls.end_layer > ls.start_layer) ls.end_layer else phase_end, core_start), phase_end)
    else
        phase_end;

    // Stage inputs into preallocated wired host slices (0 heap allocs).
    for (0..m) |i| {
        self.token_ids_host[i] = token_ids[i];
        self.positions_host[i] = positions[i];
        self.pos3d_host[i] = if (custom_pos3d) |p3d| p3d[i] else hybrid.Pos3D.text(positions[i]);
        self.ancestor_masks_host[i] = ancestor_masks[i];
    }

    // Reset `LoopPleScratch` at the start of every step (`r = 0` will populate),
    // and submit non-blocking Layer-0 async PLE prefetches (`P3.3`) so external
    // storage fetches overlap with Layer 0 GPU compute.
    if (self.ple_rt) |prt| {
        prt.scratch.resetStep();
        try self.prefetchInitialPleLayers(token_ids, ancestor_masks, base_pos, m, phase_start, phase_end);
    }
    self.ds_active_multimodal = (vis_override != null);
    self.decode_step_gen +%= 1;
    if (self.decode_step_gen == 0) self.decode_step_gen = 1;
    self.active_ane_drain_layer = 0;
    self.active_ane_drain_allow_admit = false;
    self.open_frame_has_cold_pins = false;

    var frame_opt: ?metal.Compute.Frame = null;
    errdefer {
        if (frame_opt) |*f| f.abort();
        if (self.pending_async_frame_sig != 0) {
            self.compute.waitIdleBestEffort();
            self.pending_async_frame_sig = 0;
        }
        if (self.cold_rt) |crt| {
            graph_predictor.settleAneInflight(crt);
        }
        self.frame_has_qwen4_ple_read = false;
        self.open_frame_has_cold_pins = false;
        self.active_ane_drain_allow_admit = false;
        self.releasePendingColdPins();
    }

    // 1. Token embedding lookup `[m, H]` + optional GPU visual token override (`G14`).
    {
        const f = try self.ensureFrame(&frame_opt);
        try self.encodeEmbedLookupUnified(f, .{
            .weight = self.embed.weight,
            .scale_bias = self.embed.scale_bias,
            .tokens = .{ .token_ids = self.token_ids_bind },
            .out = self.x_bind,
            .m = m,
            .vocab_size = self.config.vocab_size,
            .hidden_size = h,
        }, self.token_ids_host, self.x_host, false);

        if (vis_override) |vov| {
            const row_bytes: u64 = @as(u64, h) * @sizeOf(f16);
            const src_bind: metal.BufferBinding = .{
                .buffer = vov.src_bind.buffer,
                .offset = vov.src_bind.offset + @as(u64, vov.src_row_offset) * row_bytes,
            };
            const dst_bind: metal.BufferBinding = .{
                .buffer = self.x_bind.buffer,
                .offset = self.x_bind.offset + @as(u64, vov.local_start) * row_bytes,
            };
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = src_bind,
                .dst = dst_bind,
                .num_rows = vov.count,
                .copy_cols = h,
                .src_stride = h,
                .dst_stride = h,
            }, true);
        }

        // Initialize Qwen3.8 4-stream HC, 4-branch GR stream, or Mega-mHC hyper-streams (`G10`/`M9.4`).
        if (self.has_qwen4_hc) {
            try self.encodeQwen4HcInitStreams(f, self.x_bind, false, m, true);
        } else if (self.gr_arena) |*gr| {
            try self.hybrid_pipes.encodeGrInitStream0(f, .{
                .x0 = self.x_bind,
                .stream = gr.binding(self.scratch_buf),
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = self.max_tree_nodes,
            }, true);
        } else if (self.mhc_arena) |*mhc| {
            try self.encodeMhcInitStreams(f, mhc.binding(self.scratch_buf), self.x_bind, m, true);
            try self.encodeDsMhcInitIfNeeded(f, false, m, false);
        }
    }

    // 2. Prelude layers `[phase_start .. core_start)` (executed once at `r = 0`).
    for (phase_start..core_start) |l| {
        try self.execLayerEx(
            &frame_opt,
            l,
            token_ids,
            ancestor_masks,
            base_pos,
            m,
            0,
            true,
            commit_state_on_final,
            phase,
            kv_len_override,
        );
    }

    // Save `x_init` after Prelude when `inject_x_init` is active (`LoopLM`).
    if (R > 1 and ls.inject_x_init) {
        const f = try self.ensureFrame(&frame_opt);
        if (self.has_qwen4_hc) {
            try self.flushPendingQwen4HcPost(f, false, m, true);
        }
        if (self.gr_arena) |*gr| {
            try self.hybrid_pipes.encodeGrCollapse(f, .{
                .stream = gr.binding(self.scratch_buf),
                .out = self.x_init_bind,
                .mode = .stream0,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = self.max_tree_nodes,
            }, true);
        } else if (self.mhc_arena) |*mhc| {
            try self.encodeMhcCollapseStreams(f, mhc.binding(self.scratch_buf), self.x_init_bind, m, true);
        } else {
            try self.moe_pipes.encodeCopyStrided(f, .{
                .src = self.x_bind,
                .dst = self.x_init_bind,
                .num_rows = m,
                .copy_cols = h,
                .src_stride = h,
                .dst_stride = h,
            }, true);
        }
    }

    // 3. Core recurrent block `[core_start .. core_end) x R`.
    //    Enforces all 4 ADR-0019 loop isolations on `r < R - 1` and skips `lm_head` on `r < R - 1`.
    var did_early_exit = false;
    var r: u32 = 0;
    while (r < R) : (r += 1) {
        self.loop_stats.total_loop_steps += 1;

        // Inject saved `x_init` on loop re-entry `r >= 1` (`0.5 * h + 0.5 * x_init`).
        if (r >= 1 and ls.inject_x_init) {
            const f = try self.ensureFrame(&frame_opt);
            if (self.gr_arena) |*gr| {
                try self.hybrid_pipes.encodeBlendF16(f, .{
                    .dst = gr.binding(self.scratch_buf), // branch 0 starts at offset 0
                    .src = self.x_init_bind,
                    .count = m * h,
                    .a = 0.5,
                    .b = 0.5,
                }, true);
            } else if (self.mhc_arena) |*mhc| {
                try self.encodeMhcCollapseStreams(f, mhc.binding(self.scratch_buf), self.x_bind, m, true);
                try self.hybrid_pipes.encodeBlendF16(f, .{
                    .dst = self.x_bind,
                    .src = self.x_init_bind,
                    .count = m * h,
                    .a = 0.5,
                    .b = 0.5,
                }, true);
                try self.encodeMhcInitStreams(f, mhc.binding(self.scratch_buf), self.x_bind, m, true);
            } else {
                try self.hybrid_pipes.encodeBlendF16(f, .{
                    .dst = self.x_bind,
                    .src = self.x_init_bind,
                    .count = m * h,
                    .a = 0.5,
                    .b = 0.5,
                }, true);
            }
        }

        const is_final_pass = (r == R - 1);
        for (core_start..core_end) |l| {
            try self.execLayerEx(
                &frame_opt,
                l,
                token_ids,
                ancestor_masks,
                base_pos,
                m,
                r,
                is_final_pass,
                commit_state_on_final and is_final_pass,
                phase,
                kv_len_override,
            );
        }

        // Opt-in approximate token-adaptive early exit (`--loop-early-exit`) after `r = 0`.
        if (r == 0 and R > 1 and self.enable_loop_early_exit and
            ls.early_exit_gate == .sigmoid_linear and self.early_exit_gate_host != null)
        {
            if (self.has_qwen4_hc and self.qwen4_hc_scratch.pending_post) {
                const f = try self.ensureFrame(&frame_opt);
                try self.flushPendingQwen4HcPost(f, false, m, true);
            }
            if (self.gr_arena) |*gr| {
                const f = try self.ensureFrame(&frame_opt);
                try self.hybrid_pipes.encodeGrCollapse(f, .{
                    .stream = gr.binding(self.scratch_buf),
                    .out = self.x_bind,
                    .mode = .stream0,
                    .m = m,
                    .hidden_dim = h,
                    .branch_token_stride = self.max_tree_nodes,
                }, true);
            } else if (self.mhc_arena) |*mhc| {
                const f = try self.ensureFrame(&frame_opt);
                try self.encodeMhcCollapseStreams(f, mhc.binding(self.scratch_buf), self.x_bind, m, true);
            }
            self.active_ane_drain_allow_admit = false;
            try self.flushFrame(&frame_opt);
            self.releasePendingColdPins();
            if (self.shouldEarlyExitCpu(m)) {
                self.loop_stats.early_exit_tokens += m;
                // Commit core layers' `r = 0` scratch states if `commit_state_on_final`!
                if (commit_state_on_final) {
                    try self.commitCoreLayersAfterEarlyExit(&frame_opt, core_start, core_end, base_pos, m);
                }
                did_early_exit = true;
                break;
            }
        }

        // `D17` LoopCD on pure `GraphModel` (`LoopSchedule` `R >= 2`):
        // capture pass-0 hidden state and run an isolated, read-only auxiliary
        // `Coda -> final_norm -> lm_head` into `loop_cd_weak_logits_bind` using
        // `S_tmp` / uncommitted KV views (`is_final_pass = false, commit_state = false`)
        // inside the SAME Metal 4 frame (`0` mid-pass flushes).
        if (r == 0 and run_loop_cd and !did_early_exit) {
            {
                const f = try self.ensureFrame(&frame_opt);
                if (self.has_qwen4_hc) {
                    try self.flushPendingQwen4HcPost(f, false, m, true);
                }
                if (self.gr_arena) |*gr| {
                    try self.hybrid_pipes.encodeGrCollapse(f, .{
                        .stream = gr.binding(self.scratch_buf),
                        .out = self.loop_cd_pass0_x_bind,
                        .mode = .mean,
                        .m = m,
                        .hidden_dim = h,
                        .branch_token_stride = self.max_tree_nodes,
                    }, true);
                } else if (self.mhc_arena) |*mhc| {
                    try self.encodeMhcCollapseAny(f, mhc.binding(self.scratch_buf), self.loop_cd_pass0_x_bind, false, m, true);
                } else {
                    try self.moe_pipes.encodeCopyStrided(f, .{
                        .src = self.x_bind,
                        .dst = self.loop_cd_pass0_x_bind,
                        .num_rows = m,
                        .copy_cols = h,
                        .src_stride = h,
                        .dst_stride = h,
                    }, true);
                }
            }
            if (core_end < phase_end and self.gr_arena == null and self.mhc_arena == null and !self.has_qwen4_hc) {
                for (core_end..phase_end) |l| {
                    try self.execLayerEx(
                        &frame_opt,
                        l,
                        token_ids,
                        ancestor_masks,
                        base_pos,
                        m,
                        0,
                        false,
                        false, // strictly read-only `S_tmp` / tree KV
                        phase,
                        kv_len_override,
                    );
                }
            }
            {
                const f = try self.ensureFrame(&frame_opt);
                const weak_src: metal.BufferBinding = if (core_end < phase_end and self.gr_arena == null and self.mhc_arena == null and !self.has_qwen4_hc)
                    self.x_bind
                else
                    self.loop_cd_pass0_x_bind;
                const weak_head_in: metal.BufferBinding = if (self.qwen4_hc_mixer != null)
                    weak_src
                else blk_wfn: {
                    try self.attn_pipes.encodeRmsNorm(f, .{
                        .x = weak_src,
                        .w = self.final_norm.binding,
                        .y = self.x_norm_bind,
                        .num_rows = m,
                        .hidden_dim = h,
                        .eps = self.config.rms_norm_eps,
                        .w_dtype = self.final_norm.dtype,
                        .unit_offset = self.config.rmsnorm_unit_offset,
                    }, true);
                    break :blk_wfn self.x_norm_bind;
                };
                try self.encodeLinearBatched(f, self.lm_head, weak_head_in, self.loop_cd_weak_logits_bind, m, true);
                // Restore pass-0 `self.x_bind` before `r = 1` begins!
                if (core_end < phase_end and self.gr_arena == null and self.mhc_arena == null and !self.has_qwen4_hc) {
                    try self.moe_pipes.encodeCopyStrided(f, .{
                        .src = self.loop_cd_pass0_x_bind,
                        .dst = self.x_bind,
                        .num_rows = m,
                        .copy_cols = h,
                        .src_stride = h,
                        .dst_stride = h,
                    }, true);
                }
            }
        }
    }

    // 4. Coda layers `[core_end .. phase_end)` (executed once after Core).
    for (core_end..phase_end) |l| {
        try self.execLayerEx(
            &frame_opt,
            l,
            token_ids,
            ancestor_masks,
            base_pos,
            m,
            0,
            true,
            commit_state_on_final,
            phase,
            kv_len_override,
        );
    }

    // Commit `Full` MLA+CSA2 layers' `r = 0` tree latents/RoPE to FP4 KV + SWA ring +
    // CSA2 summaries AFTER all layers in this phase finish attending (prevents SWA ring
    // wraparound aliasing between `Full` and `Reindex`/`Reuse` layers and guarantees
    // bit-exact `stepDecode` vs `verifyTree` parity across all `R >= 1` loop counts).
    if (commit_state_on_final and kv_len_override == null and self.mla_kv_arena != null) {
        const f = try self.ensureFrame(&frame_opt);
        const kv_arena = &(self.mla_kv_arena.?);
        const sum_arena = &(self.csa2_summary_arena.?);
        const d_rope: u32 = self.config.qk_rope_head_dim;
        const coarse_span = sum_arena.spec.block_tokens * sum_arena.spec.coarse_group_blocks;
        for (phase_start..phase_end) |l| {
            switch (self.layers[l].attn) {
                .mla_csa2 => |mla| {
                    if (mla.mode == .full) {
                        try self.hybrid_pipes.encodeMlaFp4KvWrite(f, .{
                            .latent_in = .{ .buffer = self.scratch_buf, .offset = mla.tree_latent_off },
                            .rope_in = if (d_rope > 0) .{ .buffer = self.scratch_buf, .offset = mla.tree_rope_off } else null,
                            .kv_arena = kv_arena,
                            .kv_metal_buf = self.mla_kv_buf,
                            .kv_slot = mla.shared_kv_owner,
                            .swa_ring = if (self.mla_swa_arena) |*sa| sa else null,
                            .swa_metal_buf = if (self.mla_swa_arena != null) self.mla_kv_buf else null,
                            .num_tokens = m,
                            .start_pos = base_pos,
                            .is_encoder_projection = false,
                        }, true);
                        try self.hybrid_pipes.encodeCsa2UpdateSummaries(f, .{
                            .kv_arena = kv_arena,
                            .kv_metal_buf = self.mla_kv_buf,
                            .summary_arena = sum_arena,
                            .summary_metal_buf = self.mla_kv_buf,
                            .kv_slot = mla.shared_kv_owner,
                            .kv_len = base_pos + m,
                            .start_coarse_block = base_pos / coarse_span,
                        }, true);
                        self.m7_stats.csa2_kv_writes += 1;
                        self.m7_stats.csa2_summary_updates += 1;
                    }
                },
                else => {},
            }
        }
    }

    // Collapse Qwen3.8 4-stream HC, 4-branch GR, or Mega-mHC hyper-streams to single-stream `x_bind`.
    if (self.has_qwen4_hc) {
        if (self.qwen4_hc_mixer) |mixer| {
            const f = try self.ensureFrame(&frame_opt);
            try self.encodeQwen4HcPre(f, mixer, false, m, self.x_bind, true);
        } else if (self.qwen4_hc_scratch.pending_post) {
            const f = try self.ensureFrame(&frame_opt);
            try self.flushPendingQwen4HcPost(f, false, m, true);
        }
        // Capture terminal Qwen4 HC DFlash2 tap (`tap_l == layers.len - 1`) right after
        // the single post-loop `hc_mixer` runs once (avoiding duplicate `hc_mixer` dispatch).
        if (phase_end == self.layers.len and (!did_early_exit or core_end < phase_end) and
            self.dflare_tap_count > 0 and self.dflare_taps_gpu_off > 0)
        {
            const last_l: u32 = @intCast(self.layers.len - 1);
            const tap_slot_bytes: u64 = @as(u64, self.max_tree_nodes) * h * @sizeOf(f16);
            for (self.dflare_target_layers[0..self.dflare_tap_count], 0..) |tap_l, slot| {
                if (tap_l != last_l) continue;
                const f = try self.ensureFrame(&frame_opt);
                try self.moe_pipes.encodeCopyStrided(f, .{
                    .src = self.x_bind,
                    .dst = .{ .buffer = self.scratch_buf, .offset = self.dflare_taps_gpu_off + @as(u64, @intCast(slot)) * tap_slot_bytes },
                    .num_rows = m,
                    .copy_cols = h,
                    .src_stride = h,
                    .dst_stride = h,
                }, true);
                if (commit_state_on_final and self.hasDFlareCtxHistory()) {
                    try self.hybrid_pipes.encodeG26CaptureTapRing(f, .{
                        .src = self.x_bind,
                        .ring = .{ .buffer = self.scratch_buf, .offset = self.dflare_ctx_hist_off },
                        .num_rows = m,
                        .hidden_size = h,
                        .base_pos = base_pos,
                        .ring_cap = self.dflare_ctx_hist_cap,
                        .num_taps = @intCast(self.dflare_tap_count),
                        .tap_idx = @intCast(slot),
                    }, true);
                }
            }
        }
    } else if (self.gr_arena) |*gr| {
        const f = try self.ensureFrame(&frame_opt);
        try self.hybrid_pipes.encodeGrCollapse(f, .{
            .stream = gr.binding(self.scratch_buf),
            .out = self.x_bind,
            .mode = .mean,
            .m = m,
            .hidden_dim = h,
            .branch_token_stride = self.max_tree_nodes,
        }, true);
    } else if (self.mhc_arena) |*mhc| {
        const f = try self.ensureFrame(&frame_opt);
        try self.encodeMhcCollapseAny(f, mhc.binding(self.scratch_buf), self.x_bind, false, m, true);
    }

    // 5. Final norm (or direct `hc_mixer` output) + `lm_head` + argmax / optional top-K (NEVER run on `r < R - 1`).
    if (compute_logits) {
        const f = try self.ensureFrame(&frame_opt);
        const head_in: metal.BufferBinding = if (self.qwen4_hc_mixer != null)
            self.x_bind
        else blk_fn: {
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = self.final_norm.binding,
                .y = self.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = self.final_norm.dtype,
                .unit_offset = self.config.rmsnorm_unit_offset,
            }, true);
            break :blk_fn self.x_norm_bind;
        };
        try self.encodeLinearBatched(f, self.lm_head, head_in, self.logits_bind, m, true);
        try self.moe_pipes.encodeArgmaxRows(f, .{
            .logits = self.logits_bind,
            .out_token_ids = self.out_token_id_bind,
            .num_rows = m,
            .vocab_size = self.config.vocab_size,
            .logits_dtype = .f16,
        }, true);
        if (topk_k > 0) {
            try self.moe_pipes.encodeTopKLogitsRows(f, .{
                .logits = self.logits_bind,
                .out_candidates = self.topk_bind,
                .num_rows = m,
                .vocab_size = self.config.vocab_size,
                .top_k = topk_k,
                .logits_dtype = .f16,
            }, true);
        }
    }

    self.active_ane_drain_allow_admit = false;
    try self.flushFrame(&frame_opt);
    self.releasePendingColdPins();
    if (compute_logits) {
        if (self.imatrix_collector) |ic| {
            const lm_head_in_host: []const f16 = if (self.qwen4_hc_mixer != null)
                self.x_host
            else
                self.x_norm_host;
            ic.recordLmHeadIn(lm_head_in_host, m);
        }
    }
    if (compute_logits and run_loop_cd and !did_early_exit) {
        self.contrastLoopCdLogits(m, loop_cd_row_mask);
    }
    if (self.has_qwen4_hc and self.last_four_stream_hidden_host.len == 4 * @as(usize, h)) {
        const st_last = self.qwen4_hc_scratch.activeStreamHost()[@as(usize, m - 1) * 4 * h ..][0 .. 4 * h];
        for (0..4 * @as(usize, h)) |d| self.last_four_stream_hidden_host[d] = @floatCast(st_last[d]);
    }
    if (commit_state_on_final) {
        if (self.hasDFlareCtxHistory()) {
            self.dflare_ctx_hist_len = @max(self.dflare_ctx_hist_len, base_pos + m);
            self.syncDFlareTapsFromTreeNode(m - 1);
        } else if (self.dflare_tap_count > 0 and self.dflare_taps_gpu_off > 0) {
            self.syncDFlareTapsFromTreeNode(m - 1);
        }
    }
    if (phase != .ced_encoder_only and self.ced_last_decoder_hidden_host.len == h) {
        if (commit_state_on_final or kv_len_override != null) {
            const last_row = self.x_host[@as(usize, m - 1) * h ..][0..h];
            for (0..h) |d| self.ced_last_decoder_hidden_host[d] = @floatCast(last_row[d]);
        } else if (self.ced_tree_top_hidden_host.len >= @as(usize, m) * h) {
            @memcpy(self.ced_tree_top_hidden_host[0 .. @as(usize, m) * h], self.x_host[0 .. @as(usize, m) * h]);
        }
    }
    if (compute_logits) {
        self.last_logits_row = @as(usize, m) - 1;
        if (topk_k > 0) {
            if (topk_out) |dst| {
                const count = @as(usize, m) * topk_k;
                @memcpy(dst[0..count], self.topk_host[0..count]);
            }
        }
    }

    // Gather measured unique active experts across active MoE layers.
    var total_unique: u64 = 0;
    var active_moe_layers: usize = 0;
    if (self.config.hasMoeFfn()) {
        for (phase_start..phase_end) |l| {
            if (self.config.layerFfnKind(l) != .moe_swiglu) continue;
            const hdr: *const moe.ScheduleHeader = @ptrCast(@alignCast(self.layer_sched_hdr_raw.ptr + l * 64));
            total_unique += hdr.num_unique_experts;
            active_moe_layers += 1;
        }
    }
    const avg_unique: f64 = if (active_moe_layers > 0)
        @as(f64, @floatFromInt(total_unique)) / @as(f64, @floatFromInt(active_moe_layers))
    else
        0.0;

    const core_layers: u64 = core_end - core_start;
    const base_layer_bytes: u64 = if (self.config.hasMoeFfn())
        self.total_layers_static_bytes + self.total_layers_non_expert_bytes + total_unique * self.single_expert_bytes
    else
        self.total_layers_static_bytes;
    const loop_extra_bytes: u64 = if (R > 1)
        (R - 1) * (base_layer_bytes * core_layers / self.config.num_hidden_layers)
    else
        0;
    const head_bytes: u64 = if (compute_logits)
        @as(u64, m) * self.embed_row_alg_bytes + (self.global_head_bytes - self.embed_row_alg_bytes)
    else
        @as(u64, m) * self.embed_row_alg_bytes;

    return .{
        .num_nodes = m,
        .argmax_tokens = self.out_token_ids_host[0..m],
        .logits_f16 = self.logits_host[0 .. @as(usize, m) * self.config.vocab_size],
        .total_unique_experts = total_unique,
        .avg_unique_experts_per_layer = avg_unique,
        .actual_bytes_moved = base_layer_bytes + loop_extra_bytes + head_bytes,
    };
}

pub fn execLayerEx(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    token_ids: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    is_final_pass: bool,
    commit_kv_and_gdn: bool,
    phase: ForwardPhase,
    kv_len_override: ?u32,
) GraphStepError!void {
    const layer = &self.layers[l];
    const h = self.config.hidden_size;
    self.active_ane_drain_layer = @intCast(l);
    self.active_ane_drain_allow_admit = (loop_step == 0 and m == 1);
    if (self.config.isCausalEncDec()) {
        if (l < self.config.num_encoder_layers) {
            if (phase == .ced_encoder_only) {
                self.m7_stats.encoder_layer_dispatches_prefill += 1;
            } else {
                self.m7_stats.encoder_layer_dispatches_decode += 1;
            }
        } else {
            if (kv_len_override != null) {
                self.m7_stats.decoder_layer_dispatches_prefill += 1;
            } else {
                self.m7_stats.decoder_layer_dispatches_decode += 1;
            }
        }
    }

    // --- Isolation #2 (PLE C10): single lookup at `r = 0`, 0 NVMe reads at `r >= 1` ---
    if (self.ple_rt) |prt| {
        if (self.config.axes.memory_lookup_kind == .ple_ngram and !self.has_qwen4_ple) {
            try self.preparePleLayer(prt, l, token_ids, ancestor_masks, base_pos, m, loop_step);
        }
    }

    // --- Pre-Attention Residual Mix + Input RMSNorm (`M9.4` Qwen3.8 HC/PLE, `G10` Mega-mHC, `G27` 20-step Sinkhorn mHC, 4-branch GR, or single-stream) ---
    if (self.has_qwen4_hc) {
        if (layer.qwen4_ple) |ple_w| {
            if (self.ple_rt) |prt| {
                if (self.qwen4_hc_scratch.pending_post) {
                    const f = try self.ensureFrame(frame_opt);
                    try self.flushPendingQwen4HcPost(f, false, m, true);
                }
                try self.commitEarlyFrameBeforePle(frame_opt);
                const ple_t0 = monotonicNowNs();
                const ple_ready = try self.prepareQwen4PleLayer(prt, l, ple_w, token_ids, ancestor_masks, base_pos, m, loop_step, false);
                if (ple_t0) |s| {
                    if (monotonicNowNs()) |e| {
                        self.decode_phase_timings.prepare_ple_ns += (e -| s);
                    }
                }
                self.decode_phase_timings.prepare_ple_count += 1;
                if (ple_ready) {
                    const f = try self.ensureFrame(frame_opt);
                    try self.execQwen4PleLayer(f, ple_w, m, false, !commit_kv_and_gdn, commit_kv_and_gdn, true);
                    self.frame_has_qwen4_ple_read = true;
                }
            }
        }
        const f = try self.ensureFrame(frame_opt);
        try self.encodeQwen4HcPre(f, layer.qwen4_hc.?.attn, false, m, self.x_norm_bind, true);
        // Qwen4 HC DFlash2 tap capture (SGLang PR #55681 `qwen4_exp.py` / `qwen3_5_text.py`):
        // `target_layer_ids` (`tap_l`) maps to `capture_layer = tap_l + 1`, capturing the
        // collapsed hidden state produced by `layers[tap_l + 1].attn_hc` (`attn_boundary.prepare`,
        // written directly into `x_norm_bind`; Qwen4 HC layers have no separate `input_layernorm`).
        if (is_final_pass and self.dflare_tap_count > 0 and self.dflare_taps_gpu_off > 0) {
            const tap_slot_bytes: u64 = @as(u64, self.max_tree_nodes) * h * @sizeOf(f16);
            for (self.dflare_target_layers[0..self.dflare_tap_count], 0..) |tap_l, slot| {
                const capture_l: usize = @as(usize, tap_l) + 1;
                if (capture_l < self.layers.len and capture_l == l) {
                    try self.moe_pipes.encodeCopyStrided(f, .{
                        .src = self.x_norm_bind,
                        .dst = .{ .buffer = self.scratch_buf, .offset = self.dflare_taps_gpu_off + @as(u64, @intCast(slot)) * tap_slot_bytes },
                        .num_rows = m,
                        .copy_cols = h,
                        .src_stride = h,
                        .dst_stride = h,
                    }, true);
                    if (commit_kv_and_gdn and self.hasDFlareCtxHistory()) {
                        try self.hybrid_pipes.encodeG26CaptureTapRing(f, .{
                            .src = self.x_norm_bind,
                            .ring = .{ .buffer = self.scratch_buf, .offset = self.dflare_ctx_hist_off },
                            .num_rows = m,
                            .hidden_size = h,
                            .base_pos = base_pos,
                            .ring_cap = self.dflare_ctx_hist_cap,
                            .num_taps = @intCast(self.dflare_tap_count),
                            .tap_idx = @intCast(slot),
                        }, true);
                    }
                }
            }
        }
    } else if (self.mhc_arena) |*mhc| {
        if (layer.ds_engram) |eng_w| {
            if (self.ple_rt) |prt| {
                if (try self.prepareDsV41EngramLayer(prt, l, eng_w, token_ids, ancestor_masks, base_pos, m, loop_step, false)) {
                    const f = try self.ensureFrame(frame_opt);
                    try self.execDsV41EngramLayer(f, eng_w, mhc.binding(self.scratch_buf), m, false, true);
                }
            }
        }
        {
            const f = try self.ensureFrame(frame_opt);
            try self.encodeLayerMhcPre(f, mhc.binding(self.scratch_buf), layer, false, false, layer.input_layernorm, self.x_norm_bind, m, true);
        }
        if (self.ple_rt) |prt| {
            if (self.config.axes.memory_lookup_kind == .engram and !self.has_ds_engram) {
                try self.flushFrame(frame_opt);
                try self.prepareEngramLayer(prt, l, token_ids, ancestor_masks, base_pos, m, loop_step, self.x_norm_host, false);
                const f = try self.ensureFrame(frame_opt);
                try self.encodeMhcAddResidual(f, mhc.binding(self.scratch_buf), self.pleLayerBinding(l), m, false);
                try self.encodeLayerMhcPre(f, mhc.binding(self.scratch_buf), layer, false, false, layer.input_layernorm, self.x_norm_bind, m, true);
            }
        }
    } else {
        if (self.gr_arena) |*gr| {
            const gr_w = layer.gr.?;
            const f = try self.ensureFrame(frame_opt);
            try self.hybrid_pipes.encodeGrComputeGates(f, .{
                .stream = gr.binding(self.scratch_buf),
                .w_read = gr_w.read_gate,
                .w_write = gr_w.write_gate,
                .w_decay = gr_w.decay_gate,
                .g_read_out = self.gr_g_read_bind,
                .g_write_out = self.gr_g_write_bind,
                .decay_out = self.gr_decay_bind,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = self.max_tree_nodes,
                .weight_dtype = gr_w.dtype,
            }, true);
            try self.hybrid_pipes.encodeGrReadGate(f, .{
                .stream = gr.binding(self.scratch_buf),
                .g_read = self.gr_g_read_bind,
                .x_in = self.x_bind,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = self.max_tree_nodes,
            }, true);
        }

        // Accumulate PLE contribution into `x_bind` (inside the same Metal CB, 0 mid-pass sync).
        if (self.ple_rt != null and self.config.axes.memory_lookup_kind == .ple_ngram and !self.has_qwen4_ple) {
            const f = try self.ensureFrame(frame_opt);
            try self.moe_pipes.encodeResidualAdd(f, .{
                .x = self.x_bind,
                .delta = self.pleLayerBinding(l),
                .count = m * h,
            }, true);
        }

        // Input RMSNorm -> `x_norm_bind`.
        {
            const f = try self.ensureFrame(frame_opt);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = layer.input_layernorm.binding,
                .y = self.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.input_layernorm.dtype,
                .unit_offset = self.config.rmsnorm_unit_offset,
            }, true);
        }

        if (self.ple_rt) |prt| {
            if (self.config.axes.memory_lookup_kind == .engram and !self.has_ds_engram) {
                try self.flushFrame(frame_opt);
                try self.prepareEngramLayer(prt, l, token_ids, ancestor_masks, base_pos, m, loop_step, self.x_norm_host, false);
                const f = try self.ensureFrame(frame_opt);
                try self.moe_pipes.encodeResidualAdd(f, .{
                    .x = self.x_bind,
                    .delta = self.pleLayerBinding(l),
                    .count = m * h,
                }, false);
                try self.attn_pipes.encodeRmsNorm(f, .{
                    .x = self.x_bind,
                    .w = layer.input_layernorm.binding,
                    .y = self.x_norm_bind,
                    .num_rows = m,
                    .hidden_dim = h,
                    .eps = self.config.rms_norm_eps,
                    .w_dtype = layer.input_layernorm.dtype,
                    .unit_offset = self.config.rmsnorm_unit_offset,
                }, true);
            }
        }
    }

    // --- Attention / Sequence Mixer Dispatch ---
    switch (layer.attn) {
        .gdn => |g| {
            try self.execGdnAttention(frame_opt, l, g, m, loop_step, is_final_pass, commit_kv_and_gdn);
        },
        .qsa => |*qsa| {
            try self.execQsaAttention(frame_opt, l, qsa, base_pos, m, loop_step, commit_kv_and_gdn);
        },
        .gqa => |gqa| {
            try self.execGqaAttention(frame_opt, l, gqa, base_pos, m, loop_step, commit_kv_and_gdn);
        },
        .swa => |*swa| {
            try self.execSwaAttention(frame_opt, l, swa, base_pos, m, loop_step, commit_kv_and_gdn);
        },
        .mla_csa2 => |*mla| {
            try self.execMlaCsa2LayerForward(frame_opt, l, mla, base_pos, m, loop_step, commit_kv_and_gdn, false, kv_len_override);
        },
        .kda => |kda| {
            try self.execKdaLayerForward(frame_opt, l, kda, m, loop_step, commit_kv_and_gdn, false);
        },
        .mla_dsa => |mla| {
            try self.execMlaDsaLayerForward(frame_opt, l, mla, base_pos, m, loop_step, commit_kv_and_gdn, false);
        },
        .ds_v41_mla => |*ds| {
            try self.execDsV41AttnForward(frame_opt, l, ds, base_pos, m, loop_step, commit_kv_and_gdn, false, !commit_kv_and_gdn);
        },
    }

    if (self.imatrix_collector) |ic| {
        try self.flushFrame(frame_opt);
        ic.recordAttnIn(l, self.x_norm_host, m);
        if (layer.attn != .ds_v41_mla) {
            ic.recordAttnOIn(l, self.attn_out_host, m);
        }
    }

    // Residual update after attention + Post-attention RMSNorm (`M9.4` Qwen3.8 HC, `G10` Mega-mHC, `G27` 20-step Sinkhorn mHC, 4-branch GR, or single-stream).
    if (self.has_qwen4_hc) {
        const f = try self.ensureFrame(frame_opt);
        try self.encodeQwen4HcPost(f, false, m, self.proj_out_bind, true);
        try self.encodeQwen4HcPre(f, layer.qwen4_hc.?.mlp, false, m, self.x_norm_bind, true);
    } else if (self.mhc_arena) |*mhc| {
        const f = try self.ensureFrame(frame_opt);
        try self.encodeLayerMhcPost(f, mhc.binding(self.scratch_buf), self.proj_out_bind, layer, false, false, m, true);
        try self.encodeLayerMhcPre(f, mhc.binding(self.scratch_buf), layer, true, false, layer.post_attention_layernorm, self.x_norm_bind, m, true);
    } else {
        if (self.gr_arena) |*gr| {
            const f = try self.ensureFrame(frame_opt);
            try self.hybrid_pipes.encodeGrWriteGate(f, .{
                .stream = gr.binding(self.scratch_buf),
                .y_delta = self.proj_out_bind,
                .decay = self.gr_decay_bind,
                .g_write = self.gr_g_write_bind,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = self.max_tree_nodes,
            }, true);
            // Read updated stream back into `x_bind` for FFN sub-block.
            try self.hybrid_pipes.encodeGrReadGate(f, .{
                .stream = gr.binding(self.scratch_buf),
                .g_read = self.gr_g_read_bind,
                .x_in = self.x_bind,
                .m = m,
                .hidden_dim = h,
                .branch_token_stride = self.max_tree_nodes,
            }, true);
            try self.attn_pipes.encodeRmsNorm(f, .{
                .x = self.x_bind,
                .w = layer.post_attention_layernorm.binding,
                .y = self.x_norm_bind,
                .num_rows = m,
                .hidden_dim = h,
                .eps = self.config.rms_norm_eps,
                .w_dtype = layer.post_attention_layernorm.dtype,
                .unit_offset = self.config.rmsnorm_unit_offset,
            }, true);
        } else {
            const f = try self.ensureFrame(frame_opt);
            try self.encodeResidualThenRmsNorm(f, self.x_bind, self.proj_out_bind, layer.post_attention_layernorm, self.x_norm_bind, m, true);
        }
    }

    // --- FFN / MoE Dispatch ---
    switch (self.config.layerFfnKind(l)) {
        .dense_swiglu => {
            const gu_lora_mask = lora.TargetProjection.gate_proj.bit() | lora.TargetProjection.up_proj.bit();
            const use_fused_gu = !self.hasActiveStepLora(l, loop_step, .gate_proj) and
                !self.hasActiveStepLora(l, loop_step, .up_proj) and
                !self.hasActiveLoraMask(l, gu_lora_mask);
            if (use_fused_gu) {
                const f = try self.ensureFrame(frame_opt);
                try self.encodeDenseGateUpAct(
                    f,
                    layer.dense_gate,
                    layer.dense_up,
                    self.x_norm_bind,
                    self.dense_gate_bind,
                    self.dense_up_bind,
                    self.dense_act_bind,
                    m,
                    .batched_gemv,
                    self.config.layerExpertSwigluLimit(l),
                    true,
                );
            } else {
                try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .gate_proj, layer.dense_gate, self.x_norm_bind, self.x_norm_host, self.dense_gate_bind, self.dense_gate_host, m, true);
                try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .up_proj, layer.dense_up, self.x_norm_bind, self.x_norm_host, self.dense_up_bind, self.dense_up_host, m, false);
                {
                    const f = try self.ensureFrame(frame_opt);
                    if (self.hasActiveLora()) {
                        _ = try self.encodeLoraSingle(f, l, .gate_proj, self.x_norm_bind, self.dense_gate_bind, m, layer.dense_gate.k, layer.dense_gate.n, true);
                        _ = try self.encodeLoraSingle(f, l, .up_proj, self.x_norm_bind, self.dense_up_bind, m, layer.dense_up.k, layer.dense_up.n, true);
                    }
                    try self.moe_pipes.encodeSiluMul(f, .{
                        .gate = self.dense_gate_bind,
                        .up = self.dense_up_bind,
                        .out = self.dense_act_bind,
                        .count = m * self.config.intermediate_size,
                        .swiglu_limit = self.config.layerExpertSwigluLimit(l),
                    }, true);
                }
            }
            if (self.enable_g18_fusion and (m == 1 or m >= 64) and self.mhc_arena == null and self.gr_arena == null and !self.has_qwen4_hc and
                !self.hasActiveStepLora(l, loop_step, .down_proj) and
                !self.hasActiveLoraFor(l, .down_proj))
            {
                const f = try self.ensureFrame(frame_opt);
                try self.encodeLinearBatchedResidual(f, layer.dense_down, self.dense_act_bind, self.x_bind, self.x_bind, m, true);
            } else {
                try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .down_proj, layer.dense_down, self.dense_act_bind, self.dense_act_host, self.proj_out_bind, self.proj_out_host, m, true);
                if (self.hasActiveLoraFor(l, .down_proj)) {
                    const f = try self.ensureFrame(frame_opt);
                    _ = try self.encodeLoraSingle(f, l, .down_proj, self.dense_act_bind, self.proj_out_bind, m, layer.dense_down.k, layer.dense_down.n, true);
                }
                try self.applyFfnResidual(frame_opt, l, m, h);
            }
            if (self.imatrix_collector) |ic| {
                try self.flushFrame(frame_opt);
                ic.recordFfnIn(l, self.x_norm_host, m);
                ic.recordDenseDownIn(l, self.dense_act_host, m);
            }
        },
        .moe_swiglu => {
            try self.execMoeFfn(frame_opt, l, layer, m, loop_step);
        },
    }

    // Capture EAGLE-3 aux taps on final loop pass if enabled.
    if (self.enable_feature_taps and self.enable_aux_taps and is_final_pass) {
        for (self.aux_layer_ids, 0..) |tap_l, slot| {
            if (tap_l == @as(u32, @intCast(l))) {
                const f = try self.ensureFrame(frame_opt);
                if (self.has_qwen4_hc) {
                    if (self.qwen4_hc_mixer) |mixer| {
                        try self.encodeQwen4HcPre(f, mixer, false, m, self.x_bind, true);
                    } else {
                        try self.flushPendingQwen4HcPost(f, false, m, true);
                    }
                } else if (self.gr_arena) |*gr| {
                    try self.hybrid_pipes.encodeGrCollapse(f, .{
                        .stream = gr.binding(self.scratch_buf),
                        .out = self.x_bind,
                        .mode = .mean,
                        .m = m,
                        .hidden_dim = h,
                        .branch_token_stride = self.max_tree_nodes,
                    }, true);
                } else if (self.mhc_arena) |*mhc| {
                    try self.encodeMhcCollapseAny(f, mhc.binding(self.scratch_buf), self.x_bind, false, m, true);
                }
                try self.moe_pipes.encodeCopyStrided(f, .{
                    .src = self.x_bind,
                    .dst = .{ .buffer = self.scratch_buf, .offset = self.aux_tree_base_off },
                    .num_rows = m,
                    .copy_cols = h,
                    .src_stride = h,
                    .dst_stride = 3 * h,
                    .dst_col_off = @as(u32, @intCast(slot)) * h,
                }, true);
            }
        }
    }

    // Capture pure-GraphModel `DFlash` target hidden taps (`verifyTree` staging + direct ring commit).
    // For Qwen4 HC (`post_next_hc_mix`), `tap_l + 1 < layers.len` is captured at pre-attention of
    // `layers[tap_l + 1].attn_hc`, and `tap_l == layers.len - 1` is captured right after the
    // single post-loop `hc_mixer` in `runForwardInternal`.
    if (!self.has_qwen4_hc and is_final_pass and self.dflare_tap_count > 0 and self.dflare_taps_gpu_off > 0) {
        const tap_slot_bytes: u64 = @as(u64, self.max_tree_nodes) * h * @sizeOf(f16);
        for (self.dflare_target_layers[0..self.dflare_tap_count], 0..) |tap_l, slot| {
            if (tap_l == @as(u32, @intCast(l))) {
                const f = try self.ensureFrame(frame_opt);
                if (self.gr_arena) |*gr| {
                    try self.hybrid_pipes.encodeGrCollapse(f, .{
                        .stream = gr.binding(self.scratch_buf),
                        .out = self.x_bind,
                        .mode = .mean,
                        .m = m,
                        .hidden_dim = h,
                        .branch_token_stride = self.max_tree_nodes,
                    }, true);
                } else if (self.mhc_arena) |*mhc| {
                    try self.encodeMhcCollapseAny(f, mhc.binding(self.scratch_buf), self.x_bind, false, m, true);
                }
                try self.moe_pipes.encodeCopyStrided(f, .{
                    .src = self.x_bind,
                    .dst = .{ .buffer = self.scratch_buf, .offset = self.dflare_taps_gpu_off + @as(u64, @intCast(slot)) * tap_slot_bytes },
                    .num_rows = m,
                    .copy_cols = h,
                    .src_stride = h,
                    .dst_stride = h,
                }, true);
                if (commit_kv_and_gdn and self.hasDFlareCtxHistory()) {
                    try self.hybrid_pipes.encodeG26CaptureTapRing(f, .{
                        .src = self.x_bind,
                        .ring = .{ .buffer = self.scratch_buf, .offset = self.dflare_ctx_hist_off },
                        .num_rows = m,
                        .hidden_size = h,
                        .base_pos = base_pos,
                        .ring_cap = self.dflare_ctx_hist_cap,
                        .num_taps = @intCast(self.dflare_tap_count),
                        .tap_idx = @intCast(slot),
                    }, true);
                }
            }
        }
    }
}

pub fn applyFfnResidual(self: *GraphModel, frame_opt: *?metal.Compute.Frame, l: usize, m: u32, h: u32) GraphStepError!void {
    const f = try self.ensureFrame(frame_opt);
    if (self.has_qwen4_hc) {
        try self.encodeQwen4HcPost(f, false, m, self.proj_out_bind, true);
    } else if (self.mhc_arena) |*mhc| {
        try self.encodeLayerMhcPost(f, mhc.binding(self.scratch_buf), self.proj_out_bind, &self.layers[l], true, false, m, true);
    } else if (self.gr_arena) |*gr| {
        try self.hybrid_pipes.encodeGrWriteGate(f, .{
            .stream = gr.binding(self.scratch_buf),
            .y_delta = self.proj_out_bind,
            .decay = self.gr_decay_bind,
            .g_write = self.gr_g_write_bind,
            .m = m,
            .hidden_dim = h,
            .branch_token_stride = self.max_tree_nodes,
        }, true);
    } else {
        try self.moe_pipes.encodeResidualAdd(f, .{
            .x = self.x_bind,
            .delta = self.proj_out_bind,
            .count = m * h,
        }, true);
    }
}

pub fn execGdnAttention(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    g: GdnLayerWeights,
    m: u32,
    loop_step: u32,
    is_final_pass: bool,
    commit_state: bool,
) GraphStepError!void {
    const ga = &(self.gdn_arena.?);
    const qk_dim = self.config.gdnQkDim();
    const v_dim = self.config.gdnVDim();

    // Shared r=0 cross-token GDN state transition inputs (`LoopLM`, ADR-0019):
    // - At `loop_step == 0`: compute `q_raw^(0), k_raw^(0), v_raw^(0), g^(0), beta^(0)`,
    //   run `conv1d + SiLU` with `is_tree = true, write_state = false` into
    //   `(q_conv_bind, tree_k_off, tree_v_off)` while preserving raw `r = 0` inputs in
    //   `tree_{q,k,v}_raw_off` (for `r >= 1` causal Q conv taps & final `conv_state` commit).
    // - At `loop_step >= 1`: NEVER overwrite `tree_{q,k,v}_raw_off` or `tree_{k,v,g,beta}_off`.
    //   Compute only `q_raw^(r) -> self.q_bind` (with optional Step-LoRA) and `z^(r) -> self.gdn_z_bind`,
    //   and if `conv1d_w != null` run `ami_gdn_conv1d_q_silu` using `q_cur = self.q_bind` at `tap == hist`
    //   and `r = 0` history `tree_q_raw_off` / `conv_state_off` at `tap < hist`, writing ONLY `q_conv_bind`.
    const q_raw_r0_bind: metal.BufferBinding = if (g.conv1d_w != null)
        .{ .buffer = self.scratch_buf, .offset = g.tree_q_raw_off }
    else
        self.q_bind;
    const q_proj_out_bind: metal.BufferBinding = if (loop_step == 0) q_raw_r0_bind else self.q_bind;
    const q_proj_out_host: []f16 = if (loop_step == 0 and g.conv1d_w != null) g.tree_q_raw_host else self.q_host;
    const k_raw_r0_bind: metal.BufferBinding = if (g.conv1d_w != null)
        .{ .buffer = self.scratch_buf, .offset = g.tree_k_raw_off }
    else
        .{ .buffer = self.scratch_buf, .offset = g.tree_k_off };
    const v_raw_r0_bind: metal.BufferBinding = if (g.conv1d_w != null)
        .{ .buffer = self.scratch_buf, .offset = g.tree_v_raw_off }
    else
        .{ .buffer = self.scratch_buf, .offset = g.tree_v_off };

    if (!self.hasActiveStepLora(l, loop_step, .q_proj)) {
        if (self.adapter_rt) |art| {
            if (art.get(loop_step, @intCast(l), .q_proj)) |adp| {
                if (adp.alpha == 0.0) self.loop_stats.steplora_zero_alpha_skips += 1;
            }
        }
        const f = try self.ensureFrame(frame_opt);
        if (loop_step == 0) {
            try self.encodeQuadProj(
                f,
                .{ .lin = g.q_proj, .y = q_proj_out_bind },
                .{ .lin = g.k_proj, .y = k_raw_r0_bind },
                .{ .lin = g.v_proj, .y = v_raw_r0_bind },
                .{ .lin = g.g_proj, .y = self.gdn_z_bind },
                self.x_norm_bind,
                m,
                .batched_gemv,
                true,
            );
            try self.hybrid_pipes.encodeGdnComputeGates(f, .{
                .x = self.x_norm_bind,
                .w_a = g.a_proj,
                .w_b = g.b_proj,
                .a_log = g.a_log,
                .dt_bias = g.dt_bias,
                .g_out = .{ .buffer = self.scratch_buf, .offset = g.tree_g_off },
                .beta_out = .{ .buffer = self.scratch_buf, .offset = g.tree_beta_off },
                .m = m,
                .hidden_dim = self.config.hidden_size,
                .num_v_heads = self.config.linear_num_value_heads,
                .weight_dtype = g.ab_dtype,
            }, false);
        } else {
            try self.encodeQuadProj(
                f,
                .{ .lin = g.q_proj, .y = q_proj_out_bind },
                .{ .lin = g.g_proj, .y = self.gdn_z_bind },
                null,
                null,
                self.x_norm_bind,
                m,
                .batched_gemv,
                true,
            );
        }
    } else {
        try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .q_proj, g.q_proj, self.x_norm_bind, self.x_norm_host, q_proj_out_bind, q_proj_out_host, m, true);
        const f = try self.ensureFrame(frame_opt);
        if (loop_step == 0) {
            try self.encodeLinearBatched(f, g.k_proj, self.x_norm_bind, k_raw_r0_bind, m, false);
            try self.encodeLinearBatched(f, g.v_proj, self.x_norm_bind, v_raw_r0_bind, m, false);
            try self.hybrid_pipes.encodeGdnComputeGates(f, .{
                .x = self.x_norm_bind,
                .w_a = g.a_proj,
                .w_b = g.b_proj,
                .a_log = g.a_log,
                .dt_bias = g.dt_bias,
                .g_out = .{ .buffer = self.scratch_buf, .offset = g.tree_g_off },
                .beta_out = .{ .buffer = self.scratch_buf, .offset = g.tree_beta_off },
                .m = m,
                .hidden_dim = self.config.hidden_size,
                .num_v_heads = self.config.linear_num_value_heads,
                .weight_dtype = g.ab_dtype,
            }, false);
        }
        try self.encodeLinearBatched(f, g.g_proj, self.x_norm_bind, self.gdn_z_bind, m, false);
    }
    {
        const f = try self.ensureFrame(frame_opt);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .q_proj, self.x_norm_bind, q_proj_out_bind, m, g.q_proj.k, g.q_proj.n, true);
            if (loop_step == 0) {
                _ = try self.encodeLoraSingle(f, l, .k_proj, self.x_norm_bind, k_raw_r0_bind, m, g.k_proj.k, g.k_proj.n, true);
                _ = try self.encodeLoraSingle(f, l, .v_proj, self.x_norm_bind, v_raw_r0_bind, m, g.v_proj.k, g.v_proj.n, true);
            }
            _ = try self.encodeLoraSingle(f, l, .gate_attn, self.x_norm_bind, self.gdn_z_bind, m, g.g_proj.k, g.g_proj.n, true);
        }

        // Optional depthwise causal Conv1D + SiLU with loop-isolated `r = 0` history.
        const q_eff_bind: metal.BufferBinding = if (g.conv1d_w != null) self.q_conv_bind else q_proj_out_bind;
        const k_eff_bind: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = g.tree_k_off };
        const v_eff_bind: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = g.tree_v_off };
        if (g.conv1d_w) |cw| {
            if (loop_step == 0) {
                try self.hybrid_pipes.encodeGdnConv1dSilu(f, .{
                    .q_in = q_raw_r0_bind,
                    .k_in = k_raw_r0_bind,
                    .v_in = v_raw_r0_bind,
                    .conv_w = cw,
                    .conv_state_in = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                    .conv_state_out = .{ .buffer = self.scratch_buf, .offset = g.conv_state_tmp_off },
                    .ancestor_masks = self.ancestor_masks_bind,
                    .q_out = q_eff_bind,
                    .k_out = k_eff_bind,
                    .v_out = v_eff_bind,
                    .m = m,
                    .gdn_qk = qk_dim,
                    .gdn_v = v_dim,
                    .conv_k = g.conv_k,
                    .is_tree = true,
                    .write_state = false,
                }, true);
            } else {
                try self.hybrid_pipes.encodeGdnConv1dQSilu(f, .{
                    .q_cur = self.q_bind,
                    .q_hist_r0 = q_raw_r0_bind,
                    .conv_w = cw,
                    .conv_state_in = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                    .ancestor_masks = self.ancestor_masks_bind,
                    .q_out = q_eff_bind,
                    .m = m,
                    .gdn_qk = qk_dim,
                    .gdn_v = v_dim,
                    .conv_k = g.conv_k,
                }, true);
            }
            // Advance committed Conv1D history once on `commit_state` using `r = 0` raw QKV
            // (unified for both `m = 1` and `m > 1` so chunk size never affects state).
            if (commit_state and g.conv_k > 1) {
                var chain: [hybrid.MAX_TREE_NODES]u16 = undefined;
                for (0..m) |i| chain[i] = @intCast(i);
                try self.hybrid_pipes.encodeGdnConv1dCommit(f, .{
                    .q_raw = q_raw_r0_bind,
                    .k_raw = k_raw_r0_bind,
                    .v_raw = v_raw_r0_bind,
                    .conv_state_in = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                    .conv_state_out = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                    .accepted_nodes = chain[0..m],
                    .gdn_qk = qk_dim,
                    .gdn_v = v_dim,
                    .conv_k = g.conv_k,
                }, true);
            }
        }

        // --- Isolation #1 (GDN R6/G8): NEVER mutate `S_t` on `r < R - 1` or tree verify ---
        const committed_s = try ga.committedBinding(self.scratch_buf, g.gdn_idx);
        const scratch_s = try ga.scratchBinding(self.scratch_buf, g.gdn_idx);
        if (m == 1) {
            // P3.2: `ami_gdn_decode` is strictly safe in-place (`state_out == state_in`),
            // eliminating the redundant `encodeCommitScratchState` copy on `m == 1` final commits.
            const commit_in_place = is_final_pass and commit_state;
            try self.hybrid_pipes.encodeGdnDecode(f, .{
                .q = q_eff_bind,
                .k = k_eff_bind,
                .v = v_eff_bind,
                .g = .{ .buffer = self.scratch_buf, .offset = g.tree_g_off },
                .beta = .{ .buffer = self.scratch_buf, .offset = g.tree_beta_off },
                .z = self.gdn_z_bind,
                .norm_w = if (g.out_norm) |n| n.binding else null,
                .norm_dtype = if (g.out_norm) |n| n.dtype else .f16,
                .state_in = committed_s,
                .state_out = if (commit_in_place) committed_s else scratch_s,
                .out = self.attn_out_bind,
                .num_k_heads = self.config.linear_num_key_heads,
                .num_v_heads = self.config.linear_num_value_heads,
                .head_k_dim = self.config.linear_key_head_dim,
                .head_v_dim = self.config.linear_value_head_dim,
                .rms_eps = self.config.rms_norm_eps,
                .out_gate_sigmoid = self.config.gdn_output_gate_sigmoid,
            }, true);
            if (!commit_in_place) {
                self.loop_stats.gdn_scratch_evals += 1;
            } else {
                self.loop_stats.gdn_final_commits += 1;
            }
        } else if (commit_state) {
            try self.hybrid_pipes.encodeGdnPrefill(f, .{
                .q = q_eff_bind,
                .k = k_eff_bind,
                .v = v_eff_bind,
                .g = .{ .buffer = self.scratch_buf, .offset = g.tree_g_off },
                .beta = .{ .buffer = self.scratch_buf, .offset = g.tree_beta_off },
                .z = self.gdn_z_bind,
                .norm_w = if (g.out_norm) |n| n.binding else null,
                .norm_dtype = if (g.out_norm) |n| n.dtype else .f16,
                .state_in = committed_s,
                .state_out = scratch_s,
                .out = self.attn_out_bind,
                .seq_len = m,
                .num_k_heads = self.config.linear_num_key_heads,
                .num_v_heads = self.config.linear_num_value_heads,
                .head_k_dim = self.config.linear_key_head_dim,
                .head_v_dim = self.config.linear_value_head_dim,
                .rms_eps = self.config.rms_norm_eps,
                .out_gate_sigmoid = self.config.gdn_output_gate_sigmoid,
            }, true);
            try self.hybrid_pipes.encodeCommitScratchState(f, ga, self.scratch_buf, g.gdn_idx, true);
            self.loop_stats.gdn_final_commits += 1;
        } else {
            // Tree verify or intermediate loop pass (`r < R - 1`): committed `S_t` stays untouched!
            try self.hybrid_pipes.encodeGdnTreeVerify(f, .{
                .q = q_eff_bind,
                .k = k_eff_bind,
                .v = v_eff_bind,
                .g = .{ .buffer = self.scratch_buf, .offset = g.tree_g_off },
                .beta = .{ .buffer = self.scratch_buf, .offset = g.tree_beta_off },
                .z = self.gdn_z_bind,
                .norm_w = if (g.out_norm) |n| n.binding else null,
                .norm_dtype = if (g.out_norm) |n| n.dtype else .f16,
                .ancestor_masks = self.ancestor_masks_bind,
                .state_in = committed_s,
                .state_out = scratch_s,
                .scratch_leaf_node = null,
                .out = self.attn_out_bind,
                .num_nodes = m,
                .num_k_heads = self.config.linear_num_key_heads,
                .num_v_heads = self.config.linear_num_value_heads,
                .head_k_dim = self.config.linear_key_head_dim,
                .head_v_dim = self.config.linear_value_head_dim,
                .rms_eps = self.config.rms_norm_eps,
                .out_gate_sigmoid = self.config.gdn_output_gate_sigmoid,
            }, true);
            self.loop_stats.gdn_scratch_evals += 1;
        }
    }

    // Output projection `o_proj` (with optional Step-LoRA + W30 GPU LoRA/DoRA).
    try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .o_proj, g.o_proj, self.attn_out_bind, self.attn_out_host, self.proj_out_bind, self.proj_out_host, m, true);
    if (self.hasActiveLoraFor(l, .o_proj)) {
        const f = try self.ensureFrame(frame_opt);
        _ = try self.encodeLoraSingle(f, l, .o_proj, self.attn_out_bind, self.proj_out_bind, m, g.o_proj.k, g.o_proj.n, true);
    }
}

pub fn execQsaAttention(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    qsa: *const QsaLayerWeights,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    commit_kv: bool,
) GraphStepError!void {
    var q_gate_hoisted = false;
    if (loop_step == 0 and !self.hasActiveStepLora(l, loop_step, .q_proj)) {
        if (self.adapter_rt) |art| {
            if (art.get(loop_step, @intCast(l), .q_proj)) |adp| {
                if (adp.alpha == 0.0) self.loop_stats.steplora_zero_alpha_skips += 1;
            }
        }
        const f = try self.ensureFrame(frame_opt);
        if (qsa.q_gate_proj) |qg_p| {
            try self.encodeQuadProj(
                f,
                .{ .lin = qsa.q_proj, .y = self.q_bind },
                .{ .lin = qsa.k_proj, .y = self.k_bind },
                .{ .lin = qsa.v_proj, .y = self.v_bind },
                .{ .lin = qg_p, .y = self.gdn_z_bind },
                self.x_norm_bind,
                m,
                .batched_gemv,
                true,
            );
            q_gate_hoisted = true;
        } else {
            try self.encodeQuadProj(
                f,
                .{ .lin = qsa.q_proj, .y = self.q_bind },
                .{ .lin = qsa.k_proj, .y = self.k_bind },
                .{ .lin = qsa.v_proj, .y = self.v_bind },
                null,
                self.x_norm_bind,
                m,
                .batched_gemv,
                true,
            );
        }
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .q_proj, self.x_norm_bind, self.q_bind, m, qsa.q_proj.k, qsa.q_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .k_proj, self.x_norm_bind, self.k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .v_proj, self.x_norm_bind, self.v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
        }
        const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = qsa.tree_k_off };
        const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = qsa.tree_v_off };

        // QK-Norm + YaRN + Interleaved 3D MRoPE
        const mrope_rot: u32 = (self.config.mrope_section.section[0] + self.config.mrope_section.section[1] + self.config.mrope_section.section[2]) * 2;
        const eff_rot_dim: u32 = if (mrope_rot > 0 and mrope_rot <= self.config.head_dim) mrope_rot else self.config.head_dim;
        try self.hybrid_pipes.encodeQsaTreeRope(f, .{
            .q = self.q_bind,
            .k = self.k_bind,
            .v = self.v_bind,
            .q_norm = qsa.q_norm,
            .k_norm = qsa.k_norm,
            .positions_3d = self.pos3d_bind,
            .k_tree_out = tree_k,
            .v_tree_out = tree_v,
            .num_nodes = m,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .rotary_dim = eff_rot_dim,
            .mrope = self.config.mrope_section,
            .rms_eps = self.config.rms_norm_eps,
            .rope_theta = self.config.rope_theta,
            .yarn = self.config.yarn,
            .norm_dtype = qsa.qk_norm_dtype,
            .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
        }, true);
    } else {
        try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .q_proj, qsa.q_proj, self.x_norm_bind, self.x_norm_host, self.q_bind, self.q_host, m, true);
        {
            const f = try self.ensureFrame(frame_opt);
            const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = qsa.tree_k_off };
            const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = qsa.tree_v_off };

            // Shared r=0 KV across recurrent passes (`LoopLM` KV sharing, ADR-0019):
            // compute `K, V` once at `r = 0` into `tree_k/tree_v` and reuse them on `r >= 1`
            // so batched `verifyTree(M > 1)` matches serial `stepDecode(M = 1)` bit-for-bit
            // and QSA `reuse_block_indices` sees identical KV keys across loops.
            if (loop_step == 0) {
                try self.encodeLinearBatched(f, qsa.k_proj, self.x_norm_bind, self.k_bind, m, false);
                try self.encodeLinearBatched(f, qsa.v_proj, self.x_norm_bind, self.v_bind, m, false);
            }
            if (self.hasActiveLora()) {
                _ = try self.encodeLoraSingle(f, l, .q_proj, self.x_norm_bind, self.q_bind, m, qsa.q_proj.k, qsa.q_proj.n, true);
                if (loop_step == 0) {
                    _ = try self.encodeLoraSingle(f, l, .k_proj, self.x_norm_bind, self.k_bind, m, qsa.k_proj.k, qsa.k_proj.n, true);
                    _ = try self.encodeLoraSingle(f, l, .v_proj, self.x_norm_bind, self.v_bind, m, qsa.v_proj.k, qsa.v_proj.n, true);
                }
            }

            // QK-Norm + YaRN + Interleaved 3D MRoPE: at `r = 0` write into `tree_k/tree_v`;
            // at `r >= 1` rotate `Q` in-place and route K/V output to scratch `k_bind/v_bind`
            // so `tree_k/tree_v` preserve `r = 0` K/V untouched.
            const mrope_rot: u32 = (self.config.mrope_section.section[0] + self.config.mrope_section.section[1] + self.config.mrope_section.section[2]) * 2;
            const eff_rot_dim: u32 = if (mrope_rot > 0 and mrope_rot <= self.config.head_dim) mrope_rot else self.config.head_dim;
            try self.hybrid_pipes.encodeQsaTreeRope(f, .{
                .q = self.q_bind,
                .k = self.k_bind,
                .v = self.v_bind,
                .q_norm = qsa.q_norm,
                .k_norm = qsa.k_norm,
                .positions_3d = self.pos3d_bind,
                .k_tree_out = if (loop_step == 0) tree_k else self.k_bind,
                .v_tree_out = if (loop_step == 0) tree_v else self.v_bind,
                .num_nodes = m,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .rotary_dim = eff_rot_dim,
                .mrope = self.config.mrope_section,
                .rms_eps = self.config.rms_norm_eps,
                .rope_theta = self.config.rope_theta,
                .yarn = self.config.yarn,
                .norm_dtype = qsa.qk_norm_dtype,
                .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
            }, true);
        }
    }
    {
        const f = try self.ensureFrame(frame_opt);
        const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = qsa.tree_k_off };
        const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = qsa.tree_v_off };

        // --- Isolation #3 (QSA G9): compute block indices at `r = 0`, reuse on `r >= 1` ---
        const reuse_idx = (loop_step >= 1);
        if (base_pos > 0) {
            if (reuse_idx) {
                self.loop_stats.qsa_index_reuses += 1;
            } else {
                self.loop_stats.qsa_index_computes += 1;
            }
        }
        const has_real_idx = (qsa.real_idx_qk_proj != null);
        if (has_real_idx) {
            try self.execQsaRealIdxPrepAndSelect(f, qsa, self.x_norm_bind, self.pos3d_bind, base_pos, m, false, loop_step, true);
        }
        const use_qsa_tiered = (qsa.supports_retire_q8 and self.retired_kv_pool != null);
        const qsa_kv_tiles_bind: ?metal.BufferBinding = if (base_pos == 0)
            null
        else if (use_qsa_tiered) blk: {
            const ret_toks: u64 = @as(u64, self.num_retired_chunks) * @as(u64, qsa.kv_ring.chunk_tokens);
            if (@as(u64, base_pos) <= ret_toks) break :blk null;
            break :blk metal.BufferBinding{
                .buffer = self.scratch_buf,
                .offset = qsa.full_tile_table_off + @as(u64, self.num_retired_chunks) * @sizeOf(attention.KvTilePair),
            };
        } else qsa.kv_ring.tileTableBinding(self.scratch_buf);
        const qsa_ret_pool_bind: ?metal.BufferBinding = if (use_qsa_tiered and self.num_retired_chunks > 0)
            self.retired_kv_pool.?.binding(self.scratch_buf)
        else
            null;
        try self.hybrid_pipes.encodeQsaAttention(f, .{
            .q = self.q_bind,
            .kv_tiles = qsa_kv_tiles_bind,
            .block_keys = .{ .buffer = self.scratch_buf, .offset = qsa.block_keys_off },
            .index_buf = &qsa.index_buf,
            .index_metal_buf = self.scratch_buf,
            .k_tree = tree_k,
            .v_tree = tree_v,
            .ancestor_masks = self.ancestor_masks_bind,
            .out = self.attn_out_bind,
            .retired_pool = qsa_ret_pool_bind,
            .retired_chunk_ids = if (qsa_ret_pool_bind != null) qsa.retired_ids_binding else null,
            .num_nodes = m,
            .num_q_heads = self.config.num_attention_heads,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .kv_len = base_pos,
            .window_size = qsa.kv_ring.window_size,
            .ring_capacity = qsa.kv_ring.ring_capacity,
            .chunk_tokens = qsa.kv_ring.chunk_tokens,
            .block_tokens = if (has_real_idx) qsa.idx_compress_ratio else self.config.qsa_block_size,
            .top_k_blocks = if (has_real_idx) qsa.idx_block_topk else self.config.qsa_top_k_blocks,
            .num_retired_chunks = if (qsa_ret_pool_bind != null) self.num_retired_chunks else 0,
            .retired_plane_stride_bytes = if (qsa_ret_pool_bind != null) self.retired_kv_pool.?.plane_stride_bytes else 0,
            .retired_chunk_stride_bytes = if (qsa_ret_pool_bind != null) self.retired_kv_pool.?.chunk_stride_bytes else 0,
            .reuse_block_indices = reuse_idx or has_real_idx,
        }, true);

        if (qsa.q_gate_proj) |qg_p| {
            if (!q_gate_hoisted) {
                try self.encodeLinearBatched(f, qg_p, self.x_norm_bind, self.gdn_z_bind, m, false);
            }
            if (self.hasActiveLoraFor(l, .gate_attn)) {
                _ = try self.encodeLoraSingle(f, l, .gate_attn, self.x_norm_bind, self.gdn_z_bind, m, qg_p.k, qg_p.n, true);
            }
            try self.hybrid_pipes.encodeG28MlaOutGate(f, .{
                .attn_out = self.attn_out_bind,
                .gate = self.gdn_z_bind,
                .num_rows = m,
                .num_heads = self.config.num_attention_heads,
                .v_head_dim = self.config.head_dim,
                .head_wise = false,
            }, true);
        }

        if (commit_kv) {
            var chain: [hybrid.MAX_TREE_NODES]u16 = undefined;
            for (0..m) |i| chain[i] = @intCast(i);
            try self.encodeQsaCommitAccepted(f, qsa, base_pos, chain[0..m], true);
        }
    }

    try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .o_proj, qsa.o_proj, self.attn_out_bind, self.attn_out_host, self.proj_out_bind, self.proj_out_host, m, true);
    if (self.hasActiveLoraFor(l, .o_proj)) {
        const f = try self.ensureFrame(frame_opt);
        _ = try self.encodeLoraSingle(f, l, .o_proj, self.attn_out_bind, self.proj_out_bind, m, qsa.o_proj.k, qsa.o_proj.n, true);
    }
}

pub fn execGqaAttention(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    gqa: GqaLayerWeights,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    commit_kv: bool,
) GraphStepError!void {
    const use_g26 = self.config.usesG26GlobalGqa() or gqa.sink_bias != null or
        gqa.k_head_dim != gqa.v_head_dim or gqa.rotary_dim != gqa.k_head_dim or gqa.k_head_dim > 128;
    const mrope_ms = self.config.mrope_section;
    const mrope_sum2 = (mrope_ms.section[0] + mrope_ms.section[1] + mrope_ms.section[2]) * 2;
    const eff_mrope: hybrid.MropeSection = if ((mrope_ms.section[1] > 0 or mrope_ms.section[2] > 0) and mrope_sum2 == gqa.rotary_dim)
        mrope_ms
    else
        hybrid.MropeSection.text1d(gqa.rotary_dim);

    if (loop_step == 0 and !self.hasActiveStepLora(l, loop_step, .q_proj)) {
        const f = try self.ensureFrame(frame_opt);
        try self.encodeQkvProj(f, gqa.q_proj, gqa.k_proj, gqa.v_proj, self.x_norm_bind, self.q_bind, self.k_bind, self.v_bind, m, .batched_gemv, true);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .q_proj, self.x_norm_bind, self.q_bind, m, gqa.q_proj.k, gqa.q_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .k_proj, self.x_norm_bind, self.k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .v_proj, self.x_norm_bind, self.v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
        }
        const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = gqa.tree_k_off };
        const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = gqa.tree_v_off };

        if (use_g26) {
            try self.hybrid_pipes.encodeG26QkNormRopeKv(f, .{
                .q = self.q_bind,
                .k = self.k_bind,
                .v = self.v_bind,
                .q_norm = gqa.q_norm,
                .k_norm = gqa.k_norm,
                .norm_dtype = gqa.qk_norm_dtype,
                .positions_3d = self.pos3d_bind,
                .k_out = tree_k,
                .v_out = tree_v,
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
                .kv_only = false,
                .write_to_tiles = false,
                .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                .rms_eps = self.config.rms_norm_eps,
                .rope_theta = self.config.rope_theta,
                .v_scale = self.config.attention_value_scale,
            }, true);
        } else {
            try self.attn_pipes.encodeTreeQkNormRope(f, .{
                .q = self.q_bind,
                .k = self.k_bind,
                .v = self.v_bind,
                .q_norm = gqa.q_norm,
                .k_norm = gqa.k_norm,
                .positions = self.positions_bind,
                .k_tree_out = tree_k,
                .v_tree_out = tree_v,
                .num_nodes = m,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .rms_eps = self.config.rms_norm_eps,
                .rope_theta = self.config.rope_theta,
                .norm_dtype = gqa.qk_norm_dtype,
            }, true);
        }
    } else {
        try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .q_proj, gqa.q_proj, self.x_norm_bind, self.x_norm_host, self.q_bind, self.q_host, m, true);
        {
            const f = try self.ensureFrame(frame_opt);
            const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = gqa.tree_k_off };
            const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = gqa.tree_v_off };

            // Shared r=0 KV across recurrent passes (`LoopLM` KV sharing, ADR-0019):
            // compute `K, V` once at `r = 0` into `tree_k/tree_v` and reuse on `r >= 1`
            // so parallel `prefill` / `verifyTree(M > 1)` matches serial `stepDecode(M = 1)` bit-for-bit.
            if (loop_step == 0) {
                try self.encodeLinearBatched(f, gqa.k_proj, self.x_norm_bind, self.k_bind, m, false);
                try self.encodeLinearBatched(f, gqa.v_proj, self.x_norm_bind, self.v_bind, m, false);
            }
            if (self.hasActiveLora()) {
                _ = try self.encodeLoraSingle(f, l, .q_proj, self.x_norm_bind, self.q_bind, m, gqa.q_proj.k, gqa.q_proj.n, true);
                if (loop_step == 0) {
                    _ = try self.encodeLoraSingle(f, l, .k_proj, self.x_norm_bind, self.k_bind, m, gqa.k_proj.k, gqa.k_proj.n, true);
                    _ = try self.encodeLoraSingle(f, l, .v_proj, self.x_norm_bind, self.v_bind, m, gqa.v_proj.k, gqa.v_proj.n, true);
                }
            }

            if (use_g26) {
                try self.hybrid_pipes.encodeG26QkNormRopeKv(f, .{
                    .q = self.q_bind,
                    .k = self.k_bind,
                    .v = self.v_bind,
                    .q_norm = gqa.q_norm,
                    .k_norm = gqa.k_norm,
                    .norm_dtype = gqa.qk_norm_dtype,
                    .positions_3d = self.pos3d_bind,
                    .k_out = if (loop_step == 0) tree_k else self.k_bind,
                    .v_out = if (loop_step == 0) tree_v else self.v_bind,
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
                    .kv_only = false,
                    .write_to_tiles = false,
                    .qk_norm_unit_offset = self.config.rmsnorm_unit_offset,
                    .rms_eps = self.config.rms_norm_eps,
                    .rope_theta = self.config.rope_theta,
                    .v_scale = self.config.attention_value_scale,
                }, true);
            } else {
                try self.attn_pipes.encodeTreeQkNormRope(f, .{
                    .q = self.q_bind,
                    .k = self.k_bind,
                    .v = self.v_bind,
                    .q_norm = gqa.q_norm,
                    .k_norm = gqa.k_norm,
                    .positions = self.positions_bind,
                    .k_tree_out = if (loop_step == 0) tree_k else self.k_bind,
                    .v_tree_out = if (loop_step == 0) tree_v else self.v_bind,
                    .num_nodes = m,
                    .num_q_heads = self.config.num_attention_heads,
                    .num_kv_heads = self.config.num_key_value_heads,
                    .head_dim = self.config.head_dim,
                    .rms_eps = self.config.rms_norm_eps,
                    .rope_theta = self.config.rope_theta,
                    .norm_dtype = gqa.qk_norm_dtype,
                }, true);
            }
        }
    }
    {
        const f = try self.ensureFrame(frame_opt);
        const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = gqa.tree_k_off };
        const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = gqa.tree_v_off };

        if (use_g26) {
            const has_ret = (self.num_retired_chunks > 0 and base_pos > 0 and self.retired_kv_pool != null);
            const ret_toks: u64 = @as(u64, self.num_retired_chunks) * @as(u64, self.chunk_tokens);
            try self.attn_pipes.encodeG26GqaAttn(f, .{
                .q = self.q_bind,
                .kv_tiles = if (base_pos > 0 and (!has_ret or @as(u64, base_pos) > ret_toks)) gqa.kv_tiles_binding else null,
                .k_tree = tree_k,
                .v_tree = tree_v,
                .ancestor_masks = self.ancestor_masks_bind,
                .sink_bias = gqa.sink_bias,
                .sink_dtype = @backingInt(gqa.sink_bias_dtype),
                .retired_pool = if (has_ret) self.retired_kv_pool.?.binding(self.scratch_buf) else null,
                .retired_chunk_ids = if (has_ret) gqa.retired_ids_binding else null,
                .out = self.attn_out_bind,
                .scratch = self.gqa_scratch_bind,
                .max_splits = attention.MAX_SPLITS,
                .num_nodes = m,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .k_head_dim = gqa.k_head_dim,
                .v_head_dim = gqa.v_head_dim,
                .base_pos = base_pos,
                .chunk_tokens = self.chunk_tokens,
                .num_retired_chunks = if (has_ret) self.num_retired_chunks else 0,
                .retired_plane_stride_bytes = if (has_ret) self.retired_kv_pool.?.plane_stride_bytes else 0,
                .retired_chunk_stride_bytes = if (has_ret) self.retired_kv_pool.?.chunk_stride_bytes else 0,
            }, true);
        } else if (self.num_retired_chunks > 0 and base_pos > 0 and self.retired_kv_pool != null) {
            const rpool = self.retired_kv_pool.?;
            const ret_toks: u64 = @as(u64, self.num_retired_chunks) * @as(u64, self.chunk_tokens);
            try self.attn_pipes.encodeGqaTieredTreeVerifyAttn(f, .{
                .q = self.q_bind,
                .kv_tiles = if (@as(u64, base_pos) > ret_toks) gqa.kv_tiles_binding else null,
                .retired_pool = rpool.binding(self.scratch_buf),
                .retired_chunk_ids = gqa.retired_ids_binding,
                .base_pos = base_pos,
                .k_tree = tree_k,
                .v_tree = tree_v,
                .ancestor_masks = self.ancestor_masks_bind,
                .out = self.attn_out_bind,
                .scratch = self.gqa_scratch_bind,
                .max_splits = attention.MAX_SPLITS,
                .num_nodes = m,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .chunk_tokens = self.chunk_tokens,
                .num_retired_chunks = self.num_retired_chunks,
                .retired_plane_stride_bytes = rpool.plane_stride_bytes,
                .retired_chunk_stride_bytes = rpool.chunk_stride_bytes,
            }, true);
        } else {
            try self.attn_pipes.encodeGqaTreeVerifyAttn(f, .{
                .q = self.q_bind,
                .kv_tiles = if (base_pos > 0) gqa.kv_tiles_binding else null,
                .base_pos = base_pos,
                .k_tree = tree_k,
                .v_tree = tree_v,
                .ancestor_masks = self.ancestor_masks_bind,
                .out = self.attn_out_bind,
                .scratch = self.gqa_scratch_bind,
                .max_splits = attention.MAX_SPLITS,
                .num_nodes = m,
                .num_q_heads = self.config.num_attention_heads,
                .num_kv_heads = self.config.num_key_value_heads,
                .head_dim = self.config.head_dim,
                .chunk_tokens = self.chunk_tokens,
            }, true);
        }

        if (gqa.q_gate_proj) |qgp| {
            try self.encodeLinearBatched(f, qgp, self.x_norm_bind, self.gdn_z_bind, m, true);
            if (self.hasActiveLora()) {
                _ = try self.encodeLoraSingle(f, l, .gate_attn, self.x_norm_bind, self.gdn_z_bind, m, qgp.k, qgp.n, true);
            }
            try self.attn_pipes.encodeMulSigmoidF16(f, .{
                .out = self.attn_out_bind,
                .gate = self.gdn_z_bind,
                .count = m * self.config.globalAttnOutDim(),
            }, true);
        }

        if (commit_kv) {
            var chain: [hybrid.MAX_TREE_NODES]u16 = undefined;
            for (0..m) |i| chain[i] = @intCast(i);
            try self.encodeGqaCommitAccepted(f, gqa, base_pos, chain[0..m], true);
        }
    }

    try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .o_proj, gqa.o_proj, self.attn_out_bind, self.attn_out_host, self.proj_out_bind, self.proj_out_host, m, true);
    if (self.hasActiveLoraFor(l, .o_proj)) {
        const f = try self.ensureFrame(frame_opt);
        _ = try self.encodeLoraSingle(f, l, .o_proj, self.attn_out_bind, self.proj_out_bind, m, gqa.o_proj.k, gqa.o_proj.n, true);
    }
}

pub fn execSwaAttention(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    swa: *const SwaLayerWeights,
    base_pos: u32,
    m: u32,
    loop_step: u32,
    commit_kv: bool,
) GraphStepError!void {
    const mrope_ms = self.config.mrope_section;
    const mrope_sum2 = (mrope_ms.section[0] + mrope_ms.section[1] + mrope_ms.section[2]) * 2;
    const eff_mrope: hybrid.MropeSection = if ((mrope_ms.section[1] > 0 or mrope_ms.section[2] > 0) and mrope_sum2 == swa.rotary_dim)
        mrope_ms
    else
        hybrid.MropeSection.text1d(swa.rotary_dim);
    const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = swa.tree_k_off };
    const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = swa.tree_v_off };

    if (loop_step == 0 and !self.hasActiveStepLora(l, loop_step, .q_proj)) {
        const f = try self.ensureFrame(frame_opt);
        try self.encodeQkvProj(f, swa.q_proj, swa.k_proj, swa.v_proj, self.x_norm_bind, self.q_bind, self.k_bind, self.v_bind, m, .batched_gemv, true);
        if (self.hasActiveLora()) {
            _ = try self.encodeLoraSingle(f, l, .q_proj, self.x_norm_bind, self.q_bind, m, swa.q_proj.k, swa.q_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .k_proj, self.x_norm_bind, self.k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
            _ = try self.encodeLoraSingle(f, l, .v_proj, self.x_norm_bind, self.v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
        }
        try self.hybrid_pipes.encodeG26QkNormRopeKv(f, .{
            .q = self.q_bind,
            .k = self.k_bind,
            .v = self.v_bind,
            .q_norm = swa.q_norm,
            .k_norm = swa.k_norm,
            .norm_dtype = swa.qk_norm_dtype,
            .positions_3d = self.pos3d_bind,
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
    } else {
        try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .q_proj, swa.q_proj, self.x_norm_bind, self.x_norm_host, self.q_bind, self.q_host, m, true);
        {
            const f = try self.ensureFrame(frame_opt);
            if (loop_step == 0) {
                try self.encodeLinearBatched(f, swa.k_proj, self.x_norm_bind, self.k_bind, m, false);
                try self.encodeLinearBatched(f, swa.v_proj, self.x_norm_bind, self.v_bind, m, false);
            }
            if (self.hasActiveLora()) {
                _ = try self.encodeLoraSingle(f, l, .q_proj, self.x_norm_bind, self.q_bind, m, swa.q_proj.k, swa.q_proj.n, true);
                if (loop_step == 0) {
                    _ = try self.encodeLoraSingle(f, l, .k_proj, self.x_norm_bind, self.k_bind, m, swa.k_proj.k, swa.k_proj.n, true);
                    _ = try self.encodeLoraSingle(f, l, .v_proj, self.x_norm_bind, self.v_bind, m, swa.v_proj.k, swa.v_proj.n, true);
                }
            }
            try self.hybrid_pipes.encodeG26QkNormRopeKv(f, .{
                .q = self.q_bind,
                .k = self.k_bind,
                .v = self.v_bind,
                .q_norm = swa.q_norm,
                .k_norm = swa.k_norm,
                .norm_dtype = swa.qk_norm_dtype,
                .positions_3d = self.pos3d_bind,
                .k_out = if (loop_step == 0) tree_k else self.k_bind,
                .v_out = if (loop_step == 0) tree_v else self.v_bind,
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
    }
    {
        const f = try self.ensureFrame(frame_opt);
        try self.hybrid_pipes.encodeG26SwaAttn(f, .{
            .q = self.q_bind,
            .kv_tiles = if (base_pos > 0) swa.kv_ring.tileTableBinding(self.scratch_buf) else null,
            .k_extra = tree_k,
            .v_extra = tree_v,
            .ancestor_masks = self.ancestor_masks_bind,
            .node_positions = self.positions_bind,
            .sink_bias = swa.sink_bias,
            .sink_dtype = swa.sink_bias_dtype,
            .out = self.attn_out_bind,
            .num_q = m,
            .q_start_pos = base_pos,
            .kv_len = base_pos,
            .num_q_heads = swa.num_q_heads,
            .num_kv_heads = swa.num_kv_heads,
            .k_head_dim = swa.k_head_dim,
            .v_head_dim = swa.v_head_dim,
            .window_size = swa.kv_ring.window_size,
            .ring_capacity = swa.kv_ring.ring_capacity,
            .chunk_tokens = swa.kv_ring.chunk_tokens,
            .is_prefill = false,
        }, true);
        if (commit_kv) {
            var chain: [hybrid.MAX_TREE_NODES]u16 = undefined;
            for (0..m) |i| chain[i] = @intCast(i);
            try self.encodeSwaCommitAccepted(f, swa, base_pos, chain[0..m], true);
        }
    }

    try self.execLinearWithOptionalStepLora(frame_opt, l, loop_step, .o_proj, swa.o_proj, self.attn_out_bind, self.attn_out_host, self.proj_out_bind, self.proj_out_host, m, true);
    if (self.hasActiveLoraFor(l, .o_proj)) {
        const f = try self.ensureFrame(frame_opt);
        _ = try self.encodeLoraSingle(f, l, .o_proj, self.attn_out_bind, self.proj_out_bind, m, swa.o_proj.k, swa.o_proj.n, true);
    }
}

pub fn execMoeFfn(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    layer: *GraphLayerWeights,
    m: u32,
    loop_step: u32,
) GraphStepError!void {
    const h = self.config.hidden_size;
    var layer_ws = self.moe_ws.?;
    layer_ws.schedule_header_off = self.layer_sched_hdr_off + @as(u64, @intCast(l)) * 64;
    layer_ws.schedule_header = @ptrCast(@alignCast(self.layer_sched_hdr_raw.ptr + l * 64));
    // `--dump-router-trace` (`qwen4`/non-`M82`): redirect the router kernel's
    // top-k output into this layer's own 64 B slot so the routing decision
    // survives across layers until frame completion. `m == 1` only — tree
    // verification (`m > 1`) keeps the shared scratch because a per-layer
    // slot cannot hold `tok`-strided rows, and trace capture targets decode
    // steps anyway. Offset and host view move together: every downstream
    // consumer reads through `layer_ws`, so the redirect is transparent.
    if (self.router_trace_enabled and self.m82 == null and m == 1 and l < self.config.num_hidden_layers) {
        layer_ws.scratch_topk_experts_off = self.router_trace_off + @as(u64, @intCast(l)) * 64;
        layer_ws.scratch_topk_experts = self.router_trace_host[l * moe.MAX_TOP_K ..][0..moe.MAX_TOP_K];
        self.router_trace_valid[l] = true;
    }

    // `bench-a2` cross-layer predictor validation: snapshot this layer's MoE
    // router input (`x_norm` row 0, fp16) into its own capture slot before any
    // downstream dispatch can overwrite `x_norm`. `m == 1` decode only, same
    // capture discipline as `--dump-router-trace`; offline harness feature.
    if (self.hidden_capture_enabled and self.m82 == null and m == 1 and l < self.config.num_hidden_layers) {
        const f = try self.ensureFrame(frame_opt);
        try self.moe_pipes.encodeCopyStrided(f, .{
            .src = self.x_norm_bind,
            .dst = .{ .buffer = self.scratch_buf, .offset = self.hidden_capture_off + @as(u64, @intCast(l)) * @as(u64, h) * @sizeOf(f16) },
            .num_rows = 1,
            .copy_cols = h,
            .src_stride = h,
            .dst_stride = h,
        }, true);
        self.hidden_capture_valid[l] = true;
    }

    const router_src: moe.RouterSource = if (layer.router_quant_dtype) |rqd| .{
        .quant_weights = .{
            .qweight = layer.router_binding,
            .scale_bias = layer.router_scale_bias.?,
            .bits = switch (rqd) {
                .q2_affine => .q2,
                .q3_affine => .q3,
                .q4_affine => .q4,
                else => return error.InvalidConfig,
            },
        },
    } else .{
        .weights = .{
            .binding = layer.router_binding,
            .dtype = layer.router_dtype,
        },
    };

    // Residual target: for 4-branch GR / Mega-mHC, write FFN delta into `proj_out_bind` (zero residual)
    // and feed into `applyFfnResidual`; for single-stream, fuse `x + ffn` directly into `x_bind`.
    const layer_top_k: u32 = self.config.layerTopK(l);
    const needs_proj_out = (self.gr_arena != null or self.mhc_arena != null or self.has_qwen4_hc);
    const moe_residual: ?metal.BufferBinding = if (needs_proj_out) null else self.x_bind;
    const moe_out: metal.BufferBinding = if (needs_proj_out) self.proj_out_bind else self.x_bind;

    // --- M7 X2/X3 Multi-Mac Expert-Parallel Cluster path (overlapped remote RPC + local eval) ---
    if (layer.has_remote_experts and self.cluster_coordinator != null) {
        if (loop_step >= 1) {
            self.loop_stats.moe_r_ge1_pinned_routes += 1;
        }
        try self.execClusterMoeFfn(
            frame_opt,
            l,
            layer,
            &layer_ws,
            router_src,
            self.x_norm_bind,
            self.x_norm_host,
            self.proj_out_bind,
            self.proj_out_host,
            self.x_bind,
            m,
            layer_top_k,
            needs_proj_out,
        );
        if (self.imatrix_collector) |ic| {
            try self.flushFrame(frame_opt);
            ic.recordFfnIn(l, self.x_norm_host, m);
        }
        if (needs_proj_out) {
            try self.applyFfnResidual(frame_opt, l, m, h);
        }
        return;
    }

    // --- Isolation #4 (MoE G7, C5): cold-expert resolution on `r = 0`, pinned-only routing on `r >= 1` ---
    if (layer.has_cold_experts and self.cold_rt != null) {
        const crt = self.cold_rt.?;
        const logits_bind: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = layer_ws.router_logits_off };
        // 1. Run router projection on GPU and read `router_logits`.
        {
            const f = try self.ensureFrame(frame_opt);
            switch (router_src) {
                .weights => |w| try self.moe_pipes.encodeRouterProj(f, w.dtype, .{
                    .x = self.x_norm_bind,
                    .router_weights = w.binding,
                    .logits = logits_bind,
                    .m = m,
                    .num_experts = self.config.num_experts,
                    .hidden_size = h,
                }, true),
                .quant_weights => |qw| try self.moe_pipes.encodeRouterProjQuant(f, qw.bits, .{
                    .x = self.x_norm_bind,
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
                            .x = self.x_norm_bind,
                            .qweight = qfr.qweight,
                            .params = qfr.params,
                            .y = logits_bind,
                            .n = self.config.num_experts,
                            .k = h,
                            .tensor_scale_per_row = qfr.tensor_scale_per_row,
                        }, true);
                    } else {
                        try qfr.qf_pipes.encodeGemvBatch(f, qfr.dtype, qfr.group_size, .{
                            .x = self.x_norm_bind,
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
        }
        // P3.1: Only flush before RouteTopK when `loop_step >= 1` needs CPU masking of
        // `router_logits`; on `loop_step == 0`, keep RouterProj + RouteTopK in the SAME
        // Metal 4 frame with an explicit compute barrier (`route_barrier = true`)!
        if (loop_step >= 1) {
            try self.flushFrame(frame_opt);
        }

        const n_exp: usize = self.config.num_experts;
        const top_k: usize = layer_top_k;
        const max_top_k: usize = self.config.maxLayerTopK();
        const max_m: usize = self.max_tree_nodes;
        const before_misses = if (loop_step >= 1) crt.expert_cache.stats.sync_misses else 0;
        if (loop_step >= 1) {
            for (0..m) |tok| {
                const row = layer_ws.router_logits[tok * n_exp ..][0..n_exp];
                const r0_ids = crt.r0_selected[(l * max_m + tok) * max_top_k ..][0..top_k];
                var allowed_count: usize = 0;
                for (0..n_exp) |eid| {
                    const allow = switch (crt.expert_cache.residencyState(@intCast(l), @intCast(eid))) {
                        .hot => true,
                        .cached_ready => blk: {
                            var own = false;
                            for (r0_ids) |rid| {
                                if (rid == eid) {
                                    own = true;
                                    break;
                                }
                            }
                            break :blk own;
                        },
                        else => false,
                    };
                    if (allow) {
                        allowed_count += 1;
                    } else {
                        row[eid] = -std.math.inf(f32);
                    }
                }
                if (allowed_count < top_k) {
                    for (0..n_exp) |eid| {
                        if (row[eid] == -std.math.inf(f32) and crt.expert_cache.isResident(@intCast(l), @intCast(eid))) {
                            row[eid] = -1.0e30;
                            allowed_count += 1;
                            if (allowed_count >= top_k) break;
                        }
                    }
                }
            }
            self.loop_stats.moe_r_ge1_pinned_routes += 1;
        }

        // 2. Run top-k CSR schedule on GPU (`ami_moe_route_topk` or `ami_moe_route_topk_sigmoid`), then pin active experts.
        {
            const f = try self.ensureFrame(frame_opt);
            const route_barrier = (loop_step == 0);
            const router_is_f16 = (router_src == .quant_format);
            const route_logits_dt: moe.LogitsDType = if (router_is_f16) .f16 else .f32;
            if (self.config.moe_scoring_sigmoid or self.config.moe_scoring_sqrtsoftplus or layer.router_bias != null) {
                const use_bkt = layer.is_hetero_moe and layer.expert_dtypes_binding != null;
                const active_bias = if (self.ds_active_multimodal and layer.router_bias_vl != null) layer.router_bias_vl else layer.router_bias;
                const active_bias_dt = if (self.ds_active_multimodal and layer.router_bias_vl != null) layer.router_bias_vl_dtype else layer.router_bias_dtype;
                try self.hybrid_pipes.encodeG26MoeRouteSigmoid(f, .{
                    .logits = logits_bind,
                    .logits_f16 = router_is_f16,
                    .bias = active_bias,
                    .bias_dtype = active_bias_dt,
                    .sched_hdr = .{ .buffer = self.scratch_buf, .offset = layer_ws.schedule_header_off },
                    .unique_experts = .{ .buffer = self.scratch_buf, .offset = layer_ws.unique_experts_off },
                    .expert_token_offsets = .{ .buffer = self.scratch_buf, .offset = layer_ws.expert_token_offsets_off },
                    .token_indices = .{ .buffer = self.scratch_buf, .offset = layer_ws.token_indices_off },
                    .routing_weights = .{ .buffer = self.scratch_buf, .offset = layer_ws.routing_weights_off },
                    .slot_k_indices = .{ .buffer = self.scratch_buf, .offset = layer_ws.slot_k_indices_off },
                    .scratch_topk_experts = .{ .buffer = self.scratch_buf, .offset = layer_ws.scratch_topk_experts_off },
                    .scratch_topk_weights = .{ .buffer = self.scratch_buf, .offset = layer_ws.scratch_topk_weights_off },
                    .expert_schemes = if (use_bkt) layer.expert_dtypes_binding else null,
                    .bucket_headers = if (use_bkt) .{ .buffer = self.scratch_buf, .offset = layer_ws.bucket_headers_off } else null,
                    .bucket_unique_experts = if (use_bkt) .{ .buffer = self.scratch_buf, .offset = layer_ws.bucket_unique_experts_off } else null,
                    .bucket_expert_token_offsets = if (use_bkt) .{ .buffer = self.scratch_buf, .offset = layer_ws.bucket_expert_token_offsets_off } else null,
                    .is_bucketed = use_bkt,
                    .bucket_unique_stride = layer_ws.bucket_unique_stride_u32,
                    .bucket_offsets_stride = layer_ws.bucket_offsets_stride_u32,
                    .m = m,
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
                }, route_barrier);
            } else if (layer.is_hetero_moe and layer.expert_dtypes_binding != null) {
                try self.moe_pipes.encodeRouteTopKBucketed(f, route_logits_dt, .{
                    .logits = logits_bind,
                    .expert_schemes = layer.expert_dtypes_binding.?,
                    .workspace = &layer_ws,
                    .workspace_buf = self.scratch_buf,
                    .m = m,
                    .num_experts = self.config.num_experts,
                    .top_k = layer_top_k,
                    .norm_topk_prob = self.config.norm_topk_prob,
                    .hidden_size = h,
                    .intermediate_size = self.config.moe_intermediate_size,
                }, route_barrier);
            } else {
                try self.moe_pipes.encodeRouteTopK(f, route_logits_dt, .{
                    .logits = logits_bind,
                    .workspace = &layer_ws,
                    .workspace_buf = self.scratch_buf,
                    .m = m,
                    .num_experts = self.config.num_experts,
                    .top_k = layer_top_k,
                    .norm_topk_prob = self.config.norm_topk_prob,
                }, route_barrier);
            }
        }
        try self.flushFrame(frame_opt);
        if (self.imatrix_collector) |ic| {
            ic.recordFfnIn(l, self.x_norm_host, m);
        }

        // `A2` ANE cross-layer expert predictor (ADR-0030 pending item 2):
        // at this point `x_norm_host` row 0 — this layer's exact MoE router
        // input — is host-valid. Submit it for async cross-layer prediction;
        // the matching drain happens at the END of this same layer (after the
        // FFN dispatch encode below), which is the only timing that gives
        // delta-1 candidates a useful lead: the ANE overlaps this layer's
        // expert execution, and the prefetches overlap the next layer's
        // attention phase before that layer's expert demand. Decode-only
        // (`m == 1`, `loop_step == 0`): prefill chunks and pinned-routing
        // loop steps neither need nor support prediction.
        //
        // When the learned `.xlp` artifact is active the prediction is
        // instead computed synchronously here on the CPU (~40 µs/layer
        // measured at bottleneck 128 / hidden 2048): the input is already
        // host-valid at this rendezvous, so inline execution maximizes the
        // NVMe prefetch lead time at negligible cost, and no drain is needed.
        if (loop_step == 0 and m == 1) {
            if (crt.xlp != null) {
                // The trained artifact consumes the GPU-copied per-layer
                // snapshot of the exact pre-routing `x_norm` — the same
                // tensor the capture harness trains on — rather than
                // `x_norm_host` row 0 at this flush point. `x_norm` may be
                // overwritten in-place by post-routing work inside the still
                // open frame (the raw-linear ANE path tolerates this because
                // cross-layer hidden similarity dominates its scoring; a
                // trained per-layer MLP does not). The copy is encoded before
                // the router kernel in the same frame, so the flush below
                // makes it host-valid by the same completion guarantee.
                const xlp_in: []const f16 = if (self.hidden_capture_enabled)
                    self.hidden_capture_host[l * h ..][0..h]
                else
                    self.x_norm_host[0..h];
                try graph_predictor.runXlpAdmission(crt, xlp_in, l, self.config.num_hidden_layers);
            } else if (crt.ane_predictor != null and l + 1 < self.config.num_hidden_layers) {
                if (crt.ane_inflight) {
                    try drainPendingAne(self, false, false, @intCast(l), false);
                }
                if (crt.ane_gate.shouldSubmit()) {
                    try graph_predictor.submitAnePredictionForStep(
                        crt,
                        self.x_norm_host[0..h],
                        l,
                        self.config.num_hidden_layers,
                        m,
                        self.decode_step_gen,
                    );
                    self.decode_phase_timings.ane_active_layers += 1;
                } else {
                    self.decode_phase_timings.ane_bypass_layers += 1;
                }
            }
        }

        if (loop_step == 0) {
            for (0..m) |tok| {
                const dst = crt.r0_selected[(l * max_m + tok) * max_top_k ..][0..top_k];
                const src = layer_ws.scratch_topk_experts[tok * top_k ..][0..top_k];
                for (0..top_k) |k| {
                    dst[k] = @intCast(src[k]);
                }
            }
        }

        const ed_opt: ?[]const quant.WeightDType = if (layer.is_hetero_moe and layer.expert_dtypes_host.len >= n_exp)
            layer.expert_dtypes_host
        else
            null;
        if (self.cold_expert_min_weight > 0.0) {
            var ws_mut = layer_ws;
            _ = crt.expert_cache.filterColdTailWorkspace(
                @intCast(l),
                &ws_mut,
                m,
                layer_top_k,
                h,
                self.config.norm_topk_prob,
                self.cold_expert_min_weight,
                ed_opt,
            );
        }

        const num_unique: usize = layer_ws.schedule_header.num_unique_experts;
        const observe_ane_layer = (loop_step == 0 and m == 1 and crt.xlp == null and crt.ane_predictor != null);
        const before_layer_hits: u64 = if (observe_ane_layer)
            crt.expert_cache.stats.cache_hits + crt.expert_cache.stats.prefetch_hits
        else
            0;
        const before_layer_misses: u64 = if (observe_ane_layer) crt.expert_cache.stats.sync_misses else 0;

        var moe_args: moe.MoELayerArgs = .{
            .x = self.x_norm_bind,
            .router = .{ .logits = .{ .binding = logits_bind, .dtype = .f32 } },
            .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
            .expert_table = layer.expert_table,
            .workspace = &layer_ws,
            .workspace_buf = self.scratch_buf,
            .residual = moe_residual,
            .out = moe_out,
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
            .skip_routing = true,
        };
        if (moe_args.swiglu_limit == 0.0) {
            moe_args.swiglu_limit = self.config.swiglu_limit;
        }
        const use_bkt = layer.is_hetero_moe and layer.expert_dtypes_binding != null;

        var executed_two_stage = false;
        var acquired_cold_pins = false;
        var handled_imatrix_subwindows = false;
        if (num_unique > 0) {
            if (self.pending_async_frame_sig != 0) {
                try self.flushFrame(frame_opt);
            }
            if (self.serial_disk_cache) |disk_cache| disk_cache.enterDecodeCriticalRead();
            defer if (self.serial_disk_cache) |disk_cache| disk_cache.exitDecodeCriticalRead();
            const begin_t0 = monotonicNowNs();
            const batch_opt = crt.expert_cache.beginAcquireLayerBatch(
                @intCast(l),
                layer_ws.unique_experts[0..num_unique],
                layer_ws.expert_token_offsets[0 .. num_unique + 1],
                layer.expert_table_host,
            ) catch |err| blk_acq: {
                if (err == error.NoEvictableSlot and self.imatrix_collector != null and num_unique > 1) {
                    try execColdMoeSubWindowsForImatrix(
                        self,
                        frame_opt,
                        l,
                        layer,
                        &layer_ws,
                        moe_args,
                        m,
                        layer_top_k,
                        num_unique,
                        use_bkt,
                        ed_opt,
                        self.imatrix_collector.?,
                    );
                    handled_imatrix_subwindows = true;
                    break :blk_acq null;
                }
                return err;
            };
            if (batch_opt) |batch_val| {
                var batch = batch_val;
                // CRITICAL SAFETY #2: arm `pending_frame_pins` BEFORE Stage 1 encodes
                // or `finishAcquireLayerBatch` runs so `runForwardInternalEx`'s `errdefer`
                // always runs `waitIdleBestEffort()` first and `releasePendingColdPins()` second.
                crt.pending_frame_pins = true;
                acquired_cold_pins = true;
                var acq_elapsed_ns: u64 = 0;
                if (begin_t0) |s| {
                    if (monotonicNowNs()) |e| {
                        acq_elapsed_ns += (e -| s);
                    }
                }

                // `M9.15` (`G31`, `C5`) profitability & safety gate: enter two-stage
                // async MoE overlap iff enabled, r=0, pending cold reads exist and
                // were all submitted (`expert_table_host` is read-only across
                // `finishAcquireLayerBatch`), at least 1 expert is already resident,
                // and `partitionTwoStageCpu` succeeds without touching `layer_sched_hdr_raw[l]`.
                // Disabled during offline `imatrix` collection so all routed experts stay in one CSR view.
                const can_try_two_stage = self.enable_two_stage_moe_overlap and
                    self.imatrix_collector == null and
                    loop_step == 0 and
                    batch.hasPending() and
                    batch.allSubmitted() and
                    batch.resident_count > 0 and
                    (!use_bkt or ed_opt != null);

                const part_opt: ?moe.TwoStagePartition = if (can_try_two_stage)
                    layer_ws.partitionTwoStageCpu(batch.resident_mask[0..n_exp], ed_opt)
                else
                    null;

                if (part_opt) |part_val| {
                    var part = part_val;
                    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
                    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
                    var multi_args: moe.MoELayerMultiFormatArgs = .{
                        .base = moe_args,
                        .is_heterogeneous = use_bkt,
                        .expert_schemes = if (use_bkt) layer.expert_dtypes_binding else null,
                        .scheme_counts = layer.expert_scheme_counts,
                        .scheme_descs = layer.expert_scheme_descs,
                        .qf_pipes = qf_ptr,
                        .act_quant_policy = self.act_quant_policy,
                        .act_scratch = act_b,
                        .act_scratch_bytes = self.act_quant_bytes,
                        .shared_expert_amf_dtype = layer.shared_expert_amf_dtype,
                        .shared_expert_group_size = layer.shared_expert_group_size,
                        .shared_expert_tensor_scale_per_row = layer.shared_expert_tensor_scale_per_row,
                        .shared_expert_up_amf_dtype = layer.shared_expert_up_amf_dtype,
                        .shared_expert_up_group_size = layer.shared_expert_up_group_size,
                        .shared_expert_up_tensor_scale_per_row = layer.shared_expert_up_tensor_scale_per_row,
                        .shared_expert_down_amf_dtype = layer.shared_expert_down_amf_dtype,
                        .shared_expert_down_group_size = layer.shared_expert_down_group_size,
                        .shared_expert_down_tensor_scale_per_row = layer.shared_expert_down_tensor_scale_per_row,
                    };
                    const se_needs_qf = moe.MoePipelines.sharedExpertNeedsQuantFormats(multi_args);
                    const default_shared_dt: quant.WeightDType = if (layer.uses_quant_formats_moe or
                        self.act_quant_policy.isEnabled() or
                        se_needs_qf or
                        self.config.moe_scoring_sigmoid or
                        self.config.moe_scoring_sqrtsoftplus or
                        layer.router_bias != null)
                        dequant.legacyWeightDTypeForAmf(layer.expert_scheme_descs[0].gate_up_dtype)
                    else if (layer.is_hetero_moe)
                        .q4_affine
                    else
                        layer.expert_weight_dtype;

                    var stage1_args = moe_args;
                    stage1_args.workspace = &part.stage1_ws;
                    const do_shared_pre = moe.MoePipelines.canSplitSharedExpertPreReduce(stage1_args, se_needs_qf);

                    // Stage 1 (open Metal 4 frame slot 0): optional 0-ULP shared-expert
                    // pre-reduce + resident routed GateUp/DownProj, then async non-blocking
                    // commit so Stage-1 GPU executes concurrently with Stage-2 NVMe I/O.
                    {
                        const f1 = try self.ensureFrame(frame_opt);
                        self.open_frame_has_cold_pins = true;
                        if (do_shared_pre) {
                            try self.moe_pipes.encodeSharedExpertPreReduce(f1, stage1_args, default_shared_dt, false);
                        }
                        try self.encodeMoERoutedDownOnlyDispatch(f1, layer, stage1_args, false);
                    }
                    try commitAsyncFrame(self, frame_opt);

                    // Overlap window (CPU / NVMe parallel with Stage-1 GPU):
                    // Do NOT call `drainPendingAne` before `finishAcquireLayerBatch`
                    // (prevents `ExpertCache` re-entrancy and E-core contention with
                    // Layer `l` critical-path demand reads).
                    const fin_t0 = monotonicNowNs();
                    try crt.expert_cache.finishAcquireLayerBatch(&batch, layer.expert_table_host);
                    var fin_elapsed_ns: u64 = 0;
                    if (fin_t0) |s| {
                        if (monotonicNowNs()) |e| {
                            fin_elapsed_ns = e -| s;
                        }
                    }
                    acq_elapsed_ns += fin_elapsed_ns;
                    self.decode_phase_timings.acquire_cold_ns += acq_elapsed_ns;
                    self.decode_phase_timings.acquire_cold_count += 1;
                    self.decode_phase_timings.two_stage_moe_overlaps += 1;
                    self.decode_phase_timings.two_stage_moe_wait_ns += fin_elapsed_ns;

                    // `M9.13.1` (`A4`): deterministic `AneAutoGate` delta observation and
                    // non-blocking `tryPollAsync` after `finishAcquireLayerBatch`.
                    if (observe_ane_layer) {
                        const after_layer_hits = crt.expert_cache.stats.cache_hits + crt.expert_cache.stats.prefetch_hits;
                        const d_hits = after_layer_hits -| before_layer_hits;
                        const d_misses = crt.expert_cache.stats.sync_misses -| before_layer_misses;
                        if (crt.ane_gate.observeLayerDelta(d_hits, d_misses)) {
                            self.decode_phase_timings.ane_bypass_transitions += 1;
                        }
                        if (crt.ane_inflight) {
                            try drainPendingAne(self, true, false, @intCast(l + 1), true);
                        }
                    }

                    // Stage 2 (open Metal 4 frame slot 1 with automatic `needs_queue_barrier`):
                    // newly loaded pending experts -> FP32 reduce -> optional shared down accum.
                    // Leaves slot 1 open into `applyFfnResidual` (`HcPost`) and Layer `l + 1`!
                    var stage2_args = moe_args;
                    stage2_args.workspace = &part.stage2_ws;
                    {
                        const f2 = try self.ensureFrame(frame_opt);
                        self.open_frame_has_cold_pins = true;
                        try self.encodeMoERoutedDownOnlyDispatch(f2, layer, stage2_args, false);
                        if (moe_args.shared_expert != null and se_needs_qf) {
                            multi_args.base = stage2_args;
                            try self.moe_pipes.encodeReduceAndOptionalSharedMultiFormat(f2, multi_args, false, true);
                        } else {
                            try self.moe_pipes.encodeReduceAndOptionalSharedPost(f2, stage2_args, default_shared_dt, do_shared_pre, true);
                        }
                    }
                    executed_two_stage = true;
                } else {
                    // Single-stage fallback (all-resident fast path, `!allSubmitted()`,
                    // `resident_count == 0`, `loop_step >= 1`, disabled, or partition ineligible).
                    if (batch.hasPending()) {
                        const fin_t0 = monotonicNowNs();
                        try crt.expert_cache.finishAcquireLayerBatch(&batch, layer.expert_table_host);
                        if (fin_t0) |s| {
                            if (monotonicNowNs()) |e| {
                                acq_elapsed_ns += (e -| s);
                            }
                        }
                    }
                    self.decode_phase_timings.acquire_cold_ns += acq_elapsed_ns;
                    self.decode_phase_timings.acquire_cold_count += 1;
                }
            }
        }

        if (!executed_two_stage and !handled_imatrix_subwindows) {
            // `M9.13.1` (`A4`): update deterministic hit-rate auto-bypass gate using exact
            // per-layer `(d_hits, d_misses)` deltas from cold acquire (isolated from `m > 1`
            // prefill/tree passes and `loop_step >= 1` pinned re-routes), and opportunistically
            // reap any ANE prediction that already completed during cold-miss NVMe I/O via
            // non-blocking `tryPollAsync` (0 futex wait; full `T_gpu` lead time).
            if (observe_ane_layer) {
                const after_layer_hits = crt.expert_cache.stats.cache_hits + crt.expert_cache.stats.prefetch_hits;
                const d_hits = after_layer_hits -| before_layer_hits;
                const d_misses = crt.expert_cache.stats.sync_misses -| before_layer_misses;
                if (crt.ane_gate.observeLayerDelta(d_hits, d_misses)) {
                    self.decode_phase_timings.ane_bypass_transitions += 1;
                }
                if (crt.ane_inflight) {
                    try drainPendingAne(self, true, false, @intCast(l + 1), true);
                }
            }

            if (loop_step >= 1) {
                const after_misses = crt.expert_cache.stats.sync_misses;
                self.loop_stats.moe_r_ge1_cold_stalls += (after_misses - before_misses);
            }

            // 3. Execute deduplicated SwiGLU FFN + optional `shared_expert` on GPU using pinned slots!
            //    P3.1: Leave `frame_opt` open across `[HC Post + Layer l+1 Attn/GDN + Router + RouteTopK]`;
            //    `flushFrame` releases `pending_frame_pins` right after GPU completion so two layers'
            //    cold pins NEVER coexist!
            {
                const f = try self.ensureFrame(frame_opt);
                if (acquired_cold_pins) {
                    self.open_frame_has_cold_pins = true;
                }
                try self.encodeMoEFfnOnlyDispatch(f, layer, moe_args, false);
            }
            if (self.imatrix_collector) |ic| {
                try self.flushFrame(frame_opt);
                if (num_unique > 0) {
                    ic.recordMoeRouted(
                        l,
                        self.x_norm_host,
                        m,
                        layer_ws.unique_experts[0..num_unique],
                        layer_ws.expert_token_offsets[0 .. num_unique + 1],
                        layer_ws.token_indices,
                        layer_ws.inter,
                    );
                }
                if (layer.shared_expert != null and self.config.shared_expert_intermediate_size > 0 and
                    layer_ws.shared_inter_off != layer_ws.inter_off and
                    layer_ws.shared_inter.len >= @as(usize, m) * self.config.shared_expert_intermediate_size)
                {
                    ic.recordSharedDownIn(l, layer_ws.shared_inter, m);
                }
            }
        }

        // `M9.13.1` (`A4`): do NOT block on `waitAsync` here before the open
        // Metal 4 frame is committed to GPU. Remaining in-flight ANE predictions
        // are drained asynchronously inside `commitEarlyFrameBeforePle` (non-blocking
        // poll / pre-`prev_sig` wait) and `flushFrame` (post-`f.commit()`, pre-GPU
        // wait), overlapping `GPU + ANE + E-core NVMe` concurrently.
    } else {
        // Fast all-wired MoE path: single command buffer, 0 CPU-GPU syncs!
        if (loop_step >= 1) {
            self.loop_stats.moe_r_ge1_pinned_routes += 1;
        }
        const f = try self.ensureFrame(frame_opt);
        const moe_args: moe.MoELayerArgs = .{
            .x = self.x_norm_bind,
            .router = router_src,
            .weights_base = .{ .buffer = layer.expert_weights_buf, .offset = 0 },
            .expert_table = layer.expert_table,
            .workspace = &layer_ws,
            .workspace_buf = self.scratch_buf,
            .residual = moe_residual,
            .out = moe_out,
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
        };
        try self.encodeMoELayerDispatch(f, layer, moe_args, true);
        if (self.imatrix_collector) |ic| {
            try self.flushFrame(frame_opt);
            ic.recordFfnIn(l, self.x_norm_host, m);
            const num_u: usize = layer_ws.schedule_header.num_unique_experts;
            if (num_u > 0) {
                ic.recordMoeRouted(
                    l,
                    self.x_norm_host,
                    m,
                    layer_ws.unique_experts[0..num_u],
                    layer_ws.expert_token_offsets[0 .. num_u + 1],
                    layer_ws.token_indices,
                    layer_ws.inter,
                );
            }
            if (layer.shared_expert != null and self.config.shared_expert_intermediate_size > 0 and
                layer_ws.shared_inter_off != layer_ws.inter_off and
                layer_ws.shared_inter.len >= @as(usize, m) * self.config.shared_expert_intermediate_size)
            {
                ic.recordSharedDownIn(l, layer_ws.shared_inter, m);
            }
        }
    }

    if (needs_proj_out) {
        try self.applyFfnResidual(frame_opt, l, m, h);
    }
}

fn execColdMoeSubWindowsForImatrix(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    layer: *GraphLayerWeights,
    ws_ptr: *moe.MoeWorkspace,
    moe_args: moe.MoELayerArgs,
    m: u32,
    layer_top_k: u32,
    orig_num_u: usize,
    use_bkt: bool,
    ed_opt: ?[]const quant.WeightDType,
    ic: *imatrix_mod.ImatrixCollector,
) GraphStepError!void {
    const crt = self.cold_rt.?;
    std.debug.assert(orig_num_u <= moe.MAX_EXPERTS);
    var orig_u: [moe.MAX_EXPERTS]u32 = undefined;
    var orig_off: [moe.MAX_EXPERTS + 1]u32 = undefined;
    @memcpy(orig_u[0..orig_num_u], ws_ptr.unique_experts[0..orig_num_u]);
    @memcpy(orig_off[0 .. orig_num_u + 1], ws_ptr.expert_token_offsets[0 .. orig_num_u + 1]);
    const use_bkt_host = use_bkt and ed_opt != null;

    var u_start: usize = 0;
    while (u_start < orig_num_u) {
        var u_end: usize = orig_num_u;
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
            .m = m,
            .top_k = layer_top_k,
        };
        if (use_bkt_host) {
            const ed = ed_opt.?;
            for (0..moe.NUM_SCHEME_BUCKETS) |s_idx| {
                const scheme: quant.WeightDType = @fromBackingInt(@intCast(s_idx));
                const u_base: usize = s_idx * ws_ptr.bucket_unique_stride_u32;
                const o_base: usize = s_idx * ws_ptr.bucket_offsets_stride_u32;
                var u_s: u32 = 0;
                var a_s: u32 = 0;
                var last_end: u32 = 0;
                for (u_start..u_end) |u| {
                    const eid = orig_u[u];
                    if (ed[eid] != scheme) continue;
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
                    .m = m,
                    .top_k = layer_top_k,
                };
            }
        }

        {
            const f = try self.ensureFrame(frame_opt);
            self.open_frame_has_cold_pins = true;
            if (u_end < orig_num_u) {
                try self.encodeMoERoutedDownOnlyDispatch(f, layer, moe_args, false);
            } else {
                try self.encodeMoEFfnOnlyDispatch(f, layer, moe_args, false);
            }
        }
        try self.flushFrame(frame_opt);

        ic.recordMoeRouted(
            l,
            self.x_norm_host,
            m,
            orig_u[u_start..u_end],
            orig_off[u_start .. u_end + 1],
            ws_ptr.token_indices,
            ws_ptr.inter,
        );
        u_start = u_end;
    }

    if (layer.shared_expert != null and self.config.shared_expert_intermediate_size > 0 and
        ws_ptr.shared_inter_off != ws_ptr.inter_off and
        ws_ptr.shared_inter.len >= @as(usize, m) * self.config.shared_expert_intermediate_size)
    {
        ic.recordSharedDownIn(l, ws_ptr.shared_inter, m);
    }

    ws_ptr.schedule_header.num_unique_experts = @intCast(orig_num_u);
    ws_ptr.schedule_header.total_assignments = orig_off[orig_num_u];
}

pub fn encodeMoELayerDispatch(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    layer: *const GraphLayerWeights,
    args: moe.MoELayerArgs,
    barrier_before: bool,
) moe.EncodeError!void {
    var resolved_args = args;
    resolved_args.allow_short_suffix_mma = resolved_args.allow_short_suffix_mma and self.enable_short_suffix_mma;
    if (resolved_args.swiglu_limit == 0.0) {
        resolved_args.swiglu_limit = self.config.swiglu_limit;
    }
    const router_uses_qf = dequant.usesQuantFormats(layer.router_amf_dtype, layer.router_group_size);
    if (router_uses_qf and resolved_args.router != .logits) {
        const qfp = if (self.qf_pipes) |*p| p else return error.PipelineNotInitialized;
        const r_dt = quant_formats.DType.fromAmf(layer.router_amf_dtype) orelse return error.InvalidArgument;
        resolved_args.router = .{ .quant_format = .{
            .dtype = r_dt,
            .group_size = layer.router_group_size,
            .tensor_scale_per_row = layer.router_tensor_scale_per_row,
            .qweight = layer.router_binding,
            .params = layer.router_scale_bias,
            .qf_pipes = qfp,
        } };
    }
    const se_uses_qf = if (layer.shared_expert_amf_dtype) |se_dt| blk_se: {
        const u_dt = layer.shared_expert_up_amf_dtype orelse se_dt;
        const d_dt = layer.shared_expert_down_amf_dtype orelse se_dt;
        const g_gs = layer.shared_expert_group_size;
        const u_gs = if (layer.shared_expert_up_group_size != 0) layer.shared_expert_up_group_size else g_gs;
        const d_gs = if (layer.shared_expert_down_group_size != 0) layer.shared_expert_down_group_size else g_gs;
        break :blk_se (se_dt != u_dt) or (se_dt != d_dt) or (g_gs != u_gs) or (g_gs != d_gs) or
            dequant.usesQuantFormats(se_dt, g_gs) or
            dequant.usesQuantFormats(u_dt, u_gs) or
            dequant.usesQuantFormats(d_dt, d_gs);
    } else false;
    if (self.config.moe_scoring_sigmoid or self.config.moe_scoring_sqrtsoftplus or layer.router_bias != null) {
        return self.encodeMoESigmoidDispatch(frame, layer, resolved_args, barrier_before);
    }
    if (layer.uses_quant_formats_moe or self.act_quant_policy.isEnabled() or router_uses_qf or se_uses_qf) {
        const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
        const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
        return self.moe_pipes.encodeMoELayerMultiFormat(frame, .{
            .base = resolved_args,
            .is_heterogeneous = layer.is_hetero_moe,
            .expert_schemes = if (layer.is_hetero_moe) layer.expert_dtypes_binding else null,
            .scheme_counts = layer.expert_scheme_counts,
            .scheme_descs = layer.expert_scheme_descs,
            .qf_pipes = qf_ptr,
            .act_quant_policy = self.act_quant_policy,
            .act_scratch = act_b,
            .act_scratch_bytes = self.act_quant_bytes,
            .shared_expert_amf_dtype = layer.shared_expert_amf_dtype,
            .shared_expert_group_size = layer.shared_expert_group_size,
            .shared_expert_tensor_scale_per_row = layer.shared_expert_tensor_scale_per_row,
            .shared_expert_up_amf_dtype = layer.shared_expert_up_amf_dtype,
            .shared_expert_up_group_size = layer.shared_expert_up_group_size,
            .shared_expert_up_tensor_scale_per_row = layer.shared_expert_up_tensor_scale_per_row,
            .shared_expert_down_amf_dtype = layer.shared_expert_down_amf_dtype,
            .shared_expert_down_group_size = layer.shared_expert_down_group_size,
            .shared_expert_down_tensor_scale_per_row = layer.shared_expert_down_tensor_scale_per_row,
        }, barrier_before);
    }
    if (layer.is_hetero_moe) {
        return self.moe_pipes.encodeMoELayerHetero(frame, .{
            .base = resolved_args,
            .expert_schemes = layer.expert_dtypes_binding.?,
            .scheme_counts = layer.expert_scheme_counts,
        }, barrier_before);
    }
    return switch (layer.expert_weight_dtype) {
        .q2_affine => self.moe_pipes.encodeMoELayer(frame, .q2, resolved_args, barrier_before),
        .q3_affine => self.moe_pipes.encodeMoELayer(frame, .q3, resolved_args, barrier_before),
        .q4_affine => self.moe_pipes.encodeMoELayer(frame, .q4, resolved_args, barrier_before),
        .f16 => self.moe_pipes.encodeMoELayerFloat(frame, .f16, resolved_args, barrier_before),
        .bf16 => self.moe_pipes.encodeMoELayerFloat(frame, .bf16, resolved_args, barrier_before),
    };
}

pub fn encodeEmbedLookupUnified(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    args: moe.EmbedLookupArgs,
    host_token_ids: ?[]const u32,
    host_out_f16: ?[]f16,
    barrier_before: bool,
) moe.EncodeError!void {
    const emb_amf = self.embed.effectiveAmfDType();
    if (!dequant.usesQuantFormats(emb_amf, self.embed.group_size)) {
        return self.moe_pipes.encodeEmbedLookup(frame, self.embed.dtype, args, barrier_before);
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
            }, barrier_before);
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
            return error.InvalidArgument;
        },
    }
}

pub fn encodeMoESigmoidDispatch(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    layer: *const GraphLayerWeights,
    args: moe.MoELayerArgs,
    barrier_before: bool,
) moe.EncodeError!void {
    const ws = args.workspace;
    const wb = args.workspace_buf;
    const logits_bind: metal.BufferBinding = switch (args.router) {
        .logits => |l| l.binding,
        else => .{ .buffer = wb, .offset = ws.router_logits_off },
    };
    var logits_f16 = false;
    var route_barrier = barrier_before;
    switch (args.router) {
        .weights => |w| {
            try self.moe_pipes.encodeRouterProj(frame, w.dtype, .{
                .x = args.x,
                .router_weights = w.binding,
                .logits = logits_bind,
                .m = args.m,
                .num_experts = args.num_experts,
                .hidden_size = args.hidden_size,
            }, barrier_before);
            route_barrier = true;
        },
        .quant_weights => |qw| {
            try self.moe_pipes.encodeRouterProjQuant(frame, qw.bits, .{
                .x = args.x,
                .qweight = qw.qweight,
                .scale_bias = qw.scale_bias,
                .logits = logits_bind,
                .m = args.m,
                .num_experts = args.num_experts,
                .hidden_size = args.hidden_size,
            }, barrier_before);
            route_barrier = true;
        },
        .quant_format => |qfr| {
            if (args.m == 1) {
                qfr.qf_pipes.encodeGemv(frame, qfr.dtype, qfr.group_size, .{
                    .x = args.x,
                    .qweight = qfr.qweight,
                    .params = qfr.params,
                    .y = logits_bind,
                    .n = args.num_experts,
                    .k = args.hidden_size,
                    .tensor_scale_per_row = qfr.tensor_scale_per_row,
                }, barrier_before) catch |err| return mapQuantOrHybridErr(err);
            } else {
                qfr.qf_pipes.encodeGemvBatch(frame, qfr.dtype, qfr.group_size, .{
                    .x = args.x,
                    .qweight = qfr.qweight,
                    .params = qfr.params,
                    .y = logits_bind,
                    .m = args.m,
                    .n = args.num_experts,
                    .k = args.hidden_size,
                    .tensor_scale_per_row = qfr.tensor_scale_per_row,
                }, barrier_before) catch |err| return mapQuantOrHybridErr(err);
            }
            logits_f16 = true;
            route_barrier = true;
        },
        .logits => |l| {
            logits_f16 = (l.dtype == .f16);
        },
    }

    const use_bkt = layer.is_hetero_moe and layer.expert_dtypes_binding != null;
    if (!args.skip_routing) {
        const active_bias = if (self.ds_active_multimodal and layer.router_bias_vl != null) layer.router_bias_vl else layer.router_bias;
        const active_bias_dt = if (self.ds_active_multimodal and layer.router_bias_vl != null) layer.router_bias_vl_dtype else layer.router_bias_dtype;
        self.hybrid_pipes.encodeG26MoeRouteSigmoid(frame, .{
            .logits = logits_bind,
            .logits_f16 = logits_f16,
            .bias = active_bias,
            .bias_dtype = active_bias_dt,
            .sched_hdr = .{ .buffer = wb, .offset = ws.schedule_header_off },
            .unique_experts = .{ .buffer = wb, .offset = ws.unique_experts_off },
            .expert_token_offsets = .{ .buffer = wb, .offset = ws.expert_token_offsets_off },
            .token_indices = .{ .buffer = wb, .offset = ws.token_indices_off },
            .routing_weights = .{ .buffer = wb, .offset = ws.routing_weights_off },
            .slot_k_indices = .{ .buffer = wb, .offset = ws.slot_k_indices_off },
            .scratch_topk_experts = .{ .buffer = wb, .offset = ws.scratch_topk_experts_off },
            .scratch_topk_weights = .{ .buffer = wb, .offset = ws.scratch_topk_weights_off },
            .expert_schemes = if (use_bkt) layer.expert_dtypes_binding else null,
            .bucket_headers = if (use_bkt) .{ .buffer = wb, .offset = ws.bucket_headers_off } else null,
            .bucket_unique_experts = if (use_bkt) .{ .buffer = wb, .offset = ws.bucket_unique_experts_off } else null,
            .bucket_expert_token_offsets = if (use_bkt) .{ .buffer = wb, .offset = ws.bucket_expert_token_offsets_off } else null,
            .is_bucketed = use_bkt,
            .bucket_unique_stride = ws.bucket_unique_stride_u32,
            .bucket_offsets_stride = ws.bucket_offsets_stride_u32,
            .m = args.m,
            .num_experts = args.num_experts,
            .top_k = args.top_k,
            .norm_topk_prob = args.norm_topk_prob,
            .n_group = self.config.moe_n_group,
            .topk_group = self.config.moe_topk_group,
            .group_score_topk = self.config.moe_group_score_topk,
            .routed_scaling_factor = self.config.moe_routed_scaling_factor,
            .score_mode = if (self.config.moe_scoring_sqrtsoftplus) 1 else 0,
            .gate_up_groups_x_q = moe.gateUpGroupsXQ(args.intermediate_size),
            .gate_up_groups_x_f = moe.gateUpGroupsXF(args.intermediate_size),
            .down_groups_x = moe.downGroupsX(args.hidden_size),
            .down_groups_x_q8 = moe.downGroupsXQ8(args.hidden_size),
        }, route_barrier) catch |err| return mapQuantOrHybridErr(err);
    }

    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
    const multi_args: moe.MoELayerMultiFormatArgs = .{
        .base = args,
        .is_heterogeneous = use_bkt,
        .expert_schemes = if (use_bkt) layer.expert_dtypes_binding else null,
        .scheme_counts = layer.expert_scheme_counts,
        .scheme_descs = layer.expert_scheme_descs,
        .qf_pipes = qf_ptr,
        .act_quant_policy = self.act_quant_policy,
        .act_scratch = act_b,
        .act_scratch_bytes = self.act_quant_bytes,
        .shared_expert_amf_dtype = layer.shared_expert_amf_dtype,
        .shared_expert_group_size = layer.shared_expert_group_size,
        .shared_expert_tensor_scale_per_row = layer.shared_expert_tensor_scale_per_row,
        .shared_expert_up_amf_dtype = layer.shared_expert_up_amf_dtype,
        .shared_expert_up_group_size = layer.shared_expert_up_group_size,
        .shared_expert_up_tensor_scale_per_row = layer.shared_expert_up_tensor_scale_per_row,
        .shared_expert_down_amf_dtype = layer.shared_expert_down_amf_dtype,
        .shared_expert_down_group_size = layer.shared_expert_down_group_size,
        .shared_expert_down_tensor_scale_per_row = layer.shared_expert_down_tensor_scale_per_row,
    };

    const gu_first_barrier = if (args.skip_routing) barrier_before else true;
    if (use_bkt) {
        const num_buckets = moe.countActiveSchemeBuckets(layer.expert_scheme_counts);
        const use_indirect = !args.skip_routing and moe.shouldUseIndirectDispatch(args.m, num_buckets);
        var first_gu = true;
        for (0..moe.NUM_SCHEME_BUCKETS) |s_idx| {
            const cap = layer.expert_scheme_counts[s_idx];
            if (cap == 0) continue;
            const scheme: quant.WeightDType = @fromBackingInt(@intCast(s_idx));
            const desc = layer.expert_scheme_descs[s_idx];
            try self.encodeOneBucketGateUpAfterRoute(frame, args, desc, scheme, cap, use_indirect, qf_ptr, act_b, if (first_gu) gu_first_barrier else false);
            first_gu = false;
        }
    } else {
        const desc = layer.expert_scheme_descs[0];
        const use_indirect = !args.skip_routing and moe.shouldUseIndirectDispatch(args.m, 1);
        try self.encodeOneBucketGateUpAfterRoute(frame, args, desc, null, args.num_experts, use_indirect, qf_ptr, act_b, gu_first_barrier);
    }

    return self.moe_pipes.encodeDownAndReduceMultiFormat(frame, multi_args, true);
}

pub fn encodeOneBucketGateUpAfterRoute(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    base: moe.MoELayerArgs,
    desc: moe.MoeSchemeDesc,
    scheme_bucket: ?quant.WeightDType,
    cap: u32,
    use_indirect: bool,
    qf_pipes: ?*const quant_formats.QuantFormatPipelines,
    act_scratch: ?metal.BufferBinding,
    insert_barrier_before: bool,
) moe.EncodeError!void {
    var x_eff = base.x;
    var gu_barrier = insert_barrier_before;
    const aq_gu = self.act_quant_policy.resolveForTensor(desc.gate_up_dtype, base.hidden_size);
    if (aq_gu != .none) {
        const need = std.math.mul(u64, @as(u64, base.m) * base.hidden_size, @sizeOf(f16)) catch return error.Overflow;
        if (qf_pipes) |qf| {
            if (act_scratch) |scratch| {
                if (self.act_quant_bytes >= need) {
                    qf.encodeActQuantEmulate(frame, aq_gu, .{
                        .x_in = base.x,
                        .x_out = scratch,
                        .m = base.m,
                        .k = base.hidden_size,
                    }, true) catch |err| return mapQuantOrHybridErr(err);
                    x_eff = scratch;
                    gu_barrier = true;
                }
            }
        }
    }
    if (!desc.usesQuantFormatsGateUp()) {
        const gu_args: moe.GateUpSwigluArgs = .{
            .x = x_eff,
            .weights_base = base.weights_base,
            .expert_table = base.expert_table,
            .workspace = base.workspace,
            .workspace_buf = base.workspace_buf,
            .m = base.m,
            .num_experts = base.num_experts,
            .top_k = base.top_k,
            .hidden_size = base.hidden_size,
            .intermediate_size = base.intermediate_size,
            .scheme_bucket = scheme_bucket,
            .max_active_override = cap,
            .use_indirect = use_indirect,
            .swiglu_limit = base.swiglu_limit,
        };
        switch (desc.gate_up_dtype) {
            .f16 => try self.moe_pipes.encodeGateUpSwigluFloat(frame, .f16, gu_args, gu_barrier),
            .bf16 => try self.moe_pipes.encodeGateUpSwigluFloat(frame, .bf16, gu_args, gu_barrier),
            .q4_affine => try self.moe_pipes.encodeGateUpSwiglu(frame, .q4, gu_args, gu_barrier),
            .q3_affine => try self.moe_pipes.encodeGateUpSwiglu(frame, .q3, gu_args, gu_barrier),
            .q2_affine => try self.moe_pipes.encodeGateUpSwiglu(frame, .q2, gu_args, gu_barrier),
            else => return error.InvalidArgument,
        }
        return;
    }
    const qf = qf_pipes orelse return error.PipelineNotInitialized;
    const qf_dt = quant_formats.DType.fromAmf(desc.gate_up_dtype) orelse return error.InvalidArgument;
    const cap_active: u32 = @min(cap, base.num_experts);
    const max_active: u32 = @min(base.m * base.top_k, cap_active);
    if (max_active == 0) return;
    const ws = base.workspace;
    const wb = base.workspace_buf;
    const hdr_off = if (scheme_bucket) |s| ws.bucketHeaderOffset(s) else ws.schedule_header_off;
    const unique_off = if (scheme_bucket) |s| ws.bucketUniqueOffset(s) else ws.unique_experts_off;
    const offsets_off = if (scheme_bucket) |s| ws.bucketOffsetsOffset(s) else ws.expert_token_offsets_off;
    qf.encodeMoeGateUpSwiglu(frame, qf_dt, desc.gate_up_group_size, .{
        .x = x_eff,
        .weights_base = base.weights_base,
        .expert_table = base.expert_table,
        .sched_hdr = .{ .buffer = wb, .offset = hdr_off },
        .unique_experts = .{ .buffer = wb, .offset = unique_off },
        .expert_token_offsets = .{ .buffer = wb, .offset = offsets_off },
        .token_indices = .{ .buffer = wb, .offset = ws.token_indices_off },
        .inter = .{ .buffer = wb, .offset = ws.inter_off },
        .num_unique_experts = max_active,
        .hidden_size = base.hidden_size,
        .intermediate_size = base.intermediate_size,
        .tensor_scale_per_row = desc.gate_up_tensor_scale_per_row,
        .indirect_args = if (use_indirect) .{ .buffer = wb, .offset = ws.scheduleIndirectOffset(scheme_bucket, moe.INDIRECT_GATE_UP_Q_OFFSET) } else null,
        .swiglu_limit = base.swiglu_limit,
    }, gu_barrier) catch |err| return mapQuantOrHybridErr(err);
}

/// Encodes ONLY the routed GateUpSwiglu + DownProj stages into `args.workspace.down_out`
/// (skipping `encodeReduce` and `shared_expert`). Used by `P4` tight-slot cold-MoE
/// wide-prefill non-final sub-windows so disjoint `(tok, k)` rows accumulate cleanly in
/// FP32 `down_out`, while the final sub-window runs `encodeMoEFfnOnlyDispatch` once!
pub fn encodeMoERoutedDownOnlyDispatch(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    layer: *const GraphLayerWeights,
    args: moe.MoELayerArgs,
    barrier_before: bool,
) moe.EncodeError!void {
    var base = args;
    base.skip_routing = true;
    base.allow_short_suffix_mma = base.allow_short_suffix_mma and self.enable_short_suffix_mma;
    if (base.swiglu_limit == 0.0) {
        base.swiglu_limit = self.config.swiglu_limit;
    }
    const is_sigmoid_router = self.config.moe_scoring_sigmoid or self.config.moe_scoring_sqrtsoftplus or layer.router_bias != null;
    const ss_eligible_base = !is_sigmoid_router and moe.isShortSuffixMmaEligibleForArgs(base);
    const use_bkt = layer.is_hetero_moe and layer.expert_dtypes_binding != null;
    const qf_ptr: ?*const quant_formats.QuantFormatPipelines = if (self.qf_pipes) |*qfp| qfp else null;
    const act_b: ?metal.BufferBinding = if (self.act_quant_buf) |ab| .{ .buffer = ab, .offset = 0 } else null;
    const ws = base.workspace;
    const wb = base.workspace_buf;

    // 0. Fast G30 short-suffix SRAM-MMA path for pinned wide-prefill sub-windows:
    //    matches single-window G30 tile execution bit-for-bit on affine group-64 buckets.
    var ss_bucket_mask: [moe.NUM_SCHEME_BUCKETS]bool = @splat(false);
    var any_ss_bucket = false;
    var any_non_ss_bucket = false;
    if (use_bkt) {
        for (0..moe.NUM_SCHEME_BUCKETS) |s_idx| {
            const cap = layer.expert_scheme_counts[s_idx];
            if (cap == 0) continue;
            const scheme: quant.WeightDType = @fromBackingInt(@intCast(s_idx));
            if (ws.bucketHeader(scheme).num_unique_experts == 0) continue;
            const desc = layer.expert_scheme_descs[s_idx];
            if (ss_eligible_base and moe.shortSuffixAffineFormatsForDesc(desc, self.act_quant_policy, base.hidden_size, base.intermediate_size) != null) {
                ss_bucket_mask[s_idx] = true;
                any_ss_bucket = true;
            } else {
                any_non_ss_bucket = true;
            }
        }
        if (any_ss_bucket) {
            var first_ss = true;
            for (0..moe.NUM_SCHEME_BUCKETS) |s_idx| {
                if (!ss_bucket_mask[s_idx]) continue;
                const scheme: quant.WeightDType = @fromBackingInt(@intCast(s_idx));
                const desc = layer.expert_scheme_descs[s_idx];
                const fmts = moe.shortSuffixAffineFormatsForDesc(desc, self.act_quant_policy, base.hidden_size, base.intermediate_size) orelse unreachable;
                try self.moe_pipes.encodeMoEShortSuffixMma(frame, .{
                    .base = base,
                    .gate_up_format = fmts.gate_up,
                    .down_format = fmts.down,
                    .scheme_bucket = scheme,
                    .skip_reduce = true,
                }, if (first_ss) barrier_before else true);
                first_ss = false;
            }
            if (!any_non_ss_bucket) return;
        }
    } else if (ss_eligible_base) {
        const desc = layer.expert_scheme_descs[0];
        if (moe.shortSuffixAffineFormatsForDesc(desc, self.act_quant_policy, base.hidden_size, base.intermediate_size)) |fmts| {
            try self.moe_pipes.encodeMoEShortSuffixMma(frame, .{
                .base = base,
                .gate_up_format = fmts.gate_up,
                .down_format = fmts.down,
                .skip_reduce = true,
            }, barrier_before);
            return;
        }
    }

    // 1. GateUpSwiglu (non-G30 buckets or fallback)
    if (use_bkt) {
        var first_gu = true;
        for (0..moe.NUM_SCHEME_BUCKETS) |s_idx| {
            const cap = layer.expert_scheme_counts[s_idx];
            if (cap == 0 or ss_bucket_mask[s_idx]) continue;
            const scheme: quant.WeightDType = @fromBackingInt(@intCast(s_idx));
            if (ws.bucketHeader(scheme).num_unique_experts == 0) continue;
            const desc = layer.expert_scheme_descs[s_idx];
            const gu_b = if (first_gu) (if (any_ss_bucket) true else barrier_before) else false;
            try self.encodeOneBucketGateUpAfterRoute(frame, base, desc, scheme, cap, false, qf_ptr, act_b, gu_b);
            first_gu = false;
        }
    } else {
        const desc = layer.expert_scheme_descs[0];
        try self.encodeOneBucketGateUpAfterRoute(frame, base, desc, null, base.num_experts, false, qf_ptr, act_b, barrier_before);
    }

    // 2. DownProj (writes disjoint `(tok, k)` rows into `ws.down_out` in FP32)
    const inter_bind = metal.BufferBinding{ .buffer = wb, .offset = ws.inter_off };
    if (use_bkt) {
        var first_dn = true;
        for (0..moe.NUM_SCHEME_BUCKETS) |s_idx| {
            const cap = layer.expert_scheme_counts[s_idx];
            if (cap == 0 or ss_bucket_mask[s_idx]) continue;
            const scheme: quant.WeightDType = @fromBackingInt(@intCast(s_idx));
            if (ws.bucketHeader(scheme).num_unique_experts == 0) continue;
            const desc = layer.expert_scheme_descs[s_idx];
            try encodeOneBucketDownOnly(self, frame, base, inter_bind, desc, scheme, cap, qf_ptr, first_dn);
            first_dn = false;
        }
    } else {
        const desc = layer.expert_scheme_descs[0];
        var inter_eff = inter_bind;
        var dn_barrier = true;
        const aq_dn = self.act_quant_policy.resolveForTensor(desc.down_dtype, base.intermediate_size);
        if (aq_dn != .none and desc.usesQuantFormatsDown()) {
            const rows = base.m * base.top_k;
            const need = std.math.mul(u64, @as(u64, rows) * base.intermediate_size, @sizeOf(f16)) catch return error.Overflow;
            if (qf_ptr) |qf| {
                if (act_b) |scratch| {
                    if (self.act_quant_bytes >= need) {
                        qf.encodeActQuantEmulate(frame, aq_dn, .{
                            .x_in = inter_eff,
                            .x_out = scratch,
                            .m = rows,
                            .k = base.intermediate_size,
                        }, dn_barrier) catch |err| return mapQuantOrHybridErr(err);
                        inter_eff = scratch;
                        dn_barrier = true;
                    }
                }
            }
        }
        try encodeOneBucketDownOnly(self, frame, base, inter_eff, desc, null, base.num_experts, qf_ptr, dn_barrier);
    }
}

fn encodeOneBucketDownOnly(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    base: moe.MoELayerArgs,
    inter_in: metal.BufferBinding,
    desc: moe.MoeSchemeDesc,
    scheme_bucket: ?quant.WeightDType,
    cap: u32,
    qf_pipes: ?*const quant_formats.QuantFormatPipelines,
    insert_barrier_before: bool,
) moe.EncodeError!void {
    if (!desc.usesQuantFormatsDown()) {
        const dn_args: moe.DownProjArgs = .{
            .weights_base = base.weights_base,
            .expert_table = base.expert_table,
            .workspace = base.workspace,
            .workspace_buf = base.workspace_buf,
            .m = base.m,
            .num_experts = base.num_experts,
            .top_k = base.top_k,
            .hidden_size = base.hidden_size,
            .intermediate_size = base.intermediate_size,
            .scheme_bucket = scheme_bucket,
            .max_active_override = cap,
            .use_indirect = false,
        };
        switch (desc.down_dtype) {
            .f16 => try self.moe_pipes.encodeDownProjFloat(frame, .f16, dn_args, insert_barrier_before),
            .bf16 => try self.moe_pipes.encodeDownProjFloat(frame, .bf16, dn_args, insert_barrier_before),
            .q4_affine => try self.moe_pipes.encodeDownProj(frame, .q4, dn_args, insert_barrier_before),
            .q3_affine => try self.moe_pipes.encodeDownProj(frame, .q3, dn_args, insert_barrier_before),
            .q2_affine => try self.moe_pipes.encodeDownProj(frame, .q2, dn_args, insert_barrier_before),
            else => return error.InvalidArgument,
        }
        return;
    }
    const qf = qf_pipes orelse return error.PipelineNotInitialized;
    const qf_dt = quant_formats.DType.fromAmf(desc.down_dtype) orelse return error.InvalidArgument;
    const cap_active: u32 = @min(cap, base.num_experts);
    const max_active: u32 = @min(base.m * base.top_k, cap_active);
    if (max_active == 0) return;
    const ws = base.workspace;
    const wb = base.workspace_buf;
    const hdr_off = if (scheme_bucket) |s| ws.bucketHeaderOffset(s) else ws.schedule_header_off;
    const unique_off = if (scheme_bucket) |s| ws.bucketUniqueOffset(s) else ws.unique_experts_off;
    const offsets_off = if (scheme_bucket) |s| ws.bucketOffsetsOffset(s) else ws.expert_token_offsets_off;
    qf.encodeMoeDownProj(frame, qf_dt, desc.down_group_size, .{
        .inter = inter_in,
        .weights_base = base.weights_base,
        .expert_table = base.expert_table,
        .sched_hdr = .{ .buffer = wb, .offset = hdr_off },
        .unique_experts = .{ .buffer = wb, .offset = unique_off },
        .expert_token_offsets = .{ .buffer = wb, .offset = offsets_off },
        .token_indices = .{ .buffer = wb, .offset = ws.token_indices_off },
        .routing_weights = .{ .buffer = wb, .offset = ws.routing_weights_off },
        .slot_k_indices = .{ .buffer = wb, .offset = ws.slot_k_indices_off },
        .down_out = .{ .buffer = wb, .offset = ws.down_out_off },
        .num_unique_experts = max_active,
        .hidden_size = base.hidden_size,
        .intermediate_size = base.intermediate_size,
        .top_k = base.top_k,
        .tensor_scale_per_row = desc.down_tensor_scale_per_row,
        .indirect_args = null,
    }, insert_barrier_before) catch |err| return mapQuantOrHybridErr(err);
}

pub fn mapQuantOrHybridErr(err: anyerror) moe.EncodeError {
    return switch (err) {
        error.ZeroDimension => error.ZeroDimension,
        error.Overflow => error.Overflow,
        error.PipelineNotInitialized => error.PipelineNotInitialized,
        error.NoActiveFrame, error.EncodingFailed, error.CommandBufferFailed, error.GpuTimeout, error.InvalidBuffer, error.InvalidTexture, error.TooManyBindings, error.UnsupportedDevice, error.MetalError => @errorCast(err),
        else => error.InvalidArgument,
    };
}

pub fn encodeMoEFfnOnlyDispatch(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    layer: *const GraphLayerWeights,
    args: moe.MoELayerArgs,
    barrier_before: bool,
) moe.EncodeError!void {
    // Router logits & schedule header are already populated; skip router/route_topk.
    var ffn_args = args;
    ffn_args.skip_routing = true;
    return self.encodeMoELayerDispatch(frame, layer, ffn_args, barrier_before);
}

pub fn hasActiveStepLora(self: *const GraphModel, l: usize, loop_step: u32, proj: AdapterProjKind) bool {
    const art = self.adapter_rt orelse return false;
    const adp = art.get(loop_step, @intCast(l), proj) orelse return false;
    return adp.alpha != 0.0;
}

/// Evaluates a base linear projection on GPU plus optional L2-resident SME2
/// `Step-LoRA` adapter (`W16`, ADR-0019).
/// When `alpha == 0.0` (`r = 0`), executes strictly on GPU with zero CPU syncs
/// and zero writes (100% bit-exact identity).
pub fn execLinearWithOptionalStepLora(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    l: usize,
    loop_step: u32,
    proj: AdapterProjKind,
    lin: qwen3.LinearBinding,
    x_bind: metal.BufferBinding,
    x_host: []const f16,
    y_bind: metal.BufferBinding,
    y_host: []f16,
    m: u32,
    barrier_before: bool,
) GraphStepError!void {
    const adapter_opt: ?sme.SmeStepLoraAdapter = if (self.adapter_rt) |art|
        art.get(loop_step, @intCast(l), proj)
    else
        null;

    if (adapter_opt) |adapter| {
        if (adapter.alpha == 0.0) {
            // Mandatory ADR-0019 r = 0 bit-exact identity fast path!
            self.loop_stats.steplora_zero_alpha_skips += 1;
            const f = try self.ensureFrame(frame_opt);
            try self.encodeLinearBatched(f, lin, x_bind, y_bind, m, barrier_before);
            return;
        }

        // Active `r >= 1` Step-LoRA: flush input readiness, launch GPU base linear
        // concurrently with L2-resident P-core SME2 `SmeStepLoraAdapter.evalMultiAdapterHoisted` (`C24`).
        const art = self.adapter_rt.?;
        try self.flushFrame(frame_opt);

        var base_frame = try self.compute.beginFrame(self.timeout_ms);
        errdefer base_frame.abort();
        try self.encodeLinearBatched(&base_frame, lin, x_bind, y_bind, m, false);
        const sig = try base_frame.commit();

        const mn: usize = @as(usize, m) * adapter.n;
        const mk: usize = @as(usize, m) * adapter.k;
        const delta_slice = art.delta_f32[0..mn];
        @memset(delta_slice, 0.0);
        const x_u16: []const u16 = @ptrCast(x_host[0..mk]);
        const adp_slice = [_]sme.SmeStepLoraAdapter{adapter};
        var waited = false;
        sme.SmeStepLoraAdapter.evalMultiAdapterHoisted(
            &adp_slice,
            &art.dispatcher,
            &art.scratch,
            x_u16,
            delta_slice,
            m,
            self.chip_profile,
            true, // GPU base linear reads weights over unified bus concurrently
            null,
            0,
            null,
        ) catch |err| switch (err) {
            error.BusContentionDeferred => {
                // Exceeded 4 MiB hot-adapter L2 cap under active GPU bus saturation (`C13`/`C24`):
                // wait for GPU frame to finish, then execute cleanly with zero bus contention.
                try self.compute.wait(sig, self.timeout_ms);
                waited = true;
                self.loop_stats.steplora_c13_defers += 1;
                sme.SmeStepLoraAdapter.evalMultiAdapterHoisted(
                    &adp_slice,
                    &art.dispatcher,
                    &art.scratch,
                    x_u16,
                    delta_slice,
                    m,
                    null,
                    false,
                    null,
                    0,
                    null,
                ) catch |e2| switch (e2) {
                    error.BusContentionDeferred => return error.ComputeFailed,
                    else => |sme_err| return sme_err,
                };
            },
            else => |sme_err| return sme_err,
        };

        if (!waited) {
            try self.compute.wait(sig, self.timeout_ms);
        }
        for (0..mn) |i| {
            const sum: f32 = @as(f32, @floatCast(y_host[i])) + delta_slice[i];
            y_host[i] = @floatCast(sum);
        }
        self.loop_stats.steplora_active_evals += 1;
        return;
    }

    const f = try self.ensureFrame(frame_opt);
    try self.encodeLinearBatched(f, lin, x_bind, y_bind, m, barrier_before);
}

/// Computes deterministic PLE N-gram row indices for `token_ids[0..m]` using either
/// `ancestor_masks` (tree/decode) or sequential causal history (`null` for wide prefill).
pub fn fillPleNgramRowIds(
    self: *const GraphModel,
    layer_rows: u64,
    token_ids: []const u32,
    ancestor_masks_opt: ?[]const u64,
    base_pos: u32,
    m: u32,
    out_row_ids: []u64,
) void {
    const order = self.config.ple_ngram_order;
    const eff_order: usize = @min(@as(usize, order), 8);
    for (0..m) |node| {
        var ngram_buf: [8]u32 = undefined;
        var collected: usize = 0;
        ngram_buf[0] = token_ids[node];
        collected = 1;

        if (eff_order > 1) {
            if (ancestor_masks_opt) |ancestor_masks| {
                var anc_nodes: [8]u32 = undefined;
                var n_anc: usize = 0;
                const mask = ancestor_masks[node];
                if (node > 0) {
                    var cand: isize = @as(isize, @intCast(node)) - 1;
                    while (cand >= 0 and n_anc < eff_order - 1) : (cand -= 1) {
                        if (((mask >> @intCast(cand)) & 1) != 0) {
                            anc_nodes[n_anc] = @intCast(cand);
                            n_anc += 1;
                        }
                    }
                }
                for (0..n_anc) |a| {
                    ngram_buf[collected] = token_ids[anc_nodes[a]];
                    collected += 1;
                }
            } else {
                var back: usize = 1;
                while (collected < eff_order and back <= node) : (back += 1) {
                    ngram_buf[collected] = token_ids[node - back];
                    collected += 1;
                }
            }
            var past_back: u32 = 1;
            while (collected < eff_order and base_pos >= past_back) : (past_back += 1) {
                ngram_buf[collected] = self.token_history[base_pos - past_back];
                collected += 1;
            }
        }
        var chrono: [8]u32 = undefined;
        for (0..collected) |k| {
            chrono[k] = ngram_buf[collected - 1 - k];
        }
        out_row_ids[node] = ple_mod.hashPleNgram(chrono[0..collected], order, layer_rows);
    }
}

/// P3.3: Submits non-blocking Layer-0 async PLE prefetches before Layer 0 begins so
/// external NVMe fetches for Layer 1+ PLE pages overlap with Layer 0 GPU compute.
pub fn prefetchInitialPleLayers(
    self: *GraphModel,
    token_ids: []const u32,
    ancestor_masks_opt: ?[]const u64,
    base_pos: u32,
    m: u32,
    phase_start: u32,
    phase_end: u32,
) GraphStepError!void {
    const prt = self.ple_rt orelse return;
    if (m == 0) return;

    if (self.has_qwen4_ple) {
        const end_l = @min(@as(usize, phase_end), self.layers.len);
        for (phase_start..end_l) |l| {
            if (prt.store.cache.async_reader.availableSlots() == 0) break;
            const ple_w = self.layers[l].qwen4_ple orelse continue;
            const store_layer = GraphModel.resolvePleStoreLayer(&prt.store, l) orelse continue;
            const layer_rows = try prt.store.layerTotalRows(store_layer);
            const total_ids = try self.fillQwen4PleRowIds(
                ple_w,
                layer_rows,
                token_ids,
                ancestor_masks_opt,
                base_pos,
                m,
                self.qwen4_ple_row_ids_host,
            );
            if (total_ids > 0) {
                _ = try prt.store.prefetchRows(store_layer, self.qwen4_ple_row_ids_host[0..total_ids]);
            }
        }
        return;
    }

    if (self.config.axes.memory_lookup_kind == .ple_ngram) {
        const end_l = @min(@as(usize, phase_end), self.layers.len);
        var prefetched_layers: usize = 0;
        for (phase_start..end_l) |l| {
            if (prt.store.cache.async_reader.availableSlots() == 0 or prefetched_layers >= 4) break;
            if (!prt.store.hasLayer(@intCast(l))) continue;
            const layer_rows = try prt.store.layerTotalRows(@intCast(l));
            if (layer_rows == 0) continue;
            self.fillPleNgramRowIds(layer_rows, token_ids, ancestor_masks_opt, base_pos, m, self.ple_row_indices_host);
            _ = try prt.store.prefetchRows(@intCast(l), self.ple_row_indices_host[0..m]);
            prefetched_layers += 1;
        }
    }
}

/// Populates `ple_f16_host` for `layer l` via `PleStore.lookupForLoopStep` (`C10`, ADR-0019 #2).
pub fn preparePleLayer(
    self: *GraphModel,
    prt: *PleRuntime,
    l: usize,
    token_ids: []const u32,
    ancestor_masks: []const u64,
    base_pos: u32,
    m: u32,
    loop_step: u32,
) GraphStepError!void {
    const layer_rows = try prt.store.layerTotalRows(@intCast(l));
    const h: usize = self.config.hidden_size;

    // Compute deterministic N-gram row indices per node using ancestor masks + history.
    self.fillPleNgramRowIds(layer_rows, token_ids, ancestor_masks, base_pos, m, self.ple_row_indices_host);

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

    const layer_stride = @as(usize, self.max_tree_nodes) * h;
    const dst_f16 = self.ple_f16_host[l * layer_stride ..][0 .. @as(usize, m) * h];
    for (0..@as(usize, m) * h) |i| {
        dst_f16[i] = @floatCast(f32_slice[i]);
    }
}

pub fn pleLayerBinding(self: *const GraphModel, l: usize) metal.BufferBinding {
    const layer_bytes = @as(u64, self.max_tree_nodes) * self.config.hidden_size * @sizeOf(f16);
    return .{
        .buffer = self.scratch_buf,
        .offset = self.ple_f16_base_off + @as(u64, @intCast(l)) * layer_bytes,
    };
}

// -----------------------------------------------------------------------
// M7 Helpers: Mega-mHC, Engram C10, MLA+CSA2 FP4, CED Bridge & Cluster MoE
// -----------------------------------------------------------------------

pub fn flushAndReopenWideFrame(self: *GraphModel, frame: *metal.Compute.Frame) GraphStepError!void {
    const sig = try frame.commit();
    try self.waitWithTimeoutDrain(sig);
    self.releasePendingColdPins();
    frame.* = try self.compute.beginFrame(self.timeout_ms);
    self.beginLoraFrame(frame.slot);
}

pub fn shouldEarlyExitCpu(self: *const GraphModel, m: u32) bool {
    const w_bytes = self.early_exit_gate_host orelse return false;
    const h: usize = self.config.hidden_size;
    for (0..m) |tok| {
        const x_row = self.x_host[tok * h ..][0..h];
        var dot: f32 = 0.0;
        for (0..h) |d| {
            const wv = readFloatWeightAt(w_bytes, self.early_exit_gate_dtype, d);
            dot += @as(f32, @floatCast(x_row[d])) * wv;
        }
        const g: f32 = 1.0 / (1.0 + @exp(-dot));
        if (g < self.early_exit_threshold) return false;
    }
    return true;
}

pub fn commitCoreLayersAfterEarlyExit(
    self: *GraphModel,
    frame_opt: *?metal.Compute.Frame,
    core_start: u32,
    core_end: u32,
    base_pos: u32,
    m: u32,
) GraphStepError!void {
    var chain: [hybrid.MAX_TREE_NODES]u16 = undefined;
    for (0..m) |i| chain[i] = @intCast(i);
    const f = try self.ensureFrame(frame_opt);
    for (core_start..core_end) |l| {
        switch (self.layers[l].attn) {
            .gdn => |g| {
                const ga = &(self.gdn_arena.?);
                try self.hybrid_pipes.encodeCommitTreeState(f, .{
                    .k_tree = .{ .buffer = self.scratch_buf, .offset = g.tree_k_off },
                    .v_tree = .{ .buffer = self.scratch_buf, .offset = g.tree_v_off },
                    .g_tree = .{ .buffer = self.scratch_buf, .offset = g.tree_g_off },
                    .beta_tree = .{ .buffer = self.scratch_buf, .offset = g.tree_beta_off },
                    .accepted_nodes = .{ .inline_u16 = chain[0..m] },
                    .accepted_count = m,
                    .state_in = try ga.committedBinding(self.scratch_buf, g.gdn_idx),
                    .state_out = try ga.committedBinding(self.scratch_buf, g.gdn_idx),
                    .num_k_heads = self.config.linear_num_key_heads,
                    .num_v_heads = self.config.linear_num_value_heads,
                    .head_k_dim = self.config.linear_key_head_dim,
                    .head_v_dim = self.config.linear_value_head_dim,
                }, true);
                self.loop_stats.gdn_final_commits += 1;
                if (g.conv1d_w != null and g.conv_k > 1) {
                    try self.hybrid_pipes.encodeGdnConv1dCommit(f, .{
                        .q_raw = .{ .buffer = self.scratch_buf, .offset = g.tree_q_raw_off },
                        .k_raw = .{ .buffer = self.scratch_buf, .offset = g.tree_k_raw_off },
                        .v_raw = .{ .buffer = self.scratch_buf, .offset = g.tree_v_raw_off },
                        .conv_state_in = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                        .conv_state_out = .{ .buffer = self.scratch_buf, .offset = g.conv_state_off },
                        .accepted_nodes = chain[0..m],
                        .gdn_qk = self.config.gdnQkDim(),
                        .gdn_v = self.config.gdnVDim(),
                        .conv_k = g.conv_k,
                    }, true);
                }
            },
            .qsa => |*qsa| {
                try self.encodeQsaCommitAccepted(f, qsa, base_pos, chain[0..m], true);
            },
            .gqa => |gqa| {
                try self.encodeGqaCommitAccepted(f, gqa, base_pos, chain[0..m], true);
            },
            .swa => |*swa| {
                try self.encodeSwaCommitAccepted(f, swa, base_pos, chain[0..m], true);
            },
            .mla_csa2 => |mla| {
                if (mla.mode == .full) {
                    const kv_arena = &(self.mla_kv_arena.?);
                    const sum_arena = &(self.csa2_summary_arena.?);
                    const d_rope = self.config.qk_rope_head_dim;
                    try self.hybrid_pipes.encodeMlaFp4KvWrite(f, .{
                        .latent_in = .{ .buffer = self.scratch_buf, .offset = mla.tree_latent_off },
                        .rope_in = if (d_rope > 0) .{ .buffer = self.scratch_buf, .offset = mla.tree_rope_off } else null,
                        .kv_arena = kv_arena,
                        .kv_metal_buf = self.mla_kv_buf,
                        .kv_slot = mla.shared_kv_owner,
                        .swa_ring = if (self.mla_swa_arena) |*sa| sa else null,
                        .swa_metal_buf = if (self.mla_swa_arena != null) self.mla_kv_buf else null,
                        .num_tokens = m,
                        .start_pos = base_pos,
                        .is_encoder_projection = false,
                    }, true);
                    const coarse_span = sum_arena.spec.block_tokens * sum_arena.spec.coarse_group_blocks;
                    try self.hybrid_pipes.encodeCsa2UpdateSummaries(f, .{
                        .kv_arena = kv_arena,
                        .kv_metal_buf = self.mla_kv_buf,
                        .summary_arena = sum_arena,
                        .summary_metal_buf = self.mla_kv_buf,
                        .kv_slot = mla.shared_kv_owner,
                        .kv_len = base_pos + m,
                        .start_coarse_block = base_pos / coarse_span,
                    }, true);
                }
            },
            .kda, .mla_dsa, .ds_v41_mla => {},
        }
    }
}

pub fn encodeQsaCommitAccepted(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    qsa: *const QsaLayerWeights,
    base_pos: u32,
    accepted_nodes: []const u16,
    barrier_before: bool,
) GraphStepError!void {
    const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = qsa.tree_k_off };
    const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = qsa.tree_v_off };
    var offset: usize = 0;
    var first = barrier_before;
    while (offset < accepted_nodes.len) {
        const cur_base = base_pos + @as(u32, @intCast(offset));
        const max_span = @min(accepted_nodes.len - offset, @as(usize, qsa.kv_ring.chunk_tokens));
        const take: u32 = @intCast(max_span);
        var k_tile0: metal.KvTile = undefined;
        var v_tile0: metal.KvTile = undefined;
        var k_tile1: ?metal.KvTile = null;
        var v_tile1: ?metal.KvTile = null;
        if (qsa.supports_retire_q8 and self.retired_kv_pool != null) {
            const c0: u32 = cur_base / qsa.kv_ring.chunk_tokens;
            const c1: u32 = (cur_base + take - 1) / qsa.kv_ring.chunk_tokens;
            const p0 = self.qsaTilePair(qsa, c0);
            k_tile0 = p0.k;
            v_tile0 = p0.v;
            if (c1 != c0) {
                const p1 = self.qsaTilePair(qsa, c1);
                k_tile1 = p1.k;
                v_tile1 = p1.v;
            }
        } else {
            const span = try qsa.kv_ring.commitTilesForSpan(cur_base, take);
            k_tile0 = span.k_tile0;
            v_tile0 = span.v_tile0;
            k_tile1 = span.k_tile1;
            v_tile1 = span.v_tile1;
        }
        try self.hybrid_pipes.encodeQsaKvTreeCommit(frame, .{
            .k_tree = tree_k,
            .v_tree = tree_v,
            .accepted_nodes = .{ .inline_u16 = accepted_nodes[offset .. offset + take] },
            .accepted_count = take,
            .k_tile0 = k_tile0,
            .v_tile0 = v_tile0,
            .k_tile1 = k_tile1,
            .v_tile1 = v_tile1,
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .base_pos = cur_base,
            .chunk_tokens = qsa.kv_ring.chunk_tokens,
            .ring_capacity = qsa.kv_ring.ring_capacity,
        }, first);
        first = true;
        offset += take;
    }

    if (qsa.real_idx_qk_proj != null) {
        try self.commitQsaRealIdxAccepted(frame, qsa, base_pos, accepted_nodes, true);
    } else {
        // Refresh touched micro-block key summaries for `ami_qsa_index_blocks`.
        const new_kv_len: u32 = base_pos + @as(u32, @intCast(accepted_nodes.len));
        const blk_tok = self.config.qsa_block_size;
        const win_start: u32 = if (qsa.kv_ring.window_size > 0 and new_kv_len > qsa.kv_ring.window_size)
            (new_kv_len - qsa.kv_ring.window_size)
        else
            0;
        const start_block: u32 = if (qsa.kv_ring.window_size > 0) (win_start / blk_tok) else (base_pos / blk_tok);
        const end_block: u32 = (new_kv_len + blk_tok - 1) / blk_tok;
        const raw_blocks: u32 = if (end_block > start_block) (end_block - start_block) else 1;
        const ring_blocks: u32 = if (qsa.kv_ring.ring_capacity > 0) @max(@as(u32, 1), qsa.kv_ring.ring_capacity / blk_tok) else raw_blocks;
        const num_blocks: u32 = @min(raw_blocks, ring_blocks);
        const summary_kv_tiles: metal.BufferBinding = if (qsa.supports_retire_q8 and self.retired_kv_pool != null)
            .{ .buffer = self.scratch_buf, .offset = qsa.full_tile_table_off }
        else
            qsa.kv_ring.tileTableBinding(self.scratch_buf);
        try self.hybrid_pipes.encodeQsaUpdateBlockSummary(frame, .{
            .kv_tiles = summary_kv_tiles,
            .block_keys = .{ .buffer = self.scratch_buf, .offset = qsa.block_keys_off },
            .num_kv_heads = self.config.num_key_value_heads,
            .head_dim = self.config.head_dim,
            .kv_len = new_kv_len,
            .window_size = qsa.kv_ring.window_size,
            .ring_capacity = qsa.kv_ring.ring_capacity,
            .chunk_tokens = qsa.kv_ring.chunk_tokens,
            .block_tokens = blk_tok,
            .start_block = start_block,
            .num_blocks = num_blocks,
        }, true);
    }
}

pub fn qsaTilePair(self: *const GraphModel, qsa: *const QsaLayerWeights, chunk: u32) struct { k: metal.KvTile, v: metal.KvTile } {
    std.debug.assert(chunk >= self.num_retired_chunks);
    const active_idx: usize = chunk - self.num_retired_chunks;
    std.debug.assert(active_idx < self.active_tile_phys_ring.len);
    const phys: usize = self.active_tile_phys_ring[active_idx];
    return .{ .k = qsa.kv_ring.k_tiles[phys], .v = qsa.kv_ring.v_tiles[phys] };
}

pub fn encodeGqaCommitAccepted(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    gqa: GqaLayerWeights,
    base_pos: u32,
    accepted_nodes: []const u16,
    barrier_before: bool,
) GraphStepError!void {
    const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = gqa.tree_k_off };
    const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = gqa.tree_v_off };
    if (gqa.k_head_dim != gqa.v_head_dim or gqa.k_head_dim > 128) {
        try self.hybrid_pipes.encodeG26KvCommit(frame, .{
            .k_src = tree_k,
            .v_src = tree_v,
            .kv_tiles = gqa.kv_tiles_binding,
            .num_kv_heads = self.config.num_key_value_heads,
            .k_head_dim = gqa.k_head_dim,
            .v_head_dim = gqa.v_head_dim,
            .start_pos = base_pos,
            .accepted_nodes = accepted_nodes,
            .chunk_tokens = self.chunk_tokens,
            .num_retired_chunks = self.num_retired_chunks,
            .ring_capacity = 0,
        }, barrier_before);
        return;
    }
    var offset: usize = 0;
    var first = barrier_before;
    while (offset < accepted_nodes.len) {
        const cur_base = base_pos + @as(u32, @intCast(offset));
        const chunk0: u32 = cur_base / self.chunk_tokens;
        const max_end: u32 = (chunk0 + 2) * self.chunk_tokens;
        const take: u32 = @intCast(@min(accepted_nodes.len - offset, @as(usize, max_end - cur_base)));
        const crosses = ((cur_base + take - 1) / self.chunk_tokens) > chunk0;
        const t0 = self.gqaTilePair(gqa, chunk0);
        const t1 = if (crosses) self.gqaTilePair(gqa, chunk0 + 1) else null;
        try self.attn_pipes.encodeKvTreeCommit(frame, .{
            .k_tree = tree_k,
            .v_tree = tree_v,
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
        }, first);
        first = true;
        offset += take;
    }
}

pub fn encodeSwaCommitAccepted(
    self: *const GraphModel,
    frame: *metal.Compute.Frame,
    swa: *const SwaLayerWeights,
    base_pos: u32,
    accepted_nodes: []const u16,
    barrier_before: bool,
) GraphStepError!void {
    const tree_k: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = swa.tree_k_off };
    const tree_v: metal.BufferBinding = .{ .buffer = self.scratch_buf, .offset = swa.tree_v_off };
    try self.hybrid_pipes.encodeG26KvCommit(frame, .{
        .k_src = tree_k,
        .v_src = tree_v,
        .kv_tiles = swa.kv_ring.tileTableBinding(self.scratch_buf),
        .num_kv_heads = swa.num_kv_heads,
        .k_head_dim = swa.k_head_dim,
        .v_head_dim = swa.v_head_dim,
        .start_pos = base_pos,
        .accepted_nodes = accepted_nodes,
        .chunk_tokens = swa.kv_ring.chunk_tokens,
        .ring_capacity = swa.kv_ring.ring_capacity,
    }, barrier_before);
}

pub fn gqaTilePair(self: *const GraphModel, gqa: GqaLayerWeights, chunk: u32) struct { k: metal.KvTile, v: metal.KvTile } {
    if (self.retired_kv_pool != null) {
        std.debug.assert(chunk >= self.num_retired_chunks);
        const active_idx: usize = chunk - self.num_retired_chunks;
        const phys: usize = self.active_tile_phys_ring[active_idx];
        const idx = gqa.kv_tile_start + phys * 2;
        return .{ .k = self.gqa_kv_tiles[idx], .v = self.gqa_kv_tiles[idx + 1] };
    }
    const idx = gqa.kv_tile_start + @as(usize, chunk) * 2;
    return .{ .k = self.gqa_kv_tiles[idx], .v = self.gqa_kv_tiles[idx + 1] };
}

pub fn commitFeatureTaps(self: *GraphModel, accepted_nodes: []const u16) GraphStepError!void {
    var frame = try self.compute.beginFrame(self.timeout_ms);
    var frame_active = true;
    errdefer if (frame_active) frame.abort();
    try self.encodeCommitFeatureTaps(&frame, accepted_nodes, false);
    const sig = try frame.commit();
    frame_active = false;
    try self.waitWithTimeoutDrain(sig);
}

pub fn encodeCommitFeatureTaps(
    self: *GraphModel,
    frame: *metal.Compute.Frame,
    accepted_nodes: []const u16,
    barrier_before: bool,
) GraphStepError!void {
    const h = self.config.hidden_size;
    const count: u32 = @intCast(accepted_nodes.len);
    for (accepted_nodes, 0..) |nid, i| {
        self.token_ids_host[i] = nid;
    }
    try self.moe_pipes.encodeGatherRows(frame, .{
        .src = self.x_bind,
        .indices = self.token_ids_bind,
        .dst = self.accepted_top_bind,
        .count = count,
        .row_elems = h,
    }, barrier_before);
    if (self.has_qwen4_hc and self.accepted_top_hc_host.len > 0) {
        std.debug.assert(!self.qwen4_hc_scratch.pending_post);
        try self.moe_pipes.encodeGatherRows(frame, .{
            .src = self.qwen4_hc_scratch.activeStreamBind(),
            .indices = self.token_ids_bind,
            .dst = self.accepted_top_hc_bind,
            .count = count,
            .row_elems = 4 * h,
        }, false);
    }
    if (self.enable_aux_taps) {
        try self.moe_pipes.encodeGatherRows(frame, .{
            .src = .{ .buffer = self.scratch_buf, .offset = self.aux_tree_base_off },
            .indices = self.token_ids_bind,
            .dst = self.accepted_aux_bind,
            .count = count,
            .row_elems = 3 * h,
        }, false);
    }
}

pub fn ensureFrame(self: *GraphModel, frame_opt: *?metal.Compute.Frame) metal.Error!*metal.Compute.Frame {
    if (frame_opt.* == null) {
        frame_opt.* = try self.compute.beginFrame(self.timeout_ms);
        self.beginLoraFrame(frame_opt.*.?.slot);
        if (self.post_begin_bench_hook) |hook| {
            hook(self.pre_commit_bench_ctx);
        }
    }
    return &(frame_opt.*.?);
}

pub fn releasePendingColdPins(self: *GraphModel) void {
    if (self.cold_rt) |crt| {
        if (crt.pending_frame_pins) {
            crt.expert_cache.releasePins();
            crt.pending_frame_pins = false;
        }
    }
}

/// Drains an in-flight `A2` ANE prediction (`M9.13.1`, `A4`):
/// - `nonblocking == true`: `tryPollAsync` (zero futex wait) after cold-miss
///   acquisition or `commitEarlyFrameBeforePle` async commit.
/// - `nonblocking == false`: `waitAsync` after `f.commit()` and before
///   `waitWithTimeoutDrain`, overlapping ANE wait and E-core NVMe prefetch
///   admission with concurrent GPU execution.
fn drainPendingAne(
    self: *GraphModel,
    nonblocking: bool,
    overlapped_with_gpu: bool,
    min_target_layer: u32,
    allow_admit: bool,
) GraphStepError!void {
    const crt = self.cold_rt orelse return;
    if (!crt.ane_inflight or crt.xlp != null) return;
    const ane_t0 = monotonicNowNs();
    const drained = if (nonblocking)
        try graph_predictor.tryDrainAnePrefetch(crt, self.decode_step_gen, min_target_layer, allow_admit)
    else
        try graph_predictor.drainAnePrefetchAfterCommit(crt, self.decode_step_gen, min_target_layer, allow_admit);
    if (!drained) return;
    if (ane_t0) |s| {
        if (monotonicNowNs()) |e| {
            self.decode_phase_timings.drain_ane_ns += (e -| s);
        }
    }
    self.decode_phase_timings.drain_ane_count += 1;
    if (nonblocking) {
        self.decode_phase_timings.drain_ane_poll_hits += 1;
    }
    if (overlapped_with_gpu or nonblocking) {
        self.decode_phase_timings.drain_ane_overlapped_count += 1;
    }
}

/// Commits the currently open Metal 4 frame asynchronously without blocking CPU
/// on GPU completion (`M9.15` Stage-1 two-stage async MoE overlap).
///
/// Safety invariants:
/// - Does NOT call `drainPendingAne` (invoked between `beginAcquireLayerBatch`
///   and `finishAcquireLayerBatch`, preventing `ExpertCache` re-entrancy and
///   E-core contention with Layer `l` critical-path demand reads).
/// - Never releases `pending_frame_pins` for the newly committed frame; pins
///   remain held until a subsequent `flushFrame` (or `commitEarlyFrameBeforePle`
///   when `!open_frame_has_cold_pins`) awaits GPU completion of `sig` (or a
///   monotonically later signal on the same FIFO queue).
/// - Bounds in-flight async frames to at most 1 by awaiting any still-pending
///   earlier `pending_async_frame_sig` before issuing a new async commit.
fn commitAsyncFrame(self: *GraphModel, frame_opt: *?metal.Compute.Frame) GraphStepError!void {
    if (frame_opt.* == null) return;
    if (self.pending_async_frame_sig != 0) {
        const t0 = monotonicNowNs();
        const prev_sig = self.pending_async_frame_sig;
        try self.waitWithTimeoutDrain(prev_sig);
        self.pending_async_frame_sig = 0;
        if (!self.open_frame_has_cold_pins) {
            self.releasePendingColdPins();
        }
        if (t0) |s| {
            if (monotonicNowNs()) |e| {
                self.decode_phase_timings.flush_frame_ns += (e -| s);
            }
        }
        self.decode_phase_timings.flush_frame_count += 1;
    }
    if (frame_opt.*) |*f| {
        if (self.pre_commit_bench_hook) |hook| {
            hook(self.pre_commit_bench_ctx);
        }
        const sig = try f.commit();
        frame_opt.* = null;
        self.open_frame_has_cold_pins = false;
        self.pending_async_frame_sig = sig;
    }
}

/// Commits any open Metal 4 frame asynchronously before `prepareQwen4PleLayer`
/// enters blocking PLE storage I/O (`M9.13`), overlapping the previous layer's
/// GPU work (e.g., Layer `l-1` MoE FFN + HC post) with storage tail latency.
///
/// Safety invariants:
/// - Never releases `pending_frame_pins` for the newly committed frame; cold-expert
///   cache pins remain held until a subsequent `flushFrame` awaits GPU completion
///   of `sig` (or a later monotonically ordered frame signal on the same FIFO queue).
/// - Hazard #3 (`M9.15`): when awaiting an earlier `prev_sig` (e.g., Layer `l-1`
///   Stage 1) while `frame_opt` (e.g., Layer `l-1` Stage 2) still holds cold pins
///   (`open_frame_has_cold_pins == true`), MUST NOT call `releasePendingColdPins()`
///   before committing `frame_opt`! Clears `open_frame_has_cold_pins = false` only
///   after `frame_opt` commits (`sig2 > prev_sig`), keeping Stage-2 pins alive until
///   a later `flushFrame` awaits `>= sig2`.
/// - If the currently open frame already encoded `execQwen4PleLayer` (so GPU
///   still reads `qwen4_ple_scratch.emb_bind`), falls back to synchronous
///   `flushFrame` so CPU cannot overwrite `emb_host` while GPU reads it.
/// - Bounds in-flight async frames to at most 1 by draining any still-pending
///   earlier async frame before issuing a new non-blocking commit.
/// - `M9.13.1`: overlaps in-flight ANE drain with `prev_sig` GPU wait and runs
///   a non-blocking `tryPollAsync` immediately after async `f.commit()`.
pub fn commitEarlyFrameBeforePle(self: *GraphModel, frame_opt: *?metal.Compute.Frame) GraphStepError!void {
    if (frame_opt.* == null) return;
    if (self.frame_has_qwen4_ple_read) {
        try self.flushFrame(frame_opt);
        return;
    }
    if (!self.enable_early_ple_frame_commit) return;
    if (self.pending_async_frame_sig != 0) {
        const t0 = monotonicNowNs();
        const prev_sig = self.pending_async_frame_sig;
        var drain_err: ?GraphStepError = null;
        drainPendingAne(self, false, true, self.active_ane_drain_layer, self.active_ane_drain_allow_admit) catch |e| {
            drain_err = e;
        };
        try self.waitWithTimeoutDrain(prev_sig);
        self.pending_async_frame_sig = 0;
        if (!self.open_frame_has_cold_pins) {
            self.releasePendingColdPins();
        }
        if (t0) |s| {
            if (monotonicNowNs()) |e| {
                self.decode_phase_timings.flush_frame_ns += (e -| s);
            }
        }
        self.decode_phase_timings.flush_frame_count += 1;
        if (drain_err) |e| return e;
    }
    if (frame_opt.*) |*f| {
        if (self.pre_commit_bench_hook) |hook| {
            hook(self.pre_commit_bench_ctx);
        }
        const sig = try f.commit();
        frame_opt.* = null;
        self.open_frame_has_cold_pins = false;
        self.pending_async_frame_sig = sig;
        self.decode_phase_timings.early_ple_frame_commits += 1;
        try drainPendingAne(self, true, true, self.active_ane_drain_layer, self.active_ane_drain_allow_admit);
    }
}

pub fn flushFrame(self: *GraphModel, frame_opt: *?metal.Compute.Frame) GraphStepError!void {
    if (frame_opt.*) |*f| {
        const t0 = monotonicNowNs();
        if (self.pre_commit_bench_hook) |hook| {
            hook(self.pre_commit_bench_ctx);
        }
        const sig = try f.commit();
        frame_opt.* = null;
        self.pending_async_frame_sig = sig;
        var drain_err: ?GraphStepError = null;
        drainPendingAne(self, false, true, self.active_ane_drain_layer, self.active_ane_drain_allow_admit) catch |e| {
            drain_err = e;
        };
        try self.waitWithTimeoutDrain(sig);
        self.pending_async_frame_sig = 0;
        self.frame_has_qwen4_ple_read = false;
        self.open_frame_has_cold_pins = false;
        self.releasePendingColdPins();
        if (t0) |s| {
            if (monotonicNowNs()) |e| {
                self.decode_phase_timings.flush_frame_ns += (e -| s);
            }
        }
        self.decode_phase_timings.flush_frame_count += 1;
        if (drain_err) |e| return e;
    } else if (self.pending_async_frame_sig != 0) {
        const t0 = monotonicNowNs();
        const sig = self.pending_async_frame_sig;
        var drain_err: ?GraphStepError = null;
        drainPendingAne(self, false, true, self.active_ane_drain_layer, self.active_ane_drain_allow_admit) catch |e| {
            drain_err = e;
        };
        try self.waitWithTimeoutDrain(sig);
        self.pending_async_frame_sig = 0;
        self.frame_has_qwen4_ple_read = false;
        self.open_frame_has_cold_pins = false;
        self.releasePendingColdPins();
        if (t0) |s| {
            if (monotonicNowNs()) |e| {
                self.decode_phase_timings.flush_frame_ns += (e -| s);
            }
        }
        self.decode_phase_timings.flush_frame_count += 1;
        if (drain_err) |e| return e;
    } else {
        try drainPendingAne(self, false, false, self.active_ane_drain_layer, self.active_ane_drain_allow_admit);
    }
}

test "M9.23 R11 GraphModel serial prefix reuse: Tier 1 LCP, Tier 2 snapshots (/retry & /edit), isolation, and 0 hot-path allocs" {
    const synth_fixtures = @import("synth_fixtures.zig");
    const gpa = std.testing.allocator;

    const CountingAlloc = struct {
        child: std.mem.Allocator,
        ops: usize = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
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
        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ops += 1;
            return self.child.rawAlloc(len, alignment, ret_addr);
        }
        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ops += 1;
            return self.child.rawResize(memory, alignment, new_len, ret_addr);
        }
        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ops += 1;
            return self.child.rawRemap(memory, alignment, new_len, ret_addr);
        }
        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.child.rawFree(memory, alignment, ret_addr);
        }
    };

    var bundle = try synth_fixtures.buildSynthQwen4TestBundle(gpa, 8, 2, 0, 1, 0, null);
    defer {
        bundle.cfg.deinit(gpa);
        gpa.free(bundle.amf_bytes);
        if (bundle.amf_file_path) |p| {
            synth_fixtures.removeTestFile(p);
            gpa.free(p);
        }
        for (bundle.ple_paths) |p| {
            synth_fixtures.removeTestFile(p);
            gpa.free(p);
        }
        gpa.free(bundle.ple_paths);
    }

    var hot_counter: CountingAlloc = .{ .child = gpa };
    const tracked = hot_counter.allocator();

    var model = try GraphModel.loadFromBytes(tracked, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer model.deinit(tracked);

    var oracle = try GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer oracle.deinit(gpa);

    try std.testing.expectEqual(@as(u8, 2), model.serialPrefixSnapshotCapacity());

    // 1. Tier 1 monotonic continuation: turn1 prefill + 2 decode steps -> turn2 incremental prefill.
    const allocs_before = hot_counter.ops;
    const turn1_prompt = [_]u32{ 3, 11, 25, 41, 7 };
    const prep1 = try model.prepareSerialPrefix(&turn1_prompt, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.full_reset, prep1.mode);
    try std.testing.expectEqual(@as(u32, 0), prep1.start_pos);
    const t1_tok0 = try model.prefillChunk(&turn1_prompt, 0, true);
    const t1_tok1 = try model.stepDecode(t1_tok0, 5);
    _ = try model.stepDecode(t1_tok1, 6);
    const turn1_total_len: u32 = model.seq_len;
    try std.testing.expectEqual(@as(u32, 7), turn1_total_len);

    const turn2_prompt = [_]u32{ 3, 11, 25, 41, 7, t1_tok0, t1_tok1, 19, 53, 61, 2 };
    const lcp2 = model.matchSerialPrefixLcp(&turn2_prompt, 0);
    try std.testing.expectEqual(turn1_total_len, lcp2);
    const prep2 = try model.prepareSerialPrefix(&turn2_prompt, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.lcp_continuation, prep2.mode);
    try std.testing.expectEqual(turn1_total_len, prep2.start_pos);
    const reuse_tok2 = try model.prefillChunk(turn2_prompt[prep2.start_pos..], prep2.start_pos, true);
    const reuse_lg2 = model.readLastLogitsF16();

    oracle.resetKvCache();
    const oracle_tok2 = try oracle.prefillChunk(&turn2_prompt, 0, true);
    const oracle_lg2 = oracle.readLastLogitsF16();
    try std.testing.expectEqual(oracle_tok2, reuse_tok2);
    try std.testing.expectEqual(oracle_lg2.len, reuse_lg2.len);
    for (oracle_lg2, reuse_lg2) |o_v, r_v| {
        try std.testing.expectEqual(@as(u16, @bitCast(o_v)), @as(u16, @bitCast(r_v)));
    }
    const st1 = model.serialPrefixStats();
    try std.testing.expectEqual(@as(u64, 1), st1.hits);
    try std.testing.expectEqual(@as(u64, turn1_total_len), st1.reused_tokens);

    // 2. Tier 2 `/retry` & `/edit` branch rollback via startup-preallocated snapshots (GDN + conv1d + QSA).
    model.resetKvCache();
    const sys_part = [_]u32{ 4, 9, 14, 22, 31 };
    const branch_a_mid = [_]u32{ 40, 51, 62 };
    _ = try model.prefillChunk(&sys_part, 0, false);
    try std.testing.expect(try model.saveSerialPrefixSnapshot(0));
    _ = try model.prefillChunk(&branch_a_mid, 5, true);
    try std.testing.expect(try model.saveSerialPrefixSnapshot(1));
    // Mutate GDN/conv/QSA/token_history on Branch A past both snapshots.
    const a_d0 = try model.stepDecode(12, 8);
    _ = try model.stepDecode(a_d0, 9);
    try std.testing.expectEqual(@as(u32, 10), model.seq_len);

    // 2a. `/retry`: matches deepest snapshot slot 1 (len 8), diverges at token 8.
    const branch_retry = [_]u32{ 4, 9, 14, 22, 31, 40, 51, 62, 77, 88, 99 };
    const prep_retry = try model.prepareSerialPrefix(&branch_retry, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.snapshot_restore, prep_retry.mode);
    try std.testing.expectEqual(@as(u32, 8), prep_retry.start_pos);
    const retry_tok = try model.prefillChunk(branch_retry[8..], 8, true);
    const retry_lg = model.readLastLogitsF16();

    oracle.resetKvCache();
    const oracle_retry_tok = try oracle.prefillChunk(&branch_retry, 0, true);
    const oracle_retry_lg = oracle.readLastLogitsF16();
    try std.testing.expectEqual(oracle_retry_tok, retry_tok);
    for (oracle_retry_lg, retry_lg) |o_v, r_v| {
        try std.testing.expectEqual(@as(u16, @bitCast(o_v)), @as(u16, @bitCast(r_v)));
    }

    // 2b. `/edit`: matches shallower snapshot slot 0 (len 5), diverges at token 5; invalidates slot 1.
    const branch_edit = [_]u32{ 4, 9, 14, 22, 31, 101, 102, 103, 104 };
    const prep_edit = try model.prepareSerialPrefix(&branch_edit, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.snapshot_restore, prep_edit.mode);
    try std.testing.expectEqual(@as(u32, 5), prep_edit.start_pos);
    try std.testing.expect(!model.serial_prefix_snapshots[1].valid);
    const edit_tok = try model.prefillChunk(branch_edit[5..], 5, true);
    const edit_lg = model.readLastLogitsF16();

    oracle.resetKvCache();
    const oracle_edit_tok = try oracle.prefillChunk(&branch_edit, 0, true);
    const oracle_edit_lg = oracle.readLastLogitsF16();
    try std.testing.expectEqual(oracle_edit_tok, edit_tok);
    for (oracle_edit_lg, edit_lg) |o_v, r_v| {
        try std.testing.expectEqual(@as(u16, @bitCast(o_v)), @as(u16, @bitCast(r_v)));
    }
    const st2 = model.serialPrefixStats();
    try std.testing.expectEqual(@as(u64, 2), st2.snapshot_saves);
    try std.testing.expectEqual(@as(u64, 2), st2.snapshot_restores);

    // 3. Negative isolation tests: media_digest mismatch, LoRA slot switch, resetKvCache invalidation.
    try std.testing.expectEqual(@as(u32, 0), model.matchSerialPrefixLcp(&branch_edit, 0xCAFE_BABE));
    try std.testing.expectEqual(@as(?u32, null), try model.restoreSerialPrefixSnapshot(&branch_edit, 0xCAFE_BABE));

    model.active_lora_slot = 1;
    try std.testing.expectEqual(@as(u32, 0), model.matchSerialPrefixLcp(&branch_edit, 0));
    try std.testing.expectEqual(@as(?u32, null), try model.restoreSerialPrefixSnapshot(&branch_edit, 0));
    model.active_lora_slot = lora.NO_ADAPTER;

    model.resetKvCache();
    try std.testing.expectEqual(@as(u32, 0), model.matchSerialPrefixLcp(&branch_edit, 0));
    try std.testing.expectEqual(@as(?u32, null), try model.restoreSerialPrefixSnapshot(&branch_edit, 0));
    try std.testing.expectEqual(@as(u64, 0), model.serialPrefixMediaDigest());

    // Zero hot-path heap allocations across all Tier 1 & Tier 2 prefix operations!
    try std.testing.expectEqual(allocs_before, hot_counter.ops);
}

test "M9.26 W35 GraphModel.collectImatrixPrompt E2E: synthetic dense + qwen4_exp MoE (incl. tight-slot cold sub-windows) and zero HC entries" {
    const synth_fixtures = @import("synth_fixtures.zig");
    const gpa = std.testing.allocator;

    const assertPositiveFinite = struct {
        fn check(vals: []const f32) !void {
            try std.testing.expect(vals.len > 0);
            var sum: f64 = 0.0;
            for (vals) |v| {
                try std.testing.expect(std.math.isFinite(v));
                try std.testing.expect(v >= 0.0);
                sum += @as(f64, v);
            }
            try std.testing.expect(sum > 0.0);
        }
    }.check;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Part A: Synthetic Dense GraphModel (`gqa_full` + `dense_swiglu`).
    {
        var bundle = try synth_fixtures.buildSynthLoopDenseTestBundle(gpa, .single_pass, 1, false, false);
        defer bundle.deinit(gpa);

        var model = try GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .tree64,
            .startup_canary = false,
        });
        defer model.deinit(gpa);

        // Baseline greedy logits with `imatrix_collector == null`.
        const prompt = [_]u32{ 1, 5, 9, 17, 23, 31, 42 };
        model.resetKvCache();
        const base_next = try model.prefillChunk(&prompt, 0, true);

        // Attach offline collector and run multi-chunk `collectImatrixPrompt` (`chunk_tokens = 3`).
        var ic = try model.initImatrixCollector(gpa);
        defer ic.deinit(gpa);
        model.imatrix_collector = &ic;
        defer model.imatrix_collector = null;

        try model.collectImatrixPrompt(&prompt, 3);
        const imat_next = model.out_token_ids_host[model.last_logits_row];
        try std.testing.expectEqual(base_next, imat_next);

        const dat_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/graph_dense.dat", .{tmp.sub_path});
        defer gpa.free(dat_path);
        const summary = try ic.writeDatFile(gpa, dat_path);
        try std.testing.expectEqual(@as(u64, 1), summary.prompts_processed);
        try std.testing.expectEqual(@as(u64, prompt.len), summary.tokens_processed);
        try std.testing.expectEqual(@as(u64, 0), summary.total_experts);

        const parsed = try imatrix_mod.parseDatFile(gpa, dat_path);
        defer imatrix_mod.freeParsedDatEntries(gpa, parsed);
        // 4 layers * (q,k,v,o + gate,up,down = 7) + lm_head = 29 entries.
        try std.testing.expectEqual(@as(usize, 29), parsed.len);

        var found_q = false;
        var found_o = false;
        var found_down = false;
        var found_lm = false;
        for (parsed) |e| {
            try std.testing.expect(std.mem.indexOf(u8, e.name, "attn_hc") == null);
            try std.testing.expect(std.mem.indexOf(u8, e.name, "hc_mixer") == null);
            try std.testing.expectEqual(@as(i32, @intCast(prompt.len)), e.ncall);
            try assertPositiveFinite(e.values);
            if (std.mem.eql(u8, e.name, "layers.0.self_attn.q_proj.weight")) found_q = true;
            if (std.mem.eql(u8, e.name, "layers.3.self_attn.o_proj.weight")) found_o = true;
            if (std.mem.eql(u8, e.name, "layers.2.mlp.down_proj.weight")) found_down = true;
            if (std.mem.eql(u8, e.name, "lm_head.weight")) found_lm = true;
        }
        try std.testing.expect(found_q and found_o and found_down and found_lm);
    }

    // Part B: Synthetic `qwen4_exp` MoE (4-stream HC + GDN L0..L2 + QSA L3 + shared_expert + routed experts).
    {
        var bundle = try synth_fixtures.buildSynthQwen4Bundle(gpa, .{
            .hidden_size = 64,
            .vocab_size = 128,
            .moe_inter = 64,
            .shared_inter = 64,
            .num_experts = 8,
            .top_k = 2,
            .cold_experts_per_layer = 0,
            .max_loops = 1,
            .use_qwen4_hc = true,
            .hc_lowrank = 16,
        });
        defer bundle.deinit(gpa);

        var model = try GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .tree64,
            .startup_canary = false,
        });
        defer model.deinit(gpa);

        const prompt = [_]u32{ 2, 7, 13, 29, 41, 53, 61, 79 };
        model.resetKvCache();
        const base_next = try model.prefillChunk(&prompt, 0, true);

        var ic = try model.initImatrixCollector(gpa);
        defer ic.deinit(gpa);
        model.imatrix_collector = &ic;
        defer model.imatrix_collector = null;

        try model.collectImatrixPrompt(&prompt, 4);
        const imat_next = model.out_token_ids_host[model.last_logits_row];
        try std.testing.expectEqual(base_next, imat_next);

        const dat_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/graph_qwen4_moe.dat", .{tmp.sub_path});
        defer gpa.free(dat_path);
        const summary = try ic.writeDatFile(gpa, dat_path);
        try std.testing.expectEqual(@as(u64, 1), summary.prompts_processed);
        try std.testing.expectEqual(@as(u64, prompt.len), summary.tokens_processed);
        try std.testing.expectEqual(@as(u64, 4 * 8), summary.total_experts);
        try std.testing.expect(summary.expert_entries_written > 0);

        const parsed = try imatrix_mod.parseDatFile(gpa, dat_path);
        defer imatrix_mod.freeParsedDatEntries(gpa, parsed);

        var found_gdn_q = false;
        var found_gdn_a = false;
        var found_gdn_o = false;
        var found_qsa_q = false;
        var found_qsa_o = false;
        var found_gate = false;
        var found_sh_up = false;
        var found_sh_down = false;
        var found_ffn_down_exps = false;
        var found_exp_gate = false;
        var found_exp_up = false;
        var found_exp_down = false;
        var found_lm_head = false;

        for (parsed) |e| {
            // ADR-0035: explicitly ZERO `attn_hc`, `mlp_hc`, or `hc_mixer` entries!
            try std.testing.expect(std.mem.indexOf(u8, e.name, "attn_hc") == null);
            try std.testing.expect(std.mem.indexOf(u8, e.name, "mlp_hc") == null);
            try std.testing.expect(std.mem.indexOf(u8, e.name, "hc_mixer") == null);
            try assertPositiveFinite(e.values);

            if (std.mem.eql(u8, e.name, "layers.0.linear_attn.q_proj.weight")) found_gdn_q = true;
            if (std.mem.eql(u8, e.name, "layers.0.linear_attn.a_proj.weight")) found_gdn_a = true;
            if (std.mem.eql(u8, e.name, "layers.0.linear_attn.o_proj.weight")) found_gdn_o = true;
            if (std.mem.eql(u8, e.name, "layers.3.self_attn.q_proj.weight")) found_qsa_q = true;
            if (std.mem.eql(u8, e.name, "layers.3.self_attn.o_proj.weight")) found_qsa_o = true;
            if (std.mem.eql(u8, e.name, "layers.0.mlp.gate.weight")) found_gate = true;
            if (std.mem.eql(u8, e.name, "layers.0.mlp.shared_expert.up_proj.weight")) found_sh_up = true;
            if (std.mem.eql(u8, e.name, "layers.0.mlp.shared_expert.down_proj.weight")) found_sh_down = true;
            if (std.mem.eql(u8, e.name, "layers.0.ffn_down_exps.weight")) found_ffn_down_exps = true;
            if (std.mem.indexOf(u8, e.name, ".mlp.experts.") != null and std.mem.endsWith(u8, e.name, ".gate_proj.weight")) found_exp_gate = true;
            if (std.mem.indexOf(u8, e.name, ".mlp.experts.") != null and std.mem.endsWith(u8, e.name, ".up_proj.weight")) found_exp_up = true;
            if (std.mem.indexOf(u8, e.name, ".mlp.experts.") != null and std.mem.endsWith(u8, e.name, ".down_proj.weight")) found_exp_down = true;
            if (std.mem.eql(u8, e.name, "lm_head.weight")) found_lm_head = true;
        }

        try std.testing.expect(found_gdn_q);
        try std.testing.expect(found_gdn_a);
        try std.testing.expect(found_gdn_o);
        try std.testing.expect(found_qsa_q);
        try std.testing.expect(found_qsa_o);
        try std.testing.expect(found_gate);
        try std.testing.expect(found_sh_up);
        try std.testing.expect(found_sh_down);
        try std.testing.expect(found_ffn_down_exps);
        try std.testing.expect(found_exp_gate);
        try std.testing.expect(found_exp_up);
        try std.testing.expect(found_exp_down);
        try std.testing.expect(found_lm_head);
    }

    // Part C: Cold-expert `qwen4_exp` MoE with tight cold slot pool (`cold_slot_count = 4` < `num_experts = 12`, `top_k = 4`)
    // exercising synchronous single-stage and tight-slot sub-windowing fallback in `execMoeFfn`,
    // verified bit-exact (`summary.crc32`) against the identical all-hot model!
    {
        const cold_dir = try synth_fixtures.makeTestTempDir(gpa, "w35_cold_imatrix");
        defer {
            synth_fixtures.removeTestDir(gpa, cold_dir);
            gpa.free(cold_dir);
        }
        var bundle_hot = try synth_fixtures.buildSynthQwen4Bundle(gpa, .{
            .hidden_size = 64,
            .vocab_size = 128,
            .moe_inter = 64,
            .shared_inter = 64,
            .num_experts = 12,
            .top_k = 4,
            .cold_experts_per_layer = 0,
            .max_loops = 1,
            .use_q4_experts = true,
            .use_qwen4_hc = true,
            .hc_lowrank = 16,
        });
        defer bundle_hot.deinit(gpa);

        var bundle_cold = try synth_fixtures.buildSynthQwen4Bundle(gpa, .{
            .hidden_size = 64,
            .vocab_size = 128,
            .moe_inter = 64,
            .shared_inter = 64,
            .num_experts = 12,
            .top_k = 4,
            .cold_experts_per_layer = 10,
            .max_loops = 1,
            .use_q4_experts = true,
            .use_qwen4_hc = true,
            .hc_lowrank = 16,
            .tmp_dir = cold_dir,
        });
        defer {
            if (bundle_cold.amf_file_path) |p| synth_fixtures.removeTestFile(p);
            bundle_cold.deinit(gpa);
        }

        var m_hot = try GraphModel.loadFromBytes(gpa, bundle_hot.amf_bytes, bundle_hot.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .tree64,
            .startup_canary = false,
        });
        defer m_hot.deinit(gpa);

        var m_cold = try GraphModel.loadFromFile(gpa, bundle_cold.amf_file_path.?, bundle_cold.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .tree64,
            .cold_slot_count = 4,
            .enable_ane_predictor = false,
            .startup_canary = false,
        });
        defer m_cold.deinit(gpa);

        const prompt = [_]u32{ 3, 11, 19, 27, 35, 43, 51, 59 };

        var ic_hot = try m_hot.initImatrixCollector(gpa);
        defer ic_hot.deinit(gpa);
        m_hot.imatrix_collector = &ic_hot;
        defer m_hot.imatrix_collector = null;
        try m_hot.collectImatrixPrompt(&prompt, 8);

        var ic_cold = try m_cold.initImatrixCollector(gpa);
        defer ic_cold.deinit(gpa);
        m_cold.imatrix_collector = &ic_cold;
        defer m_cold.imatrix_collector = null;
        try m_cold.collectImatrixPrompt(&prompt, 8);

        try std.testing.expectEqual(
            m_hot.out_token_ids_host[m_hot.last_logits_row],
            m_cold.out_token_ids_host[m_cold.last_logits_row],
        );

        const hot_dat = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/graph_qwen4_hot_ref.dat", .{tmp.sub_path});
        defer gpa.free(hot_dat);
        const cold_dat = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/graph_qwen4_cold.dat", .{tmp.sub_path});
        defer gpa.free(cold_dat);

        const sum_hot = try ic_hot.writeDatFile(gpa, hot_dat);
        const sum_cold = try ic_cold.writeDatFile(gpa, cold_dat);
        try std.testing.expect(sum_cold.expert_entries_written >= 4 * 4);
        try std.testing.expectEqual(sum_hot.entries_written, sum_cold.entries_written);
        try std.testing.expectEqual(sum_hot.expert_entries_written, sum_cold.expert_entries_written);
        try std.testing.expectEqual(sum_hot.bytes_written, sum_cold.bytes_written);
        try std.testing.expectEqual(sum_hot.crc32, sum_cold.crc32);

        const parsed = try imatrix_mod.parseDatFile(gpa, cold_dat);
        defer imatrix_mod.freeParsedDatEntries(gpa, parsed);
        for (parsed) |e| {
            try std.testing.expect(std.mem.indexOf(u8, e.name, "attn_hc") == null);
            try std.testing.expect(std.mem.indexOf(u8, e.name, "hc_mixer") == null);
            try assertPositiveFinite(e.values);
        }
    }
}
