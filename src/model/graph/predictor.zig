//! ANE cross-layer MoE expert predictor integration for the `GraphModel`
//! cold-expert runtime (`A2`, ADR-0030 pending item 2).
//!
//! Ports the proven `Qwen3Model` consumption pattern
//! (`src/model/qwen3/gpu_ane_exec.zig`) onto the graph executor:
//!
//! - **Predictor input** — for `qwen4`-family hyper-connected hybrids the MoE
//!   router input is the `HcPre`-mixed, normalized `x_norm` row of the layer
//!   currently executing (NOT a raw residual hidden state). There is no
//!   separate post-attention layernorm in front of the router, so the
//!   predictor weights are the RAW dequantized router gate weights with no
//!   norm folding whatsoever. The cross-layer hypothesis is `u_l ≈ u_{l+k}`.
//! - **Selection semantics** — for this artifact family there is no router
//!   bias / group routing, and sigmoid scoring is monotonic, so plain top-k
//!   ranking on raw logits exactly matches the live routing decision.
//! - **Consumption loop** — inside `execMoeFfn`'s cold path, immediately after
//!   the post-RouteTopK `flushFrame` (the existing per-layer CPU rendezvous
//!   where `x_norm_host` is host-valid): drain the prediction submitted one
//!   layer earlier and issue non-blocking `ExpertCache.prefetch` calls for
//!   upcoming layers, then submit this layer's router input for prediction.
//!
//! Weight extraction runs once at load time from the wired weight shards
//! (unified memory, host-visible) — zero dynamic heap allocation on the
//! inference hot path.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const quant = @import("../../quant/spec.zig");
const cache_mod = @import("../../storage/cache.zig");
const tree_mod = @import("../../spec/tree.zig");
const predictor_mod = @import("../../ane/predictor.zig");
const model_types = @import("model_types.zig");
const config_mod = @import("config.zig");

const GraphModel = model_types.GraphModel;
const GraphLayerWeights = model_types.GraphLayerWeights;
const WeightShard = model_types.WeightShard;

/// Deliberately a subset of `GraphLoadError` so extraction can be `try`ed
/// directly from the loader.
pub const GraphAneError = error{
    InvalidConfig,
    MissingTensor,
    UnsupportedDType,
    OutOfMemory,
};

/// Host-side extraction of one layer's raw MoE router gate weights
/// (`[num_experts, hidden_size]` fp16) from a wired weight shard. The router
/// for the `qwen4-35b-a3b` artifact family is `q4_affine` group-64 row-major;
/// fp16/bf16 unquantized routers are copied/converted directly. No norm
/// folding — the graph runtime's router input is already the normalized,
/// hyper-connection-mixed `x_norm` vector.
pub fn extractRouterWeightsF16Host(
    allocator: std.mem.Allocator,
    shard_bytes: []const u8,
    layer: *const GraphLayerWeights,
    num_experts: usize,
    hidden_size: usize,
) (GraphAneError)![]f16 {
    const n = num_experts;
    const k = hidden_size;
    const out = try allocator.alloc(f16, n * k);
    errdefer allocator.free(out);

    const w_off: usize = @intCast(layer.router_binding.offset);

    if (layer.router_quant_dtype) |rqd| {
        // Quantized router (`q2/q3/q4_affine`, group 64, affine scale/bias
        // params trailing the packed weights inside the same blob).
        const sb_bind = layer.router_scale_bias orelse return error.MissingTensor;
        const sb_off: usize = @intCast(sb_bind.offset);
        switch (rqd) {
            .q4_affine => {
                const Ops = quant.QuantOps(.{ .bits = .q4, .group_size = 64 });
                const groups = Ops.groupsPerRow(k) catch return error.InvalidConfig;
                const rb = Ops.rowWeightBytes(k) catch return error.InvalidConfig;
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
                const groups = Ops.groupsPerRow(k) catch return error.InvalidConfig;
                const rb = Ops.rowWeightBytes(k) catch return error.InvalidConfig;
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
                const groups = Ops.groupsPerRow(k) catch return error.InvalidConfig;
                const rb = Ops.rowWeightBytes(k) catch return error.InvalidConfig;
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
            else => return error.UnsupportedDType,
        }
        return out;
    }

    switch (layer.router_dtype) {
        .f16 => {
            const src: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, shard_bytes[w_off .. w_off + n * k * 2]));
            @memcpy(out, src);
        },
        .bf16 => {
            const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, shard_bytes[w_off .. w_off + n * k * 2]));
            for (src, 0..) |bits, i| out[i] = @floatCast(quant.bf16ToF32(bits));
        },
        .f32 => {
            const src: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, shard_bytes[w_off .. w_off + n * k * 4]));
            for (src, 0..) |v, i| out[i] = @floatCast(v);
        },
    }
    return out;
}

/// Extracts every layer's raw router gate weights from the loader's wired
/// weight shards. Non-MoE (dense) layers have no router tensor at all; their
/// bank slices are zero-filled so the overlapped predictor bank stays
/// layer-aligned (their outputs are never consumed). Caller owns each
/// returned slice and the outer slice.
pub fn extractAllRouterWeightsF16(
    allocator: std.mem.Allocator,
    weight_shards: []const WeightShard,
    layers: []const GraphLayerWeights,
    config: config_mod.GraphConfig,
    num_experts: usize,
    hidden_size: usize,
) (GraphAneError)![][]f16 {
    const routers = try allocator.alloc([]f16, layers.len);
    var built: usize = 0;
    errdefer {
        for (routers[0..built]) |r| allocator.free(r);
        allocator.free(routers);
    }
    for (layers, 0..) |*layer, l| {
        if (config.layerFfnKind(@intCast(l)) != .moe_swiglu) {
            const zeros = try allocator.alloc(f16, num_experts * hidden_size);
            @memset(zeros, 0);
            routers[l] = zeros;
            built += 1;
            continue;
        }
        var shard_bytes: ?[]const u8 = null;
        for (weight_shards) |*ws| {
            if (layer.router_binding.buffer.handle == ws.buffer.handle) {
                shard_bytes = ws.arena.bytes();
                break;
            }
        }
        const sb = shard_bytes orelse return error.MissingTensor;
        routers[l] = try extractRouterWeightsF16Host(allocator, sb, layer, num_experts, hidden_size);
        built += 1;
    }
    return routers;
}

/// In-memory compilation of the full-bank overlapped ANE predictor from raw
/// dequantized router weights. Mirrors `Qwen3Model.buildAnePredictor` minus
/// the post-attention-norm folding (absent in hyper-connected qwen4-family
/// router inputs).
pub fn compileInMemory(
    allocator: std.mem.Allocator,
    device: metal.Device,
    num_layers: u32,
    num_experts: u32,
    hidden_size: u32,
    top_k: u32,
    lookahead_layers: u32,
    max_tokens: u32,
    enable_async_thread: bool,
    routers: []const []const f16,
) predictor_mod.AneExpertPredictor.Error!*predictor_mod.AneExpertPredictor {
    const clamped_la: u32 = @min(lookahead_layers, num_layers - 1);
    const pcfg: predictor_mod.PredictorConfig = .{
        .num_layers = num_layers,
        .num_experts = num_experts,
        .hidden_size = hidden_size,
        .lookahead_layers = clamped_la,
        .max_tokens = max_tokens,
        .top_k = top_k,
        .compute_units = .cpu_and_neural_engine,
        .enable_async_thread = enable_async_thread,
    };
    return predictor_mod.AneExpertPredictor.initFromRouterWeights(allocator, device, pcfg, routers);
}

/// Reaps the in-flight async ANE prediction (submitted one layer earlier) and
/// issues non-blocking NVMe prefetches for predicted cold experts of upcoming
/// layers (`> cur_layer`). Queue backpressure (`QueueFull`) or eviction
/// exhaustion (`NoEvictableSlot`) simply stops issuing further prefetches —
/// never errors the decode step. Mirrors `drainAnePrefetch` in qwen3.
/// Admission policy for the raw-linear cross-layer predictor (ADR-0030 item
/// 2). Offline cache-replay simulation on captured `bench-a2-graph` traces
/// (128-slot cache, qwen4-35b) established:
///
///   - Delta-1-only admission dominates: candidates for `l+2`/`l+3` are
///     strictly superseded one layer later by fresher delta-1 predictions of
///     the same target at higher recall, so admitting them mostly burns NVMe
///     queue depth on soon-to-be-unused experts (miss-saved-per-byte drops
///     from 0.21 to 0.09 when deep-lookahead candidates are mixed in).
///   - Rank depth 2 per target layer: rank-1 precision is ~0.79 (delta-1)
///     while rank-2 is ~0.73; deeper ranks decay fast and thrash the cache.
///
/// These constants are deliberately plain module-level values — the learned
/// predictor iteration (item 2 continuation) revisits this policy.
/// Runtime policy governing `A2` ANE cross-layer prefetch submission (`M9.13.1`, `A4`).
pub const AnePolicy = enum(u8) {
    /// Default: run post-`commit()` async ANE prefetch during warmup and low/medium
    /// cache-hit regimes, and automatically bypass ANE with hysteresis once
    /// deterministic window hit rate enters the high-hit fast-storage regime where
    /// `-A` avoids bus/NVMe contention and SSD read amplification.
    auto,
    /// Always run post-`commit()` async ANE prefetch (never auto-bypass; useful
    /// for controlled A/B profiling or slow-storage workloads).
    always,
    /// Disable ANE predictor compilation and execution completely (equivalent to `-A`).
    off,

    pub fn parse(raw: []const u8) error{InvalidFlagValue}!AnePolicy {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "always")) return .always;
        if (std.mem.eql(u8, raw, "off")) return .off;
        return error.InvalidFlagValue;
    }

    pub fn label(self: AnePolicy) []const u8 {
        return switch (self) {
            .auto => "auto",
            .always => "always",
            .off => "off",
        };
    }
};

/// Zero-allocation, 100% deterministic rolling-window auto-bypass controller for
/// `A2` ANE cross-layer prefetch (`M9.13.1`, `A4`, ADR-0031 §9).
///
/// Uses only exact `ExpertCache` hit/miss counters (never noisy wall-clock timers)
/// so mechanism counters (`sync_misses`, `cold_hit_rate`, `cold_bytes_read`,
/// `token_ids`) remain strictly reproducible across runs.
pub const AneAutoGate = struct {
    /// Warmup cold-MoE layer count before auto-bypass may engage (`12` tokens x `40` layers).
    pub const DEFAULT_WARMUP_LAYERS: u64 = 480;
    /// Rolling evaluation window in cold-MoE layers (`6` tokens x `40` layers),
    /// wide enough to avoid short-burst boilerplate flapping on tight `512`-slot caches.
    pub const DEFAULT_WINDOW_LAYERS: u64 = 240;
    /// Fast cold-media sidecar (`--cold-media` internal NVMe) bypass / resume hysteresis thresholds.
    pub const FAST_MEDIA_BYPASS_HIT_RATE: f64 = 0.75;
    pub const FAST_MEDIA_RESUME_HIT_RATE: f64 = 0.65;
    /// Base/slower storage (e.g. external USB without `--cold-media`) hysteresis thresholds.
    pub const BASE_MEDIA_BYPASS_HIT_RATE: f64 = 0.90;
    pub const BASE_MEDIA_RESUME_HIT_RATE: f64 = 0.80;

    policy: AnePolicy = .auto,
    fast_media: bool = false,
    warmup_layers: u64 = DEFAULT_WARMUP_LAYERS,
    window_layers: u64 = DEFAULT_WINDOW_LAYERS,
    bypassed: bool = false,
    total_eval_layers: u64 = 0,
    window_eval_layers: u64 = 0,
    window_hits: u64 = 0,
    window_misses: u64 = 0,
    last_window_hit_rate: f64 = 0.0,

    pub fn init(policy: AnePolicy, fast_media: bool) AneAutoGate {
        return .{
            .policy = policy,
            .fast_media = fast_media,
            .bypassed = (policy == .off),
        };
    }

    pub fn bypassThreshold(self: *const AneAutoGate) f64 {
        return if (self.fast_media) FAST_MEDIA_BYPASS_HIT_RATE else BASE_MEDIA_BYPASS_HIT_RATE;
    }

    pub fn resumeThreshold(self: *const AneAutoGate) f64 {
        return if (self.fast_media) FAST_MEDIA_RESUME_HIT_RATE else BASE_MEDIA_RESUME_HIT_RATE;
    }

    pub fn reset(self: *AneAutoGate) void {
        self.bypassed = (self.policy == .off);
        self.total_eval_layers = 0;
        self.window_eval_layers = 0;
        self.window_hits = 0;
        self.window_misses = 0;
        self.last_window_hit_rate = 0.0;
    }

    pub fn shouldSubmit(self: *const AneAutoGate) bool {
        return switch (self.policy) {
            .off => false,
            .always => true,
            .auto => !self.bypassed,
        };
    }

    /// Observes one `loop_step == 0, m == 1` decode cold-MoE layer using exact
    /// per-layer `(d_hits, d_misses)` deltas from `acquireLayerBatchPinned` (never
    /// global cumulative cache counters, preventing contamination from `m > 1`
    /// prefill/tree passes, `loop_step >= 1` pinned re-routes, or multi-turn `serve`).
    /// Returns `true` iff `self.bypassed` changed state on this window boundary.
    pub fn observeLayerDelta(self: *AneAutoGate, d_hits: u64, d_misses: u64) bool {
        if (self.policy != .auto) return false;
        const eff_window = @max(@as(u64, 1), self.window_layers);
        self.total_eval_layers += 1;
        // Exclude initial cold-fill layers before the first decision window (`warmup -| eff_window`).
        const accum_start = self.warmup_layers -| eff_window;
        if (self.total_eval_layers <= accum_start) return false;

        self.window_hits += d_hits;
        self.window_misses += d_misses;
        self.window_eval_layers += 1;
        if (self.total_eval_layers < self.warmup_layers or self.window_eval_layers < eff_window) {
            return false;
        }

        const win_hits = self.window_hits;
        const win_total = win_hits + self.window_misses;
        self.window_hits = 0;
        self.window_misses = 0;
        self.window_eval_layers = 0;
        if (win_total == 0) return false;

        const hr = @as(f64, @floatFromInt(win_hits)) / @as(f64, @floatFromInt(win_total));
        self.last_window_hit_rate = hr;
        const was_bypassed = self.bypassed;
        if (!self.bypassed and hr >= self.bypassThreshold()) {
            self.bypassed = true;
        } else if (self.bypassed and hr < self.resumeThreshold()) {
            self.bypassed = false;
        }
        return self.bypassed != was_bypassed;
    }
};

/// Valid inclusive bounds for `GraphLoadOptions.ane_admit_ranks` (`M9.13`).
pub const MIN_ANE_ADMIT_RANKS: u32 = 1;
pub const DEFAULT_ANE_ADMIT_RANKS: u32 = 2;
pub const MAX_ANE_ADMIT_RANKS: u32 = 3;

const ADMIT_MAX_DELTA: u32 = 1;

/// Validates `GraphLoadOptions.ane_admit_ranks` (valid range `1..3`, default `2`).
pub fn validateAneAdmitRanks(ranks: u32) error{InvalidConfig}!u32 {
    if (ranks < MIN_ANE_ADMIT_RANKS or ranks > MAX_ANE_ADMIT_RANKS) {
        return error.InvalidConfig;
    }
    return ranks;
}

/// Filters score-sorted ANE prefetch candidates by delta (`<= ADMIT_MAX_DELTA`)
/// and per-layer rank cap (`admit_ranks`, clamped to `1..3`, default `2`),
/// issuing non-blocking `ExpertCache.prefetch` calls and absorbing backpressure.
/// Returns the number of candidates admitted.
pub fn admitAneCandidates(
    expert_cache: *cache_mod.ExpertCache,
    cands: []const predictor_mod.PrefetchCandidate,
    cur_layer: usize,
    admit_ranks: u32,
) cache_mod.CacheError!u32 {
    const clamped_ranks: u32 = std.math.clamp(admit_ranks, MIN_ANE_ADMIT_RANKS, MAX_ANE_ADMIT_RANKS);
    const admit_top_m: u32 = ADMIT_MAX_DELTA * clamped_ranks;
    var admitted: u32 = 0;
    var per_layer_taken: [predictor_mod.MAX_LOOKAHEAD + 1]u32 = @splat(0);
    // The engine emits candidates score-sorted globally across layers; the
    // per-layer rank cap below reorders that into per-target-layer depth.
    for (cands) |cand| {
        if (admitted >= admit_top_m) break;
        if (cand.layer <= cur_layer) continue;
        const delta: u32 = cand.layer - @as(u32, @intCast(cur_layer));
        if (delta > ADMIT_MAX_DELTA) continue;
        if (delta > per_layer_taken.len) continue;
        if (per_layer_taken[delta - 1] >= clamped_ranks) continue;
        _ = expert_cache.prefetch(cand.layer, cand.expert) catch |err| switch (err) {
            error.QueueFull, error.NoEvictableSlot => break,
            else => return err,
        };
        per_layer_taken[delta - 1] += 1;
        admitted += 1;
    }
    return admitted;
}

/// Non-blocking poll of an in-flight ANE prediction (`M9.13.1`, `A4`).
/// Returns `true` iff a completed prediction was drained (zero futex wait).
/// Admits delta-1 candidates when `allow_admit` is true and the response belongs
/// to `expected_step_id` with target layer `ane_inflight_layer + 1 >= min_target_layer`.
pub fn tryDrainAnePrefetch(
    crt: anytype,
    expected_step_id: u64,
    min_target_layer: u32,
    allow_admit: bool,
) (cache_mod.CacheError || predictor_mod.AneExpertPredictor.Error)!bool {
    if (!crt.ane_inflight) return false;
    const pred = crt.ane_predictor orelse {
        crt.ane_inflight = false;
        return false;
    };
    const engine_top_m: u32 = @intCast(crt.pred_cands.len);
    // `tryPollAsync` pops `resp` and releases `slot_inflight` before returning any error;
    // clear `ane_inflight` on error so `errdefer` -> `settleAneInflight` never deadlocks.
    const ares_opt = pred.tryPollAsync(engine_top_m, crt.cold_masks_by_layer, &crt.pred_bitsets, &crt.pred_cands) catch |err| {
        crt.ane_inflight = false;
        return err;
    };
    const ares = ares_opt orelse return false;
    crt.ane_inflight = false;

    const fresh = allow_admit and
        crt.ane_inflight_step_id == expected_step_id and
        (@as(u64, crt.ane_inflight_layer) + 1 >= @as(u64, min_target_layer));
    if (fresh) {
        _ = try admitAneCandidates(
            &crt.expert_cache,
            crt.pred_cands[0..ares.result.prefetch_count],
            crt.ane_inflight_layer,
            crt.ane_admit_ranks,
        );
    }
    return true;
}

/// Blocking drain of an in-flight ANE prediction invoked inside the post-`commit()` /
/// pre-`waitWithTimeoutDrain` window (`M9.13.1`, `A4`), overlapping ANE wait and
/// E-core NVMe prefetch admission with asynchronous GPU execution.
/// Returns `true` iff an in-flight prediction was drained.
pub fn drainAnePrefetchAfterCommit(
    crt: anytype,
    expected_step_id: u64,
    min_target_layer: u32,
    allow_admit: bool,
) (cache_mod.CacheError || predictor_mod.AneExpertPredictor.Error)!bool {
    if (!crt.ane_inflight) return false;
    const pred = crt.ane_predictor orelse {
        crt.ane_inflight = false;
        return false;
    };
    const engine_top_m: u32 = @intCast(crt.pred_cands.len);
    // Always clear `ane_inflight` once `waitAsync` pops `resp` (even on `resp.err`/unpack error)
    // so downstream `errdefer` -> `settleAneInflight` never blocks forever on an empty ring.
    defer crt.ane_inflight = false;
    const ares = try pred.waitAsync(engine_top_m, crt.cold_masks_by_layer, &crt.pred_bitsets, &crt.pred_cands);

    const fresh = allow_admit and
        crt.ane_inflight_step_id == expected_step_id and
        (@as(u64, crt.ane_inflight_layer) + 1 >= @as(u64, min_target_layer));
    if (fresh) {
        _ = try admitAneCandidates(
            &crt.expert_cache,
            crt.pred_cands[0..ares.result.prefetch_count],
            crt.ane_inflight_layer,
            crt.ane_admit_ranks,
        );
    }
    return true;
}

/// Legacy same-layer blocking drain kept for direct unit tests; production decode
/// uses `tryDrainAnePrefetch` + post-`commit()` `drainAnePrefetchAfterCommit`.
pub fn drainAnePrefetch(
    crt: anytype,
    cur_layer: usize,
    m: u32,
) (cache_mod.CacheError || predictor_mod.AneExpertPredictor.Error)!void {
    if (!crt.ane_inflight) return;
    const pred = crt.ane_predictor orelse {
        crt.ane_inflight = false;
        return;
    };
    _ = m;
    const engine_top_m: u32 = @intCast(crt.pred_cands.len);
    // Always clear `ane_inflight` once `waitAsync` pops `resp` (even on `resp.err`/unpack error)
    // so downstream `errdefer` -> `settleAneInflight` never blocks forever on an empty ring.
    defer crt.ane_inflight = false;
    const ares = try pred.waitAsync(engine_top_m, crt.cold_masks_by_layer, &crt.pred_bitsets, &crt.pred_cands);

    // Staleness guard: the drain must pair with the same-layer submit.
    if (crt.ane_inflight_layer != @as(u32, @intCast(cur_layer))) return;

    _ = try admitAneCandidates(
        &crt.expert_cache,
        crt.pred_cands[0..ares.result.prefetch_count],
        cur_layer,
        crt.ane_admit_ranks,
    );
}

/// Submits this layer's router input (`x_norm` row 0, host-valid after the
/// post-RouteTopK frame flush) for async cross-layer prediction of layers
/// `l + 1 .. l + lookahead`, stamped with `step_id` for cross-step staleness checks.
pub fn submitAnePredictionForStep(
    crt: anytype,
    x_norm_row0: []const f16,
    l: usize,
    num_layers: usize,
    m: u32,
    step_id: u64,
) predictor_mod.AneExpertPredictor.Error!void {
    const pred = crt.ane_predictor orelse return;
    if (l + 1 >= num_layers) return;
    if (m > pred.config.max_tokens) return;
    try pred.writeInputHiddenF16(x_norm_row0, m);
    const pushed = try pred.submitAsync(crt.ane_req_seq, @intCast(l), m);
    if (pushed) {
        crt.ane_req_seq += 1;
        crt.ane_inflight = true;
        crt.ane_inflight_layer = @intCast(l);
        if (@hasField(@TypeOf(crt.*), "ane_inflight_step_id")) {
            crt.ane_inflight_step_id = step_id;
        }
    }
}

/// Convenience wrapper for tests without explicit step-generation tracking.
pub fn submitAnePrediction(
    crt: anytype,
    x_norm_row0: []const f16,
    l: usize,
    num_layers: usize,
    m: u32,
) predictor_mod.AneExpertPredictor.Error!void {
    return submitAnePredictionForStep(crt, x_norm_row0, l, num_layers, m, 0);
}

/// Waits out any in-flight prediction; used on runtime teardown and forward `errdefer`
/// so the worker thread never outlives its rings or leaks a double-buffer slot.
/// Never panics on async prediction errors (logs a warning and clears `ane_inflight`
/// since `waitAsync` already popped `resp` and released `slot_inflight`).
pub fn settleAneInflight(crt: anytype) void {
    if (!crt.ane_inflight) return;
    defer crt.ane_inflight = false;
    if (crt.ane_predictor) |pred| {
        _ = pred.waitAsync(0, null, &crt.pred_bitsets, &crt.pred_cands) catch |err| {
            std.log.warn("ColdRuntime settle waitAsync failed: {}", .{err});
        };
    }
}

/// Rank depth admitted per layer from the learned `.xlp` predictor. Offline
/// cache-replay simulation on the 90-prompt calibration corpus (1440 steps ×
/// 40 layers, 128 cache slots) ranks the admission policies:
///
///   - rank-1: misses −28% at 13.5 MB/tok NVMe (0.95 miss-saved per admission)
///   - rank-2: misses −51% at 24.9 MB/tok (0.93) — within 3 pts of oracle-r2
///   - rank-3: misses −67% at 33.3 MB/tok (0.91)
///   - rank-4: misses −77% at 38.8 MB/tok (0.90)
///
/// Rank-2 is the conservative default: recall at ranks 1–2 is near-oracle
/// while deeper ranks increasingly admit cache-thrashing noise. The constant
/// is deliberately module-level like the raw-linear policy above; the
/// `--xlp-ranks` experiment knob is a follow-up if live A/B disagrees.
pub const XLP_ADMIT_RANKS: u32 = 2;

/// Runs the learned `.xlp` predictor for layer `l` synchronously on the CPU
/// and admits the top-ranked predicted cold experts of layer `l + 1` for
/// non-blocking NVMe prefetch. Called at the post-RouteTopK rendezvous where
/// the input (`x_norm` row 0) is host-valid; synchronous execution (~40 µs
/// measured) is correct-by-construction w.r.t. prediction freshness and
/// maximizes NVMe lead time (the remainder of layer `l` plus the attention
/// phase of `l + 1`). Backpressure is absorbed exactly like the ANE path:
/// `QueueFull`/`NoEvictableSlot` stop further admissions for this layer.
pub fn runXlpAdmission(
    crt: anytype,
    x_norm_row0: []const f16,
    l: usize,
    num_layers: usize,
) cache_mod.CacheError!void {
    const xp = crt.xlp orelse return;
    if (l + 1 >= num_layers) return;
    if (l >= xp.pairs.len) return;
    const target: u32 = @intCast(l + 1);
    if (target >= crt.cold_masks_by_layer.len) return;

    const logits = xp.inferDelta1(@intCast(l), x_norm_row0, null);
    const mask = crt.cold_masks_by_layer[target];

    // Partial-selection top-8 pass over expert logits (insertion into a small
    // sorted array is far cheaper than a full sort at ne = 256).
    const TOPN = 8;
    var top_idx: [TOPN]u32 = @splat(0);
    var top_val: [TOPN]f32 = @splat(-std.math.inf(f32));
    var n_top: u32 = 0;
    for (logits, 0..) |v, e| {
        if (n_top < TOPN or v > top_val[n_top - 1]) {
            const lim: u32 = if (n_top < TOPN) n_top else TOPN - 1;
            var pos: u32 = 0;
            while (pos < lim and top_val[pos] >= v) pos += 1;
            var j: u32 = lim;
            while (j > pos) : (j -= 1) {
                top_val[j] = top_val[j - 1];
                top_idx[j] = top_idx[j - 1];
            }
            top_val[pos] = v;
            top_idx[pos] = @intCast(e);
            if (n_top < TOPN) n_top += 1;
        }
    }

    var admitted: u32 = 0;
    for (0..n_top) |ri| {
        if (admitted >= XLP_ADMIT_RANKS) break;
        const e = top_idx[ri];
        if (!mask.contains(e)) continue;
        _ = crt.expert_cache.prefetch(@intCast(target), @intCast(e)) catch |err| switch (err) {
            error.QueueFull, error.NoEvictableSlot => break,
            else => return err,
        };
        admitted += 1;
    }
}

test "M9.13 ane_admit_ranks validation (1..3) and admitAneCandidates rank sweep" {
    const gpa = std.testing.allocator;
    const page = @import("../../mem/page.zig");
    const budget_mod = @import("../../mem/budget.zig");
    const aio = @import("../../storage/aio.zig");
    const expert = @import("../../expert/source.zig");

    // 1. Range validation: only 1, 2, 3 are valid; 0 and >= 4 return error.InvalidConfig.
    try std.testing.expectError(error.InvalidConfig, validateAneAdmitRanks(0));
    try std.testing.expectEqual(@as(u32, 1), try validateAneAdmitRanks(1));
    try std.testing.expectEqual(@as(u32, 2), try validateAneAdmitRanks(2));
    try std.testing.expectEqual(@as(u32, 3), try validateAneAdmitRanks(3));
    try std.testing.expectError(error.InvalidConfig, validateAneAdmitRanks(4));
    try std.testing.expectError(error.InvalidConfig, validateAneAdmitRanks(std.math.maxInt(u32)));

    // 2. Verify admitAneCandidates admits exactly 1, 2, or 3 delta-1 cold candidates per layer
    //    and skips delta == 0 (layer <= cur_layer) and delta > 1.
    const ps = page.APPLE_PAGE_SIZE;
    const num_layers: u16 = 3;
    const num_experts: u16 = 6;
    const triple_bytes: usize = 3 * ps;
    const total_file_bytes: usize = @as(usize, num_layers) * @as(usize, num_experts) * triple_bytes;

    const pid = std.c.getpid();
    const path_z = try std.fmt.allocPrintSentinel(gpa, "/tmp/aminfer_m913_pred_admit_{d}.bin", .{pid}, 0);
    defer gpa.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    try std.testing.expect(fd >= 0);
    defer {
        _ = std.c.close(fd);
        _ = std.c.unlink(path_z.ptr);
    }
    const zero_page = try gpa.alloc(u8, ps);
    defer gpa.free(zero_page);
    @memset(zero_page, 0x3C);
    var written: usize = 0;
    while (written < total_file_bytes) {
        const w = std.c.write(fd, zero_page.ptr, @min(ps, total_file_bytes - written));
        try std.testing.expect(w > 0);
        written += @intCast(w);
    }

    const cands = [_]predictor_mod.PrefetchCandidate{
        .{ .layer = 0, .expert = 0, .score = 0.99 }, // cur_layer -> skipped
        .{ .layer = 2, .expert = 0, .score = 0.95 }, // delta-2 -> skipped
        .{ .layer = 1, .expert = 0, .score = 0.90 }, // delta-1 rank 1
        .{ .layer = 1, .expert = 1, .score = 0.85 }, // delta-1 rank 2
        .{ .layer = 1, .expert = 2, .score = 0.80 }, // delta-1 rank 3
        .{ .layer = 1, .expert = 3, .score = 0.75 }, // delta-1 rank 4 (never admitted at max 3)
    };

    const spec: cache_mod.PoolSpec = .{
        .num_slots = 8,
        .gate_blob_bytes = ps,
        .up_blob_bytes = ps,
        .down_blob_bytes = ps,
    };
    const pool_bytes = try spec.totalBytes();
    const bud: budget_mod.Budget = .{
        .limit_bytes = pool_bytes * 2,
        .binding_limit = .physical_headroom,
        .raw_limit_bytes = pool_bytes * 2,
    };

    for ([_]u32{ 1, 2, 3 }) |ranks| {
        var pool = try cache_mod.ExpertSlotPool.initOwned(bud, null, spec);
        defer pool.deinit();
        var reader = try aio.AsyncExpertReader.init(gpa, .{
            .backend = .ecore_pread,
            .max_inflight = 16,
            .worker_count = 1,
        });
        defer reader.deinit(gpa);
        var cache = try cache_mod.ExpertCache.init(gpa, &pool, &reader, .{
            .num_layers = num_layers,
            .num_experts = num_experts,
            .working_set_ratio_pct = 0,
        });
        defer cache.deinit(gpa);

        for (0..num_layers) |l| {
            for (0..num_experts) |e| {
                const base_off: u64 = (@as(u64, l) * num_experts + e) * triple_bytes;
                try cache.registerCold(@intCast(l), @intCast(e), .{
                    .fd = fd,
                    .gate = try expert.NvmeExpert.init(0, base_off, ps),
                    .up = try expert.NvmeExpert.init(0, base_off + ps, ps),
                    .down = try expert.NvmeExpert.init(0, base_off + 2 * ps, ps),
                });
            }
        }

        const admitted = try admitAneCandidates(&cache, &cands, 0, ranks);
        try cache.drainInflight();
        try std.testing.expectEqual(ranks, admitted);
        try std.testing.expectEqual(@as(u64, ranks), cache.telemetry().prefetch_submitted);
        try std.testing.expectEqual(@as(u64, ranks), cache.telemetry().unused_prefetched_resident);

        // Verify exact admitted experts on layer 1 and zero admissions on layer 0 / layer 2.
        try std.testing.expect(!cache.isResidentOrInflight(0, 0));
        try std.testing.expect(!cache.isResidentOrInflight(2, 0));
        for (0..4) |e| {
            const expected_in = e < ranks;
            try std.testing.expectEqual(expected_in, cache.isResidentOrInflight(1, @intCast(e)));
        }
    }
}

test "M9.13 drainAnePrefetch end-to-end lookahead=3 distractor resilience on tight 4-slot pool" {
    const gpa = std.testing.allocator;
    const page = @import("../../mem/page.zig");
    const budget_mod = @import("../../mem/budget.zig");
    const aio = @import("../../storage/aio.zig");
    const expert = @import("../../expert/source.zig");

    const device = try metal.Device.open();
    defer device.close();

    const num_layers: u32 = 4;
    const num_experts: u32 = 8;
    const hidden_size: u32 = 64;
    const lookahead: u32 = 3;

    // Craft router weights for x = [1, 0, ..., 0]:
    // - L2 and L3 each have 4 peaked cold experts (~0.250 softmax each -> 8 global distractors),
    // - L1 has flatter logits so its top-3 experts {5, 3, 1} (~0.191, ~0.156, ~0.128)
    //   sit at global ranks 9, 10, 11 behind all 8 L2/L3 distractors.
    var routers_owned: [num_layers][]f16 = undefined;
    var ro_built: usize = 0;
    defer for (0..ro_built) |i| gpa.free(routers_owned[i]);
    var ro_slices: [num_layers][]const f16 = undefined;
    for (0..num_layers) |l| {
        const w = try gpa.alloc(f16, num_experts * hidden_size);
        @memset(w, @as(f16, 0.0));
        if (l == 1) {
            w[5 * hidden_size] = @floatCast(@as(f32, 0.6));
            w[3 * hidden_size] = @floatCast(@as(f32, 0.4));
            w[1 * hidden_size] = @floatCast(@as(f32, 0.2));
        } else if (l == 2 or l == 3) {
            for (0..4) |e| w[e * hidden_size] = @floatCast(@as(f32, 4.0));
            for (4..num_experts) |e| w[e * hidden_size] = @floatCast(@as(f32, -4.0));
        }
        routers_owned[l] = w;
        ro_slices[l] = w;
        ro_built += 1;
    }

    const pred = try compileInMemory(
        gpa,
        device,
        num_layers,
        num_experts,
        hidden_size,
        2,
        lookahead,
        1,
        true,
        &ro_slices,
    );
    defer pred.deinit(gpa);

    const ps = page.APPLE_PAGE_SIZE;
    const triple_bytes: usize = 3 * ps;
    const total_file_bytes: usize = @as(usize, num_layers) * @as(usize, num_experts) * triple_bytes;

    const pid = std.c.getpid();
    const path_z = try std.fmt.allocPrintSentinel(gpa, "/tmp/aminfer_m913_drain_e2e_{d}.bin", .{pid}, 0);
    defer gpa.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    try std.testing.expect(fd >= 0);
    defer {
        _ = std.c.close(fd);
        _ = std.c.unlink(path_z.ptr);
    }
    const fill_page = try gpa.alloc(u8, ps);
    defer gpa.free(fill_page);
    @memset(fill_page, 0x2A);
    var written: usize = 0;
    while (written < total_file_bytes) {
        const w = std.c.write(fd, fill_page.ptr, @min(ps, total_file_bytes - written));
        try std.testing.expect(w > 0);
        written += @intCast(w);
    }

    // Tight 4-slot pool (`4 / 4 = 1`) ensures the old `engine_top_m` formula would have
    // hard-capped admissions to 1 (and L2/L3 distractors would have dropped all L1 experts).
    const spec: cache_mod.PoolSpec = .{
        .num_slots = 4,
        .gate_blob_bytes = ps,
        .up_blob_bytes = ps,
        .down_blob_bytes = ps,
    };
    const pool_bytes = try spec.totalBytes();
    const bud: budget_mod.Budget = .{
        .limit_bytes = pool_bytes * 2,
        .binding_limit = .physical_headroom,
        .raw_limit_bytes = pool_bytes * 2,
    };

    var cold_masks: [num_layers]tree_mod.ExpertBitset = undefined;
    for (0..num_layers) |l| {
        cold_masks[l] = tree_mod.ExpertBitset.empty();
        for (0..num_experts) |e| cold_masks[l].set(@intCast(e));
    }

    var x_in: [hidden_size]f16 = @splat(@as(f16, 0.0));
    x_in[0] = @as(f16, 1.0);

    const MockColdRt = struct {
        pool: cache_mod.ExpertSlotPool,
        reader: aio.AsyncExpertReader,
        expert_cache: cache_mod.ExpertCache,
        ane_predictor: ?*predictor_mod.AneExpertPredictor,
        cold_masks_by_layer: []tree_mod.ExpertBitset,
        pred_bitsets: [predictor_mod.MAX_LOOKAHEAD]tree_mod.ExpertBitset = undefined,
        pred_cands: [predictor_mod.MAX_LOOKAHEAD * predictor_mod.MAX_EXPERTS]predictor_mod.PrefetchCandidate = undefined,
        ane_req_seq: u64 = 0,
        ane_inflight: bool = false,
        ane_inflight_layer: u32 = 0,
        ane_admit_ranks: u32 = 2,
    };

    const expected_order = [_]u16{ 5, 3, 1 };
    for ([_]u32{ 1, 2, 3 }) |ranks| {
        var crt: MockColdRt = .{
            .pool = try cache_mod.ExpertSlotPool.initOwned(bud, null, spec),
            .reader = try aio.AsyncExpertReader.init(gpa, .{
                .backend = .ecore_pread,
                .max_inflight = 16,
                .worker_count = 1,
            }),
            .expert_cache = undefined,
            .ane_predictor = pred,
            .cold_masks_by_layer = &cold_masks,
            .ane_admit_ranks = ranks,
        };
        defer {
            settleAneInflight(&crt);
            crt.expert_cache.deinit(gpa);
            crt.reader.deinit(gpa);
            crt.pool.deinit();
        }
        crt.expert_cache = try cache_mod.ExpertCache.init(gpa, &crt.pool, &crt.reader, .{
            .num_layers = @intCast(num_layers),
            .num_experts = @intCast(num_experts),
            .working_set_ratio_pct = 0,
        });
        for (0..num_layers) |l| {
            for (0..num_experts) |e| {
                const base_off: u64 = (@as(u64, l) * num_experts + e) * triple_bytes;
                try crt.expert_cache.registerCold(@intCast(l), @intCast(e), .{
                    .fd = fd,
                    .gate = try expert.NvmeExpert.init(0, base_off, ps),
                    .up = try expert.NvmeExpert.init(0, base_off + ps, ps),
                    .down = try expert.NvmeExpert.init(0, base_off + 2 * ps, ps),
                });
            }
        }

        try submitAnePrediction(&crt, &x_in, 0, num_layers, 1);
        try std.testing.expect(crt.ane_inflight);
        try drainAnePrefetch(&crt, 0, 1);
        try std.testing.expect(!crt.ane_inflight);
        try crt.expert_cache.drainInflight();

        try std.testing.expectEqual(@as(u64, ranks), crt.expert_cache.telemetry().prefetch_submitted);
        try std.testing.expectEqual(@as(u64, ranks), crt.expert_cache.telemetry().unused_prefetched_resident);
        for (expected_order, 0..) |eid, idx| {
            try std.testing.expectEqual(idx < ranks, crt.expert_cache.isResidentOrInflight(1, eid));
        }
        // No L2/L3 distractor experts may be admitted despite outscoring L1 globally.
        for (0..num_experts) |e| {
            try std.testing.expect(!crt.expert_cache.isResidentOrInflight(2, @intCast(e)));
            try std.testing.expect(!crt.expert_cache.isResidentOrInflight(3, @intCast(e)));
        }

        // Backpressure check: pin all 4 slots so NoEvictableSlot is absorbed cleanly without error.
        if (ranks == 3) {
            _ = try crt.expert_cache.acquirePinned(0, 0);
            _ = try crt.expert_cache.acquirePinned(0, 1);
            _ = try crt.expert_cache.acquirePinned(0, 2);
            _ = try crt.expert_cache.acquirePinned(0, 3);
            defer crt.expert_cache.releasePins();
            const submitted_before = crt.expert_cache.telemetry().prefetch_submitted;
            try submitAnePrediction(&crt, &x_in, 0, num_layers, 1);
            try drainAnePrefetch(&crt, 0, 1);
            try std.testing.expectEqual(submitted_before, crt.expert_cache.telemetry().prefetch_submitted);
        }
    }
}

test "M9.13.1 AnePolicy, AneAutoGate deterministic hysteresis, and post-commit drain staleness guards" {
    const gpa = std.testing.allocator;

    // 1. AnePolicy parsing & labels.
    try std.testing.expectEqual(AnePolicy.auto, try AnePolicy.parse("auto"));
    try std.testing.expectEqual(AnePolicy.always, try AnePolicy.parse("always"));
    try std.testing.expectEqual(AnePolicy.off, try AnePolicy.parse("off"));
    try std.testing.expectError(error.InvalidFlagValue, AnePolicy.parse(""));
    try std.testing.expectError(error.InvalidFlagValue, AnePolicy.parse("sync"));
    try std.testing.expectEqualStrings("auto", AnePolicy.auto.label());
    try std.testing.expectEqualStrings("always", AnePolicy.always.label());
    try std.testing.expectEqualStrings("off", AnePolicy.off.label());

    // 2. AneAutoGate deterministic warmup, fast-media bypass (0.75), hysteresis band [0.65, 0.75), resume (< 0.65), and reset.
    {
        var gate = AneAutoGate.init(.auto, true);
        gate.warmup_layers = 8;
        gate.window_layers = 4;
        try std.testing.expect(gate.shouldSubmit());
        try std.testing.expectEqual(AneAutoGate.FAST_MEDIA_BYPASS_HIT_RATE, gate.bypassThreshold());
        try std.testing.expectEqual(AneAutoGate.FAST_MEDIA_RESUME_HIT_RATE, gate.resumeThreshold());

        // First 7 layers: warmup active (layers 1..4 cold-fill ignored, layers 5..7 accumulating); never bypasses yet.
        for (0..7) |i| {
            // Cold-fill layers 1..4 have 0% hits (must be excluded from first steady-state window 5..8!).
            const dh: u64 = if (i < 4) 0 else 10;
            const dm: u64 = if (i < 4) 10 else 0;
            try std.testing.expect(!gate.observeLayerDelta(dh, dm));
            try std.testing.expect(gate.shouldSubmit());
        }
        // Layer 8: end of warmup + post-cold-fill 4-layer window = 40/40 (1.0 >= 0.75) -> bypass engages.
        try std.testing.expect(gate.observeLayerDelta(10, 0));
        try std.testing.expect(gate.bypassed);
        try std.testing.expect(!gate.shouldSubmit());

        // Next 4-layer window at 70% hit rate (inside hysteresis band [0.65, 0.75)): stays bypassed, no flapping.
        for (0..4) |_| {
            try std.testing.expect(!gate.observeLayerDelta(7, 3)); // 28/40 = 0.70
        }
        try std.testing.expect(gate.bypassed);
        try std.testing.expect(!gate.shouldSubmit());

        // Next 4-layer window drops to 50% (< 0.65): resumes ANE cleanly.
        var resumed = false;
        for (0..4) |_| {
            if (gate.observeLayerDelta(5, 5)) resumed = true;
        }
        try std.testing.expect(resumed);
        try std.testing.expect(!gate.bypassed);
        try std.testing.expect(gate.shouldSubmit());

        // Reset restores active state and clears accumulators.
        gate.bypassed = true;
        gate.reset();
        try std.testing.expect(!gate.bypassed);
        try std.testing.expectEqual(@as(u64, 0), gate.total_eval_layers);
        try std.testing.expectEqual(@as(u64, 0), gate.window_hits);
        try std.testing.expectEqual(@as(u64, 0), gate.window_misses);
    }

    // 3. Base/slower storage keeps ANE active at 0.82 (only bypasses >= 0.90); `.always` never bypasses; `.off` always bypassed;
    //    `warmup_layers < window_layers` and `window_layers == 0` edge cases stay safe and deterministic.
    {
        var base_gate = AneAutoGate.init(.auto, false);
        base_gate.warmup_layers = 4;
        base_gate.window_layers = 4;
        for (0..4) |_| {
            _ = base_gate.observeLayerDelta(82, 18); // 0.82 < 0.90 -> stays ON
        }
        try std.testing.expect(!base_gate.bypassed);
        for (0..4) |_| {
            _ = base_gate.observeLayerDelta(92, 8); // 0.92 >= 0.90 -> bypasses
        }
        try std.testing.expect(base_gate.bypassed);

        // `warmup_layers < window_layers` (4 < 8): accumulates 8 full layers before evaluating.
        var short_warm = AneAutoGate.init(.auto, true);
        short_warm.warmup_layers = 4;
        short_warm.window_layers = 8;
        for (0..7) |_| {
            try std.testing.expect(!short_warm.observeLayerDelta(10, 0));
        }
        try std.testing.expect(short_warm.observeLayerDelta(10, 0));
        try std.testing.expect(short_warm.bypassed);

        // `window_layers == 0` clamped safely to 1.
        var zero_win = AneAutoGate.init(.auto, true);
        zero_win.warmup_layers = 2;
        zero_win.window_layers = 0;
        try std.testing.expect(!zero_win.observeLayerDelta(0, 10));
        try std.testing.expect(zero_win.observeLayerDelta(10, 0));
        try std.testing.expect(zero_win.bypassed);

        var always_gate = AneAutoGate.init(.always, true);
        always_gate.warmup_layers = 2;
        always_gate.window_layers = 2;
        for (0..8) |_| {
            try std.testing.expect(!always_gate.observeLayerDelta(100, 0));
            try std.testing.expect(always_gate.shouldSubmit());
        }

        var off_gate = AneAutoGate.init(.off, false);
        try std.testing.expect(off_gate.bypassed);
        try std.testing.expect(!off_gate.shouldSubmit());
    }

    // 4. End-to-end `submitAnePredictionForStep` + `drainAnePrefetchAfterCommit` / `tryDrainAnePrefetch` staleness & freshness.
    const num_layers: usize = 4;
    const num_experts: usize = 4;
    const h: usize = 64;
    const top_k: usize = 2;
    const lookahead: u32 = 3;

    var w_buf: [num_layers][num_experts * h]f16 = @splat(@splat(@as(f16, 0.0)));
    var ro_slices: [num_layers][]const f16 = undefined;
    for (0..num_layers) |l| {
        for (0..num_experts) |e| {
            w_buf[l][e * h + 0] = @floatFromInt(e + 1);
        }
        ro_slices[l] = &w_buf[l];
    }

    const dev = try metal.Device.open();
    defer dev.close();
    const pred = try compileInMemory(gpa, dev, num_layers, num_experts, h, top_k, lookahead, 1, true, &ro_slices);
    defer pred.deinit(gpa);

    const page = @import("../../mem/page.zig");
    const budget_mod = @import("../../mem/budget.zig");
    const aio = @import("../../storage/aio.zig");
    const expert = @import("../../expert/source.zig");
    const ps = page.APPLE_PAGE_SIZE;
    const triple_bytes: usize = 3 * ps;

    const tmp_path = try std.fmt.allocPrintSentinel(gpa, "/tmp/aminfer_m9131_pred_{d}.bin", .{std.c.getpid()}, 0);
    defer gpa.free(tmp_path);
    defer _ = std.c.unlink(tmp_path.ptr);
    const fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    const zero_page = try gpa.alloc(u8, ps);
    defer gpa.free(zero_page);
    @memset(zero_page, 0x2a);
    for (0..(num_layers * num_experts * 3)) |_| {
        try std.testing.expectEqual(@as(isize, @intCast(ps)), std.c.write(fd, zero_page.ptr, ps));
    }

    const spec: cache_mod.PoolSpec = .{
        .num_slots = 8,
        .gate_blob_bytes = ps,
        .up_blob_bytes = ps,
        .down_blob_bytes = ps,
    };
    const pool_bytes = try spec.totalBytes();
    const bud: budget_mod.Budget = .{
        .limit_bytes = pool_bytes * 2,
        .binding_limit = .physical_headroom,
        .raw_limit_bytes = pool_bytes * 2,
    };

    var cold_masks: [num_layers]tree_mod.ExpertBitset = undefined;
    for (0..num_layers) |l| {
        cold_masks[l] = tree_mod.ExpertBitset.empty();
        for (0..num_experts) |e| cold_masks[l].set(@intCast(e));
    }
    var x_in: [h]f16 = @splat(@as(f16, 0.0));
    x_in[0] = @as(f16, 1.0);

    const FakeCrt = struct {
        pool: cache_mod.ExpertSlotPool,
        reader: aio.AsyncExpertReader,
        expert_cache: cache_mod.ExpertCache,
        ane_predictor: ?*predictor_mod.AneExpertPredictor,
        cold_masks_by_layer: []tree_mod.ExpertBitset,
        pred_bitsets: [predictor_mod.MAX_LOOKAHEAD]tree_mod.ExpertBitset = undefined,
        pred_cands: [predictor_mod.MAX_LOOKAHEAD * predictor_mod.MAX_EXPERTS]predictor_mod.PrefetchCandidate = undefined,
        ane_req_seq: u64 = 0,
        ane_inflight: bool = false,
        ane_inflight_layer: u32 = 0,
        ane_inflight_step_id: u64 = 0,
        ane_admit_ranks: u32 = 2,
    };

    var crt: FakeCrt = .{
        .pool = try cache_mod.ExpertSlotPool.initOwned(bud, null, spec),
        .reader = try aio.AsyncExpertReader.init(gpa, .{
            .backend = .ecore_pread,
            .max_inflight = 16,
            .worker_count = 1,
        }),
        .expert_cache = undefined,
        .ane_predictor = pred,
        .cold_masks_by_layer = &cold_masks,
        .ane_admit_ranks = 2,
    };
    defer {
        settleAneInflight(&crt);
        crt.expert_cache.deinit(gpa);
        crt.reader.deinit(gpa);
        crt.pool.deinit();
    }
    crt.expert_cache = try cache_mod.ExpertCache.init(gpa, &crt.pool, &crt.reader, .{
        .num_layers = @intCast(num_layers),
        .num_experts = @intCast(num_experts),
        .working_set_ratio_pct = 0,
    });
    for (0..num_layers) |l| {
        for (0..num_experts) |e| {
            const base_off: u64 = (@as(u64, l) * num_experts + e) * triple_bytes;
            try crt.expert_cache.registerCold(@intCast(l), @intCast(e), .{
                .fd = fd,
                .gate = try expert.NvmeExpert.init(0, base_off, ps),
                .up = try expert.NvmeExpert.init(0, base_off + ps, ps),
                .down = try expert.NvmeExpert.init(0, base_off + 2 * ps, ps),
            });
        }
    }

    // (a) Cross-step stale: step_id mismatch discards candidates.
    try submitAnePredictionForStep(&crt, &x_in, 0, num_layers, 1, 10);
    try std.testing.expect(try drainAnePrefetchAfterCommit(&crt, 11, 1, true));
    try std.testing.expect(!crt.ane_inflight);
    try std.testing.expectEqual(@as(u64, 0), crt.expert_cache.telemetry().prefetch_submitted);

    // (b) End-of-step `allow_admit == false`: drains cleanly without issuing prefetch.
    try submitAnePredictionForStep(&crt, &x_in, 0, num_layers, 1, 12);
    try std.testing.expect(try drainAnePrefetchAfterCommit(&crt, 12, 1, false));
    try std.testing.expect(!crt.ane_inflight);
    try std.testing.expectEqual(@as(u64, 0), crt.expert_cache.telemetry().prefetch_submitted);

    // (c) Stale layer (`ane_inflight_layer + 1 < min_target_layer`): L0->L1 drained at L2 is discarded.
    try submitAnePredictionForStep(&crt, &x_in, 0, num_layers, 1, 13);
    try std.testing.expect(try drainAnePrefetchAfterCommit(&crt, 13, 2, true));
    try std.testing.expect(!crt.ane_inflight);
    try std.testing.expectEqual(@as(u64, 0), crt.expert_cache.telemetry().prefetch_submitted);

    // (d) Fresh cross-layer drain (L0 submitted, drained in L1 post-commit with min_target_layer=1): admits rank-2 L1 experts.
    try submitAnePredictionForStep(&crt, &x_in, 0, num_layers, 1, 14);
    try std.testing.expect(try drainAnePrefetchAfterCommit(&crt, 14, 1, true));
    try std.testing.expect(!crt.ane_inflight);
    try crt.expert_cache.drainInflight();
    try std.testing.expectEqual(@as(u64, 2), crt.expert_cache.telemetry().prefetch_submitted);
    try std.testing.expect(crt.expert_cache.isResidentOrInflight(1, 3));
    try std.testing.expect(crt.expert_cache.isResidentOrInflight(1, 2));

    // (e) Non-blocking `tryDrainAnePrefetch` returns false when nothing is in flight, and eventually reaps L1->L2 without blocking.
    try std.testing.expect(!try tryDrainAnePrefetch(&crt, 14, 2, true));
    try submitAnePredictionForStep(&crt, &x_in, 1, num_layers, 1, 14);
    var polled = false;
    for (0..5000) |_| {
        if (try tryDrainAnePrefetch(&crt, 14, 2, true)) {
            polled = true;
            break;
        }
        std.atomic.spinLoopHint();
    }
    if (!polled) {
        try std.testing.expect(try drainAnePrefetchAfterCommit(&crt, 14, 2, true));
    }
    try std.testing.expect(!crt.ane_inflight);
    try crt.expert_cache.drainInflight();
    try std.testing.expectEqual(@as(u64, 4), crt.expert_cache.telemetry().prefetch_submitted);
    try std.testing.expect(crt.expert_cache.isResidentOrInflight(2, 3));
    try std.testing.expect(crt.expert_cache.isResidentOrInflight(2, 2));

    // (f) Error-path safety: `settleAneInflight` clears `crt.ane_inflight` idempotently without deadlock or panic.
    try submitAnePredictionForStep(&crt, &x_in, 0, num_layers, 1, 15);
    settleAneInflight(&crt);
    try std.testing.expect(!crt.ane_inflight);
    settleAneInflight(&crt); // idempotent no-op when not inflight
}
