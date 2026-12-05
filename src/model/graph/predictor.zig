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
const ADMIT_MAX_DELTA: u32 = 1;
const ADMIT_RANKS_PER_LAYER: u32 = 2;
const ADMIT_TOP_M: u32 = 2;

/// Drains the in-flight prediction and issues non-blocking prefetches for the
/// admitted candidates. Same-layer drain protocol: the prediction in flight
/// must have been submitted from THIS layer's router input (the drain runs at
/// the end of the layer, after the FFN dispatch encode, so the ANE has had a
/// full layer of wall-clock overlap and the wait is effectively free, while
/// delta-1 candidates still enjoy the next layer's attention phase as NVMe
/// lead time). Cross-step-stale predictions — submitted in a decode step that
/// ended early — are waited out and discarded without issuing anything.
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
    // Ask the engine for its full score-sorted candidate list; admission
    // filtering below is ours. `top_m` only truncates the engine-side list,
    // so request generously (bounded by the candidate buffer either way).
    const engine_top_m: u32 = if (m == 1)
        @min(@as(u32, 8), @max(@as(u32, 1), crt.pool.numSlots() / 4))
    else
        @min(m * 4, @max(@as(u32, 1), crt.pool.numSlots() / 2));
    const ares = try pred.waitAsync(engine_top_m, crt.cold_masks_by_layer, &crt.pred_bitsets, &crt.pred_cands);
    crt.ane_inflight = false;

    // Staleness guard: the drain must pair with the same-layer submit.
    if (crt.ane_inflight_layer != @as(u32, @intCast(cur_layer))) return;

    var admitted: u32 = 0;
    var per_layer_taken: [predictor_mod.MAX_LOOKAHEAD + 1]u32 = @splat(0);
    // The engine emits candidates score-sorted globally across layers; the
    // per-layer rank cap below reorders that into per-target-layer depth.
    for (crt.pred_cands[0..ares.result.prefetch_count]) |cand| {
        if (admitted >= ADMIT_TOP_M) break;
        if (cand.layer <= cur_layer) continue;
        const delta: u32 = cand.layer - @as(u32, @intCast(cur_layer));
        if (delta > ADMIT_MAX_DELTA) continue;
        if (delta > per_layer_taken.len) continue;
        if (per_layer_taken[delta - 1] >= ADMIT_RANKS_PER_LAYER) continue;
        _ = crt.expert_cache.prefetch(cand.layer, cand.expert) catch |err| switch (err) {
            error.QueueFull, error.NoEvictableSlot => break,
            else => return err,
        };
        per_layer_taken[delta - 1] += 1;
        admitted += 1;
    }
}

/// Submits this layer's router input (`x_norm` row 0, host-valid after the
/// post-RouteTopK frame flush) for async cross-layer prediction of layers
/// `l + 1 .. l + lookahead`. Double-buffered input slots allow submission
/// while the previous request is still in flight.
pub fn submitAnePrediction(
    crt: anytype,
    x_norm_row0: []const f16,
    l: usize,
    num_layers: usize,
    m: u32,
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
    }
}

/// Waits out any in-flight prediction; used on runtime teardown so the worker
/// thread never outlives its rings. Panics on failure — at this point the
/// worker is unrecoverable and silently dropping the teardown would race the
/// ring memory teardown.
pub fn settleAneInflight(crt: anytype) void {
    if (!crt.ane_inflight) return;
    if (crt.ane_predictor) |pred| {
        _ = pred.waitAsync(0, null, &crt.pred_bitsets, &crt.pred_cands) catch |err| {
            std.debug.panic("ColdRuntime settle waitAsync failed: {}", .{err});
        };
    }
    crt.ane_inflight = false;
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
