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
    // Request the engine's full score-sorted candidate list across all lookahead
    // layers (bounded by the preallocated `pred_cands` buffer — zero heap
    // allocation). Truncating earlier by `pool.numSlots() / 4` or a small fixed
    // cap lets higher-confidence `l+2`/`l+3` distractors crowd out `l+1` rank
    // 1..3 candidates before `admitAneCandidates` filters to `delta == 1`.
    _ = m;
    const engine_top_m: u32 = @intCast(crt.pred_cands.len);
    const ares = try pred.waitAsync(engine_top_m, crt.cold_masks_by_layer, &crt.pred_bitsets, &crt.pred_cands);
    crt.ane_inflight = false;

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
