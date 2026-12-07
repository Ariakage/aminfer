//! Milestone M9.8 (`ADR-0027`, `G30` + `D17` + `C30`) End-to-End Benchmark & Parity Suite:
//!
//! 1. `G30` Short-Suffix SRAM-MMA MoE Gate:
//!    `MoePipelines.encodeMoEShortSuffixMma` (`M = 32` & `M = 128`, skewed routing,
//!    `q4_affine`, `q3_affine`, and `gguf_iq3_xxs` + `SoftcappedSwiGLU(4.0, 25.0)`)
//!    vs baseline deduplicated MoE & CPU FP32 reference (`cos_sim >= 0.99995`),
//!    measuring M4 latency (`us`) and speedup.
//! 2. `G30` `32K+` Global Split-KV Gate:
//!    Single-layer `Inkling 2` global-attention fixture (`head_dim = 128`,
//!    `8` KV heads, `32` Q heads, `KV_len = 32,768`, `d_rel = 16`, `attn_sink_proj`,
//!    `gate_attn`, softcap `30.0`) comparing `encodeInkling2GlobalSplitKv` (`M = 1`
//!    & `M = 8`) vs single-pass GPU reference (`mean_kl <= 3e-3`, `cos_sim >= 0.9999`),
//!    verifying exact row parity (`max_abs_diff <= 1e-6`) between `M = 1` at `P + r`
//!    and row `r` of `M = 8`, and measuring latency (`us`) & KV bandwidth (`GB/s`).
//! 3. `D17` `LoopCD` + `Exclude Thinking` + `Core x 2` + `DFlare` Lossless Gate:
//!    Synthetic `inkling2_loop` (`Prelude + Core x 3 + Coda`), verifying
//!    `mid_pass_flushes == 0`, KV/`sconv`/`attn_res` shadow isolation
//!    (`max_state_err == 0.0`), `<think>...</think>` `loop_cd_skipped_thinking_steps > 0`,
//!    `--max-loops 2 --loop-cd` speedup vs `Core x 3`, GPU `encodeLoopCdContrastLogits`
//!    vs CPU `applyLoopCdContrastRow` parity, and `100%` greedy token-ID match
//!    between `decode --loop-cd` and `spec-decode -M dflare --loop-cd`.
//! 4. `C30` Concurrent Batch Speculative Rollback + HTTP/SDK Gate:
//!    `M82Runtime.rollbackBatchSlots` & `GraphBatchRuntime.rollbackBatchSlots`
//!    with heterogeneous accepted counts `[1, 4, 2, 7]`, `DFlareProposer.stepBatchSlots`
//!    (`Xoshiro256` + `C22` bitmask), and a live loopback `http_sse` `loop_cd` JSON request.
//! 5. Opportunistic Staged `inkling-2-mini-gsq-rco-v2.amf` Gate:
//!    Resolves `--models-dir` / `AMINFER_MODELS_DIR` (zero hardcoded paths);
//!    inspects and smoke-checks the file when present, or reports `SKIP` cleanly when absent.
//! 6. Zero-Swap / Zero-Alloc Steady-State Gate:
//!    Enforces `swapouts_delta == 0`, `pageouts_delta == 0`, and `malloc_blocks_delta <= 0`.

const std = @import("std");
const Io = std.Io;
const page = @import("../mem/page.zig");
const budget_mod = @import("../mem/budget.zig");
const arena_mod = @import("../mem/arena.zig");
const paths = @import("../platform/paths.zig");
const sysinfo = @import("../platform/sysinfo.zig");
const vmstat = @import("../platform/vmstat.zig");
const quant = @import("../quant/spec.zig");
const amf = @import("../format/amf.zig");
const metal = @import("../bridge/metal.zig");
const moe = @import("../gpu/moe.zig");
const quant_formats = @import("../gpu/quant_formats.zig");
const attention = @import("../gpu/attention.zig");
const hybrid = @import("../gpu/hybrid.zig");
const ink2_gpu = @import("../gpu/inkling2_hy4.zig");
const graph = @import("../model/graph.zig");
const m82_runtime = @import("../model/m82_runtime.zig");
const loop_cd = @import("../spec/loop_cd.zig");
const dflare_dfly = @import("../spec/dflare_dfly.zig");
const engine_mod = @import("../spec/engine.zig");
const http_sse = @import("../server/http_sse.zig");

const MallocStatistics = extern struct {
    blocks_in_use: c_uint,
    size_in_use: usize,
    max_size_in_use: usize,
    size_allocated: usize,
};

extern "c" fn malloc_zone_statistics(zone: ?*anyopaque, stats: *MallocStatistics) void;
extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;

pub const M98Config = struct {
    models_dir: ?[]const u8 = null,
    quick: bool = false,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M98Report = struct {
    short_suffix_m32_us: f64 = 0.0,
    short_suffix_baseline_m32_us: f64 = 0.0,
    short_suffix_speedup_m32: f64 = 0.0,
    short_suffix_m128_us: f64 = 0.0,
    short_suffix_baseline_m128_us: f64 = 0.0,
    short_suffix_speedup_m128: f64 = 0.0,
    short_suffix_min_cos_sim: f64 = 0.0,
    short_suffix_iq3_min_cos_sim: f64 = 0.0,
    short_suffix_ok: bool = false,

    split_kv_len: u32 = 0,
    split_kv_m1_us: f64 = 0.0,
    split_kv_single_m1_us: f64 = 0.0,
    split_kv_m8_us: f64 = 0.0,
    split_kv_single_m8_us: f64 = 0.0,
    split_kv_m1_gbs: f64 = 0.0,
    split_kv_m8_gbs: f64 = 0.0,
    split_kv_cos_sim: f64 = 0.0,
    split_kv_mean_kl: f64 = 0.0,
    split_kv_m1_m8_max_abs_diff: f32 = 0.0,
    split_kv_ok: bool = false,

    loop_cd_mid_pass_flushes: u64 = 0,
    loop_cd_max_state_err: f32 = 0.0,
    loop_cd_skipped_thinking_steps: u64 = 0,
    loop_cd_active_steps: u64 = 0,
    loop_cd_core3_us: f64 = 0.0,
    loop_cd_core2_us: f64 = 0.0,
    loop_cd_core2_speedup: f64 = 0.0,
    loop_cd_gpu_contrast_max_err: f32 = 0.0,
    loop_cd_dflare_match_rate: f64 = 0.0,
    loop_cd_ok: bool = false,

    c30_m82_rollback_ok: bool = false,
    c30_graph_rollback_ok: bool = false,
    c30_dflare_batch_slots_ok: bool = false,
    c30_http_loop_cd_ok: bool = false,
    c30_ok: bool = false,

    runtime_short_suffix_dispatches: u64 = 0,
    runtime_split_kv_dispatches: u64 = 0,
    runtime_loop_cd_gpu_dispatches: u64 = 0,
    runtime_counters_ok: bool = false,

    staged_present: bool = false,
    staged_tensors_checked: u32 = 0,
    staged_ok: bool = false,

    malloc_blocks_delta: i64 = 0,
    swapouts_delta: u64 = 0,
    pageouts_delta: u64 = 0,
    swap_gate_passed: bool = false,
    mem_ok: bool = false,

    all_passed: bool = false,

    pub fn write(self: *const M98Report, out: *Io.Writer) !void {
        try out.print(
            \\bench.m98.g30.short_suffix_m32_us        {d:.2}
            \\bench.m98.g30.short_suffix_base_m32_us   {d:.2}
            \\bench.m98.g30.short_suffix_speedup_m32   {d:.3}x
            \\bench.m98.g30.short_suffix_m128_us       {d:.2}
            \\bench.m98.g30.short_suffix_base_m128_us  {d:.2}
            \\bench.m98.g30.short_suffix_speedup_m128  {d:.3}x
            \\bench.m98.g30.short_suffix_min_cos_sim   {d:.6}
            \\bench.m98.g30.short_suffix_iq3_cos_sim   {d:.6}
            \\bench.m98.g30.short_suffix_ok            {s}
            \\bench.m98.g30.split_kv_len               {d}
            \\bench.m98.g30.split_kv_m1_us             {d:.2}
            \\bench.m98.g30.split_kv_single_m1_us      {d:.2}
            \\bench.m98.g30.split_kv_m8_us             {d:.2}
            \\bench.m98.g30.split_kv_single_m8_us      {d:.2}
            \\bench.m98.g30.split_kv_m1_gbs            {d:.2}
            \\bench.m98.g30.split_kv_m8_gbs            {d:.2}
            \\bench.m98.g30.split_kv_cos_sim           {d:.6}
            \\bench.m98.g30.split_kv_mean_kl           {d:.6}
            \\bench.m98.g30.split_kv_m1_m8_max_diff    {d:.6}
            \\bench.m98.g30.split_kv_ok                {s}
            \\
        , .{
            self.short_suffix_m32_us,
            self.short_suffix_baseline_m32_us,
            self.short_suffix_speedup_m32,
            self.short_suffix_m128_us,
            self.short_suffix_baseline_m128_us,
            self.short_suffix_speedup_m128,
            self.short_suffix_min_cos_sim,
            self.short_suffix_iq3_min_cos_sim,
            boolStr(self.short_suffix_ok),
            self.split_kv_len,
            self.split_kv_m1_us,
            self.split_kv_single_m1_us,
            self.split_kv_m8_us,
            self.split_kv_single_m8_us,
            self.split_kv_m1_gbs,
            self.split_kv_m8_gbs,
            self.split_kv_cos_sim,
            self.split_kv_mean_kl,
            self.split_kv_m1_m8_max_abs_diff,
            boolStr(self.split_kv_ok),
        });
        try out.print(
            \\bench.m98.d17.mid_pass_flushes           {d}
            \\bench.m98.d17.max_state_err              {d:.6}
            \\bench.m98.d17.skipped_thinking_steps     {d}
            \\bench.m98.d17.active_steps               {d}
            \\bench.m98.d17.core3_us                   {d:.2}
            \\bench.m98.d17.core2_loopcd_us            {d:.2}
            \\bench.m98.d17.core2_speedup              {d:.3}x
            \\bench.m98.d17.gpu_contrast_max_err       {d:.6}
            \\bench.m98.d17.dflare_match_rate          {d:.4}
            \\bench.m98.d17.loop_cd_ok                 {s}
            \\bench.m98.c30.m82_rollback_ok            {s}
            \\bench.m98.c30.graph_rollback_ok          {s}
            \\bench.m98.c30.dflare_batch_slots_ok      {s}
            \\bench.m98.c30.http_loop_cd_ok            {s}
            \\bench.m98.c30.ok                         {s}
            \\bench.m98.runtime.short_suffix_dispatches {d}
            \\bench.m98.runtime.split_kv_dispatches     {d}
            \\bench.m98.runtime.loop_cd_gpu_dispatches  {d}
            \\bench.m98.runtime.counters_ok            {s}
            \\bench.m98.staged.present                 {s}
            \\bench.m98.staged.tensors_checked         {d}
            \\bench.m98.staged.status                  {s}
            \\bench.m98.mem.malloc_blocks_delta        {d}
            \\bench.m98.mem.swapouts_delta             {d}
            \\bench.m98.mem.pageouts_delta             {d}
            \\bench.m98.mem.ok                         {s}
            \\bench.m98.all_passed                     {s}
            \\
        , .{
            self.loop_cd_mid_pass_flushes,
            self.loop_cd_max_state_err,
            self.loop_cd_skipped_thinking_steps,
            self.loop_cd_active_steps,
            self.loop_cd_core3_us,
            self.loop_cd_core2_us,
            self.loop_cd_core2_speedup,
            self.loop_cd_gpu_contrast_max_err,
            self.loop_cd_dflare_match_rate,
            boolStr(self.loop_cd_ok),
            boolStr(self.c30_m82_rollback_ok),
            boolStr(self.c30_graph_rollback_ok),
            boolStr(self.c30_dflare_batch_slots_ok),
            boolStr(self.c30_http_loop_cd_ok),
            boolStr(self.c30_ok),
            self.runtime_short_suffix_dispatches,
            self.runtime_split_kv_dispatches,
            self.runtime_loop_cd_gpu_dispatches,
            boolStr(self.runtime_counters_ok),
            boolStr(self.staged_present),
            self.staged_tensors_checked,
            if (!self.staged_present) "SKIP" else if (self.staged_ok) "PASS" else "FAIL",
            self.malloc_blocks_delta,
            self.swapouts_delta,
            self.pageouts_delta,
            boolStr(self.mem_ok),
            boolStr(self.all_passed),
        });
    }

    pub fn writeJson(self: *const M98Report, out: *Io.Writer) !void {
        try out.print(
            \\{{"short_suffix_m32_us":{d:.2},"short_suffix_baseline_m32_us":{d:.2},"short_suffix_speedup_m32":{d:.3},"short_suffix_m128_us":{d:.2},"short_suffix_baseline_m128_us":{d:.2},"short_suffix_speedup_m128":{d:.3},"short_suffix_min_cos_sim":{d:.6},"short_suffix_iq3_min_cos_sim":{d:.6},"short_suffix_ok":{s},"split_kv_len":{d},"split_kv_m1_us":{d:.2},"split_kv_single_m1_us":{d:.2},"split_kv_m8_us":{d:.2},"split_kv_single_m8_us":{d:.2},"split_kv_m1_gbs":{d:.2},"split_kv_m8_gbs":{d:.2},"split_kv_cos_sim":{d:.6},"split_kv_mean_kl":{d:.6},"split_kv_m1_m8_max_abs_diff":{d:.6},"split_kv_ok":{s},
        , .{
            self.short_suffix_m32_us,
            self.short_suffix_baseline_m32_us,
            self.short_suffix_speedup_m32,
            self.short_suffix_m128_us,
            self.short_suffix_baseline_m128_us,
            self.short_suffix_speedup_m128,
            self.short_suffix_min_cos_sim,
            self.short_suffix_iq3_min_cos_sim,
            boolStr(self.short_suffix_ok),
            self.split_kv_len,
            self.split_kv_m1_us,
            self.split_kv_single_m1_us,
            self.split_kv_m8_us,
            self.split_kv_single_m8_us,
            self.split_kv_m1_gbs,
            self.split_kv_m8_gbs,
            self.split_kv_cos_sim,
            self.split_kv_mean_kl,
            self.split_kv_m1_m8_max_abs_diff,
            boolStr(self.split_kv_ok),
        });
        try out.print(
            \\"loop_cd_mid_pass_flushes":{d},"loop_cd_max_state_err":{d:.6},"loop_cd_skipped_thinking_steps":{d},"loop_cd_active_steps":{d},"loop_cd_core3_us":{d:.2},"loop_cd_core2_us":{d:.2},"loop_cd_core2_speedup":{d:.3},"loop_cd_gpu_contrast_max_err":{d:.6},"loop_cd_dflare_match_rate":{d:.4},"loop_cd_ok":{s},"c30_m82_rollback_ok":{s},"c30_graph_rollback_ok":{s},"c30_dflare_batch_slots_ok":{s},"c30_http_loop_cd_ok":{s},"c30_ok":{s},"runtime_short_suffix_dispatches":{d},"runtime_split_kv_dispatches":{d},"runtime_loop_cd_gpu_dispatches":{d},"runtime_counters_ok":{s},"staged_present":{s},"staged_tensors_checked":{d},"staged_ok":{s},"malloc_blocks_delta":{d},"swapouts_delta":{d},"pageouts_delta":{d},"mem_ok":{s},"all_passed":{s}}}
            \\
        , .{
            self.loop_cd_mid_pass_flushes,
            self.loop_cd_max_state_err,
            self.loop_cd_skipped_thinking_steps,
            self.loop_cd_active_steps,
            self.loop_cd_core3_us,
            self.loop_cd_core2_us,
            self.loop_cd_core2_speedup,
            self.loop_cd_gpu_contrast_max_err,
            self.loop_cd_dflare_match_rate,
            boolStr(self.loop_cd_ok),
            boolStr(self.c30_m82_rollback_ok),
            boolStr(self.c30_graph_rollback_ok),
            boolStr(self.c30_dflare_batch_slots_ok),
            boolStr(self.c30_http_loop_cd_ok),
            boolStr(self.c30_ok),
            self.runtime_short_suffix_dispatches,
            self.runtime_split_kv_dispatches,
            self.runtime_loop_cd_gpu_dispatches,
            boolStr(self.runtime_counters_ok),
            boolStr(self.staged_present),
            self.staged_tensors_checked,
            boolStr(self.staged_ok),
            self.malloc_blocks_delta,
            self.swapouts_delta,
            self.pageouts_delta,
            boolStr(self.mem_ok),
            boolStr(self.all_passed),
        });
    }
};

fn boolStr(b: bool) []const u8 {
    return if (b) "true" else "false";
}

fn cosineSimilarityF16(a: []const f16, b: []const f16) f64 {
    var dot_ab: f64 = 0.0;
    var norm_a: f64 = 0.0;
    var norm_b: f64 = 0.0;
    for (a, b) |av_h, bv_h| {
        const av: f64 = @as(f32, @floatCast(av_h));
        const bv: f64 = @as(f32, @floatCast(bv_h));
        dot_ab += av * bv;
        norm_a += av * av;
        norm_b += bv * bv;
    }
    const denom = @sqrt(norm_a * norm_b);
    return if (denom > 0.0) dot_ab / denom else 0.0;
}

fn softcapF32(x: f32, cap: f32) f32 {
    if (cap <= 0.0) return x;
    return cap * std.math.tanh(std.math.clamp(x / cap, -20.0, 20.0));
}

fn synthF32(idx: usize, scale: f32) f32 {
    var x = @as(u64, idx) *% 0x9e3779b97f4a7c15 ^ 0x517cc1b727220a95;
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    const u = @as(f32, @floatFromInt(x & 0xFFFF)) / 32767.5 - 1.0;
    return u * scale;
}

fn fillSynthF16(dst: []f16, seed: usize, scale: f32) void {
    for (dst, 0..) |*d, i| {
        d.* = @floatCast(synthF32(seed +% i *% 7, scale));
    }
}

fn fillSyntheticQuantMatrixBytes(
    comptime spec: quant.QuantSpec,
    qweight: []u8,
    scale_bias_bytes: []u8,
    n: usize,
    k: usize,
    seed: usize,
) !void {
    const Ops = quant.QuantOps(spec);
    const groups = try Ops.groupsPerRow(k);
    const row_bytes = try Ops.rowWeightBytes(k);
    const q_mask: u8 = (@as(u8, 1) << @intCast(spec.bits.bitWidth())) - 1;
    var codes: [spec.group_size]u8 = undefined;
    for (0..n) |row| {
        for (0..groups) |g| {
            for (0..spec.group_size) |j| {
                const v = (seed * 31 + row * 13 + g * 7 + j * 5 + 3) & q_mask;
                codes[j] = @intCast(v);
            }
            const g_off = row * row_bytes + g * Ops.groupWeightBytes();
            Ops.packGroup(&codes, qweight[g_off..][0..Ops.groupWeightBytes()]);
            const s: f32 = 0.02 + 0.005 * @as(f32, @floatFromInt((seed + row + g) % 7));
            const b: f32 = -0.08 - 0.02 * @as(f32, @floatFromInt((seed * 3 + row + g) % 5));
            const sb: quant.ScaleBias = .{ .scale = @floatCast(s), .bias = @floatCast(b) };
            const sb_off = (row * groups + g) * @sizeOf(quant.ScaleBias);
            @memcpy(scale_bias_bytes[sb_off..][0..@sizeOf(quant.ScaleBias)], std.mem.asBytes(&sb));
        }
    }
}

fn fillSyntheticQuantMatrix(
    comptime spec: quant.QuantSpec,
    qweight: []u8,
    scale_bias: []quant.ScaleBias,
    n: usize,
    k: usize,
    seed: usize,
) !void {
    return fillSyntheticQuantMatrixBytes(spec, qweight, std.mem.sliceAsBytes(scale_bias), n, k, seed);
}

// ---------------------------------------------------------------------------
// Gate 1: G30 Short-Suffix SRAM-MMA MoE Kernel Gate
// ---------------------------------------------------------------------------

fn runShortSuffixMmaGate(
    allocator: std.mem.Allocator,
    device: metal.Device,
    compute: *metal.Compute,
    library: metal.Library,
    budget: budget_mod.Budget,
    quick: bool,
    report: *M98Report,
) !void {
    if (moe.isShortSuffixMmaEligible(8, 16, 4, 256, 256)) return;
    if (!moe.isShortSuffixMmaEligible(32, 16, 4, 256, 256)) return;
    if (!moe.isShortSuffixMmaEligible(128, 128, 8, 256, 256)) return;

    const pipes = try moe.MoePipelines.init(device, library);
    defer pipes.close();
    const qf_pipes = try quant_formats.QuantFormatPipelines.init(device, library);
    defer qf_pipes.close();

    var min_affine_cos: f64 = 1.0;
    var min_iq3_cos: f64 = 1.0;

    const warmup_iters: usize = if (quick) 1 else 3;
    const bench_iters: usize = if (quick) 2 else 8;

    // 1. q4_affine and q3_affine at M = 32 and M = 128 with skewed routing.
    const num_experts: u32 = 16;
    const top_k: u32 = 4;
    const hidden_size: u32 = 256;
    const intermediate_size: u32 = 256;
    const max_m: u32 = 128;

    inline for ([_]quant.QuantBits{ .q4, .q3 }) |bits| {
        const spec: quant.QuantSpec = .{ .bits = bits, .group_size = 64 };
        const Ops = quant.QuantOps(spec);
        const gu_w_bytes = (try Ops.rowWeightBytes(hidden_size)) * intermediate_size;
        const gu_sb_off = amf.align64(gu_w_bytes);
        const gu_sb_bytes = (hidden_size / 64) * intermediate_size * @sizeOf(quant.ScaleBias);
        const gu_blob = try page.alignUp(gu_sb_off + gu_sb_bytes);

        const dn_w_bytes = (try Ops.rowWeightBytes(intermediate_size)) * hidden_size;
        const dn_sb_off = amf.align64(dn_w_bytes);
        const dn_sb_bytes = (intermediate_size / 64) * hidden_size * @sizeOf(quant.ScaleBias);
        const dn_blob = try page.alignUp(dn_sb_off + dn_sb_bytes);

        const ws_spec: moe.WorkspaceSpec = .{
            .max_tokens = max_m,
            .num_experts = num_experts,
            .top_k = top_k,
            .hidden_size = hidden_size,
            .intermediate_size = intermediate_size,
        };
        const ws_bytes = try moe.MoeWorkspace.requiredBytes(ws_spec);
        const x_bytes = @as(usize, max_m) * hidden_size * @sizeOf(f16);
        const logits_bytes = @as(usize, max_m) * num_experts * @sizeOf(f32);
        const table_bytes = @as(usize, num_experts) * @sizeOf(moe.ExpertWeights);

        const total_arena = try page.alignUp(
            @as(usize, num_experts) * (2 * gu_blob + dn_blob) +
                2 * ws_bytes + 3 * x_bytes + logits_bytes + table_bytes + 8 * page.APPLE_PAGE_SIZE,
        );
        var arena = try arena_mod.WiredArena.init(total_arena, budget);
        defer arena.deinit();
        _ = try arena.allocPages(page.APPLE_PAGE_SIZE);

        const table_raw = try arena.allocAligned(table_bytes, 64);
        const expert_table: []moe.ExpertWeights = @alignCast(std.mem.bytesAsSlice(moe.ExpertWeights, table_raw));
        for (0..num_experts) |e| {
            const g_mem = try arena.allocPages(gu_blob);
            const u_mem = try arena.allocPages(gu_blob);
            const d_mem = try arena.allocPages(dn_blob);
            @memset(g_mem, 0);
            @memset(u_mem, 0);
            @memset(d_mem, 0);
            try fillSyntheticQuantMatrix(spec, g_mem[0..gu_w_bytes], @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, g_mem[gu_sb_off .. gu_sb_off + gu_sb_bytes])), intermediate_size, hidden_size, e * 7 + 1);
            try fillSyntheticQuantMatrix(spec, u_mem[0..gu_w_bytes], @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, u_mem[gu_sb_off .. gu_sb_off + gu_sb_bytes])), intermediate_size, hidden_size, e * 7 + 2);
            try fillSyntheticQuantMatrix(spec, d_mem[0..dn_w_bytes], @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, d_mem[dn_sb_off .. dn_sb_off + dn_sb_bytes])), hidden_size, intermediate_size, e * 7 + 3);
            expert_table[e] = .{
                .gate_qweight_offset = arena.offsetOf(g_mem.ptr),
                .gate_sb_offset = arena.offsetOf(g_mem.ptr) + gu_sb_off,
                .up_qweight_offset = arena.offsetOf(u_mem.ptr),
                .up_sb_offset = arena.offsetOf(u_mem.ptr) + gu_sb_off,
                .down_qweight_offset = arena.offsetOf(d_mem.ptr),
                .down_sb_offset = arena.offsetOf(d_mem.ptr) + dn_sb_off,
            };
        }

        const ws_mma = try moe.MoeWorkspace.init(&arena, ws_spec);
        const ws_ref = try moe.MoeWorkspace.init(&arena, ws_spec);
        const x_raw = try arena.allocAligned(x_bytes, 64);
        const logits_raw = try arena.allocAligned(logits_bytes, 64);
        const out_mma_raw = try arena.allocAligned(x_bytes, 64);
        const out_ref_raw = try arena.allocAligned(x_bytes, 64);

        const x_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, x_raw));
        const logits_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, logits_raw));
        const out_mma: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out_mma_raw));
        const out_ref: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out_ref_raw));

        var rng = std.Random.DefaultPrng.init(0x98_630_001 ^ @as(u64, @backingInt(bits)));
        const rand = rng.random();
        for (x_f16) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 1.2);
        for (0..max_m) |tok| {
            for (0..num_experts) |e| {
                const skew: f32 = if (e < 4) 1.6 else 0.0;
                logits_f32[tok * num_experts + e] = (rand.float(f32) - 0.5) * 2.0 + skew;
            }
        }

        const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
        defer gpu_buf.close();
        try compute.makeResident(&.{gpu_buf});
        defer {
            compute.removeResident(&.{gpu_buf}) catch |err| {
                std.debug.panic("removeResident failed in M9.8 short-suffix gate: {}", .{err});
            };
        }

        const x_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(x_raw.ptr) };
        const logits_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(logits_raw.ptr) };
        const table_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(table_raw.ptr) };
        const out_mma_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(out_mma_raw.ptr) };
        const out_ref_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(out_ref_raw.ptr) };
        const fmt = moe.ShortSuffixWeightFormat.fromQuantBits(bits);

        for ([_]u32{ 32, 128 }) |cur_m| {
            @memset(out_mma_raw, 0);
            @memset(out_ref_raw, 0);

            // Parity check
            {
                var frame = try compute.beginFrame(5000);
                errdefer frame.abort();
                try pipes.encodeMoEShortSuffixMma(&frame, .{
                    .base = .{
                        .x = x_bind,
                        .router = .{ .logits = .{ .binding = logits_bind, .dtype = .f32 } },
                        .weights_base = .{ .buffer = gpu_buf, .offset = 0 },
                        .expert_table = table_bind,
                        .workspace = &ws_mma,
                        .workspace_buf = gpu_buf,
                        .out = out_mma_bind,
                        .m = cur_m,
                        .num_experts = num_experts,
                        .top_k = top_k,
                        .hidden_size = hidden_size,
                        .intermediate_size = intermediate_size,
                    },
                    .gate_up_format = fmt,
                    .down_format = fmt,
                }, false);
                try pipes.encodeRouteTopK(&frame, .f32, .{
                    .logits = logits_bind,
                    .workspace = &ws_ref,
                    .workspace_buf = gpu_buf,
                    .m = cur_m,
                    .num_experts = num_experts,
                    .top_k = top_k,
                    .hidden_size = hidden_size,
                    .intermediate_size = intermediate_size,
                }, true);
                try pipes.encodeGateUpSwiglu(&frame, bits, .{
                    .x = x_bind,
                    .weights_base = .{ .buffer = gpu_buf, .offset = 0 },
                    .expert_table = table_bind,
                    .workspace = &ws_ref,
                    .workspace_buf = gpu_buf,
                    .m = cur_m,
                    .num_experts = num_experts,
                    .top_k = top_k,
                    .hidden_size = hidden_size,
                    .intermediate_size = intermediate_size,
                    .use_indirect = true,
                }, true);
                try pipes.encodeDownProj(&frame, bits, .{
                    .weights_base = .{ .buffer = gpu_buf, .offset = 0 },
                    .expert_table = table_bind,
                    .workspace = &ws_ref,
                    .workspace_buf = gpu_buf,
                    .m = cur_m,
                    .num_experts = num_experts,
                    .top_k = top_k,
                    .hidden_size = hidden_size,
                    .intermediate_size = intermediate_size,
                    .use_indirect = true,
                }, true);
                try pipes.encodeReduce(&frame, .{
                    .workspace = &ws_ref,
                    .workspace_buf = gpu_buf,
                    .out = out_ref_bind,
                    .m = cur_m,
                    .hidden_size = hidden_size,
                    .top_k = top_k,
                }, true);
                try compute.wait(try frame.commit(), 5000);

                const n_out = @as(usize, cur_m) * hidden_size;
                const cos_sim = cosineSimilarityF16(out_mma[0..n_out], out_ref[0..n_out]);
                if (cos_sim < min_affine_cos) min_affine_cos = cos_sim;
            }

            // Benchmark q4_affine latency vs baseline MoE
            if (bits == .q4) {
                var mma_ns: u64 = 0;
                var ref_ns: u64 = 0;
                for (0..warmup_iters + bench_iters) |it| {
                    const pool = objc_autoreleasePoolPush();
                    defer objc_autoreleasePoolPop(pool);
                    const t0 = try vmstat.nowNs();
                    var f = try compute.beginFrame(5000);
                    errdefer f.abort();
                    try pipes.encodeMoEShortSuffixMma(&f, .{
                        .base = .{
                            .x = x_bind,
                            .router = .{ .logits = .{ .binding = logits_bind, .dtype = .f32 } },
                            .weights_base = .{ .buffer = gpu_buf, .offset = 0 },
                            .expert_table = table_bind,
                            .workspace = &ws_mma,
                            .workspace_buf = gpu_buf,
                            .out = out_mma_bind,
                            .m = cur_m,
                            .num_experts = num_experts,
                            .top_k = top_k,
                            .hidden_size = hidden_size,
                            .intermediate_size = intermediate_size,
                        },
                        .gate_up_format = .q4_affine,
                        .down_format = .q4_affine,
                    }, false);
                    try compute.wait(try f.commit(), 5000);
                    const t1 = try vmstat.nowNs();
                    if (it >= warmup_iters) mma_ns += (t1 - t0);
                }
                for (0..warmup_iters + bench_iters) |it| {
                    const pool = objc_autoreleasePoolPush();
                    defer objc_autoreleasePoolPop(pool);
                    const t0 = try vmstat.nowNs();
                    var f = try compute.beginFrame(5000);
                    errdefer f.abort();
                    try pipes.encodeRouteTopK(&f, .f32, .{
                        .logits = logits_bind,
                        .workspace = &ws_ref,
                        .workspace_buf = gpu_buf,
                        .m = cur_m,
                        .num_experts = num_experts,
                        .top_k = top_k,
                        .hidden_size = hidden_size,
                        .intermediate_size = intermediate_size,
                    }, false);
                    try pipes.encodeGateUpSwiglu(&f, bits, .{
                        .x = x_bind,
                        .weights_base = .{ .buffer = gpu_buf, .offset = 0 },
                        .expert_table = table_bind,
                        .workspace = &ws_ref,
                        .workspace_buf = gpu_buf,
                        .m = cur_m,
                        .num_experts = num_experts,
                        .top_k = top_k,
                        .hidden_size = hidden_size,
                        .intermediate_size = intermediate_size,
                        .use_indirect = true,
                    }, true);
                    try pipes.encodeDownProj(&f, bits, .{
                        .weights_base = .{ .buffer = gpu_buf, .offset = 0 },
                        .expert_table = table_bind,
                        .workspace = &ws_ref,
                        .workspace_buf = gpu_buf,
                        .m = cur_m,
                        .num_experts = num_experts,
                        .top_k = top_k,
                        .hidden_size = hidden_size,
                        .intermediate_size = intermediate_size,
                        .use_indirect = true,
                    }, true);
                    try pipes.encodeReduce(&f, .{
                        .workspace = &ws_ref,
                        .workspace_buf = gpu_buf,
                        .out = out_ref_bind,
                        .m = cur_m,
                        .hidden_size = hidden_size,
                        .top_k = top_k,
                    }, true);
                    try compute.wait(try f.commit(), 5000);
                    const t1 = try vmstat.nowNs();
                    if (it >= warmup_iters) ref_ns += (t1 - t0);
                }

                const mma_us = (@as(f64, @floatFromInt(mma_ns)) / @as(f64, @floatFromInt(bench_iters))) / 1000.0;
                const ref_us = (@as(f64, @floatFromInt(ref_ns)) / @as(f64, @floatFromInt(bench_iters))) / 1000.0;
                if (cur_m == 32) {
                    report.short_suffix_m32_us = mma_us;
                    report.short_suffix_baseline_m32_us = ref_us;
                    report.short_suffix_speedup_m32 = if (mma_us > 0.0) ref_us / mma_us else 0.0;
                } else {
                    report.short_suffix_m128_us = mma_us;
                    report.short_suffix_baseline_m128_us = ref_us;
                    report.short_suffix_speedup_m128 = if (mma_us > 0.0) ref_us / mma_us else 0.0;
                }
            }
        }
    }

    // 2. gguf_iq3_xxs + SoftcappedSwiGLU(4.0, 25.0) at M = 32 and M = 128 vs CPU FP32 ref.
    {
        const iq_experts: u32 = 8;
        const iq_topk: u32 = 2;
        const iq_h: u32 = 256;
        const iq_i: u32 = 256;
        const row_bytes: usize = 98;
        const mat_bytes: usize = iq_i * row_bytes;
        const mat_blob = try page.alignUp(mat_bytes);
        const ws_spec: moe.WorkspaceSpec = .{
            .max_tokens = max_m,
            .num_experts = iq_experts,
            .top_k = iq_topk,
            .hidden_size = iq_h,
            .intermediate_size = iq_i,
        };
        const ws_bytes = try moe.MoeWorkspace.requiredBytes(ws_spec);
        const x_bytes = @as(usize, max_m) * iq_h * @sizeOf(f16);
        const logits_bytes = @as(usize, max_m) * iq_experts * @sizeOf(f32);
        const table_bytes = @as(usize, iq_experts) * @sizeOf(moe.ExpertWeights);
        const total_arena = try page.alignUp(@as(usize, iq_experts) * 3 * mat_blob + ws_bytes + 2 * x_bytes + logits_bytes + table_bytes + 8 * page.APPLE_PAGE_SIZE);

        var arena = try arena_mod.WiredArena.init(total_arena, budget);
        defer arena.deinit();
        _ = try arena.allocPages(page.APPLE_PAGE_SIZE);

        const table_raw = try arena.allocAligned(table_bytes, 64);
        const expert_table: []moe.ExpertWeights = @alignCast(std.mem.bytesAsSlice(moe.ExpertWeights, table_raw));

        var rng = std.Random.DefaultPrng.init(0x98_103_2540);
        const rand = rng.random();
        const fillIq3Blocks = struct {
            fn run(dst: []u8, rows: usize, r: std.Random) void {
                for (0..rows) |row| {
                    const blk = dst[row * 98 ..][0..98];
                    const d_h: f16 = @floatCast(@as(f32, 0.015 + r.float(f32) * 0.025));
                    const d_bits: u16 = @bitCast(d_h);
                    blk[0] = @intCast(d_bits & 0xFF);
                    blk[1] = @intCast((d_bits >> 8) & 0xFF);
                    for (2..66) |b| blk[b] = r.int(u8);
                    for (0..8) |ib| {
                        const sc4: u32 = r.intRangeLessThan(u32, 0, 16);
                        const s0: u32 = r.intRangeLessThan(u32, 0, 128);
                        const s1: u32 = r.intRangeLessThan(u32, 0, 128);
                        const s2: u32 = r.intRangeLessThan(u32, 0, 128);
                        const s3: u32 = r.intRangeLessThan(u32, 0, 128);
                        const aux: u32 = s0 | (s1 << 7) | (s2 << 14) | (s3 << 21) | (sc4 << 28);
                        const off = 66 + ib * 4;
                        std.mem.writeInt(u32, blk[off..][0..4], aux, .little);
                    }
                }
            }
        }.run;

        var g_slices: [iq_experts][]u8 = undefined;
        var u_slices: [iq_experts][]u8 = undefined;
        var d_slices: [iq_experts][]u8 = undefined;
        for (0..iq_experts) |e| {
            g_slices[e] = try arena.allocPages(mat_blob);
            u_slices[e] = try arena.allocPages(mat_blob);
            d_slices[e] = try arena.allocPages(mat_blob);
            @memset(g_slices[e], 0);
            @memset(u_slices[e], 0);
            @memset(d_slices[e], 0);
            fillIq3Blocks(g_slices[e], iq_i, rand);
            fillIq3Blocks(u_slices[e], iq_i, rand);
            fillIq3Blocks(d_slices[e], iq_h, rand);
            expert_table[e] = .{
                .gate_qweight_offset = arena.offsetOf(g_slices[e].ptr),
                .gate_sb_offset = 0,
                .up_qweight_offset = arena.offsetOf(u_slices[e].ptr),
                .up_sb_offset = 0,
                .down_qweight_offset = arena.offsetOf(d_slices[e].ptr),
                .down_sb_offset = 0,
            };
        }

        const ws = try moe.MoeWorkspace.init(&arena, ws_spec);
        const x_raw = try arena.allocAligned(x_bytes, 64);
        const logits_raw = try arena.allocAligned(logits_bytes, 64);
        const out_raw = try arena.allocAligned(x_bytes, 64);
        const x_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, x_raw));
        const logits_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, logits_raw));
        const out_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out_raw));
        for (x_f16) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 1.1);
        for (logits_f32) |*v| v.* = (rand.float(f32) - 0.5) * 2.5;

        const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
        defer gpu_buf.close();
        try compute.makeResident(&.{ gpu_buf, qf_pipes.codebook_buf });
        defer {
            compute.removeResident(&.{ gpu_buf, qf_pipes.codebook_buf }) catch |err| {
                std.debug.panic("removeResident failed in M9.8 iq3 gate: {}", .{err});
            };
        }

        const g_ref = try allocator.alloc(f32, @as(usize, iq_experts) * iq_i * iq_h);
        defer allocator.free(g_ref);
        const u_ref = try allocator.alloc(f32, @as(usize, iq_experts) * iq_i * iq_h);
        defer allocator.free(u_ref);
        const d_ref = try allocator.alloc(f32, @as(usize, iq_experts) * iq_h * iq_i);
        defer allocator.free(d_ref);
        for (0..iq_experts) |e| {
            for (0..iq_i) |r| {
                try quant_formats.dequantRowCpuRef(.gguf_iq3_xxs, 256, g_slices[e][0..mat_bytes], &.{}, r, iq_i, iq_h, g_ref[(e * iq_i + r) * iq_h ..][0..iq_h]);
                try quant_formats.dequantRowCpuRef(.gguf_iq3_xxs, 256, u_slices[e][0..mat_bytes], &.{}, r, iq_i, iq_h, u_ref[(e * iq_i + r) * iq_h ..][0..iq_h]);
                try quant_formats.dequantRowCpuRef(.gguf_iq3_xxs, 256, d_slices[e][0..mat_bytes], &.{}, r, iq_h, iq_i, d_ref[(e * iq_h + r) * iq_i ..][0..iq_i]);
            }
        }

        const ref_f16 = try allocator.alloc(f16, @as(usize, max_m) * iq_h);
        defer allocator.free(ref_f16);
        var inter_tmp: [iq_i]f32 = undefined;

        for ([_]u32{ 32, 128 }) |cur_m| {
            @memset(out_raw, 0);
            var frame = try compute.beginFrame(5000);
            errdefer frame.abort();
            try pipes.encodeMoEShortSuffixMma(&frame, .{
                .base = .{
                    .x = .{ .buffer = gpu_buf, .offset = arena.offsetOf(x_raw.ptr) },
                    .router = .{ .logits = .{ .binding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(logits_raw.ptr) }, .dtype = .f32 } },
                    .weights_base = .{ .buffer = gpu_buf, .offset = 0 },
                    .expert_table = .{ .buffer = gpu_buf, .offset = arena.offsetOf(table_raw.ptr) },
                    .workspace = &ws,
                    .workspace_buf = gpu_buf,
                    .out = .{ .buffer = gpu_buf, .offset = arena.offsetOf(out_raw.ptr) },
                    .m = cur_m,
                    .num_experts = iq_experts,
                    .top_k = iq_topk,
                    .hidden_size = iq_h,
                    .intermediate_size = iq_i,
                },
                .gate_up_format = .gguf_iq3_xxs,
                .down_format = .gguf_iq3_xxs,
                .gate_softcap = 4.0,
                .up_softcap = 25.0,
                .qf_pipes = &qf_pipes,
            }, false);
            try compute.wait(try frame.commit(), 5000);

            for (0..cur_m) |tok| {
                var acc_tok: [iq_h]f32 = @splat(0.0);
                for (0..iq_topk) |ki| {
                    const e = ws.scratch_topk_experts[tok * iq_topk + ki];
                    const rw = ws.scratch_topk_weights[tok * iq_topk + ki];
                    for (0..iq_i) |r| {
                        var g_s: f32 = 0.0;
                        var u_s: f32 = 0.0;
                        for (0..iq_h) |k_i| {
                            const xv: f32 = @floatCast(x_f16[tok * iq_h + k_i]);
                            g_s += xv * g_ref[(e * iq_i + r) * iq_h + k_i];
                            u_s += xv * u_ref[(e * iq_i + r) * iq_h + k_i];
                        }
                        const sig_g = 1.0 / (1.0 + @exp(-g_s));
                        const act_h: f16 = @floatCast(softcapF32(g_s, 4.0) * sig_g * softcapF32(u_s, 25.0));
                        inter_tmp[r] = @floatCast(act_h);
                    }
                    for (0..iq_h) |c| {
                        var ds: f32 = 0.0;
                        for (0..iq_i) |k_i| ds += inter_tmp[k_i] * d_ref[(e * iq_h + c) * iq_i + k_i];
                        acc_tok[c] += ds * rw;
                    }
                }
                for (0..iq_h) |c| ref_f16[tok * iq_h + c] = @floatCast(acc_tok[c]);
            }

            const n_out = @as(usize, cur_m) * iq_h;
            const cos_sim = cosineSimilarityF16(out_f16[0..n_out], ref_f16[0..n_out]);
            if (cos_sim < min_iq3_cos) min_iq3_cos = cos_sim;
        }
    }

    report.short_suffix_min_cos_sim = min_affine_cos;
    report.short_suffix_iq3_min_cos_sim = min_iq3_cos;
    report.short_suffix_ok = (min_affine_cos >= 0.99995 and min_iq3_cos >= 0.99995);
}

// ---------------------------------------------------------------------------
// Gate 2: G30 32K+ Global Split-KV Gate
// ---------------------------------------------------------------------------

fn computeHeadKlAndCosF16(
    ref_out: []const f16,
    cand_out: []const f16,
    num_rows: usize,
    head_dim: usize,
) struct { cos_sim: f64, mean_kl: f64 } {
    const cos_sim = cosineSimilarityF16(ref_out, cand_out);
    var sum_kl: f64 = 0.0;
    for (0..num_rows) |hi| {
        const off = hi * head_dim;
        var mr: f64 = -std.math.inf(f64);
        var mc: f64 = -std.math.inf(f64);
        for (0..head_dim) |d| {
            const rv: f64 = @as(f32, @floatCast(ref_out[off + d]));
            const cv: f64 = @as(f32, @floatCast(cand_out[off + d]));
            if (!std.math.isFinite(rv) or !std.math.isFinite(cv)) return .{ .cos_sim = 0.0, .mean_kl = 1.0e9 };
            mr = @max(mr, rv);
            mc = @max(mc, cv);
        }
        var sr: f64 = 0.0;
        var sc: f64 = 0.0;
        for (0..head_dim) |d| {
            sr += @exp(@as(f32, @floatCast(ref_out[off + d])) - mr);
            sc += @exp(@as(f32, @floatCast(cand_out[off + d])) - mc);
        }
        const lsr = mr + @log(sr);
        const lsc = mc + @log(sc);
        var kl: f64 = 0.0;
        for (0..head_dim) |d| {
            const lpr = @as(f32, @floatCast(ref_out[off + d])) - lsr;
            const lpc = @as(f32, @floatCast(cand_out[off + d])) - lsc;
            kl += @exp(lpr) * (lpr - lpc);
        }
        sum_kl += @max(0.0, kl);
    }
    return .{
        .cos_sim = cos_sim,
        .mean_kl = if (num_rows > 0) sum_kl / @as(f64, @floatFromInt(num_rows)) else 0.0,
    };
}

fn runGlobalSplitKvGate(
    allocator: std.mem.Allocator,
    device: metal.Device,
    compute: *metal.Compute,
    pipes: ink2_gpu.Inkling2Hy4Pipelines,
    budget: budget_mod.Budget,
    quick: bool,
    report: *M98Report,
) !void {
    const num_q: u32 = 8;
    const num_q_heads: u32 = 32;
    const num_kv_heads: u32 = 8;
    const head_dim: u32 = 128;
    const chunk_tokens: u32 = 512;
    const num_tiles: u32 = 64;
    const kv_len: u32 = num_tiles * chunk_tokens; // 32,768
    const base_pos: u32 = 32_509; // crosses fixed-256 split boundary 32,512 = 127 * 256!
    const d_rel: u32 = ink2_gpu.DEFAULT_REL_DIM;
    const rel_extent: u32 = ink2_gpu.DEFAULT_REL_EXTENT;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const scratch_bytes = ink2_gpu.splitKvScratchBytes(num_q, num_q_heads, head_dim, kv_len);
    const table_bytes = try hybrid.HybridKvRing.tableRequiredBytes(num_tiles);
    const q_bytes = @as(usize, num_q) * num_q_heads * head_dim * @sizeOf(f16);
    const q_rel_bytes = @as(usize, num_q) * num_q_heads * d_rel * @sizeOf(f16);
    const rel_emb_bytes = @as(usize, rel_extent) * d_rel * @sizeOf(f16);
    const sink_bytes = @as(usize, num_q) * num_q_heads * @sizeOf(f32);
    const gate_bytes = q_bytes;
    const total_arena = try page.alignUp(
        table_bytes + scratch_bytes + q_bytes * 5 + q_rel_bytes + rel_emb_bytes + sink_bytes + 65536,
    );

    var arena = try arena_mod.WiredArena.init(total_arena, budget);
    defer arena.deinit();

    var kv_ring = try hybrid.HybridKvRing.init(allocator, device, &arena, .{
        .mode = .full_chunk_512,
        .num_kv_heads = num_kv_heads,
        .head_dim = head_dim,
        .num_tiles = num_tiles,
    });
    defer kv_ring.deinit(allocator);

    const q_raw = try arena.allocAligned(q_bytes, 64);
    const q_rel_raw = try arena.allocAligned(q_rel_bytes, 64);
    const rel_emb_raw = try arena.allocAligned(rel_emb_bytes, 64);
    const sink_raw = try arena.allocAligned(sink_bytes, 64);
    const gate_raw = try arena.allocAligned(gate_bytes, 64);
    const out_split_m8_raw = try arena.allocAligned(q_bytes, 64);
    const out_split_m1_raw = try arena.allocAligned(q_bytes, 64);
    const out_single_m8_raw = try arena.allocAligned(q_bytes, 64);
    const scratch_raw = try arena.allocAligned(scratch_bytes, 64);

    const q_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, q_raw));
    const q_rel_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, q_rel_raw));
    const rel_emb_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, rel_emb_raw));
    const sink_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, sink_raw));
    const gate_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, gate_raw));
    const out_split_m8: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out_split_m8_raw));
    const out_split_m1: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out_split_m1_raw));
    const out_single_m8: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out_single_m8_raw));

    fillSynthF16(q_f16, 17, 0.25);
    fillSynthF16(q_rel_f16, 41, 0.45);
    fillSynthF16(rel_emb_f16, 83, 0.40);
    for (sink_f32, 0..) |*s, i| s.* = synthF32(211 + i, 0.09);
    fillSynthF16(gate_f16, 257, 0.14);

    // Populate 64 KvTile pairs (`32,768` tokens) quickly using one filled pattern + per-chunk perturbation.
    const tile_elems: usize = @as(usize, num_kv_heads) * chunk_tokens * head_dim;
    const k_pattern = try allocator.alloc(f16, tile_elems);
    defer allocator.free(k_pattern);
    const v_pattern = try allocator.alloc(f16, tile_elems);
    defer allocator.free(v_pattern);
    fillSynthF16(k_pattern, 307, 0.24);
    fillSynthF16(v_pattern, 397, 0.10);

    for (0..num_tiles) |c| {
        var kg = try kv_ring.k_tiles[c].lock(false);
        errdefer kg.release();
        var vg = try kv_ring.v_tiles[c].lock(false);
        errdefer vg.release();
        const ks = kg.bytes_per_row / @sizeOf(f16);
        const vs = vg.bytes_per_row / @sizeOf(f16);
        const kd: []f16 = @alignCast(std.mem.bytesAsSlice(f16, kg.bytes));
        const vd: []f16 = @alignCast(std.mem.bytesAsSlice(f16, vg.bytes));
        const total_rows = @as(usize, num_kv_heads) * chunk_tokens;
        for (0..total_rows) |row| {
            @memcpy(kd[row * ks ..][0..head_dim], k_pattern[row * head_dim ..][0..head_dim]);
            @memcpy(vd[row * vs ..][0..head_dim], v_pattern[row * head_dim ..][0..head_dim]);
        }
        // Per-chunk deterministic perturbation so every 512-token chunk is distinct.
        kd[0] = @floatCast(synthF32(c * 19 + 1, 0.25));
        vd[0] = @floatCast(synthF32(c * 23 + 3, 0.12));
        try vg.unlock();
        try kg.unlock();
    }

    const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
    defer gpu_buf.close();
    try compute.makeResident(&.{gpu_buf});
    defer {
        compute.removeResident(&.{gpu_buf}) catch |err| {
            std.debug.panic("removeResident(gpu_buf) failed in M9.8 Split-KV gate: {}", .{err});
        };
    }
    try compute.makeTilesResident(kv_ring.k_tiles);
    try compute.makeTilesResident(kv_ring.v_tiles);

    const scratch_b: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(scratch_raw.ptr) };
    const row_q_bytes = @as(usize, num_q_heads) * head_dim * @sizeOf(f16);
    const row_qr_bytes = @as(usize, num_q_heads) * d_rel * @sizeOf(f16);
    const row_sink_bytes = @as(usize, num_q_heads) * @sizeOf(f32);

    const dispatchAttn = struct {
        fn run(
            p: ink2_gpu.Inkling2Hy4Pipelines,
            comp: *metal.Compute,
            buf: metal.Buffer,
            ring: *const hybrid.HybridKvRing,
            sb: metal.BufferBinding,
            q_off: u64,
            qr_off: u64,
            rel_off: u64,
            sink_off: u64,
            gate_off: u64,
            out_off: u64,
            cur_num_q: u32,
            cur_base_pos: u32,
            min_len: u32,
        ) !void {
            var f = try comp.beginFrame(5000);
            errdefer f.abort();
            try p.encodeInkling2GlobalSplitKv(&f, .{
                .q = .{ .buffer = buf, .offset = q_off },
                .q_rel = .{ .buffer = buf, .offset = qr_off },
                .rel_emb = .{ .buffer = buf, .offset = rel_off },
                .kv_ring = ring,
                .kv_ring_buf = buf,
                .kv_tiles = ring.tileTableBinding(buf),
                .sink_logits = .{ .buffer = buf, .offset = sink_off },
                .sink_per_token = true,
                .gate_attn = .{ .buffer = buf, .offset = gate_off },
                .gate_mode = .sigmoid,
                .scratch = sb,
                .scratch_max_seq_len = kv_len,
                .out = .{ .buffer = buf, .offset = out_off },
                .num_q = cur_num_q,
                .base_pos = cur_base_pos,
                .kv_len = kv_len,
                .num_q_heads = num_q_heads,
                .num_kv_heads = num_kv_heads,
                .head_dim = head_dim,
                .chunk_tokens = chunk_tokens,
                .d_rel = d_rel,
                .rel_extent = rel_extent,
                .use_log_scaling = true,
                .log_scale_alpha = 1.0,
                .scale = scale,
                .qk_l2_clip = ink2_gpu.INKLING2_DEFAULT_QK_L2_CLIP,
                .rel_l2_clip = ink2_gpu.INKLING2_DEFAULT_REL_L2_CLIP,
                .rel_scale = 0.5,
                .attn_softcap = ink2_gpu.INKLING2_DEFAULT_ATTN_SOFTCAP,
                .split_kv_min_len = min_len,
            }, false);
            try comp.wait(try f.commit(), 5000);
        }
    }.run;

    // 1. M = 8 Split-KV (`32,768`) vs M = 8 single-pass reference.
    try dispatchAttn(
        pipes,
        compute,
        gpu_buf,
        &kv_ring,
        scratch_b,
        arena.offsetOf(q_raw.ptr),
        arena.offsetOf(q_rel_raw.ptr),
        arena.offsetOf(rel_emb_raw.ptr),
        arena.offsetOf(sink_raw.ptr),
        arena.offsetOf(gate_raw.ptr),
        arena.offsetOf(out_split_m8_raw.ptr),
        num_q,
        base_pos,
        ink2_gpu.INKLING2_SPLIT_KV_DEFAULT_MIN_LEN,
    );
    try dispatchAttn(
        pipes,
        compute,
        gpu_buf,
        &kv_ring,
        scratch_b,
        arena.offsetOf(q_raw.ptr),
        arena.offsetOf(q_rel_raw.ptr),
        arena.offsetOf(rel_emb_raw.ptr),
        arena.offsetOf(sink_raw.ptr),
        arena.offsetOf(gate_raw.ptr),
        arena.offsetOf(out_single_m8_raw.ptr),
        num_q,
        base_pos,
        kv_len + 1,
    );

    // 2. M = 1 Split-KV at base_pos + r for r in 0..7 vs row r of M = 8 Split-KV.
    var max_row_diff: f32 = 0.0;
    for (0..num_q) |r| {
        try dispatchAttn(
            pipes,
            compute,
            gpu_buf,
            &kv_ring,
            scratch_b,
            arena.offsetOf(q_raw.ptr) + r * row_q_bytes,
            arena.offsetOf(q_rel_raw.ptr) + r * row_qr_bytes,
            arena.offsetOf(rel_emb_raw.ptr),
            arena.offsetOf(sink_raw.ptr) + r * row_sink_bytes,
            arena.offsetOf(gate_raw.ptr) + r * row_q_bytes,
            arena.offsetOf(out_split_m1_raw.ptr) + r * row_q_bytes,
            1,
            base_pos + @as(u32, @intCast(r)),
            ink2_gpu.INKLING2_SPLIT_KV_DEFAULT_MIN_LEN,
        );
        const row_elems = @as(usize, num_q_heads) * head_dim;
        for (0..row_elems) |ei| {
            const a: f32 = @floatCast(out_split_m1[r * row_elems + ei]);
            const b: f32 = @floatCast(out_split_m8[r * row_elems + ei]);
            max_row_diff = @max(max_row_diff, @abs(a - b));
        }
    }

    const kl_stats = computeHeadKlAndCosF16(
        out_single_m8,
        out_split_m8,
        @as(usize, num_q) * num_q_heads,
        head_dim,
    );

    // 3. Measure Split-KV vs single-pass latency & effective KV bandwidth (`M = 1` and `M = 8`).
    const warmup_iters: usize = if (quick) 1 else 2;
    const bench_iters: usize = if (quick) 1 else 4;
    var sp_m1_ns: u64 = 0;
    var sg_m1_ns: u64 = 0;
    var sp_m8_ns: u64 = 0;
    var sg_m8_ns: u64 = 0;

    for (0..warmup_iters + bench_iters) |it| {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const t0 = try vmstat.nowNs();
        try dispatchAttn(pipes, compute, gpu_buf, &kv_ring, scratch_b, arena.offsetOf(q_raw.ptr), arena.offsetOf(q_rel_raw.ptr), arena.offsetOf(rel_emb_raw.ptr), arena.offsetOf(sink_raw.ptr), arena.offsetOf(gate_raw.ptr), arena.offsetOf(out_split_m1_raw.ptr), 1, base_pos, ink2_gpu.INKLING2_SPLIT_KV_DEFAULT_MIN_LEN);
        const t1 = try vmstat.nowNs();
        const t2 = try vmstat.nowNs();
        try dispatchAttn(pipes, compute, gpu_buf, &kv_ring, scratch_b, arena.offsetOf(q_raw.ptr), arena.offsetOf(q_rel_raw.ptr), arena.offsetOf(rel_emb_raw.ptr), arena.offsetOf(sink_raw.ptr), arena.offsetOf(gate_raw.ptr), arena.offsetOf(out_single_m8_raw.ptr), 1, base_pos, kv_len + 1);
        const t3 = try vmstat.nowNs();
        const t4 = try vmstat.nowNs();
        try dispatchAttn(pipes, compute, gpu_buf, &kv_ring, scratch_b, arena.offsetOf(q_raw.ptr), arena.offsetOf(q_rel_raw.ptr), arena.offsetOf(rel_emb_raw.ptr), arena.offsetOf(sink_raw.ptr), arena.offsetOf(gate_raw.ptr), arena.offsetOf(out_split_m8_raw.ptr), num_q, base_pos, ink2_gpu.INKLING2_SPLIT_KV_DEFAULT_MIN_LEN);
        const t5 = try vmstat.nowNs();
        const t6 = try vmstat.nowNs();
        try dispatchAttn(pipes, compute, gpu_buf, &kv_ring, scratch_b, arena.offsetOf(q_raw.ptr), arena.offsetOf(q_rel_raw.ptr), arena.offsetOf(rel_emb_raw.ptr), arena.offsetOf(sink_raw.ptr), arena.offsetOf(gate_raw.ptr), arena.offsetOf(out_single_m8_raw.ptr), num_q, base_pos, kv_len + 1);
        const t7 = try vmstat.nowNs();
        if (it >= warmup_iters) {
            sp_m1_ns += (t1 - t0);
            sg_m1_ns += (t3 - t2);
            sp_m8_ns += (t5 - t4);
            sg_m8_ns += (t7 - t6);
        }
    }

    const div_f: f64 = @floatFromInt(bench_iters);
    report.split_kv_len = kv_len;
    report.split_kv_m1_us = (@as(f64, @floatFromInt(sp_m1_ns)) / div_f) / 1000.0;
    report.split_kv_single_m1_us = (@as(f64, @floatFromInt(sg_m1_ns)) / div_f) / 1000.0;
    report.split_kv_m8_us = (@as(f64, @floatFromInt(sp_m8_ns)) / div_f) / 1000.0;
    report.split_kv_single_m8_us = (@as(f64, @floatFromInt(sg_m8_ns)) / div_f) / 1000.0;
    const kv_bytes_read: f64 = @as(f64, @floatFromInt(@as(u64, base_pos + 1) * num_kv_heads * 2 * head_dim * @sizeOf(f16)));
    report.split_kv_m1_gbs = if (report.split_kv_m1_us > 0.0) kv_bytes_read / (report.split_kv_m1_us * 1000.0) else 0.0;
    report.split_kv_m8_gbs = if (report.split_kv_m8_us > 0.0) kv_bytes_read / (report.split_kv_m8_us * 1000.0) else 0.0;
    report.split_kv_cos_sim = kl_stats.cos_sim;
    report.split_kv_mean_kl = kl_stats.mean_kl;
    report.split_kv_m1_m8_max_abs_diff = max_row_diff;
    report.split_kv_ok = (kl_stats.cos_sim >= 0.9999) and (kl_stats.mean_kl <= 3e-3) and (max_row_diff <= 1e-6);
}

// ---------------------------------------------------------------------------
// Gate 3: D17 LoopCD + Exclude Thinking + Core x 2 + DFlare Lossless Gate
// ---------------------------------------------------------------------------

fn buildSynthQ4LoopBundle(allocator: std.mem.Allocator) !graph.SynthInkling2LoopBundle {
    const vocab: u32 = 64;
    const h: u32 = 64;
    const n_layers: u32 = 4;
    const n_heads: u32 = 2;
    const n_kv: u32 = 2;
    const head_dim: u32 = 32;
    const qd: u32 = n_heads * head_dim;
    const kvd: u32 = n_kv * head_dim;
    const d_rel: u32 = 16;
    const rel_extent: u32 = 16;
    const inter: u32 = 64;
    const n_exp: u32 = 4;
    const top_k: u32 = 2;

    const layer_attns = try allocator.alloc(graph.AttentionKind, n_layers);
    errdefer allocator.free(layer_attns);
    @memset(layer_attns, .gqa_full);

    const cfg: graph.GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .moe_swiglu,
            .has_shared_expert = false,
            .residual_kind = .single_stream,
            .residual_branches = 1,
            .memory_lookup_kind = .none,
            .loop_schedule = .{
                .mode = .native_recurrent,
                .start_layer = 1,
                .end_layer = 3,
                .max_loops = 3,
                .inject_x_init = false,
                .adapter_kind = .none,
                .early_exit_gate = .none,
            },
        },
        .m82_family = .inkling2_loop,
        .m82_cfg = .{
            .d_rel = d_rel,
            .rel_extent = rel_extent,
            .sliding_window_size = 32,
            .n_layers_per_attn_res_block = 2,
            .qk_l2_clip_threshold = 4.0,
            .rel_l2_clip_threshold = 4.0,
            .log_scaling_n_floor = 0,
            .log_scaling_alpha = 0.0,
            .use_value_norm_no_gamma = true,
            .mlp_gate_softcap = 4.0,
            .mlp_up_softcap = 25.0,
            .route_scale = 1.5,
            .final_logit_softcapping = 30.0,
        },
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .intermediate_size = inter,
        .moe_intermediate_size = inter,
        .num_experts = n_exp,
        .num_experts_per_tok = top_k,
        .rope_theta = 10_000.0,
    };

    var blobs: std.ArrayListUnmanaged(graph.TestTensorBlob) = .empty;
    var owned_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (blobs.items) |b| allocator.free(b.bytes);
        blobs.deinit(allocator);
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
    }

    const Helpers = struct {
        fn addBlob(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(graph.TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            dt: amf.DType,
            layer: u16,
            expert_id: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
            data_ov: u64,
            p_off: u64,
            p_len: u64,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            errdefer alloc.free(dup);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layout = .row_major,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
                .data_bytes_override = data_ov,
                .params_offset = p_off,
                .params_bytes = p_len,
            });
        }
        fn mkF16(alloc: std.mem.Allocator, elems: usize, seed: usize, scale: f32) ![]u8 {
            const out = try alloc.alloc(u8, elems * @sizeOf(f16));
            for (0..elems) |i| {
                const v: f16 = @floatCast(synthF32(seed +% i *% 7, scale));
                std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(v), .little);
            }
            return out;
        }
        fn mkOneBf16(alloc: std.mem.Allocator, elems: usize) ![]u8 {
            const out = try alloc.alloc(u8, elems * 2);
            for (0..elems) |i| {
                std.mem.writeInt(u16, out[i * 2 ..][0..2], 0x3F80, .little);
            }
            return out;
        }
        fn mkQ4(alloc: std.mem.Allocator, n_rows: usize, k_cols: usize, seed: usize) !struct { bytes: []u8, data_ov: u64, p_off: u64, p_len: u64 } {
            const spec: quant.QuantSpec = .{ .bits = .q4, .group_size = 64 };
            const Ops = quant.QuantOps(spec);
            const w_bytes = (try Ops.rowWeightBytes(k_cols)) * n_rows;
            const sb_off = amf.align64(w_bytes);
            const sb_bytes = (k_cols / 64) * n_rows * @sizeOf(quant.ScaleBias);
            const out = try alloc.alloc(u8, sb_off + sb_bytes);
            @memset(out, 0);
            try fillSyntheticQuantMatrixBytes(spec, out[0..w_bytes], out[sb_off..][0..sb_bytes], n_rows, k_cols, seed);
            return .{ .bytes = out, .data_ov = w_bytes, .p_off = sb_off, .p_len = sb_bytes };
        }
    };

    try Helpers.addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try Helpers.mkF16(allocator, vocab * h, 8301, 0.20), 0, 0, 0);
    var nbuf: [128]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: usize = 9400 + l * 100;
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try Helpers.mkOneBf16(allocator, h), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try Helpers.mkOneBf16(allocator, h), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wq_du", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qd, h, 0, 0 }, 2, try Helpers.mkF16(allocator, qd * h, sb + 1, 0.08), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wk_dv", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kvd, h, 0, 0 }, 2, try Helpers.mkF16(allocator, kvd * h, sb + 2, 0.08), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wv_dv", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kvd, h, 0, 0 }, 2, try Helpers.mkF16(allocator, kvd * h, sb + 3, 0.08), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wo_ud", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, qd, 0, 0 }, 2, try Helpers.mkF16(allocator, h * qd, sb + 4, 0.08), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wr_du", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ n_heads * d_rel, h, 0, 0 }, 2, try Helpers.mkF16(allocator, n_heads * d_rel * h, sb + 5, 0.06), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.rel_logits_proj.proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ rel_extent, d_rel, 0, 0 }, 2, try Helpers.mkF16(allocator, rel_extent * d_rel, sb + 6, 0.08), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.gate_attn", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qd, h, 0, 0 }, 2, try Helpers.mkF16(allocator, qd * h, sb + 7, 0.08), 0, 0, 0);
        try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate", .{l}), .router, .f16, @intCast(l), amf.NO_EXPERT, .{ n_exp, h, 0, 0 }, 2, try Helpers.mkF16(allocator, n_exp * h, sb + 8, 0.12), 0, 0, 0);
        for (0..n_exp) |e| {
            const es = sb + 20 + e * 4;
            const w13 = try Helpers.mkQ4(allocator, 2 * inter, h, es + 1);
            try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.w13", .{ l, e }), .hot_expert, .q4_affine, @intCast(l), @intCast(e), .{ 2 * inter, h, 0, 0 }, 2, w13.bytes, w13.data_ov, w13.p_off, w13.p_len);
            const w2 = try Helpers.mkQ4(allocator, h, inter, es + 2);
            try Helpers.addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .q4_affine, @intCast(l), @intCast(e), .{ h, inter, 0, 0 }, 2, w2.bytes, w2.data_ov, w2.p_off, w2.p_len);
        }
    }
    try Helpers.addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try Helpers.mkOneBf16(allocator, h), 0, 0, 0);
    try Helpers.addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try Helpers.mkF16(allocator, vocab * h, 8997, 0.15), 0, 0, 0);

    const amf_bytes = try graph.buildTestAmf(allocator, "bench-m98-inkling2-q4", blobs.items);
    return .{ .cfg = cfg, .amf_bytes = amf_bytes };
}

fn runLoopCdGate(
    allocator: std.mem.Allocator,
    device: metal.Device,
    compute: *metal.Compute,
    pipes: ink2_gpu.Inkling2Hy4Pipelines,
    budget: budget_mod.Budget,
    quick: bool,
    swap_policy: vmstat.SwapPolicy,
    report: *M98Report,
) !void {
    var bundle = try graph.buildSynthInkling2LoopBundle(allocator);
    defer bundle.cfg.deinit(allocator);
    defer allocator.free(bundle.amf_bytes);

    var base_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer base_model.deinit(allocator);

    var cd_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer cd_model.deinit(allocator);

    const prompt = [_]u32{ 1, 2, 3 };
    const lcd_cfg: loop_cd.LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1,
        .exclude_thinking = true,
        .max_loops_override = 0,
        .adaptive_alpha = true,
    };

    // 1. `<think>` skip verification (`0` aux Coda steps, bit-identical to baseline).
    try cd_model.setLoopCdConfig(lcd_cfg);
    cd_model.seedLoopCdPromptBytes("<think>\n");
    const base_think_first = try base_model.prefillChunk(&prompt, 0, true);
    const cd_think_first = try cd_model.prefillChunk(&prompt, 0, true);
    const base_think_tok1 = try base_model.stepDecode(base_think_first, 3);
    const cd_think_tok1 = try cd_model.stepDecode(cd_think_first, 3);
    const skipped_steps = cd_model.loopCdSkippedThinkingSteps();
    const think_skip_ok = (base_think_first == cd_think_first) and (base_think_tok1 == cd_think_tok1) and
        (cd_model.loopCdActiveSteps() == 0) and (skipped_steps >= 1);

    // 2. Shadow isolation check: active LoopCD then disable -> max_state_err == 0.0.
    base_model.resetKvCache();
    cd_model.resetKvCache();
    try cd_model.setLoopCdConfig(lcd_cfg);
    cd_model.seedLoopCdPromptBytes("<think>done</think>");
    _ = try base_model.prefillChunk(&prompt, 0, false);
    _ = try cd_model.prefillChunk(&prompt, 0, false);
    _ = try base_model.stepDecode(4, 3);
    _ = try cd_model.stepDecode(4, 3);
    const active_steps = cd_model.loopCdActiveSteps();
    const gpu_cd_dispatches = cd_model.loopCdGpuContrastDispatches();
    const flushes = cd_model.m82.?.stats.mid_pass_flushes;

    try cd_model.setLoopCdConfig(.{ .enabled = false });
    const base_after = try base_model.stepDecode(5, 4);
    const cd_after = try cd_model.stepDecode(5, 4);
    var max_state_err: f32 = 0.0;
    for (0..bundle.cfg.vocab_size) |vi| {
        const a: f32 = @floatCast(base_model.logits_host[vi]);
        const b: f32 = @floatCast(cd_model.logits_host[vi]);
        max_state_err = @max(max_state_err, @abs(a - b));
    }
    const iso_ok = (base_after == cd_after) and (max_state_err == 0.0) and (active_steps >= 1) and (gpu_cd_dispatches >= active_steps) and (flushes == 0);

    // 2b. Verify M82Runtime/GraphModel G30 dispatch counters (short-suffix SRAM-MMA M=16 & Split-KV).
    var rt_short_suffix_dispatches: u64 = 0;
    var rt_split_kv_dispatches: u64 = 0;
    var rt_split_flushes: u64 = 0;
    {
        var q4_bundle = try buildSynthQ4LoopBundle(allocator);
        defer q4_bundle.cfg.deinit(allocator);
        defer allocator.free(q4_bundle.amf_bytes);

        var q4_model = try graph.GraphModel.loadFromBytes(allocator, q4_bundle.amf_bytes, q4_bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
        });
        defer q4_model.deinit(allocator);

        q4_model.resetM82Stats();
        const prompt16 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        _ = try q4_model.prefillChunk(&prompt16, 0, false);
        rt_short_suffix_dispatches = q4_model.shortSuffixMmaDispatches();

        var prompt48: [48]u32 = undefined;
        for (0..48) |pi| prompt48[pi] = @intCast((pi * 3 + 1) % q4_bundle.cfg.vocab_size);
        _ = try q4_model.prefillChunk(&prompt48, 16, false);
        q4_model.setGlobalSplitKvMinLen(64);
        q4_model.resetM82Stats();
        _ = try q4_model.stepDecode(7, 64);
        rt_split_kv_dispatches = q4_model.globalSplitKvDispatches();
        rt_split_flushes = q4_model.m82.?.stats.mid_pass_flushes;
    }

    // 3. Measure Core x 3 baseline vs `--max-loops 2 --loop-cd` speedup + steady-state zero-swap/zero-pageout.
    const measureSteps = struct {
        fn run(m: *graph.GraphModel, n_steps: usize) !struct {
            us_per_tok: f64,
            swapouts: u64,
            pageouts: u64,
            vm_before: vmstat.Snapshot,
            vm_after: vmstat.Snapshot,
        } {
            const p = [_]u32{ 1, 2, 3 };
            m.resetKvCache();
            var tok = try m.prefillChunk(&p, 0, true);
            var pos: u32 = p.len;
            for (0..4) |_| {
                const wp = objc_autoreleasePoolPush();
                defer objc_autoreleasePoolPop(wp);
                tok = try m.stepDecode(tok, pos);
                pos += 1;
            }
            var step_ns: [16]u64 = undefined;
            const capped_n = @min(n_steps, step_ns.len);
            const pool = objc_autoreleasePoolPush();
            defer objc_autoreleasePoolPop(pool);
            const vm_before = try vmstat.Snapshot.capture();
            for (0..capped_n) |si| {
                const sp = objc_autoreleasePoolPush();
                defer objc_autoreleasePoolPop(sp);
                const s0 = try vmstat.nowNs();
                tok = try m.stepDecode(tok, pos);
                const s1 = try vmstat.nowNs();
                step_ns[si] = s1 - s0;
                pos += 1;
            }
            const vm_after = try vmstat.Snapshot.capture();
            std.mem.sort(u64, step_ns[0..capped_n], {}, std.sort.asc(u64));
            const med_ns = step_ns[capped_n / 2];
            return .{
                .us_per_tok = @as(f64, @floatFromInt(med_ns)) / 1000.0,
                .swapouts = vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
                .pageouts = vmstat.Snapshot.pageoutDelta(vm_before, vm_after),
                .vm_before = vm_before,
                .vm_after = vm_after,
            };
        }
    }.run;

    const timing_steps: usize = if (quick) 6 else 12;
    try base_model.setLoopCdConfig(.{ .enabled = false, .max_loops_override = 0 });
    const core3_res = try measureSteps(&base_model, timing_steps);

    try cd_model.setLoopCdConfig(.{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1,
        .exclude_thinking = true,
        .max_loops_override = 2,
        .adaptive_alpha = true,
    });
    cd_model.seedLoopCdPromptBytes("answer:");
    const core2_res = try measureSteps(&cd_model, timing_steps);

    // 4. GPU encodeLoopCdContrastLogits vs CPU applyLoopCdContrastRow parity + steady-state encode malloc check.
    var gpu_contrast_err: f32 = 0.0;
    var best_encode_malloc_delta: i64 = std.math.maxInt(i64);
    {
        const m_rows: u32 = 4;
        const vocab_s: u32 = 1024;
        const eff_v: u32 = 1020;
        const n_el: usize = @as(usize, m_rows) * vocab_s;
        const total_arena = try page.alignUp(n_el * @sizeOf(f32) * 3 + 65536);
        var c_arena = try arena_mod.WiredArena.init(total_arena, budget);
        defer c_arena.deinit();

        const s_raw = try c_arena.allocAligned(n_el * @sizeOf(f32), 64);
        const w_raw = try c_arena.allocAligned(n_el * @sizeOf(f32), 64);
        const o_raw = try c_arena.allocAligned(n_el * @sizeOf(f32), 64);
        const s_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, s_raw));
        const w_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, w_raw));
        const o_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, o_raw));
        for (0..n_el) |i| {
            s_f32[i] = synthF32(i * 13 + 7, 0.25);
            w_f32[i] = synthF32(i * 29 + 11, 0.25);
        }
        s_f32[0 * vocab_s + 42] = 6.5;
        s_f32[2 * vocab_s + 17] = 7.25;
        const cpu_ref = try allocator.alloc(f32, n_el);
        defer allocator.free(cpu_ref);

        const active_mask: u32 = 0b0101;
        for (0..m_rows) |r| {
            const base = r * vocab_s;
            if ((active_mask & (@as(u32, 1) << @intCast(r))) != 0) {
                loop_cd.applyLoopCdContrastRow(
                    s_f32[base .. base + eff_v],
                    w_f32[base .. base + eff_v],
                    cpu_ref[base .. base + eff_v],
                    .{ .enabled = true, .max_alpha = 0.5, .beta = 0.1, .adaptive_alpha = true },
                    null,
                );
                @memset(cpu_ref[base + eff_v .. base + vocab_s], ink2_gpu.LOOPCD_MASK_VALUE_F32);
            } else {
                @memcpy(cpu_ref[base .. base + vocab_s], s_f32[base .. base + vocab_s]);
            }
        }

        const c_buf = try metal.Buffer.wrap(device, c_arena.bytes());
        defer c_buf.close();
        try compute.makeResident(&.{c_buf});
        defer {
            compute.removeResident(&.{c_buf}) catch |err| {
                std.debug.panic("removeResident failed in M9.8 LoopCD contrast gate: {}", .{err});
            };
        }
        var f = try compute.beginFrame(5000);
        errdefer f.abort();
        try pipes.encodeLoopCdContrastLogits(&f, .{
            .strong_logits = .{ .buffer = c_buf, .offset = c_arena.offsetOf(s_raw.ptr) },
            .weak_logits = .{ .buffer = c_buf, .offset = c_arena.offsetOf(w_raw.ptr) },
            .out_logits = .{ .buffer = c_buf, .offset = c_arena.offsetOf(o_raw.ptr) },
            .m = m_rows,
            .vocab_size = vocab_s,
            .eff_vocab = eff_v,
            .max_alpha = 0.5,
            .beta = 0.1,
            .row_active_mask = active_mask,
            .adaptive_alpha = true,
            .input_dtype = .f32,
        }, false);
        try compute.wait(try f.commit(), 5000);

        for (0..n_el) |i| {
            if (cpu_ref[i] <= -1.0e29) {
                if (o_f32[i] != ink2_gpu.LOOPCD_MASK_VALUE_F32) gpu_contrast_err = 1.0;
            } else {
                gpu_contrast_err = @max(gpu_contrast_err, @abs(cpu_ref[i] - o_f32[i]));
            }
        }

        // Steady-state hot-path encode allocation probe (between beginFrame and commit, matching M9.7).
        for (0..3) |_| {
            const enc_pool = objc_autoreleasePoolPush();
            var ef = try compute.beginFrame(5000);
            errdefer ef.abort();
            var em0: MallocStatistics = std.mem.zeroes(MallocStatistics);
            malloc_zone_statistics(null, &em0);
            try pipes.encodeLoopCdContrastLogits(&ef, .{
                .strong_logits = .{ .buffer = c_buf, .offset = c_arena.offsetOf(s_raw.ptr) },
                .weak_logits = .{ .buffer = c_buf, .offset = c_arena.offsetOf(w_raw.ptr) },
                .out_logits = .{ .buffer = c_buf, .offset = c_arena.offsetOf(o_raw.ptr) },
                .m = m_rows,
                .vocab_size = vocab_s,
                .eff_vocab = eff_v,
                .max_alpha = 0.5,
                .beta = 0.1,
                .row_active_mask = active_mask,
                .adaptive_alpha = true,
                .input_dtype = .f32,
            }, false);
            var em1: MallocStatistics = std.mem.zeroes(MallocStatistics);
            malloc_zone_statistics(null, &em1);
            try compute.wait(try ef.commit(), 5000);
            objc_autoreleasePoolPop(enc_pool);
            const edelta: i64 = @as(i64, @intCast(em1.blocks_in_use)) - @as(i64, @intCast(em0.blocks_in_use));
            if (edelta < best_encode_malloc_delta) best_encode_malloc_delta = edelta;
        }
    }

    // 5. 100% greedy token-ID parity between `decode --loop-cd` and `spec-decode -M dflare --loop-cd`.
    const h: u32 = bundle.cfg.hidden_size;
    const v: u32 = bundle.cfg.vocab_size;
    const tok_slices = try allocator.alloc(?[]const u8, v);
    defer allocator.free(tok_slices);
    for (0..v) |i| {
        tok_slices[i] = switch (i) {
            1 => "<think>",
            2 => "</think>",
            else => "w",
        };
    }
    const df_taps: u8 = @max(@as(u8, 1), bundle.cfg.m82_cfg.dflare_target_layer_count);
    const df_cfg: dflare_dfly.DFlareConfig = .{
        .variant = .inkling2_mini_3l,
        .num_layers = 1,
        .block_size = 4,
        .top_k_per_pos = 1,
        .max_tree_nodes = 8,
        .hidden_size = h,
        .num_attention_heads = 2,
        .num_key_value_heads = 2,
        .head_dim = h / 2,
        .intermediate_size = h,
        .vocab_size = v,
        .markov_rank = 8,
        .num_target_taps = df_taps,
    };
    var df_ws = try dflare_dfly.DFlareWorkspace.init(df_cfg, null);
    defer df_ws.deinit();

    const ones_h = try allocator.alloc(f32, h);
    defer allocator.free(ones_h);
    @memset(ones_h, 1.0);
    const zeros_hh = try allocator.alloc(f32, @as(usize, h) * h);
    defer allocator.free(zeros_hh);
    @memset(zeros_hh, 0.0);
    for (0..h) |d| zeros_hh[d * h + d] = 0.1;
    var layer_arr = [_]dflare_dfly.TransformerBlockWeights{.{
        .in_norm_weight = ones_h,
        .post_norm_weight = ones_h,
        .q_proj = zeros_hh,
        .k_proj = zeros_hh,
        .v_proj = zeros_hh,
        .o_proj = zeros_hh,
        .mlp_gate_proj = zeros_hh,
        .mlp_up_proj = zeros_hh,
        .mlp_down_proj = zeros_hh,
    }};
    const fc = try allocator.alloc(f32, @as(usize, h) * (@as(usize, df_taps) * h));
    defer allocator.free(fc);
    @memset(fc, 0.0);
    for (0..h) |d| fc[d * (@as(usize, df_taps) * h) + d] = 0.2;
    const mask_e = try allocator.alloc(f32, h);
    defer allocator.free(mask_e);
    @memset(mask_e, 0.05);
    const tok_e = try allocator.alloc(f32, @as(usize, v) * h);
    defer allocator.free(tok_e);
    @memset(tok_e, 0.0);
    for (0..v) |t| tok_e[t * h + (t % h)] = 0.5;
    const mw1 = try allocator.alloc(f32, 8 * (2 * @as(usize, h)));
    defer allocator.free(mw1);
    @memset(mw1, 0.02);
    const mrnn = try allocator.alloc(f32, 64);
    defer allocator.free(mrnn);
    @memset(mrnn, 0.01);
    const mw2 = try allocator.alloc(f32, @as(usize, h) * 8);
    defer allocator.free(mw2);
    @memset(mw2, 0.02);
    const lm_h = try allocator.alloc(f32, @as(usize, v) * h);
    defer allocator.free(lm_h);
    @memset(lm_h, 0.0);
    for (0..v) |t| lm_h[t * h + (t % h)] = 1.0;

    var df_proposer = try dflare_dfly.DFlareProposer.init(allocator, df_cfg, .{
        .target_fusion_proj = fc,
        .mask_embed = mask_e,
        .tok_embed = tok_e,
        .layers = &layer_arr,
        .markov_w1 = mw1,
        .markov_rnn_proj = mrnn,
        .markov_w2 = mw2,
        .lm_head = .{ .dense_f32 = lm_h },
    }, &df_ws);
    defer df_proposer.deinit();

    var spec_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer spec_model.deinit(allocator);

    const lcd_core2: loop_cd.LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1,
        .exclude_thinking = true,
        .max_loops_override = 2,
        .adaptive_alpha = true,
    };
    var eng = try engine_mod.SpecEngine.initWithDFlare(allocator, &spec_model, &df_proposer, .{
        .mode = .dflare,
        .max_tree_nodes = 8,
        .max_draft_depth = 4,
        .temperature = 0.0,
        .enable_pruning = false,
        .loop_cd = lcd_core2,
    });
    defer eng.deinit(allocator);
    eng.setConstraints(.{ .token_slices = tok_slices });

    base_model.resetKvCache();
    try base_model.setLoopCdConfig(lcd_core2);
    base_model.seedLoopCdPromptBytes("");
    for (prompt) |tid| {
        if (tok_slices[tid]) |tb| base_model.observeLoopCdBytes(tb);
    }
    const ref_first = try base_model.prefillChunk(&prompt, 0, true);
    if (tok_slices[ref_first]) |tb| base_model.observeLoopCdBytes(tb);
    const spec_first = try eng.prefill(&prompt, null);

    var matches: usize = if (ref_first == spec_first) 1 else 0;
    const total_verify: usize = 6;
    var ref_out: [5]u32 = undefined;
    var cur = ref_first;
    var pos: u32 = @intCast(prompt.len);
    for (0..5) |s| {
        cur = try base_model.stepDecode(cur, pos);
        ref_out[s] = cur;
        if (tok_slices[cur]) |tb| base_model.observeLoopCdBytes(tb);
        pos += 1;
    }
    var spec_out: [16]u32 = undefined;
    var got: usize = 0;
    while (got < 5) {
        var rbuf: [engine_mod.MAX_TREE_NODES]u32 = undefined;
        const rs = try eng.stepRound(null, &rbuf);
        if (rs.emitted_count == 0) break;
        const take = @min(rs.emitted_count, 5 - got);
        @memcpy(spec_out[got .. got + take], rbuf[0..take]);
        got += take;
    }
    for (0..@min(got, 5)) |i| {
        if (ref_out[i] == spec_out[i]) matches += 1;
    }
    const match_rate = @as(f64, @floatFromInt(matches)) / @as(f64, @floatFromInt(total_verify));

    const mtl_debug = (std.c.getenv("MTL_DEBUG_LAYER") != null or std.c.getenv("MTL_SHADER_VALIDATION") != null);
    report.loop_cd_mid_pass_flushes = flushes;
    report.loop_cd_max_state_err = max_state_err;
    report.loop_cd_skipped_thinking_steps = skipped_steps;
    report.loop_cd_active_steps = active_steps;
    report.loop_cd_core3_us = core3_res.us_per_tok;
    report.loop_cd_core2_us = core2_res.us_per_tok;
    report.loop_cd_core2_speedup = if (core2_res.us_per_tok > 0.0) core3_res.us_per_tok / core2_res.us_per_tok else 0.0;
    report.loop_cd_gpu_contrast_max_err = gpu_contrast_err;
    report.loop_cd_dflare_match_rate = match_rate;
    report.loop_cd_ok = think_skip_ok and iso_ok and (gpu_contrast_err <= 1e-4) and (match_rate == 1.0) and (eng.stats.dflare_rounds >= 1);

    report.runtime_short_suffix_dispatches = rt_short_suffix_dispatches;
    report.runtime_split_kv_dispatches = rt_split_kv_dispatches;
    report.runtime_loop_cd_gpu_dispatches = gpu_cd_dispatches;
    report.runtime_counters_ok = (rt_short_suffix_dispatches > 0) and (rt_split_kv_dispatches > 0) and (gpu_cd_dispatches > 0) and (rt_split_flushes == 0);

    report.malloc_blocks_delta = best_encode_malloc_delta;
    report.swapouts_delta = core2_res.swapouts;
    report.pageouts_delta = core2_res.pageouts;
    const swap_ok = switch (swap_policy) {
        .host_strict => (core2_res.swapouts == 0) and (core2_res.pageouts == 0 or mtl_debug),
        .process_tiered => vmstat.swapGatePassed(core2_res.vm_before, core2_res.vm_after, .process_tiered),
    };
    report.swap_gate_passed = swap_ok;
    report.mem_ok = swap_ok and (best_encode_malloc_delta <= 0 or mtl_debug);
}

// ---------------------------------------------------------------------------
// Gate 4: C30 Batch Rollback + DFlare stepBatchSlots + HTTP LoopCD
// ---------------------------------------------------------------------------

fn loopbackHttpPostJson(
    port: u16,
    path: []const u8,
    json_body: []const u8,
    req_buf: []u8,
    resp_buf: []u8,
) ![]const u8 {
    const req = try std.fmt.bufPrint(
        req_buf,
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ path, json_body.len, json_body },
    );
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    defer _ = std.c.close(fd);
    var one: c_int = 1;
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.NOSIGPIPE, &one, @sizeOf(c_int));

    var addr = std.c.sockaddr.in{
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) {
        return error.ConnectFailed;
    }
    var sent: usize = 0;
    while (sent < req.len) {
        const n = std.c.send(fd, req.ptr + sent, req.len - sent, 0);
        if (n > 0) {
            sent += @intCast(n);
        } else if (n < 0 and std.c.errno(n) == .INTR) {
            continue;
        } else {
            return error.SendFailed;
        }
    }
    var total: usize = 0;
    while (total < resp_buf.len) {
        const n = std.c.recv(fd, resp_buf.ptr + total, resp_buf.len - total, 0);
        if (n > 0) {
            total += @intCast(n);
            if (std.mem.indexOf(u8, resp_buf[0..total], "\r\n\r\n")) |sep| {
                const hdr_end = sep + 4;
                var lines = std.mem.splitSequence(u8, resp_buf[0..sep], "\r\n");
                _ = lines.next();
                while (lines.next()) |line| {
                    const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
                    const nm = std.mem.trim(u8, line[0..colon], " \t");
                    if (std.ascii.eqlIgnoreCase(nm, "Content-Length")) {
                        const cl = std.fmt.parseInt(usize, std.mem.trim(u8, line[colon + 1 ..], " \t"), 10) catch return error.RecvFailed;
                        if (total >= hdr_end + cl) return resp_buf[0 .. hdr_end + cl];
                    }
                }
            }
        } else if (n == 0) {
            return resp_buf[0..total];
        } else if (std.c.errno(n) == .INTR) {
            continue;
        } else {
            return error.RecvFailed;
        }
    }
    return error.BufferTooSmall;
}

fn runC30BatchAndHttpGate(allocator: std.mem.Allocator, report: *M98Report) !void {
    // 1. M82Runtime.rollbackBatchSlots with [1, 4, 2, 7] over width B = 8.
    {
        var rt: m82_runtime.M82Runtime = .{
            .family = .inkling2_loop,
            .pipes = undefined,
            .arena = undefined,
            .buf = undefined,
            .max_seq_len = 2048,
            .max_tree_nodes = 16,
            .effective_steps = 48,
        };
        try rt.configureBatchSlot(0, 10, 1024);
        try rt.configureBatchSlot(1, 20, 1024);
        try rt.configureBatchSlot(2, 30, 1024);
        try rt.configureBatchSlot(3, 1018, 1024);

        rt.batchSlotStateMut(0).?.think_tracker.seedFromPromptBytes("<think>a");
        rt.batchSlotStateMut(1).?.think_tracker.seedFromPromptBytes("ans");
        rt.batchSlotStateMut(2).?.think_tracker.seedFromPromptBytes("<think>b");
        rt.batchSlotStateMut(3).?.think_tracker.seedFromPromptBytes("ok");

        const sids = [_]u32{ 0, 1, 2, 3 };
        const widths = [_]u32{ 8, 8, 8, 8 };
        try rt.beginSpeculativeBatchSlots(&sids, &widths);

        for (sids) |sid| {
            const st = rt.batchSlotStateMut(sid).?;
            for (0..8) |step| {
                const tok_bytes: []const u8 = if (sid == 0 and step == 3)
                    "</think>"
                else if (sid == 1 and step == 2)
                    "<think>"
                else if (sid == 2 and step == 5)
                    "</think>"
                else
                    "x";
                st.think_tracker.observeBytes(tok_bytes);
            }
            st.seq_len += 8;
            st.swa_logical_cursor += 8;
            st.sconv_pos += 8;
        }

        const acc = [_]u32{ 1, 4, 2, 7 };
        const sum = try rt.rollbackBatchSlots(&acc);
        report.c30_m82_rollback_ok = (sum.slots_processed == 4) and
            (sum.total_accepted == 14) and
            (sum.total_rolled_back == 18) and
            (rt.batchSlotState(0).?.seq_len == 11) and rt.batchSlotState(0).?.think_tracker.inThinking() and
            (rt.batchSlotState(1).?.seq_len == 24) and rt.batchSlotState(1).?.think_tracker.inThinking() and
            (rt.batchSlotState(2).?.seq_len == 32) and rt.batchSlotState(2).?.think_tracker.inThinking() and
            (rt.batchSlotState(3).?.seq_len == 1025) and !rt.batchSlotState(3).?.think_tracker.inThinking();
    }

    // 2. GraphBatchRuntime.rollbackBatchSlots with [1, 4, 2, 7] over width B = 8.
    {
        var bundle = try graph.buildSynthLoopDenseBundle(allocator, .{ .mode = .native_recurrent, .max_loops = 3 });
        defer bundle.deinit(allocator);
        var model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 8,
        });
        defer model.deinit(allocator);
        var rt = try graph.GraphBatchRuntime.init(allocator, &model, .{ .max_slots = 4 });
        defer rt.deinit(allocator);

        for (0..4) |sid| {
            rt.slots[sid].in_use = true;
            rt.slots[sid].seq_len = @intCast(10 + sid * 4);
            rt.slots[sid].swa_logical_cursor = rt.slots[sid].seq_len;
            rt.slots[sid].sconv_pos = rt.slots[sid].seq_len;
        }
        rt.slotThinkTrackerMut(0).?.seedFromPromptBytes("<think>p");
        rt.slotThinkTrackerMut(1).?.seedFromPromptBytes("final");
        rt.slotThinkTrackerMut(2).?.seedFromPromptBytes("<think>q");
        rt.slotThinkTrackerMut(3).?.seedFromPromptBytes("ok");

        const sids = [_]u32{ 0, 1, 2, 3 };
        const widths = [_]u32{ 8, 8, 8, 8 };
        try rt.beginSpeculativeBatchSlots(&sids, &widths);
        for (sids) |sid| {
            const tr = rt.slotThinkTrackerMut(sid).?;
            for (0..8) |step| {
                const tb: []const u8 = if (sid == 0 and step == 2)
                    "</think>"
                else if (sid == 1 and step == 2)
                    "<think>"
                else
                    "k";
                tr.observeBytes(tb);
            }
            rt.slots[sid].seq_len += 8;
            rt.slots[sid].swa_logical_cursor += 8;
            rt.slots[sid].sconv_pos += 8;
        }
        const acc = [_]u32{ 1, 4, 2, 7 };
        const sum = try rt.rollbackBatchSlots(&acc);
        const info0 = rt.slotRollbackInfo(0).?;
        const info1 = rt.slotRollbackInfo(1).?;
        const info2 = rt.slotRollbackInfo(2).?;
        const info3 = rt.slotRollbackInfo(3).?;
        report.c30_graph_rollback_ok = (sum.slots_rolled_back == 4) and
            (sum.total_accepted == 14) and
            (sum.total_rejected == 18) and
            (info0.seq_len == 11 and info0.in_thinking) and
            (info1.seq_len == 18 and info1.in_thinking) and
            (info2.seq_len == 20 and info2.in_thinking) and
            (info3.seq_len == 29 and !info3.in_thinking);
    }

    // 3. DFlareProposer.stepBatchSlots (`Xoshiro256` + `C22` bitmask).
    {
        const h: u32 = 8;
        const v: u32 = 16;
        const mr: u32 = 8;
        const taps: u8 = 2;
        const cfg: dflare_dfly.DFlareConfig = .{
            .variant = .inkling2_mini_3l,
            .num_layers = 1,
            .block_size = 4,
            .top_k_per_pos = 1,
            .max_tree_nodes = 16,
            .hidden_size = h,
            .num_attention_heads = 2,
            .num_key_value_heads = 2,
            .head_dim = 4,
            .intermediate_size = 8,
            .vocab_size = v,
            .markov_rank = mr,
            .num_target_taps = taps,
        };
        const need_bytes = try dflare_dfly.DFlareWorkspace.requiredBytes(cfg);
        var ws = try dflare_dfly.DFlareWorkspace.init(cfg, .{ .limit_bytes = need_bytes * 2, .binding_limit = .configured_cap, .raw_limit_bytes = need_bytes * 2 });
        defer ws.deinit();

        const z_hh = try allocator.alloc(f32, h * h);
        defer allocator.free(z_hh);
        @memset(z_hh, 0.0);
        const o_h = try allocator.alloc(f32, h);
        defer allocator.free(o_h);
        @memset(o_h, 1.0);
        var lyr = [_]dflare_dfly.TransformerBlockWeights{.{
            .in_norm_weight = o_h,
            .post_norm_weight = o_h,
            .q_proj = z_hh,
            .k_proj = z_hh,
            .v_proj = z_hh,
            .o_proj = z_hh,
            .mlp_gate_proj = z_hh,
            .mlp_up_proj = z_hh,
            .mlp_down_proj = z_hh,
        }};
        const fc = try allocator.alloc(f32, h * (taps * h));
        defer allocator.free(fc);
        @memset(fc, 0.0);
        for (0..h) |d| fc[d * (taps * h) + d] = 1.0;
        var mask_e: [h]f32 = @splat(0.1);
        var tok_e: [v * h]f32 = @splat(0.0);
        for (0..v) |t| tok_e[t * h + (t % h)] = 1.0;
        const mw1 = try allocator.alloc(f32, mr * (2 * h));
        defer allocator.free(mw1);
        @memset(mw1, 0.0);
        for (0..mr) |d| mw1[d * (2 * h) + h + d] = 1.0;
        const mrnn = try allocator.alloc(f32, mr * mr);
        defer allocator.free(mrnn);
        @memset(mrnn, 0.0);
        for (0..mr) |d| mrnn[d * mr + d] = 0.05;
        const mw2 = try allocator.alloc(f32, h * mr);
        defer allocator.free(mw2);
        @memset(mw2, 0.0);
        for (0..8) |d| mw2[((d + 1) % 8) * mr + d] = 4.0;
        var lm_h: [v * h]f32 = @splat(0.0);
        for (0..v) |t| lm_h[t * h + (t % h)] = 5.0;

        var proposer = try dflare_dfly.DFlareProposer.init(allocator, cfg, .{
            .target_fusion_proj = fc,
            .mask_embed = &mask_e,
            .tok_embed = &tok_e,
            .layers = &lyr,
            .markov_w1 = mw1,
            .markov_rnn_proj = mrnn,
            .markov_w2 = mw2,
            .lm_head = .{ .dense_f32 = &lm_h },
        }, &ws);
        defer proposer.deinit();
        const tap_vec: [h]f32 = @splat(0.05);
        const taps_sl = [_][]const f32{ &tap_vec, &tap_vec };
        const mask_upper = [_]u32{0b1111_1111_0000_0000};
        var rng_a = std.Random.Xoshiro256.init(0x98_1234);
        var rng_b = std.Random.Xoshiro256.init(0x98_1234);
        const reqs = [_]dflare_dfly.BatchSlotDraftRequest{
            .{ .slot_id = 0, .root_token = 0, .target_hiddens = &taps_sl, .draft_len = 4, .temperature = 0.0, .allowed_bitmask = &mask_upper },
            .{ .slot_id = 1, .root_token = 0, .target_hiddens = &taps_sl, .draft_len = 4, .temperature = 0.8, .rng = &rng_a },
            .{ .slot_id = 2, .root_token = 0, .target_hiddens = &taps_sl, .draft_len = 4, .temperature = 0.8, .rng = &rng_b },
            .{ .slot_id = 3, .root_token = 1, .target_hiddens = &taps_sl, .draft_len = 4, .temperature = 0.0 },
        };
        var results: [4]dflare_dfly.BatchSlotDraftResult = undefined;
        const cnt = try proposer.stepBatchSlots(&reqs, &results);
        var mask_ok = (cnt == 4 and results[0].draft_count == 4);
        for (0..results[0].draft_count) |di| {
            if (results[0].draft_tokens[di] < 8 or results[0].draft_tokens[di] >= 16) mask_ok = false;
        }
        const rng_ok = std.mem.eql(u32, results[1].draft_tokens[0..results[1].draft_count], results[2].draft_tokens[0..results[2].draft_count]);
        report.c30_dflare_batch_slots_ok = mask_ok and rng_ok;
    }

    // 4. Loopback `http_sse` `loop_cd` JSON request test.
    {
        const Capture = struct {
            last: http_sse.LoopCdRequestParams = .{},
            calls: u32 = 0,
            fn generate(ctx: *anyopaque, job: *const http_sse.InferenceJob, stream: *http_sse.TokenStream) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.last = job.loop_cd;
                self.calls += 1;
                _ = stream.setPromptTokens(2);
                _ = stream.emitTokenBytes("ok");
                stream.finish(.stop, 1);
            }
        };
        var cap: Capture = .{};
        const srv = try http_sse.Server.init(allocator, .{
            .port = 0,
            .max_conns = 8,
            .max_active_requests = 4,
            .apply_qos = false,
        });
        defer srv.deinit(allocator);
        try srv.start(.{ .ctx = &cap, .generateFn = Capture.generate });
        defer srv.stop();

        var req_buf: [2048]u8 = undefined;
        var resp_buf: [8192]u8 = undefined;
        const resp = try loopbackHttpPostJson(
            srv.boundPort(),
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"loop_cd\":{\"enabled\":true,\"max_alpha\":0.75,\"beta\":0.15,\"exclude_thinking\":true,\"max_loops\":2},\"stream\":false}",
            &req_buf,
            &resp_buf,
        );
        report.c30_http_loop_cd_ok = std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n") and
            (cap.calls == 1) and
            cap.last.enabled and
            (@abs(cap.last.max_alpha - 0.75) < 1e-6) and
            (@abs(cap.last.beta - 0.15) < 1e-6) and
            cap.last.exclude_thinking and
            (cap.last.max_loops == 2);
    }

    report.c30_ok = report.c30_m82_rollback_ok and
        report.c30_graph_rollback_ok and
        report.c30_dflare_batch_slots_ok and
        report.c30_http_loop_cd_ok;
}

// ---------------------------------------------------------------------------
// Gate 5: Opportunistic Staged `inkling-2-mini-gsq-rco-v2.amf` Gate
// ---------------------------------------------------------------------------

fn fileExistsPosix(path_z: [:0]const u8) bool {
    return std.c.access(path_z.ptr, std.c.F_OK) == 0;
}

fn runStagedInkling2Gate(allocator: std.mem.Allocator, cfg: M98Config, report: *M98Report) void {
    const models_dir = paths.resolveModelsDir(cfg.models_dir) orelse {
        report.staged_present = false;
        report.staged_ok = true;
        return;
    };

    const candidates = [_][]const u8{
        "inkling-2-mini-gsq-rco-v2.amf",
        "inkling-2-mini-gsq-rco-v2/model.amf",
    };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var found_z: ?[:0]const u8 = null;
    for (candidates) |sub| {
        const cand = paths.joinPathZ(&path_buf, models_dir, sub) catch continue;
        if (fileExistsPosix(cand)) {
            found_z = cand;
            break;
        }
    }
    const amf_path_z = found_z orelse {
        report.staged_present = false;
        report.staged_ok = true;
        return;
    };

    report.staged_present = true;
    const svm0 = vmstat.Snapshot.capture() catch {
        report.staged_ok = false;
        return;
    };
    var af = amf.AmfFile.open(allocator, amf_path_z) catch {
        report.staged_ok = false;
        return;
    };
    defer af.close(allocator);

    if ((af.parsed.header.flags & ~amf.KNOWN_HEADER_FLAGS) != 0) {
        report.staged_ok = false;
        return;
    }
    for (af.parsed.entries) |entry| {
        if ((entry.blob_offset % page.APPLE_PAGE_SIZE) != 0 or (entry.blob_bytes % page.APPLE_PAGE_SIZE) != 0) {
            report.staged_ok = false;
            return;
        }
    }
    const svm1 = vmstat.Snapshot.capture() catch {
        report.staged_ok = false;
        return;
    };
    report.staged_tensors_checked = @intCast(af.parsed.entries.len);
    report.staged_ok = (af.parsed.entries.len > 0) and vmstat.swapGatePassed(svm0, svm1, .host_strict);
}

pub fn runM98WithConfig(allocator: std.mem.Allocator, cfg: M98Config) !M98Report {
    var report: M98Report = .{};

    const device = try metal.Device.open();
    defer device.close();
    var compute = try metal.Compute.initWithFrames(device, 2);
    defer compute.close();
    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const ink_pipes = try ink2_gpu.Inkling2Hy4Pipelines.init(device, library);
    defer ink_pipes.close();

    const facts = try sysinfo.Facts.read();
    const dev_info = try device.info();
    const budget = budget_mod.Budget.fromHost(facts, dev_info, .{});

    try runShortSuffixMmaGate(allocator, device, &compute, library, budget, cfg.quick, &report);
    try runGlobalSplitKvGate(allocator, device, &compute, ink_pipes, budget, cfg.quick, &report);
    try runLoopCdGate(allocator, device, &compute, ink_pipes, budget, cfg.quick, cfg.swap_policy, &report);
    try runC30BatchAndHttpGate(allocator, &report);
    runStagedInkling2Gate(allocator, cfg, &report);

    report.all_passed = report.short_suffix_ok and
        report.split_kv_ok and
        report.loop_cd_ok and
        report.c30_ok and
        report.runtime_counters_ok and
        report.staged_ok and
        report.mem_ok;
    return report;
}

test "M9.8 benchmark suite smoke" {
    const rep = try runM98WithConfig(std.testing.allocator, .{ .quick = true });
    try std.testing.expect(rep.short_suffix_ok);
    try std.testing.expect(rep.short_suffix_min_cos_sim >= 0.99995);
    try std.testing.expect(rep.short_suffix_iq3_min_cos_sim >= 0.99995);
    try std.testing.expect(rep.split_kv_ok);
    try std.testing.expectEqual(@as(u32, 32768), rep.split_kv_len);
    try std.testing.expect(rep.split_kv_cos_sim >= 0.9999);
    try std.testing.expect(rep.split_kv_mean_kl <= 3e-3);
    try std.testing.expect(rep.split_kv_m1_m8_max_abs_diff <= 1e-6);
    try std.testing.expect(rep.loop_cd_ok);
    try std.testing.expectEqual(@as(u64, 0), rep.loop_cd_mid_pass_flushes);
    try std.testing.expectEqual(@as(f32, 0.0), rep.loop_cd_max_state_err);
    try std.testing.expect(rep.loop_cd_skipped_thinking_steps >= 1);
    try std.testing.expect(rep.loop_cd_active_steps >= 1);
    try std.testing.expectEqual(@as(f64, 1.0), rep.loop_cd_dflare_match_rate);
    try std.testing.expect(rep.c30_ok);
    try std.testing.expect(rep.runtime_short_suffix_dispatches > 0);
    try std.testing.expect(rep.runtime_split_kv_dispatches > 0);
    try std.testing.expect(rep.runtime_loop_cd_gpu_dispatches > 0);
    try std.testing.expect(rep.runtime_counters_ok);
    try std.testing.expect(rep.staged_ok);
    try std.testing.expect(rep.swap_gate_passed);
    try std.testing.expect(rep.mem_ok);
    try std.testing.expect(rep.all_passed);
}
