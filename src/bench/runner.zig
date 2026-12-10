//! C9 kernel bandwidth calibration and Spike S2 Metal 4 steady-state hot-path
//! benchmark harness (ADR-0011, ADR-0012, docs/status.md C9).

const std = @import("std");
const quant = @import("../quant/spec.zig");
const amf = @import("../format/amf.zig");
const vmstat = @import("../platform/vmstat.zig");
const paths = @import("../platform/paths.zig");
const sysinfo = @import("../platform/sysinfo.zig");
const chip_profile_mod = @import("../platform/chip_profile.zig");
const metal = @import("../bridge/metal.zig");
const page = @import("../mem/page.zig");
const arena_mod = @import("../mem/arena.zig");
const budget_mod = @import("../mem/budget.zig");
const dequant = @import("../gpu/dequant.zig");
const attention = @import("../gpu/attention.zig");
const moe = @import("../gpu/moe.zig");
const qwen3 = @import("../model/qwen3.zig");
const sam_mod = @import("../spec/sam.zig");
const tree_mod = @import("../spec/tree.zig");
const draft_mod = @import("../spec/draft.zig");
const engine_mod = @import("../spec/engine.zig");
const aio = @import("../storage/aio.zig");
const wavefront = @import("../ane/wavefront.zig");
const predictor_mod = @import("../ane/predictor.zig");
const sme = @import("../cpu/sme.zig");
const qos = @import("../platform/qos.zig");
const ngram_nvme = @import("../spec/ngram_nvme.zig");
const server_mod = @import("../server/http_sse.zig");
const hybrid = @import("../gpu/hybrid.zig");
const vision = @import("../gpu/vision.zig");
const batch_sched = @import("../runtime/batch_scheduler.zig");
const rng_mod = @import("../runtime/rng.zig");
const ple = @import("../storage/ple.zig");
const graph = @import("../model/graph.zig");
const graph_predictor_mod = @import("../model/graph/predictor.zig");
const xlp_mod = @import("../model/graph/xlp.zig");
const tokenizer = @import("../model/tokenizer.zig");
const prefix_cache = @import("../mem/prefix_cache.zig");
const serial_disk_cache = @import("../runtime/serial_disk_cache.zig");
const serial_disk_envelope = @import("../mem/serial_disk_envelope.zig");
const dspark = @import("../spec/dspark.zig");
const transport = @import("../cluster/transport.zig");
const expert_parallel = @import("../cluster/expert_parallel.zig");
const lora = @import("../model/lora.zig");
const embed_rerank = @import("../model/embed_rerank.zig");
const grammar = @import("../spec/grammar.zig");
const sampling = @import("../spec/sampling.zig");
const telemetry = @import("../platform/telemetry.zig");
const theme_mod = @import("../monitor/theme.zig");
const tui = @import("../monitor/tui.zig");
const chat_repl = @import("../cli/chat_repl.zig");
const sampler_mod = @import("../gpu/sampler.zig");
const quant_formats = @import("../gpu/quant_formats.zig");
pub const m81 = @import("m81.zig");
pub const m82 = @import("m82.zig");
pub const m825 = @import("m825.zig");

pub const KlStepMetrics = m81.KlStepMetrics;
pub const computeLogitsKlAndTop1F32 = m81.computeLogitsKlAndTop1F32;
pub const computeLogitsKlAndTop1F16 = m81.computeLogitsKlAndTop1F16;
pub const QualityGatePairResult = m81.QualityGatePairResult;
pub const QualityGateConfig = m81.QualityGateConfig;
pub const QualityGateReport = m81.QualityGateReport;
pub const runFileQualityGate = m81.runFileQualityGate;
pub const runQualityGate = m81.runQualityGate;
pub const M81Config = m81.M81Config;
pub const M81Report = m81.M81Report;
pub const runM81WithConfig = m81.runM81WithConfig;
pub const runM81 = m81.runM81;
pub const M82Config = m82.M82Config;
pub const M82Report = m82.M82Report;
pub const runM82WithConfig = m82.runM82WithConfig;
pub const runM82 = m82.runM82;
pub const M825Config = m825.M825Config;
pub const M825Report = m825.M825Report;
pub const runM825WithConfig = m825.runM825WithConfig;

/// Apple M4 unified memory bus peak bandwidth in decimal GB/s
/// (docs/architecture/hardware.md).
pub const M4_BUS_BANDWIDTH_GBS: f64 = 120.0;

/// Empirical Apple M4 GPU STREAM memory bandwidth ceiling in decimal GB/s
/// (`~100 GB/s` vs `120 GB/s` nominal, `docs/architecture/hardware.md`, `ADR-0033`).
pub const M4_EMPIRICAL_STREAM_GBS: f64 = 100.0;

fn busPctForDenominator(effective_gbs: f64, denom_gbs: f64, fallback_gbs: f64) f64 {
    const bus = if (std.math.isFinite(denom_gbs) and denom_gbs > 0.0)
        denom_gbs
    else
        fallback_gbs;
    return (effective_gbs / bus) * 100.0;
}

/// Maximum uniform-bearing dispatches per Metal 4 frame (`AMI_UNIFORM_SLOTS_PER_FRAME`).
const MAX_DISPATCHES_PER_FRAME: u32 = 256;

const Q4 = quant.QuantOps(.{ .bits = .q4, .group_size = 64 });
const Q3 = quant.QuantOps(.{ .bits = .q3, .group_size = 64 });
const Q2 = quant.QuantOps(.{ .bits = .q2, .group_size = 64 });

pub const KernelKind = enum {
    gemv_q4,
    gemv_q3,
    gemv_q2,
    gemv_batch_q4,
    gemv_batch_q3,
    gemv_batch_q2,
    gemm_q4,
    gemm_q3,
    gemm_q2,

    pub fn bits(self: KernelKind) quant.QuantBits {
        return switch (self) {
            .gemv_q4, .gemv_batch_q4, .gemm_q4 => .q4,
            .gemv_q3, .gemv_batch_q3, .gemm_q3 => .q3,
            .gemv_q2, .gemv_batch_q2, .gemm_q2 => .q2,
        };
    }

    pub fn isGemv(self: KernelKind) bool {
        return switch (self) {
            .gemv_q4, .gemv_q3, .gemv_q2 => true,
            .gemv_batch_q4, .gemv_batch_q3, .gemv_batch_q2, .gemm_q4, .gemm_q3, .gemm_q2 => false,
        };
    }

    pub fn isGemvBatch(self: KernelKind) bool {
        return switch (self) {
            .gemv_batch_q4, .gemv_batch_q3, .gemv_batch_q2 => true,
            else => false,
        };
    }

    pub fn label(self: KernelKind) []const u8 {
        return switch (self) {
            .gemv_q4 => "gemv_q4",
            .gemv_q3 => "gemv_q3",
            .gemv_q2 => "gemv_q2",
            .gemv_batch_q4 => "gemv_batch_q4",
            .gemv_batch_q3 => "gemv_batch_q3",
            .gemv_batch_q2 => "gemv_batch_q2",
            .gemm_q4 => "gemm_q4",
            .gemm_q3 => "gemm_q3",
            .gemm_q2 => "gemm_q2",
        };
    }
};

pub const Case = struct {
    kind: KernelKind,
    m: u32,
    n: u32,
    k: u32,
};

pub const DEFAULT_CASES = [_]Case{
    // M=1 decode GEMV calibration (q4)
    .{ .kind = .gemv_q4, .m = 1, .n = 2048, .k = 2048 },
    .{ .kind = .gemv_q4, .m = 1, .n = 6144, .k = 2048 },
    .{ .kind = .gemv_q4, .m = 1, .n = 2048, .k = 768 },
    .{ .kind = .gemv_q4, .m = 1, .n = 4096, .k = 4096 },
    // M=1 decode GEMV calibration (q3)
    .{ .kind = .gemv_q3, .m = 1, .n = 2048, .k = 2048 },
    .{ .kind = .gemv_q3, .m = 1, .n = 6144, .k = 2048 },
    .{ .kind = .gemv_q3, .m = 1, .n = 2048, .k = 768 },
    .{ .kind = .gemv_q3, .m = 1, .n = 4096, .k = 4096 },
    // M=16 and M=64 speculative/prefill GEMM calibration (q4)
    .{ .kind = .gemm_q4, .m = 16, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_q4, .m = 16, .n = 4096, .k = 4096 },
    .{ .kind = .gemm_q4, .m = 64, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_q4, .m = 64, .n = 4096, .k = 4096 },
    // M=16 and M=64 speculative/prefill GEMM calibration (q3)
    .{ .kind = .gemm_q3, .m = 16, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_q3, .m = 16, .n = 4096, .k = 4096 },
    .{ .kind = .gemm_q3, .m = 64, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_q3, .m = 64, .n = 4096, .k = 4096 },
    // M=2,4,8,12,16 speculative tree-verify batched GEMV calibration (M9.20.2 C1, q4)
    .{ .kind = .gemv_batch_q4, .m = 2, .n = 4096, .k = 4096 },
    .{ .kind = .gemv_batch_q4, .m = 4, .n = 4096, .k = 4096 },
    .{ .kind = .gemv_batch_q4, .m = 8, .n = 4096, .k = 4096 },
    .{ .kind = .gemv_batch_q4, .m = 12, .n = 4096, .k = 4096 },
    .{ .kind = .gemv_batch_q4, .m = 16, .n = 4096, .k = 4096 },
    // M=2,4,8,12,16 speculative tree-verify batched GEMV calibration (M9.20.2 C1+C3, q3)
    .{ .kind = .gemv_batch_q3, .m = 2, .n = 4096, .k = 4096 },
    .{ .kind = .gemv_batch_q3, .m = 4, .n = 4096, .k = 4096 },
    .{ .kind = .gemv_batch_q3, .m = 8, .n = 4096, .k = 4096 },
    .{ .kind = .gemv_batch_q3, .m = 12, .n = 4096, .k = 4096 },
    .{ .kind = .gemv_batch_q3, .m = 16, .n = 4096, .k = 4096 },
};

pub const Config = struct {
    cases: []const Case = &DEFAULT_CASES,
    /// Minimum weight working-set size in bytes so repeated dispatches stream
    /// past L2/SLC from unified DRAM. Set to 0 in small unit tests.
    min_working_set_bytes: usize = 64 * 1024 * 1024,
    /// Extra GPU spin-up batches before C9 case 0 so M4 DVFS reaches peak
    /// frequency before the first timed measurement.
    dvfs_warmup_batches: u32 = 16,
    warmup_batches: u32 = 4,
    gemv_timed_batches: u32 = 8,
    gemv_dispatches_per_batch: u32 = 32,
    gemm_timed_batches: u32 = 4,
    gemm_dispatches_per_batch: u32 = 16,
    /// Warms Metal 4's internal driver pool (~2000 entries, ~128 KiB) before
    /// measuring steady-state hot-path allocations in Spike S2.
    s2_warmup_rounds: u32 = 2048,
    s2_rounds: u32 = 1000,
    s2_dispatches_per_round: u32 = 32,
    timeout_ms: u64 = 30_000,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const CaseResult = struct {
    case: Case,
    bytes_per_dispatch: u64,
    dispatches: u64,
    weight_slots: usize,
    elapsed_ns: u64,
    spec_bus_gbs: f64 = M4_BUS_BANDWIDTH_GBS,
    empirical_stream_gbs: f64 = M4_EMPIRICAL_STREAM_GBS,

    pub fn latencyUs(self: CaseResult) f64 {
        if (self.dispatches == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.elapsed_ns)) / @as(f64, @floatFromInt(self.dispatches))) / 1000.0;
    }

    /// Effective memory bandwidth `beta` in decimal GB/s (`bytes_moved / elapsed_ns`).
    pub fn effectiveBandwidthGbs(self: CaseResult) f64 {
        if (self.elapsed_ns == 0) return 0.0;
        const total_bytes = @as(f64, @floatFromInt(self.bytes_per_dispatch)) * @as(f64, @floatFromInt(self.dispatches));
        return total_bytes / @as(f64, @floatFromInt(self.elapsed_ns));
    }

    pub fn busUtilizationPct(self: CaseResult) f64 {
        return busPctForDenominator(self.effectiveBandwidthGbs(), self.spec_bus_gbs, M4_BUS_BANDWIDTH_GBS);
    }

    pub fn empiricalBusUtilPct(self: CaseResult) f64 {
        return busPctForDenominator(self.effectiveBandwidthGbs(), self.empirical_stream_gbs, M4_EMPIRICAL_STREAM_GBS);
    }
};

pub const S2Result = struct {
    rounds: u32,
    dispatches_per_round: u32,
    encode_ns: u64,
    total_ns: u64,
    before: vmstat.Snapshot,
    after: vmstat.Snapshot,
    heap_delta: vmstat.HeapDelta,

    pub fn cpuEncodeUsPerRound(self: S2Result) f64 {
        if (self.rounds == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.encode_ns)) / @as(f64, @floatFromInt(self.rounds))) / 1000.0;
    }

    pub fn cpuEncodeNsPerDispatch(self: S2Result) f64 {
        const total_dispatches: u64 = @as(u64, self.rounds) * self.dispatches_per_round;
        if (total_dispatches == 0) return 0.0;
        return @as(f64, @floatFromInt(self.encode_ns)) / @as(f64, @floatFromInt(total_dispatches));
    }

    pub fn fullRoundUs(self: S2Result) f64 {
        if (self.rounds == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.total_ns)) / @as(f64, @floatFromInt(self.rounds))) / 1000.0;
    }
};

pub const Report = struct {
    gpu_name: [64]u8,
    gpu_name_len: usize,
    wired_budget_bytes: u64,
    arena_bytes: u64,
    spec_bus_gbs: f64 = M4_BUS_BANDWIDTH_GBS,
    empirical_stream_gbs: f64 = M4_EMPIRICAL_STREAM_GBS,
    results: []CaseResult,
    s2: S2Result,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn deinit(self: *Report, allocator: std.mem.Allocator) void {
        allocator.free(self.results);
        self.results = &.{};
    }

    pub fn gpuName(self: *const Report) []const u8 {
        return self.gpu_name[0..self.gpu_name_len];
    }

    pub fn write(self: *const Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\bench.gpu                        {s}
            \\bench.wired_budget_mib           {d}
            \\bench.arena_mib                  {d}
            \\bench.bus_peak_gbs               {d:.1}
            \\bench.bus_empirical_stream_gbs   {d:.1}
            \\bench.bus_denominators           spec={d:.1} GB/s, empirical_stream={d:.1} GB/s
            \\
            \\C9 Kernel Bandwidth Calibration
            \\kernel         shape              bytes/disp   slots   latency(us)   beta(GB/s)   bus(%)   stream(%)
            \\
        , .{
            self.gpuName(),
            self.wired_budget_bytes >> 20,
            self.arena_bytes >> 20,
            self.spec_bus_gbs,
            self.empirical_stream_gbs,
            self.spec_bus_gbs,
            self.empirical_stream_gbs,
        });

        for (self.results) |res| {
            var shape_buf: [40]u8 = undefined;
            const shape = std.fmt.bufPrint(&shape_buf, "{d}x{d}x{d}", .{
                res.case.m,
                res.case.n,
                res.case.k,
            }) catch unreachable;
            try out.print(
                \\{s: <14} {s: <18} {d: >10}   {d: >5}   {d: >11.2}   {d: >10.2}   {d: >6.1}   {d: >9.1}
                \\
            , .{
                res.case.kind.label(),
                shape,
                res.bytes_per_dispatch,
                res.weight_slots,
                res.latencyUs(),
                res.effectiveBandwidthGbs(),
                res.busUtilizationPct(),
                res.empiricalBusUtilPct(),
            });
        }

        try out.print(
            \\
            \\Spike S2 Metal 4 Steady-State Hot Path
            \\s2.rounds                        {d}
            \\s2.dispatches_per_round          {d}
            \\s2.cpu_encode_us_per_round       {d:.2}
            \\s2.cpu_encode_ns_per_dispatch    {d:.1}
            \\s2.full_round_us                 {d:.2}
            \\s2.malloc_blocks_in_use_delta    {d}
            \\s2.malloc_size_in_use_delta      {d}
            \\s2.malloc_size_allocated_delta   {d}
            \\
            \\Swap Check
            \\swap.status                      ok
            \\swap.swapouts_delta              {d}
            \\swap.pageouts_delta              {d}
            \\swap.used_mib                    {d}
            \\
        , .{
            self.s2.rounds,
            self.s2.dispatches_per_round,
            self.s2.cpuEncodeUsPerRound(),
            self.s2.cpuEncodeNsPerDispatch(),
            self.s2.fullRoundUs(),
            self.s2.heap_delta.blocks_in_use,
            self.s2.heap_delta.size_in_use,
            self.s2.heap_delta.size_allocated,
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
            self.vm_after.swap_used_bytes >> 20,
        });
    }
};

pub const Error = error{
    InvalidConfig,
    NonFiniteOutput,
    OutOfMemory,
} || quant.ShapeError || quant_formats.EncodeError || vmstat.Error || vmstat.SwapError || sysinfo.Error || metal.WrapError ||
    arena_mod.WiredArena.InitError || arena_mod.WiredArena.AllocError;

const CaseLayout = struct {
    w_bytes: usize,
    sb_bytes: usize,
    x_bytes: usize,
    y_bytes: usize,
    bytes_per_dispatch: u64,
};

fn computeCaseLayout(case: Case) (quant.ShapeError || error{InvalidConfig})!CaseLayout {
    if (case.m == 0 or case.n == 0) return error.ZeroDimension;
    if (case.kind.isGemv() and case.m != 1) return error.InvalidConfig;

    const w_bytes = switch (case.kind.bits()) {
        .q4 => try Q4.packedWeightBytes(case.n, case.k),
        .q3 => try Q3.packedWeightBytes(case.n, case.k),
        .q2 => try Q2.packedWeightBytes(case.n, case.k),
    };
    const sb_bytes = switch (case.kind.bits()) {
        .q4 => try Q4.scaleBiasBytes(case.n, case.k),
        .q3 => try Q3.scaleBiasBytes(case.n, case.k),
        .q2 => try Q2.scaleBiasBytes(case.n, case.k),
    };
    const x_elems = std.math.mul(usize, case.m, case.k) catch return error.Overflow;
    const x_bytes = std.math.mul(usize, x_elems, @sizeOf(f16)) catch return error.Overflow;
    const y_elems = std.math.mul(usize, case.m, case.n) catch return error.Overflow;
    const y_bytes = std.math.mul(usize, y_elems, @sizeOf(f16)) catch return error.Overflow;

    const w_sb = std.math.add(u64, w_bytes, sb_bytes) catch return error.Overflow;
    const xy = std.math.add(u64, x_bytes, y_bytes) catch return error.Overflow;
    const total = std.math.add(u64, w_sb, xy) catch return error.Overflow;

    return .{
        .w_bytes = w_bytes,
        .sb_bytes = sb_bytes,
        .x_bytes = x_bytes,
        .y_bytes = y_bytes,
        .bytes_per_dispatch = total,
    };
}

/// Computes the algorithmic minimum bytes transferred per dispatch
/// (`qweight + scale_bias + x + y`).
pub fn bytesMovedPerDispatch(case: Case) (quant.ShapeError || error{InvalidConfig})!u64 {
    return (try computeCaseLayout(case)).bytes_per_dispatch;
}

fn fillBenchBuffers(
    qweight_pool: []u8,
    sb_pool_raw: []u8,
    x_raw: []u8,
    y_raw: []u8,
) void {
    // Non-zero deterministic weight bitstream (prevents zero-page shortcuts).
    var state: u64 = 0x9E37_79B9_7F4A_7C15;
    const w_words: []u64 = @alignCast(std.mem.bytesAsSlice(u64, qweight_pool));
    for (w_words) |*word| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        word.* = state;
    }

    // Small finite affine parameters so dot products stay well inside fp16 range.
    const sb_table = [_]quant.ScaleBias{
        .{ .scale = @floatCast(0.015625), .bias = @floatCast(-0.125) },
        .{ .scale = @floatCast(0.0234375), .bias = @floatCast(-0.15625) },
        .{ .scale = @floatCast(0.01953125), .bias = @floatCast(-0.09375) },
        .{ .scale = @floatCast(0.01171875), .bias = @floatCast(-0.0625) },
    };
    const sb_slice: []quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, sb_pool_raw));
    for (sb_slice, 0..) |*sb, i| {
        sb.* = sb_table[i & 3];
    }

    const x_table = [_]f16{
        @floatCast(0.03125),
        @floatCast(-0.015625),
        @floatCast(0.046875),
        @floatCast(-0.03125),
        @floatCast(0.015625),
        @floatCast(-0.046875),
        @floatCast(0.0625),
        @floatCast(-0.0625),
    };
    const x_slice: []f16 = @alignCast(std.mem.bytesAsSlice(f16, x_raw));
    for (x_slice, 0..) |*v, i| {
        v.* = x_table[i & 7];
    }

    @memset(y_raw, 0);
}

fn encodeCase(
    pipes: dequant.DequantPipelines,
    frame: *metal.Compute.Frame,
    case: Case,
    gpu_buf: metal.Buffer,
    x_off: u64,
    w_off: u64,
    sb_off: u64,
    y_off: u64,
    insert_barrier_before: bool,
) dequant.EncodeError!void {
    if (case.kind.isGemv()) {
        try pipes.encodeGemv(frame, case.kind.bits(), .{
            .x = .{ .buffer = gpu_buf, .offset = x_off },
            .qweight = .{ .buffer = gpu_buf, .offset = w_off },
            .scale_bias = .{ .buffer = gpu_buf, .offset = sb_off },
            .y = .{ .buffer = gpu_buf, .offset = y_off },
            .n = case.n,
            .k = case.k,
        }, insert_barrier_before);
    } else if (case.kind.isGemvBatch()) {
        try pipes.encodeGemvBatch(frame, case.kind.bits(), .{
            .x = .{ .buffer = gpu_buf, .offset = x_off },
            .qweight = .{ .buffer = gpu_buf, .offset = w_off },
            .scale_bias = .{ .buffer = gpu_buf, .offset = sb_off },
            .y = .{ .buffer = gpu_buf, .offset = y_off },
            .m = case.m,
            .n = case.n,
            .k = case.k,
        }, insert_barrier_before);
    } else {
        try pipes.encodeGemm(frame, case.kind.bits(), .{
            .x = .{ .buffer = gpu_buf, .offset = x_off },
            .qweight = .{ .buffer = gpu_buf, .offset = w_off },
            .scale_bias = .{ .buffer = gpu_buf, .offset = sb_off },
            .y = .{ .buffer = gpu_buf, .offset = y_off },
            .m = case.m,
            .n = case.n,
            .k = case.k,
        }, insert_barrier_before);
    }
}

/// Executes C9 kernel bandwidth calibration and Spike S2 steady-state hot-path
/// measurement over one `Budget`-checked, zero-copy `WiredArena`, enforcing
/// zero system swapouts over the entire run.
pub fn run(allocator: std.mem.Allocator, config: Config) Error!Report {
    if (config.gemv_timed_batches == 0 or
        config.gemv_dispatches_per_batch == 0 or
        config.gemv_dispatches_per_batch > MAX_DISPATCHES_PER_FRAME or
        config.gemm_timed_batches == 0 or
        config.gemm_dispatches_per_batch == 0 or
        config.gemm_dispatches_per_batch > MAX_DISPATCHES_PER_FRAME or
        config.s2_rounds == 0 or
        config.s2_dispatches_per_round == 0 or
        config.s2_dispatches_per_round > MAX_DISPATCHES_PER_FRAME)
    {
        return error.InvalidConfig;
    }

    // Minimum footprints required by Spike S2's (N=16, K=64) q4 GEMV dispatch.
    const s2_case: Case = .{ .kind = .gemv_q4, .m = 1, .n = 16, .k = 64 };
    const s2_layout = try computeCaseLayout(s2_case);

    var max_w_stride: usize = amf.align64(s2_layout.w_bytes);
    var max_sb_stride: usize = amf.align64(s2_layout.sb_bytes);
    var max_x_bytes: usize = amf.align64(s2_layout.x_bytes);
    var max_y_bytes: usize = amf.align64(s2_layout.y_bytes);

    for (config.cases) |case| {
        const layout = try computeCaseLayout(case);
        max_w_stride = @max(max_w_stride, amf.align64(layout.w_bytes));
        max_sb_stride = @max(max_sb_stride, amf.align64(layout.sb_bytes));
        max_x_bytes = @max(max_x_bytes, amf.align64(layout.x_bytes));
        max_y_bytes = @max(max_y_bytes, amf.align64(layout.y_bytes));
    }

    const qweight_pool_bytes = amf.align64(@max(max_w_stride, config.min_working_set_bytes));
    const sb_pool_bytes = amf.align64(@max(max_sb_stride, config.min_working_set_bytes / 4));
    const raw_arena_bytes = qweight_pool_bytes + sb_pool_bytes + max_x_bytes + max_y_bytes + 4 * page.APPLE_PAGE_SIZE;
    const arena_bytes = try page.alignUp(raw_arena_bytes);

    const facts = try sysinfo.Facts.read();
    const device = try metal.Device.open();
    defer device.close();
    const info = try device.info();
    const host_profile = chip_profile_mod.ChipProfile.resolve(facts, info.name(), info.appleGpuFamily(), null);
    const wired_budget = budget_mod.Budget.fromHost(facts, info, .{});

    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const pipes = try dequant.DequantPipelines.init(device, library);
    defer pipes.close();

    const results = try allocator.alloc(CaseResult, config.cases.len);
    errdefer allocator.free(results);

    const vm_before = try vmstat.Snapshot.capture();

    var arena = try arena_mod.WiredArena.init(arena_bytes, wired_budget);
    defer arena.deinit();

    const qweight_pool = try arena.allocAligned(qweight_pool_bytes, 64);
    const sb_pool_raw = try arena.allocAligned(sb_pool_bytes, 64);
    const x_raw = try arena.allocAligned(max_x_bytes, 64);
    const y_raw = try arena.allocAligned(max_y_bytes, 64);
    fillBenchBuffers(qweight_pool, sb_pool_raw, x_raw, y_raw);

    const qweight_base_off: u64 = arena.offsetOf(qweight_pool.ptr);
    const sb_base_off: u64 = arena.offsetOf(sb_pool_raw.ptr);
    const x_off: u64 = arena.offsetOf(x_raw.ptr);
    const y_off: u64 = arena.offsetOf(y_raw.ptr);
    const y_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, y_raw));

    const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
    defer gpu_buf.close();

    var compute = try metal.Compute.initWithFrames(device, 2);
    defer compute.close();
    try compute.makeResident(&.{gpu_buf});

    // --- C9 Kernel Bandwidth Calibration ---
    for (config.cases, 0..) |case, case_idx| {
        const layout = try computeCaseLayout(case);
        const w_stride = amf.align64(layout.w_bytes);
        const sb_stride = amf.align64(layout.sb_bytes);
        const num_slots: usize = @max(
            @as(usize, 1),
            @min(qweight_pool_bytes / w_stride, sb_pool_bytes / sb_stride),
        );

        const timed_batches = if (case.kind.isGemv()) config.gemv_timed_batches else config.gemm_timed_batches;
        const dispatches_per_batch = if (case.kind.isGemv()) config.gemv_dispatches_per_batch else config.gemm_dispatches_per_batch;

        var slot_cursor: usize = 0;
        const warmups = config.warmup_batches + if (case_idx == 0) config.dvfs_warmup_batches else 0;
        var warmup_sig: u64 = 0;
        for (0..warmups) |_| {
            var frame = try compute.beginFrame(config.timeout_ms);
            errdefer frame.abort();
            for (0..dispatches_per_batch) |d| {
                const slot = slot_cursor % num_slots;
                slot_cursor += 1;
                try encodeCase(
                    pipes,
                    &frame,
                    case,
                    gpu_buf,
                    x_off,
                    qweight_base_off + @as(u64, slot) * w_stride,
                    sb_base_off + @as(u64, slot) * sb_stride,
                    y_off,
                    d > 0,
                );
            }
            warmup_sig = try frame.commit();
        }
        try compute.wait(warmup_sig, config.timeout_ms);

        var last_sig: u64 = 0;
        const t0 = try vmstat.nowNs();
        for (0..timed_batches) |_| {
            var frame = try compute.beginFrame(config.timeout_ms);
            errdefer frame.abort();
            for (0..dispatches_per_batch) |d| {
                const slot = slot_cursor % num_slots;
                slot_cursor += 1;
                try encodeCase(
                    pipes,
                    &frame,
                    case,
                    gpu_buf,
                    x_off,
                    qweight_base_off + @as(u64, slot) * w_stride,
                    sb_base_off + @as(u64, slot) * sb_stride,
                    y_off,
                    d > 0,
                );
            }
            last_sig = try frame.commit();
        }
        try compute.wait(last_sig, config.timeout_ms);
        const t1 = try vmstat.nowNs();

        const y_count: usize = @as(usize, case.m) * case.n;
        if (!std.math.isFinite(y_f16[0]) or !std.math.isFinite(y_f16[y_count - 1])) {
            return error.NonFiniteOutput;
        }

        results[case_idx] = .{
            .case = case,
            .bytes_per_dispatch = layout.bytes_per_dispatch,
            .dispatches = @as(u64, timed_batches) * dispatches_per_batch,
            .weight_slots = num_slots,
            .elapsed_ns = t1 - t0,
            .spec_bus_gbs = host_profile.spec_bus_gbs,
            .empirical_stream_gbs = host_profile.empirical_stream_gbs,
        };
    }

    // --- Spike S2: Steady-State Multi-Dispatch Metal 4 Hot Path ---
    var s2_warmup_sig: u64 = 0;
    for (0..config.s2_warmup_rounds) |_| {
        var frame = try compute.beginFrame(config.timeout_ms);
        errdefer frame.abort();
        for (0..config.s2_dispatches_per_round) |d| {
            try pipes.encodeGemv(&frame, .q4, .{
                .x = .{ .buffer = gpu_buf, .offset = x_off },
                .qweight = .{ .buffer = gpu_buf, .offset = qweight_base_off },
                .scale_bias = .{ .buffer = gpu_buf, .offset = sb_base_off },
                .y = .{ .buffer = gpu_buf, .offset = y_off },
                .n = s2_case.n,
                .k = s2_case.k,
            }, d > 0);
        }
        s2_warmup_sig = try frame.commit();
    }
    try compute.wait(s2_warmup_sig, config.timeout_ms);

    const s2_before = try vmstat.Snapshot.capture();
    var slot_sig: [2]u64 = .{ 0, 0 };
    var s2_last_sig: u64 = 0;
    var s2_encode_ns: u64 = 0;

    const s2_t0 = try vmstat.nowNs();
    for (0..config.s2_rounds) |round| {
        const slot = round & 1;
        // Drain only this ring slot's prior work outside the CPU encode timer
        // while keeping the sibling slot in flight on the GPU.
        if (slot_sig[slot] != 0) {
            try compute.wait(slot_sig[slot], config.timeout_ms);
        }
        const enc0 = try vmstat.nowNs();
        var frame = try compute.beginFrame(config.timeout_ms);
        errdefer frame.abort();
        for (0..config.s2_dispatches_per_round) |d| {
            try pipes.encodeGemv(&frame, .q4, .{
                .x = .{ .buffer = gpu_buf, .offset = x_off },
                .qweight = .{ .buffer = gpu_buf, .offset = qweight_base_off },
                .scale_bias = .{ .buffer = gpu_buf, .offset = sb_base_off },
                .y = .{ .buffer = gpu_buf, .offset = y_off },
                .n = s2_case.n,
                .k = s2_case.k,
            }, d > 0);
        }
        const sig = try frame.commit();
        const enc1 = try vmstat.nowNs();
        s2_encode_ns += enc1 - enc0;
        slot_sig[slot] = sig;
        s2_last_sig = sig;
    }
    try compute.wait(s2_last_sig, config.timeout_ms);
    const s2_t1 = try vmstat.nowNs();
    const s2_after = try vmstat.Snapshot.capture();

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    var gpu_name_buf: [64]u8 = @splat(0);
    const name_slice = info.name();
    const copy_len = @min(name_slice.len, gpu_name_buf.len);
    @memcpy(gpu_name_buf[0..copy_len], name_slice[0..copy_len]);

    return .{
        .gpu_name = gpu_name_buf,
        .gpu_name_len = copy_len,
        .wired_budget_bytes = wired_budget.limit_bytes,
        .arena_bytes = arena.capacity(),
        .spec_bus_gbs = host_profile.spec_bus_gbs,
        .empirical_stream_gbs = host_profile.empirical_stream_gbs,
        .results = results,
        .s2 = .{
            .rounds = config.s2_rounds,
            .dispatches_per_round = config.s2_dispatches_per_round,
            .encode_ns = s2_encode_ns,
            .total_ns = s2_t1 - s2_t0,
            .before = s2_before,
            .after = s2_after,
            .heap_delta = vmstat.heapDelta(s2_before, s2_after),
        },
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

// ---------------------------------------------------------------------------
// G3 MoE Deduplicated Gather / SwiGLU Benchmark (M2)
// ---------------------------------------------------------------------------

pub const MoeBenchCase = struct {
    m: u32,
    bits: quant.QuantBits = .q3,
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 768,
    num_experts: u32 = 128,
    top_k: u32 = 8,
    /// Distinct active experts shared across the `m` tokens in each dispatch.
    shared_pool: u32 = 8,
};

pub const DEFAULT_MOE_BENCH_CASES = [_]MoeBenchCase{
    // M=1 decode (8 unique experts / 8 token-expert slots)
    .{ .m = 1, .bits = .q3, .hidden_size = 2048, .intermediate_size = 768, .num_experts = 128, .top_k = 8, .shared_pool = 8 },
    // M=8 batched/speculative with high sharing (24 unique experts / 64 slots = 62.5% dedup savings)
    .{ .m = 8, .bits = .q3, .hidden_size = 2048, .intermediate_size = 768, .num_experts = 128, .top_k = 8, .shared_pool = 24 },
    // M=8 batched/speculative with moderate sharing (40 unique experts / 64 slots = 37.5% dedup savings)
    .{ .m = 8, .bits = .q3, .hidden_size = 2048, .intermediate_size = 768, .num_experts = 128, .top_k = 8, .shared_pool = 40 },
};

pub const MoeBenchConfig = struct {
    cases: []const MoeBenchCase = &DEFAULT_MOE_BENCH_CASES,
    dvfs_warmup_batches: u32 = 8,
    warmup_batches: u32 = 4,
    timed_batches: u32 = 8,
    dispatches_per_batch: u32 = 8,
    timeout_ms: u64 = 30_000,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const MoeBenchCaseResult = struct {
    case: MoeBenchCase,
    unique_experts: u32,
    naive_slots: u32,
    dedup_bytes: u64,
    naive_bytes: u64,
    dispatches: u64,
    elapsed_ns: u64,
    spec_bus_gbs: f64 = M4_BUS_BANDWIDTH_GBS,
    empirical_stream_gbs: f64 = M4_EMPIRICAL_STREAM_GBS,

    pub fn latencyUs(self: MoeBenchCaseResult) f64 {
        if (self.dispatches == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.elapsed_ns)) / @as(f64, @floatFromInt(self.dispatches))) / 1000.0;
    }

    pub fn effectiveBandwidthGbs(self: MoeBenchCaseResult) f64 {
        if (self.elapsed_ns == 0) return 0.0;
        const total = @as(f64, @floatFromInt(self.dedup_bytes)) * @as(f64, @floatFromInt(self.dispatches));
        return total / @as(f64, @floatFromInt(self.elapsed_ns));
    }

    pub fn naiveEquivalentGbs(self: MoeBenchCaseResult) f64 {
        if (self.elapsed_ns == 0) return 0.0;
        const total = @as(f64, @floatFromInt(self.naive_bytes)) * @as(f64, @floatFromInt(self.dispatches));
        return total / @as(f64, @floatFromInt(self.elapsed_ns));
    }

    pub fn busUtilizationPct(self: MoeBenchCaseResult) f64 {
        return busPctForDenominator(self.effectiveBandwidthGbs(), self.spec_bus_gbs, M4_BUS_BANDWIDTH_GBS);
    }

    pub fn empiricalBusUtilPct(self: MoeBenchCaseResult) f64 {
        return busPctForDenominator(self.effectiveBandwidthGbs(), self.empirical_stream_gbs, M4_EMPIRICAL_STREAM_GBS);
    }

    pub fn byteSavingsPct(self: MoeBenchCaseResult) f64 {
        if (self.naive_bytes == 0) return 0.0;
        return (1.0 - (@as(f64, @floatFromInt(self.dedup_bytes)) / @as(f64, @floatFromInt(self.naive_bytes)))) * 100.0;
    }
};

pub const MoeBenchReport = struct {
    results: []MoeBenchCaseResult,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn deinit(self: *MoeBenchReport, allocator: std.mem.Allocator) void {
        allocator.free(self.results);
        self.results = &.{};
    }

    pub fn write(self: *const MoeBenchReport, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\G3 MoE Deduplicated Gather / SwiGLU FFN (3-bit Qwen3-30B-A3B Geometry)
            \\m    E    k   U/slots   dedup_bytes   naive_bytes   saved(%)   latency(us)   beta(GB/s)   bus(%)   naive_eq(GB/s)   stream(%)
            \\
        , .{});
        for (self.results) |res| {
            var u_buf: [24]u8 = undefined;
            const u_str = std.fmt.bufPrint(&u_buf, "{d}/{d}", .{ res.unique_experts, res.naive_slots }) catch unreachable;
            try out.print(
                \\{d: <4} {d: <4} {d: <3} {s: <9} {d: >11}   {d: >11}   {d: >8.1}   {d: >11.2}   {d: >10.2}   {d: >6.1}   {d: >14.2}   {d: >9.1}
                \\
            , .{
                res.case.m,
                res.case.num_experts,
                res.case.top_k,
                u_str,
                res.dedup_bytes,
                res.naive_bytes,
                res.byteSavingsPct(),
                res.latencyUs(),
                res.effectiveBandwidthGbs(),
                res.busUtilizationPct(),
                res.naiveEquivalentGbs(),
                res.empiricalBusUtilPct(),
            });
        }
        if (self.results.len > 0) {
            try out.print(
                \\g3.bus_denominators              spec={d:.1} GB/s, empirical_stream={d:.1} GB/s
                \\
            , .{
                self.results[0].spec_bus_gbs,
                self.results[0].empirical_stream_gbs,
            });
        }
        try out.print(
            \\g3.swapouts_delta                {d}
            \\g3.pageouts_delta                {d}
            \\
        , .{
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

pub const MoeBenchError = Error || moe.WorkspaceError || moe.EncodeError;

pub fn runMoeBench(allocator: std.mem.Allocator, config: MoeBenchConfig) MoeBenchError!MoeBenchReport {
    if (config.timed_batches == 0 or config.dispatches_per_batch == 0 or
        config.dispatches_per_batch * 5 > metal.UNIFORM_SLOTS_PER_FRAME)
    {
        return error.InvalidConfig;
    }

    const facts = try sysinfo.Facts.read();
    const device = try metal.Device.open();
    defer device.close();
    const dev_info = try device.info();
    const host_profile = chip_profile_mod.ChipProfile.resolve(facts, dev_info.name(), dev_info.appleGpuFamily(), null);
    const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});

    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const pipes = try moe.MoePipelines.init(device, library);
    defer pipes.close();

    var compute = try metal.Compute.initWithFrames(device, 2);
    defer compute.close();

    const results = try allocator.alloc(MoeBenchCaseResult, config.cases.len);
    errdefer allocator.free(results);

    const vm_before = try vmstat.Snapshot.capture();

    for (config.cases, 0..) |case, case_idx| {
        if (case.m == 0 or case.top_k == 0 or case.shared_pool < case.top_k or
            case.shared_pool > case.num_experts or case.num_experts > moe.MAX_EXPERTS)
        {
            return error.InvalidConfig;
        }
        const gu_w_bytes, const gu_sb_bytes, const dn_w_bytes, const dn_sb_bytes = switch (case.bits) {
            .q2 => .{
                try Q2.packedWeightBytes(case.intermediate_size, case.hidden_size),
                try Q2.scaleBiasBytes(case.intermediate_size, case.hidden_size),
                try Q2.packedWeightBytes(case.hidden_size, case.intermediate_size),
                try Q2.scaleBiasBytes(case.hidden_size, case.intermediate_size),
            },
            .q3 => .{
                try Q3.packedWeightBytes(case.intermediate_size, case.hidden_size),
                try Q3.scaleBiasBytes(case.intermediate_size, case.hidden_size),
                try Q3.packedWeightBytes(case.hidden_size, case.intermediate_size),
                try Q3.scaleBiasBytes(case.hidden_size, case.intermediate_size),
            },
            .q4 => .{
                try Q4.packedWeightBytes(case.intermediate_size, case.hidden_size),
                try Q4.scaleBiasBytes(case.intermediate_size, case.hidden_size),
                try Q4.packedWeightBytes(case.hidden_size, case.intermediate_size),
                try Q4.scaleBiasBytes(case.hidden_size, case.intermediate_size),
            },
        };

        const per_expert_bytes = amf.align64(gu_w_bytes) + amf.align64(gu_sb_bytes) +
            amf.align64(gu_w_bytes) + amf.align64(gu_sb_bytes) +
            amf.align64(dn_w_bytes) + amf.align64(dn_sb_bytes);
        const all_experts_bytes = @as(usize, case.num_experts) * per_expert_bytes;

        const num_banks: usize = @max(@as(usize, 1), @as(usize, case.num_experts) / case.shared_pool);
        const bank_logits_bytes = amf.align64(@as(usize, case.m) * case.num_experts * @sizeOf(f32));
        const all_logits_bytes = num_banks * bank_logits_bytes;
        const x_bytes = amf.align64(@as(usize, case.m) * case.hidden_size * @sizeOf(f16));
        const out_bytes = x_bytes;
        const tbl_bytes = amf.align64(@as(usize, case.num_experts) * @sizeOf(moe.ExpertWeights));
        const ws_bytes = try moe.MoeWorkspace.requiredBytes(.{
            .max_tokens = case.m,
            .num_experts = case.num_experts,
            .top_k = case.top_k,
            .hidden_size = case.hidden_size,
            .intermediate_size = case.intermediate_size,
        });

        const arena_cap = try page.alignUp(
            all_experts_bytes + all_logits_bytes + x_bytes + out_bytes + tbl_bytes + ws_bytes + 8 * page.APPLE_PAGE_SIZE,
        );
        var arena = try arena_mod.WiredArena.init(arena_cap, wired_budget);
        defer arena.deinit();

        const weights_raw = try arena.allocAligned(all_experts_bytes, 64);
        const logits_raw = try arena.allocAligned(all_logits_bytes, 64);
        const x_raw = try arena.allocAligned(x_bytes, 64);
        const out_raw = try arena.allocAligned(out_bytes, 64);
        const tbl_raw = try arena.allocAligned(tbl_bytes, 64);
        const ws = try moe.MoeWorkspace.init(&arena, .{
            .max_tokens = case.m,
            .num_experts = case.num_experts,
            .top_k = case.top_k,
            .hidden_size = case.hidden_size,
            .intermediate_size = case.intermediate_size,
        });

        // Fill expert weights with non-zero deterministic data & finite small scales.
        const exp_tbl: []moe.ExpertWeights = @alignCast(std.mem.bytesAsSlice(moe.ExpertWeights, tbl_raw));
        var rng: u64 = 0x517C_C1B7_2722_0A95 +% case_idx;
        const sb_val: quant.ScaleBias = .{ .scale = @floatCast(0.015625), .bias = @floatCast(-0.0625) };
        var cursor: usize = 0;
        for (0..case.num_experts) |e_idx| {
            const g_w = cursor;
            cursor += amf.align64(gu_w_bytes);
            const g_sb = cursor;
            cursor += amf.align64(gu_sb_bytes);
            const u_w = cursor;
            cursor += amf.align64(gu_w_bytes);
            const u_sb = cursor;
            cursor += amf.align64(gu_sb_bytes);
            const d_w = cursor;
            cursor += amf.align64(dn_w_bytes);
            const d_sb = cursor;
            cursor += amf.align64(dn_sb_bytes);

            for ([_]struct { off: usize, len: usize }{
                .{ .off = g_w, .len = gu_w_bytes },
                .{ .off = u_w, .len = gu_w_bytes },
                .{ .off = d_w, .len = dn_w_bytes },
            }) |seg| {
                const words: []u64 = @alignCast(std.mem.bytesAsSlice(u64, weights_raw[seg.off .. seg.off + (seg.len & ~@as(usize, 7))]));
                for (words) |*w| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    w.* = rng;
                }
            }
            for ([_]struct { off: usize, len: usize }{
                .{ .off = g_sb, .len = gu_sb_bytes },
                .{ .off = u_sb, .len = gu_sb_bytes },
                .{ .off = d_sb, .len = dn_sb_bytes },
            }) |seg| {
                const sbs: []quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, weights_raw[seg.off .. seg.off + seg.len]));
                for (sbs) |*sb| sb.* = sb_val;
            }

            exp_tbl[e_idx] = .{
                .gate_qweight_offset = g_w,
                .gate_sb_offset = g_sb,
                .up_qweight_offset = u_w,
                .up_sb_offset = u_sb,
                .down_qweight_offset = d_w,
                .down_sb_offset = d_sb,
            };
        }

        const x_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, x_raw));
        for (x_f16, 0..) |*v, i| {
            const c: i32 = @as(i32, @intCast((i * 7 + 3) % 15)) - 7;
            v.* = @floatCast(@as(f32, @floatFromInt(c)) * 0.03125);
        }
        @memset(out_raw, 0);

        // Build `num_banks` rotating router-logit banks where each bank activates
        // exactly `case.shared_pool` distinct experts distributed across `case.m` tokens.
        for (0..num_banks) |bank| {
            const bank_slice = logits_raw[bank * bank_logits_bytes ..][0 .. @as(usize, case.m) * case.num_experts * @sizeOf(f32)];
            const logits_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, bank_slice));
            for (logits_f32) |*v| v.* = -8.0;

            const base_e: u32 = @intCast((bank * case.shared_pool) % case.num_experts);
            const stride: u32 = if (case.m > 1 and case.shared_pool > case.top_k)
                @max(@as(u32, 1), (case.shared_pool - case.top_k + case.m - 2) / (case.m - 1))
            else
                0;
            for (0..case.m) |tok| {
                const tok_row = logits_f32[tok * case.num_experts ..][0..case.num_experts];
                const start_in_pool: u32 = @min(
                    @as(u32, @intCast(tok)) * stride,
                    case.shared_pool - case.top_k,
                );
                for (0..case.top_k) |k_idx| {
                    const eid: usize = @intCast((base_e + start_in_pool + @as(u32, @intCast(k_idx))) % case.num_experts);
                    tok_row[eid] = 6.0 - @as(f32, @floatFromInt(k_idx)) * 0.1;
                }
            }
        }

        const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
        defer gpu_buf.close();
        try compute.makeResident(&.{gpu_buf});
        defer compute.removeResident(&.{gpu_buf}) catch |err| {
            std.debug.panic("removeResident failed during G3 bench cleanup: {}", .{err});
        };

        const weights_base: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(weights_raw.ptr) };
        const x_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(x_raw.ptr) };
        const out_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(out_raw.ptr) };
        const tbl_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(tbl_raw.ptr) };
        const logits_base: u64 = arena.offsetOf(logits_raw.ptr);
        const out_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, out_raw));

        var bank_cursor: usize = 0;
        const warmups = config.warmup_batches + if (case_idx == 0) config.dvfs_warmup_batches else 0;
        var w_sig: u64 = 0;
        for (0..warmups) |_| {
            var frame = try compute.beginFrame(config.timeout_ms);
            errdefer frame.abort();
            for (0..config.dispatches_per_batch) |d| {
                const b = bank_cursor % num_banks;
                bank_cursor += 1;
                try pipes.encodeMoELayer(&frame, case.bits, .{
                    .x = x_bind,
                    .router = .{ .logits = .{ .binding = .{ .buffer = gpu_buf, .offset = logits_base + @as(u64, b) * bank_logits_bytes }, .dtype = .f32 } },
                    .weights_base = weights_base,
                    .expert_table = tbl_bind,
                    .workspace = &ws,
                    .workspace_buf = gpu_buf,
                    .out = out_bind,
                    .m = case.m,
                    .num_experts = case.num_experts,
                    .top_k = case.top_k,
                    .hidden_size = case.hidden_size,
                    .intermediate_size = case.intermediate_size,
                    .norm_topk_prob = true,
                }, d > 0);
            }
            w_sig = try frame.commit();
        }
        if (w_sig != 0) try compute.wait(w_sig, config.timeout_ms);

        const observed_unique: u32 = ws.schedule_header.num_unique_experts;

        var last_sig: u64 = 0;
        const t0 = try vmstat.nowNs();
        for (0..config.timed_batches) |_| {
            var frame = try compute.beginFrame(config.timeout_ms);
            errdefer frame.abort();
            for (0..config.dispatches_per_batch) |d| {
                const b = bank_cursor % num_banks;
                bank_cursor += 1;
                try pipes.encodeMoELayer(&frame, case.bits, .{
                    .x = x_bind,
                    .router = .{ .logits = .{ .binding = .{ .buffer = gpu_buf, .offset = logits_base + @as(u64, b) * bank_logits_bytes }, .dtype = .f32 } },
                    .weights_base = weights_base,
                    .expert_table = tbl_bind,
                    .workspace = &ws,
                    .workspace_buf = gpu_buf,
                    .out = out_bind,
                    .m = case.m,
                    .num_experts = case.num_experts,
                    .top_k = case.top_k,
                    .hidden_size = case.hidden_size,
                    .intermediate_size = case.intermediate_size,
                    .norm_topk_prob = true,
                }, d > 0);
            }
            last_sig = try frame.commit();
        }
        try compute.wait(last_sig, config.timeout_ms);
        const t1 = try vmstat.nowNs();

        const out_elems: usize = @as(usize, case.m) * case.hidden_size;
        if (!std.math.isFinite(out_f16[0]) or !std.math.isFinite(out_f16[out_elems - 1])) {
            return error.NonFiniteOutput;
        }

        const naive_slots: u32 = case.m * case.top_k;
        results[case_idx] = .{
            .case = case,
            .unique_experts = observed_unique,
            .naive_slots = naive_slots,
            .dedup_bytes = try moe.expertLayerBytes(case.bits, observed_unique, case.hidden_size, case.intermediate_size),
            .naive_bytes = try moe.expertLayerBytes(case.bits, naive_slots, case.hidden_size, case.intermediate_size),
            .dispatches = @as(u64, config.timed_batches) * config.dispatches_per_batch,
            .elapsed_ns = t1 - t0,
            .spec_bus_gbs = host_profile.spec_bus_gbs,
            .empirical_stream_gbs = host_profile.empirical_stream_gbs,
        };
    }

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    return .{
        .results = results,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

// ---------------------------------------------------------------------------
// M2 End-to-End .amf Greedy Decode Benchmark & Fast Streaming .amf Writer
// ---------------------------------------------------------------------------

pub const SynthWriteError = error{
    OpenFailed,
    WriteFailed,
    SeekFailed,
    OutOfMemory,
} || qwen3.ModelConfig.ConfigError || quant.ShapeError;

fn writeAllFd(fd: std.c.fd_t, data: []const u8) SynthWriteError!void {
    var written: usize = 0;
    while (written < data.len) {
        const rc = std.c.write(fd, data.ptr + written, data.len - written);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        written += @intCast(rc);
    }
}

const StreamTensorPlan = struct {
    name: [48]u8,
    kind: amf.TensorKind,
    dtype: amf.DType,
    quant_bits: u8,
    group_size: u16,
    layer: u16,
    expert: u16,
    shape: [4]u32,
    rank: u8,
    scale_hint: f32,
};

fn makePlan(
    name: []const u8,
    kind: amf.TensorKind,
    dtype: amf.DType,
    quant_bits: u8,
    group_size: u16,
    layer: u16,
    expert: u16,
    shape: [4]u32,
    rank: u8,
    scale_hint: f32,
) StreamTensorPlan {
    var p: StreamTensorPlan = .{
        .name = @splat(0),
        .kind = kind,
        .dtype = dtype,
        .quant_bits = quant_bits,
        .group_size = group_size,
        .layer = layer,
        .expert = expert,
        .shape = shape,
        .rank = rank,
        .scale_hint = scale_hint,
    };
    const n = @min(name.len, p.name.len - 1);
    @memcpy(p.name[0..n], name[0..n]);
    return p;
}

/// Streams a deterministic, valid, 16 KiB-aligned `.amf` v0 file for `cfg`
/// straight to disk with bounded (~1 MiB) scratch memory.
/// Supports both affine-quantized (`q3`/`q4`) and native unquantized (`f16`/`bf16`)
/// configs.
pub fn writeSyntheticQwen3AmfFile(
    allocator: std.mem.Allocator,
    path: [:0]const u8,
    cfg: qwen3.ModelConfig,
    seed: u64,
) SynthWriteError!void {
    try cfg.validate();

    const h = cfg.hidden_size;
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();
    const is_quant = cfg.quant_bits != null;
    const lin_dtype: amf.DType = if (cfg.quant_bits) |qb|
        switch (qb) {
            .q2 => .q2_affine,
            .q3 => .q3_affine,
            .q4 => .q4_affine,
        }
    else
        (if (cfg.default_float_dtype == .f16) .f16 else .bf16);
    const norm_dtype: amf.DType = if (is_quant) .f16 else lin_dtype;
    const bits_u8: u8 = if (cfg.quant_bits) |qb| qb.bitWidth() else 0;
    const gs_u16: u16 = if (is_quant) 64 else 0;
    const inv_sqrt_h = 1.0 / @sqrt(@as(f32, @floatFromInt(h)));
    const inv_sqrt_q = 1.0 / @sqrt(@as(f32, @floatFromInt(q_dim)));
    const base_mul: f32 = switch (lin_dtype) {
        .q2_affine => 0.65,
        .q3_affine => 0.35,
        .q4_affine => 0.17,
        .f16, .bf16 => 0.5,
        else => unreachable,
    };

    var plans: std.ArrayList(StreamTensorPlan) = .empty;
    defer plans.deinit(allocator);

    try plans.append(allocator, makePlan(
        if (is_quant) "embed_tokens" else "embed_tokens.weight",
        .embedding,
        lin_dtype,
        bits_u8,
        gs_u16,
        amf.NO_LAYER,
        amf.NO_EXPERT,
        .{ cfg.vocab_size, h, 0, 0 },
        2,
        switch (lin_dtype) {
            .q2_affine => 0.12,
            .q3_affine => 0.06,
            .q4_affine => 0.03,
            .f16, .bf16 => 0.15,
            else => unreachable,
        },
    ));

    const suf: []const u8 = if (is_quant) "" else ".weight";
    var name_buf: [64]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l_usize| {
        const l: u16 = @intCast(l_usize);
        try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable, .norm, norm_dtype, 0, 0, l, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, 1.0));
        try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj{s}", .{ l, suf }) catch unreachable, .dense, lin_dtype, bits_u8, gs_u16, l, amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, base_mul * inv_sqrt_h));
        try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj{s}", .{ l, suf }) catch unreachable, .dense, lin_dtype, bits_u8, gs_u16, l, amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, base_mul * inv_sqrt_h));
        try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj{s}", .{ l, suf }) catch unreachable, .dense, lin_dtype, bits_u8, gs_u16, l, amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, base_mul * inv_sqrt_h));
        try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj{s}", .{ l, suf }) catch unreachable, .dense, lin_dtype, bits_u8, gs_u16, l, amf.NO_EXPERT, .{ h, q_dim, 0, 0 }, 2, base_mul * inv_sqrt_q));
        try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable, .norm, norm_dtype, 0, 0, l, amf.NO_EXPERT, .{ cfg.head_dim, 0, 0, 0 }, 1, 1.0));
        try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable, .norm, norm_dtype, 0, 0, l, amf.NO_EXPERT, .{ cfg.head_dim, 0, 0, 0 }, 1, 1.0));
        try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable, .norm, norm_dtype, 0, 0, l, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, 1.0));

        if (cfg.arch == .qwen3_moe) {
            try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate.weight", .{l}) catch unreachable, .router, norm_dtype, 0, 0, l, amf.NO_EXPERT, .{ cfg.num_experts, h, 0, 0 }, 2, 0.5 * inv_sqrt_h));
            const inv_sqrt_mi = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.moe_intermediate_size)));
            for (0..cfg.num_experts) |e_usize| {
                const e: u16 = @intCast(e_usize);
                try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj{s}", .{ l, e, suf }) catch unreachable, .hot_expert, lin_dtype, bits_u8, gs_u16, l, e, .{ cfg.moe_intermediate_size, h, 0, 0 }, 2, base_mul * inv_sqrt_h));
                try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.up_proj{s}", .{ l, e, suf }) catch unreachable, .hot_expert, lin_dtype, bits_u8, gs_u16, l, e, .{ cfg.moe_intermediate_size, h, 0, 0 }, 2, base_mul * inv_sqrt_h));
                try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj{s}", .{ l, e, suf }) catch unreachable, .hot_expert, lin_dtype, bits_u8, gs_u16, l, e, .{ h, cfg.moe_intermediate_size, 0, 0 }, 2, base_mul * inv_sqrt_mi));
            }
        } else {
            const inv_sqrt_di = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.intermediate_size)));
            try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj{s}", .{ l, suf }) catch unreachable, .dense, lin_dtype, bits_u8, gs_u16, l, amf.NO_EXPERT, .{ cfg.intermediate_size, h, 0, 0 }, 2, base_mul * inv_sqrt_h));
            try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj{s}", .{ l, suf }) catch unreachable, .dense, lin_dtype, bits_u8, gs_u16, l, amf.NO_EXPERT, .{ cfg.intermediate_size, h, 0, 0 }, 2, base_mul * inv_sqrt_h));
            try plans.append(allocator, makePlan(std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj{s}", .{ l, suf }) catch unreachable, .dense, lin_dtype, bits_u8, gs_u16, l, amf.NO_EXPERT, .{ h, cfg.intermediate_size, 0, 0 }, 2, base_mul * inv_sqrt_di));
        }
    }

    try plans.append(allocator, makePlan("norm.weight", .norm, norm_dtype, 0, 0, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, 1.0));
    if (!cfg.tie_word_embeddings) {
        try plans.append(allocator, makePlan(if (is_quant) "lm_head" else "lm_head.weight", .lm_head, lin_dtype, bits_u8, gs_u16, amf.NO_LAYER, amf.NO_EXPERT, .{ cfg.vocab_size, h, 0, 0 }, 2, 0.45 * base_mul * inv_sqrt_h));
    }

    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    // Bypass macOS Unified Buffer Cache so writing multi-GiB benchmark .amf files
    // never pollutes host page cache or triggers background swapouts.
    _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));

    const dir_offset: usize = page.APPLE_PAGE_SIZE;
    const dir_raw_len: usize = plans.items.len * @sizeOf(amf.TensorEntry);
    const dir_bytes: usize = try page.alignUp(dir_raw_len);

    const chunk_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), 1024 * 1024);
    defer allocator.free(chunk_buf);
    var zero_page: [page.APPLE_PAGE_SIZE]u8 = @splat(0);

    // Reserve header + directory pages.
    var reserved: usize = dir_offset + dir_bytes;
    while (reserved > 0) {
        const take = @min(reserved, zero_page.len);
        try writeAllFd(fd, zero_page[0..take]);
        reserved -= take;
    }

    const entries = try allocator.alloc(amf.TensorEntry, plans.items.len);
    defer allocator.free(entries);

    var cursor: u64 = dir_offset + dir_bytes;
    for (plans.items, 0..) |p, idx| {
        var rng: u64 = seed ^ (@as(u64, idx + 1) *% 0x9E37_79B9_7F4A_7C15);
        var hasher = std.hash.Crc32.init();
        var data_bytes: u64 = 0;
        var params_offset: u64 = 0;
        var params_bytes: u64 = 0;
        var blob_bytes: u64 = 0;

        if (p.dtype == .q2_affine or p.dtype == .q3_affine or p.dtype == .q4_affine) {
            const n: usize = p.shape[0];
            const k: usize = p.shape[1];
            data_bytes = switch (p.dtype) {
                .q2_affine => try Q2.packedWeightBytes(n, k),
                .q3_affine => try Q3.packedWeightBytes(n, k),
                .q4_affine => try Q4.packedWeightBytes(n, k),
                else => unreachable,
            };
            params_bytes = switch (p.dtype) {
                .q2_affine => try Q2.scaleBiasBytes(n, k),
                .q3_affine => try Q3.scaleBiasBytes(n, k),
                .q4_affine => try Q4.scaleBiasBytes(n, k),
                else => unreachable,
            };
            params_offset = amf.align64(@intCast(data_bytes));
            const content_len: usize = @intCast(params_offset + params_bytes);
            blob_bytes = try page.alignUp(content_len);

            // Stream random qweight bytes.
            var rem: usize = @intCast(data_bytes);
            while (rem > 0) {
                const take = @min(rem, chunk_buf.len);
                const words: []u64 = @alignCast(std.mem.bytesAsSlice(u64, chunk_buf[0 .. take & ~@as(usize, 7)]));
                for (words) |*w| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    w.* = rng;
                }
                for (chunk_buf[take & ~@as(usize, 7) .. take]) |*b| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    b.* = @truncate(rng);
                }
                try writeAllFd(fd, chunk_buf[0..take]);
                hasher.update(chunk_buf[0..take]);
                rem -= take;
            }

            // Mid zero padding to params_offset.
            if (params_offset > data_bytes) {
                const pad: usize = @intCast(params_offset - data_bytes);
                try writeAllFd(fd, zero_page[0..pad]);
                hasher.update(zero_page[0..pad]);
            }

            // Stream finite well-scaled ScaleBias pairs.
            const mid: f32 = switch (p.dtype) {
                .q2_affine => 1.5,
                .q3_affine => 3.5,
                .q4_affine => 7.5,
                else => unreachable,
            };
            var sb_table: [257]quant.ScaleBias = undefined;
            for (&sb_table) |*sb| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                const u = @as(f32, @floatFromInt(rng & 0xFF)) / 255.0;
                const s = @max(@as(f32, 1e-4), p.scale_hint * (0.75 + 0.5 * u));
                const j = (@as(f32, @floatFromInt((rng >> 8) & 0xFF)) / 255.0 - 0.5) * 0.25 * s;
                sb.* = .{ .scale = @floatCast(s), .bias = @floatCast(-mid * s + j) };
            }
            const sb_chunk: []quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, chunk_buf));
            var sb_rem: usize = @intCast(params_bytes / @sizeOf(quant.ScaleBias));
            var phase: usize = 0;
            while (sb_rem > 0) {
                const take_elems = @min(sb_rem, sb_chunk.len);
                for (0..take_elems) |i| {
                    sb_chunk[i] = sb_table[phase];
                    phase += 1;
                    if (phase == sb_table.len) phase = 0;
                }
                const bytes_slice = std.mem.sliceAsBytes(sb_chunk[0..take_elems]);
                try writeAllFd(fd, bytes_slice);
                hasher.update(bytes_slice);
                sb_rem -= take_elems;
            }

            // Tail zero padding to 16 KiB boundary.
            if (blob_bytes > content_len) {
                var pad_rem: usize = @intCast(blob_bytes - content_len);
                while (pad_rem > 0) {
                    const take = @min(pad_rem, zero_page.len);
                    try writeAllFd(fd, zero_page[0..take]);
                    hasher.update(zero_page[0..take]);
                    pad_rem -= take;
                }
            }
        } else {
            var elems: usize = 1;
            for (0..p.rank) |d| elems *= p.shape[d];
            data_bytes = elems * @sizeOf(u16);
            blob_bytes = try page.alignUp(@intCast(data_bytes));

            const float_dt: quant.FloatDType = if (p.dtype == .bf16) .bf16 else .f16;
            var u16_table: [257]u16 = undefined;
            for (&u16_table) |*v| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                const u = @as(f32, @floatFromInt(rng & 0xFFFF)) / 65535.0;
                const f = if (p.kind == .norm) (0.95 + 0.1 * u) else ((u * 2.0 - 1.0) * p.scale_hint);
                v.* = quant.f32ToFloatBits(float_dt, f);
            }
            const u16_chunk: []u16 = @alignCast(std.mem.bytesAsSlice(u16, chunk_buf));
            var rem_elems = elems;
            var phase: usize = 0;
            while (rem_elems > 0) {
                const take_elems = @min(rem_elems, u16_chunk.len);
                for (0..take_elems) |i| {
                    u16_chunk[i] = u16_table[phase];
                    phase += 1;
                    if (phase == u16_table.len) phase = 0;
                }
                const bytes_slice = std.mem.sliceAsBytes(u16_chunk[0..take_elems]);
                try writeAllFd(fd, bytes_slice);
                hasher.update(bytes_slice);
                rem_elems -= take_elems;
            }
            if (blob_bytes > data_bytes) {
                var pad_rem: usize = @intCast(blob_bytes - data_bytes);
                while (pad_rem > 0) {
                    const take = @min(pad_rem, zero_page.len);
                    try writeAllFd(fd, zero_page[0..take]);
                    hasher.update(zero_page[0..take]);
                    pad_rem -= take;
                }
            }
        }

        var entry = amf.TensorEntry.zeroed(std.mem.sliceTo(&p.name, 0), p.kind, p.dtype);
        entry.quant_bits = p.quant_bits;
        entry.rank = p.rank;
        entry.group_size = p.group_size;
        entry.layer = p.layer;
        entry.expert = p.expert;
        entry.shape = p.shape;
        entry.blob_offset = cursor;
        entry.blob_bytes = blob_bytes;
        entry.data_bytes = data_bytes;
        entry.params_offset = params_offset;
        entry.params_bytes = params_bytes;
        entry.blob_crc32 = hasher.final();
        entries[idx] = entry;
        cursor += blob_bytes;
    }

    const dir_slice = std.mem.sliceAsBytes(entries);
    const dir_crc = std.hash.Crc32.hash(dir_slice);

    var hdr: amf.Header = .{
        .magic = amf.MAGIC,
        .version = amf.FORMAT_VERSION,
        .flags = 0,
        .page_size = page.APPLE_PAGE_SIZE,
        .checksum_algo = amf.CHECKSUM_CRC32_IEEE,
        .tensor_count = @intCast(entries.len),
        .reserved0 = 0,
        .directory_offset = dir_offset,
        .directory_bytes = dir_bytes,
        .directory_crc32 = dir_crc,
        .header_crc32 = 0,
        .model_id = @splat(0),
        .reserved1 = 0,
    };
    const mid = cfg.arch.label();
    @memcpy(hdr.model_id[0..mid.len], mid);
    hdr.header_crc32 = amf.computeHeaderCrc32(&hdr);

    if (std.c.lseek(fd, 0, std.c.SEEK.SET) < 0) return error.SeekFailed;
    var hdr_page: [page.APPLE_PAGE_SIZE]u8 = @splat(0);
    @memcpy(hdr_page[0..@sizeOf(amf.Header)], std.mem.asBytes(&hdr));
    try writeAllFd(fd, &hdr_page);

    if (std.c.lseek(fd, @intCast(dir_offset), std.c.SEEK.SET) < 0) return error.SeekFailed;
    try writeAllFd(fd, dir_slice);
    if (dir_bytes > dir_slice.len) {
        var pad_rem = dir_bytes - dir_slice.len;
        while (pad_rem > 0) {
            const take = @min(pad_rem, zero_page.len);
            try writeAllFd(fd, zero_page[0..take]);
            pad_rem -= take;
        }
    }
}

pub const DecodeBenchOptions = struct {
    label: []const u8,
    /// Full target layer count for linear layer-body scaling (e.g. 48 for Qwen3-30B-A3B, 40 for Qwen3-14B).
    scale_layers: u32,
    prefill_tokens: u32 = 511,
    warmup_steps: u32 = 4,
    decode_steps: u32 = 16,
    max_seq_len: u32 = 576,
    verify_crcs: bool = true,
    budget_override: ?budget_mod.Budget = null,
    cold_experts_per_layer: u32 = 0,
    heat_profile_json: ?[]const u8 = null,
    cold_slot_count: u32 = 64,
    io_backend: aio.IoBackend = .auto,
    enable_ane_predictor: bool = true,
    ane_predictor_path: ?[:0]const u8 = null,
    prefill_mode: qwen3.PrefillMode = .auto,
    enable_hybrid_prefill: bool = false,
    kv_retire_q8_after_chunks: u32 = 0,
    gpu_prefill_mode: qwen3.GpuPrefillMode = .wide,
    strict_live_ram: bool = false,
    prefill_backend_mode: dequant.PrefillBackendMode = .auto,
    strict_nax: bool = false,
    bus_bandwidth_gbs_override: ?f64 = null,
    cold_expert_min_weight: f32 = 0.0,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const DecodeBenchResult = struct {
    label_buf: [64]u8,
    label_len: usize,
    arch: qwen3.ModelArch,
    quant_bits: ?quant.QuantBits,
    default_float_dtype: quant.FloatDType = .bf16,
    gpu_prefill_mode: qwen3.GpuPrefillMode = .wide,
    spec_bus_gbs: f64 = M4_BUS_BANDWIDTH_GBS,
    empirical_stream_gbs: f64 = M4_EMPIRICAL_STREAM_GBS,
    measured_layers: u32,
    scale_layers: u32,
    prefill_tokens: u32 = 0,
    prefill_ns: u64 = 0,
    aliased_scratch_saved_bytes: usize = 0,
    canary_us: f64 = 0.0,
    seq_len: u32,
    decode_steps: u32,
    shard_count: usize,
    wired_bytes: u64,
    load_ms: f64,
    full_step_ns: u64,
    layers_only_ns: u64,
    measured_bytes_per_tok: u64,
    extrapolated_bytes_per_tok: u64,
    cold_stats: ?qwen3.ColdExpertStats = null,
    retired_kv_chunks: u32 = 0,
    kv_retire_events: u64 = 0,
    active_kv_wired_bytes: u64 = 0,
    retired_kv_wired_bytes: u64 = 0,
    heap_delta: vmstat.HeapDelta,
    swapouts_delta: u64,
    pageouts_delta: u64,
    process_swap_passed: bool = true,

    pub fn label(self: *const DecodeBenchResult) []const u8 {
        return self.label_buf[0..self.label_len];
    }

    pub fn precisionLabel(self: DecodeBenchResult) []const u8 {
        if (self.quant_bits) |qb| {
            return switch (qb) {
                .q2 => "q2",
                .q3 => "q3",
                .q4 => "q4",
            };
        }
        return switch (self.default_float_dtype) {
            .f16 => "f16",
            .bf16 => "bf16",
        };
    }

    pub fn measuredMsPerTok(self: DecodeBenchResult) f64 {
        if (self.decode_steps == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.full_step_ns)) / @as(f64, @floatFromInt(self.decode_steps))) / 1_000_000.0;
    }

    pub fn measuredPerLayerMs(self: DecodeBenchResult) f64 {
        if (self.decode_steps == 0 or self.measured_layers == 0) return 0.0;
        const body_ms = (@as(f64, @floatFromInt(self.layers_only_ns)) / @as(f64, @floatFromInt(self.decode_steps))) / 1_000_000.0;
        return body_ms / @as(f64, @floatFromInt(self.measured_layers));
    }

    pub fn measuredHeadMs(self: DecodeBenchResult) f64 {
        const body_ms = self.measuredPerLayerMs() * @as(f64, @floatFromInt(self.measured_layers));
        const full_ms = self.measuredMsPerTok();
        return if (full_ms > body_ms) full_ms - body_ms else 0.0;
    }

    pub fn measuredTokPerS(self: DecodeBenchResult) f64 {
        const ms = self.measuredMsPerTok();
        return if (ms > 0.0) 1000.0 / ms else 0.0;
    }

    pub fn measuredEffectiveGbs(self: DecodeBenchResult) f64 {
        const ns_per_tok = self.measuredMsPerTok() * 1_000_000.0;
        return if (ns_per_tok > 0.0) @as(f64, @floatFromInt(self.measured_bytes_per_tok)) / ns_per_tok else 0.0;
    }

    /// Linear layer scaling: `scale_layers * measured_per_layer_ms + measured_head_ms`.
    pub fn extrapolatedMsPerTok(self: DecodeBenchResult) f64 {
        return @as(f64, @floatFromInt(self.scale_layers)) * self.measuredPerLayerMs() + self.measuredHeadMs();
    }

    pub fn extrapolatedTokPerS(self: DecodeBenchResult) f64 {
        const ms = self.extrapolatedMsPerTok();
        return if (ms > 0.0) 1000.0 / ms else 0.0;
    }

    pub fn extrapolatedEffectiveGbs(self: DecodeBenchResult) f64 {
        const ns_per_tok = self.extrapolatedMsPerTok() * 1_000_000.0;
        return if (ns_per_tok > 0.0) @as(f64, @floatFromInt(self.extrapolated_bytes_per_tok)) / ns_per_tok else 0.0;
    }

    pub fn write(self: *const DecodeBenchResult, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\decode_bench.target              {s}
            \\decode_bench.arch                {s} ({s})
            \\decode_bench.gpu_prefill_mode    {s}
            \\decode_bench.seq_len             {d}
            \\decode_bench.shards              {d}
            \\decode_bench.wired_mib           {d}
            \\decode_bench.aliased_saved_mib   {d:.2}
            \\decode_bench.canary_us           {d:.1}
            \\decode_bench.load_ms             {d:.1}
            \\decode_bench.prefill_tokens      {d}
            \\decode_bench.prefill_ms          {d:.3}
            \\decode_bench.prefill_tok_per_s   {d:.2}
            \\decode_bench.measured_layers     {d}
            \\decode_bench.measured_ms_per_tok {d:.3}
            \\decode_bench.measured_tok_per_s  {d:.2}
            \\decode_bench.measured_layer_ms   {d:.3}
            \\decode_bench.measured_head_ms    {d:.3}
            \\decode_bench.measured_bytes_tok  {d}
            \\
        , .{
            self.label(),
            self.arch.label(),
            self.precisionLabel(),
            self.gpu_prefill_mode.label(),
            self.seq_len,
            self.shard_count,
            self.wired_bytes >> 20,
            @as(f64, @floatFromInt(self.aliased_scratch_saved_bytes)) / (1024.0 * 1024.0),
            self.canary_us,
            self.load_ms,
            self.prefill_tokens,
            @as(f64, @floatFromInt(self.prefill_ns)) / 1_000_000.0,
            if (self.prefill_ns > 0) @as(f64, @floatFromInt(self.prefill_tokens)) * 1_000_000_000.0 / @as(f64, @floatFromInt(self.prefill_ns)) else 0.0,
            self.measured_layers,
            self.measuredMsPerTok(),
            self.measuredTokPerS(),
            self.measuredPerLayerMs(),
            self.measuredHeadMs(),
            self.measured_bytes_per_tok,
        });
        try out.print(
            \\decode_bench.bus_denominators    spec={d:.1} GB/s, empirical_stream={d:.1} GB/s
            \\decode_bench.measured_beta_gbs   {d:.2} ({d:.1}% bus)
            \\decode_bench.measured_bus_pct    spec={d:.1}%, empirical_stream={d:.1}%
            \\decode_bench.scaled_layers       {d} (linear: {d} * layer_ms + head_ms)
            \\decode_bench.scaled_ms_per_tok   {d:.3}
            \\decode_bench.scaled_tok_per_s    {d:.2}
            \\decode_bench.scaled_bytes_tok    {d}
            \\decode_bench.scaled_beta_gbs     {d:.2} ({d:.1}% bus)
            \\decode_bench.scaled_bus_pct      spec={d:.1}%, empirical_stream={d:.1}%
            \\decode_bench.malloc_blocks_delta {d}
            \\decode_bench.malloc_bytes_delta  {d}
            \\decode_bench.swapouts_delta      {d}
            \\decode_bench.pageouts_delta      {d}
            \\
        , .{
            self.spec_bus_gbs,
            self.empirical_stream_gbs,
            self.measuredEffectiveGbs(),
            busPctForDenominator(self.measuredEffectiveGbs(), self.spec_bus_gbs, M4_BUS_BANDWIDTH_GBS),
            busPctForDenominator(self.measuredEffectiveGbs(), self.spec_bus_gbs, M4_BUS_BANDWIDTH_GBS),
            busPctForDenominator(self.measuredEffectiveGbs(), self.empirical_stream_gbs, M4_EMPIRICAL_STREAM_GBS),
            self.scale_layers,
            self.scale_layers,
            self.extrapolatedMsPerTok(),
            self.extrapolatedTokPerS(),
            self.extrapolated_bytes_per_tok,
            self.extrapolatedEffectiveGbs(),
            busPctForDenominator(self.extrapolatedEffectiveGbs(), self.spec_bus_gbs, M4_BUS_BANDWIDTH_GBS),
            busPctForDenominator(self.extrapolatedEffectiveGbs(), self.spec_bus_gbs, M4_BUS_BANDWIDTH_GBS),
            busPctForDenominator(self.extrapolatedEffectiveGbs(), self.empirical_stream_gbs, M4_EMPIRICAL_STREAM_GBS),
            self.heap_delta.blocks_in_use,
            self.heap_delta.size_in_use,
            self.swapouts_delta,
            self.pageouts_delta,
        });
        if (self.cold_stats) |cs| {
            const ct = cs.cache_telemetry;
            try out.print(
                \\decode_bench.cold_experts        {d} (slots={d}, backend={s}, ane_pred={s})
                \\decode_bench.cold_hits           hot={d} cache={d} prefetch={d} sync_miss={d}
                \\decode_bench.cold_promotions     session={d} promoted_hits={d} probation_evict={d} skipped_min_w={d}
                \\decode_bench.cold_hit_rates      prefetch={d:.3} cold_total={d:.3} bytes_read={d} evictions={d}
                \\decode_bench.cold_unused_prefetched_resident {d}
                \\decode_bench.cold_acquire_wall_us {d:.1}
                \\
            , .{
                cs.total_cold_experts,
                cs.slot_count,
                cs.io_backend.label(),
                if (cs.ane_predictor_active) "on" else "off",
                ct.hot_hits,
                ct.cache_hits,
                ct.prefetch_hits,
                ct.sync_misses,
                ct.session_promotions,
                ct.promoted_hits,
                ct.probation_evictions,
                ct.cold_skipped_min_weight,
                ct.prefetchHitRate(),
                ct.coldHitRate(),
                ct.bytes_read,
                ct.evictions,
                ct.unused_prefetched_resident,
                ct.acquireWallUs(),
            });
        }
        if (self.retired_kv_chunks > 0 or self.kv_retire_events > 0) {
            try out.print(
                \\decode_bench.retired_kv_chunks   {d} (events={d})
                \\decode_bench.kv_wired_mib        active={d:.2} retired_q8={d:.2}
                \\
            , .{
                self.retired_kv_chunks,
                self.kv_retire_events,
                @as(f64, @floatFromInt(self.active_kv_wired_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(self.retired_kv_wired_bytes)) / (1024.0 * 1024.0),
            });
        }
    }
};

pub const DecodeBenchError = qwen3.LoadError || qwen3.StepError || vmstat.Error || vmstat.SwapError || SynthWriteError || error{InvalidConfig};

pub fn runDecodeBenchFromFile(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    cfg: qwen3.ModelConfig,
    opts: DecodeBenchOptions,
) DecodeBenchError!DecodeBenchResult {
    if (opts.decode_steps == 0 or opts.prefill_tokens + 1 >= opts.max_seq_len) return error.InvalidConfig;

    const load_t0 = try vmstat.nowNs();
    var model = try qwen3.Qwen3Model.loadFromFile(allocator, amf_path, cfg, .{
        .max_seq_len = opts.max_seq_len,
        .max_tree_nodes = if (opts.gpu_prefill_mode == .tree64) 64 else 16,
        .verify_crcs = opts.verify_crcs,
        .budget_override = opts.budget_override,
        .cold_experts_per_layer = opts.cold_experts_per_layer,
        .heat_profile_json = opts.heat_profile_json,
        .cold_slot_count = opts.cold_slot_count,
        .io_backend = opts.io_backend,
        .enable_ane_predictor = opts.enable_ane_predictor,
        .ane_predictor_path = opts.ane_predictor_path,
        .prefill_mode = opts.prefill_mode,
        .enable_hybrid_prefill = opts.enable_hybrid_prefill,
        .kv_retire_q8_after_chunks = opts.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = opts.gpu_prefill_mode,
        .strict_live_ram = opts.strict_live_ram,
        .prefill_backend_mode = opts.prefill_backend_mode,
        .strict_nax = opts.strict_nax,
        .bus_bandwidth_gbs_override = opts.bus_bandwidth_gbs_override,
        .cold_expert_min_weight = opts.cold_expert_min_weight,
    });
    defer model.deinit(allocator);
    const load_t1 = try vmstat.nowNs();

    const prompt_toks = try allocator.alloc(u32, opts.prefill_tokens);
    defer allocator.free(prompt_toks);
    for (0..opts.prefill_tokens) |p| {
        prompt_toks[p] = @intCast((p * 17 + 5) % cfg.vocab_size);
    }

    const vm_before = try vmstat.Snapshot.capture();

    // Timed batched prompt prefill (`wide` or `tree64`) populating real KV cache entries up to `prefill_tokens`.
    const pre_t0 = try vmstat.nowNs();
    var cur_tok: u32 = if (prompt_toks.len > 0)
        try model.prefillPrompt(prompt_toks, true)
    else
        17 % cfg.vocab_size;
    const pre_t1 = try vmstat.nowNs();

    // Warmup full decode steps at `pos = prefill_tokens` (seq_len = prefill_tokens + 1).
    const eval_pos: u32 = opts.prefill_tokens;
    for (0..opts.warmup_steps) |_| {
        cur_tok = try model.stepDecode(cur_tok, eval_pos);
    }

    model.resetColdTelemetry();

    // Timed steady-state full decode steps (`measured_layers` + final norm + lm_head + argmax).
    const heap_before = try vmstat.Snapshot.capture();
    const t_full_0 = try vmstat.nowNs();
    for (0..opts.decode_steps) |_| {
        cur_tok = try model.stepDecode(cur_tok, eval_pos);
    }
    const t_full_1 = try vmstat.nowNs();
    const heap_after = try vmstat.Snapshot.capture();
    const timed_cold_stats = model.coldStats();

    // Timed transformer-body-only steps at identical `seq_len` to separate `T_layer` from `T_head`.
    const t_body_0 = try vmstat.nowNs();
    for (0..opts.decode_steps) |i| {
        const tok: u32 = @intCast((cur_tok + @as(u32, @intCast(i * 13))) % cfg.vocab_size);
        try model.prefillToken(tok, eval_pos);
    }
    const t_body_1 = try vmstat.nowNs();

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, opts.swap_policy);

    const seq_len: u32 = eval_pos + 1;
    const measured_bytes = model.bytesPerDecodeToken(seq_len);
    const extrapolated_bytes = @as(u64, opts.scale_layers) * model.bytesPerLayerToken(seq_len) + model.bytesGlobalHead();

    var label_buf: [64]u8 = @splat(0);
    const copy_len = @min(opts.label.len, label_buf.len);
    @memcpy(label_buf[0..copy_len], opts.label[0..copy_len]);

    return .{
        .label_buf = label_buf,
        .label_len = copy_len,
        .arch = cfg.arch,
        .quant_bits = cfg.quant_bits,
        .default_float_dtype = cfg.default_float_dtype,
        .gpu_prefill_mode = opts.gpu_prefill_mode,
        .spec_bus_gbs = model.chip_profile.spec_bus_gbs,
        .empirical_stream_gbs = model.chip_profile.empirical_stream_gbs,
        .measured_layers = cfg.num_hidden_layers,
        .scale_layers = opts.scale_layers,
        .prefill_tokens = opts.prefill_tokens,
        .prefill_ns = pre_t1 - pre_t0,
        .aliased_scratch_saved_bytes = model.aliased_scratch_saved_bytes,
        .canary_us = if (model.canary_result) |cr| cr.elapsed_us else 0.0,
        .seq_len = seq_len,
        .decode_steps = opts.decode_steps,
        .shard_count = model.shardCount(),
        .wired_bytes = model.totalWiredBytes(),
        .load_ms = @as(f64, @floatFromInt(load_t1 - load_t0)) / 1_000_000.0,
        .full_step_ns = t_full_1 - t_full_0,
        .layers_only_ns = t_body_1 - t_body_0,
        .measured_bytes_per_tok = measured_bytes,
        .extrapolated_bytes_per_tok = extrapolated_bytes,
        .cold_stats = timed_cold_stats,
        .retired_kv_chunks = model.retiredKvChunks(),
        .kv_retire_events = model.kvRetireEvents(),
        .active_kv_wired_bytes = model.activeKvWiredBytes(),
        .retired_kv_wired_bytes = model.retiredKvWiredBytes(),
        .heap_delta = vmstat.heapDelta(heap_before, heap_after),
        .swapouts_delta = vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
        .pageouts_delta = vmstat.Snapshot.pageoutDelta(vm_before, vm_after),
        .process_swap_passed = vmstat.swapGatePassed(vm_before, vm_after, .process_tiered),
    };
}

pub const M2Report = struct {
    s1: attention.SpikeS1Report,
    g3: MoeBenchReport,
    g4: attention.GqaBenchReport,
    decode_moe: DecodeBenchResult,
    decode_dense: DecodeBenchResult,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn deinit(self: *M2Report, allocator: std.mem.Allocator) void {
        self.g3.deinit(allocator);
        self.g4.deinit(allocator);
    }

    pub fn write(self: *const M2Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.writeAll("\n");
        try self.s1.write(out);
        try out.writeAll("\n");
        try self.g3.write(out);
        try out.writeAll("\n");
        try self.g4.write(out);
        try out.writeAll("\nM2 End-to-End Greedy Decode from .amf (Primary & Secondary Targets)\n");
        try self.decode_moe.write(out);
        try out.writeAll("\n");
        try self.decode_dense.write(out);
        try out.print(
            \\
            \\M2 Overall Swap Check
            \\m2.bus_denominators              spec={d:.1} GB/s, empirical_stream={d:.1} GB/s
            \\m2.swap.status                   ok
            \\m2.swap.swapouts_delta           {d}
            \\m2.swap.pageouts_delta           {d}
            \\m2.swap.used_mib                 {d}
            \\
        , .{
            self.decode_moe.spec_bus_gbs,
            self.decode_moe.empirical_stream_gbs,
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
            self.vm_after.swap_used_bytes >> 20,
        });
    }
};

pub const M2BenchError = attention.BenchError || MoeBenchError || DecodeBenchError;

fn tempDirPrefix() []const u8 {
    if (std.c.getenv("TMPDIR")) |raw| {
        var slice: []const u8 = std.mem.sliceTo(raw, 0);
        while (slice.len > 1 and slice[slice.len - 1] == '/') {
            slice = slice[0 .. slice.len - 1];
        }
        if (slice.len > 0) return slice;
    }
    return "/tmp";
}

/// Runs the complete M2 benchmark suite: Spike S1, G3 MoE deduplicated FFN,
/// G4 GQA KV-tile decode attention, and end-to-end `.amf` greedy decode on
/// real 4-layer Qwen3-30B-A3B-3bit (scaled to 48L) and Qwen3-14B-4bit (scaled to 40L).
pub fn runM2(allocator: std.mem.Allocator) M2BenchError!M2Report {
    const vm_before = try vmstat.Snapshot.capture();

    const s1 = try attention.runSpikeS1(allocator, .{});
    var g3 = try runMoeBench(allocator, .{});
    errdefer g3.deinit(allocator);
    var g4 = try attention.runGqaBench(allocator, .{});
    errdefer g4.deinit(allocator);

    const pid = std.c.getpid();
    const tmp_dir = tempDirPrefix();
    var moe_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const moe_raw = std.fmt.bufPrint(moe_path_buf[0 .. moe_path_buf.len - 1], "{s}/aminfer-m2-moe-{d}.amf", .{ tmp_dir, pid }) catch unreachable;
    moe_path_buf[moe_raw.len] = 0;
    const moe_path: [:0]const u8 = moe_path_buf[0..moe_raw.len :0];

    const moe_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .vocab_size = 151936,
        .hidden_size = 2048,
        .num_hidden_layers = 4,
        .num_attention_heads = 32,
        .num_key_value_heads = 4,
        .head_dim = 128,
        .moe_intermediate_size = 768,
        .num_experts = 128,
        .num_experts_per_tok = 8,
        .norm_topk_prob = true,
    };
    try writeSyntheticQwen3AmfFile(allocator, moe_path, moe_cfg, 30);
    defer _ = std.c.unlink(moe_path.ptr);
    const decode_moe = try runDecodeBenchFromFile(allocator, moe_path, moe_cfg, .{
        .label = "qwen3-30b-a3b-3bit",
        .scale_layers = 48,
        .prefill_tokens = 511,
        .warmup_steps = 4,
        .decode_steps = 16,
        .max_seq_len = 576,
        .verify_crcs = true,
    });

    var dense_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dense_raw = std.fmt.bufPrint(dense_path_buf[0 .. dense_path_buf.len - 1], "{s}/aminfer-m2-dense-{d}.amf", .{ tmp_dir, pid }) catch unreachable;
    dense_path_buf[dense_raw.len] = 0;
    const dense_path: [:0]const u8 = dense_path_buf[0..dense_raw.len :0];

    const dense_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .vocab_size = 151936,
        .hidden_size = 5120,
        .num_hidden_layers = 4,
        .num_attention_heads = 40,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .intermediate_size = 17408,
    };
    try writeSyntheticQwen3AmfFile(allocator, dense_path, dense_cfg, 14);
    defer _ = std.c.unlink(dense_path.ptr);
    const decode_dense = try runDecodeBenchFromFile(allocator, dense_path, dense_cfg, .{
        .label = "qwen3-14b-4bit",
        .scale_layers = 40,
        .prefill_tokens = 511,
        .warmup_steps = 4,
        .decode_steps = 16,
        .max_seq_len = 576,
        .verify_crcs = true,
    });

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, vmstat.defaultBenchPolicy());

    return .{
        .s1 = s1,
        .g3 = g3,
        .g4 = g4,
        .decode_moe = decode_moe,
        .decode_dense = decode_dense,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

// ---------------------------------------------------------------------------
// M2.5 Native FP16 / BF16 GEMV & GEMM Bandwidth Calibration + BF16 Decode
// ---------------------------------------------------------------------------

pub const DenseKernelKind = enum {
    gemv_f16,
    gemv_bf16,
    gemm_f16,
    gemm_bf16,

    pub fn floatDType(self: DenseKernelKind) quant.FloatDType {
        return switch (self) {
            .gemv_f16, .gemm_f16 => .f16,
            .gemv_bf16, .gemm_bf16 => .bf16,
        };
    }

    pub fn isGemv(self: DenseKernelKind) bool {
        return switch (self) {
            .gemv_f16, .gemv_bf16 => true,
            .gemm_f16, .gemm_bf16 => false,
        };
    }

    pub fn label(self: DenseKernelKind) []const u8 {
        return switch (self) {
            .gemv_f16 => "gemv_f16",
            .gemv_bf16 => "gemv_bf16",
            .gemm_f16 => "gemm_f16",
            .gemm_bf16 => "gemm_bf16",
        };
    }
};

pub const DenseCase = struct {
    kind: DenseKernelKind,
    m: u32,
    n: u32,
    k: u32,
};

pub const DEFAULT_M25_CASES = [_]DenseCase{
    // M=1 decode GEMV calibration (f16)
    .{ .kind = .gemv_f16, .m = 1, .n = 2048, .k = 2048 },
    .{ .kind = .gemv_f16, .m = 1, .n = 6144, .k = 2048 },
    .{ .kind = .gemv_f16, .m = 1, .n = 2048, .k = 768 },
    .{ .kind = .gemv_f16, .m = 1, .n = 4096, .k = 4096 },
    // M=1 decode GEMV calibration (bf16)
    .{ .kind = .gemv_bf16, .m = 1, .n = 2048, .k = 2048 },
    .{ .kind = .gemv_bf16, .m = 1, .n = 6144, .k = 2048 },
    .{ .kind = .gemv_bf16, .m = 1, .n = 2048, .k = 768 },
    .{ .kind = .gemv_bf16, .m = 1, .n = 4096, .k = 4096 },
    // M=16 and M=64 speculative/prefill GEMM calibration (f16)
    .{ .kind = .gemm_f16, .m = 16, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_f16, .m = 16, .n = 4096, .k = 4096 },
    .{ .kind = .gemm_f16, .m = 64, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_f16, .m = 64, .n = 4096, .k = 4096 },
    // M=16 and M=64 speculative/prefill GEMM calibration (bf16)
    .{ .kind = .gemm_bf16, .m = 16, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_bf16, .m = 16, .n = 4096, .k = 4096 },
    .{ .kind = .gemm_bf16, .m = 64, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_bf16, .m = 64, .n = 4096, .k = 4096 },
};

pub const DenseBenchConfig = struct {
    cases: []const DenseCase = &DEFAULT_M25_CASES,
    /// Rotating weight pool size (>= 64 MiB per shape so even 32 MiB 4096x4096
    /// matrices rotate past M4 L2/SLC). Set to 0 in unit smoke tests.
    min_working_set_bytes: usize = 96 * 1024 * 1024,
    dvfs_warmup_batches: u32 = 16,
    warmup_batches: u32 = 4,
    gemv_timed_batches: u32 = 8,
    gemv_dispatches_per_batch: u32 = 16,
    gemm_timed_batches: u32 = 4,
    gemm_dispatches_per_batch: u32 = 16,
    timeout_ms: u64 = 30_000,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const DenseCaseResult = struct {
    case: DenseCase,
    bytes_per_dispatch: u64,
    dispatches: u64,
    weight_slots: usize,
    elapsed_ns: u64,
    spec_bus_gbs: f64 = M4_BUS_BANDWIDTH_GBS,

    pub fn latencyUs(self: DenseCaseResult) f64 {
        if (self.dispatches == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.elapsed_ns)) / @as(f64, @floatFromInt(self.dispatches))) / 1000.0;
    }

    pub fn effectiveBandwidthGbs(self: DenseCaseResult) f64 {
        if (self.elapsed_ns == 0) return 0.0;
        const total_bytes = @as(f64, @floatFromInt(self.bytes_per_dispatch)) * @as(f64, @floatFromInt(self.dispatches));
        return total_bytes / @as(f64, @floatFromInt(self.elapsed_ns));
    }

    pub fn busUtilizationPct(self: DenseCaseResult) f64 {
        const bus = if (std.math.isFinite(self.spec_bus_gbs) and self.spec_bus_gbs > 0.0)
            self.spec_bus_gbs
        else
            M4_BUS_BANDWIDTH_GBS;
        return (self.effectiveBandwidthGbs() / bus) * 100.0;
    }

    pub fn effectiveTflops(self: DenseCaseResult) f64 {
        if (self.elapsed_ns == 0) return 0.0;
        const flops = 2.0 * @as(f64, @floatFromInt(self.case.m)) *
            @as(f64, @floatFromInt(self.case.n)) *
            @as(f64, @floatFromInt(self.case.k)) *
            @as(f64, @floatFromInt(self.dispatches));
        // flops / elapsed_ns = GFLOP/s; divide by 1000 for TFLOP/s.
        return (flops / @as(f64, @floatFromInt(self.elapsed_ns))) / 1000.0;
    }
};

pub const DenseBenchReport = struct {
    wired_budget_bytes: u64,
    arena_bytes: u64,
    spec_bus_gbs: f64 = M4_BUS_BANDWIDTH_GBS,
    results: []DenseCaseResult,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn deinit(self: *DenseBenchReport, allocator: std.mem.Allocator) void {
        allocator.free(self.results);
        self.results = &.{};
    }

    pub fn write(self: *const DenseBenchReport, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\M2.5 Native FP16 / BF16 GEMV & GEMM Bandwidth Calibration
            \\m25.wired_budget_mib             {d}
            \\m25.arena_mib                    {d}
            \\kernel     shape              bytes/disp   slots   latency(us)   beta(GB/s)   bus(%)   tflops
            \\
        , .{
            self.wired_budget_bytes >> 20,
            self.arena_bytes >> 20,
        });
        for (self.results) |res| {
            var shape_buf: [40]u8 = undefined;
            const shape = std.fmt.bufPrint(&shape_buf, "{d}x{d}x{d}", .{
                res.case.m,
                res.case.n,
                res.case.k,
            }) catch unreachable;
            try out.print(
                \\{s: <10} {s: <18} {d: >10}   {d: >5}   {d: >11.2}   {d: >10.2}   {d: >6.1}   {d: >6.3}
                \\
            , .{
                res.case.kind.label(),
                shape,
                res.bytes_per_dispatch,
                res.weight_slots,
                res.latencyUs(),
                res.effectiveBandwidthGbs(),
                res.busUtilizationPct(),
                res.effectiveTflops(),
            });
        }
        try out.print(
            \\m25.dense.swapouts_delta         {d}
            \\m25.dense.pageouts_delta         {d}
            \\
        , .{
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

const DenseCaseLayout = struct {
    w_bytes: usize,
    x_bytes: usize,
    y_bytes: usize,
    bytes_per_dispatch: u64,
};

fn computeDenseCaseLayout(case: DenseCase) (quant.ShapeError || error{InvalidConfig})!DenseCaseLayout {
    if (case.m == 0 or case.n == 0 or case.k == 0) return error.ZeroDimension;
    if (case.kind.isGemv() and case.m != 1) return error.InvalidConfig;

    const w_elems = std.math.mul(usize, case.n, case.k) catch return error.Overflow;
    const w_bytes = std.math.mul(usize, w_elems, @sizeOf(u16)) catch return error.Overflow;
    const x_elems = std.math.mul(usize, case.m, case.k) catch return error.Overflow;
    const x_bytes = std.math.mul(usize, x_elems, @sizeOf(f16)) catch return error.Overflow;
    const y_elems = std.math.mul(usize, case.m, case.n) catch return error.Overflow;
    const y_bytes = std.math.mul(usize, y_elems, @sizeOf(f16)) catch return error.Overflow;

    const wx = std.math.add(u64, w_bytes, x_bytes) catch return error.Overflow;
    const total = std.math.add(u64, wx, y_bytes) catch return error.Overflow;
    return .{
        .w_bytes = w_bytes,
        .x_bytes = x_bytes,
        .y_bytes = y_bytes,
        .bytes_per_dispatch = total,
    };
}

/// Computes the algorithmic minimum bytes transferred per native FP16/BF16 dispatch
/// (`weight + x + y`).
pub fn denseBytesMovedPerDispatch(case: DenseCase) (quant.ShapeError || error{InvalidConfig})!u64 {
    return (try computeDenseCaseLayout(case)).bytes_per_dispatch;
}

fn fillDenseWeightPool(weight_pool: []u8, dtype: quant.FloatDType) void {
    var table: [257]u16 = undefined;
    var state: u64 = 0xD1B5_4A32_D192_ED03 ^ @as(u64, @backingInt(dtype));
    for (&table) |*v| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        const u = @as(f32, @floatFromInt(state & 0xFFFF)) / 65535.0;
        const f = (u * 2.0 - 1.0) * 0.03125;
        v.* = quant.f32ToFloatBits(dtype, f);
    }
    const words: []u16 = @alignCast(std.mem.bytesAsSlice(u16, weight_pool));
    var phase: usize = 0;
    for (words) |*w| {
        w.* = table[phase];
        phase += 1;
        if (phase == table.len) phase = 0;
    }
}

/// Executes M2.5 native FP16 / BF16 GEMV and GEMM bandwidth calibration over a
/// single `Budget`-checked, zero-copy `WiredArena`, enforcing zero swapouts.
pub fn runDenseBench(allocator: std.mem.Allocator, config: DenseBenchConfig) Error!DenseBenchReport {
    if (config.gemv_timed_batches == 0 or
        config.gemv_dispatches_per_batch == 0 or
        config.gemv_dispatches_per_batch > MAX_DISPATCHES_PER_FRAME or
        config.gemm_timed_batches == 0 or
        config.gemm_dispatches_per_batch == 0 or
        config.gemm_dispatches_per_batch > MAX_DISPATCHES_PER_FRAME)
    {
        return error.InvalidConfig;
    }

    var max_w_stride: usize = 64;
    var max_x_bytes: usize = 64;
    var max_y_bytes: usize = 64;
    for (config.cases) |case| {
        const layout = try computeDenseCaseLayout(case);
        max_w_stride = @max(max_w_stride, amf.align64(layout.w_bytes));
        max_x_bytes = @max(max_x_bytes, amf.align64(layout.x_bytes));
        max_y_bytes = @max(max_y_bytes, amf.align64(layout.y_bytes));
    }

    const weight_pool_bytes = amf.align64(@max(max_w_stride, config.min_working_set_bytes));
    const raw_arena_bytes = weight_pool_bytes + max_x_bytes + max_y_bytes + 4 * page.APPLE_PAGE_SIZE;
    const arena_bytes = try page.alignUp(raw_arena_bytes);

    const facts = try sysinfo.Facts.read();
    const device = try metal.Device.open();
    defer device.close();
    const info = try device.info();
    const host_profile = chip_profile_mod.ChipProfile.resolve(facts, info.name(), info.appleGpuFamily(), null);
    const wired_budget = budget_mod.Budget.fromHost(facts, info, .{});

    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const pipes = try dequant.DequantPipelines.init(device, library);
    defer pipes.close();

    const results = try allocator.alloc(DenseCaseResult, config.cases.len);
    errdefer allocator.free(results);

    const vm_before = try vmstat.Snapshot.capture();

    var arena = try arena_mod.WiredArena.init(arena_bytes, wired_budget);
    defer arena.deinit();

    const weight_pool = try arena.allocAligned(weight_pool_bytes, 64);
    const x_raw = try arena.allocAligned(max_x_bytes, 64);
    const y_raw = try arena.allocAligned(max_y_bytes, 64);

    const x_table = [_]f16{
        @floatCast(0.03125),
        @floatCast(-0.015625),
        @floatCast(0.046875),
        @floatCast(-0.03125),
        @floatCast(0.015625),
        @floatCast(-0.046875),
        @floatCast(0.0625),
        @floatCast(-0.0625),
    };
    const x_slice: []f16 = @alignCast(std.mem.bytesAsSlice(f16, x_raw));
    for (x_slice, 0..) |*v, i| v.* = x_table[i & 7];
    @memset(y_raw, 0);

    const w_base_off: u64 = arena.offsetOf(weight_pool.ptr);
    const x_off: u64 = arena.offsetOf(x_raw.ptr);
    const y_off: u64 = arena.offsetOf(y_raw.ptr);
    const y_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, y_raw));

    const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
    defer gpu_buf.close();

    var compute = try metal.Compute.initWithFrames(device, 2);
    defer compute.close();
    try compute.makeResident(&.{gpu_buf});

    var filled_dtype: ?quant.FloatDType = null;
    for (config.cases, 0..) |case, case_idx| {
        const dt = case.kind.floatDType();
        if (filled_dtype != dt) {
            fillDenseWeightPool(weight_pool, dt);
            filled_dtype = dt;
        }
        const layout = try computeDenseCaseLayout(case);
        const w_stride = amf.align64(layout.w_bytes);
        const num_slots: usize = @max(@as(usize, 1), weight_pool_bytes / w_stride);

        const timed_batches = if (case.kind.isGemv()) config.gemv_timed_batches else config.gemm_timed_batches;
        const dispatches_per_batch = if (case.kind.isGemv()) config.gemv_dispatches_per_batch else config.gemm_dispatches_per_batch;

        var slot_cursor: usize = 0;
        const warmups = config.warmup_batches + if (case_idx == 0) config.dvfs_warmup_batches else 0;
        var warmup_sig: u64 = 0;
        for (0..warmups) |_| {
            var frame = try compute.beginFrame(config.timeout_ms);
            errdefer frame.abort();
            for (0..dispatches_per_batch) |d| {
                const slot = slot_cursor % num_slots;
                slot_cursor += 1;
                const w_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = w_base_off + @as(u64, slot) * w_stride };
                if (case.kind.isGemv()) {
                    try pipes.encodeDenseGemv(&frame, dt, .{
                        .x = .{ .buffer = gpu_buf, .offset = x_off },
                        .weight = w_bind,
                        .y = .{ .buffer = gpu_buf, .offset = y_off },
                        .n = case.n,
                        .k = case.k,
                    }, d > 0);
                } else {
                    try pipes.encodeDenseGemm(&frame, dt, .{
                        .x = .{ .buffer = gpu_buf, .offset = x_off },
                        .weight = w_bind,
                        .y = .{ .buffer = gpu_buf, .offset = y_off },
                        .m = case.m,
                        .n = case.n,
                        .k = case.k,
                    }, d > 0);
                }
            }
            warmup_sig = try frame.commit();
        }
        if (warmup_sig != 0) try compute.wait(warmup_sig, config.timeout_ms);

        var last_sig: u64 = 0;
        const t0 = try vmstat.nowNs();
        for (0..timed_batches) |_| {
            var frame = try compute.beginFrame(config.timeout_ms);
            errdefer frame.abort();
            for (0..dispatches_per_batch) |d| {
                const slot = slot_cursor % num_slots;
                slot_cursor += 1;
                const w_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = w_base_off + @as(u64, slot) * w_stride };
                if (case.kind.isGemv()) {
                    try pipes.encodeDenseGemv(&frame, dt, .{
                        .x = .{ .buffer = gpu_buf, .offset = x_off },
                        .weight = w_bind,
                        .y = .{ .buffer = gpu_buf, .offset = y_off },
                        .n = case.n,
                        .k = case.k,
                    }, d > 0);
                } else {
                    try pipes.encodeDenseGemm(&frame, dt, .{
                        .x = .{ .buffer = gpu_buf, .offset = x_off },
                        .weight = w_bind,
                        .y = .{ .buffer = gpu_buf, .offset = y_off },
                        .m = case.m,
                        .n = case.n,
                        .k = case.k,
                    }, d > 0);
                }
            }
            last_sig = try frame.commit();
        }
        try compute.wait(last_sig, config.timeout_ms);
        const t1 = try vmstat.nowNs();

        const y_count: usize = @as(usize, case.m) * case.n;
        if (!std.math.isFinite(y_f16[0]) or !std.math.isFinite(y_f16[y_count - 1])) {
            return error.NonFiniteOutput;
        }

        results[case_idx] = .{
            .case = case,
            .bytes_per_dispatch = layout.bytes_per_dispatch,
            .dispatches = @as(u64, timed_batches) * dispatches_per_batch,
            .weight_slots = num_slots,
            .elapsed_ns = t1 - t0,
            .spec_bus_gbs = host_profile.spec_bus_gbs,
        };
    }

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    return .{
        .wired_budget_bytes = wired_budget.limit_bytes,
        .arena_bytes = arena.capacity(),
        .spec_bus_gbs = host_profile.spec_bus_gbs,
        .results = results,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub const M25Report = struct {
    dense: DenseBenchReport,
    decode_bf16: DecodeBenchResult,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn deinit(self: *M25Report, allocator: std.mem.Allocator) void {
        self.dense.deinit(allocator);
    }

    pub fn write(self: *const M25Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.writeAll("\n");
        try self.dense.write(out);
        try out.writeAll("\nM2.5 Synthetic BF16 End-to-End Greedy Decode from .amf (Qwen3-0.6B Geometry)\n");
        try self.decode_bf16.write(out);
        try out.print(
            \\
            \\M2.5 Overall Swap Check
            \\m25.swap.status                  ok
            \\m25.swap.swapouts_delta          {d}
            \\m25.swap.pageouts_delta          {d}
            \\m25.swap.used_mib                {d}
            \\
        , .{
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
            self.vm_after.swap_used_bytes >> 20,
        });
    }
};

pub const M25BenchError = Error || DecodeBenchError;

/// Runs the M2.5 benchmark suite: native FP16 / BF16 GEMV & GEMM bandwidth
/// calibration across C9 shapes + synthetic BF16 end-to-end `.amf` greedy decode
/// (Qwen3-0.6B geometry, `tie_word_embeddings = true`, 4L scaled to 28L).
pub fn runM25(allocator: std.mem.Allocator) M25BenchError!M25Report {
    const vm_before = try vmstat.Snapshot.capture();

    var dense = try runDenseBench(allocator, .{});
    errdefer dense.deinit(allocator);

    const pid = std.c.getpid();
    const tmp_dir = tempDirPrefix();
    var bf16_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const bf16_raw = std.fmt.bufPrint(bf16_path_buf[0 .. bf16_path_buf.len - 1], "{s}/aminfer-m25-bf16-{d}.amf", .{ tmp_dir, pid }) catch unreachable;
    bf16_path_buf[bf16_raw.len] = 0;
    const bf16_path: [:0]const u8 = bf16_path_buf[0..bf16_raw.len :0];

    const bf16_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = null,
        .default_float_dtype = .bf16,
        .vocab_size = 151936,
        .hidden_size = 1024,
        .num_hidden_layers = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .intermediate_size = 3072,
        .tie_word_embeddings = true,
    };
    try writeSyntheticQwen3AmfFile(allocator, bf16_path, bf16_cfg, 6);
    defer _ = std.c.unlink(bf16_path.ptr);
    const decode_bf16 = try runDecodeBenchFromFile(allocator, bf16_path, bf16_cfg, .{
        .label = "qwen3-0.6b-bf16-synth",
        .scale_layers = 28,
        .prefill_tokens = 511,
        .warmup_steps = 4,
        .decode_steps = 16,
        .max_seq_len = 576,
        .verify_crcs = true,
    });

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, vmstat.defaultBenchPolicy());

    return .{
        .dense = dense,
        .decode_bf16 = decode_bf16,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

// ============================================================================
// M3 Speculative Decoding Benchmark Suite (Spikes S4/S5, L1 SAM, Synthetic E2E)
// ============================================================================

pub const SamLatencyResult = struct {
    context_tokens: u32,
    queries: u32,
    sam_arena_bytes: u64,
    append_us_per_tok: f64,
    query_active_us: f64,
    query_suffix_us: f64,
    max_query_us: f64,
    seed_hits: u32,
    mean_draft_len: f64,
    heap_delta: vmstat.HeapDelta,

    pub fn write(self: *const SamLatencyResult, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\L1 Suffix Automaton Latency (D1, target < 50.00 us)
            \\sam.context_tokens               {d}
            \\sam.arena_mib                    {d:.2}
            \\sam.append_us_per_tok            {d:.3}
            \\sam.query_active_us              {d:.3}
            \\sam.query_suffix_us              {d:.3}
            \\sam.max_query_us                 {d:.3}
            \\sam.queries                      {d}
            \\sam.seed_hits                    {d}
            \\sam.mean_draft_len               {d:.2}
            \\sam.malloc_blocks_delta          {d}
            \\sam.malloc_bytes_delta           {d}
            \\
        , .{
            self.context_tokens,
            @as(f64, @floatFromInt(self.sam_arena_bytes)) / (1024.0 * 1024.0),
            self.append_us_per_tok,
            self.query_active_us,
            self.query_suffix_us,
            self.max_query_us,
            self.queries,
            self.seed_hits,
            self.mean_draft_len,
            self.heap_delta.blocks_in_use,
            self.heap_delta.size_in_use,
        });
    }
};

pub const SpecSynthResult = struct {
    mode: draft_mod.DraftMode,
    effective_placement: draft_mod.Placement,
    lossless_match: bool,
    generated_tokens: u32,
    rounds: u64,
    mean_accept_len: f64,
    mean_drafted_nodes: f64,
    mean_verified_nodes: f64,
    mean_unique_experts_per_layer: f64,
    bytes_per_accepted_tok: f64,
    heap_delta: vmstat.HeapDelta,
    swapouts_delta: u64,
    process_swap_passed: bool = true,

    pub fn write(self: *const SpecSynthResult, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\Synthetic End-to-End Speculative Decode Check (MoE q3 + EAGLE-3 + L1 + D7)
            \\spec_synth.mode                  {s}
            \\spec_synth.placement             {s}
            \\spec_synth.lossless_match        {s}
            \\spec_synth.generated_tokens      {d}
            \\spec_synth.rounds                {d}
            \\spec_synth.mean_accept_len       {d:.3}
            \\spec_synth.drafted_nodes         {d:.2}
            \\spec_synth.verified_nodes        {d:.2}
            \\spec_synth.unique_experts_layer  {d:.2}
            \\spec_synth.bytes_per_acc_tok     {d:.0}
            \\spec_synth.malloc_blocks_delta   {d}
            \\spec_synth.malloc_bytes_delta    {d}
            \\spec_synth.swapouts_delta        {d}
            \\
        , .{
            self.mode.label(),
            self.effective_placement.label(),
            if (self.lossless_match) "yes" else "NO",
            self.generated_tokens,
            self.rounds,
            self.mean_accept_len,
            self.mean_drafted_nodes,
            self.mean_verified_nodes,
            self.mean_unique_experts_per_layer,
            self.bytes_per_accepted_tok,
            self.heap_delta.blocks_in_use,
            self.heap_delta.size_in_use,
            self.swapouts_delta,
        });
    }
};

pub const M3Config = struct {
    s4: attention.SpikeS4Config = .{},
    s5: moe.SpikeS5Config = .{},
    sam_context_tokens: u32 = 32_768,
    sam_queries: u32 = 10_000,
    synth_gen_tokens: u32 = 12,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M3Report = struct {
    s4: attention.SpikeS4Report,
    s5: moe.SpikeS5Report,
    sam: SamLatencyResult,
    synth_spec: SpecSynthResult,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn deinit(self: *M3Report, allocator: std.mem.Allocator) void {
        self.s5.deinit(allocator);
    }

    pub fn write(self: *const M3Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.writeAll("\n=== M3 Speculative Decoding & Placement Gate Benchmarks ===\n\n");
        try self.s4.write(out);
        try out.writeAll("\n");
        try self.s5.write(out);
        try out.writeAll("\n");
        try self.sam.write(out);
        try out.writeAll("\n");
        try self.synth_spec.write(out);
        try out.print(
            \\
            \\M3 Swap Check
            \\m3.swap.status                   ok
            \\m3.swap.swapouts_delta           {d}
            \\m3.swap.pageouts_delta           {d}
            \\
        , .{
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

pub const M3Error = error{
    LosslessMismatch,
} || attention.SpikeS4Error || moe.SpikeS5Error || sam_mod.InitError || sam_mod.AppendError ||
    qwen3.LoadError || qwen3.StepError || draft_mod.DraftLoadError ||
    engine_mod.InitError || engine_mod.RunError || vmstat.Error;

/// Benchmarks zero-allocation L1 `SuffixAutomaton` build and query latency at
/// `context_tokens` (default 32,768 tokens, target `< 50 us` per query).
pub fn runSamLatencyBench(context_tokens: u32, queries: u32) M3Error!SamLatencyResult {
    const facts = try sysinfo.Facts.read();
    const device = try metal.Device.open();
    defer device.close();
    const dev_info = try device.info();
    const host_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});

    const sam_bytes = try sam_mod.SuffixAutomaton.requiredBytes(context_tokens);
    const arena_bytes = try page.alignUp(sam_bytes);
    var sam_arena = try arena_mod.WiredArena.init(arena_bytes, host_budget);
    defer sam_arena.deinit();

    const backing = try sam_arena.allocAligned(sam_bytes, sam_mod.SuffixAutomaton.backing_alignment);
    var sam = try sam_mod.SuffixAutomaton.initFromBuffer(backing, context_tokens);

    // Build realistic code-like token stream: repeating 32-token blocks interspersed with unique tokens.
    const t_app0 = try vmstat.nowNs();
    var state: u64 = 0xD15E_A5E5_1234_5678;
    for (0..context_tokens) |idx| {
        const block_pos = idx & 63;
        const tok: u32 = if (block_pos < 24)
            100 + @as(u32, @intCast(block_pos)) + @as(u32, @intCast(((idx >> 6) & 3) * 32))
        else blk: {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            break :blk 1000 + @as(u32, @intCast(state % 50_000));
        };
        try sam.append(tok);
    }
    const t_app1 = try vmstat.nowNs();

    var out_buf: [16]u32 = undefined;
    var tail: [16]u32 = undefined;
    for (0..16) |k| tail[k] = 100 + @as(u32, @intCast(k));

    const heap_before = try vmstat.Snapshot.capture();
    var seed_hits: u32 = 0;
    var draft_len_sum: u64 = 0;
    var max_q_ns: u64 = 0;

    const t_act0 = try vmstat.nowNs();
    for (0..queries) |q_idx| {
        const q0 = try vmstat.nowNs();
        const r = sam.queryActive(16, &out_buf);
        const q1 = try vmstat.nowNs();
        if (q1 - q0 > max_q_ns) max_q_ns = q1 - q0;
        if (r.is_seed) seed_hits += 1;
        draft_len_sum += r.draft_len;
        std.mem.doNotOptimizeAway(out_buf[q_idx & 15]);
    }
    const t_act1 = try vmstat.nowNs();

    const t_suf0 = try vmstat.nowNs();
    for (0..queries) |q_idx| {
        tail[0] = 100 + @as(u32, @intCast((q_idx & 3) * 32));
        for (1..16) |k| tail[k] = tail[0] + @as(u32, @intCast(k));
        const q0 = try vmstat.nowNs();
        const r = sam.querySuffix(&tail, 16, &out_buf);
        const q1 = try vmstat.nowNs();
        if (q1 - q0 > max_q_ns) max_q_ns = q1 - q0;
        if (r.is_seed) seed_hits += 1;
        draft_len_sum += r.draft_len;
        std.mem.doNotOptimizeAway(out_buf[q_idx & 15]);
    }
    const t_suf1 = try vmstat.nowNs();
    const heap_after = try vmstat.Snapshot.capture();

    const total_q: f64 = @floatFromInt(@as(u64, queries) * 2);
    return .{
        .context_tokens = context_tokens,
        .queries = queries,
        .sam_arena_bytes = arena_bytes,
        .append_us_per_tok = (@as(f64, @floatFromInt(t_app1 - t_app0)) / @as(f64, @floatFromInt(context_tokens))) / 1000.0,
        .query_active_us = (@as(f64, @floatFromInt(t_act1 - t_act0)) / @as(f64, @floatFromInt(queries))) / 1000.0,
        .query_suffix_us = (@as(f64, @floatFromInt(t_suf1 - t_suf0)) / @as(f64, @floatFromInt(queries))) / 1000.0,
        .max_query_us = @as(f64, @floatFromInt(max_q_ns)) / 1000.0,
        .seed_hits = seed_hits,
        .mean_draft_len = @as(f64, @floatFromInt(draft_len_sum)) / total_q,
        .heap_delta = vmstat.heapDelta(heap_before, heap_after),
    };
}

/// Runs an in-memory synthetic MoE 3-bit + EAGLE-3 + L1 + D7 speculative decode
/// benchmark verifying 100% token identity vs `Qwen3Model.stepDecode` and zero swap.
pub fn runSpecSynthBench(allocator: std.mem.Allocator, gen_tokens: u32) M3Error!SpecSynthResult {
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .vocab_size = 64,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 64,
        .tie_word_embeddings = false,
        .norm_topk_prob = true,
    };
    const model_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
        .router_dtype = .f16,
        .expert_dtype = .q3_affine,
    }, 0x0003_5EC0);
    defer allocator.free(model_bytes);

    const dcfg: draft_mod.DraftConfig = .{
        .format = .eagle3,
        .vocab_size = cfg.vocab_size,
        .draft_vocab_size = 32,
        .hidden_size = cfg.hidden_size,
        .target_hidden_size = cfg.hidden_size,
        .num_hidden_layers = 1,
        .num_attention_heads = cfg.num_attention_heads,
        .num_key_value_heads = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .intermediate_size = 128,
        .rms_norm_eps = cfg.rms_norm_eps,
        .rope_theta = 10_000.0,
        .max_position_embeddings = 64,
        .norm_before_residual = true,
        .aux_layer_ids = qwen3.defaultEagle3AuxLayerIds(cfg.num_hidden_layers),
    };
    const draft_bytes = try draft_mod.buildSyntheticDraftAmfImage(allocator, dcfg, 0x0003_E300);
    defer allocator.free(draft_bytes);

    const prompt = [_]u32{ 3, 7, 11, 15, 19, 3, 7, 11, 15 };
    const n_gen: usize = @min(@as(usize, gen_tokens), 32);

    // Reference sequential greedy decode.
    var ref_model = try qwen3.Qwen3Model.loadFromBytes(allocator, model_bytes, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 16,
        .verify_crcs = true,
    });
    defer ref_model.deinit(allocator);

    var ref_out: [32]u32 = undefined;
    var pos: u32 = 0;
    for (prompt[0 .. prompt.len - 1]) |tok| {
        try ref_model.prefillToken(tok, pos);
        pos += 1;
    }
    var cur = try ref_model.stepDecode(prompt[prompt.len - 1], pos);
    pos += 1;
    ref_out[0] = cur;
    for (1..n_gen) |step| {
        cur = try ref_model.stepDecode(cur, pos);
        pos += 1;
        ref_out[step] = cur;
    }

    // Speculative decode (`EAGLE-3` + `L1` + `D7` + `.auto` placement).
    var spec_model = try qwen3.Qwen3Model.loadFromBytes(allocator, model_bytes, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 16,
        .max_tree_nodes = 16,
        .enable_feature_taps = true,
        .verify_crcs = true,
    });
    defer spec_model.deinit(allocator);

    var dh = try draft_mod.DraftHead.loadFromBytes(allocator, &spec_model, draft_bytes, dcfg, .{
        .placement = .auto,
        .max_seq_len = 64,
        .chunk_tokens = 16,
        .max_tree_slots = 16,
    });
    defer dh.deinit(allocator, &spec_model);

    var eng = try engine_mod.SpecEngine.init(allocator, &spec_model, &dh, .{
        .mode = .eagle3,
        .placement = .auto,
        .max_tree_nodes = 12,
        .max_draft_depth = 4,
        .branch_width = 2,
        .top_k_per_node = 3,
        .temperature = 0.0,
        .enable_pruning = true,
    });
    defer eng.deinit(allocator);

    const vm_before = try vmstat.Snapshot.capture();
    var spec_out: [32]u32 = undefined;
    spec_out[0] = try eng.prefill(&prompt, null);

    const heap_before = try vmstat.Snapshot.capture();
    var produced: usize = 1;
    while (produced < n_gen) {
        const rs = try eng.stepRound(null, spec_out[produced..n_gen]);
        produced += rs.emitted_count;
    }
    const heap_after = try vmstat.Snapshot.capture();
    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, vmstat.defaultBenchPolicy());

    const match = std.mem.eql(u32, ref_out[0..n_gen], spec_out[0..n_gen]);
    if (!match) return error.LosslessMismatch;

    return .{
        .mode = .eagle3,
        .effective_placement = eng.effectivePlacement(),
        .lossless_match = match,
        .generated_tokens = @intCast(n_gen),
        .rounds = eng.stats.rounds,
        .mean_accept_len = eng.stats.meanAcceptanceLength(),
        .mean_drafted_nodes = eng.stats.meanDraftedNodes(),
        .mean_verified_nodes = eng.stats.meanVerifiedNodes(),
        .mean_unique_experts_per_layer = eng.stats.meanUniqueExpertsPerLayer(),
        .bytes_per_accepted_tok = eng.stats.bytesPerAcceptedToken(),
        .heap_delta = vmstat.heapDelta(heap_before, heap_after),
        .swapouts_delta = vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
        .process_swap_passed = vmstat.swapGatePassed(vm_before, vm_after, .process_tiered),
    };
}

pub fn runM3WithConfig(allocator: std.mem.Allocator, config: M3Config) M3Error!M3Report {
    const vm_before = try vmstat.Snapshot.capture();
    const s4 = try attention.runSpikeS4(allocator, config.s4);
    var s5 = try moe.runSpikeS5(allocator, config.s5);
    errdefer s5.deinit(allocator);
    const sam_res = try runSamLatencyBench(config.sam_context_tokens, config.sam_queries);
    const synth_res = try runSpecSynthBench(allocator, config.synth_gen_tokens);
    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    return .{
        .s4 = s4,
        .s5 = s5,
        .sam = sam_res,
        .synth_spec = synth_res,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM3(allocator: std.mem.Allocator) M3Error!M3Report {
    return runM3WithConfig(allocator, .{});
}

// ---------------------------------------------------------------------------
// M4 Hybrid ANE/GPU Wavefront Prefill, Cold-Expert NVMe Streaming, A2 & D4
// ---------------------------------------------------------------------------

pub const DEFAULT_HYBRID_PROMPT_LENS = [_]u32{ 1024, 2048 };

pub const HybridPrefillCaseResult = struct {
    prompt_tokens: u32,
    chunk_tokens: u32,
    num_layers: u32,
    hybrid_ms: f64,
    gpu_ms: f64,
    ane_total_ms: f64,
    gpu_ffn_total_ms: f64,
    overlap_efficiency: f64,
    all_outputs_zero_copy: bool,
    all_buckets_use_ane: bool,

    pub fn hybridTokPerS(self: HybridPrefillCaseResult) f64 {
        return if (self.hybrid_ms > 0.0)
            (@as(f64, @floatFromInt(self.prompt_tokens)) * 1000.0) / self.hybrid_ms
        else
            0.0;
    }

    pub fn gpuTokPerS(self: HybridPrefillCaseResult) f64 {
        return if (self.gpu_ms > 0.0)
            (@as(f64, @floatFromInt(self.prompt_tokens)) * 1000.0) / self.gpu_ms
        else
            0.0;
    }

    pub fn speedupVsGpu(self: HybridPrefillCaseResult) f64 {
        return if (self.hybrid_ms > 0.0) self.gpu_ms / self.hybrid_ms else 0.0;
    }
};

pub const HybridPrefillBenchReport = struct {
    hidden_size: u32,
    num_layers: u32,
    num_experts: u32,
    top_k: u32,
    chunk_tokens: u32,
    results: []HybridPrefillCaseResult,
    swapouts_delta: u64,

    pub fn deinit(self: *HybridPrefillBenchReport, allocator: std.mem.Allocator) void {
        allocator.free(self.results);
        self.results = &.{};
    }

    pub fn write(self: *const HybridPrefillBenchReport, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\Synthetic End-to-End A1/G6 Hybrid Wavefront Prefill vs GPU-Only Prefill
            \\hybrid_prefill.geometry          layers={d} hidden={d} experts={d} top_k={d} chunk={d}
            \\prompt_toks   hybrid(ms)   hybrid(tok/s)   gpu_only(ms)   gpu(tok/s)   speedup   overlap   ane   zc
            \\
        , .{
            self.num_layers,
            self.hidden_size,
            self.num_experts,
            self.top_k,
            self.chunk_tokens,
        });
        for (self.results) |r| {
            try out.print(
                \\{d: >11}   {d: >10.3}   {d: >13.1}   {d: >12.3}   {d: >10.1}   {d: >6.2}x   {d: >6.2}x   {s: <3}   {s}
                \\
            , .{
                r.prompt_tokens,
                r.hybrid_ms,
                r.hybridTokPerS(),
                r.gpu_ms,
                r.gpuTokPerS(),
                r.speedupVsGpu(),
                r.overlap_efficiency,
                if (r.all_buckets_use_ane) "yes" else "no",
                if (r.all_outputs_zero_copy) "yes" else "no",
            });
        }
        try out.print("hybrid_prefill.swapouts_delta    {d}\n", .{self.swapouts_delta});
    }
};

pub const ColdSynthResult = struct {
    num_layers: u32,
    num_experts: u32,
    cold_experts_per_layer: u32,
    hot_wired_bytes: u64,
    cold_wired_bytes: u64,
    gen_tokens: u32,
    bit_exact: bool,
    cold_stats: qwen3.ColdExpertStats,
    heap_delta: vmstat.HeapDelta,
    swapouts_delta: u64,

    pub fn write(self: *const ColdSynthResult, out: *std.Io.Writer) std.Io.Writer.Error!void {
        const ct = self.cold_stats.cache_telemetry;
        try out.print(
            \\Synthetic End-to-End Cold-Expert NVMe Streaming Decode (C3-C5 + A2)
            \\cold_synth.geometry              layers={d} experts={d} cold_per_layer={d} slots={d}
            \\cold_synth.io_backend            {s} (ane_predictor={s}, uses_ne={s})
            \\cold_synth.wired_bytes           all_hot={d} cold_mode={d}
            \\cold_synth.bit_exact_vs_hot      {s} (gen_tokens={d})
            \\cold_synth.hits                  hot={d} cache={d} prefetch={d} sync_miss={d}
            \\cold_synth.hit_rates             prefetch={d:.3} cold_total={d:.3} bytes_read={d} evictions={d}
            \\cold_synth.malloc_blocks_delta   {d}
            \\cold_synth.malloc_bytes_delta    {d}
            \\cold_synth.swapouts_delta        {d}
            \\
        , .{
            self.num_layers,
            self.num_experts,
            self.cold_experts_per_layer,
            self.cold_stats.slot_count,
            self.cold_stats.io_backend.label(),
            if (self.cold_stats.ane_predictor_active) "on" else "off",
            if (self.cold_stats.ane_predictor_uses_ne) "yes" else "no",
            self.hot_wired_bytes,
            self.cold_wired_bytes,
            if (self.bit_exact) "yes" else "NO",
            self.gen_tokens,
            ct.hot_hits,
            ct.cache_hits,
            ct.prefetch_hits,
            ct.sync_misses,
            ct.prefetchHitRate(),
            ct.coldHitRate(),
            ct.bytes_read,
            ct.evictions,
            self.heap_delta.blocks_in_use,
            self.heap_delta.size_in_use,
            self.swapouts_delta,
        });
    }
};

pub const D4SynthResult = struct {
    effective_placement: draft_mod.Placement,
    placement_gate_ane_us: f64,
    placement_gate_gpu_us: f64,
    lossless_match: bool,
    generated_tokens: u32,
    rounds: u64,
    mean_accept_len: f64,
    mean_drafted_nodes: f64,
    mean_verified_nodes: f64,
    heap_delta: vmstat.HeapDelta,
    swapouts_delta: u64,

    pub fn write(self: *const D4SynthResult, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\Synthetic End-to-End D4 Same-Family Small Draft Lossless Check
            \\d4_synth.placement               {s} (gate_ane_us={d:.1}, gate_gpu_us={d:.1})
            \\d4_synth.lossless_match          {s}
            \\d4_synth.generated_tokens        {d}
            \\d4_synth.rounds                  {d}
            \\d4_synth.mean_accept_len         {d:.3}
            \\d4_synth.drafted_nodes           {d:.2}
            \\d4_synth.verified_nodes          {d:.2}
            \\d4_synth.malloc_blocks_delta     {d}
            \\d4_synth.malloc_bytes_delta      {d}
            \\d4_synth.swapouts_delta          {d}
            \\
        , .{
            self.effective_placement.label(),
            self.placement_gate_ane_us,
            self.placement_gate_gpu_us,
            if (self.lossless_match) "yes" else "NO",
            self.generated_tokens,
            self.rounds,
            self.mean_accept_len,
            self.mean_drafted_nodes,
            self.mean_verified_nodes,
            self.heap_delta.blocks_in_use,
            self.heap_delta.size_in_use,
            self.swapouts_delta,
        });
    }
};

pub const M4Config = struct {
    s3: aio.SpikeS3Config = .{},
    s6: wavefront.SpikeS6Config = .{},
    a2: predictor_mod.PredictorEvalConfig = .{},
    hybrid_prompt_lens: []const u32 = &DEFAULT_HYBRID_PROMPT_LENS,
    hybrid_chunk_tokens: u32 = 512,
    hybrid_hidden_size: u32 = 512,
    hybrid_num_layers: u32 = 2,
    hybrid_num_q_heads: u32 = 8,
    hybrid_num_kv_heads: u32 = 4,
    hybrid_head_dim: u32 = 64,
    hybrid_moe_intermediate: u32 = 256,
    hybrid_num_experts: u32 = 16,
    hybrid_top_k: u32 = 4,
    hybrid_timed_iters: u32 = 2,
    cold_temp_dir: ?[]const u8 = null,
    cold_gen_tokens: u32 = 12,
    d4_gen_tokens: u32 = 12,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M4Report = struct {
    s3: aio.SpikeS3Report,
    s6: wavefront.SpikeS6Report,
    a2: predictor_mod.PredictorEvalReport,
    hybrid_prefill: HybridPrefillBenchReport,
    cold_synth: ColdSynthResult,
    d4_synth: D4SynthResult,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn deinit(self: *M4Report, allocator: std.mem.Allocator) void {
        self.s3.deinit(allocator);
        self.hybrid_prefill.deinit(allocator);
    }

    pub fn write(self: *const M4Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.writeAll("\n=== M4 Hybrid ANE/GPU Wavefront, Cold-Expert NVMe Streaming, A2 & D4 Benchmarks ===\n\n");
        try self.s3.write(out);
        try out.writeAll("\n");
        try self.s6.write(out);
        try out.writeAll("\n");
        try self.a2.write(out);
        try out.writeAll("\n");
        try self.hybrid_prefill.write(out);
        try out.writeAll("\n");
        try self.cold_synth.write(out);
        try out.writeAll("\n");
        try self.d4_synth.write(out);
        try out.print(
            \\
            \\M4 Swap Check
            \\m4.swap.status                   ok
            \\m4.swap.swapouts_delta           {d}
            \\m4.swap.pageouts_delta           {d}
            \\
        , .{
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

pub const M4Error = error{
    LosslessMismatch,
    InvalidConfig,
} || aio.SpikeS3Error || wavefront.SpikeS6Error || predictor_mod.AneExpertPredictor.Error ||
    qwen3.LoadError || qwen3.StepError || draft_mod.SmallDraftLoadError ||
    engine_mod.InitError || engine_mod.RunError || SynthWriteError || vmstat.Error || vmstat.SwapError;

pub fn runHybridPrefillVsGpuBench(allocator: std.mem.Allocator, config: M4Config) M4Error!HybridPrefillBenchReport {
    if (config.hybrid_prompt_lens.len == 0 or config.hybrid_timed_iters == 0) return error.InvalidConfig;
    var max_prompt: u32 = config.hybrid_chunk_tokens * 2;
    for (config.hybrid_prompt_lens) |pl| {
        if (pl <= config.hybrid_chunk_tokens) return error.InvalidConfig;
        if (pl > max_prompt) max_prompt = pl;
    }

    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .vocab_size = 256,
        .hidden_size = config.hybrid_hidden_size,
        .num_hidden_layers = config.hybrid_num_layers,
        .num_attention_heads = config.hybrid_num_q_heads,
        .num_key_value_heads = config.hybrid_num_kv_heads,
        .head_dim = config.hybrid_head_dim,
        .moe_intermediate_size = config.hybrid_moe_intermediate,
        .num_experts = config.hybrid_num_experts,
        .num_experts_per_tok = config.hybrid_top_k,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = max_prompt + 64,
        .tie_word_embeddings = false,
        .norm_topk_prob = true,
    };

    const image = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
        .router_dtype = .f16,
        .expert_dtype = .q3_affine,
    }, 0x0004_A166);
    defer allocator.free(image);

    var model = try qwen3.Qwen3Model.loadFromBytes(allocator, image, cfg, .{
        .max_seq_len = max_prompt,
        .chunk_tokens = config.hybrid_chunk_tokens,
        .max_tree_nodes = 64,
        .verify_crcs = true,
        .prefill_mode = .hybrid,
        .enable_hybrid_prefill = true,
        .hybrid_max_bucket = max_prompt,
    });
    defer model.deinit(allocator);

    const tokens = try allocator.alloc(u32, max_prompt);
    defer allocator.free(tokens);
    for (tokens, 0..) |*t, i| t.* = @intCast((i * 19 + 7) % cfg.vocab_size);

    const results = try allocator.alloc(HybridPrefillCaseResult, config.hybrid_prompt_lens.len);
    errdefer allocator.free(results);

    const vm_before = try vmstat.Snapshot.capture();
    for (config.hybrid_prompt_lens, 0..) |plen, ci| {
        const prompt = tokens[0..plen];

        // Warmup both paths once so ANE & Metal 4 caches are hot.
        model.resetKvCache();
        _ = try model.prefillHybridWavefront(prompt, true);
        model.resetKvCache();
        {
            var pos: usize = 0;
            while (pos < prompt.len) {
                const take = @min(@as(usize, 64), prompt.len - pos);
                _ = try model.prefillChunk(prompt[pos .. pos + take], @intCast(pos), pos + take == prompt.len);
                pos += take;
            }
        }

        // Timed A1/G6 Hybrid Wavefront Prefill.
        var hybrid_ns_sum: u64 = 0;
        var ane_ns_sum: u64 = 0;
        var gpu_ffn_ns_sum: u64 = 0;
        var all_zc = true;
        var all_ane = true;
        for (0..config.hybrid_timed_iters) |_| {
            model.resetKvCache();
            const t0 = try vmstat.nowNs();
            const hres = try model.prefillHybridWavefront(prompt, true);
            const t1 = try vmstat.nowNs();
            hybrid_ns_sum += t1 -| t0;
            ane_ns_sum += hres.wavefront_stats.ane_total_ns;
            gpu_ffn_ns_sum += hres.wavefront_stats.gpu_total_ns;
            all_zc = all_zc and hres.all_outputs_zero_copy;
            all_ane = all_ane and hres.all_buckets_use_ane;
        }

        // Timed GPU-only batched chunked prefill (`prefillChunk`, 64 tokens/batch).
        var gpu_ns_sum: u64 = 0;
        for (0..config.hybrid_timed_iters) |_| {
            model.resetKvCache();
            const t0 = try vmstat.nowNs();
            var pos: usize = 0;
            while (pos < prompt.len) {
                const take = @min(@as(usize, 64), prompt.len - pos);
                _ = try model.prefillChunk(prompt[pos .. pos + take], @intCast(pos), pos + take == prompt.len);
                pos += take;
            }
            const t1 = try vmstat.nowNs();
            gpu_ns_sum += t1 -| t0;
        }

        const iters_f: f64 = @floatFromInt(config.hybrid_timed_iters);
        const h_ms = (@as(f64, @floatFromInt(hybrid_ns_sum)) / iters_f) / 1_000_000.0;
        const g_ms = (@as(f64, @floatFromInt(gpu_ns_sum)) / iters_f) / 1_000_000.0;
        const ane_ms = (@as(f64, @floatFromInt(ane_ns_sum)) / iters_f) / 1_000_000.0;
        const gffn_ms = (@as(f64, @floatFromInt(gpu_ffn_ns_sum)) / iters_f) / 1_000_000.0;

        results[ci] = .{
            .prompt_tokens = plen,
            .chunk_tokens = config.hybrid_chunk_tokens,
            .num_layers = config.hybrid_num_layers,
            .hybrid_ms = h_ms,
            .gpu_ms = g_ms,
            .ane_total_ms = ane_ms,
            .gpu_ffn_total_ms = gffn_ms,
            .overlap_efficiency = if (h_ms > 0.0) (ane_ms + gffn_ms) / h_ms else 0.0,
            .all_outputs_zero_copy = all_zc,
            .all_buckets_use_ane = all_ane,
        };
    }
    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    return .{
        .hidden_size = config.hybrid_hidden_size,
        .num_layers = config.hybrid_num_layers,
        .num_experts = config.hybrid_num_experts,
        .top_k = config.hybrid_top_k,
        .chunk_tokens = config.hybrid_chunk_tokens,
        .results = results,
        .swapouts_delta = vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    };
}

pub fn runColdSynthBench(
    allocator: std.mem.Allocator,
    temp_dir: ?[]const u8,
    gen_tokens: u32,
) M4Error!ColdSynthResult {
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .vocab_size = 128,
        .hidden_size = 256,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .moe_intermediate_size = 256,
        .num_experts = 16,
        .num_experts_per_tok = 4,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 128,
        .tie_word_embeddings = false,
        .norm_topk_prob = true,
    };

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pid = std.c.getpid();
    const stamp = try vmstat.nowNs();
    const resolved_dir = paths.resolveTmpDir(temp_dir);
    const amf_path = paths.joinPathFmtZ(
        &path_buf,
        resolved_dir,
        "aminfer_m4_cold_{d}_{d}.amf",
        .{ pid, stamp },
    ) catch return error.InvalidConfig;

    try writeSyntheticQwen3AmfFile(allocator, amf_path, cfg, 0x0004_C01D);
    defer _ = std.c.unlink(amf_path.ptr);

    const prompt = [_]u32{ 5, 11, 23, 37, 41 };
    const n_gen: usize = @min(@as(usize, @max(gen_tokens, 2)), 32);
    var ref_out: [32]u32 = undefined;
    var cold_out: [32]u32 = undefined;

    const vm_before = try vmstat.Snapshot.capture();

    var hot_wired_bytes: u64 = 0;
    {
        var hot_model = try qwen3.Qwen3Model.loadFromFile(allocator, amf_path, cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 32,
            .verify_crcs = true,
        });
        defer hot_model.deinit(allocator);
        hot_wired_bytes = hot_model.totalWiredBytes();

        var cur = try hot_model.prefillPrompt(&prompt, true);
        ref_out[0] = cur;
        var pos: u32 = @intCast(prompt.len);
        for (1..n_gen) |step| {
            cur = try hot_model.stepDecode(cur, pos);
            pos += 1;
            ref_out[step] = cur;
        }
    }

    var cold_model = try qwen3.Qwen3Model.loadFromFile(allocator, amf_path, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 32,
        .verify_crcs = true,
        .cold_experts_per_layer = 8,
        .cold_slot_count = 16,
        .io_backend = .auto,
        .enable_ane_predictor = true,
    });
    defer cold_model.deinit(allocator);

    var cur = try cold_model.prefillPrompt(&prompt, true);
    cold_out[0] = cur;
    cold_model.resetColdTelemetry();

    const heap_before = try vmstat.Snapshot.capture();
    var pos: u32 = @intCast(prompt.len);
    for (1..n_gen) |step| {
        cur = try cold_model.stepDecode(cur, pos);
        pos += 1;
        cold_out[step] = cur;
    }
    const heap_after = try vmstat.Snapshot.capture();
    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, vmstat.defaultBenchPolicy());

    const exact = std.mem.eql(u32, ref_out[0..n_gen], cold_out[0..n_gen]);
    if (!exact) return error.LosslessMismatch;

    return .{
        .num_layers = cfg.num_hidden_layers,
        .num_experts = cfg.num_experts,
        .cold_experts_per_layer = 8,
        .hot_wired_bytes = hot_wired_bytes,
        .cold_wired_bytes = cold_model.totalWiredBytes(),
        .gen_tokens = @intCast(n_gen),
        .bit_exact = exact,
        .cold_stats = cold_model.coldStats().?,
        .heap_delta = vmstat.heapDelta(heap_before, heap_after),
        .swapouts_delta = vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    };
}

pub fn runD4SynthBench(allocator: std.mem.Allocator, gen_tokens: u32) M4Error!D4SynthResult {
    const target_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = null,
        .default_float_dtype = .bf16,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 256,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 128,
        .tie_word_embeddings = true,
    };
    const draft_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = null,
        .default_float_dtype = .bf16,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 256,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 128,
        .tie_word_embeddings = true,
    };

    const target_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, target_cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
        .use_weight_suffix = true,
    }, 0x0004_D400);
    defer allocator.free(target_bytes);

    const draft_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, draft_cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
        .use_weight_suffix = true,
    }, 0x0004_D401);
    defer allocator.free(draft_bytes);

    const prompt = [_]u32{ 3, 9, 17, 25, 31, 43 };
    const n_gen: usize = @min(@as(usize, @max(gen_tokens, 2)), 32);
    var ref_out: [32]u32 = undefined;
    var spec_out: [32]u32 = undefined;

    const vm_before = try vmstat.Snapshot.capture();
    {
        var ref_model = try qwen3.Qwen3Model.loadFromBytes(allocator, target_bytes, target_cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 32,
            .verify_crcs = true,
        });
        defer ref_model.deinit(allocator);
        var cur = try ref_model.prefillPrompt(&prompt, true);
        ref_out[0] = cur;
        var pos: u32 = @intCast(prompt.len);
        for (1..n_gen) |step| {
            cur = try ref_model.stepDecode(cur, pos);
            pos += 1;
            ref_out[step] = cur;
        }
    }

    var target_model = try qwen3.Qwen3Model.loadFromBytes(allocator, target_bytes, target_cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 32,
        .max_tree_nodes = 16,
        .enable_feature_taps = false,
        .verify_crcs = true,
    });
    defer target_model.deinit(allocator);

    var sd = try draft_mod.SmallDraftModel.loadFromBytes(allocator, &target_model, draft_bytes, draft_cfg, .{
        .placement = .auto,
        .max_seq_len = 64,
        .chunk_tokens = 32,
        .max_tree_slots = 16,
        .verify_crcs = true,
    });
    defer sd.deinit(allocator);

    var eng = try engine_mod.SpecEngine.initWithSmallDraft(allocator, &target_model, &sd, .{
        .mode = .small_draft,
        .placement = .auto,
        .max_tree_nodes = 12,
        .max_draft_depth = 4,
        .branch_width = 2,
        .top_k_per_node = 3,
        .temperature = 0.0,
        .enable_pruning = true,
    });
    defer eng.deinit(allocator);

    spec_out[0] = try eng.prefill(&prompt, null);
    const heap_before = try vmstat.Snapshot.capture();
    var produced: usize = 1;
    while (produced < n_gen) {
        const rs = try eng.stepRound(null, spec_out[produced..n_gen]);
        produced += rs.emitted_count;
    }
    const heap_after = try vmstat.Snapshot.capture();
    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, vmstat.defaultBenchPolicy());

    const exact = std.mem.eql(u32, ref_out[0..n_gen], spec_out[0..n_gen]);
    if (!exact) return error.LosslessMismatch;

    return .{
        .effective_placement = eng.effectivePlacement(),
        .placement_gate_ane_us = sd.placement_gate_ane_us,
        .placement_gate_gpu_us = sd.placement_gate_gpu_us,
        .lossless_match = exact,
        .generated_tokens = @intCast(n_gen),
        .rounds = eng.stats.rounds,
        .mean_accept_len = eng.stats.meanAcceptanceLength(),
        .mean_drafted_nodes = eng.stats.meanDraftedNodes(),
        .mean_verified_nodes = eng.stats.meanVerifiedNodes(),
        .heap_delta = vmstat.heapDelta(heap_before, heap_after),
        .swapouts_delta = vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    };
}

pub fn runM4WithConfig(allocator: std.mem.Allocator, config: M4Config) M4Error!M4Report {
    const vm_before = try vmstat.Snapshot.capture();
    var s3 = try aio.runSpikeS3(allocator, config.s3);
    errdefer s3.deinit(allocator);
    const s6 = try wavefront.runSpikeS6(allocator, config.s6);
    const a2 = try predictor_mod.runPredictorBenchmark(allocator, config.a2);
    var hybrid_prefill = try runHybridPrefillVsGpuBench(allocator, config);
    errdefer hybrid_prefill.deinit(allocator);
    const cold_synth = try runColdSynthBench(allocator, config.cold_temp_dir, config.cold_gen_tokens);
    const d4_synth = try runD4SynthBench(allocator, config.d4_gen_tokens);
    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    return .{
        .s3 = s3,
        .s6 = s6,
        .a2 = a2,
        .hybrid_prefill = hybrid_prefill,
        .cold_synth = cold_synth,
        .d4_synth = d4_synth,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM4(allocator: std.mem.Allocator) M4Error!M4Report {
    return runM4WithConfig(allocator, .{});
}

// ---------------------------------------------------------------------------
// Real-Checkpoint A2 Cross-Layer MoE Expert Predictor Evaluation (`bench-a2`)
// ---------------------------------------------------------------------------

pub const RealA2DeltaMetrics = struct {
    delta: u32 = 0,
    samples: u64 = 0,
    ane_inmem_r8: f64 = 0.0,
    ane_inmem_r12: f64 = 0.0,
    ane_inmem_r16: f64 = 0.0,
    ane_offline_r8: f64 = 0.0,
    ane_offline_r12: f64 = 0.0,
    ane_offline_r16: f64 = 0.0,
    gpu_baseline_r8: f64 = 0.0,
    gpu_baseline_r12: f64 = 0.0,
    gpu_baseline_r16: f64 = 0.0,
};

pub const RealA2Options = struct {
    capture_steps: u32 = 16,
    max_lookahead: u32 = 3,
    timed_iters: u32 = 32,
    ane_predictor_path: ?[:0]const u8 = null,
    verify_crcs: bool = true,
    max_seq_len: u32 = 512,
};

pub const RealA2Report = struct {
    num_layers: u32,
    num_experts: u32,
    top_k: u32,
    hidden_size: u32,
    capture_steps: u32,
    max_lookahead: u32,
    measured_gpu_layer_us: f64,
    inmem_compile_ms: f64,
    inmem_ane_us: f64,
    inmem_uses_ne: bool,
    inmem_zero_copy: bool,
    has_offline_mlpackage: bool,
    offline_compile_ms: f64,
    offline_ane_us: f64,
    offline_uses_ne: bool,
    offline_zero_copy: bool,
    gpu_lookahead_us: f64,
    deltas: [predictor_mod.MAX_LOOKAHEAD]RealA2DeltaMetrics,
    swapouts_delta: u64,
    pageouts_delta: u64,

    pub fn write(self: *const RealA2Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\Real-Checkpoint A2 ANE Cross-Layer MoE Expert Predictor Evaluation
            \\real_a2.shape                    layers={d} experts={d} top_k={d} hidden={d} steps={d}
            \\real_a2.gpu_layer_time_us        {d:.2}
            \\real_a2.inmem_ane                compile_ms={d:.1} latency_us={d:.2} uses_ne={s} zero_copy={s}
            \\real_a2.gpu_lookahead_us         {d:.2} (for {d} lookahead layers)
            \\
        , .{
            self.num_layers,
            self.num_experts,
            self.top_k,
            self.hidden_size,
            self.capture_steps,
            self.measured_gpu_layer_us,
            self.inmem_compile_ms,
            self.inmem_ane_us,
            if (self.inmem_uses_ne) "yes" else "no",
            if (self.inmem_zero_copy) "yes" else "no",
            self.gpu_lookahead_us,
            self.max_lookahead,
        });
        if (self.has_offline_mlpackage) {
            try out.print(
                \\real_a2.offline_mlpackage        compile_ms={d:.1} latency_us={d:.2} uses_ne={s} zero_copy={s}
                \\
            , .{
                self.offline_compile_ms,
                self.offline_ane_us,
                if (self.offline_uses_ne) "yes" else "no",
                if (self.offline_zero_copy) "yes" else "no",
            });
        }

        try out.writeAll(
            \\
            \\delta  lead_us   inmem_ANE(R@8/12/16)       gpu_base(R@8/12/16)        w7_mlpkg(R@8/12/16)
            \\
        );
        for (0..self.max_lookahead) |di| {
            const d = self.deltas[di];
            const lead_us = @as(f64, @floatFromInt(d.delta)) * self.measured_gpu_layer_us - self.inmem_ane_us;
            if (self.has_offline_mlpackage) {
                try out.print(
                    \\{d: >5}  {d: >7.1}   {d:.3} / {d:.3} / {d:.3}      {d:.3} / {d:.3} / {d:.3}      {d:.3} / {d:.3} / {d:.3}
                    \\
                , .{
                    d.delta,
                    lead_us,
                    d.ane_inmem_r8,
                    d.ane_inmem_r12,
                    d.ane_inmem_r16,
                    d.gpu_baseline_r8,
                    d.gpu_baseline_r12,
                    d.gpu_baseline_r16,
                    d.ane_offline_r8,
                    d.ane_offline_r12,
                    d.ane_offline_r16,
                });
            } else {
                try out.print(
                    \\{d: >5}  {d: >7.1}   {d:.3} / {d:.3} / {d:.3}      {d:.3} / {d:.3} / {d:.3}      n/a
                    \\
                , .{
                    d.delta,
                    lead_us,
                    d.ane_inmem_r8,
                    d.ane_inmem_r12,
                    d.ane_inmem_r16,
                    d.gpu_baseline_r8,
                    d.gpu_baseline_r12,
                    d.gpu_baseline_r16,
                });
            }
        }
        try out.print(
            \\real_a2.swapouts_delta           {d}
            \\real_a2.pageouts_delta           {d}
            \\
        , .{ self.swapouts_delta, self.pageouts_delta });
    }
};

pub const RealA2Error = error{
    InvalidConfig,
} || qwen3.LoadError || qwen3.StepError || predictor_mod.AneExpertPredictor.Error || vmstat.Error || vmstat.SwapError;

pub fn runRealA2Eval(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    cfg: qwen3.ModelConfig,
    prompt_ids: []const u32,
    opts: RealA2Options,
) RealA2Error!RealA2Report {
    if (cfg.arch != .qwen3_moe or cfg.num_hidden_layers < 2 or prompt_ids.len == 0 or
        opts.capture_steps == 0 or opts.max_lookahead == 0 or opts.max_lookahead > predictor_mod.MAX_LOOKAHEAD or
        opts.timed_iters == 0)
    {
        return error.InvalidConfig;
    }

    const max_la: u32 = @min(opts.max_lookahead, cfg.num_hidden_layers - 1);
    const needed_seq: u32 = @intCast(prompt_ids.len + opts.capture_steps + 32);
    const max_seq_len: u32 = @min(cfg.max_position_embeddings, @max(opts.max_seq_len, needed_seq));

    const n_layers: usize = cfg.num_hidden_layers;
    const h: usize = cfg.hidden_size;
    const top_k: usize = cfg.num_experts_per_tok;
    const n_exp: usize = cfg.num_experts;
    const steps: usize = opts.capture_steps;

    const hidden_trace = try allocator.alloc(f16, steps * n_layers * h);
    defer allocator.free(hidden_trace);
    const topk_trace = try allocator.alloc(u32, steps * n_layers * top_k);
    defer allocator.free(topk_trace);

    var deltas: [predictor_mod.MAX_LOOKAHEAD]RealA2DeltaMetrics = @splat(.{});
    for (0..max_la) |di| deltas[di].delta = @intCast(di + 1);

    var gpu_logits_storage: [predictor_mod.MAX_LOOKAHEAD][predictor_mod.MAX_EXPERTS]f32 = undefined;
    var gpu_logits_slices: [predictor_mod.MAX_LOOKAHEAD][]f32 = undefined;
    for (0..max_la) |di| gpu_logits_slices[di] = gpu_logits_storage[di][0..n_exp];

    var measured_gpu_layer_us: f64 = 0.0;
    var gpu_lookahead_ns_sum: u64 = 0;
    var gpu_lookahead_full_calls: u64 = 0;
    var routers: [][]f16 = &.{};
    defer {
        for (routers) |r| allocator.free(r);
        allocator.free(routers);
    }

    var swapouts_total: u64 = 0;
    var pageouts_total: u64 = 0;

    // Phase 1: load target checkpoint, capture real hidden states & top-K routing,
    // benchmark GPU lookahead baseline, extract folded router weights (~24 MiB),
    // then release the multi-GiB target weights before CoreML ANE compilation.
    {
        var model = try qwen3.Qwen3Model.loadFromFile(allocator, amf_path, cfg, .{
            .max_seq_len = max_seq_len,
            .verify_crcs = opts.verify_crcs,
        });
        defer model.deinit(allocator);

        const vm_gpu_before = try vmstat.Snapshot.capture();

        var pos: u32 = 0;
        for (prompt_ids[0 .. prompt_ids.len - 1]) |pid| {
            try model.prefillToken(pid, pos);
            pos += 1;
        }

        // Measure true GPU per-layer decode latency at current KV position (`prefillToken` = body only).
        for (0..2) |_| try model.prefillToken(prompt_ids[prompt_ids.len - 1], pos);
        const gl_t0 = try vmstat.nowNs();
        const body_iters: u32 = 6;
        for (0..body_iters) |_| try model.prefillToken(prompt_ids[prompt_ids.len - 1], pos);
        const gl_t1 = try vmstat.nowNs();
        measured_gpu_layer_us = (@as(f64, @floatFromInt(gl_t1 -| gl_t0)) /
            (@as(f64, @floatFromInt(body_iters)) * @as(f64, @floatFromInt(cfg.num_hidden_layers)))) / 1000.0;

        var cur_tok = prompt_ids[prompt_ids.len - 1];
        for (0..steps) |s_idx| {
            const h_dst = hidden_trace[s_idx * n_layers * h .. (s_idx + 1) * n_layers * h];
            const k_dst = topk_trace[s_idx * n_layers * top_k .. (s_idx + 1) * n_layers * top_k];
            cur_tok = try model.stepDecodeCaptureLayerRouting(cur_tok, pos, h_dst, k_dst);
            pos += 1;
        }

        for (0..steps) |s_idx| {
            for (0..n_layers - 1) |cur_l| {
                const x_cur = hidden_trace[(s_idx * n_layers + cur_l) * h ..][0..h];
                const pred_layers: u32 = @min(max_la, @as(u32, @intCast(n_layers - 1 - cur_l)));
                const gpu_ns = try model.evalGpuRouterLookahead(x_cur, @intCast(cur_l), max_la, gpu_logits_slices[0..pred_layers]);
                if (pred_layers == max_la) {
                    gpu_lookahead_ns_sum += gpu_ns;
                    gpu_lookahead_full_calls += 1;
                }
                for (0..pred_layers) |di| {
                    const target_l = cur_l + 1 + di;
                    const gt_topk = topk_trace[(s_idx * n_layers + target_l) * top_k ..][0..top_k];
                    deltas[di].gpu_baseline_r8 += predictor_mod.computeRecallAtK(gpu_logits_slices[di], gt_topk, 8);
                    deltas[di].gpu_baseline_r12 += predictor_mod.computeRecallAtK(gpu_logits_slices[di], gt_topk, 12);
                    deltas[di].gpu_baseline_r16 += predictor_mod.computeRecallAtK(gpu_logits_slices[di], gt_topk, 16);
                    deltas[di].samples += 1;
                }
            }
        }

        routers = try model.extractRouterWeightsF16(allocator, true);

        const vm_gpu_after = try vmstat.Snapshot.capture();
        try vmstat.checkNoSwap(vm_gpu_before, vm_gpu_after);
        swapouts_total += vmstat.Snapshot.swapoutDelta(vm_gpu_before, vm_gpu_after);
        pageouts_total += vmstat.Snapshot.pageoutDelta(vm_gpu_before, vm_gpu_after);
    }

    // Phase 2: compile & evaluate in-memory folded ANE predictor + optional W7 `.mlpackage`
    // with full host RAM headroom freed.
    const device = try metal.Device.open();
    defer device.close();

    const ro_slices = try allocator.alloc([]const f16, routers.len);
    defer allocator.free(ro_slices);
    for (routers, 0..) |r, i| ro_slices[i] = r;

    const inmem_pcfg: predictor_mod.PredictorConfig = .{
        .num_layers = cfg.num_hidden_layers,
        .num_experts = cfg.num_experts,
        .hidden_size = cfg.hidden_size,
        .lookahead_layers = max_la,
        .max_tokens = 1,
        .top_k = cfg.num_experts_per_tok,
        .compute_units = .cpu_and_neural_engine,
        .enable_async_thread = false,
    };
    var inmem_pred = try predictor_mod.AneExpertPredictor.initFromRouterWeights(allocator, device, inmem_pcfg, ro_slices);
    defer inmem_pred.deinit(allocator);

    var offline_pred: ?*predictor_mod.AneExpertPredictor = null;
    defer if (offline_pred) |p| p.deinit(allocator);
    if (opts.ane_predictor_path) |p| {
        const off_pcfg: predictor_mod.PredictorConfig = .{
            .num_layers = cfg.num_hidden_layers,
            .num_experts = cfg.num_experts,
            .hidden_size = cfg.hidden_size,
            .lookahead_layers = max_la,
            .max_tokens = 32,
            .top_k = cfg.num_experts_per_tok,
            .compute_units = .cpu_and_neural_engine,
            .enable_async_thread = false,
        };
        offline_pred = try predictor_mod.AneExpertPredictor.loadAllLayersFromPath(allocator, device, off_pcfg, p);
    }

    const vm_ane_before = try vmstat.Snapshot.capture();

    var bitsets: [predictor_mod.MAX_LOOKAHEAD]tree_mod.ExpertBitset = undefined;
    var prefetches: [32]predictor_mod.PrefetchCandidate = undefined;
    var logits_buf: [predictor_mod.MAX_EXPERTS]f32 = undefined;

    var inmem_zc = true;
    var offline_zc = true;

    for (0..steps) |s_idx| {
        for (0..n_layers - 1) |cur_l| {
            const x_cur = hidden_trace[(s_idx * n_layers + cur_l) * h ..][0..h];

            try inmem_pred.writeInputHiddenF16(x_cur, 1);
            const pr_in = try inmem_pred.predictAhead(@intCast(cur_l), 1, 16, null, &bitsets, &prefetches);
            inmem_zc = inmem_zc and pr_in.all_outputs_zero_copy;

            if (offline_pred) |op| {
                try op.writeInputHiddenF16(x_cur, 1);
                const pr_off = try op.predictAhead(@intCast(cur_l), 1, 16, null, &bitsets, &prefetches);
                offline_zc = offline_zc and pr_off.all_outputs_zero_copy;
            }

            for (0..pr_in.predicted_layers) |di| {
                const target_l = cur_l + 1 + di;
                const gt_topk = topk_trace[(s_idx * n_layers + target_l) * top_k ..][0..top_k];

                try inmem_pred.copyLastLogitsF32(@intCast(cur_l), @intCast(di), 0, logits_buf[0..n_exp]);
                deltas[di].ane_inmem_r8 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt_topk, 8);
                deltas[di].ane_inmem_r12 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt_topk, 12);
                deltas[di].ane_inmem_r16 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt_topk, 16);

                if (offline_pred) |op| {
                    try op.copyLastLogitsF32(@intCast(cur_l), @intCast(di), 0, logits_buf[0..n_exp]);
                    deltas[di].ane_offline_r8 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt_topk, 8);
                    deltas[di].ane_offline_r12 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt_topk, 12);
                    deltas[di].ane_offline_r16 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt_topk, 16);
                }
            }
        }
    }

    for (0..max_la) |di| {
        const denom: f64 = @floatFromInt(@max(deltas[di].samples, 1));
        deltas[di].ane_inmem_r8 /= denom;
        deltas[di].ane_inmem_r12 /= denom;
        deltas[di].ane_inmem_r16 /= denom;
        deltas[di].ane_offline_r8 /= denom;
        deltas[di].ane_offline_r12 /= denom;
        deltas[di].ane_offline_r16 /= denom;
        deltas[di].gpu_baseline_r8 /= denom;
        deltas[di].gpu_baseline_r12 /= denom;
        deltas[di].gpu_baseline_r16 /= denom;
    }

    // Time steady-state ANE prediction latency (`inmem` & optional `offline`).
    try inmem_pred.writeInputHiddenF16(hidden_trace[0..h], 1);
    for (0..4) |_| _ = try inmem_pred.predictAhead(0, 1, 16, null, &bitsets, &prefetches);
    const it0 = try vmstat.nowNs();
    for (0..opts.timed_iters) |_| _ = try inmem_pred.predictAhead(0, 1, 16, null, &bitsets, &prefetches);
    const it1 = try vmstat.nowNs();
    const inmem_ane_us = (@as(f64, @floatFromInt(it1 -| it0)) / @as(f64, @floatFromInt(opts.timed_iters))) / 1000.0;

    var offline_ane_us: f64 = 0.0;
    if (offline_pred) |op| {
        try op.writeInputHiddenF16(hidden_trace[0..h], 1);
        for (0..4) |_| _ = try op.predictAhead(0, 1, 16, null, &bitsets, &prefetches);
        const ot0 = try vmstat.nowNs();
        for (0..opts.timed_iters) |_| _ = try op.predictAhead(0, 1, 16, null, &bitsets, &prefetches);
        const ot1 = try vmstat.nowNs();
        offline_ane_us = (@as(f64, @floatFromInt(ot1 -| ot0)) / @as(f64, @floatFromInt(opts.timed_iters))) / 1000.0;
    }

    const vm_ane_after = try vmstat.Snapshot.capture();
    try vmstat.checkNoSwap(vm_ane_before, vm_ane_after);
    swapouts_total += vmstat.Snapshot.swapoutDelta(vm_ane_before, vm_ane_after);
    pageouts_total += vmstat.Snapshot.pageoutDelta(vm_ane_before, vm_ane_after);

    const gpu_la_us = if (gpu_lookahead_full_calls > 0)
        (@as(f64, @floatFromInt(gpu_lookahead_ns_sum)) / @as(f64, @floatFromInt(gpu_lookahead_full_calls))) / 1000.0
    else
        0.0;

    return .{
        .num_layers = cfg.num_hidden_layers,
        .num_experts = cfg.num_experts,
        .top_k = cfg.num_experts_per_tok,
        .hidden_size = cfg.hidden_size,
        .capture_steps = opts.capture_steps,
        .max_lookahead = max_la,
        .measured_gpu_layer_us = measured_gpu_layer_us,
        .inmem_compile_ms = inmem_pred.totalCompileMs(),
        .inmem_ane_us = inmem_ane_us,
        .inmem_uses_ne = inmem_pred.usesNeuralEngine(),
        .inmem_zero_copy = inmem_zc,
        .has_offline_mlpackage = offline_pred != null,
        .offline_compile_ms = if (offline_pred) |op| op.totalCompileMs() else 0.0,
        .offline_ane_us = offline_ane_us,
        .offline_uses_ne = if (offline_pred) |op| op.usesNeuralEngine() else false,
        .offline_zero_copy = offline_zc,
        .gpu_lookahead_us = gpu_la_us,
        .deltas = deltas,
        .swapouts_delta = swapouts_total,
        .pageouts_delta = pageouts_total,
    };
}

// ============================================================================
// Graph-runtime (qwen4-family) A2 cross-layer expert predictor validation
// (`bench-a2-graph`, ADR-0030 pending item 2)
// ============================================================================

pub const GraphA2Options = struct {
    capture_steps: u32 = 16,
    max_lookahead: u32 = 3,
    timed_iters: u32 = 200,
    verify_crcs: bool = true,
    /// 0 = auto: live-decode-matched sizing `min(max_position_embeddings,
    /// max(512, max_prompt_len + capture_steps + 16))`, so the capture model
    /// instance is shaped exactly like the `decode` CLI's (same prompt,
    /// `max_tokens = capture_steps`).
    max_seq_len: u32 = 0,
    cold_media_path: ?[:0]const u8 = null,
    /// Write the raw captured hidden/topk traces to this binary file for
    /// offline iteration (layout documented in `runGraphA2Eval`).
    capture_out: ?[:0]const u8 = null,
    /// Skip live capture and evaluate previously captured traces instead
    /// (skips loading the target checkpoint entirely).
    capture_in: ?[:0]const u8 = null,
    /// Cap on how many captured steps the recall evaluation loops over. The
    /// ANE sync-predict eval costs ~250 us per (step, layer) pair, so large
    /// training-data captures must subsample the eval rather than iterate
    /// everything. 0 = evaluate every captured step.
    eval_steps: u32 = 32,
    /// Optional trained `.xlp` artifact: when present, delta-1 recall is
    /// additionally measured through the runtime artifact code path itself
    /// (fp16 weights, input standardization, SiLU MLP), validating parity
    /// against the offline training metrics.
    xlp_path: ?[:0]const u8 = null,
    /// PLE (N-gram embedding) shard paths, resolved exactly like the `decode`
    /// CLI does. REQUIRED for capture-vs-live alignment on PLE-carrying
    /// models (`qwen4` hybrids): without them the forward function itself
    /// differs from production — the per-layer PLE contribution injected
    /// into the hyper-connection stream is missing entirely.
    ple_paths: []const [:0]const u8 = &.{},
};

pub const GraphA2DeltaMetrics = struct {
    delta: u32 = 0,
    samples: u64 = 0,
    cpu_exact_r8: f64 = 0.0,
    cpu_exact_r12: f64 = 0.0,
    cpu_exact_r16: f64 = 0.0,
    ane_inmem_r8: f64 = 0.0,
    ane_inmem_r12: f64 = 0.0,
    ane_inmem_r16: f64 = 0.0,
};

pub const GraphA2Report = struct {
    num_layers: u32,
    num_experts: u32,
    top_k: u32,
    hidden_size: u32,
    capture_steps: u32,
    max_lookahead: u32,
    measured_layer_us: f64,
    delta0_cpu_r8: f64,
    delta0_ane_r8: f64,
    inmem_compile_ms: f64,
    inmem_ane_us: f64,
    inmem_uses_ne: bool,
    inmem_zero_copy: bool,
    xlp_d1_r8: f64 = 0.0,
    xlp_d1_samples: u64 = 0,
    deltas: [predictor_mod.MAX_LOOKAHEAD]GraphA2DeltaMetrics,
    swapouts_delta: u64,
    pageouts_delta: u64,

    pub fn write(self: *const GraphA2Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\Graph-Runtime A2 ANE Cross-Layer MoE Expert Predictor Evaluation (qwen4-family)
            \\graph_a2.shape                    layers={d} experts={d} top_k={d} hidden={d} steps={d}
            \\graph_a2.layer_time_us            {d:.2}
            \\graph_a2.delta0_sanity_r8         cpu={d:.4} ane={d:.4} (must be ~1.0 — exact same-layer routing)
            \\graph_a2.inmem_ane                compile_ms={d:.1} latency_us={d:.2} uses_ne={s} zero_copy={s}
            \\
            \\ delta   lead_us      cpu_exact R@8 / R@12 / R@16      ane_inmem R@8 / R@12 / R@16
            \\
        , .{
            self.num_layers,
            self.num_experts,
            self.top_k,
            self.hidden_size,
            self.capture_steps,
            self.measured_layer_us,
            self.delta0_cpu_r8,
            self.delta0_ane_r8,
            self.inmem_compile_ms,
            self.inmem_ane_us,
            if (self.inmem_uses_ne) "yes" else "no",
            if (self.inmem_zero_copy) "yes" else "no",
        });
        for (self.deltas[0..self.max_lookahead]) |d| {
            const lead_us = @as(f64, @floatFromInt(d.delta)) * self.measured_layer_us - self.inmem_ane_us;
            try out.print(
                \\{d: >5}  {d: >7.1}   {d:.3} / {d:.3} / {d:.3}      {d:.3} / {d:.3} / {d:.3}
                \\
            , .{
                d.delta,
                lead_us,
                d.cpu_exact_r8,
                d.cpu_exact_r12,
                d.cpu_exact_r16,
                d.ane_inmem_r8,
                d.ane_inmem_r12,
                d.ane_inmem_r16,
            });
        }
        if (self.xlp_d1_samples > 0) {
            try out.print(
                \\graph_a2.xlp_d1_r8                 {d:.4} (artifact-path delta-1 recall@8, n={d})
                \\
            , .{ self.xlp_d1_r8, self.xlp_d1_samples });
        }
        try out.print(
            \\graph_a2.swapouts_delta           {d}
            \\graph_a2.pageouts_delta           {d}
            \\
        , .{ self.swapouts_delta, self.pageouts_delta });
    }
};

pub const GraphA2Error = error{
    InvalidConfig,
    IoFailed,
} || graph.GraphLoadError || graph.GraphStepError || predictor_mod.AneExpertPredictor.Error || vmstat.Error || vmstat.SwapError;

/// Capture binary layout (`capture_out`/`capture_in`), all little-endian:
///   magic 8B `"gra2cap\x01"` | num_layers u32 | num_experts u32 | top_k u32 |
///   hidden_size u32 | capture_steps u32 | per_prompt_steps u32 | pad u32 |
///   hidden fp16 `steps * layers * hidden` | topk u32 `steps * layers * top_k` |
///   input_token_ids u32 `steps` (trailing extension — readers detect it by
///   file size; absent in captures written before the alignment fix).
///
/// `input_token_ids[s]` is the token the forward pass of capture step `s`
/// consumed. With the stepwise-prefill driver the mapping to a same-prompt
/// `--dump-router-trace` live run is exact: capture step `s` of prompt block
/// `p` == live forward pass `prompt_len_p + (s mod per_prompt_steps)`, where
/// a live trace file stores `num_layers` JSON lines per forward pass.
const GRAPH_A2_CAPTURE_MAGIC = "gra2cap\x01";

fn writeGraphA2Capture(
    path: [:0]const u8,
    num_layers: u32,
    num_experts: u32,
    top_k: u32,
    hidden_size: u32,
    capture_steps: u32,
    per_prompt_steps: u32,
    hidden_trace: []const f16,
    topk_trace: []const u32,
    input_ids: []const u32,
) error{IoFailed}!void {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.IoFailed;
    defer _ = std.c.close(fd);
    const hdr: [8]u32 = .{ num_layers, num_experts, top_k, hidden_size, capture_steps, per_prompt_steps, 0, 0 };
    const writeAll = struct {
        fn call(f: std.c.fd_t, bytes: []const u8) error{IoFailed}!void {
            var off: usize = 0;
            while (off < bytes.len) {
                const rc = std.c.write(f, bytes[off..].ptr, bytes.len - off);
                if (rc <= 0) return error.IoFailed;
                off += @intCast(rc);
            }
        }
    }.call;
    try writeAll(fd, GRAPH_A2_CAPTURE_MAGIC);
    try writeAll(fd, std.mem.asBytes(&hdr));
    try writeAll(fd, std.mem.sliceAsBytes(hidden_trace));
    try writeAll(fd, std.mem.sliceAsBytes(topk_trace));
    try writeAll(fd, std.mem.sliceAsBytes(input_ids));
}

fn readGraphA2Capture(
    allocator: std.mem.Allocator,
    path: [:0]const u8,
    hidden_out: *[]f16,
    topk_out: *[]u32,
    input_ids_out: *[]u32,
) error{ IoFailed, InvalidConfig, OutOfMemory }!struct { layers: u32, experts: u32, top_k: u32, hidden_size: u32, steps: u32, per_prompt_steps: u32 } {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.IoFailed;
    defer _ = std.c.close(fd);
    const readAll = struct {
        fn call(f: std.c.fd_t, bytes: []u8) error{IoFailed}!void {
            var off: usize = 0;
            while (off < bytes.len) {
                const rc = std.c.read(f, bytes[off..].ptr, bytes.len - off);
                if (rc <= 0) return error.IoFailed;
                off += @intCast(rc);
            }
        }
    }.call;
    const readRest = struct {
        fn call(f: std.c.fd_t, bytes: []u8) error{IoFailed}!usize {
            var off: usize = 0;
            while (off < bytes.len) {
                const rc = std.c.read(f, bytes[off..].ptr, bytes.len - off);
                if (rc < 0) return error.IoFailed;
                if (rc == 0) break;
                off += @intCast(rc);
            }
            return off;
        }
    }.call;
    var magic: [8]u8 = undefined;
    try readAll(fd, &magic);
    if (!std.mem.eql(u8, &magic, GRAPH_A2_CAPTURE_MAGIC)) return error.InvalidConfig;
    var hdr: [8]u32 = undefined;
    try readAll(fd, std.mem.asBytes(&hdr));
    const n_layers = hdr[0];
    const n_exp = hdr[1];
    const top_k = hdr[2];
    const h = hdr[3];
    const steps = hdr[4];
    const per_prompt_steps = hdr[5];
    if (n_layers == 0 or n_layers > 256 or n_exp == 0 or n_exp > predictor_mod.MAX_EXPERTS or
        top_k == 0 or top_k > 16 or h == 0 or h > 16384 or steps == 0 or steps > 4096)
    {
        return error.InvalidConfig;
    }
    const hidden = try allocator.alloc(f16, @as(usize, steps) * n_layers * h);
    errdefer allocator.free(hidden);
    const topk = try allocator.alloc(u32, @as(usize, steps) * n_layers * top_k);
    errdefer allocator.free(topk);
    try readAll(fd, std.mem.sliceAsBytes(hidden));
    try readAll(fd, std.mem.sliceAsBytes(topk));
    // Trailing input-token-id extension (absent in pre-alignment-fix captures):
    // tolerate both EOF and a fully present `steps` u32 array.
    const input_ids = try allocator.alloc(u32, steps);
    errdefer allocator.free(input_ids);
    @memset(input_ids, 0);
    const got = try readRest(fd, std.mem.sliceAsBytes(input_ids));
    if (got != 0 and got != steps * @sizeOf(u32)) return error.InvalidConfig;
    hidden_out.* = hidden;
    topk_out.* = topk;
    input_ids_out.* = input_ids;
    return .{ .layers = n_layers, .experts = n_exp, .top_k = top_k, .hidden_size = h, .steps = steps, .per_prompt_steps = per_prompt_steps };
}

test "graph-a2 capture binary roundtrips hidden/topk/input-ids with trailing extension" {
    const alloc = std.testing.allocator;
    const nl: u32 = 2;
    const ne: u32 = 8;
    const tk: u32 = 2;
    const h: u32 = 4;
    const steps: u32 = 3;
    const spp: u32 = 3;
    var hidden: [steps * nl * h]f16 = undefined;
    var topk: [steps * nl * tk]u32 = undefined;
    var ids: [steps]u32 = .{ 101, 202, 303 };
    for (&hidden, 0..) |*v, i| v.* = @floatFromInt(i % 7);
    for (&topk, 0..) |*v, i| v.* = @intCast(i % ne);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, "/tmp/gra2cap-test-{d}.bin", .{std.c.getpid()}, 0);
    defer _ = std.c.unlink(path.ptr);

    try writeGraphA2Capture(path, nl, ne, tk, h, steps, spp, &hidden, &topk, &ids);

    var hid_out: []f16 = &.{};
    var tk_out: []u32 = &.{};
    var ids_out: []u32 = &.{};
    const meta = try readGraphA2Capture(alloc, path, &hid_out, &tk_out, &ids_out);
    defer {
        alloc.free(hid_out);
        alloc.free(tk_out);
        alloc.free(ids_out);
    }
    try std.testing.expectEqual(nl, meta.layers);
    try std.testing.expectEqual(ne, meta.experts);
    try std.testing.expectEqual(tk, meta.top_k);
    try std.testing.expectEqual(h, meta.hidden_size);
    try std.testing.expectEqual(steps, meta.steps);
    try std.testing.expectEqual(spp, meta.per_prompt_steps);
    try std.testing.expectEqualSlices(f16, &hidden, hid_out);
    try std.testing.expectEqualSlices(u32, &topk, tk_out);
    try std.testing.expectEqualSlices(u32, &ids, ids_out);

    // Legacy truncation compatibility: a file without the trailing ids must
    // still read, yielding zeroed input ids (pre-alignment-fix captures).
    const legacy_bytes: usize = 8 + 32 + hidden.len * 2 + topk.len * 4;
    {
        const f2 = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        try std.testing.expect(f2 >= 0);
        var all_buf: [4096]u8 = undefined;
        var total: usize = 0;
        while (total < all_buf.len) {
            const rc = std.c.read(f2, all_buf[total..].ptr, all_buf.len - total);
            if (rc <= 0) break;
            total += @intCast(rc);
        }
        _ = std.c.close(f2);
        try std.testing.expect(total > legacy_bytes);
        const f3 = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(f3 >= 0);
        var off: usize = 0;
        while (off < legacy_bytes) {
            const rc = std.c.write(f3, all_buf[off..legacy_bytes].ptr, legacy_bytes - off);
            if (rc <= 0) break;
            off += @intCast(rc);
        }
        try std.testing.expectEqual(legacy_bytes, off);
        _ = std.c.close(f3);
    }
    var hid2: []f16 = &.{};
    var tk2: []u32 = &.{};
    var ids2: []u32 = &.{};
    const meta2 = try readGraphA2Capture(alloc, path, &hid2, &tk2, &ids2);
    defer {
        alloc.free(hid2);
        alloc.free(tk2);
        alloc.free(ids2);
    }
    try std.testing.expectEqual(steps, meta2.steps);
    try std.testing.expectEqualSlices(f16, &hidden, hid2);
    for (ids2) |v| try std.testing.expectEqual(@as(u32, 0), v);
}

/// qwen4-family graph-runtime variant of `runRealA2Eval`: captures per-decode-step
/// per-layer MoE router inputs (`x_norm` row 0 — the exact tensor the router
/// projection consumes, hyper-connection-mixed and normalized) plus exact
/// top-k routing, then evaluates the raw-linear cross-layer hypothesis with a
/// CPU exact-fp32 dequantized-router baseline AND the in-memory-compiled ANE
/// predictor. `delta0` recall is the capture sanity check (~1.0 required).
pub fn runGraphA2Eval(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    gcfg: graph.GraphConfig,
    prompt_ids: []const u32,
    opts: GraphA2Options,
) GraphA2Error!GraphA2Report {
    const single: [1][]const u32 = .{prompt_ids};
    return runGraphA2EvalMulti(allocator, amf_path, gcfg, &single, opts);
}

/// Multi-prompt variant: iterates `prompts` in order, resetting the KV cache
/// between prompts, and captures `capture_steps` decode steps per prompt
/// contiguously into the same trace buffers (training-data capture for the
/// learned cross-layer predictor; prompt boundaries are irrelevant to the
/// per-(layer, hidden) training samples). The single-prompt recall metrics
/// are computed over ALL captured steps indifferently.
pub fn runGraphA2EvalMulti(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    gcfg: graph.GraphConfig,
    prompts: []const []const u32,
    opts: GraphA2Options,
) GraphA2Error!GraphA2Report {
    if (opts.capture_steps == 0 or opts.max_lookahead == 0 or
        opts.max_lookahead > predictor_mod.MAX_LOOKAHEAD or opts.timed_iters == 0)
    {
        return error.InvalidConfig;
    }

    var n_layers: usize = gcfg.num_hidden_layers;
    var h: usize = gcfg.hidden_size;
    var top_k: usize = gcfg.maxLayerTopK();
    var n_exp: usize = gcfg.num_experts;
    // `capture_steps` is PER PROMPT; the trace buffers scale with the prompt
    // count so training-data capture can cover the full calibration corpus in
    // one load (memory is modest: ~2.6 MiB per captured step at h=2048).
    const capture_steps: usize = opts.capture_steps;
    const total_steps: usize = capture_steps * @max(prompts.len, 1);
    var steps: usize = total_steps;

    var hidden_trace: []f16 = &.{};
    var topk_trace: []u32 = &.{};
    var input_ids: []u32 = &.{};
    var capture_owned = false;
    defer if (capture_owned) {
        if (hidden_trace.len > 0) allocator.free(hidden_trace);
        if (topk_trace.len > 0) allocator.free(topk_trace);
        if (input_ids.len > 0) allocator.free(input_ids);
    };

    var routers: [][]f16 = &.{};
    defer {
        for (routers) |r| allocator.free(r);
        if (routers.len > 0) allocator.free(routers);
    }

    var measured_layer_us: f64 = 0.0;
    var swapouts_total: u64 = 0;
    var pageouts_total: u64 = 0;

    if (opts.capture_in) |cin| {
        var hid: []f16 = &.{};
        var tk: []u32 = &.{};
        var ids: []u32 = &.{};
        const meta = readGraphA2Capture(allocator, cin, &hid, &tk, &ids) catch |err| switch (err) {
            error.IoFailed => return error.IoFailed,
            error.InvalidConfig => return error.InvalidConfig,
            error.OutOfMemory => return error.OutOfMemory,
        };
        hidden_trace = hid;
        topk_trace = tk;
        input_ids = ids;
        capture_owned = true;
        n_layers = meta.layers;
        n_exp = meta.experts;
        top_k = meta.top_k;
        h = meta.hidden_size;
        steps = meta.steps;
        // Router weights still needed for the CPU baseline & ANE compile: the
        // capture file does not embed them, so capture_in mode still loads the
        // checkpoint below unless a future iteration embeds weights.
    }

    // Live-decode-matched KV sizing (mirrors `runDecodeGraph`):
    // `min(max_position_embeddings, max(512, prompt_tokens + max_tokens + 16))`.
    var max_prompt_len: usize = 0;
    for (prompts) |p| max_prompt_len = @max(max_prompt_len, p.len);
    const auto_seq_len: u32 = @min(
        gcfg.max_position_embeddings,
        @max(@as(u32, 512), @as(u32, @intCast(max_prompt_len)) + @as(u32, @intCast(capture_steps)) + 16),
    );
    const effective_seq_len: u32 = if (opts.max_seq_len == 0) auto_seq_len else opts.max_seq_len;

    {
        var model = try graph.GraphModel.loadFromFile(allocator, amf_path, gcfg, .{
            .max_seq_len = effective_seq_len,
            .cold_media_path = opts.cold_media_path,
            .ple_paths = opts.ple_paths,
            .enable_router_trace = true,
            .enable_hidden_capture = true,
            // The predictor itself is under evaluation here — compiling it at
            // load time would only cost startup time without affecting capture.
            .enable_ane_predictor = false,
        });
        defer model.deinit(allocator);

        const vm_before = try vmstat.Snapshot.capture();

        if (opts.capture_in == null) {
            hidden_trace = try allocator.alloc(f16, total_steps * n_layers * h);
            topk_trace = try allocator.alloc(u32, total_steps * n_layers * top_k);
            capture_owned = true;
            @memset(hidden_trace, 0);
            @memset(topk_trace, 0);
            // Input-token ids per captured step: which token the forward pass
            // processed. This is the exact alignment key against `--dump-router-trace`
            // live runs (see `writeGraphA2Capture` for the file layout).
            input_ids = try allocator.alloc(u32, total_steps);
            @memset(input_ids, 0);

            // Greedy decode capture per prompt, driving EXACTLY like the
            // `--dump-router-trace` live decode path (`runDecodeGraph` in
            // main.zig): prefill is a per-token `stepDecode` loop, decode is
            // one `stepDecode` per generated token. Chunked `prefillChunk`
            // must NOT be used here: the wide/tree-chunked prefill forward is
            // not numerically bit-identical to the per-token m=1 forwards
            // (different GEMM shapes, attention tiling and scan batching), and
            // the resulting microscopic KV/GDN-state differences flip router
            // top-8 near-ties, diverging capture trajectories from live ones
            // (measured: capture-vs-live top-8 overlap collapses to the noise
            // floor ~0.16 when prefill is chunked). Capture slots are read
            // only after each step's final frame flush. KV cache resets
            // between prompts; every prompt contributes exactly
            // `capture_steps` captured decode steps, and capture step index 0
            // is the FIRST decode step (forward pass index = prompt_len).
            var write_step: usize = 0;
            var gl_t0: u64 = 0;
            var gl_elapsed: u64 = 0;
            var gl_iters: u32 = 0;
            for (prompts, 0..) |pids, pi| {
                if (write_step >= total_steps) break;
                if (pi > 0) model.resetKvCache();
                // Per-token stepwise prefill — identical call sequence to the
                // trace-mode live driver, so the decode trajectory starts from
                // a bit-identical state.
                var pos: u32 = @intCast(pids.len);
                var next_tok: u32 = 0;
                for (pids, 0..) |ptid, pidx| {
                    next_tok = try model.stepDecode(ptid, @intCast(pidx));
                }

                var sc: usize = 0;
                while (sc < capture_steps and write_step < total_steps) : (sc += 1) {
                    const in_tok = next_tok;
                    // Measure true per-layer decode latency on the first 4
                    // captured steps of the first prompt (the steps are
                    // captured like any other — no warmup burn-in offset).
                    const time_this = (pi == 0 and sc < 4);
                    if (time_this) gl_t0 = try vmstat.nowNs();
                    next_tok = try model.stepDecode(next_tok, pos);
                    if (time_this) {
                        gl_elapsed +%= (try vmstat.nowNs()) -| gl_t0;
                        gl_iters += 1;
                    }
                    pos += 1;
                    const s_idx = write_step;
                    write_step += 1;
                    input_ids[s_idx] = in_tok;
                    const h_dst = hidden_trace[s_idx * n_layers * h .. (s_idx + 1) * n_layers * h];
                    const k_dst = topk_trace[s_idx * n_layers * top_k .. (s_idx + 1) * n_layers * top_k];
                    for (0..n_layers) |l| {
                        const cap = model.lastStepHiddenCaptureForLayer(@intCast(l)) orelse return error.InvalidConfig;
                        @memcpy(h_dst[l * h ..][0..h], cap);
                        const tk = model.lastStepRouterTopKForStep(@intCast(l)) orelse return error.InvalidConfig;
                        const tk_n: usize = @min(tk.len, top_k);
                        for (0..tk_n) |j| k_dst[l * top_k + j] = tk[j];
                    }
                }
            }
            if (gl_iters > 0) {
                measured_layer_us = (@as(f64, @floatFromInt(gl_elapsed)) /
                    (@as(f64, @floatFromInt(gl_iters)) * @as(f64, @floatFromInt(n_layers)))) / 1000.0;
            }
            // Unfilled tail steps (fewer prompts than planned) stay zero;
            // recall evaluation below uses `steps` as the effective count.
            steps = write_step;

            if (opts.capture_out) |cout| {
                writeGraphA2Capture(cout, @intCast(n_layers), @intCast(n_exp), @intCast(top_k), @intCast(h), @intCast(steps), @intCast(capture_steps), hidden_trace, topk_trace, input_ids[0..steps]) catch |err| switch (err) {
                    error.IoFailed => return error.IoFailed,
                };
            }
        }

        // Extract raw dequantized router weights (no norm folding — qwen4-family
        // router input is already the normalized HC-mixed `x_norm` vector).
        routers = try graph_predictor_mod.extractAllRouterWeightsF16(
            allocator,
            model.weight_shards,
            model.layers,
            gcfg,
            n_exp,
            h,
        );

        const vm_after = try vmstat.Snapshot.capture();
        try vmstat.checkNoSwap(vm_before, vm_after);
        swapouts_total += vmstat.Snapshot.swapoutDelta(vm_before, vm_after);
        pageouts_total += vmstat.Snapshot.pageoutDelta(vm_before, vm_after);
    }

    const max_la: u32 = @min(opts.max_lookahead, @as(u32, @intCast(n_layers - 1)));

    var deltas: [predictor_mod.MAX_LOOKAHEAD]GraphA2DeltaMetrics = @splat(.{});
    for (0..max_la) |di| deltas[di].delta = @intCast(di + 1);

    // CPU exact-fp32 baseline + delta-0 sanity over captured traces.
    var logits_buf: [predictor_mod.MAX_EXPERTS]f32 = undefined;
    var topk_scratch: [16]u32 = undefined;
    const eval_n: usize = if (opts.eval_steps == 0) steps else @min(steps, opts.eval_steps);
    var delta0_cpu_sum: f64 = 0.0;
    var delta0_samples: u64 = 0;
    for (0..eval_n) |s_idx| {
        for (0..n_layers) |cur_l| {
            const x_cur = hidden_trace[(s_idx * n_layers + cur_l) * h ..][0..h];
            // delta-0 sanity: same-layer exact logits must reproduce same-layer routing.
            predictor_mod.routeCpuTopK(x_cur, routers[cur_l], @intCast(n_exp), @intCast(h), @intCast(top_k), logits_buf[0..n_exp], topk_scratch[0..top_k]);
            const gt0 = topk_trace[(s_idx * n_layers + cur_l) * top_k ..][0..top_k];
            delta0_cpu_sum += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt0, @intCast(top_k));
            delta0_samples += 1;

            const pred_layers: usize = @min(@as(usize, max_la), n_layers - 1 - cur_l);
            for (0..pred_layers) |di| {
                const target_l = cur_l + 1 + di;
                predictor_mod.routeCpuTopK(x_cur, routers[target_l], @intCast(n_exp), @intCast(h), @intCast(top_k), logits_buf[0..n_exp], topk_scratch[0..top_k]);
                const gt = topk_trace[(s_idx * n_layers + target_l) * top_k ..][0..top_k];
                deltas[di].cpu_exact_r8 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt, 8);
                deltas[di].cpu_exact_r12 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt, 12);
                deltas[di].cpu_exact_r16 += predictor_mod.computeRecallAtK(logits_buf[0..n_exp], gt, 16);
                deltas[di].samples += 1;
            }
        }
    }

    // Phase 2: in-memory ANE predictor compile + evaluation (sync mode for
    // deterministic recall measurement).
    const device = try metal.Device.open();
    defer device.close();

    const ro_slices = try allocator.alloc([]const f16, routers.len);
    defer allocator.free(ro_slices);
    for (routers, 0..) |r, i| ro_slices[i] = r;

    const inmem_pcfg: predictor_mod.PredictorConfig = .{
        .num_layers = @intCast(n_layers),
        .num_experts = @intCast(n_exp),
        .hidden_size = @intCast(h),
        .lookahead_layers = max_la,
        .max_tokens = 1,
        .top_k = @intCast(top_k),
        .compute_units = .cpu_and_neural_engine,
        .enable_async_thread = false,
    };
    var inmem_pred = try predictor_mod.AneExpertPredictor.initFromRouterWeights(allocator, device, inmem_pcfg, ro_slices);
    defer inmem_pred.deinit(allocator);

    const vm_ane_before = try vmstat.Snapshot.capture();

    var bitsets: [predictor_mod.MAX_LOOKAHEAD]tree_mod.ExpertBitset = undefined;
    var prefetches: [32]predictor_mod.PrefetchCandidate = undefined;
    var ane_logits_buf: [predictor_mod.MAX_EXPERTS]f32 = undefined;

    var inmem_zc = true;
    var delta0_ane_sum: f64 = 0.0;

    for (0..eval_n) |s_idx| {
        for (0..n_layers) |cur_l| {
            const x_cur = hidden_trace[(s_idx * n_layers + cur_l) * h ..][0..h];
            if (cur_l + 1 >= n_layers) continue;
            try inmem_pred.writeInputHiddenF16(x_cur, 1);
            const pr = try inmem_pred.predictAhead(@intCast(cur_l), 1, 16, null, &bitsets, &prefetches);
            inmem_zc = inmem_zc and pr.all_outputs_zero_copy;
            for (0..pr.predicted_layers) |di| {
                const target_l = cur_l + 1 + di;
                const gt = topk_trace[(s_idx * n_layers + target_l) * top_k ..][0..top_k];
                try inmem_pred.copyLastLogitsF32(@intCast(cur_l), @intCast(di), 0, ane_logits_buf[0..n_exp]);
                deltas[di].ane_inmem_r8 += predictor_mod.computeRecallAtK(ane_logits_buf[0..n_exp], gt, 8);
                deltas[di].ane_inmem_r12 += predictor_mod.computeRecallAtK(ane_logits_buf[0..n_exp], gt, 12);
                deltas[di].ane_inmem_r16 += predictor_mod.computeRecallAtK(ane_logits_buf[0..n_exp], gt, 16);
            }
        }
    }

    // delta-0 ANE sanity: prediction for target `cur_l` when asked from
    // `cur_l - 1` — i.e. one-layer-ahead — is the closest ANE-side analogue;
    // true delta-0 equality is already covered by the CPU check.
    {
        const x0 = hidden_trace[0..h];
        for (0..n_layers - 1) |cur_l| {
            try inmem_pred.writeInputHiddenF16(hidden_trace[cur_l * h ..][0..h], 1);
            const pr = try inmem_pred.predictAhead(@intCast(cur_l), 1, 16, null, &bitsets, &prefetches);
            if (pr.predicted_layers == 0) continue;
            try inmem_pred.copyLastLogitsF32(@intCast(cur_l), 0, 0, ane_logits_buf[0..n_exp]);
            const gt = topk_trace[(0 * n_layers + cur_l + 1) * top_k ..][0..top_k];
            delta0_ane_sum += predictor_mod.computeRecallAtK(ane_logits_buf[0..n_exp], gt, 8);
        }
        _ = x0;
    }

    for (0..max_la) |di| {
        const denom: f64 = @floatFromInt(@max(deltas[di].samples, 1));
        deltas[di].cpu_exact_r8 /= denom;
        deltas[di].cpu_exact_r12 /= denom;
        deltas[di].cpu_exact_r16 /= denom;
        deltas[di].ane_inmem_r8 /= denom;
        deltas[di].ane_inmem_r12 /= denom;
        deltas[di].ane_inmem_r16 /= denom;
    }
    const delta0_cpu_r8 = delta0_cpu_sum / @as(f64, @floatFromInt(@max(delta0_samples, 1)));
    const delta0_ane_r8 = delta0_ane_sum / @as(f64, @floatFromInt(@max(n_layers - 1, 1)));

    // Steady-state ANE prediction latency.
    try inmem_pred.writeInputHiddenF16(hidden_trace[0..h], 1);
    for (0..4) |_| _ = try inmem_pred.predictAhead(0, 1, 16, null, &bitsets, &prefetches);
    const it0 = try vmstat.nowNs();
    for (0..opts.timed_iters) |_| _ = try inmem_pred.predictAhead(0, 1, 16, null, &bitsets, &prefetches);
    const it1 = try vmstat.nowNs();
    const inmem_ane_us = (@as(f64, @floatFromInt(it1 -| it0)) / @as(f64, @floatFromInt(opts.timed_iters))) / 1000.0;

    const vm_ane_after = try vmstat.Snapshot.capture();
    try vmstat.checkNoSwap(vm_ane_before, vm_ane_after);
    swapouts_total += vmstat.Snapshot.swapoutDelta(vm_ane_before, vm_ane_after);
    pageouts_total += vmstat.Snapshot.pageoutDelta(vm_ane_before, vm_ane_after);

    // Optional `.xlp` artifact parity evaluation: delta-1 recall@8 measured
    // through the exact runtime artifact inference path (fp16 weights, input
    // standardization, bottleneck SiLU MLP) over the same captured traces.
    var xlp_d1_sum: f64 = 0.0;
    var xlp_d1_samples: u64 = 0;
    if (opts.xlp_path) |xp| {
        if (xlp_mod.XlpPredictor.initFromFile(allocator, xp)) |xlp| {
            defer xlp.deinit(allocator);
            if (xlp.num_layers == n_layers and xlp.num_experts == n_exp and xlp.hidden_in == h) {
                for (0..eval_n) |s_idx| {
                    for (0..n_layers - 1) |cur_l| {
                        const x_cur = hidden_trace[(s_idx * n_layers + cur_l) * h ..][0..h];
                        const logits = xlp.inferDelta1(@intCast(cur_l), x_cur, null);
                        const gt = topk_trace[(s_idx * n_layers + cur_l + 1) * top_k ..][0..top_k];
                        xlp_d1_sum += predictor_mod.computeRecallAtK(logits, gt, 8);
                        xlp_d1_samples += 1;
                    }
                }
            } else {
                std.debug.print("bench-a2-graph: xlp artifact dims ({d}/{d}/{d}) do not match capture ({d}/{d}/{d}) — skipping\n", .{
                    xlp.num_layers, xlp.num_experts, xlp.hidden_in, n_layers, n_exp, h,
                });
            }
        } else |_| {
            std.debug.print("bench-a2-graph: failed to load xlp artifact — skipping parity eval\n", .{});
        }
    }
    const xlp_d1_r8 = xlp_d1_sum / @as(f64, @floatFromInt(@max(xlp_d1_samples, 1)));

    return .{
        .num_layers = @intCast(n_layers),
        .num_experts = @intCast(n_exp),
        .top_k = @intCast(top_k),
        .hidden_size = @intCast(h),
        .capture_steps = @intCast(steps),
        .max_lookahead = max_la,
        .measured_layer_us = measured_layer_us,
        .delta0_cpu_r8 = delta0_cpu_r8,
        .delta0_ane_r8 = delta0_ane_r8,
        .inmem_compile_ms = inmem_pred.totalCompileMs(),
        .inmem_ane_us = inmem_ane_us,
        .inmem_uses_ne = inmem_pred.usesNeuralEngine(),
        .inmem_zero_copy = inmem_zc,
        .xlp_d1_r8 = xlp_d1_r8,
        .xlp_d1_samples = xlp_d1_samples,
        .deltas = deltas,
        .swapouts_delta = swapouts_total,
        .pageouts_delta = pageouts_total,
    };
}

// ============================================================================
// M4.5 Bare-Metal ARMv9 SME2 Suite: Spike S7 + C13 Concurrent Bus Gate +
// ldnt1b L2 Preservation + L2-Resident Tree Router Calibration (`bench-m45`)
// ============================================================================

pub const BusContentionRow = struct {
    scenario: []const u8,
    sme_dtype: sme.PanelDType,
    sme_hint: sme.CacheHint,
    sme_m: u32,
    sme_n: u32,
    sme_k: u32,
    gpu_solo_gbs: f64,
    gpu_solo_us: f64,
    gpu_conc_gbs: f64,
    gpu_conc_us: f64,
    gpu_delta_pct: f64,
    sme_solo_us: f64,
    sme_solo_gbs: f64,
    sme_solo_gflops: f64,
    sme_conc_iters: u64,
    sme_conc_us: f64,
    sme_conc_gbs: f64,
    sme_conc_gflops: f64,
    aggregate_gbs: f64,
    net_speedup: f64,
    gate_pass: bool,
};

pub const LdntL2PreservationResult = struct {
    hot_bytes: usize,
    cold_total_bytes: usize,
    cold_experts: u32,
    hot_baseline_us: f64,
    hot_after_ld1_us: f64,
    hot_after_ldnt1_us: f64,
    cold_swiglu_ld1_us: f64,
    cold_swiglu_ldnt1_us: f64,
    eviction_overhead_ld1_pct: f64,
    eviction_overhead_ldnt1_pct: f64,
};

pub const RouterPredCalRow = struct {
    m: u32,
    sampled_layers: u32,
    num_experts: u32,
    hidden_size: u32,
    gpu_us: f64,
    sme2_us: f64,
    speedup: f64,
    topk_agreement: f64,
};

pub const M45Config = struct {
    run_full_s7: bool = true,
    // C13 Concurrent GPU + SME2 Bus Contention Sweep
    gpu_n: u32 = 4096,
    gpu_k: u32 = 4096,
    gpu_min_working_bytes: usize = 64 * 1024 * 1024,
    gpu_warmup_batches: u32 = 4,
    gpu_timed_batches: u32 = 24,
    gpu_dispatches_per_batch: u32 = 16,
    sme_l2_m: u32 = 16,
    sme_l2_n: u32 = 1024,
    sme_l2_k: u32 = 2048,
    sme_dram_m: u32 = 1,
    sme_dram_n: u32 = 4096,
    sme_dram_k: u32 = 4096,
    sme_dram_min_working_bytes: usize = 48 * 1024 * 1024,
    // C12/C13 ldnt1b L2 Preservation
    l2_pres_hot_m: u32 = 16,
    l2_pres_hot_n: u32 = 1024,
    l2_pres_hot_k: u32 = 2048,
    l2_pres_cold_h: u32 = 2048,
    l2_pres_cold_inter: u32 = 768,
    l2_pres_cold_experts: u32 = 6,
    l2_pres_reps: u32 = 5,
    // C13 L2-Resident Speculative Tree Router Calibration
    router_layers: u32 = 8,
    router_experts: u32 = 128,
    router_top_k: u32 = 8,
    router_hidden: u32 = 2048,
    router_moe_inter: u32 = 64,
    router_vocab: u32 = 256,
    router_reps: u32 = 9,
    timeout_ms: u64 = 30_000,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M45Report = struct {
    caps: sme.SmeCaps,
    s7: ?sme.SpikeS7Report,
    bus_rows: [3]BusContentionRow,
    ldnt_l2: LdntL2PreservationResult,
    router_cal: [3]RouterPredCalRow,
    router_bank_bytes: u64,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn write(self: *const M45Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.writeAll("\n=== M4.5 Bare-Metal ARMv9 SME2 Engine & C13 Concurrent Bus Suite ===\n\n");
        if (self.s7) |*s7| {
            try s7.write(out);
            try out.writeAll("\n");
        }

        try out.writeAll(
            \\--- C13 Concurrent Metal 4 GPU + CPU SME2 Unified-Bus Contention Gate (M4 120 GB/s) ---
            \\scenario              sme_shape         gpu_solo   gpu_conc  gpu_d% | sme_solo   sme_conc   agg_GB/s  net_spd  gate
            \\
        );
        for (self.bus_rows) |r| {
            var shp: [32]u8 = undefined;
            const s_str = std.fmt.bufPrint(&shp, "{s}:{d}x{d}x{d}", .{
                r.sme_dtype.label(),
                r.sme_m,
                r.sme_n,
                r.sme_k,
            }) catch unreachable;
            try out.print(
                \\{s: <21} {s: <17} {d: >6.2}GB/s {d: >6.2}GB/s {d: >6.1}% | {d: >7.1}us {d: >7.1}us {d: >8.2} {d: >7.2}x  {s}
                \\
            , .{
                r.scenario,
                s_str,
                r.gpu_solo_gbs,
                r.gpu_conc_gbs,
                r.gpu_delta_pct,
                r.sme_solo_us,
                r.sme_conc_us,
                r.aggregate_gbs,
                r.net_speedup,
                if (r.gate_pass) "PASS" else "FAIL",
            });
        }

        try out.print(
            \\
            \\--- C12/C13 ldnt1b Non-Temporal Cold-Expert L2 Cache Preservation ---
            \\ldnt_l2.hot_router_kib           {d:.1}
            \\ldnt_l2.cold_stream_mib          {d:.2} ({d} q4 SwiGLU experts)
            \\ldnt_l2.hot_baseline_us          {d:.2}
            \\ldnt_l2.hot_after_ld1_us         {d:.2} ({d:.1}% vs baseline)
            \\ldnt_l2.hot_after_ldnt1_us       {d:.2} ({d:.1}% vs baseline)
            \\ldnt_l2.cold_swiglu_ld1_us       {d:.2} /expert
            \\ldnt_l2.cold_swiglu_ldnt1_us     {d:.2} /expert
            \\
            \\--- C13 L2-Resident SME2 vs Metal 4 GPU Speculative Tree Router Prediction ---
            \\router_cal.bank_kib              {d:.1}
            \\M    shape (L x E x H)       gpu_us    sme2_us   speedup   topk_agree
            \\
        , .{
            @as(f64, @floatFromInt(self.ldnt_l2.hot_bytes)) / 1024.0,
            @as(f64, @floatFromInt(self.ldnt_l2.cold_total_bytes)) / (1024.0 * 1024.0),
            self.ldnt_l2.cold_experts,
            self.ldnt_l2.hot_baseline_us,
            self.ldnt_l2.hot_after_ld1_us,
            self.ldnt_l2.eviction_overhead_ld1_pct,
            self.ldnt_l2.hot_after_ldnt1_us,
            self.ldnt_l2.eviction_overhead_ldnt1_pct,
            self.ldnt_l2.cold_swiglu_ld1_us,
            self.ldnt_l2.cold_swiglu_ldnt1_us,
            @as(f64, @floatFromInt(self.router_bank_bytes)) / 1024.0,
        });
        for (self.router_cal) |rc| {
            var rshp: [28]u8 = undefined;
            const rs = std.fmt.bufPrint(&rshp, "{d}x{d}x{d}", .{
                rc.sampled_layers,
                rc.num_experts,
                rc.hidden_size,
            }) catch unreachable;
            try out.print(
                \\{d: <4} {s: <22} {d: >7.2}    {d: >7.2}   {d: >6.2}x   {d: >6.2}%
                \\
            , .{
                rc.m,
                rs,
                rc.gpu_us,
                rc.sme2_us,
                rc.speedup,
                rc.topk_agreement * 100.0,
            });
        }

        const swap_d = vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after);
        const page_d = vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after);
        try out.print(
            \\
            \\M4.5 Swap Check
            \\m45.swap.status                  ok
            \\m45.swap.swapouts_delta          {d}
            \\m45.swap.pageouts_delta          {d}
            \\
        , .{ swap_d, page_d });
    }
};

pub const M45Error = Error || sme.SpikeS7Error || qwen3.LoadError || qwen3.StepError || qos.Error;

fn fillPackedBenchBlob(
    allocator: std.mem.Allocator,
    dtype: sme.PanelDType,
    n: usize,
    k: usize,
    dst: []u8,
    seed: u64,
) M45Error!void {
    var st = seed ^ 0xA076_1D64_78BD_642F;
    if (!dtype.isQuantized()) {
        const tmp = try allocator.alloc(u16, n * k);
        defer allocator.free(tmp);
        const fdt: quant.FloatDType = if (dtype == .bf16) .bf16 else .f16;
        for (tmp) |*v| {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            const f: f32 = (@as(f32, @floatFromInt(st & 0xFFFF)) / 32768.0 - 1.0) * 0.125;
            v.* = quant.f32ToFloatBits(fdt, f);
        }
        try sme.packDensePanel64(dtype, tmp, n, k, dst);
    } else {
        const groups = k / sme.GROUP_SIZE;
        const mask: u8 = switch (dtype) {
            .q4_affine => 0x0F,
            .q3_affine => 0x07,
            .q2_affine => 0x03,
            else => unreachable,
        };
        const codes = try allocator.alloc(u8, n * k);
        defer allocator.free(codes);
        const sbs = try allocator.alloc(quant.ScaleBias, n * groups);
        defer allocator.free(sbs);
        for (codes) |*c| {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            c.* = @as(u8, @truncate(st)) & mask;
        }
        for (sbs) |*sb| {
            sb.* = .{ .scale = 0.03125, .bias = -0.125 };
        }
        try sme.packQuantAffinePanel64(dtype, codes, sbs, n, k, dst);
    }
}

fn medianF64Slice(samples: []f64) f64 {
    std.sort.pdq(f64, samples, {}, std.sort.asc(f64));
    return samples[samples.len / 2];
}

fn runConcurrentBusSweep(
    allocator: std.mem.Allocator,
    config: M45Config,
) M45Error![3]BusContentionRow {
    const facts = try sysinfo.Facts.read();
    const device = try metal.Device.open();
    defer device.close();
    const dev_info = try device.info();
    const host_profile = chip_profile_mod.ChipProfile.resolve(facts, dev_info.name(), dev_info.appleGpuFamily(), null);
    const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});

    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const pipes = try dequant.DequantPipelines.init(device, library);
    defer pipes.close();

    const gpu_case: Case = .{ .kind = .gemv_q3, .m = 1, .n = config.gpu_n, .k = config.gpu_k };
    const gpu_layout = try computeCaseLayout(gpu_case);
    const w_stride = amf.align64(gpu_layout.w_bytes);
    const sb_stride = amf.align64(gpu_layout.sb_bytes);
    const weight_pool_bytes = amf.align64(@max(w_stride, config.gpu_min_working_bytes));
    const num_slots: usize = @max(@as(usize, 1), weight_pool_bytes / w_stride);
    const sb_pool_bytes = num_slots * sb_stride;
    const raw_arena = weight_pool_bytes + sb_pool_bytes + amf.align64(gpu_layout.x_bytes) + amf.align64(gpu_layout.y_bytes) + 4 * page.APPLE_PAGE_SIZE;
    const arena_bytes = try page.alignUp(raw_arena);

    var arena = try arena_mod.WiredArena.init(arena_bytes, wired_budget);
    defer arena.deinit();
    const w_pool = try arena.allocAligned(weight_pool_bytes, 64);
    const sb_pool = try arena.allocAligned(sb_pool_bytes, 64);
    const x_raw = try arena.allocAligned(gpu_layout.x_bytes, 64);
    const y_raw = try arena.allocAligned(gpu_layout.y_bytes, 64);
    fillBenchBuffers(w_pool, sb_pool, x_raw, y_raw);

    const w_base_off = arena.offsetOf(w_pool.ptr);
    const sb_base_off = arena.offsetOf(sb_pool.ptr);
    const x_off = arena.offsetOf(x_raw.ptr);
    const y_off = arena.offsetOf(y_raw.ptr);

    const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
    defer gpu_buf.close();
    var compute = try metal.Compute.initWithFrames(device, 2);
    defer compute.close();
    try compute.makeResident(&.{gpu_buf});

    const runGpuWindow = struct {
        fn call(
            comp: *metal.Compute,
            dp: dequant.DequantPipelines,
            buf: metal.Buffer,
            wb: u64,
            sbb: u64,
            ws: usize,
            sbs: usize,
            ns: usize,
            xo: u64,
            yo: u64,
            gn: u32,
            gk: u32,
            batches: u32,
            disp_per: u32,
            timeout_ms: u64,
        ) M45Error!u64 {
            var cur: usize = 0;
            var last_sig: u64 = 0;
            const t0 = try vmstat.nowNs();
            for (0..batches) |_| {
                var frame = try comp.beginFrame(timeout_ms);
                errdefer frame.abort();
                for (0..disp_per) |d| {
                    const slot = cur % ns;
                    cur += 1;
                    try dp.encodeGemv(&frame, .q3, .{
                        .x = .{ .buffer = buf, .offset = xo },
                        .qweight = .{ .buffer = buf, .offset = wb + @as(u64, slot) * ws },
                        .scale_bias = .{ .buffer = buf, .offset = sbb + @as(u64, slot) * sbs },
                        .y = .{ .buffer = buf, .offset = yo },
                        .n = gn,
                        .k = gk,
                    }, d > 0);
                }
                last_sig = try frame.commit();
            }
            if (last_sig != 0) try comp.wait(last_sig, timeout_ms);
            const t1 = try vmstat.nowNs();
            return t1 -| t0;
        }
    }.call;

    // Warmup GPU DVFS
    _ = try runGpuWindow(&compute, pipes, gpu_buf, w_base_off, sb_base_off, w_stride, sb_stride, num_slots, x_off, y_off, config.gpu_n, config.gpu_k, config.gpu_warmup_batches, config.gpu_dispatches_per_batch, config.timeout_ms);

    const gpu_disps: u64 = @as(u64, config.gpu_timed_batches) * config.gpu_dispatches_per_batch;
    const gpu_total_bytes: f64 = @as(f64, @floatFromInt(gpu_layout.bytes_per_dispatch)) * @as(f64, @floatFromInt(gpu_disps));

    // Measure GPU solo baseline (median of 3 windows)
    var gpu_solo_ns_arr: [3]f64 = undefined;
    for (0..3) |rep| {
        const ns = try runGpuWindow(&compute, pipes, gpu_buf, w_base_off, sb_base_off, w_stride, sb_stride, num_slots, x_off, y_off, config.gpu_n, config.gpu_k, config.gpu_timed_batches, config.gpu_dispatches_per_batch, config.timeout_ms);
        gpu_solo_ns_arr[rep] = @floatFromInt(@max(ns, 1));
    }
    const gpu_solo_ns = medianF64Slice(&gpu_solo_ns_arr);
    const gpu_solo_gbs = gpu_total_bytes / gpu_solo_ns;
    const gpu_solo_us = (gpu_solo_ns / @as(f64, @floatFromInt(gpu_disps))) / 1000.0;

    // Prepare persistent SME2 dispatcher
    const max_sme_k: usize = @max(@as(usize, config.sme_l2_k), @as(usize, config.sme_dram_k));
    var disp = try sme.SmeDispatcher.init(allocator, .{
        .a_pack_u16_cap = 32 * @max(max_sme_k, sme.GROUP_SIZE),
        .x_sums_f32_cap = @max(@as(usize, 64), 4 * (@max(max_sme_k, sme.GROUP_SIZE) / sme.GROUP_SIZE)),
    });
    defer disp.deinit();

    const ScenarioSpec = struct {
        name: []const u8,
        dtype: sme.PanelDType,
        hint: sme.CacheHint,
        m: u32,
        n: u32,
        k: u32,
        min_working_bytes: usize,
    };
    const scenarios = [_]ScenarioSpec{
        .{
            .name = "gpu+sme2_l2_router",
            .dtype = .bf16,
            .hint = .temporal,
            .m = config.sme_l2_m,
            .n = config.sme_l2_n,
            .k = config.sme_l2_k,
            .min_working_bytes = 0,
        },
        .{
            .name = "gpu+sme2_dram_ld1",
            .dtype = .q4_affine,
            .hint = .temporal,
            .m = config.sme_dram_m,
            .n = config.sme_dram_n,
            .k = config.sme_dram_k,
            .min_working_bytes = config.sme_dram_min_working_bytes,
        },
        .{
            .name = "gpu+sme2_dram_ldnt1",
            .dtype = .q4_affine,
            .hint = .non_temporal,
            .m = config.sme_dram_m,
            .n = config.sme_dram_n,
            .k = config.sme_dram_k,
            .min_working_bytes = config.sme_dram_min_working_bytes,
        },
    };

    const WorkerCtx = struct {
        disp: *sme.SmeDispatcher,
        cfg: sme.GemmConfig,
        a: []const u16,
        w_ring: []const u8,
        w_stride: usize,
        slabs: usize,
        out: []f32,
        m: usize,
        n: usize,
        k: usize,
        ready: std.atomic.Value(bool) = .init(false),
        stop: std.atomic.Value(bool) = .init(false),
        iters: std.atomic.Value(u64) = .init(0),
        err: ?sme.Error = null,
        qos_err: ?qos.Error = null,

        fn mainFn(ctx: *@This()) void {
            qos.steerPerformanceCore(.user_interactive) catch |e| {
                ctx.qos_err = e;
                ctx.ready.store(true, .release);
                return;
            };
            // Warmup one call so thread is active on a P-core before signalling ready.
            ctx.disp.gemmF32(ctx.cfg, ctx.a, ctx.w_ring[0..ctx.w_stride], null, ctx.out, ctx.m, ctx.n, ctx.k) catch |e| {
                ctx.err = e;
                ctx.ready.store(true, .release);
                return;
            };
            ctx.ready.store(true, .release);

            var idx: usize = 1;
            var local_iters: u64 = 0;
            while (!ctx.stop.load(.acquire)) {
                const slab = idx % ctx.slabs;
                ctx.disp.gemmF32(ctx.cfg, ctx.a, ctx.w_ring[slab * ctx.w_stride ..][0..ctx.w_stride], null, ctx.out, ctx.m, ctx.n, ctx.k) catch |e| {
                    ctx.err = e;
                    break;
                };
                idx += 1;
                local_iters += 1;
            }
            ctx.iters.store(local_iters, .release);
        }
    };

    var rows: [3]BusContentionRow = undefined;
    for (scenarios, 0..) |sc, si| {
        const m: usize = sc.m;
        const n: usize = sc.n;
        const k: usize = sc.k;
        const w_bytes = try sme.packedBlobBytes(sc.dtype, n, k);
        const slabs: usize = if (sc.min_working_bytes == 0)
            1
        else
            @max(@as(usize, 2), (sc.min_working_bytes + w_bytes - 1) / w_bytes);
        const w_ring = try allocator.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), slabs * w_bytes);
        defer allocator.free(w_ring);
        try fillPackedBenchBlob(allocator, sc.dtype, n, k, w_ring[0..w_bytes], 0x45B0 + si);
        for (1..slabs) |s_idx| {
            @memcpy(w_ring[s_idx * w_bytes ..][0..w_bytes], w_ring[0..w_bytes]);
        }

        const a_u16 = try allocator.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), m * k);
        defer allocator.free(a_u16);
        const act_dt: quant.FloatDType = if (sc.dtype.activationIsBf16()) .bf16 else .f16;
        for (a_u16, 0..) |*v, i| {
            v.* = quant.f32ToFloatBits(act_dt, (@as(f32, @floatFromInt(i % 13)) - 6.0) * 0.0625);
        }
        const out_f32 = try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m * n);
        defer allocator.free(out_f32);

        const gcfg: sme.GemmConfig = .{ .dtype = sc.dtype, .cache_hint = sc.hint };
        // Measure SME2 solo baseline
        for (0..3) |_| {
            try disp.gemmF32(gcfg, a_u16, w_ring[0..w_bytes], null, out_f32, m, n, k);
        }
        const solo_reps: usize = if (slabs == 1) 15 else 7;
        var solo_samples: [15]f64 = undefined;
        for (0..solo_reps) |r| {
            const slab = r % slabs;
            const t0 = try vmstat.nowNs();
            try disp.gemmF32(gcfg, a_u16, w_ring[slab * w_bytes ..][0..w_bytes], null, out_f32, m, n, k);
            const t1 = try vmstat.nowNs();
            solo_samples[r] = @as(f64, @floatFromInt(@max(t1 -| t0, 1))) / 1000.0;
        }
        const sme_solo_us = medianF64Slice(solo_samples[0..solo_reps]);
        const sme_bytes: f64 = @floatFromInt(w_bytes + m * k * 2 + m * n * 4);
        const sme_flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
        const sme_solo_gbs = sme_bytes / (sme_solo_us * 1000.0);
        const sme_solo_gflops = sme_flops / (sme_solo_us * 1000.0);

        // Concurrent window: SME2 thread runs continuously while GPU executes timed window.
        var wctx: WorkerCtx = .{
            .disp = &disp,
            .cfg = gcfg,
            .a = a_u16,
            .w_ring = w_ring,
            .w_stride = w_bytes,
            .slabs = slabs,
            .out = out_f32,
            .m = m,
            .n = n,
            .k = k,
        };
        const th = try std.Thread.spawn(.{}, WorkerCtx.mainFn, .{&wctx});
        while (!wctx.ready.load(.acquire)) {
            std.atomic.spinLoopHint();
        }
        const conc_ns = runGpuWindow(&compute, pipes, gpu_buf, w_base_off, sb_base_off, w_stride, sb_stride, num_slots, x_off, y_off, config.gpu_n, config.gpu_k, config.gpu_timed_batches, config.gpu_dispatches_per_batch, config.timeout_ms) catch |e| {
            wctx.stop.store(true, .release);
            th.join();
            return e;
        };
        wctx.stop.store(true, .release);
        th.join();
        if (wctx.qos_err) |qe| return qe;
        if (wctx.err) |we| return we;

        const conc_ns_f: f64 = @floatFromInt(@max(conc_ns, 1));
        const gpu_conc_gbs = gpu_total_bytes / conc_ns_f;
        const gpu_conc_us = (conc_ns_f / @as(f64, @floatFromInt(gpu_disps))) / 1000.0;
        const gpu_delta_pct = (gpu_conc_gbs / gpu_solo_gbs - 1.0) * 100.0;

        const sme_iters = wctx.iters.load(.acquire);
        const sme_conc_us: f64 = if (sme_iters > 0) (conc_ns_f / @as(f64, @floatFromInt(sme_iters))) / 1000.0 else 0.0;
        const sme_conc_gbs: f64 = if (sme_iters > 0) (sme_bytes * @as(f64, @floatFromInt(sme_iters))) / conc_ns_f else 0.0;
        const sme_conc_gflops: f64 = if (sme_iters > 0) (sme_flops * @as(f64, @floatFromInt(sme_iters))) / conc_ns_f else 0.0;

        // Combined heterogeneous work-rate speedup:
        // (T_seq = T_gpu_solo + N_sme * T_sme_solo) / T_conc
        // = (gpu_conc_gbs / gpu_solo_gbs) + (sme_conc_gflops / sme_solo_gflops)
        const net_speedup = (gpu_conc_gbs / gpu_solo_gbs) +
            (if (sme_solo_gflops > 0.0) sme_conc_gflops / sme_solo_gflops else 0.0);

        rows[si] = .{
            .scenario = sc.name,
            .sme_dtype = sc.dtype,
            .sme_hint = sc.hint,
            .sme_m = sc.m,
            .sme_n = sc.n,
            .sme_k = sc.k,
            .gpu_solo_gbs = gpu_solo_gbs,
            .gpu_solo_us = gpu_solo_us,
            .gpu_conc_gbs = gpu_conc_gbs,
            .gpu_conc_us = gpu_conc_us,
            .gpu_delta_pct = gpu_delta_pct,
            .sme_solo_us = sme_solo_us,
            .sme_solo_gbs = sme_solo_gbs,
            .sme_solo_gflops = sme_solo_gflops,
            .sme_conc_iters = sme_iters,
            .sme_conc_us = sme_conc_us,
            .sme_conc_gbs = sme_conc_gbs,
            .sme_conc_gflops = sme_conc_gflops,
            .aggregate_gbs = gpu_conc_gbs + sme_conc_gbs,
            .net_speedup = net_speedup,
            .gate_pass = host_profile.passesC13CoexecGate(net_speedup),
        };
    }

    return rows;
}

fn runLdntL2PreservationBench(
    allocator: std.mem.Allocator,
    config: M45Config,
) M45Error!LdntL2PreservationResult {
    const hot_m: usize = config.l2_pres_hot_m;
    const hot_n: usize = config.l2_pres_hot_n;
    const hot_k: usize = config.l2_pres_hot_k;
    const cold_h: usize = config.l2_pres_cold_h;
    const cold_inter: usize = config.l2_pres_cold_inter;
    const cold_cnt: usize = @max(@as(usize, 1), config.l2_pres_cold_experts);

    const max_k = @max(hot_k, @max(cold_h, cold_inter));
    var disp = try sme.SmeDispatcher.init(allocator, .{
        .a_pack_u16_cap = 32 * @max(max_k, sme.GROUP_SIZE),
        .x_sums_f32_cap = @max(@as(usize, 64), 4 * (@max(max_k, sme.GROUP_SIZE) / sme.GROUP_SIZE)),
    });
    defer disp.deinit();

    const hot_w_bytes = try sme.packedBlobBytes(.bf16, hot_n, hot_k);
    const hot_w = try allocator.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), hot_w_bytes);
    defer allocator.free(hot_w);
    try fillPackedBenchBlob(allocator, .bf16, hot_n, hot_k, hot_w, 0x4512);

    const hot_a = try allocator.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), hot_m * hot_k);
    defer allocator.free(hot_a);
    for (hot_a, 0..) |*v, i| v.* = quant.f32ToBf16((@as(f32, @floatFromInt(i % 11)) - 5.0) * 0.0625);
    const hot_out = try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), hot_m * hot_n);
    defer allocator.free(hot_out);

    const gu_bytes = try sme.packedBlobBytes(.q4_affine, cold_inter, cold_h);
    const dn_bytes = try sme.packedBlobBytes(.q4_affine, cold_h, cold_inter);
    const one_exp_bytes = 2 * gu_bytes + dn_bytes;
    const cold_slab = try allocator.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), cold_cnt * one_exp_bytes);
    defer allocator.free(cold_slab);
    try fillPackedBenchBlob(allocator, .q4_affine, cold_inter, cold_h, cold_slab[0..gu_bytes], 0x4513);
    try fillPackedBenchBlob(allocator, .q4_affine, cold_inter, cold_h, cold_slab[gu_bytes .. 2 * gu_bytes], 0x4514);
    try fillPackedBenchBlob(allocator, .q4_affine, cold_h, cold_inter, cold_slab[2 * gu_bytes .. one_exp_bytes], 0x4515);
    for (1..cold_cnt) |ei| {
        @memcpy(cold_slab[ei * one_exp_bytes ..][0..one_exp_bytes], cold_slab[0..one_exp_bytes]);
    }

    const cold_x = try allocator.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), cold_h);
    defer allocator.free(cold_x);
    for (cold_x, 0..) |*v, i| v.* = quant.f32ToFloatBits(.f16, (@as(f32, @floatFromInt(i % 9)) - 4.0) * 0.0625);
    const up_scr = try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), cold_inter);
    defer allocator.free(up_scr);
    const inter_scr = try allocator.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), cold_inter);
    defer allocator.free(inter_scr);
    const dn_out = try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), cold_h);
    defer allocator.free(dn_out);

    const reps: usize = @min(@max(@as(usize, 1), config.l2_pres_reps), 9);
    var base_samples: [9]f64 = undefined;
    var ld1_samples: [9]f64 = undefined;
    var ldnt1_samples: [9]f64 = undefined;
    var swiglu_ld1_samples: [9]f64 = undefined;
    var swiglu_ldnt1_samples: [9]f64 = undefined;

    const hot_cfg: sme.GemmConfig = .{ .dtype = .bf16, .cache_hint = .temporal };
    for (0..3) |_| {
        try disp.gemmF32(hot_cfg, hot_a, hot_w, null, hot_out, hot_m, hot_n, hot_k);
    }

    for (0..reps) |r| {
        // Warm hot router into L2, measure L2-hot baseline.
        try disp.gemmF32(hot_cfg, hot_a, hot_w, null, hot_out, hot_m, hot_n, hot_k);
        const tb0 = try vmstat.nowNs();
        try disp.gemmF32(hot_cfg, hot_a, hot_w, null, hot_out, hot_m, hot_n, hot_k);
        const tb1 = try vmstat.nowNs();
        base_samples[r] = @as(f64, @floatFromInt(@max(tb1 -| tb0, 1))) / 1000.0;

        // Sweep cold experts with temporal `ld1b`, then immediately measure hot router.
        const tc0 = try vmstat.nowNs();
        for (0..cold_cnt) |ei| {
            const base = ei * one_exp_bytes;
            try qwen3.Qwen3Model.evalSwiGluExpertSme2(
                &disp,
                .q4_affine,
                .affine_scale_bias,
                .temporal,
                cold_slab[base .. base + gu_bytes],
                cold_slab[base + gu_bytes .. base + 2 * gu_bytes],
                cold_slab[base + 2 * gu_bytes .. base + one_exp_bytes],
                cold_x,
                up_scr,
                inter_scr,
                dn_out,
                null,
                1,
                cold_h,
                cold_inter,
            );
        }
        const tc1 = try vmstat.nowNs();
        swiglu_ld1_samples[r] = (@as(f64, @floatFromInt(@max(tc1 -| tc0, 1))) / @as(f64, @floatFromInt(cold_cnt))) / 1000.0;

        const ta0 = try vmstat.nowNs();
        try disp.gemmF32(hot_cfg, hot_a, hot_w, null, hot_out, hot_m, hot_n, hot_k);
        const ta1 = try vmstat.nowNs();
        ld1_samples[r] = @as(f64, @floatFromInt(@max(ta1 -| ta0, 1))) / 1000.0;

        // Re-warm hot router into L2, then sweep cold experts with non-temporal `ldnt1b`.
        try disp.gemmF32(hot_cfg, hot_a, hot_w, null, hot_out, hot_m, hot_n, hot_k);
        const tnt0 = try vmstat.nowNs();
        for (0..cold_cnt) |ei| {
            const base = ei * one_exp_bytes;
            try qwen3.Qwen3Model.evalSwiGluExpertSme2(
                &disp,
                .q4_affine,
                .affine_scale_bias,
                .non_temporal,
                cold_slab[base .. base + gu_bytes],
                cold_slab[base + gu_bytes .. base + 2 * gu_bytes],
                cold_slab[base + 2 * gu_bytes .. base + one_exp_bytes],
                cold_x,
                up_scr,
                inter_scr,
                dn_out,
                null,
                1,
                cold_h,
                cold_inter,
            );
        }
        const tnt1 = try vmstat.nowNs();
        swiglu_ldnt1_samples[r] = (@as(f64, @floatFromInt(@max(tnt1 -| tnt0, 1))) / @as(f64, @floatFromInt(cold_cnt))) / 1000.0;

        const tn0 = try vmstat.nowNs();
        try disp.gemmF32(hot_cfg, hot_a, hot_w, null, hot_out, hot_m, hot_n, hot_k);
        const tn1 = try vmstat.nowNs();
        ldnt1_samples[r] = @as(f64, @floatFromInt(@max(tn1 -| tn0, 1))) / 1000.0;
    }

    const base_us = medianF64Slice(base_samples[0..reps]);
    const after_ld1 = medianF64Slice(ld1_samples[0..reps]);
    const after_ldnt1 = medianF64Slice(ldnt1_samples[0..reps]);

    return .{
        .hot_bytes = hot_w_bytes,
        .cold_total_bytes = cold_cnt * one_exp_bytes,
        .cold_experts = @intCast(cold_cnt),
        .hot_baseline_us = base_us,
        .hot_after_ld1_us = after_ld1,
        .hot_after_ldnt1_us = after_ldnt1,
        .cold_swiglu_ld1_us = medianF64Slice(swiglu_ld1_samples[0..reps]),
        .cold_swiglu_ldnt1_us = medianF64Slice(swiglu_ldnt1_samples[0..reps]),
        .eviction_overhead_ld1_pct = (after_ld1 / base_us - 1.0) * 100.0,
        .eviction_overhead_ldnt1_pct = (after_ldnt1 / base_us - 1.0) * 100.0,
    };
}

fn runRouterPredCalibrationBench(
    allocator: std.mem.Allocator,
    config: M45Config,
) M45Error!struct { rows: [3]RouterPredCalRow, bank_bytes: u64 } {
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .default_float_dtype = .bf16,
        .vocab_size = config.router_vocab,
        .hidden_size = config.router_hidden,
        .num_hidden_layers = config.router_layers,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .moe_intermediate_size = config.router_moe_inter,
        .num_experts = config.router_experts,
        .num_experts_per_tok = config.router_top_k,
        .norm_topk_prob = true,
    };
    const img = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .q3_affine,
        .norm_dtype = .bf16,
        .router_dtype = .q3_affine,
        .expert_dtype = .q3_affine,
    }, 0x45C13A);
    defer allocator.free(img);

    var model = try qwen3.Qwen3Model.loadFromBytes(allocator, img, cfg, .{
        .max_seq_len = 32,
        .chunk_tokens = 16,
        .max_tree_nodes = 16,
        .verify_crcs = false,
        .sme_router_mode = .auto,
    });
    defer model.deinit(allocator);

    const cal = model.routerPredCalibration();
    const ms = [_]u32{ 1, 8, 16 };
    const reps: usize = @min(@max(@as(usize, 1), config.router_reps), 15);
    var gpu_bs: [16 * qwen3.MAX_EXPERT_PRED_LAYERS]tree_mod.ExpertBitset = undefined;
    var sme_bs: [16 * qwen3.MAX_EXPERT_PRED_LAYERS]tree_mod.ExpertBitset = undefined;
    var rows: [3]RouterPredCalRow = undefined;

    for (ms, 0..) |m_u32, mi| {
        const m: usize = m_u32;
        var toks: [16]u32 = undefined;
        for (0..m) |i| toks[i] = @intCast((i * 17 + 3) % cfg.vocab_size);

        // Warmup + correctness overlap check
        const sg = try model.predictMoEExpertsForTokensGpu(toks[0..m], &gpu_bs);
        const ss = try model.predictMoEExpertsForTokensSme2(toks[0..m], &sme_bs);
        var overlap: usize = 0;
        const total = m * @as(usize, ss) * cfg.num_experts_per_tok;
        for (0..m * ss) |i| {
            overlap += gpu_bs[i].intersectWith(sme_bs[i]).count();
        }
        const agree = if (total > 0) @as(f64, @floatFromInt(overlap)) / @as(f64, @floatFromInt(total)) else 1.0;

        var gpu_samples: [15]f64 = undefined;
        var sme_samples: [15]f64 = undefined;
        for (0..reps) |r| {
            const tg0 = try vmstat.nowNs();
            _ = try model.predictMoEExpertsForTokensGpu(toks[0..m], &gpu_bs);
            const tg1 = try vmstat.nowNs();
            gpu_samples[r] = @as(f64, @floatFromInt(@max(tg1 -| tg0, 1))) / 1000.0;

            const ts0 = try vmstat.nowNs();
            _ = try model.predictMoEExpertsForTokensSme2(toks[0..m], &sme_bs);
            const ts1 = try vmstat.nowNs();
            sme_samples[r] = @as(f64, @floatFromInt(@max(ts1 -| ts0, 1))) / 1000.0;
        }
        const g_us = medianF64Slice(gpu_samples[0..reps]);
        const s_us = medianF64Slice(sme_samples[0..reps]);
        rows[mi] = .{
            .m = m_u32,
            .sampled_layers = sg,
            .num_experts = cfg.num_experts,
            .hidden_size = cfg.hidden_size,
            .gpu_us = g_us,
            .sme2_us = s_us,
            .speedup = g_us / s_us,
            .topk_agreement = agree,
        };
    }
    return .{ .rows = rows, .bank_bytes = cal.bank_bytes };
}

pub fn runM45WithConfig(allocator: std.mem.Allocator, config: M45Config) M45Error!M45Report {
    const caps = try sme.SmeCaps.probe();
    const vm_before = try vmstat.Snapshot.capture();

    const s7: ?sme.SpikeS7Report = if (config.run_full_s7)
        try sme.runSpikeS7Standalone(allocator)
    else
        null;

    const bus_rows = try runConcurrentBusSweep(allocator, config);
    const ldnt_l2 = try runLdntL2PreservationBench(allocator, config);
    const rcal = try runRouterPredCalibrationBench(allocator, config);

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    return .{
        .caps = caps,
        .s7 = s7,
        .bus_rows = bus_rows,
        .ldnt_l2 = ldnt_l2,
        .router_cal = rcal.rows,
        .router_bank_bytes = rcal.bank_bytes,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM45(allocator: std.mem.Allocator) M45Error!M45Report {
    return runM45WithConfig(allocator, .{});
}

// ---------------------------------------------------------------------------
// M5 Serving, Pipelining, C6 N-Gram & ADR-0017 GSQ+RCO Hybrid Quant Suite
// ---------------------------------------------------------------------------

pub const DEFAULT_M5_Q2_CASES = [_]Case{
    .{ .kind = .gemv_q2, .m = 1, .n = 2048, .k = 2048 },
    .{ .kind = .gemv_q2, .m = 1, .n = 6144, .k = 2048 },
    .{ .kind = .gemv_q2, .m = 1, .n = 2048, .k = 768 },
    .{ .kind = .gemv_q2, .m = 1, .n = 4096, .k = 4096 },
    .{ .kind = .gemm_q2, .m = 16, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_q2, .m = 16, .n = 4096, .k = 4096 },
    .{ .kind = .gemm_q2, .m = 64, .n = 2048, .k = 2048 },
    .{ .kind = .gemm_q2, .m = 64, .n = 4096, .k = 4096 },
};

pub const M5Config = struct {
    q2_cases: []const Case = &DEFAULT_M5_Q2_CASES,
    q2_min_working_set_bytes: usize = 64 * 1024 * 1024,
    q2_warmup_batches: u32 = 4,
    q2_gemv_timed_batches: u32 = 8,
    q2_gemv_dispatches_per_batch: u32 = 32,
    q2_gemm_timed_batches: u32 = 4,
    q2_gemm_dispatches_per_batch: u32 = 16,

    hetero_moe_hidden: u32 = 2048,
    hetero_moe_inter: u32 = 768,
    hetero_moe_experts: u32 = 128,
    hetero_moe_top_k: u32 = 8,
    hetero_moe_shared_m8: u32 = 24,
    hetero_moe_warmup_batches: u32 = 4,
    hetero_moe_timed_batches: u32 = 8,
    hetero_moe_dispatches_per_batch: u32 = 8,

    ngram_temp_dir: ?[]const u8 = null,
    ngram_buckets: u32 = 256,
    ngram_entries_per_bucket: u32 = 4,
    ngram_cache_pages: usize = 32,
    ngram_cold_queries: usize = 64,
    ngram_cache_queries: usize = 256,

    pearl_layers: u32 = 4,
    pearl_hidden: u32 = 512,
    pearl_inter: u32 = 1536,
    pearl_vocab: u32 = 256,
    pearl_gen_tokens: usize = 20,

    server_health_iters: usize = 64,
    server_steady_iters: usize = 16,
    server_concurrent_clients: usize = 8,
    server_tokens_per_req: u32 = 16,

    timeout_ms: u64 = 30_000,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const HeteroMoeRow = struct {
    label: []const u8,
    m: u32,
    num_experts: u32,
    top_k: u32,
    unique_experts: u32,
    active_buckets: u32,
    bytes_per_disp: u64,
    latency_us: f64,
    effective_gbs: f64,
    bus_pct: f64,
    vs_q4_bytes_pct: f64,
};

pub const NgramBenchResult = struct {
    file_bytes: u64,
    num_buckets: u32,
    total_entries: u64,
    wired_kib: u64,
    cold_nvme_p50_us: f64,
    cold_nvme_p99_us: f64,
    cache_hit_p50_us: f64,
    prefetch_hit_p50_us: f64,
    queries: u64,
    hits: u64,
    seed_hits: u64,
    nvme_reads: u64,
};

pub const PearlSynthBenchResult = struct {
    has_own_queue: bool,
    bit_exact_off: bool,
    bit_exact_on: bool,
    base_tok_per_s: f64,
    off_tok_per_s: f64,
    on_tok_per_s: f64,
    mean_accept_len: f64,
    pearl_rounds: u64,
    pearl_hits: u64,
    pearl_rollbacks: u64,
    pearl_saved_ms: f64,
};

pub const ServerBenchResult = struct {
    health_p50_us: f64,
    single_ttft_p50_us: f64,
    single_e2e_p50_us: f64,
    concurrent_clients: u32,
    concurrent_ttft_p50_us: f64,
    concurrent_ttft_p99_us: f64,
    concurrent_tok_per_s: f64,
    steady_malloc_blocks_delta: i64,
    steady_malloc_bytes_delta: i64,
    all_ok: bool,
};

pub const M5Report = struct {
    q2_cases: []CaseResult,
    hetero_moe_rows: [8]HeteroMoeRow,
    ngram: NgramBenchResult,
    pearl: PearlSynthBenchResult,
    server: ServerBenchResult,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn deinit(self: *M5Report, allocator: std.mem.Allocator) void {
        allocator.free(self.q2_cases);
        self.q2_cases = &.{};
    }

    pub fn write(self: *const M5Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\=== M5 Serving, Pipelining, C6 NVMe N-Gram & ADR-0017 GSQ+RCO Hybrid Quant Suite ===
            \\
            \\--- G13 Metal 4 q2_affine Kernel Bandwidth Calibration ---
            \\kernel    shape              bytes/disp   slots   latency(us)   beta(GB/s)   bus(%)
            \\
        , .{});
        for (self.q2_cases) |res| {
            var shape_buf: [40]u8 = undefined;
            const shape = std.fmt.bufPrint(&shape_buf, "{d}x{d}x{d}", .{
                res.case.m,
                res.case.n,
                res.case.k,
            }) catch unreachable;
            try out.print(
                \\{s: <9} {s: <18} {d: >10}   {d: >5}   {d: >11.2}   {d: >10.2}   {d: >6.1}
                \\
            , .{
                res.case.kind.label(),
                shape,
                res.bytes_per_dispatch,
                res.weight_slots,
                res.latencyUs(),
                res.effectiveBandwidthGbs(),
                res.busUtilizationPct(),
            });
        }

        try out.print(
            \\
            \\--- G13 Scheme-Bucketed Heterogeneous MoE ({{q2, q3, q4}}) vs Uniform CSR Gather ---
            \\profile          m    E    k   U    bkts    bytes/disp   vs_q4(%)   latency(us)   beta(GB/s)   bus(%)
            \\
        , .{});
        for (self.hetero_moe_rows) |row| {
            try out.print(
                \\{s: <16} {d: <4} {d: <4} {d: <3} {d: <4} {d: <7} {d: >10}   {d: >8.1}   {d: >11.2}   {d: >10.2}   {d: >6.1}
                \\
            , .{
                row.label,
                row.m,
                row.num_experts,
                row.top_k,
                row.unique_experts,
                row.active_buckets,
                row.bytes_per_disp,
                row.vs_q4_bytes_pct,
                row.latency_us,
                row.effective_gbs,
                row.bus_pct,
            });
        }

        try out.print(
            \\
            \\--- C6 F_NOCACHE NVMe .ang N-Gram Lookup Latency ---
            \\ngram.file_bytes                 {d}
            \\ngram.buckets                    {d}
            \\ngram.total_entries              {d}
            \\ngram.wired_cache_kib            {d}
            \\ngram.cold_nvme_p50_us           {d:.2}
            \\ngram.cold_nvme_p99_us           {d:.2}
            \\ngram.cache_hit_p50_us           {d:.2}
            \\ngram.prefetch_hit_p50_us        {d:.2}
            \\ngram.queries                    {d}
            \\ngram.hits                       {d}
            \\ngram.seed_hits                  {d}
            \\ngram.nvme_reads                 {d}
            \\
            \\--- D8 PEARL Async Pipelined Small-Draft Synthetic Parity & Overlap ---
            \\pearl_synth.own_compute_queue    {s}
            \\pearl_synth.bit_exact_off        {s}
            \\pearl_synth.bit_exact_on         {s}
            \\pearl_synth.base_tok_per_s       {d:.2}
            \\pearl_synth.off_tok_per_s        {d:.2}
            \\pearl_synth.on_tok_per_s         {d:.2}
            \\pearl_synth.mean_accept_len      {d:.3}
            \\pearl_synth.pearl_rounds         {d}
            \\pearl_synth.pearl_hits           {d}
            \\pearl_synth.pearl_rollbacks      {d}
            \\pearl_synth.pearl_saved_ms       {d:.3}
            \\
        , .{
            self.ngram.file_bytes,
            self.ngram.num_buckets,
            self.ngram.total_entries,
            self.ngram.wired_kib,
            self.ngram.cold_nvme_p50_us,
            self.ngram.cold_nvme_p99_us,
            self.ngram.cache_hit_p50_us,
            self.ngram.prefetch_hit_p50_us,
            self.ngram.queries,
            self.ngram.hits,
            self.ngram.seed_hits,
            self.ngram.nvme_reads,
            if (self.pearl.has_own_queue) "yes" else "no",
            if (self.pearl.bit_exact_off) "yes" else "no",
            if (self.pearl.bit_exact_on) "yes" else "no",
            self.pearl.base_tok_per_s,
            self.pearl.off_tok_per_s,
            self.pearl.on_tok_per_s,
            self.pearl.mean_accept_len,
            self.pearl.pearl_rounds,
            self.pearl.pearl_hits,
            self.pearl.pearl_rollbacks,
            self.pearl.pearl_saved_ms,
        });
        try out.print(
            \\
            \\--- C7 + C8 kqueue HTTP/1.1 + SSE Server Loopback Microbenchmark ---
            \\server.health_p50_us             {d:.2}
            \\server.single_ttft_p50_us        {d:.2}
            \\server.single_e2e_p50_us         {d:.2}
            \\server.concurrent_clients        {d}
            \\server.concurrent_ttft_p50_us    {d:.2}
            \\server.concurrent_ttft_p99_us    {d:.2}
            \\server.concurrent_tok_per_s      {d:.1}
            \\server.steady_malloc_blocks      {d}
            \\server.steady_malloc_bytes       {d}
            \\server.all_ok                    {s}
            \\
            \\M5 Swap Check
            \\m5.swap.status                   ok
            \\m5.swap.swapouts_delta           {d}
            \\m5.swap.pageouts_delta           {d}
            \\
        , .{
            self.server.health_p50_us,
            self.server.single_ttft_p50_us,
            self.server.single_e2e_p50_us,
            self.server.concurrent_clients,
            self.server.concurrent_ttft_p50_us,
            self.server.concurrent_ttft_p99_us,
            self.server.concurrent_tok_per_s,
            self.server.steady_malloc_blocks_delta,
            self.server.steady_malloc_bytes_delta,
            if (self.server.all_ok) "yes" else "no",
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

pub const M5Error = Error || moe.WorkspaceError || moe.EncodeError ||
    ngram_nvme.BuildError || ngram_nvme.OpenError || ngram_nvme.QueryError ||
    qwen3.LoadError || qwen3.StepError || draft_mod.DraftLoadError ||
    engine_mod.InitError || engine_mod.RunError || server_mod.Error ||
    error{ LoopbackFailed, PathTooLong, BenchParityFailed };

fn percentileF64(samples: []f64, pct: f64) f64 {
    if (samples.len == 0) return 0.0;
    std.sort.pdq(f64, samples, {}, std.sort.asc(f64));
    const clamped = std.math.clamp(pct, 0.0, 1.0);
    const idx: usize = @intFromFloat(@floor(clamped * @as(f64, @floatFromInt(samples.len - 1))));
    return samples[@min(idx, samples.len - 1)];
}

fn runM5Q2Calibration(allocator: std.mem.Allocator, config: M5Config) M5Error![]CaseResult {
    var max_w_stride: usize = 64;
    var max_sb_stride: usize = 64;
    var max_x_bytes: usize = 64;
    var max_y_bytes: usize = 64;
    for (config.q2_cases) |case| {
        const layout = try computeCaseLayout(case);
        max_w_stride = @max(max_w_stride, amf.align64(layout.w_bytes));
        max_sb_stride = @max(max_sb_stride, amf.align64(layout.sb_bytes));
        max_x_bytes = @max(max_x_bytes, amf.align64(layout.x_bytes));
        max_y_bytes = @max(max_y_bytes, amf.align64(layout.y_bytes));
    }

    const qweight_pool_bytes = amf.align64(@max(max_w_stride, config.q2_min_working_set_bytes));
    const sb_pool_bytes = amf.align64(@max(max_sb_stride, config.q2_min_working_set_bytes / 4));
    const raw_arena_bytes = qweight_pool_bytes + sb_pool_bytes + max_x_bytes + max_y_bytes + 4 * page.APPLE_PAGE_SIZE;
    const arena_bytes = try page.alignUp(raw_arena_bytes);

    const facts = try sysinfo.Facts.read();
    const device = try metal.Device.open();
    defer device.close();
    const info = try device.info();
    const host_profile = chip_profile_mod.ChipProfile.resolve(facts, info.name(), info.appleGpuFamily(), null);
    const wired_budget = budget_mod.Budget.fromHost(facts, info, .{});

    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const pipes = try dequant.DequantPipelines.init(device, library);
    defer pipes.close();

    var arena = try arena_mod.WiredArena.init(arena_bytes, wired_budget);
    defer arena.deinit();

    const qweight_pool = try arena.allocAligned(qweight_pool_bytes, 64);
    const sb_pool_raw = try arena.allocAligned(sb_pool_bytes, 64);
    const x_raw = try arena.allocAligned(max_x_bytes, 64);
    const y_raw = try arena.allocAligned(max_y_bytes, 64);
    fillBenchBuffers(qweight_pool, sb_pool_raw, x_raw, y_raw);

    const qweight_base_off: u64 = arena.offsetOf(qweight_pool.ptr);
    const sb_base_off: u64 = arena.offsetOf(sb_pool_raw.ptr);
    const x_off: u64 = arena.offsetOf(x_raw.ptr);
    const y_off: u64 = arena.offsetOf(y_raw.ptr);
    const y_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, y_raw));

    const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
    defer gpu_buf.close();
    var compute = try metal.Compute.initWithFrames(device, 2);
    defer compute.close();
    try compute.makeResident(&.{gpu_buf});

    const results = try allocator.alloc(CaseResult, config.q2_cases.len);
    errdefer allocator.free(results);

    for (config.q2_cases, 0..) |case, case_idx| {
        const layout = try computeCaseLayout(case);
        const w_stride = amf.align64(layout.w_bytes);
        const sb_stride = amf.align64(layout.sb_bytes);
        const num_slots: usize = @max(
            @as(usize, 1),
            @min(qweight_pool_bytes / w_stride, sb_pool_bytes / sb_stride),
        );
        const timed_batches = if (case.kind.isGemv()) config.q2_gemv_timed_batches else config.q2_gemm_timed_batches;
        const disps_per_batch = if (case.kind.isGemv()) config.q2_gemv_dispatches_per_batch else config.q2_gemm_dispatches_per_batch;

        var slot_cursor: usize = 0;
        var warmup_sig: u64 = 0;
        for (0..config.q2_warmup_batches) |_| {
            var frame = try compute.beginFrame(config.timeout_ms);
            errdefer frame.abort();
            for (0..disps_per_batch) |d| {
                const slot = slot_cursor % num_slots;
                slot_cursor += 1;
                try encodeCase(
                    pipes,
                    &frame,
                    case,
                    gpu_buf,
                    x_off,
                    qweight_base_off + @as(u64, slot) * w_stride,
                    sb_base_off + @as(u64, slot) * sb_stride,
                    y_off,
                    d > 0,
                );
            }
            warmup_sig = try frame.commit();
        }
        try compute.wait(warmup_sig, config.timeout_ms);

        var last_sig: u64 = 0;
        const t0 = try vmstat.nowNs();
        for (0..timed_batches) |_| {
            var frame = try compute.beginFrame(config.timeout_ms);
            errdefer frame.abort();
            for (0..disps_per_batch) |d| {
                const slot = slot_cursor % num_slots;
                slot_cursor += 1;
                try encodeCase(
                    pipes,
                    &frame,
                    case,
                    gpu_buf,
                    x_off,
                    qweight_base_off + @as(u64, slot) * w_stride,
                    sb_base_off + @as(u64, slot) * sb_stride,
                    y_off,
                    d > 0,
                );
            }
            last_sig = try frame.commit();
        }
        try compute.wait(last_sig, config.timeout_ms);
        const t1 = try vmstat.nowNs();

        const y_count: usize = @as(usize, case.m) * case.n;
        if (!std.math.isFinite(y_f16[0]) or !std.math.isFinite(y_f16[y_count - 1])) {
            return error.NonFiniteOutput;
        }
        results[case_idx] = .{
            .case = case,
            .bytes_per_dispatch = layout.bytes_per_dispatch,
            .dispatches = @as(u64, timed_batches) * disps_per_batch,
            .weight_slots = num_slots,
            .elapsed_ns = t1 - t0,
            .spec_bus_gbs = host_profile.spec_bus_gbs,
            .empirical_stream_gbs = host_profile.empirical_stream_gbs,
        };
    }

    return results;
}

fn runM5HeteroMoeBench(config: M5Config) M5Error![8]HeteroMoeRow {
    const facts = try sysinfo.Facts.read();
    const device = try metal.Device.open();
    defer device.close();
    const info = try device.info();
    const host_profile = chip_profile_mod.ChipProfile.resolve(facts, info.name(), info.appleGpuFamily(), null);
    const wired_budget = budget_mod.Budget.fromHost(facts, info, .{});

    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const pipes = try moe.MoePipelines.init(device, library);
    defer pipes.close();
    var compute = try metal.Compute.initWithFrames(device, 2);
    defer compute.close();

    const Profile = enum { uniform_q4, uniform_q3, uniform_q2, hetero_q2_q3_q4 };
    const profiles = [_]Profile{ .uniform_q4, .uniform_q3, .uniform_q2, .hetero_q2_q3_q4 };
    const m_vals = [_]u32{ 1, 8 };

    const hidden = config.hetero_moe_hidden;
    const inter = config.hetero_moe_inter;
    const n_exp = config.hetero_moe_experts;
    const top_k = config.hetero_moe_top_k;

    var rows: [8]HeteroMoeRow = undefined;
    var row_idx: usize = 0;

    for (m_vals) |m| {
        const shared_pool: u32 = if (m == 1) top_k else @min(n_exp, @max(top_k, config.hetero_moe_shared_m8));
        var q4_ref_bytes: u64 = 1;

        for (profiles) |prof| {
            var schemes: [moe.MAX_EXPERTS]quant.WeightDType = @splat(.q4_affine);
            var scheme_counts: [moe.NUM_SCHEME_BUCKETS]u32 = @splat(0);
            for (0..n_exp) |e| {
                const dt: quant.WeightDType = switch (prof) {
                    .uniform_q4 => .q4_affine,
                    .uniform_q3 => .q3_affine,
                    .uniform_q2 => .q2_affine,
                    // 25% q4_affine (hot), 25% q3_affine (mid), 50% q2_affine (cold/low-sens)
                    .hetero_q2_q3_q4 => switch (e & 3) {
                        0 => .q4_affine,
                        1 => .q3_affine,
                        else => .q2_affine,
                    },
                };
                schemes[e] = dt;
                scheme_counts[@backingInt(dt)] += 1;
            }
            var active_buckets: u32 = 0;
            for (scheme_counts) |c| {
                if (c > 0) active_buckets += 1;
            }

            // Compute exact arena layout per expert.
            var all_experts_bytes: usize = 0;
            for (0..n_exp) |e| {
                const bits: quant.QuantBits = switch (schemes[e]) {
                    .q4_affine => .q4,
                    .q3_affine => .q3,
                    .q2_affine => .q2,
                    else => unreachable,
                };
                const gu_w, const gu_sb, const dn_w, const dn_sb = switch (bits) {
                    .q4 => .{
                        try Q4.packedWeightBytes(inter, hidden),
                        try Q4.scaleBiasBytes(inter, hidden),
                        try Q4.packedWeightBytes(hidden, inter),
                        try Q4.scaleBiasBytes(hidden, inter),
                    },
                    .q3 => .{
                        try Q3.packedWeightBytes(inter, hidden),
                        try Q3.scaleBiasBytes(inter, hidden),
                        try Q3.packedWeightBytes(hidden, inter),
                        try Q3.scaleBiasBytes(hidden, inter),
                    },
                    .q2 => .{
                        try Q2.packedWeightBytes(inter, hidden),
                        try Q2.scaleBiasBytes(inter, hidden),
                        try Q2.packedWeightBytes(hidden, inter),
                        try Q2.scaleBiasBytes(hidden, inter),
                    },
                };
                all_experts_bytes += 2 * (amf.align64(gu_w) + amf.align64(gu_sb)) +
                    amf.align64(dn_w) + amf.align64(dn_sb);
            }

            const num_banks: usize = @max(@as(usize, 1), @as(usize, n_exp) / shared_pool);
            const bank_logits_bytes = amf.align64(@as(usize, m) * n_exp * @sizeOf(f32));
            const all_logits_bytes = num_banks * bank_logits_bytes;
            const x_bytes = amf.align64(@as(usize, m) * hidden * @sizeOf(f16));
            const out_bytes = x_bytes;
            const tbl_bytes = amf.align64(@as(usize, n_exp) * @sizeOf(moe.ExpertWeights));
            const schemes_bytes = amf.align64(n_exp);
            const ws_bytes = try moe.MoeWorkspace.requiredBytes(.{
                .max_tokens = m,
                .num_experts = n_exp,
                .top_k = top_k,
                .hidden_size = hidden,
                .intermediate_size = inter,
            });
            const arena_cap = try page.alignUp(
                all_experts_bytes + all_logits_bytes + x_bytes + out_bytes + tbl_bytes + schemes_bytes + ws_bytes + 8 * page.APPLE_PAGE_SIZE,
            );

            var arena = try arena_mod.WiredArena.init(arena_cap, wired_budget);
            defer arena.deinit();

            const weights_raw = try arena.allocAligned(all_experts_bytes, 64);
            const logits_raw = try arena.allocAligned(all_logits_bytes, 64);
            const x_raw = try arena.allocAligned(x_bytes, 64);
            const out_raw = try arena.allocAligned(out_bytes, 64);
            const tbl_raw = try arena.allocAligned(tbl_bytes, 64);
            const schemes_raw = try arena.allocAligned(schemes_bytes, 64);
            const ws = try moe.MoeWorkspace.init(&arena, .{
                .max_tokens = m,
                .num_experts = n_exp,
                .top_k = top_k,
                .hidden_size = hidden,
                .intermediate_size = inter,
            });

            for (0..n_exp) |e| {
                schemes_raw[e] = @backingInt(schemes[e]);
            }

            const exp_tbl: []moe.ExpertWeights = @alignCast(std.mem.bytesAsSlice(moe.ExpertWeights, tbl_raw));
            var rng: u64 = 0x517C_C1B7_2722_0A95 +% row_idx;
            const sb_val: quant.ScaleBias = .{ .scale = @floatCast(0.015625), .bias = @floatCast(-0.0625) };
            var cursor: usize = 0;
            for (0..n_exp) |e| {
                const bits: quant.QuantBits = switch (schemes[e]) {
                    .q4_affine => .q4,
                    .q3_affine => .q3,
                    .q2_affine => .q2,
                    else => unreachable,
                };
                const gu_w, const gu_sb, const dn_w, const dn_sb = switch (bits) {
                    .q4 => .{
                        try Q4.packedWeightBytes(inter, hidden),
                        try Q4.scaleBiasBytes(inter, hidden),
                        try Q4.packedWeightBytes(hidden, inter),
                        try Q4.scaleBiasBytes(hidden, inter),
                    },
                    .q3 => .{
                        try Q3.packedWeightBytes(inter, hidden),
                        try Q3.scaleBiasBytes(inter, hidden),
                        try Q3.packedWeightBytes(hidden, inter),
                        try Q3.scaleBiasBytes(hidden, inter),
                    },
                    .q2 => .{
                        try Q2.packedWeightBytes(inter, hidden),
                        try Q2.scaleBiasBytes(inter, hidden),
                        try Q2.packedWeightBytes(hidden, inter),
                        try Q2.scaleBiasBytes(hidden, inter),
                    },
                };
                const g_w = cursor;
                cursor += amf.align64(gu_w);
                const g_sb = cursor;
                cursor += amf.align64(gu_sb);
                const u_w = cursor;
                cursor += amf.align64(gu_w);
                const u_sb = cursor;
                cursor += amf.align64(gu_sb);
                const d_w = cursor;
                cursor += amf.align64(dn_w);
                const d_sb = cursor;
                cursor += amf.align64(dn_sb);

                for ([_]struct { off: usize, len: usize }{
                    .{ .off = g_w, .len = gu_w },
                    .{ .off = u_w, .len = gu_w },
                    .{ .off = d_w, .len = dn_w },
                }) |seg| {
                    const words: []u64 = @alignCast(std.mem.bytesAsSlice(u64, weights_raw[seg.off .. seg.off + (seg.len & ~@as(usize, 7))]));
                    for (words) |*w| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        w.* = rng;
                    }
                }
                for ([_]struct { off: usize, len: usize }{
                    .{ .off = g_sb, .len = gu_sb },
                    .{ .off = u_sb, .len = gu_sb },
                    .{ .off = d_sb, .len = dn_sb },
                }) |seg| {
                    const sbs: []quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, weights_raw[seg.off .. seg.off + seg.len]));
                    for (sbs) |*sb| sb.* = sb_val;
                }
                exp_tbl[e] = .{
                    .gate_qweight_offset = g_w,
                    .gate_sb_offset = g_sb,
                    .up_qweight_offset = u_w,
                    .up_sb_offset = u_sb,
                    .down_qweight_offset = d_w,
                    .down_sb_offset = d_sb,
                };
            }

            const x_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, x_raw));
            for (x_f16, 0..) |*v, i| {
                const c: i32 = @as(i32, @intCast((i * 7 + 3) % 15)) - 7;
                v.* = @floatCast(@as(f32, @floatFromInt(c)) * 0.03125);
            }
            @memset(out_raw, 0);

            // Build rotating router-logit banks activating `shared_pool` unique experts per bank.
            var bank0_unique_bytes: u64 = 0;
            var bank0_unique_count: u32 = 0;
            for (0..num_banks) |bank| {
                const bank_slice = logits_raw[bank * bank_logits_bytes ..][0 .. @as(usize, m) * n_exp * @sizeOf(f32)];
                const logits_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, bank_slice));
                for (logits_f32) |*v| v.* = -8.0;

                const base_e: u32 = @intCast((bank * shared_pool) % n_exp);
                const stride: u32 = if (m > 1 and shared_pool > top_k)
                    @max(@as(u32, 1), (shared_pool - top_k + m - 2) / (m - 1))
                else
                    0;

                var seen: [moe.MAX_EXPERTS]bool = @splat(false);
                for (0..m) |tok| {
                    const start = @min(@as(u32, @intCast(tok)) * stride, shared_pool - top_k);
                    for (0..top_k) |j| {
                        const e_id: usize = (base_e + start + @as(u32, @intCast(j))) % n_exp;
                        logits_f32[tok * n_exp + e_id] = 4.0 - @as(f32, @floatFromInt(j)) * 0.1;
                        seen[e_id] = true;
                    }
                }
                if (bank == 0) {
                    for (0..n_exp) |e| {
                        if (seen[e]) {
                            bank0_unique_count += 1;
                            bank0_unique_bytes += try moe.singleExpertBytesForDType(schemes[e], hidden, inter);
                        }
                    }
                }
            }

            const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
            defer gpu_buf.close();
            try compute.makeResident(&.{gpu_buf});

            const weights_base: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(weights_raw.ptr) };
            const x_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(x_raw.ptr) };
            const out_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(out_raw.ptr) };
            const tbl_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(tbl_raw.ptr) };
            const schemes_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(schemes_raw.ptr) };
            const logits_base_off = arena.offsetOf(logits_raw.ptr);

            var bank_cursor: usize = 0;
            var warmup_sig: u64 = 0;
            for (0..config.hetero_moe_warmup_batches) |_| {
                var frame = try compute.beginFrame(config.timeout_ms);
                errdefer frame.abort();
                for (0..config.hetero_moe_dispatches_per_batch) |d| {
                    const b = bank_cursor % num_banks;
                    bank_cursor += 1;
                    const base_args: moe.MoELayerArgs = .{
                        .x = x_bind,
                        .router = .{ .logits = .{ .binding = .{ .buffer = gpu_buf, .offset = logits_base_off + @as(u64, b) * bank_logits_bytes }, .dtype = .f32 } },
                        .weights_base = weights_base,
                        .expert_table = tbl_bind,
                        .workspace = &ws,
                        .workspace_buf = gpu_buf,
                        .residual = null,
                        .out = out_bind,
                        .m = m,
                        .num_experts = n_exp,
                        .top_k = top_k,
                        .hidden_size = hidden,
                        .intermediate_size = inter,
                        .norm_topk_prob = true,
                    };
                    switch (prof) {
                        .uniform_q4 => try pipes.encodeMoELayer(&frame, .q4, base_args, d > 0),
                        .uniform_q3 => try pipes.encodeMoELayer(&frame, .q3, base_args, d > 0),
                        .uniform_q2 => try pipes.encodeMoELayer(&frame, .q2, base_args, d > 0),
                        .hetero_q2_q3_q4 => try pipes.encodeMoELayerHetero(&frame, .{
                            .base = base_args,
                            .expert_schemes = schemes_bind,
                            .scheme_counts = scheme_counts,
                        }, d > 0),
                    }
                }
                warmup_sig = try frame.commit();
            }
            try compute.wait(warmup_sig, config.timeout_ms);

            var last_sig: u64 = 0;
            const t0 = try vmstat.nowNs();
            for (0..config.hetero_moe_timed_batches) |_| {
                var frame = try compute.beginFrame(config.timeout_ms);
                errdefer frame.abort();
                for (0..config.hetero_moe_dispatches_per_batch) |d| {
                    const b = bank_cursor % num_banks;
                    bank_cursor += 1;
                    const base_args: moe.MoELayerArgs = .{
                        .x = x_bind,
                        .router = .{ .logits = .{ .binding = .{ .buffer = gpu_buf, .offset = logits_base_off + @as(u64, b) * bank_logits_bytes }, .dtype = .f32 } },
                        .weights_base = weights_base,
                        .expert_table = tbl_bind,
                        .workspace = &ws,
                        .workspace_buf = gpu_buf,
                        .residual = null,
                        .out = out_bind,
                        .m = m,
                        .num_experts = n_exp,
                        .top_k = top_k,
                        .hidden_size = hidden,
                        .intermediate_size = inter,
                        .norm_topk_prob = true,
                    };
                    switch (prof) {
                        .uniform_q4 => try pipes.encodeMoELayer(&frame, .q4, base_args, d > 0),
                        .uniform_q3 => try pipes.encodeMoELayer(&frame, .q3, base_args, d > 0),
                        .uniform_q2 => try pipes.encodeMoELayer(&frame, .q2, base_args, d > 0),
                        .hetero_q2_q3_q4 => try pipes.encodeMoELayerHetero(&frame, .{
                            .base = base_args,
                            .expert_schemes = schemes_bind,
                            .scheme_counts = scheme_counts,
                        }, d > 0),
                    }
                }
                last_sig = try frame.commit();
            }
            try compute.wait(last_sig, config.timeout_ms);
            const t1 = try vmstat.nowNs();

            const out_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, out_raw));
            if (!std.math.isFinite(out_f16[0])) return error.NonFiniteOutput;

            const act_bytes: u64 = @as(u64, m) * hidden * @sizeOf(f16) * 2 + @as(u64, m) * n_exp * @sizeOf(f32);
            const bytes_per_disp: u64 = bank0_unique_bytes + act_bytes;
            if (prof == .uniform_q4) q4_ref_bytes = bytes_per_disp;

            const total_disps: u64 = @as(u64, config.hetero_moe_timed_batches) * config.hetero_moe_dispatches_per_batch;
            const elapsed_ns: u64 = @max(t1 -| t0, 1);
            const lat_us: f64 = (@as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(total_disps))) / 1000.0;
            const eff_gbs: f64 = (@as(f64, @floatFromInt(bytes_per_disp)) * @as(f64, @floatFromInt(total_disps))) / @as(f64, @floatFromInt(elapsed_ns));

            rows[row_idx] = .{
                .label = switch (prof) {
                    .uniform_q4 => "uniform_q4",
                    .uniform_q3 => "uniform_q3",
                    .uniform_q2 => "uniform_q2",
                    .hetero_q2_q3_q4 => "hetero_q2_q3_q4",
                },
                .m = m,
                .num_experts = n_exp,
                .top_k = top_k,
                .unique_experts = bank0_unique_count,
                .active_buckets = active_buckets,
                .bytes_per_disp = bytes_per_disp,
                .latency_us = lat_us,
                .effective_gbs = eff_gbs,
                .bus_pct = host_profile.percentOfBus(eff_gbs),
                .vs_q4_bytes_pct = (@as(f64, @floatFromInt(bytes_per_disp)) / @as(f64, @floatFromInt(q4_ref_bytes)) - 1.0) * 100.0,
            };
            row_idx += 1;
        }
    }

    return rows;
}

fn runM5NgramBench(allocator: std.mem.Allocator, config: M5Config) M5Error!NgramBenchResult {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const resolved_dir = paths.resolveTmpDir(config.ngram_temp_dir);
    const ang_path = paths.joinPathFmtZ(
        &path_buf,
        resolved_dir,
        "aminfer_m5_ngram_bench_{d}.ang",
        .{@as(u64, @intCast(try vmstat.nowNs())) & 0xFFFF_FFFF},
    ) catch return error.PathTooLong;
    defer _ = std.c.unlink(ang_path.ptr);

    const total_n: usize = @as(usize, config.ngram_buckets) * config.ngram_entries_per_bucket;
    const ctx_storage = try allocator.alloc([4]u32, total_n);
    defer allocator.free(ctx_storage);
    const cont_storage = try allocator.alloc([8]u32, total_n);
    defer allocator.free(cont_storage);
    const entries = try allocator.alloc(ngram_nvme.BuildEntry, total_n);
    defer allocator.free(entries);

    for (0..total_n) |i| {
        const base: u32 = @intCast(1000 + i * 13);
        ctx_storage[i] = .{ base, base + 1, base + 2, base + 3 };
        cont_storage[i] = .{ base + 4, base + 5, base + 6, base + 7, base + 8, base + 9, base + 10, base + 11 };
        entries[i] = .{
            .ctx = &ctx_storage[i],
            .cont = &cont_storage[i],
            .hit_count = @intCast(100 - (i % 64)),
            .step_prob = 0.92,
        };
    }

    try ngram_nvme.writeTableFile(allocator, ang_path, entries, .{
        .num_buckets = config.ngram_buckets,
        .min_ngram = 2,
        .max_ngram = 4,
        .max_cont_len = 8,
        .vocab_size = 151936,
        .corpus_id = "m5-bench-ngram",
        .include_table_crc = true,
    });

    const hdr = try ngram_nvme.verifyFile(allocator, ang_path);
    var tbl = try ngram_nvme.NvmeNgramTable.open(allocator, ang_path, .{
        .cache_pages = config.ngram_cache_pages,
        .io_backend = .kqueue_aio,
    });
    defer tbl.deinit(allocator);

    var out_cont: [ngram_nvme.MAX_CONT_LEN]u32 = undefined;

    // 1. Cold F_NOCACHE NVMe queries (clearCache between bursts exceeding cache_pages).
    const cold_n = @min(config.ngram_cold_queries, total_n);
    const cold_samples = try allocator.alloc(f64, cold_n);
    defer allocator.free(cold_samples);
    try tbl.clearCache();
    tbl.resetStats();

    var cold_seen: usize = 0;
    var scan_idx: usize = 0;
    while (cold_seen < cold_n and scan_idx < total_n) : (scan_idx += 1) {
        if ((cold_seen % @max(@as(usize, 1), config.ngram_cache_pages / 2)) == 0) {
            try tbl.clearCache();
        }
        const t0 = try vmstat.nowNs();
        const res = try tbl.query(&ctx_storage[scan_idx], &out_cont);
        const t1 = try vmstat.nowNs();
        if (!res.cache_hit and res.is_seed) {
            cold_samples[cold_seen] = @as(f64, @floatFromInt(@max(t1 -| t0, 1))) / 1000.0;
            cold_seen += 1;
        }
    }
    const cold_p50 = percentileF64(cold_samples[0..cold_seen], 0.50);
    const cold_p99 = percentileF64(cold_samples[0..cold_seen], 0.99);

    // 2. Wired LRU cache-hit queries (warm 8 hot contexts, then query repeatedly).
    const hot_n = @min(@as(usize, 8), total_n);
    for (0..hot_n) |i| {
        _ = try tbl.query(&ctx_storage[i], &out_cont);
    }
    const cache_samples = try allocator.alloc(f64, config.ngram_cache_queries);
    defer allocator.free(cache_samples);
    for (0..config.ngram_cache_queries) |i| {
        const idx = i % hot_n;
        const t0 = try vmstat.nowNs();
        const res = try tbl.query(&ctx_storage[idx], &out_cont);
        const t1 = try vmstat.nowNs();
        if (!res.is_seed) return error.BenchParityFailed;
        cache_samples[i] = @as(f64, @floatFromInt(@max(t1 -| t0, 1))) / 1000.0;
    }
    const cache_p50 = percentileF64(cache_samples, 0.50);

    // 3. Async `prefetch()` followed by `query()`.
    const pref_n = @min(@as(usize, 16), total_n);
    const pref_samples = try allocator.alloc(f64, pref_n);
    defer allocator.free(pref_samples);
    try tbl.clearCache();
    for (0..pref_n) |i| {
        _ = try tbl.prefetch(&ctx_storage[i]);
        // Brief poll so the background F_NOCACHE AIO finishes before foreground query.
        var spin: usize = 0;
        while (spin < 200) : (spin += 1) {
            if ((try tbl.reapPrefetches()) > 0) break;
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 10_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        const t0 = try vmstat.nowNs();
        const res = try tbl.query(&ctx_storage[i], &out_cont);
        const t1 = try vmstat.nowNs();
        if (!res.is_seed) return error.BenchParityFailed;
        pref_samples[i] = @as(f64, @floatFromInt(@max(t1 -| t0, 1))) / 1000.0;
    }
    const pref_p50 = percentileF64(pref_samples, 0.50);

    return .{
        .file_bytes = hdr.table_offset + hdr.table_bytes,
        .num_buckets = hdr.num_buckets,
        .total_entries = hdr.total_entries,
        .wired_kib = tbl.totalWiredBytes() >> 10,
        .cold_nvme_p50_us = cold_p50,
        .cold_nvme_p99_us = cold_p99,
        .cache_hit_p50_us = cache_p50,
        .prefetch_hit_p50_us = pref_p50,
        .queries = tbl.stats.queries,
        .hits = tbl.stats.hits,
        .seed_hits = tbl.stats.seed_hits,
        .nvme_reads = tbl.stats.nvme_reads,
    };
}

fn runM5PearlSynthBench(allocator: std.mem.Allocator, config: M5Config) M5Error!PearlSynthBenchResult {
    const dense_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = config.pearl_vocab,
        .hidden_size = config.pearl_hidden,
        .num_hidden_layers = config.pearl_layers,
        .num_attention_heads = @max(@as(u32, 2), config.pearl_hidden / 64),
        .num_key_value_heads = @max(@as(u32, 1), (config.pearl_hidden / 64) / 2),
        .head_dim = 64,
        .intermediate_size = config.pearl_inter,
        .tie_word_embeddings = true,
    };
    const tgt_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, dense_cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
    }, 0xD8_B301);
    defer allocator.free(tgt_bytes);

    // Same-family small draft (shares same synthetic weights so PEARL gets high spec-hit rate).
    const prompt = [_]u32{ 3, 11, 29, 47, 5, 13, 31, 53 };
    const gen_len = config.pearl_gen_tokens;
    const expected = try allocator.alloc(u32, gen_len);
    defer allocator.free(expected);
    const out_off = try allocator.alloc(u32, gen_len);
    defer allocator.free(out_off);
    const out_on = try allocator.alloc(u32, gen_len);
    defer allocator.free(out_on);

    // 1. Baseline non-speculative greedy decode.
    var base_ns: u64 = 1;
    {
        var base_model = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
            .max_seq_len = 128,
            .chunk_tokens = 16,
            .max_tree_nodes = 1,
        });
        defer base_model.deinit(allocator);

        var tok = try base_model.prefillPrompt(&prompt, true);
        expected[0] = tok;
        var pos: u32 = @intCast(prompt.len);
        const t0 = try vmstat.nowNs();
        for (1..gen_len) |i| {
            tok = try base_model.stepDecode(tok, pos);
            expected[i] = tok;
            pos += 1;
        }
        const t1 = try vmstat.nowNs();
        base_ns = @max(t1 -| t0, 1);
    }

    // 2. Small draft PEARL `off` vs PEARL `on`.
    var spec_tgt = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
        .max_seq_len = 128,
        .chunk_tokens = 16,
        .max_tree_nodes = 16,
    });
    defer spec_tgt.deinit(allocator);

    var sd = try draft_mod.SmallDraftModel.loadFromBytes(allocator, &spec_tgt, tgt_bytes, dense_cfg, .{
        .placement = .gpu,
        .max_seq_len = 128,
        .chunk_tokens = 16,
        .max_tree_slots = 16,
        .own_compute_queue = true,
    });
    defer sd.deinit(allocator);

    var off_ns: u64 = 1;
    {
        var eng_off = try engine_mod.SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .branch_width = 2,
            .top_k_per_node = 3,
            .temperature = 0.0,
            .enable_pruning = false,
            .pearl_mode = .off,
        });
        defer eng_off.deinit(allocator);

        out_off[0] = try eng_off.prefill(&prompt, null);
        var p: usize = 1;
        const t0 = try vmstat.nowNs();
        while (p < gen_len) {
            const rs = try eng_off.stepRound(null, out_off[p..]);
            p += rs.emitted_count;
        }
        const t1 = try vmstat.nowNs();
        off_ns = @max(t1 -| t0, 1);
    }

    var on_ns: u64 = 1;
    var on_stats: engine_mod.SpecStats = .{};
    {
        var eng_on = try engine_mod.SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .branch_width = 2,
            .top_k_per_node = 3,
            .temperature = 0.0,
            .enable_pruning = false,
            .pearl_mode = .on,
        });
        defer eng_on.deinit(allocator);

        out_on[0] = try eng_on.prefill(&prompt, null);
        var p: usize = 1;
        const t0 = try vmstat.nowNs();
        while (p < gen_len) {
            const rs = try eng_on.stepRound(null, out_on[p..]);
            p += rs.emitted_count;
        }
        const t1 = try vmstat.nowNs();
        on_ns = @max(t1 -| t0, 1);
        on_stats = eng_on.stats;
    }

    const bit_exact_off = std.mem.eql(u32, expected, out_off);
    const bit_exact_on = std.mem.eql(u32, expected, out_on);
    if (!bit_exact_off or !bit_exact_on) return error.BenchParityFailed;

    const dec_toks: f64 = @floatFromInt(@max(gen_len -| 1, 1));
    return .{
        .has_own_queue = sd.hasOwnComputeQueue(),
        .bit_exact_off = bit_exact_off,
        .bit_exact_on = bit_exact_on,
        .base_tok_per_s = dec_toks * 1_000_000_000.0 / @as(f64, @floatFromInt(base_ns)),
        .off_tok_per_s = dec_toks * 1_000_000_000.0 / @as(f64, @floatFromInt(off_ns)),
        .on_tok_per_s = dec_toks * 1_000_000_000.0 / @as(f64, @floatFromInt(on_ns)),
        .mean_accept_len = on_stats.meanAcceptanceLength(),
        .pearl_rounds = on_stats.pearl_rounds,
        .pearl_hits = on_stats.pearl_hits,
        .pearl_rollbacks = on_stats.pearl_rollbacks,
        .pearl_saved_ms = @as(f64, @floatFromInt(on_stats.pearl_saved_ns)) / 1_000_000.0,
    };
}

fn loopbackHttpExchange(
    port: u16,
    req: []const u8,
    rx_buf: []u8,
) error{LoopbackFailed}!struct { total_bytes: usize, ttft_ns: u64, e2e_ns: u64 } {
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.LoopbackFailed;
    defer _ = std.c.close(fd);

    var one: c_int = 1;
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.NOSIGPIPE, &one, @sizeOf(c_int));

    var addr = std.c.sockaddr.in{
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    const t0 = vmstat.nowNs() catch return error.LoopbackFailed;
    if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) {
        return error.LoopbackFailed;
    }

    var sent: usize = 0;
    while (sent < req.len) {
        const n = std.c.send(fd, req.ptr + sent, req.len - sent, 0);
        if (n > 0) {
            sent += @intCast(n);
        } else if (n < 0 and std.c.errno(n) == .INTR) {
            continue;
        } else {
            return error.LoopbackFailed;
        }
    }

    var got: usize = 0;
    var first_data_ns: u64 = 0;
    while (got < rx_buf.len) {
        const n = std.c.recv(fd, rx_buf.ptr + got, rx_buf.len - got, 0);
        if (n > 0) {
            got += @intCast(n);
            if (first_data_ns == 0 and std.mem.indexOf(u8, rx_buf[0..got], "data: ") != null) {
                first_data_ns = vmstat.nowNs() catch t0;
            }
        } else if (n == 0) {
            break;
        } else if (std.c.errno(n) == .INTR) {
            continue;
        } else {
            return error.LoopbackFailed;
        }
    }
    const t1 = vmstat.nowNs() catch t0;
    return .{
        .total_bytes = got,
        .ttft_ns = if (first_data_ns > t0) first_data_ns - t0 else (t1 -| t0),
        .e2e_ns = @max(t1 -| t0, 1),
    };
}

fn runM5ServerBench(allocator: std.mem.Allocator, config: M5Config) M5Error!ServerBenchResult {
    const MockCtx = struct {
        tokens_per_req: u32,
        fn generate(ctx: *anyopaque, job: *const server_mod.InferenceJob, stream: *server_mod.TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!stream.setPromptTokens(12)) return;
            const total = @min(job.max_tokens, self.tokens_per_req);
            const prefix = [_][]const u8{ "<think>", "ok", "</think>" };
            var emitted: u32 = 0;
            for (prefix) |p| {
                if (emitted >= total) break;
                if (!stream.emitTokenBytes(p)) return;
                emitted += 1;
            }
            while (emitted < total) : (emitted += 1) {
                if (!stream.emitTokenBytes(" tok")) return;
            }
            stream.finish(.stop, 12);
        }
    };

    var mock = MockCtx{ .tokens_per_req = config.server_tokens_per_req };
    const srv = try server_mod.Server.init(allocator, .{
        .host = .{ 127, 0, 0, 1 },
        .port = 0,
        .model_id = "m5-bench-model",
        .wired_mib = 128,
        .max_conns = 32,
        .max_active_requests = 16,
    });
    defer srv.deinit(allocator);

    try srv.start(.{ .ctx = &mock, .generateFn = MockCtx.generate });
    defer srv.stop();
    const port = srv.boundPort();

    const health_req =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    const chat_body =
        "{\"model\":\"m5-bench-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"max_tokens\":16,\"temperature\":0.0}";
    var chat_req_buf: [512]u8 = undefined;
    const chat_req = std.fmt.bufPrint(
        &chat_req_buf,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ chat_body.len, chat_body },
    ) catch unreachable;

    var rx_buf: [32 * 1024]u8 = undefined;
    var all_ok = true;

    // Warmup both endpoints before measuring allocations or latency.
    for (0..4) |_| {
        _ = try loopbackHttpExchange(port, health_req, &rx_buf);
        _ = try loopbackHttpExchange(port, chat_req, &rx_buf);
    }

    // 1. GET /health latency.
    const health_samples = try allocator.alloc(f64, config.server_health_iters);
    defer allocator.free(health_samples);
    for (0..config.server_health_iters) |i| {
        const ex = try loopbackHttpExchange(port, health_req, &rx_buf);
        if (std.mem.indexOf(u8, rx_buf[0..ex.total_bytes], "200 OK") == null) all_ok = false;
        health_samples[i] = @as(f64, @floatFromInt(ex.e2e_ns)) / 1000.0;
    }

    // 2. Single-client steady-state SSE latency + zero-allocation check.
    const single_ttft = try allocator.alloc(f64, config.server_steady_iters);
    defer allocator.free(single_ttft);
    const single_e2e = try allocator.alloc(f64, config.server_steady_iters);
    defer allocator.free(single_e2e);

    const heap_before = try vmstat.Snapshot.capture();
    for (0..config.server_steady_iters) |i| {
        const ex = try loopbackHttpExchange(port, chat_req, &rx_buf);
        const body = rx_buf[0..ex.total_bytes];
        if (std.mem.indexOf(u8, body, "200 OK") == null or
            std.mem.indexOf(u8, body, "reasoning_content") == null or
            std.mem.indexOf(u8, body, "data: [DONE]") == null)
        {
            all_ok = false;
        }
        single_ttft[i] = @as(f64, @floatFromInt(ex.ttft_ns)) / 1000.0;
        single_e2e[i] = @as(f64, @floatFromInt(ex.e2e_ns)) / 1000.0;
    }
    const heap_after = try vmstat.Snapshot.capture();
    const hdelta = vmstat.heapDelta(heap_before, heap_after);

    // 3. Concurrent multi-client SSE fan-out (`server_concurrent_clients` simultaneous sockets).
    const n_clients: usize = @min(@max(config.server_concurrent_clients, 1), 16);
    const ClientTask = struct {
        port: u16,
        req: []const u8,
        ttft_us: f64 = 0.0,
        ok: bool = false,

        fn run(self: *@This()) void {
            var local_rx: [32 * 1024]u8 = undefined;
            const ex = loopbackHttpExchange(self.port, self.req, &local_rx) catch {
                self.ok = false;
                return;
            };
            const body = local_rx[0..ex.total_bytes];
            self.ok = std.mem.indexOf(u8, body, "200 OK") != null and
                std.mem.indexOf(u8, body, "data: [DONE]") != null;
            self.ttft_us = @as(f64, @floatFromInt(ex.ttft_ns)) / 1000.0;
        }
    };

    var tasks: [16]ClientTask = undefined;
    var threads: [16]std.Thread = undefined;
    const conc_t0 = try vmstat.nowNs();
    for (0..n_clients) |ci| {
        tasks[ci] = .{ .port = port, .req = chat_req };
        threads[ci] = std.Thread.spawn(.{}, ClientTask.run, .{&tasks[ci]}) catch return error.LoopbackFailed;
    }
    for (0..n_clients) |ci| {
        threads[ci].join();
        if (!tasks[ci].ok) all_ok = false;
    }
    const conc_t1 = try vmstat.nowNs();
    const conc_ns = @max(conc_t1 -| conc_t0, 1);

    var conc_ttft: [16]f64 = undefined;
    for (0..n_clients) |ci| conc_ttft[ci] = tasks[ci].ttft_us;
    const total_toks: f64 = @floatFromInt(n_clients * @as(usize, config.server_tokens_per_req));

    return .{
        .health_p50_us = percentileF64(health_samples, 0.50),
        .single_ttft_p50_us = percentileF64(single_ttft, 0.50),
        .single_e2e_p50_us = percentileF64(single_e2e, 0.50),
        .concurrent_clients = @intCast(n_clients),
        .concurrent_ttft_p50_us = percentileF64(conc_ttft[0..n_clients], 0.50),
        .concurrent_ttft_p99_us = percentileF64(conc_ttft[0..n_clients], 0.99),
        .concurrent_tok_per_s = total_toks * 1_000_000_000.0 / @as(f64, @floatFromInt(conc_ns)),
        .steady_malloc_blocks_delta = hdelta.blocks_in_use,
        .steady_malloc_bytes_delta = hdelta.size_in_use,
        .all_ok = all_ok,
    };
}

pub fn runM5WithConfig(allocator: std.mem.Allocator, config: M5Config) M5Error!M5Report {
    const vm_before = try vmstat.Snapshot.capture();

    const q2_cases = try runM5Q2Calibration(allocator, config);
    errdefer allocator.free(q2_cases);

    const hetero_rows = try runM5HeteroMoeBench(config);
    const ngram_res = try runM5NgramBench(allocator, config);
    const pearl_res = try runM5PearlSynthBench(allocator, config);
    const srv_res = try runM5ServerBench(allocator, config);

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    return .{
        .q2_cases = q2_cases,
        .hetero_moe_rows = hetero_rows,
        .ngram = ngram_res,
        .pearl = pearl_res,
        .server = srv_res,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM5(allocator: std.mem.Allocator) M5Error!M5Report {
    return runM5WithConfig(allocator, .{});
}

// ===========================================================================
// Milestone M6: GraphModel Decode Bench & `aminfer bench-m6` Suite
// (W9/W10/W16, G7/G8/G9/G10, C10 PLE, D12 SelfSpecRecurrent, D13 cpu_sme2)
// ===========================================================================

pub const GraphDecodeBenchOptions = struct {
    prefill_tokens: u32 = 511,
    decode_steps: u32 = 16,
    warmup_steps: u32 = 4,
    max_seq_len: u32 = 576,
    budget_override: ?budget_mod.Budget = null,
    ple_paths: []const [:0]const u8 = &.{},
    loop_adapter_amf_path: ?[:0]const u8 = null,
    max_loops_override: ?u32 = null,
    enable_loop_early_exit: bool = false,
    cold_slot_count: u32 = 0,
    cold_media_path: ?[:0]const u8 = null,
    io_backend: aio.IoBackend = .auto,
    kv_retire_q8_after_chunks: u32 = 0,
    gpu_prefill_mode: qwen3.GpuPrefillMode = .wide,
    strict_live_ram: bool = false,
    prefill_backend_mode: dequant.PrefillBackendMode = .auto,
    strict_nax: bool = false,
    bus_bandwidth_gbs_override: ?f64 = null,
    cold_expert_min_weight: f32 = 0.0,
    use_sme2_controllers: bool = false,
    enable_ane_predictor: bool = true,
    xlp_path: ?[:0]const u8 = null,
    ane_admit_ranks: u32 = 2,
    ane_policy: graph.AnePolicy = .auto,
    cluster_coordinator: ?*expert_parallel.ExpertParallelCoordinator = null,
    enable_two_stage_moe_overlap: bool = true,
    enable_g18_fusion: bool = true,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const GraphDecodeBenchResult = struct {
    attention_summary: []const u8,
    ffn_label: []const u8,
    residual_label: []const u8,
    loop_label: []const u8,
    gpu_prefill_mode: qwen3.GpuPrefillMode = .wide,
    spec_bus_gbs: f64 = M4_BUS_BANDWIDTH_GBS,
    empirical_stream_gbs: f64 = M4_EMPIRICAL_STREAM_GBS,
    measured_layers: u32,
    effective_loops: u32,
    prefill_tokens: u32 = 0,
    aliased_scratch_saved_bytes: usize = 0,
    canary_us: f64 = 0.0,
    seq_len: u32,
    decode_steps: u32,
    shard_count: usize,
    wired_bytes: u64,
    load_ms: f64,
    prefill_ms: f64,
    decode_ns: u64,
    bytes_per_tok: u64,
    loop_isolation: graph.LoopIsolationStats,
    ple_stats: ?ple.Stats,
    decode_phase_timings: graph.DecodePhaseTimings = .{},
    ane_policy: graph.AnePolicy = .auto,
    cold_stats: ?qwen3.ColdExpertStats,
    retired_kv_chunks: u32 = 0,
    kv_retire_events: u64 = 0,
    active_kv_wired_bytes: u64 = 0,
    retired_kv_wired_bytes: u64 = 0,
    heap_delta: vmstat.HeapDelta,
    swapouts_delta: u64,
    pageouts_delta: u64,

    pub fn msPerToken(self: GraphDecodeBenchResult) f64 {
        return (@as(f64, @floatFromInt(self.decode_ns)) / @as(f64, @floatFromInt(self.decode_steps))) / 1_000_000.0;
    }

    pub fn tokensPerSec(self: GraphDecodeBenchResult) f64 {
        const ms = self.msPerToken();
        return if (ms > 0.0) 1000.0 / ms else 0.0;
    }

    pub fn effectiveGbs(self: GraphDecodeBenchResult) f64 {
        const ms = self.msPerToken();
        return if (ms > 0.0) @as(f64, @floatFromInt(self.bytes_per_tok)) / (ms * 1_000_000.0) else 0.0;
    }

    pub fn write(self: GraphDecodeBenchResult, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\graph_bench.attention            {s}
            \\graph_bench.ffn                  {s}
            \\graph_bench.residual             {s}
            \\graph_bench.loop                 {s} (R={d})
            \\graph_bench.gpu_prefill_mode     {s}
            \\graph_bench.layers               {d}
            \\graph_bench.shards               {d}
            \\graph_bench.wired_mib            {d}
            \\graph_bench.aliased_saved_mib    {d:.2}
            \\graph_bench.canary_us            {d:.1}
            \\graph_bench.load_ms              {d:.2}
            \\graph_bench.seq_len              {d}
            \\graph_bench.prefill_ms           {d:.3}
            \\graph_bench.prefill_tok_per_s    {d:.2}
            \\graph_bench.decode_steps         {d}
            \\graph_bench.ms_per_tok           {d:.3}
            \\graph_bench.tok_per_s            {d:.2}
            \\graph_bench.bytes_per_tok        {d}
            \\
        , .{
            self.attention_summary,
            self.ffn_label,
            self.residual_label,
            self.loop_label,
            self.effective_loops,
            self.gpu_prefill_mode.label(),
            self.measured_layers,
            self.shard_count,
            self.wired_bytes >> 20,
            @as(f64, @floatFromInt(self.aliased_scratch_saved_bytes)) / (1024.0 * 1024.0),
            self.canary_us,
            self.load_ms,
            self.seq_len,
            self.prefill_ms,
            if (self.prefill_ms > 0.0) @as(f64, @floatFromInt(self.prefill_tokens)) * 1000.0 / self.prefill_ms else 0.0,
            self.decode_steps,
            self.msPerToken(),
            self.tokensPerSec(),
            self.bytes_per_tok,
        });
        try out.print(
            \\graph_bench.bus_denominators     spec={d:.1} GB/s, empirical_stream={d:.1} GB/s
            \\graph_bench.effective_gbs        {d:.2} ({d:.1}% bus)
            \\graph_bench.effective_bus_pct    spec={d:.1}%, empirical_stream={d:.1}%
            \\graph_bench.gdn_scratch_evals    {d}
            \\graph_bench.gdn_final_commits    {d}
            \\graph_bench.ple_r0_fills         {d}
            \\graph_bench.ple_r_ge1_nvme_reads {d}
            \\graph_bench.qsa_index_reuses     {d}
            \\graph_bench.moe_r_ge1_cold_stall {d}
            \\graph_bench.malloc_blocks_delta  {d}
            \\graph_bench.malloc_bytes_delta   {d}
            \\graph_bench.swapouts_delta       {d}
            \\graph_bench.pageouts_delta       {d}
            \\
        , .{
            self.spec_bus_gbs,
            self.empirical_stream_gbs,
            self.effectiveGbs(),
            busPctForDenominator(self.effectiveGbs(), self.spec_bus_gbs, M4_BUS_BANDWIDTH_GBS),
            busPctForDenominator(self.effectiveGbs(), self.spec_bus_gbs, M4_BUS_BANDWIDTH_GBS),
            busPctForDenominator(self.effectiveGbs(), self.empirical_stream_gbs, M4_EMPIRICAL_STREAM_GBS),
            self.loop_isolation.gdn_scratch_evals,
            self.loop_isolation.gdn_final_commits,
            self.loop_isolation.ple_r0_fills,
            self.loop_isolation.ple_r_ge1_nvme_reads,
            self.loop_isolation.qsa_index_reuses,
            self.loop_isolation.moe_r_ge1_cold_stalls,
            self.heap_delta.blocks_in_use,
            self.heap_delta.size_in_use,
            self.swapouts_delta,
            self.pageouts_delta,
        });
        if (self.retired_kv_chunks > 0 or self.kv_retire_events > 0) {
            try out.print(
                \\graph_bench.retired_kv_chunks    {d} (events={d})
                \\graph_bench.kv_wired_mib         active={d:.2} retired_q8={d:.2}
                \\
            , .{
                self.retired_kv_chunks,
                self.kv_retire_events,
                @as(f64, @floatFromInt(self.active_kv_wired_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(self.retired_kv_wired_bytes)) / (1024.0 * 1024.0),
            });
        }
        if (self.ple_stats) |ps| {
            try out.print(
                \\graph_bench.ple_nvme_reads       {d}
                \\graph_bench.ple_cache_hits       {d}
                \\
            , .{ ps.nvme_reads, ps.cache_hits });
        }
        if (self.cold_stats) |cs| {
            const ct = cs.cache_telemetry;
            try out.print(
                \\graph_bench.cold_experts         {d} (slots={d}, backend={s}, ane_pred={s})
                \\graph_bench.cold_hits            hot={d} cache={d} prefetch={d} sync_miss={d}
                \\graph_bench.cold_promotions      session={d} promoted_hits={d} probation_evict={d} skipped_min_w={d}
                \\graph_bench.cold_hit_rates       prefetch={d:.3} cold_total={d:.3} bytes_read={d} evictions={d}
                \\graph_bench.cold_unused_prefetched_resident {d}
                \\graph_bench.cold_acquire_wall_us {d:.1}
                \\
            , .{
                cs.total_cold_experts,
                cs.slot_count,
                cs.io_backend.label(),
                if (cs.ane_predictor_active) "on" else "off",
                ct.hot_hits,
                ct.cache_hits,
                ct.prefetch_hits,
                ct.sync_misses,
                ct.session_promotions,
                ct.promoted_hits,
                ct.probation_evictions,
                ct.cold_skipped_min_weight,
                ct.prefetchHitRate(),
                ct.coldHitRate(),
                ct.bytes_read,
                ct.evictions,
                ct.unused_prefetched_resident,
                ct.acquireWallUs(),
            });
        }
        const pt = self.decode_phase_timings;
        try out.print(
            \\graph_bench.phase.flush_frame_us          {d:.1}
            \\graph_bench.phase.flush_frame_count       {d}
            \\graph_bench.phase.prepare_ple_us          {d:.1}
            \\graph_bench.phase.prepare_ple_count       {d}
            \\graph_bench.phase.acquire_cold_us         {d:.1}
            \\graph_bench.phase.acquire_cold_count      {d}
            \\graph_bench.phase.drain_ane_us            {d:.1}
            \\graph_bench.phase.drain_ane_count         {d}
            \\graph_bench.phase.drain_ane_overlapped    {d}
            \\graph_bench.phase.drain_ane_poll_hits     {d}
            \\graph_bench.phase.ane_active_layers       {d}
            \\graph_bench.phase.ane_bypass_layers       {d}
            \\graph_bench.phase.ane_bypass_transitions  {d}
            \\graph_bench.phase.early_ple_frame_commits {d}
            \\graph_bench.phase.two_stage_moe_overlaps  {d}
            \\graph_bench.phase.two_stage_moe_wait_us   {d:.1}
            \\graph_bench.ane_policy                    {s}
            \\
        , .{
            pt.flushFrameUs(),
            pt.flush_frame_count,
            pt.preparePleUs(),
            pt.prepare_ple_count,
            pt.acquireColdUs(),
            pt.acquire_cold_count,
            pt.drainAneUs(),
            pt.drain_ane_count,
            pt.drain_ane_overlapped_count,
            pt.drain_ane_poll_hits,
            pt.ane_active_layers,
            pt.ane_bypass_layers,
            pt.ane_bypass_transitions,
            pt.early_ple_frame_commits,
            pt.two_stage_moe_overlaps,
            pt.twoStageMoeWaitUs(),
            self.ane_policy.label(),
        });
    }
};

pub const GraphDecodeBenchError = graph.GraphLoadError || graph.GraphStepError || vmstat.Error || vmstat.SwapError || error{InvalidConfig};

pub fn runGraphDecodeBenchFromFile(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    cfg: graph.GraphConfig,
    opts: GraphDecodeBenchOptions,
) GraphDecodeBenchError!GraphDecodeBenchResult {
    if (opts.decode_steps == 0 or opts.prefill_tokens + 1 >= opts.max_seq_len) return error.InvalidConfig;

    const load_t0 = try vmstat.nowNs();
    var model = try graph.GraphModel.loadFromFile(allocator, amf_path, cfg, .{
        .max_seq_len = opts.max_seq_len,
        .max_tree_nodes = if (opts.gpu_prefill_mode == .tree64) 64 else 16,
        .wired_budget_override = opts.budget_override,
        .ple_paths = opts.ple_paths,
        .loop_adapter_amf_path = opts.loop_adapter_amf_path,
        .max_loops_override = opts.max_loops_override,
        .enable_loop_early_exit = opts.enable_loop_early_exit,
        .cold_slot_count = opts.cold_slot_count,
        .cold_media_path = opts.cold_media_path,
        .io_backend = opts.io_backend,
        .kv_retire_q8_after_chunks = opts.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = opts.gpu_prefill_mode,
        .strict_live_ram = opts.strict_live_ram,
        .prefill_backend_mode = opts.prefill_backend_mode,
        .strict_nax = opts.strict_nax,
        .bus_bandwidth_gbs_override = opts.bus_bandwidth_gbs_override,
        .cold_expert_min_weight = opts.cold_expert_min_weight,
        .use_sme2_controllers = opts.use_sme2_controllers,
        .enable_ane_predictor = opts.enable_ane_predictor,
        .xlp_path = opts.xlp_path,
        .ane_admit_ranks = opts.ane_admit_ranks,
        .ane_policy = opts.ane_policy,
        .cluster_coordinator = opts.cluster_coordinator,
        .enable_g18_fusion = opts.enable_g18_fusion,
    });
    defer model.deinit(allocator);
    model.enable_two_stage_moe_overlap = opts.enable_two_stage_moe_overlap;
    model.enable_g18_fusion = opts.enable_g18_fusion;
    const load_t1 = try vmstat.nowNs();

    const prompt_toks = try allocator.alloc(u32, opts.prefill_tokens);
    defer allocator.free(prompt_toks);
    for (0..opts.prefill_tokens) |p| {
        prompt_toks[p] = @intCast((p * 17 + 5) % cfg.vocab_size);
    }

    const vm_before = try vmstat.Snapshot.capture();
    const pre_t0 = try vmstat.nowNs();
    var cur_tok = try model.prefillChunk(prompt_toks, 0, true);
    const pre_t1 = try vmstat.nowNs();

    const eval_pos: u32 = opts.prefill_tokens;
    for (0..opts.warmup_steps) |_| {
        cur_tok = try model.stepDecode(cur_tok, eval_pos);
    }

    model.resetLoopIsolationStats();
    model.resetColdTelemetry();
    model.resetPleStats();
    model.resetDecodePhaseTimings();

    const heap_before = try vmstat.Snapshot.capture();
    const dec_t0 = try vmstat.nowNs();
    for (0..opts.decode_steps) |_| {
        cur_tok = try model.stepDecode(cur_tok, eval_pos);
    }
    const dec_t1 = try vmstat.nowNs();
    const heap_after = try vmstat.Snapshot.capture();
    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, opts.swap_policy);

    const seq_len: u32 = eval_pos + 1;
    return .{
        .attention_summary = cfg.axes.attentionSummaryLabel(),
        .ffn_label = cfg.axes.ffn_kind.label(),
        .residual_label = cfg.axes.residual_kind.label(),
        .loop_label = cfg.axes.loop_schedule.mode.label(),
        .gpu_prefill_mode = opts.gpu_prefill_mode,
        .spec_bus_gbs = model.chip_profile.spec_bus_gbs,
        .empirical_stream_gbs = model.chip_profile.empirical_stream_gbs,
        .measured_layers = cfg.num_hidden_layers,
        .effective_loops = model.effective_max_loops,
        .prefill_tokens = opts.prefill_tokens,
        .aliased_scratch_saved_bytes = model.aliased_scratch_saved_bytes,
        .canary_us = if (model.canary_result) |cr| cr.elapsed_us else 0.0,
        .seq_len = seq_len,
        .decode_steps = opts.decode_steps,
        .shard_count = model.shardCount(),
        .wired_bytes = model.totalWiredBytes(),
        .load_ms = @as(f64, @floatFromInt(load_t1 - load_t0)) / 1_000_000.0,
        .prefill_ms = @as(f64, @floatFromInt(pre_t1 - pre_t0)) / 1_000_000.0,
        .decode_ns = dec_t1 - dec_t0,
        .bytes_per_tok = model.bytesPerDecodeToken(seq_len),
        .loop_isolation = model.loopIsolationStats(),
        .ple_stats = model.pleStats(),
        .decode_phase_timings = model.decodePhaseTimings(),
        .ane_policy = model.anePolicy(),
        .cold_stats = model.coldExpertStats(),
        .retired_kv_chunks = model.retiredKvChunks(),
        .kv_retire_events = model.kvRetireEvents(),
        .active_kv_wired_bytes = model.activeKvWiredBytes(),
        .retired_kv_wired_bytes = model.retiredKvWiredBytes(),
        .heap_delta = vmstat.heapDelta(heap_before, heap_after),
        .swapouts_delta = vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
        .pageouts_delta = vmstat.Snapshot.pageoutDelta(vm_before, vm_after),
    };
}

pub const M6Config = struct {
    // Section 1: G8 GDN, G9 QSA, G10 GR, G7 512E MoE
    gdn_k_heads: u32 = 16,
    gdn_v_heads: u32 = 32,
    gdn_head_k: u32 = 128,
    gdn_head_v: u32 = 128,
    gdn_prefill_seq: u32 = 256,
    gdn_reps: u32 = 32,

    qsa_q_heads: u32 = 16,
    qsa_kv_heads: u32 = 4,
    qsa_head_dim: u32 = 128,
    qsa_block_size: u32 = 16,
    qsa_top_k_blocks: u32 = 8,
    qsa_full_kv_len: u32 = 512,
    qsa_swa_kv_len: u32 = 128,
    qsa_reps: u32 = 32,

    gr_hidden: u32 = 2048,
    gr_reps: u32 = 48,

    moe512_num_experts: u32 = 512,
    moe512_top_k: u32 = 10,
    moe512_hidden: u32 = 1024,
    moe512_inter: u32 = 256,
    moe512_shared_inter: u32 = 512,
    moe512_reps: u32 = 16,

    // Section 2: C10 PLE F_NOCACHE + r>=1 zero-NVMe isolation
    ple_num_shards: u32 = 4,
    ple_rows_per_shard: u32 = 2048,
    ple_embed_dim: u32 = 256,
    ple_cache_pages: usize = 8,
    ple_cold_queries: u32 = 48,
    ple_hit_queries: u32 = 64,
    ple_loop_steps: u32 = 16,

    // Section 3: End-to-end scale-qwen4-512e + MTP spec-decode
    qwen4_hidden: u32 = 128,
    qwen4_vocab: u32 = 256,
    qwen4_moe_inter: u32 = 128,
    qwen4_shared_inter: u32 = 128,
    qwen4_num_experts: u32 = 512,
    qwen4_top_k: u32 = 10,
    qwen4_cold_per_layer: u32 = 32,
    qwen4_ple_shards: u32 = 4,
    qwen4_ple_rows: u64 = 256,
    qwen4_gen_tokens: u32 = 16,

    // Section 4: D12 SelfSpecRecurrent sweep (R = 1, 2, 3, 4)
    loop_hidden: u32 = 1024,
    loop_inter: u32 = 3584,
    loop_vocab: u32 = 1024,
    loop_num_layers: u32 = 8, // 1 Prelude + 6 Core + 1 Coda (~50 MiB q4 Core > L2/SLC)
    loop_num_heads: u32 = 8,
    loop_num_kv_heads: u32 = 2,
    loop_head_dim: u32 = 128,
    loop_use_q4: bool = true,
    loop_serial_steps: u32 = 12,
    loop_batch_reps: u32 = 8,
    loop_spec_tokens: u32 = 16,

    // Section 5: D13 Placement.cpu_sme2 vs .gpu
    d13_scale_down: u32 = 1, // 1 for production shapes; 8 for tiny unit test
    d13_iters: u32 = 15,
    d13_warmups: u32 = 3,

    timeout_ms: u64 = 30_000,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M6OpsReport = struct {
    // G8 GDN
    gdn_prefill_seq: u32,
    gdn_prefill_us: f64,
    gdn_prefill_tok_per_s: f64,
    gdn_prefill_gbs: f64,
    gdn_decode_us: f64,
    gdn_decode_gbs: f64,
    gdn_stmp_us: f64,
    gdn_commit_us: f64,
    gdn_stmp_isolated: bool,

    // G9 QSA
    qsa_mrope_us: f64,
    qsa_full512_r0_us: f64,
    qsa_full512_reuse_us: f64,
    qsa_swa128_r0_us: f64,
    qsa_swa128_reuse_us: f64,

    // G10 4-branch GR
    gr_hidden: u32,
    gr_m1_us: f64,
    gr_m1_gbs: f64,
    gr_m16_us: f64,
    gr_m16_gbs: f64,

    // G7 512-expert top-10 + shared_expert MoE
    moe512_num_experts: u32,
    moe512_top_k: u32,
    moe512_wired_mib: u64,
    moe512_m1_us: f64,
    moe512_m1_gbs: f64,
    moe512_m1_unique: u32,
    moe512_m16_us: f64,
    moe512_m16_gbs: f64,
    moe512_m16_unique: u32,
    moe512_dedup_ratio: f64,
};

pub const M6PleReport = struct {
    num_shards: u32,
    total_rows: u64,
    embed_dim: u32,
    wired_kib: u64,
    cold_p50_us: f64,
    cold_p99_us: f64,
    hit_p50_us: f64,
    r0_nvme_reads: u64,
    r_ge1_nvme_reads: u64,
    r_ge1_scratch_reuses: u64,
};

pub const M6ScaleQwen4Report = struct {
    num_experts: u32,
    top_k: u32,
    cold_per_layer: u32,
    ple_shards: u32,
    wired_mib: u64,
    gen_tokens: u32,
    serial_tok_per_s: f64,
    mtp_tok_per_s: f64,
    mtp_tau: f64,
    mtp_placement: draft_mod.Placement,
    bit_exact_mtp: bool,
    cold_hits: u64,
    cold_misses: u64,
    ple_nvme_reads: u64,
    ple_r_ge1_nvme_reads: u64,
};

pub const M6SelfSpecRow = struct {
    loops: u32,
    serial_ms_per_tok: f64,
    serial_tok_per_s: f64,
    ratio_vs_r1: f64,
    verify_m4_ms: f64,
    verify_m8_ms: f64,
    verify_m12_ms: f64,
    verify_m16_ms: f64,
    breakeven_m: u32, // 0 if > 16
    spec_m8_tok_per_s: f64,
    spec_m8_tau: f64,
    spec_m16_tok_per_s: f64,
    spec_m16_tau: f64,
    bit_exact: bool,
};

pub const M6SelfSpecReport = struct {
    core_layers: u32,
    core_weight_mib: f64,
    total_wired_mib: u64,
    rows: [4]M6SelfSpecRow,
};

pub const M6SmeDraftRow = struct {
    label: []const u8,
    dtype_label: []const u8,
    n: u32,
    k: u32,
    m: u32,
    weight_bytes: usize,
    fits_l2: bool,
    sme2_us: f64,
    gpu_us: f64,
    prefer_sme2: bool,
};

pub const M6Report = struct {
    ops: M6OpsReport,
    ple: M6PleReport,
    scale_qwen4: M6ScaleQwen4Report,
    self_spec: M6SelfSpecReport,
    d13_rows: [12]M6SmeDraftRow,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn write(self: *const M6Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.writeAll("=== Milestone M6 Benchmark Suite (Qwen3.8-Flash-Next + LoopSchedule + D12/D13) ===\n\n");

        // 1. Operators (G8, G9, G10, G7)
        try out.writeAll("--- 1. Hybrid-Sparse Operators (G8 GDN, G9 QSA, G10 4-Branch GR, G7 512E MoE) ---\n");
        try out.print(
            \\g8.gdn.prefill_seq               {d}
            \\g8.gdn.prefill_us                {d:.1}
            \\g8.gdn.prefill_tok_per_s         {d:.1}
            \\g8.gdn.prefill_gbs               {d:.2}
            \\g8.gdn.decode_m1_us              {d:.1}
            \\g8.gdn.decode_m1_gbs             {d:.2}
            \\g8.gdn.stmp_eval_us              {d:.1}
            \\g8.gdn.stmp_commit_us            {d:.1}
            \\g8.gdn.stmp_isolated             {}
            \\g9.qsa.mrope_yarn_us             {d:.1}
            \\g9.qsa.full512_r0_us             {d:.1}
            \\g9.qsa.full512_reuse_us          {d:.1}
            \\g9.qsa.full512_reuse_speedup     {d:.2}x
            \\g9.qsa.swa128_r0_us              {d:.1}
            \\g9.qsa.swa128_reuse_us           {d:.1}
            \\g9.qsa.swa128_reuse_speedup      {d:.2}x
            \\g10.gr.hidden                    {d}
            \\g10.gr.m1_us                     {d:.1}
            \\g10.gr.m1_gbs                    {d:.2}
            \\g10.gr.m16_us                    {d:.1}
            \\g10.gr.m16_gbs                   {d:.2}
            \\g7.moe512.experts                {d} (top-{d} + shared_expert)
            \\g7.moe512.wired_mib              {d}
            \\g7.moe512.m1_us                  {d:.1}
            \\g7.moe512.m1_gbs                 {d:.2}
            \\g7.moe512.m1_unique_experts      {d}
            \\g7.moe512.m16_us                 {d:.1}
            \\g7.moe512.m16_gbs                {d:.2}
            \\g7.moe512.m16_unique_experts     {d}
            \\g7.moe512.m16_dedup_ratio        {d:.2}x
            \\
        , .{
            self.ops.gdn_prefill_seq,
            self.ops.gdn_prefill_us,
            self.ops.gdn_prefill_tok_per_s,
            self.ops.gdn_prefill_gbs,
            self.ops.gdn_decode_us,
            self.ops.gdn_decode_gbs,
            self.ops.gdn_stmp_us,
            self.ops.gdn_commit_us,
            self.ops.gdn_stmp_isolated,
            self.ops.qsa_mrope_us,
            self.ops.qsa_full512_r0_us,
            self.ops.qsa_full512_reuse_us,
            if (self.ops.qsa_full512_reuse_us > 0.0) self.ops.qsa_full512_r0_us / self.ops.qsa_full512_reuse_us else 0.0,
            self.ops.qsa_swa128_r0_us,
            self.ops.qsa_swa128_reuse_us,
            if (self.ops.qsa_swa128_reuse_us > 0.0) self.ops.qsa_swa128_r0_us / self.ops.qsa_swa128_reuse_us else 0.0,
            self.ops.gr_hidden,
            self.ops.gr_m1_us,
            self.ops.gr_m1_gbs,
            self.ops.gr_m16_us,
            self.ops.gr_m16_gbs,
            self.ops.moe512_num_experts,
            self.ops.moe512_top_k,
            self.ops.moe512_wired_mib,
            self.ops.moe512_m1_us,
            self.ops.moe512_m1_gbs,
            self.ops.moe512_m1_unique,
            self.ops.moe512_m16_us,
            self.ops.moe512_m16_gbs,
            self.ops.moe512_m16_unique,
            self.ops.moe512_dedup_ratio,
        });

        // 2. C10 PLE
        try out.writeAll("\n--- 2. C10 F_NOCACHE NVMe PLE Store & Loop Isolation (r >= 1) ---\n");
        try out.print(
            \\c10.ple.shards                   {d}
            \\c10.ple.total_rows               {d}
            \\c10.ple.embed_dim                {d}
            \\c10.ple.wired_kib                {d}
            \\c10.ple.cold_nvme_p50_us         {d:.2}
            \\c10.ple.cold_nvme_p99_us         {d:.2}
            \\c10.ple.wired_lru_hit_p50_us     {d:.2}
            \\c10.ple.loop_r0_nvme_reads       {d}
            \\c10.ple.loop_r_ge1_nvme_reads    {d}
            \\c10.ple.loop_r_ge1_reuses        {d}
            \\
        , .{
            self.ple.num_shards,
            self.ple.total_rows,
            self.ple.embed_dim,
            self.ple.wired_kib,
            self.ple.cold_p50_us,
            self.ple.cold_p99_us,
            self.ple.hit_p50_us,
            self.ple.r0_nvme_reads,
            self.ple.r_ge1_nvme_reads,
            self.ple.r_ge1_scratch_reuses,
        });

        // 3. scale-qwen4-512e + MTP
        try out.writeAll("\n--- 3. End-to-End scale-qwen4-512e (3:1 GDN:QSA, 4-Branch GR, 512E+Shared, PLE, Cold, MTP) ---\n");
        try out.print(
            \\qwen4_512e.experts               {d} (top-{d} + shared, {d} cold/layer)
            \\qwen4_512e.ple_shards            {d}
            \\qwen4_512e.wired_mib             {d}
            \\qwen4_512e.gen_tokens            {d}
            \\qwen4_512e.serial_tok_per_s      {d:.2}
            \\qwen4_512e.mtp_tok_per_s         {d:.2}
            \\qwen4_512e.mtp_mean_accept_tau   {d:.3}
            \\qwen4_512e.mtp_placement         {s}
            \\qwen4_512e.mtp_bit_exact_t0      {}
            \\qwen4_512e.cold_hits             {d}
            \\qwen4_512e.cold_misses           {d}
            \\qwen4_512e.ple_nvme_reads        {d}
            \\qwen4_512e.ple_r_ge1_nvme_reads  {d}
            \\
        , .{
            self.scale_qwen4.num_experts,
            self.scale_qwen4.top_k,
            self.scale_qwen4.cold_per_layer,
            self.scale_qwen4.ple_shards,
            self.scale_qwen4.wired_mib,
            self.scale_qwen4.gen_tokens,
            self.scale_qwen4.serial_tok_per_s,
            self.scale_qwen4.mtp_tok_per_s,
            self.scale_qwen4.mtp_tau,
            self.scale_qwen4.mtp_placement.label(),
            self.scale_qwen4.bit_exact_mtp,
            self.scale_qwen4.cold_hits,
            self.scale_qwen4.cold_misses,
            self.scale_qwen4.ple_nvme_reads,
            self.scale_qwen4.ple_r_ge1_nvme_reads,
        });

        // 4. D12 SelfSpecRecurrent sweep
        try out.writeAll("\n--- 4. D12 SelfSpecRecurrent Sweep (R = 1, 2, 3, 4; Core > L2/SLC) ---\n");
        try out.print(
            \\d12.core_layers                  {d} ({d:.2} MiB q4 Core, {d} MiB total wired)
            \\R   serial_ms   serial_tok/s  vs_R1   vM4_ms  vM8_ms  vM12_ms vM16_ms break_M  specM8_tok/s (tau)   specM16_tok/s (tau)  t0_exact
            \\
        , .{
            self.self_spec.core_layers,
            self.self_spec.core_weight_mib,
            self.self_spec.total_wired_mib,
        });
        for (self.self_spec.rows) |row| {
            try out.print(
                "{d:<3} {d:>8.3}    {d:>10.2}  {d:>5.2}x  {d:>6.2}  {d:>6.2}  {d:>6.2}  {d:>6.2}  {d:>5}    {d:>9.2} ({d:.2})    {d:>9.2} ({d:.2})   {}\n",
                .{
                    row.loops,
                    row.serial_ms_per_tok,
                    row.serial_tok_per_s,
                    row.ratio_vs_r1,
                    row.verify_m4_ms,
                    row.verify_m8_ms,
                    row.verify_m12_ms,
                    row.verify_m16_ms,
                    row.breakeven_m,
                    row.spec_m8_tok_per_s,
                    row.spec_m8_tau,
                    row.spec_m16_tok_per_s,
                    row.spec_m16_tau,
                    row.bit_exact,
                },
            );
        }

        // 5. D13 cpu_sme2 vs gpu
        try out.writeAll("\n--- 5. D13 Placement.cpu_sme2 vs .gpu (L2-Resident Draft Projections) ---\n");
        try out.writeAll("subgraph                    dtype  N     K     M   w_kib    l2    sme2_us   gpu_us  gpu/sme  winner\n");
        for (self.d13_rows) |row| {
            const ratio = if (row.sme2_us > 0.0) row.gpu_us / row.sme2_us else 0.0;
            try out.print(
                "{s:<27} {s:<5} {d:>5} {d:>5} {d:>2} {d:>7.1}  {s:<4}  {d:>8.1} {d:>8.1}  {d:>6.2}x  {s}\n",
                .{
                    row.label,
                    row.dtype_label,
                    row.n,
                    row.k,
                    row.m,
                    @as(f64, @floatFromInt(row.weight_bytes)) / 1024.0,
                    if (row.fits_l2) "yes" else "no",
                    row.sme2_us,
                    row.gpu_us,
                    ratio,
                    if (row.prefer_sme2) "cpu_sme2" else "gpu",
                },
            );
        }

        const sw_delta = vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after);
        const pg_delta = vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after);
        try out.print(
            \\
            \\m6.swap.swapouts_delta           {d}
            \\m6.swap.pageouts_delta           {d}
            \\m6.swap.status                   {s}
            \\
        , .{
            sw_delta,
            pg_delta,
            if (sw_delta == 0) "PASS (no swap)" else "FAIL (swap detected)",
        });
    }
};

fn removeDirRecursiveBestEffort(allocator: std.mem.Allocator, dir_path: []const u8) void {
    const dir_z = std.fmt.allocPrintSentinel(allocator, "{s}", .{dir_path}, 0) catch return;
    defer allocator.free(dir_z);
    if (std.c.opendir(dir_z.ptr)) |dp| {
        defer _ = std.c.closedir(dp);
        while (std.c.readdir(dp)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
            const child = std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir_path, name }, 0) catch continue;
            defer allocator.free(child);
            _ = std.c.unlink(child.ptr);
        }
    }
    _ = std.c.rmdir(dir_z.ptr);
}

fn makeM6TempDir(allocator: std.mem.Allocator, tag: []const u8) ![]u8 {
    const root = paths.tmpDir();
    const root_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{root}, 0);
    defer allocator.free(root_z);
    _ = std.c.mkdir(root_z.ptr, 0o755);
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_z = try paths.joinPathFmtZ(&dir_buf, root, "aminfer_m6_{s}_{d}", .{ tag, std.c.getpid() });
    const dir = try allocator.dupe(u8, dir_z);
    errdefer allocator.free(dir);
    _ = std.c.mkdir(dir_z.ptr, 0o755);
    return dir;
}

fn runM6OpsBench(allocator: std.mem.Allocator, cfg: M6Config) !M6OpsReport {
    var device = try metal.Device.open();
    defer device.close();
    const facts = try sysinfo.Facts.read();
    const dev_info = try device.info();
    const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});
    var library = try metal.Library.openEmbedded(device);
    defer library.close();
    var compute = try metal.Compute.init(device);
    defer compute.close();

    var hp = try hybrid.HybridPipelines.init(device, library);
    defer hp.close();
    var mp = try moe.MoePipelines.init(device, library);
    defer mp.close();

    // --- 1A. G8 GDN: prefill (seq), decode (M=1), S_tmp isolation + commit ---
    const gdn_spec: hybrid.GdnStateSpec = .{
        .num_gdn_layers = 1,
        .num_v_heads = cfg.gdn_v_heads,
        .head_k_dim = cfg.gdn_head_k,
        .head_v_dim = cfg.gdn_head_v,
    };
    const gdn_state_bytes = try hybrid.GdnStateArena.requiredBytes(gdn_spec);
    const qk_dim: usize = @as(usize, cfg.gdn_k_heads) * cfg.gdn_head_k;
    const v_dim: usize = @as(usize, cfg.gdn_v_heads) * cfg.gdn_head_v;
    const seq_u: usize = cfg.gdn_prefill_seq;

    var gdn_arena = try arena_mod.WiredArena.init(
        try page.alignUp(
            gdn_state_bytes +
                amf.align64(seq_u * qk_dim * 2) * 2 +
                amf.align64(seq_u * v_dim * 2) * 2 +
                amf.align64(seq_u * cfg.gdn_v_heads * 4) * 2 +
                65536,
        ),
        wired_budget,
    );
    defer gdn_arena.deinit();
    var gdn_buf = try metal.Buffer.wrap(device, gdn_arena.bytes());
    defer gdn_buf.close();
    try compute.makeResident(&.{gdn_buf});
    defer compute.removeResident(&.{gdn_buf}) catch |err| std.debug.panic("removeResident failed: {}", .{err});

    var gdn_states = try hybrid.GdnStateArena.init(&gdn_arena, gdn_spec);
    gdn_states.resetAll();
    const gdn_q = try gdn_arena.allocAligned(seq_u * qk_dim * 2, 64);
    const gdn_k = try gdn_arena.allocAligned(seq_u * qk_dim * 2, 64);
    const gdn_v = try gdn_arena.allocAligned(seq_u * v_dim * 2, 64);
    const gdn_y = try gdn_arena.allocAligned(seq_u * v_dim * 2, 64);
    const gdn_g = try gdn_arena.allocAligned(seq_u * cfg.gdn_v_heads * 4, 64);
    const gdn_beta = try gdn_arena.allocAligned(seq_u * cfg.gdn_v_heads * 4, 64);
    fillDeterministicF16Slice(gdn_q, 1001, 0.15);
    fillDeterministicF16Slice(gdn_k, 1002, 0.15);
    fillDeterministicF16Slice(gdn_v, 1003, 0.15);
    {
        const gs = std.mem.bytesAsSlice(f32, gdn_g);
        const bs = std.mem.bytesAsSlice(f32, gdn_beta);
        for (gs) |*v| v.* = -0.05;
        for (bs) |*v| v.* = -1.0;
    }

    const gdn_q_b: metal.BufferBinding = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(gdn_q.ptr) };
    const gdn_k_b: metal.BufferBinding = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(gdn_k.ptr) };
    const gdn_v_b: metal.BufferBinding = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(gdn_v.ptr) };
    const gdn_y_b: metal.BufferBinding = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(gdn_y.ptr) };
    const gdn_g_b: metal.BufferBinding = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(gdn_g.ptr) };
    const gdn_beta_b: metal.BufferBinding = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(gdn_beta.ptr) };
    const st_comm = try gdn_states.committedBinding(gdn_buf, 0);
    const st_tmp = try gdn_states.scratchBinding(gdn_buf, 0);

    // Warmup + timed GDN prefill
    const prefill_reps: u32 = @max(@as(u32, 2), cfg.gdn_reps / 4);
    for (0..2) |_| {
        var frame = try compute.beginFrame(cfg.timeout_ms);
        errdefer frame.abort();
        try hp.encodeGdnPrefill(&frame, .{
            .q = gdn_q_b,
            .k = gdn_k_b,
            .v = gdn_v_b,
            .g = gdn_g_b,
            .beta = gdn_beta_b,
            .state_in = st_comm,
            .state_out = st_comm,
            .out = gdn_y_b,
            .seq_len = cfg.gdn_prefill_seq,
            .num_k_heads = cfg.gdn_k_heads,
            .num_v_heads = cfg.gdn_v_heads,
            .head_k_dim = cfg.gdn_head_k,
            .head_v_dim = cfg.gdn_head_v,
        }, false);
        try compute.wait(try frame.commit(), cfg.timeout_ms);
    }
    const gdn_pre_t0 = try vmstat.nowNs();
    for (0..prefill_reps) |_| {
        var frame = try compute.beginFrame(cfg.timeout_ms);
        errdefer frame.abort();
        try hp.encodeGdnPrefill(&frame, .{
            .q = gdn_q_b,
            .k = gdn_k_b,
            .v = gdn_v_b,
            .g = gdn_g_b,
            .beta = gdn_beta_b,
            .state_in = st_comm,
            .state_out = st_comm,
            .out = gdn_y_b,
            .seq_len = cfg.gdn_prefill_seq,
            .num_k_heads = cfg.gdn_k_heads,
            .num_v_heads = cfg.gdn_v_heads,
            .head_k_dim = cfg.gdn_head_k,
            .head_v_dim = cfg.gdn_head_v,
        }, false);
        try compute.wait(try frame.commit(), cfg.timeout_ms);
    }
    const gdn_pre_t1 = try vmstat.nowNs();
    const gdn_prefill_us = @as(f64, @floatFromInt(gdn_pre_t1 - gdn_pre_t0)) / (@as(f64, @floatFromInt(prefill_reps)) * 1000.0);
    const single_state_bytes: u64 = @as(u64, gdn_states.layer_state_elems) * 4;
    const prefill_alg_bytes: u64 = 2 * single_state_bytes + @as(u64, seq_u) * (2 * qk_dim * 2 + 2 * v_dim * 2 + cfg.gdn_v_heads * 8);
    const gdn_prefill_gbs = @as(f64, @floatFromInt(prefill_alg_bytes)) / (gdn_prefill_us * 1000.0);
    const gdn_prefill_tok_per_s = @as(f64, @floatFromInt(cfg.gdn_prefill_seq)) * 1_000_000.0 / gdn_prefill_us;

    // Timed GDN decode (M=1 in-place S_t -> S_t)
    const gdn_dec_t0 = try vmstat.nowNs();
    {
        var frame = try compute.beginFrame(cfg.timeout_ms);
        errdefer frame.abort();
        for (0..cfg.gdn_reps) |rep| {
            try hp.encodeGdnDecode(&frame, .{
                .q = gdn_q_b,
                .k = gdn_k_b,
                .v = gdn_v_b,
                .g = gdn_g_b,
                .beta = gdn_beta_b,
                .state_in = st_comm,
                .state_out = st_comm,
                .out = gdn_y_b,
                .num_k_heads = cfg.gdn_k_heads,
                .num_v_heads = cfg.gdn_v_heads,
                .head_k_dim = cfg.gdn_head_k,
                .head_v_dim = cfg.gdn_head_v,
            }, rep > 0);
        }
        try compute.wait(try frame.commit(), cfg.timeout_ms);
    }
    const gdn_dec_t1 = try vmstat.nowNs();
    const gdn_decode_us = @as(f64, @floatFromInt(gdn_dec_t1 - gdn_dec_t0)) / (@as(f64, @floatFromInt(cfg.gdn_reps)) * 1000.0);
    const gdn_dec_bytes: u64 = 2 * single_state_bytes + (2 * qk_dim * 2 + 2 * v_dim * 2 + cfg.gdn_v_heads * 8);
    const gdn_decode_gbs = @as(f64, @floatFromInt(gdn_dec_bytes)) / (gdn_decode_us * 1000.0);

    // Loop-isolated S_tmp evaluation + verification + encodeCommitScratchState
    const snap_before = try allocator.dupe(f32, try gdn_states.committedLayerSlice(0));
    defer allocator.free(snap_before);
    const gdn_stmp_t0 = try vmstat.nowNs();
    {
        var frame = try compute.beginFrame(cfg.timeout_ms);
        errdefer frame.abort();
        for (0..cfg.gdn_reps) |rep| {
            try hp.encodeGdnDecode(&frame, .{
                .q = gdn_q_b,
                .k = gdn_k_b,
                .v = gdn_v_b,
                .g = gdn_g_b,
                .beta = gdn_beta_b,
                .state_in = st_comm,
                .state_out = st_tmp,
                .out = gdn_y_b,
                .num_k_heads = cfg.gdn_k_heads,
                .num_v_heads = cfg.gdn_v_heads,
                .head_k_dim = cfg.gdn_head_k,
                .head_v_dim = cfg.gdn_head_v,
            }, rep > 0);
        }
        try compute.wait(try frame.commit(), cfg.timeout_ms);
    }
    const gdn_stmp_t1 = try vmstat.nowNs();
    const gdn_stmp_us = @as(f64, @floatFromInt(gdn_stmp_t1 - gdn_stmp_t0)) / (@as(f64, @floatFromInt(cfg.gdn_reps)) * 1000.0);
    const committed_after_stmp = try gdn_states.committedLayerSlice(0);
    const gdn_stmp_isolated = std.mem.eql(u8, std.mem.sliceAsBytes(snap_before), std.mem.sliceAsBytes(committed_after_stmp));

    const gdn_cm_t0 = try vmstat.nowNs();
    {
        var frame = try compute.beginFrame(cfg.timeout_ms);
        errdefer frame.abort();
        for (0..cfg.gdn_reps) |rep| {
            try hp.encodeCommitScratchState(&frame, &gdn_states, gdn_buf, 0, rep > 0);
        }
        try compute.wait(try frame.commit(), cfg.timeout_ms);
    }
    const gdn_cm_t1 = try vmstat.nowNs();
    const gdn_commit_us = @as(f64, @floatFromInt(gdn_cm_t1 - gdn_cm_t0)) / (@as(f64, @floatFromInt(cfg.gdn_reps)) * 1000.0);

    // --- 1B. G9 QSA: [11,11,10] MRoPE + YaRN + 512/128 HybridKvRing + r>=1 index reuse ---
    const qsa_qd: usize = @as(usize, cfg.qsa_q_heads) * cfg.qsa_head_dim;
    const qsa_kvd: usize = @as(usize, cfg.qsa_kv_heads) * cfg.qsa_head_dim;
    const full_blocks: u32 = (cfg.qsa_full_kv_len + cfg.qsa_block_size - 1) / cfg.qsa_block_size;
    const swa_blocks: u32 = (cfg.qsa_swa_kv_len + cfg.qsa_block_size - 1) / cfg.qsa_block_size;
    const full_tiles: u32 = (cfg.qsa_full_kv_len + hybrid.QSA_FULL_CHUNK_TOKENS - 1) / hybrid.QSA_FULL_CHUNK_TOKENS;

    const full_idx_spec: hybrid.QsaIndexBufferSpec = .{
        .max_nodes = 16,
        .num_kv_heads = cfg.qsa_kv_heads,
        .top_k_blocks = cfg.qsa_top_k_blocks,
    };
    const qsa_arena_bytes = try page.alignUp(
        (try hybrid.HybridKvRing.tableRequiredBytes(full_tiles)) +
            (try hybrid.HybridKvRing.tableRequiredBytes(1)) +
            (try hybrid.QsaIndexBuffer.requiredBytes(full_idx_spec)) * 2 +
            amf.align64(@as(usize, full_blocks) * qsa_kvd * 2) +
            amf.align64(@as(usize, swa_blocks) * qsa_kvd * 2) +
            amf.align64(16 * qsa_qd * 2) * 2 +
            amf.align64(16 * qsa_kvd * 2) * 4 +
            amf.align64(@as(usize, cfg.qsa_head_dim) * 2) * 2 +
            65536,
    );
    var qsa_arena = try arena_mod.WiredArena.init(qsa_arena_bytes, wired_budget);
    defer qsa_arena.deinit();
    var qsa_buf = try metal.Buffer.wrap(device, qsa_arena.bytes());
    defer qsa_buf.close();
    try compute.makeResident(&.{qsa_buf});
    defer compute.removeResident(&.{qsa_buf}) catch |err| std.debug.panic("removeResident failed: {}", .{err});

    var full_ring = try hybrid.HybridKvRing.init(allocator, device, &qsa_arena, .{
        .mode = .full_chunk_512,
        .num_kv_heads = cfg.qsa_kv_heads,
        .head_dim = cfg.qsa_head_dim,
        .num_tiles = full_tiles,
    });
    defer full_ring.deinit(allocator);
    try full_ring.makeResident(compute);
    defer full_ring.removeResident(compute) catch |err| std.debug.panic("removeResident failed: {}", .{err});

    var swa_ring = try hybrid.HybridKvRing.init(allocator, device, &qsa_arena, .{
        .mode = .sliding_window_128,
        .num_kv_heads = cfg.qsa_kv_heads,
        .head_dim = cfg.qsa_head_dim,
        .num_tiles = 1,
    });
    defer swa_ring.deinit(allocator);
    try swa_ring.makeResident(compute);
    defer swa_ring.removeResident(compute) catch |err| std.debug.panic("removeResident failed: {}", .{err});

    const full_idx_buf = try hybrid.QsaIndexBuffer.init(&qsa_arena, full_idx_spec);
    const swa_idx_buf = try hybrid.QsaIndexBuffer.init(&qsa_arena, full_idx_spec);
    const full_bkeys = try qsa_arena.allocAligned(@as(usize, full_blocks) * qsa_kvd * 2, 64);
    const swa_bkeys = try qsa_arena.allocAligned(@as(usize, swa_blocks) * qsa_kvd * 2, 64);
    const qsa_q = try qsa_arena.allocAligned(16 * qsa_qd * 2, 64);
    const qsa_out = try qsa_arena.allocAligned(16 * qsa_qd * 2, 64);
    const qsa_k = try qsa_arena.allocAligned(16 * qsa_kvd * 2, 64);
    const qsa_v = try qsa_arena.allocAligned(16 * qsa_kvd * 2, 64);
    const qsa_tk = try qsa_arena.allocAligned(16 * qsa_kvd * 2, 64);
    const qsa_tv = try qsa_arena.allocAligned(16 * qsa_kvd * 2, 64);
    const qsa_qn = try qsa_arena.allocAligned(@as(usize, cfg.qsa_head_dim) * 2, 64);
    const qsa_kn = try qsa_arena.allocAligned(@as(usize, cfg.qsa_head_dim) * 2, 64);
    const qsa_pos3d = try qsa_arena.allocAligned(16 * @sizeOf(hybrid.Pos3D), 64);
    const qsa_masks = try qsa_arena.allocAligned(16 * @sizeOf(u64), 64);
    fillDeterministicF16Slice(full_bkeys, 2001, 0.2);
    fillDeterministicF16Slice(swa_bkeys, 2002, 0.2);
    fillDeterministicF16Slice(qsa_q, 2003, 0.2);
    fillDeterministicF16Slice(qsa_k, 2004, 0.2);
    fillDeterministicF16Slice(qsa_v, 2005, 0.2);
    fillDeterministicF16Slice(qsa_tk, 2006, 0.2);
    fillDeterministicF16Slice(qsa_tv, 2007, 0.2);
    fillConstantF16Slice(qsa_qn, 1.0);
    fillConstantF16Slice(qsa_kn, 1.0);
    {
        const p3 = std.mem.bytesAsSlice(hybrid.Pos3D, qsa_pos3d);
        const ms = std.mem.bytesAsSlice(u64, qsa_masks);
        for (0..16) |i| {
            p3[i] = hybrid.Pos3D.text(cfg.qsa_full_kv_len + @as(u32, @intCast(i)));
            ms[i] = (@as(u64, 1) << @intCast(i + 1)) - 1;
        }
    }

    const qsa_q_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_q.ptr) };
    const qsa_out_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_out.ptr) };
    const qsa_k_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_k.ptr) };
    const qsa_v_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_v.ptr) };
    const qsa_tk_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_tk.ptr) };
    const qsa_tv_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_tv.ptr) };
    const qsa_qn_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_qn.ptr) };
    const qsa_kn_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_kn.ptr) };
    const qsa_p3_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_pos3d.ptr) };
    const qsa_mk_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(qsa_masks.ptr) };
    const full_bk_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(full_bkeys.ptr) };
    const swa_bk_b: metal.BufferBinding = .{ .buffer = qsa_buf, .offset = qsa_arena.offsetOf(swa_bkeys.ptr) };

    // Time [11,11,10] MRoPE + YaRN (`encodeQsaTreeRope`, M=1)
    const mr_t0 = try vmstat.nowNs();
    {
        var frame = try compute.beginFrame(cfg.timeout_ms);
        errdefer frame.abort();
        for (0..cfg.qsa_reps) |rep| {
            try hp.encodeQsaTreeRope(&frame, .{
                .q = qsa_q_b,
                .k = qsa_k_b,
                .v = qsa_v_b,
                .q_norm = qsa_qn_b,
                .k_norm = qsa_kn_b,
                .positions_3d = qsa_p3_b,
                .k_tree_out = qsa_tk_b,
                .v_tree_out = qsa_tv_b,
                .num_nodes = 1,
                .num_q_heads = cfg.qsa_q_heads,
                .num_kv_heads = cfg.qsa_kv_heads,
                .head_dim = cfg.qsa_head_dim,
                .rotary_dim = 64,
                .mrope = hybrid.MropeSection.QWEN38_DEFAULT,
                .rms_eps = 1e-6,
                .rope_theta = 1_000_000.0,
                .yarn = .{ .factor = 4.0, .original_max_pos = 32768 },
                .norm_dtype = .f16,
            }, rep > 0);
        }
        try compute.wait(try frame.commit(), cfg.timeout_ms);
    }
    const mr_t1 = try vmstat.nowNs();
    const qsa_mrope_us = @as(f64, @floatFromInt(mr_t1 - mr_t0)) / (@as(f64, @floatFromInt(cfg.qsa_reps)) * 1000.0);

    // Time Full-512 ring r=0 vs r>=1 reuse
    const timeQsaRing = struct {
        fn call(
            comp: *metal.Compute,
            pipes: *const hybrid.HybridPipelines,
            ring: *const hybrid.HybridKvRing,
            idx_b: *const hybrid.QsaIndexBuffer,
            buf: metal.Buffer,
            q_b: metal.BufferBinding,
            bk_b: metal.BufferBinding,
            tk_b: metal.BufferBinding,
            tv_b: metal.BufferBinding,
            mk_b: metal.BufferBinding,
            out_b: metal.BufferBinding,
            c: M6Config,
            kv_len: u32,
            reuse: bool,
        ) !f64 {
            // Prime indices once before reuse benchmark so index buffer is valid.
            if (reuse) {
                var pf = try comp.beginFrame(c.timeout_ms);
                errdefer pf.abort();
                try pipes.encodeQsaAttention(&pf, .{
                    .q = q_b,
                    .kv_tiles = ring.tileTableBinding(buf),
                    .block_keys = bk_b,
                    .index_buf = idx_b,
                    .index_metal_buf = buf,
                    .k_tree = tk_b,
                    .v_tree = tv_b,
                    .ancestor_masks = mk_b,
                    .out = out_b,
                    .num_nodes = 1,
                    .num_q_heads = c.qsa_q_heads,
                    .num_kv_heads = c.qsa_kv_heads,
                    .head_dim = c.qsa_head_dim,
                    .kv_len = kv_len,
                    .window_size = ring.window_size,
                    .ring_capacity = ring.ring_capacity,
                    .chunk_tokens = ring.chunk_tokens,
                    .block_tokens = c.qsa_block_size,
                    .top_k_blocks = c.qsa_top_k_blocks,
                    .reuse_block_indices = false,
                }, false);
                try comp.wait(try pf.commit(), c.timeout_ms);
            }
            const t0 = try vmstat.nowNs();
            var frame = try comp.beginFrame(c.timeout_ms);
            errdefer frame.abort();
            for (0..c.qsa_reps) |rep| {
                try pipes.encodeQsaAttention(&frame, .{
                    .q = q_b,
                    .kv_tiles = ring.tileTableBinding(buf),
                    .block_keys = bk_b,
                    .index_buf = idx_b,
                    .index_metal_buf = buf,
                    .k_tree = tk_b,
                    .v_tree = tv_b,
                    .ancestor_masks = mk_b,
                    .out = out_b,
                    .num_nodes = 1,
                    .num_q_heads = c.qsa_q_heads,
                    .num_kv_heads = c.qsa_kv_heads,
                    .head_dim = c.qsa_head_dim,
                    .kv_len = kv_len,
                    .window_size = ring.window_size,
                    .ring_capacity = ring.ring_capacity,
                    .chunk_tokens = ring.chunk_tokens,
                    .block_tokens = c.qsa_block_size,
                    .top_k_blocks = c.qsa_top_k_blocks,
                    .reuse_block_indices = reuse,
                }, rep > 0);
            }
            try comp.wait(try frame.commit(), c.timeout_ms);
            const t1 = try vmstat.nowNs();
            return @as(f64, @floatFromInt(t1 - t0)) / (@as(f64, @floatFromInt(c.qsa_reps)) * 1000.0);
        }
    }.call;

    const qsa_full512_r0_us = try timeQsaRing(&compute, &hp, &full_ring, &full_idx_buf, qsa_buf, qsa_q_b, full_bk_b, qsa_tk_b, qsa_tv_b, qsa_mk_b, qsa_out_b, cfg, cfg.qsa_full_kv_len, false);
    const qsa_full512_reuse_us = try timeQsaRing(&compute, &hp, &full_ring, &full_idx_buf, qsa_buf, qsa_q_b, full_bk_b, qsa_tk_b, qsa_tv_b, qsa_mk_b, qsa_out_b, cfg, cfg.qsa_full_kv_len, true);
    const qsa_swa128_r0_us = try timeQsaRing(&compute, &hp, &swa_ring, &swa_idx_buf, qsa_buf, qsa_q_b, swa_bk_b, qsa_tk_b, qsa_tv_b, qsa_mk_b, qsa_out_b, cfg, cfg.qsa_swa_kv_len, false);
    const qsa_swa128_reuse_us = try timeQsaRing(&compute, &hp, &swa_ring, &swa_idx_buf, qsa_buf, qsa_q_b, swa_bk_b, qsa_tk_b, qsa_tv_b, qsa_mk_b, qsa_out_b, cfg, cfg.qsa_swa_kv_len, true);

    // --- 1C. G10 4-branch GR (M=1 and M=16) ---
    const gr_spec: hybrid.GrStreamSpec = .{
        .max_tokens = 16,
        .hidden_dim = cfg.gr_hidden,
        .dtype = .f16,
    };
    const gr_arena_bytes = try page.alignUp(
        (try hybrid.GrStreamArena.requiredBytes(gr_spec)) +
            amf.align64(16 * @as(usize, cfg.gr_hidden) * 2) * 3 +
            amf.align64(4 * @as(usize, cfg.gr_hidden) * 2) * 3 +
            amf.align64(16 * 16) * 3 +
            65536,
    );
    var gr_arena = try arena_mod.WiredArena.init(gr_arena_bytes, wired_budget);
    defer gr_arena.deinit();
    var gr_buf = try metal.Buffer.wrap(device, gr_arena.bytes());
    defer gr_buf.close();
    try compute.makeResident(&.{gr_buf});
    defer compute.removeResident(&.{gr_buf}) catch |err| std.debug.panic("removeResident failed: {}", .{err});

    const gr_stream = try hybrid.GrStreamArena.init(&gr_arena, gr_spec);
    const gr_x0 = try gr_arena.allocAligned(16 * @as(usize, cfg.gr_hidden) * 2, 64);
    const gr_xin = try gr_arena.allocAligned(16 * @as(usize, cfg.gr_hidden) * 2, 64);
    const gr_yd = try gr_arena.allocAligned(16 * @as(usize, cfg.gr_hidden) * 2, 64);
    const gr_wr = try gr_arena.allocAligned(4 * @as(usize, cfg.gr_hidden) * 2, 64);
    const gr_ww = try gr_arena.allocAligned(4 * @as(usize, cfg.gr_hidden) * 2, 64);
    const gr_wd = try gr_arena.allocAligned(4 * @as(usize, cfg.gr_hidden) * 2, 64);
    const gr_gr = try gr_arena.allocAligned(16 * 16, 64);
    const gr_gw = try gr_arena.allocAligned(16 * 16, 64);
    const gr_gd = try gr_arena.allocAligned(16 * 16, 64);
    fillDeterministicF16Slice(gr_x0, 3001, 0.2);
    fillDeterministicF16Slice(gr_yd, 3002, 0.2);
    fillDeterministicF16Slice(gr_wr, 3003, 0.1);
    fillDeterministicF16Slice(gr_ww, 3004, 0.1);
    fillDeterministicF16Slice(gr_wd, 3005, 0.1);

    const timeGr = struct {
        fn call(
            comp: *metal.Compute,
            pipes: *const hybrid.HybridPipelines,
            stream: *const hybrid.GrStreamArena,
            buf: metal.Buffer,
            arena_p: *const arena_mod.WiredArena,
            x0: []u8,
            xin: []u8,
            yd: []u8,
            wr: []u8,
            ww: []u8,
            wd: []u8,
            gr: []u8,
            gw: []u8,
            gd: []u8,
            m: u32,
            c: M6Config,
        ) !struct { us: f64, gbs: f64 } {
            const x0_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(x0.ptr) };
            const xin_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(xin.ptr) };
            const yd_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(yd.ptr) };
            const wr_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(wr.ptr) };
            const ww_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(ww.ptr) };
            const wd_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(wd.ptr) };
            const gr_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(gr.ptr) };
            const gw_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(gw.ptr) };
            const gd_b: metal.BufferBinding = .{ .buffer = buf, .offset = arena_p.offsetOf(gd.ptr) };
            const sb = stream.binding(buf);

            const t0 = try vmstat.nowNs();
            var frame = try comp.beginFrame(c.timeout_ms);
            errdefer frame.abort();
            for (0..c.gr_reps) |rep| {
                try pipes.encodeGrComputeGates(&frame, .{
                    .stream = sb,
                    .w_read = wr_b,
                    .w_write = ww_b,
                    .w_decay = wd_b,
                    .g_read_out = gr_b,
                    .g_write_out = gw_b,
                    .decay_out = gd_b,
                    .m = m,
                    .hidden_dim = c.gr_hidden,
                    .branch_token_stride = 16,
                    .weight_dtype = .f16,
                }, rep > 0);
                try pipes.encodeGrReadGate(&frame, .{
                    .stream = sb,
                    .g_read = gr_b,
                    .x_in = xin_b,
                    .m = m,
                    .hidden_dim = c.gr_hidden,
                    .branch_token_stride = 16,
                }, true);
                try pipes.encodeGrWriteGate(&frame, .{
                    .stream = sb,
                    .y_delta = yd_b,
                    .decay = gd_b,
                    .g_write = gw_b,
                    .m = m,
                    .hidden_dim = c.gr_hidden,
                    .branch_token_stride = 16,
                }, true);
                try pipes.encodeGrCollapse(&frame, .{
                    .stream = sb,
                    .out = x0_b,
                    .mode = .mean,
                    .m = m,
                    .hidden_dim = c.gr_hidden,
                    .branch_token_stride = 16,
                }, true);
            }
            try comp.wait(try frame.commit(), c.timeout_ms);
            const t1 = try vmstat.nowNs();
            const us = @as(f64, @floatFromInt(t1 - t0)) / (@as(f64, @floatFromInt(c.gr_reps)) * 1000.0);
            // Stream traffic across compute_gates + read + write + collapse:
            // read 4*m*H (gates) + read 4*m*H + write m*H (read_gate) + read/write 4*m*H + read m*H (write_gate) + read 4*m*H + write m*H (collapse) + 3*4*H weights
            const bytes: u64 = (@as(u64, m) * c.gr_hidden * 2) * (4 + 5 + 9 + 5) + 3 * 4 * @as(u64, c.gr_hidden) * 2;
            return .{ .us = us, .gbs = @as(f64, @floatFromInt(bytes)) / (us * 1000.0) };
        }
    }.call;

    const gr_m1 = try timeGr(&compute, &hp, &gr_stream, gr_buf, &gr_arena, gr_x0, gr_xin, gr_yd, gr_wr, gr_ww, gr_wd, gr_gr, gr_gw, gr_gd, 1, cfg);
    const gr_m16 = try timeGr(&compute, &hp, &gr_stream, gr_buf, &gr_arena, gr_x0, gr_xin, gr_yd, gr_wr, gr_ww, gr_wd, gr_gr, gr_gw, gr_gd, 16, cfg);

    // --- 1D. G7 512-expert top-10 + shared_expert MoE (M=1 and M=16 CSR dedup) ---
    const e_cnt = cfg.moe512_num_experts;
    const h512 = cfg.moe512_hidden;
    const inter512 = cfg.moe512_inter;
    const sh_inter512 = cfg.moe512_shared_inter;
    const q4_gu_qbytes: usize = @as(usize, inter512) * (h512 / 2);
    const q4_gu_sbbytes: usize = @as(usize, inter512) * (h512 / 64) * 4;
    const q4_dn_qbytes: usize = @as(usize, h512) * (inter512 / 2);
    const q4_dn_sbbytes: usize = @as(usize, h512) * (inter512 / 64) * 4;
    const single_exp_bytes: usize = amf.align64(q4_gu_qbytes) * 2 + amf.align64(q4_gu_sbbytes) * 2 + amf.align64(q4_dn_qbytes) + amf.align64(q4_dn_sbbytes);
    const sh_gu_qbytes: usize = @as(usize, sh_inter512) * (h512 / 2);
    const sh_gu_sbbytes: usize = @as(usize, sh_inter512) * (h512 / 64) * 4;
    const sh_dn_qbytes: usize = @as(usize, h512) * (sh_inter512 / 2);
    const sh_dn_sbbytes: usize = @as(usize, h512) * (sh_inter512 / 64) * 4;
    const sh_total_bytes: usize = amf.align64(sh_gu_qbytes) * 2 + amf.align64(sh_gu_sbbytes) * 2 + amf.align64(sh_dn_qbytes) + amf.align64(sh_dn_sbbytes);

    const ws_spec: moe.WorkspaceSpec = .{
        .max_tokens = 16,
        .num_experts = e_cnt,
        .top_k = cfg.moe512_top_k,
        .hidden_size = h512,
        .intermediate_size = inter512,
        .shared_intermediate_size = sh_inter512,
    };
    const ws_bytes = try moe.MoeWorkspace.requiredBytes(ws_spec);
    const moe_arena_bytes = try page.alignUp(
        @as(usize, e_cnt) * single_exp_bytes +
            sh_total_bytes +
            ws_bytes +
            amf.align64(@as(usize, e_cnt) * @sizeOf(moe.ExpertWeights)) +
            amf.align64(16 * @as(usize, e_cnt) * 4) +
            amf.align64(16 * @as(usize, h512) * 2) * 2 +
            amf.align64(@as(usize, h512) * 2) +
            131072,
    );
    var moe_arena = try arena_mod.WiredArena.init(moe_arena_bytes, wired_budget);
    defer moe_arena.deinit();
    var moe_buf = try metal.Buffer.wrap(device, moe_arena.bytes());
    defer moe_buf.close();
    try compute.makeResident(&.{moe_buf});
    defer compute.removeResident(&.{moe_buf}) catch |err| std.debug.panic("removeResident failed: {}", .{err});

    const moe_ws = try moe.MoeWorkspace.init(&moe_arena, ws_spec);
    const exp_tbl_bytes = try moe_arena.allocAligned(@as(usize, e_cnt) * @sizeOf(moe.ExpertWeights), 64);
    const exp_tbl = std.mem.bytesAsSlice(moe.ExpertWeights, exp_tbl_bytes);
    const weights_region = try moe_arena.allocAligned(@as(usize, e_cnt) * single_exp_bytes + sh_total_bytes, 64);
    // Deterministic fast fill for q4 weights + valid scale/bias
    @memset(weights_region, 0x37);
    const weights_base: metal.BufferBinding = .{ .buffer = moe_buf, .offset = moe_arena.offsetOf(weights_region.ptr) };
    const sb_s: u16 = @bitCast(@as(f16, 0.008));
    const sb_b: u16 = @bitCast(@as(f16, -0.06));
    const writeSb = struct {
        fn call(slice: []u8, s: u16, b: u16) void {
            var idx: usize = 0;
            while (idx + 4 <= slice.len) : (idx += 4) {
                std.mem.writeInt(u16, slice[idx..][0..2], s, .little);
                std.mem.writeInt(u16, slice[idx + 2 ..][0..2], b, .little);
            }
        }
    }.call;

    var cur_off: usize = 0;
    for (0..e_cnt) |e| {
        const gq = cur_off;
        cur_off += amf.align64(q4_gu_qbytes);
        const gsb = cur_off;
        writeSb(weights_region[gsb .. gsb + q4_gu_sbbytes], sb_s, sb_b);
        cur_off += amf.align64(q4_gu_sbbytes);
        const uq = cur_off;
        cur_off += amf.align64(q4_gu_qbytes);
        const usb = cur_off;
        writeSb(weights_region[usb .. usb + q4_gu_sbbytes], sb_s, sb_b);
        cur_off += amf.align64(q4_gu_sbbytes);
        const dq = cur_off;
        cur_off += amf.align64(q4_dn_qbytes);
        const dsb = cur_off;
        writeSb(weights_region[dsb .. dsb + q4_dn_sbbytes], sb_s, sb_b);
        cur_off += amf.align64(q4_dn_sbbytes);
        exp_tbl[e] = .{
            .gate_qweight_offset = @intCast(gq),
            .gate_sb_offset = @intCast(gsb),
            .up_qweight_offset = @intCast(uq),
            .up_sb_offset = @intCast(usb),
            .down_qweight_offset = @intCast(dq),
            .down_sb_offset = @intCast(dsb),
        };
    }
    const sh_gq = cur_off;
    cur_off += amf.align64(sh_gu_qbytes);
    const sh_gsb = cur_off;
    writeSb(weights_region[sh_gsb .. sh_gsb + sh_gu_sbbytes], sb_s, sb_b);
    cur_off += amf.align64(sh_gu_sbbytes);
    const sh_uq = cur_off;
    cur_off += amf.align64(sh_gu_qbytes);
    const sh_usb = cur_off;
    writeSb(weights_region[sh_usb .. sh_usb + sh_gu_sbbytes], sb_s, sb_b);
    cur_off += amf.align64(sh_gu_sbbytes);
    const sh_dq = cur_off;
    cur_off += amf.align64(sh_dn_qbytes);
    const sh_dsb = cur_off;
    writeSb(weights_region[sh_dsb .. sh_dsb + sh_dn_sbbytes], sb_s, sb_b);
    const shared_ew: moe.ExpertWeights = .{
        .gate_qweight_offset = @intCast(sh_gq),
        .gate_sb_offset = @intCast(sh_gsb),
        .up_qweight_offset = @intCast(sh_uq),
        .up_sb_offset = @intCast(sh_usb),
        .down_qweight_offset = @intCast(sh_dq),
        .down_sb_offset = @intCast(sh_dsb),
    };

    const moe_x = try moe_arena.allocAligned(16 * @as(usize, h512) * 2, 64);
    const moe_out = try moe_arena.allocAligned(16 * @as(usize, h512) * 2, 64);
    const moe_sgate = try moe_arena.allocAligned(@as(usize, h512) * 2, 64);
    const moe_logits = try moe_arena.allocAligned(16 * @as(usize, e_cnt) * 4, 64);
    fillDeterministicF16Slice(moe_x, 4001, 0.2);
    fillDeterministicF16Slice(moe_sgate, 4002, 0.1);
    // Realistic Zipf-clustered routing logits for 16 tree nodes (shared hot core + per-node diversity).
    {
        const ls = std.mem.bytesAsSlice(f32, moe_logits);
        var prng = std.Random.DefaultPrng.init(4042);
        const rng = prng.random();
        for (0..16) |node| {
            for (0..e_cnt) |e| {
                // First ~32 experts carry realistic hot-expert bias + per-node variation.
                const hot_bias: f32 = if (e < 24) 3.5 - @as(f32, @floatFromInt(e)) * 0.08 else 0.0;
                ls[node * e_cnt + e] = hot_bias + rng.float(f32) * 2.2 + @as(f32, @floatFromInt((node * 7 + e) % 13)) * 0.05;
            }
        }
    }

    const moe_x_b: metal.BufferBinding = .{ .buffer = moe_buf, .offset = moe_arena.offsetOf(moe_x.ptr) };
    const moe_out_b: metal.BufferBinding = .{ .buffer = moe_buf, .offset = moe_arena.offsetOf(moe_out.ptr) };
    const moe_sg_b: metal.BufferBinding = .{ .buffer = moe_buf, .offset = moe_arena.offsetOf(moe_sgate.ptr) };
    const moe_lg_b: metal.BufferBinding = .{ .buffer = moe_buf, .offset = moe_arena.offsetOf(moe_logits.ptr) };
    const moe_et_b: metal.BufferBinding = .{ .buffer = moe_buf, .offset = moe_arena.offsetOf(exp_tbl_bytes.ptr) };

    const timeMoe512 = struct {
        fn call(
            comp: *metal.Compute,
            pipes: *const moe.MoePipelines,
            ws: *const moe.MoeWorkspace,
            buf: metal.Buffer,
            x_b: metal.BufferBinding,
            out_b: metal.BufferBinding,
            lg_b: metal.BufferBinding,
            wb: metal.BufferBinding,
            et_b: metal.BufferBinding,
            sh: moe.ExpertWeights,
            sg_b: metal.BufferBinding,
            m: u32,
            c: M6Config,
            exp_b: usize,
            sh_b: usize,
        ) !struct { us: f64, gbs: f64, unique: u32 } {
            const args: moe.MoELayerArgs = .{
                .x = x_b,
                .router = .{ .logits = .{ .binding = lg_b, .dtype = .f32 } },
                .weights_base = wb,
                .expert_table = et_b,
                .workspace = ws,
                .workspace_buf = buf,
                .out = out_b,
                .m = m,
                .num_experts = c.moe512_num_experts,
                .top_k = c.moe512_top_k,
                .hidden_size = c.moe512_hidden,
                .intermediate_size = c.moe512_inter,
                .shared_expert = sh,
                .shared_weights_base = wb,
                .shared_expert_dtype = .q4_affine,
                .shared_intermediate_size = c.moe512_shared_inter,
                .shared_gate_weight = sg_b,
                .shared_gate_dtype = .f16,
            };
            // Warmup
            {
                var wf = try comp.beginFrame(c.timeout_ms);
                errdefer wf.abort();
                try pipes.encodeMoELayer(&wf, .q4, args, false);
                try comp.wait(try wf.commit(), c.timeout_ms);
            }
            const unique = ws.schedule_header.num_unique_experts;
            const t0 = try vmstat.nowNs();
            for (0..c.moe512_reps) |_| {
                var frame = try comp.beginFrame(c.timeout_ms);
                errdefer frame.abort();
                try pipes.encodeMoELayer(&frame, .q4, args, false);
                try comp.wait(try frame.commit(), c.timeout_ms);
            }
            const t1 = try vmstat.nowNs();
            const us = @as(f64, @floatFromInt(t1 - t0)) / (@as(f64, @floatFromInt(c.moe512_reps)) * 1000.0);
            const moved: u64 = @as(u64, unique) * exp_b + sh_b + @as(u64, m) * c.moe512_hidden * 4;
            return .{
                .us = us,
                .gbs = @as(f64, @floatFromInt(moved)) / (us * 1000.0),
                .unique = unique,
            };
        }
    }.call;

    const m512_1 = try timeMoe512(&compute, &mp, &moe_ws, moe_buf, moe_x_b, moe_out_b, moe_lg_b, weights_base, moe_et_b, shared_ew, moe_sg_b, 1, cfg, single_exp_bytes, sh_total_bytes);
    const m512_16 = try timeMoe512(&compute, &mp, &moe_ws, moe_buf, moe_x_b, moe_out_b, moe_lg_b, weights_base, moe_et_b, shared_ew, moe_sg_b, 16, cfg, single_exp_bytes, sh_total_bytes);
    const naive_16: f64 = @floatFromInt(@as(u32, 16) * cfg.moe512_top_k);
    const dedup_ratio: f64 = if (m512_16.unique > 0) naive_16 / @as(f64, @floatFromInt(m512_16.unique)) else 1.0;

    return .{
        .gdn_prefill_seq = cfg.gdn_prefill_seq,
        .gdn_prefill_us = gdn_prefill_us,
        .gdn_prefill_tok_per_s = gdn_prefill_tok_per_s,
        .gdn_prefill_gbs = gdn_prefill_gbs,
        .gdn_decode_us = gdn_decode_us,
        .gdn_decode_gbs = gdn_decode_gbs,
        .gdn_stmp_us = gdn_stmp_us,
        .gdn_commit_us = gdn_commit_us,
        .gdn_stmp_isolated = gdn_stmp_isolated,
        .qsa_mrope_us = qsa_mrope_us,
        .qsa_full512_r0_us = qsa_full512_r0_us,
        .qsa_full512_reuse_us = qsa_full512_reuse_us,
        .qsa_swa128_r0_us = qsa_swa128_r0_us,
        .qsa_swa128_reuse_us = qsa_swa128_reuse_us,
        .gr_hidden = cfg.gr_hidden,
        .gr_m1_us = gr_m1.us,
        .gr_m1_gbs = gr_m1.gbs,
        .gr_m16_us = gr_m16.us,
        .gr_m16_gbs = gr_m16.gbs,
        .moe512_num_experts = e_cnt,
        .moe512_top_k = cfg.moe512_top_k,
        .moe512_wired_mib = moe_arena.bytes().len >> 20,
        .moe512_m1_us = m512_1.us,
        .moe512_m1_gbs = m512_1.gbs,
        .moe512_m1_unique = m512_1.unique,
        .moe512_m16_us = m512_16.us,
        .moe512_m16_gbs = m512_16.gbs,
        .moe512_m16_unique = m512_16.unique,
        .moe512_dedup_ratio = dedup_ratio,
    };
}

fn fillDeterministicF16Slice(dst: []u8, seed: u64, amp: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const count = dst.len / 2;
    for (0..count) |i| {
        const v: f32 = (r.float(f32) * 2.0 - 1.0) * amp;
        const bits: u16 = @bitCast(@as(f16, @floatCast(v)));
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], bits, .little);
    }
}

fn fillConstantF16Slice(dst: []u8, val: f32) void {
    const bits: u16 = @bitCast(@as(f16, @floatCast(val)));
    const count = dst.len / 2;
    for (0..count) |i| {
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], bits, .little);
    }
}

fn runM6PleBench(allocator: std.mem.Allocator, cfg: M6Config) !M6PleReport {
    const tmp_dir = try makeM6TempDir(allocator, "ple");
    defer {
        removeDirRecursiveBestEffort(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // Build 4-shard PLE `.amf` files via graph.buildSynthQwen4Bundle (using minimal experts for speed).
    const total_rows: u64 = @as(u64, cfg.ple_num_shards) * cfg.ple_rows_per_shard;
    var bundle = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = cfg.ple_embed_dim,
        .vocab_size = 128,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .gdn_kh = 2,
        .gdn_vh = 2,
        .gdn_kd = 32,
        .gdn_vd = 32,
        .moe_inter = 64,
        .shared_inter = 64,
        .num_experts = 4,
        .top_k = 2,
        .ple_num_shards = cfg.ple_num_shards,
        .ple_rows = total_rows,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(allocator);

    var store = try ple.PleStore.open(allocator, bundle.ple_paths, .{
        .cache = .{ .cache_pages = cfg.ple_cache_pages },
    });
    defer store.deinit(allocator);

    var scratch = try ple.LoopPleScratch.init(allocator, 4, 1, cfg.ple_embed_dim, null);
    defer scratch.deinit(allocator);

    const acc_buf = try allocator.alloc(f32, cfg.ple_embed_dim);
    defer allocator.free(acc_buf);

    // 1. Cold F_NOCACHE misses (clearCache before each distinct query to guarantee true SSD pread).
    const cold_samples = try allocator.alloc(f64, cfg.ple_cold_queries);
    defer allocator.free(cold_samples);
    for (0..cfg.ple_cold_queries) |q| {
        try store.clearCache();
        @memset(acc_buf, 0.0);
        const toks = [_]u32{ @intCast(q * 31 + 3), @intCast(q * 17 + 11) };
        const loc = try store.mapNgram(0, &toks, 2);
        const rows = [_]u64{loc.global_row};
        const t0 = try vmstat.nowNs();
        try store.lookupAndAccumulate(0, &rows, 1.0, acc_buf);
        const t1 = try vmstat.nowNs();
        cold_samples[q] = @as(f64, @floatFromInt(t1 - t0)) / 1000.0;
    }

    // 2. Wired LRU cache hits (same row repeated).
    const hit_samples = try allocator.alloc(f64, cfg.ple_hit_queries);
    defer allocator.free(hit_samples);
    const hot_toks = [_]u32{ 7, 19 };
    const hot_loc = try store.mapNgram(0, &hot_toks, 2);
    const hot_rows = [_]u64{hot_loc.global_row};
    @memset(acc_buf, 0.0);
    try store.lookupAndAccumulate(0, &hot_rows, 1.0, acc_buf); // warm into LRU
    for (0..cfg.ple_hit_queries) |q| {
        @memset(acc_buf, 0.0);
        const t0 = try vmstat.nowNs();
        try store.lookupAndAccumulate(0, &hot_rows, 1.0, acc_buf);
        const t1 = try vmstat.nowNs();
        hit_samples[q] = @as(f64, @floatFromInt(t1 - t0)) / 1000.0;
    }

    // 3. ADR-0019 Loop Isolation #2: `lookupForLoopStep` across R=3 (`r = 0, 1, 2`).
    try store.clearCache();
    store.resetStats();
    var r0_nvme: u64 = 0;
    var r_ge1_nvme: u64 = 0;
    var r_ge1_reuses: u64 = 0;
    for (0..cfg.ple_loop_steps) |step| {
        scratch.resetStep();
        const toks = [_]u32{ @intCast(step * 23 + 5), @intCast(step * 41 + 9) };
        const loc = try store.mapNgram(0, &toks, 2);
        const rows = [_]u64{loc.global_row};
        const before_r0 = store.stats().nvme_reads;
        @memset(acc_buf, 0.0);
        try store.lookupForLoopStep(0, &rows, 1.0, 0, &scratch, acc_buf);
        r0_nvme += store.stats().nvme_reads - before_r0;
        for ([_]u32{ 1, 2 }) |r| {
            const before_r = store.stats().nvme_reads;
            @memset(acc_buf, 0.0);
            try store.lookupForLoopStep(0, &rows, 1.0, r, &scratch, acc_buf);
            r_ge1_nvme += store.stats().nvme_reads - before_r;
            r_ge1_reuses += 1;
        }
    }

    return .{
        .num_shards = cfg.ple_num_shards,
        .total_rows = total_rows,
        .embed_dim = cfg.ple_embed_dim,
        .wired_kib = (store.totalWiredBytes() + scratch.totalWiredBytes()) >> 10,
        .cold_p50_us = percentileF64(cold_samples, 0.50),
        .cold_p99_us = percentileF64(cold_samples, 0.99),
        .hit_p50_us = percentileF64(hit_samples, 0.50),
        .r0_nvme_reads = r0_nvme,
        .r_ge1_nvme_reads = r_ge1_nvme,
        .r_ge1_scratch_reuses = r_ge1_reuses,
    };
}

fn runM6ScaleQwen4Bench(allocator: std.mem.Allocator, cfg: M6Config) !M6ScaleQwen4Report {
    const tmp_dir = try makeM6TempDir(allocator, "qwen4_512e");
    defer {
        removeDirRecursiveBestEffort(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = cfg.qwen4_hidden,
        .vocab_size = cfg.qwen4_vocab,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .gdn_kh = 2,
        .gdn_vh = 2,
        .gdn_kd = 32,
        .gdn_vd = 32,
        .moe_inter = cfg.qwen4_moe_inter,
        .shared_inter = cfg.qwen4_shared_inter,
        .num_experts = cfg.qwen4_num_experts,
        .top_k = cfg.qwen4_top_k,
        .cold_experts_per_layer = cfg.qwen4_cold_per_layer,
        .max_loops = 1,
        .ple_num_shards = cfg.qwen4_ple_shards,
        .ple_rows = cfg.qwen4_ple_rows,
        .use_q4_experts = true,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(allocator);

    const mtp_cfg: draft_mod.DraftConfig = .{
        .format = .mtp,
        .vocab_size = cfg.qwen4_vocab,
        .draft_vocab_size = cfg.qwen4_vocab,
        .hidden_size = cfg.qwen4_hidden,
        .target_hidden_size = cfg.qwen4_hidden,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = cfg.qwen4_hidden * 2,
        .rope_theta = 10_000.0,
        .share_embed_tokens = true,
        .share_lm_head = true,
    };
    const mtp_img = try draft_mod.buildSyntheticDraftAmfImage(allocator, mtp_cfg, 91827);
    defer allocator.free(mtp_img);

    const prompt = [_]u32{ 5, 19, 43, 87 };
    const gen_n: usize = cfg.qwen4_gen_tokens;
    const expected = try allocator.alloc(u32, gen_n);
    defer allocator.free(expected);
    const got = try allocator.alloc(u32, gen_n);
    defer allocator.free(got);

    // 1. Serial baseline on GraphModel (with 4-shard PLE + 32 cold experts/layer)
    var ref_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .ple_paths = bundle.ple_paths,
        .cold_slot_count = 32,
        .timeout_ms = cfg.timeout_ms,
    });
    defer ref_model.deinit(allocator);

    expected[0] = try ref_model.prefillChunk(&prompt, 0, true);
    var pos: u32 = prompt.len;
    const ser_t0 = try vmstat.nowNs();
    for (1..gen_n) |i| {
        expected[i] = try ref_model.stepDecode(expected[i - 1], pos);
        pos += 1;
    }
    const ser_t1 = try vmstat.nowNs();
    const serial_tok_per_s: f64 = if (gen_n > 1 and ser_t1 > ser_t0)
        @as(f64, @floatFromInt(gen_n - 1)) * 1_000_000_000.0 / @as(f64, @floatFromInt(ser_t1 - ser_t0))
    else
        0.0;

    // 2. SpecEngine with MTP DraftHead (Placement.auto -> cpu_sme2 / gpu calibrated)
    var spec_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .enable_feature_taps = true,
        .ple_paths = bundle.ple_paths,
        .cold_slot_count = 32,
        .timeout_ms = cfg.timeout_ms,
    });
    defer spec_model.deinit(allocator);

    var dh = try draft_mod.DraftHead.loadFromBytesForGraph(allocator, &spec_model, mtp_img, mtp_cfg, .{
        .placement = .auto,
        .max_seq_len = 256,
        .max_tree_slots = 16,
    });
    defer dh.deinitForGraph(allocator, &spec_model);

    var eng = try engine_mod.SpecEngine.initWithGraph(allocator, &spec_model, &dh, .{
        .mode = .mtp,
        .placement = .auto,
        .max_tree_nodes = 8,
        .max_draft_depth = 3,
        .branch_width = 2,
        .top_k_per_node = 2,
        .enable_pruning = false,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    got[0] = try eng.prefill(&prompt, null);
    var p: usize = 1;
    var rbuf: [engine_mod.MAX_TREE_NODES]u32 = undefined;
    const spec_t0 = try vmstat.nowNs();
    while (p < gen_n) {
        const cap = @min(gen_n - p, rbuf.len);
        const rs = try eng.stepRound(null, rbuf[0..cap]);
        @memcpy(got[p .. p + rs.emitted_count], rbuf[0..rs.emitted_count]);
        p += rs.emitted_count;
    }
    const spec_t1 = try vmstat.nowNs();
    const mtp_tok_per_s: f64 = if (gen_n > 1 and spec_t1 > spec_t0)
        @as(f64, @floatFromInt(gen_n - 1)) * 1_000_000_000.0 / @as(f64, @floatFromInt(spec_t1 - spec_t0))
    else
        0.0;

    const cs = spec_model.coldExpertStats();
    const ps = spec_model.pleStats();
    const iso = spec_model.loopIsolationStats();

    return .{
        .num_experts = cfg.qwen4_num_experts,
        .top_k = cfg.qwen4_top_k,
        .cold_per_layer = cfg.qwen4_cold_per_layer,
        .ple_shards = cfg.qwen4_ple_shards,
        .wired_mib = eng.totalWiredBytes() >> 20,
        .gen_tokens = cfg.qwen4_gen_tokens,
        .serial_tok_per_s = serial_tok_per_s,
        .mtp_tok_per_s = mtp_tok_per_s,
        .mtp_tau = eng.stats.meanAcceptanceLength(),
        .mtp_placement = dh.effective_placement,
        .bit_exact_mtp = std.mem.eql(u32, expected, got),
        .cold_hits = if (cs) |c| c.cache_telemetry.cache_hits + c.cache_telemetry.prefetch_hits else 0,
        .cold_misses = if (cs) |c| c.cache_telemetry.sync_misses else 0,
        .ple_nvme_reads = if (ps) |s| s.nvme_reads else 0,
        .ple_r_ge1_nvme_reads = iso.ple_r_ge1_nvme_reads,
    };
}

fn runM6SelfSpecBench(allocator: std.mem.Allocator, cfg: M6Config) !M6SelfSpecReport {
    const start_l: u32 = 1;
    const end_l: u32 = cfg.loop_num_layers - 1;
    const core_layers: u32 = end_l - start_l;
    var bundle = try graph.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = cfg.loop_hidden,
        .vocab_size = cfg.loop_vocab,
        .num_layers = cfg.loop_num_layers,
        .num_attention_heads = cfg.loop_num_heads,
        .num_key_value_heads = cfg.loop_num_kv_heads,
        .head_dim = cfg.loop_head_dim,
        .intermediate_size = cfg.loop_inter,
        .start_layer = start_l,
        .end_layer = end_l,
        .mode = .native_recurrent,
        .max_loops = 4,
        .use_q4 = cfg.loop_use_q4,
    });
    defer bundle.deinit(allocator);

    var model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .max_loops_override = 4,
        .timeout_ms = cfg.timeout_ms,
    });
    defer model.deinit(allocator);

    // Estimate Core weight bytes directly from layer shapes.
    const h64: f64 = @floatFromInt(cfg.loop_hidden);
    const i64_f: f64 = @floatFromInt(cfg.loop_inter);
    const qd64: f64 = @floatFromInt(cfg.loop_num_heads * cfg.loop_head_dim);
    const kvd64: f64 = @floatFromInt(cfg.loop_num_kv_heads * cfg.loop_head_dim);
    const bpe: f64 = if (cfg.loop_use_q4) 0.5625 else 2.0;
    const per_layer_bytes = (qd64 * h64 + 2.0 * kvd64 * h64 + h64 * qd64 + 3.0 * i64_f * h64) * bpe;
    const core_weight_mib = (per_layer_bytes * @as(f64, @floatFromInt(core_layers))) / (1024.0 * 1024.0);
    const total_wired_mib = model.totalWiredBytes() >> 20;

    const prompt = [_]u32{ 3, 17, 41, 63 };
    const spec_n: usize = cfg.loop_spec_tokens;
    const expected = try allocator.alloc(u32, spec_n);
    defer allocator.free(expected);
    const got8 = try allocator.alloc(u32, spec_n);
    defer allocator.free(got8);
    const got16 = try allocator.alloc(u32, spec_n);
    defer allocator.free(got16);

    var rows: [4]M6SelfSpecRow = undefined;
    var r1_serial_ms: f64 = 0.0;

    const tree_toks = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88, 12, 23, 34, 45, 56, 67, 78, 89 };
    var tree_pos: [16]u32 = undefined;
    var tree_masks: [16]u64 = undefined;
    for (0..16) |i| {
        tree_pos[i] = 16 + @as(u32, @intCast(i));
        tree_masks[i] = (@as(u64, 1) << @intCast(i + 1)) - 1;
    }

    for ([_]u32{ 1, 2, 3, 4 }, 0..) |R, ri| {
        model.effective_max_loops = R;
        model.resetKvCache();
        _ = try model.prefillChunk(&prompt, 0, true);
        // Warmup
        var cur: u32 = 17;
        for (0..2) |w| cur = try model.stepDecode(cur, @intCast(prompt.len + w));

        // 1. Serial M=1 decode latency
        const st0 = try vmstat.nowNs();
        for (0..cfg.loop_serial_steps) |s| {
            cur = try model.stepDecode(cur, @intCast(prompt.len + 2 + s));
        }
        const st1 = try vmstat.nowNs();
        const serial_ms = @as(f64, @floatFromInt(st1 - st0)) / (@as(f64, @floatFromInt(cfg.loop_serial_steps)) * 1_000_000.0);
        const serial_tps = if (serial_ms > 0.0) 1000.0 / serial_ms else 0.0;
        if (R == 1) r1_serial_ms = serial_ms;

        // 2. Batched verifyTree latency across M in {4, 8, 12, 16} (fixed base_pos = 16)
        model.resetKvCache();
        var pre16: [16]u32 = undefined;
        for (0..16) |i| pre16[i] = @intCast((i * 7 + 1) % cfg.loop_vocab);
        _ = try model.prefillChunk(&pre16, 0, false);

        var v_ms: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 };
        const ms_list = [_]u32{ 4, 8, 12, 16 };
        var breakeven_m: u32 = 0;
        for (ms_list, 0..) |m_val, mi| {
            _ = try model.verifyTree(tree_toks[0..m_val], tree_pos[0..m_val], tree_masks[0..m_val], 16);
            const vt0 = try vmstat.nowNs();
            for (0..cfg.loop_batch_reps) |_| {
                _ = try model.verifyTree(tree_toks[0..m_val], tree_pos[0..m_val], tree_masks[0..m_val], 16);
            }
            const vt1 = try vmstat.nowNs();
            v_ms[mi] = @as(f64, @floatFromInt(vt1 - vt0)) / (@as(f64, @floatFromInt(cfg.loop_batch_reps)) * 1_000_000.0);
            if (breakeven_m == 0 and r1_serial_ms > 0.0 and (v_ms[mi] / @as(f64, @floatFromInt(m_val))) <= r1_serial_ms) {
                breakeven_m = m_val;
            }
        }
        if (R == 1) breakeven_m = 1;

        // 3. End-to-end lossless SelfSpecRecurrent (T=0) at M=8 and M=16 vs serial stepDecode
        model.resetKvCache();
        expected[0] = try model.prefillChunk(&prompt, 0, true);
        for (1..spec_n) |i| {
            expected[i] = try model.stepDecode(expected[i - 1], @intCast(prompt.len + i - 1));
        }

        const runSpecM = struct {
            fn call(
                alloc: std.mem.Allocator,
                gm: *graph.GraphModel,
                pr: []const u32,
                out_toks: []u32,
                m_cap: u16,
            ) !struct { tps: f64, tau: f64 } {
                gm.resetKvCache();
                var eng = try engine_mod.SpecEngine.initWithGraph(alloc, gm, null, .{
                    .mode = .self_recurrent,
                    .max_tree_nodes = m_cap,
                    .max_draft_depth = if (m_cap >= 16) 5 else 4,
                    .branch_width = 2,
                    .top_k_per_node = 2,
                    .enable_pruning = false,
                    .temperature = 0.0,
                });
                defer eng.deinit(alloc);
                out_toks[0] = try eng.prefill(pr, null);
                var p: usize = 1;
                var rb: [engine_mod.MAX_TREE_NODES]u32 = undefined;
                const t0 = try vmstat.nowNs();
                while (p < out_toks.len) {
                    const cap = @min(out_toks.len - p, rb.len);
                    const rs = try eng.stepRound(null, rb[0..cap]);
                    @memcpy(out_toks[p .. p + rs.emitted_count], rb[0..rs.emitted_count]);
                    p += rs.emitted_count;
                }
                const t1 = try vmstat.nowNs();
                const tps: f64 = if (out_toks.len > 1 and t1 > t0)
                    @as(f64, @floatFromInt(out_toks.len - 1)) * 1_000_000_000.0 / @as(f64, @floatFromInt(t1 - t0))
                else
                    0.0;
                return .{ .tps = tps, .tau = eng.stats.meanAcceptanceLength() };
            }
        }.call;

        const sp8 = try runSpecM(allocator, &model, &prompt, got8, 8);
        const sp16 = try runSpecM(allocator, &model, &prompt, got16, 16);
        const exact = std.mem.eql(u32, expected, got8) and std.mem.eql(u32, expected, got16);

        rows[ri] = .{
            .loops = R,
            .serial_ms_per_tok = serial_ms,
            .serial_tok_per_s = serial_tps,
            .ratio_vs_r1 = if (r1_serial_ms > 0.0) r1_serial_ms / serial_ms else 1.0,
            .verify_m4_ms = v_ms[0],
            .verify_m8_ms = v_ms[1],
            .verify_m12_ms = v_ms[2],
            .verify_m16_ms = v_ms[3],
            .breakeven_m = breakeven_m,
            .spec_m8_tok_per_s = sp8.tps,
            .spec_m8_tau = sp8.tau,
            .spec_m16_tok_per_s = sp16.tps,
            .spec_m16_tau = sp16.tau,
            .bit_exact = exact,
        };
    }

    return .{
        .core_layers = core_layers,
        .core_weight_mib = core_weight_mib,
        .total_wired_mib = total_wired_mib,
        .rows = rows,
    };
}

fn runM6D13SmeDraftBench(allocator: std.mem.Allocator, cfg: M6Config) ![12]M6SmeDraftRow {
    var device = try metal.Device.open();
    defer device.close();
    const facts = try sysinfo.Facts.read();
    const dev_info = try device.info();
    const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});
    var library = try metal.Library.openEmbedded(device);
    defer library.close();
    var compute = try metal.Compute.init(device);
    defer compute.close();
    var dp = try dequant.DequantPipelines.init(device, library);
    defer dp.close();
    var dispatcher = try sme.SmeDispatcher.init(allocator, .{});
    defer dispatcher.deinit();

    const ShapeSpec = struct {
        label: []const u8,
        is_q4: bool,
        n: u32,
        k: u32,
    };
    const sd = @max(@as(u32, 1), cfg.d13_scale_down);
    const shapes = [4]ShapeSpec{
        .{ .label = "eagle3_fc_q4_2048x6144", .is_q4 = true, .n = @max(@as(u32, 64), 2048 / sd), .k = @max(@as(u32, 64), 6144 / sd) },
        .{ .label = "eagle3_fc_f16_1024x3072", .is_q4 = false, .n = @max(@as(u32, 64), 1024 / sd), .k = @max(@as(u32, 64), 3072 / sd) },
        .{ .label = "mtp_eh_proj_q4_2048x4096", .is_q4 = true, .n = @max(@as(u32, 64), 2048 / sd), .k = @max(@as(u32, 64), 4096 / sd) },
        .{ .label = "mtp_eh_proj_f16_1024x2048", .is_q4 = false, .n = @max(@as(u32, 64), 1024 / sd), .k = @max(@as(u32, 64), 2048 / sd) },
    };
    const ms = [3]u32{ 1, 4, 8 };

    var rows: [12]M6SmeDraftRow = undefined;
    var row_idx: usize = 0;

    for (shapes) |sh| {
        const n: usize = sh.n;
        const k: usize = sh.k;
        const pdt: sme.PanelDType = if (sh.is_q4) .q4_affine else .f16;
        const sme_packed_bytes = try sme.packedBlobBytes(pdt, n, k);
        const sme_w = try allocator.alignedAlloc(u8, .@"64", sme_packed_bytes);
        defer allocator.free(sme_w);

        const gpu_w_bytes: usize = if (sh.is_q4) n * (k / 2) else n * k * 2;
        const gpu_sb_bytes: usize = if (sh.is_q4) n * (k / 64) * 4 else 64;
        const arena_bytes = try page.alignUp(
            amf.align64(gpu_w_bytes) +
                amf.align64(gpu_sb_bytes) +
                amf.align64(8 * k * 2) +
                amf.align64(8 * n * 2) +
                65536,
        );
        var arena = try arena_mod.WiredArena.init(arena_bytes, wired_budget);
        defer arena.deinit();
        var buf = try metal.Buffer.wrap(device, arena.bytes());
        defer buf.close();
        try compute.makeResident(&.{buf});
        defer compute.removeResident(&.{buf}) catch |err| std.debug.panic("removeResident failed: {}", .{err});

        const gw = try arena.allocAligned(gpu_w_bytes, 64);
        const gsb = try arena.allocAligned(gpu_sb_bytes, 64);
        const gx = try arena.allocAligned(8 * k * 2, 64);
        const gy = try arena.allocAligned(8 * n * 2, 64);
        fillDeterministicF16Slice(gx, 6001 + row_idx, 0.2);

        if (sh.is_q4) {
            @memset(gw, 0x45);
            const sb_aligned: []align(@alignOf(quant.ScaleBias)) u8 = @alignCast(gsb[0 .. n * (k / 64) * 4]);
            const sb_slice = std.mem.bytesAsSlice(quant.ScaleBias, sb_aligned);
            for (sb_slice) |*sb| sb.* = .{ .scale = 0.01, .bias = -0.07 };
            try sme.packMlxQuantPanel64(.q4, gw, sb_slice, n, k, sme_w);
        } else {
            fillDeterministicF16Slice(gw, 6100 + row_idx, 0.1);
            const gw_aligned: []align(2) u8 = @alignCast(gw);
            const row_major = std.mem.bytesAsSlice(u16, gw_aligned);
            try sme.packDensePanel64(.f16, row_major, n, k, sme_w);
        }

        const w_lin: sme.SmeLinearWeight = .{
            .dtype = pdt,
            .param_kind = .affine_scale_bias,
            .cache_hint = .temporal,
            .n = n,
            .k = k,
            .w_packed = sme_w,
        };
        var proj = try sme.SmeDraftProjection.init(w_lin, .{
            .max_m = 8,
        });
        defer proj.deinit();

        const out_sme = try allocator.alloc(u8, 8 * n * 2);
        defer allocator.free(out_sme);

        const GpuCtx = struct {
            comp: *metal.Compute,
            pipes: *const dequant.DequantPipelines,
            is_q4: bool,
            w_b: metal.BufferBinding,
            sb_b: metal.BufferBinding,
            x_b: metal.BufferBinding,
            y_b: metal.BufferBinding,
            n: u32,
            k: u32,
            m: u32,
            timeout_ms: u64,
        };
        const gpuStep = struct {
            fn call(raw: *anyopaque) anyerror!void {
                const c: *const GpuCtx = @ptrCast(@alignCast(raw));
                var frame = try c.comp.beginFrame(c.timeout_ms);
                errdefer frame.abort();
                if (c.is_q4) {
                    if (c.m == 1) {
                        try c.pipes.encodeGemv(&frame, .q4, .{
                            .x = c.x_b,
                            .qweight = c.w_b,
                            .scale_bias = c.sb_b,
                            .y = c.y_b,
                            .n = c.n,
                            .k = c.k,
                        }, false);
                    } else {
                        try c.pipes.encodeGemm(&frame, .q4, .{
                            .x = c.x_b,
                            .qweight = c.w_b,
                            .scale_bias = c.sb_b,
                            .y = c.y_b,
                            .m = c.m,
                            .n = c.n,
                            .k = c.k,
                        }, false);
                    }
                } else {
                    if (c.m == 1) {
                        try c.pipes.encodeDenseGemv(&frame, .f16, .{
                            .x = c.x_b,
                            .weight = c.w_b,
                            .y = c.y_b,
                            .n = c.n,
                            .k = c.k,
                        }, false);
                    } else {
                        try c.pipes.encodeDenseGemm(&frame, .f16, .{
                            .x = c.x_b,
                            .weight = c.w_b,
                            .y = c.y_b,
                            .m = c.m,
                            .n = c.n,
                            .k = c.k,
                        }, false);
                    }
                }
                try c.comp.wait(try frame.commit(), c.timeout_ms);
            }
        }.call;

        for (ms) |m_val| {
            var gctx: GpuCtx = .{
                .comp = &compute,
                .pipes = &dp,
                .is_q4 = sh.is_q4,
                .w_b = .{ .buffer = buf, .offset = arena.offsetOf(gw.ptr) },
                .sb_b = .{ .buffer = buf, .offset = arena.offsetOf(gsb.ptr) },
                .x_b = .{ .buffer = buf, .offset = arena.offsetOf(gx.ptr) },
                .y_b = .{ .buffer = buf, .offset = arena.offsetOf(gy.ptr) },
                .n = sh.n,
                .k = sh.k,
                .m = m_val,
                .timeout_ms = cfg.timeout_ms,
            };
            const cal = try sme.calibrateSmeVsGpuFn(
                &dispatcher,
                &proj,
                m_val,
                out_sme[0 .. @as(usize, m_val) * n * 2],
                &gctx,
                &gpuStep,
                .{ .warmups = cfg.d13_warmups, .iters = cfg.d13_iters, .out_dtype = .f16 },
            );
            rows[row_idx] = .{
                .label = sh.label,
                .dtype_label = if (sh.is_q4) "q4" else "f16",
                .n = sh.n,
                .k = sh.k,
                .m = m_val,
                .weight_bytes = cal.weight_bytes,
                .fits_l2 = cal.fits_l2,
                .sme2_us = cal.sme_us,
                .gpu_us = cal.gpu_us,
                .prefer_sme2 = cal.prefer_sme2,
            };
            row_idx += 1;
        }
    }
    return rows;
}

pub fn runM6WithConfig(allocator: std.mem.Allocator, config: M6Config) !M6Report {
    const vm_before = try vmstat.Snapshot.capture();
    const ops = try runM6OpsBench(allocator, config);
    const ple_res = try runM6PleBench(allocator, config);
    const qwen4_res = try runM6ScaleQwen4Bench(allocator, config);
    const self_spec_res = try runM6SelfSpecBench(allocator, config);
    const d13_rows = try runM6D13SmeDraftBench(allocator, config);
    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, config.swap_policy);

    return .{
        .ops = ops,
        .ple = ple_res,
        .scale_qwen4 = qwen4_res,
        .self_spec = self_spec_res,
        .d13_rows = d13_rows,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM6(allocator: std.mem.Allocator) !M6Report {
    return runM6WithConfig(allocator, .{});
}

// ===========================================================================
// M6.5 Comprehensive Benchmark Suite (`G14`, `R5`, `R8`, `C14`)
// ===========================================================================

pub const M65Config = struct {
    // Section 1: G14 Hardware VideoToolbox -> Zero-Copy IOSurface -> Metal 4 Vision + 3D MRoPE
    vision_width: u32 = 448,
    vision_height: u32 = 448,
    vision_patch_size: u32 = 14,
    vision_spatial_merge: u32 = 2,
    vision_hidden: u32 = 1024,
    vision_frames: u32 = 8,
    vision_reps: u32 = 16,

    // Section 2: R5 32,768-tok Retired group-64 q8 KV Tier (Qwen3-30B-A3B geometry)
    r5_q_heads: u32 = 32,
    r5_kv_heads: u32 = 4,
    r5_head_dim: u32 = 128,
    r5_chunk_tokens: u32 = 512,
    r5_total_chunks: u32 = 64,
    r5_active_chunks: u32 = 4,
    r5_tree_nodes: u32 = 16,
    r5_reps: u32 = 16,

    // Section 3: R8 PrefixCache (1,024-tok & 1,200-tok) + GPU CoW Tail + GDN Snapshot Clone
    r8_layers: u32 = 4,
    r8_hidden: u32 = 512,
    r8_q_heads: u32 = 8,
    r8_kv_heads: u32 = 4,
    r8_head_dim: u32 = 64,
    r8_inter: u32 = 1024,
    r8_vocab: u32 = 256,
    r8_chunk_tokens: u32 = 512,
    r8_prefix_exact_tokens: u32 = 1024,
    r8_prefix_partial_tokens: u32 = 1200,
    r8_suffix_tokens: u32 = 16,
    r8_max_slots: u32 = 8,
    r8_gdn_layers: u32 = 36,
    r8_gdn_k_heads: u32 = 16,
    r8_gdn_v_heads: u32 = 32,
    r8_gdn_head_k: u32 = 128,
    r8_gdn_head_v: u32 = 128,
    r8_gdn_reps: u32 = 16,

    // Section 4: C14 Continuous Batching (B = 1, 2, 4, 8) + DomainNgramRegistry
    c14_moe_layers: u32 = 4,
    c14_moe_hidden: u32 = 512,
    c14_moe_q_heads: u32 = 8,
    c14_moe_kv_heads: u32 = 4,
    c14_moe_head_dim: u32 = 64,
    c14_moe_num_experts: u32 = 16,
    c14_moe_top_k: u32 = 4,
    c14_moe_inter: u32 = 256,
    c14_moe_vocab: u32 = 256,
    c14_hybrid_hidden: u32 = 256,
    c14_hybrid_q_heads: u32 = 4,
    c14_hybrid_kv_heads: u32 = 2,
    c14_hybrid_head_dim: u32 = 64,
    c14_hybrid_gdn_kh: u32 = 4,
    c14_hybrid_gdn_vh: u32 = 8,
    c14_hybrid_gdn_kd: u32 = 64,
    c14_hybrid_gdn_vd: u32 = 64,
    c14_hybrid_moe_inter: u32 = 256,
    c14_hybrid_num_experts: u32 = 8,
    c14_hybrid_top_k: u32 = 2,
    c14_hybrid_vocab: u32 = 256,
    c14_prefill_tokens: u32 = 32,
    c14_decode_steps: u32 = 16,
    c14_ngram_queries: u32 = 32,
    use_synthetic_ngram_packs: bool = false,
    models_dir: ?[]const u8 = null,

    timeout_ms: u32 = 30_000,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M65VisionRow = struct {
    label: []const u8,
    width: u32,
    height: u32,
    vision_tokens: u32,
    hw_decoder: bool,
    all_zero_copy: bool,
    all_page_aligned: bool,
    vt_decode_us: f64,
    gpu_vision_us: f64,
    total_us: f64,
    fps: f64,
    gpu_gbs: f64,
    steady_malloc_blocks: i64,
};

pub const M65R5Report = struct {
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    chunk_tokens: u32,
    total_chunks: u32,
    active_chunks: u32,
    retired_chunks: u32,
    seq_len: u32,
    tree_nodes: u32,
    pure_fp16_bytes_per_layer: u64,
    tiered_q8_bytes_per_layer: u64,
    active_iosurface_bytes_per_layer: u64,
    retired_q8_bytes_per_layer: u64,
    wired_bytes_saved_per_layer: u64,
    wired_reduction_pct: f64,
    retire_chunk_us: f64,
    retire_total_us: f64,
    fp16_decode_us: f64,
    fp16_decode_gbs: f64,
    tiered_decode_us: f64,
    tiered_decode_gbs: f64,
    fp16_tree_us: f64,
    fp16_tree_gbs: f64,
    tiered_tree_us: f64,
    tiered_tree_gbs: f64,
    decode_max_abs_err: f32,
    tree_max_abs_err: f32,
};

pub const M65R8Report = struct {
    exact_prefix_tokens: u32,
    partial_prefix_tokens: u32,
    suffix_tokens: u32,
    chunk_tokens: u32,
    uncached_exact_ms: f64,
    cached_exact_ms: f64,
    speedup_exact: f64,
    matched_exact_tokens: u32,
    exact_cow_copies: u64,
    uncached_partial_ms: f64,
    cached_partial_ms: f64,
    speedup_partial: f64,
    matched_partial_tokens: u32,
    partial_cow_copies: u64,
    partial_bit_exact: bool,
    cow_tail_tokens: u32,
    cow_tail_us: f64,
    slots_shared_4_saved_mib: f64,
    slots_shared_8_saved_mib: f64,
    qwen30b_48l_8slot_saved_mib: f64,
    gdn_layers: u32,
    gdn_snapshot_bytes: u64,
    gdn_clone_us: f64,
    gdn_clone_gbs: f64,
    gdn_clone_bit_exact: bool,
};

pub const M65BatchScalingRow = struct {
    batch_size: u32,
    step_ms: f64,
    per_slot_tok_s: f64,
    agg_tok_s: f64,
    scaling_vs_b1: f64,
    steady_malloc_blocks: i64,
};

pub const M65NgramReport = struct {
    real_packs: bool,
    pack_count: usize,
    total_entries: u64,
    wired_bytes: u64,
    cold_p50_us: f64,
    cold_p99_us: f64,
    cache_hit_us: f64,
    select_default_ns: f64,
    swap_pack_us: f64,
    hits_repo: u64,
    hits_docs: u64,
    steady_malloc_blocks: i64,
};

pub const M65Report = struct {
    vision_rows: [4]M65VisionRow,
    r5: M65R5Report,
    r8: M65R8Report,
    c14_moe_rows: [4]M65BatchScalingRow,
    c14_hybrid_rows: [4]M65BatchScalingRow,
    ngram: M65NgramReport,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn write(self: *const M65Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.writeAll("=== M6.5 G14 Zero-Copy Hardware VideoToolbox + Metal 4 Vision Ingress ===\n");
        try out.writeAll("path             res      tokens  hw_vt  zero_copy  page16k  vt_us     gpu_us    total_us  fps      gpu_gbs  malloc_blk\n");
        for (self.vision_rows) |row| {
            try out.print(
                "{s:<16} {d}x{d:<4} {d:<7} {s:<6} {s:<10} {s:<8} {d:<9.1} {d:<9.1} {d:<9.1} {d:<8.1} {d:<8.2} {d}\n",
                .{
                    row.label,
                    row.width,
                    row.height,
                    row.vision_tokens,
                    if (row.hw_decoder) "yes" else "no",
                    if (row.all_zero_copy) "yes" else "no",
                    if (row.all_page_aligned) "yes" else "no",
                    row.vt_decode_us,
                    row.gpu_vision_us,
                    row.total_us,
                    row.fps,
                    row.gpu_gbs,
                    row.steady_malloc_blocks,
                },
            );
        }

        try out.print(
            \\
            \\=== M6.5 R5 32K Retired Group-64 q8 KV Tier (1 Layer) ===
            \\r5.geometry                      q={d} kv={d} d={d} chunk={d} seq_len={d} ({d} retired q8 + {d} active fp16)
            \\r5.pure_fp16_mib_per_layer       {d:.2} ({d} bytes)
            \\r5.tiered_q8_mib_per_layer       {d:.2} (active={d:.2} MiB, retired_q8={d:.2} MiB, {d} bytes)
            \\r5.wired_saved_per_layer         {d:.2} MiB (-{d:.2}%)
            \\r5.retire_per_chunk_us           {d:.2} (total {d} chunks: {d:.1} us)
            \\r5.decode_fp16_vs_tiered_us      fp16={d:.2} us ({d:.2} GB/s) vs tiered_q8={d:.2} us ({d:.2} GB/s)
            \\r5.tree_m{d}_fp16_vs_tiered_us    fp16={d:.2} us ({d:.2} GB/s) vs tiered_q8={d:.2} us ({d:.2} GB/s)
            \\r5.max_abs_err                   decode={d:.6} tree={d:.6}
            \\
        , .{
            self.r5.q_heads,
            self.r5.kv_heads,
            self.r5.head_dim,
            self.r5.chunk_tokens,
            self.r5.seq_len,
            self.r5.retired_chunks,
            self.r5.active_chunks,
            @as(f64, @floatFromInt(self.r5.pure_fp16_bytes_per_layer)) / (1024.0 * 1024.0),
            self.r5.pure_fp16_bytes_per_layer,
            @as(f64, @floatFromInt(self.r5.tiered_q8_bytes_per_layer)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(self.r5.active_iosurface_bytes_per_layer)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(self.r5.retired_q8_bytes_per_layer)) / (1024.0 * 1024.0),
            self.r5.tiered_q8_bytes_per_layer,
            @as(f64, @floatFromInt(self.r5.wired_bytes_saved_per_layer)) / (1024.0 * 1024.0),
            self.r5.wired_reduction_pct,
            self.r5.retire_chunk_us,
            self.r5.retired_chunks,
            self.r5.retire_total_us,
            self.r5.fp16_decode_us,
            self.r5.fp16_decode_gbs,
            self.r5.tiered_decode_us,
            self.r5.tiered_decode_gbs,
            self.r5.tree_nodes,
            self.r5.fp16_tree_us,
            self.r5.fp16_tree_gbs,
            self.r5.tiered_tree_us,
            self.r5.tiered_tree_gbs,
            self.r5.decode_max_abs_err,
            self.r5.tree_max_abs_err,
        });

        try out.print(
            \\
            \\=== M6.5 R8 Shared PrefixCache + GPU CoW Tail + GDN Snapshot Clone ===
            \\r8.exact_prefix_{d}tok           uncached={d:.3} ms vs cached={d:.3} ms ({d:.2}x, matched={d}, cow={d})
            \\r8.partial_prefix_{d}tok         uncached={d:.3} ms vs cached={d:.3} ms ({d:.2}x, matched={d}, cow={d}, bit_exact={s})
            \\r8.cow_tail_{d}tok_us             {d:.2} us
            \\r8.kv_wired_saved_mib            4_slots={d:.2} MiB 8_slots={d:.2} MiB (Qwen3-30B-48L 8_slots={d:.1} MiB)
            \\r8.gdn_snapshot_clone            layers={d} bytes={d} ({d:.2} MiB) clone_us={d:.2} ({d:.2} GB/s, bit_exact={s})
            \\
        , .{
            self.r8.exact_prefix_tokens,
            self.r8.uncached_exact_ms,
            self.r8.cached_exact_ms,
            self.r8.speedup_exact,
            self.r8.matched_exact_tokens,
            self.r8.exact_cow_copies,
            self.r8.partial_prefix_tokens,
            self.r8.uncached_partial_ms,
            self.r8.cached_partial_ms,
            self.r8.speedup_partial,
            self.r8.matched_partial_tokens,
            self.r8.partial_cow_copies,
            if (self.r8.partial_bit_exact) "yes" else "no",
            self.r8.cow_tail_tokens,
            self.r8.cow_tail_us,
            self.r8.slots_shared_4_saved_mib,
            self.r8.slots_shared_8_saved_mib,
            self.r8.qwen30b_48l_8slot_saved_mib,
            self.r8.gdn_layers,
            self.r8.gdn_snapshot_bytes,
            @as(f64, @floatFromInt(self.r8.gdn_snapshot_bytes)) / (1024.0 * 1024.0),
            self.r8.gdn_clone_us,
            self.r8.gdn_clone_gbs,
            if (self.r8.gdn_clone_bit_exact) "yes" else "no",
        });

        try out.writeAll("\n=== M6.5 C14 Continuous Batching Scaling (GQA + MoE q4) ===\n");
        try out.writeAll("batch  step_ms   slot_tok_s  agg_tok_s   scaling_vs_b1  malloc_blk\n");
        for (self.c14_moe_rows) |row| {
            try out.print(
                "B={d:<4} {d:<9.3} {d:<11.2} {d:<11.2} {d:<14.2} {d}\n",
                .{
                    row.batch_size,
                    row.step_ms,
                    row.per_slot_tok_s,
                    row.agg_tok_s,
                    row.scaling_vs_b1,
                    row.steady_malloc_blocks,
                },
            );
        }

        try out.writeAll("\n=== M6.5 C14 Continuous Batching Scaling (Hybrid GDN + QSA + MoE q4) ===\n");
        try out.writeAll("batch  step_ms   slot_tok_s  agg_tok_s   scaling_vs_b1  malloc_blk\n");
        for (self.c14_hybrid_rows) |row| {
            try out.print(
                "B={d:<4} {d:<9.3} {d:<11.2} {d:<11.2} {d:<14.2} {d}\n",
                .{
                    row.batch_size,
                    row.step_ms,
                    row.per_slot_tok_s,
                    row.agg_tok_s,
                    row.scaling_vs_b1,
                    row.steady_malloc_blocks,
                },
            );
        }

        try out.print(
            \\
            \\=== M6.5 C14 DomainNgramRegistry Multi-Pack Lookup & Atomic Hot-Swap ===
            \\ngram.packs                      source={s} count={d} total_entries={d} wired_bytes={d}
            \\ngram.cold_query_us              p50={d:.2} p99={d:.2}
            \\ngram.cache_hit_us               {d:.2}
            \\ngram.select_default_ns          {d:.1}
            \\ngram.atomic_swap_pack_us        {d:.2}
            \\ngram.domain_hits                repo={d} docs={d}
            \\ngram.steady_malloc_blocks       {d}
            \\
            \\m65.swap.status                  ok (swapouts_delta={d}, pageouts_delta={d})
            \\
        , .{
            if (self.ngram.real_packs) "real-ang" else "synthetic",
            self.ngram.pack_count,
            self.ngram.total_entries,
            self.ngram.wired_bytes,
            self.ngram.cold_p50_us,
            self.ngram.cold_p99_us,
            self.ngram.cache_hit_us,
            self.ngram.select_default_ns,
            self.ngram.swap_pack_us,
            self.ngram.hits_repo,
            self.ngram.hits_docs,
            self.ngram.steady_malloc_blocks,
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

fn runM65VisionBench(allocator: std.mem.Allocator, cfg: M65Config) ![4]M65VisionRow {
    const device = try metal.Device.open();
    defer device.close();
    const facts = try sysinfo.Facts.read();
    const dev_info = try device.info();
    const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});
    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    var compute = try metal.Compute.init(device);
    defer compute.close();

    const geom: vision.PatchGeometry = .{
        .width = cfg.vision_width,
        .height = cfg.vision_height,
        .patch_size = cfg.vision_patch_size,
        .t_patch = 1,
        .spatial_merge = cfg.vision_spatial_merge,
    };
    const num_tokens = try geom.numTokens();
    const token_in_dim = try geom.tokenInDim();
    const grid: vision.VisionGridSpec = .{
        .grid_t = 1,
        .grid_h = geom.mergedH(),
        .grid_w = geom.mergedW(),
    };

    var ingress = try vision.VisionIngress.init(device, library, wired_budget, .{
        .max_tokens = num_tokens,
        .max_patch_dim = token_in_dim,
        .max_hidden_size = cfg.vision_hidden,
        .max_mrope_tokens = num_tokens + 8,
    });
    defer ingress.deinit();
    try compute.makeResident(&.{ingress.buffer()});
    defer compute.removeResident(&.{ingress.buffer()}) catch |err| {
        std.debug.panic("removeResident(m65 vision ingress) failed: {}", .{err});
    };

    const weight_bytes = amf.align64(@as(usize, cfg.vision_hidden) * token_in_dim * @sizeOf(f16));
    const bias_bytes = amf.align64(@as(usize, cfg.vision_hidden) * @sizeOf(f16));
    const w_arena_bytes = try page.alignUp(weight_bytes + bias_bytes + page.APPLE_PAGE_SIZE);
    var w_arena = try arena_mod.WiredArena.init(w_arena_bytes, wired_budget);
    defer w_arena.deinit();
    const w_raw = try w_arena.allocAligned(weight_bytes, 64);
    const b_raw = try w_arena.allocAligned(bias_bytes, 64);
    const w_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, w_raw[0 .. @as(usize, cfg.vision_hidden) * token_in_dim * @sizeOf(f16)]));
    const b_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, b_raw[0 .. @as(usize, cfg.vision_hidden) * @sizeOf(f16)]));
    for (w_f16, 0..) |*dst, idx| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 17)) - 8)) * 0.004;
        dst.* = @floatCast(v);
    }
    @memset(b_f16, @as(f16, @floatCast(0.0)));
    const w_buf = try metal.Buffer.wrap(device, w_arena.bytes());
    defer w_buf.close();
    try compute.makeResident(&.{w_buf});
    defer compute.removeResident(&.{w_buf}) catch |err| {
        std.debug.panic("removeResident(m65 vision weight) failed: {}", .{err});
    };
    const weight_bind: metal.BufferBinding = .{ .buffer = w_buf, .offset = w_arena.offsetOf(w_raw.ptr) };
    const bias_bind: metal.BufferBinding = .{ .buffer = w_buf, .offset = w_arena.offsetOf(b_raw.ptr) };

    const total_mrope_tokens: usize = 8 + num_tokens;
    const planar_buf = try allocator.alloc(u32, total_mrope_tokens * 3);
    defer allocator.free(planar_buf);
    const pos3d_buf = try allocator.alloc(hybrid.Pos3D, total_mrope_tokens);
    defer allocator.free(pos3d_buf);

    const VisionCase = struct {
        label: []const u8,
        codec: metal.VtCodec,
        fmt: metal.VisionFormat,
    };
    const cases = [_]VisionCase{
        .{ .label = "vt_h264_nv12", .codec = .h264, .fmt = .nv12 },
        .{ .label = "vt_hevc_nv12", .codec = .hevc, .fmt = .nv12 },
        .{ .label = "vt_h264_bgra8", .codec = .h264, .fmt = .bgra8 },
        .{ .label = "vt_hevc_bgra8", .codec = .hevc, .fmt = .bgra8 },
    };

    var rows: [4]M65VisionRow = undefined;
    const n_frames = @max(cfg.vision_frames, 2);
    const reps = @max(cfg.vision_reps, 2);

    for (cases, 0..) |cs, ci| {
        const clip = try metal.VtClip.encodeTestClip(cs.codec, cfg.vision_width, cfg.vision_height, n_frames, 30);
        defer clip.close();
        const sess = try metal.VtDecodeSession.init(device, clip, cs.fmt);
        defer sess.close();
        const sinfo = try sess.info();

        // Warmup decode + GPU vision pass.
        {
            const wf = try sess.decodeFrame(clip, 0);
            defer wf.close();
            var frame = try compute.beginFrame(cfg.timeout_ms);
            errdefer frame.abort();
            if (cs.fmt == .nv12) {
                try ingress.encodePatchifyEmbedNv12(&frame, wf, null, weight_bind, bias_bind, .f16, .f16, cfg.vision_hidden, geom, false, vision.NormParams.QWEN_VL_DEFAULT, 0, false);
            } else {
                try ingress.encodePatchifyEmbedBgra8(&frame, wf, null, weight_bind, bias_bind, .f16, .f16, cfg.vision_hidden, geom, vision.NormParams.QWEN_VL_DEFAULT, 0, false);
            }
            const sig = try frame.commit();
            try compute.wait(sig, cfg.timeout_ms);
        }

        // Timed VideoToolbox hardware decode -> zero-copy IOSurface.
        var all_zc = true;
        var all_aligned = true;
        const vt_t0 = try vmstat.nowNs();
        for (0..reps) |r| {
            const f = try sess.decodeFrame(clip, @intCast(r % n_frames));
            defer f.close();
            const finfo = try f.info();
            if (!finfo.zeroCopyVerified()) all_zc = false;
            if ((finfo.baseAddress() % page.APPLE_PAGE_SIZE) != 0) all_aligned = false;
        }
        const vt_t1 = try vmstat.nowNs();
        const vt_decode_us: f64 = @as(f64, @floatFromInt(vt_t1 - vt_t0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);

        // Hold one decoded zero-copy IOSurface frame for steady-state GPU vision + 3D MRoPE timing.
        const active_frame = try sess.decodeFrame(clip, 0);
        defer active_frame.close();
        {
            var wf = try compute.beginFrame(cfg.timeout_ms);
            errdefer wf.abort();
            if (cs.fmt == .nv12) {
                try ingress.encodePatchifyEmbedNv12(&wf, active_frame, null, weight_bind, bias_bind, .f16, .f16, cfg.vision_hidden, geom, false, vision.NormParams.QWEN_VL_DEFAULT, 0, false);
            } else {
                try ingress.encodePatchifyEmbedBgra8(&wf, active_frame, null, weight_bind, bias_bind, .f16, .f16, cfg.vision_hidden, geom, vision.NormParams.QWEN_VL_DEFAULT, 0, false);
            }
            const wsig = try wf.commit();
            try compute.wait(wsig, cfg.timeout_ms);
        }

        const heap_before = try vmstat.Snapshot.capture();
        const gpu_t0 = try vmstat.nowNs();
        for (0..reps) |_| {
            _ = try vision.buildMultimodalMropePositions(4, grid, 4, planar_buf);
            try vision.packMropePlanarToPos3D(planar_buf, total_mrope_tokens, pos3d_buf);
            var frame = try compute.beginFrame(cfg.timeout_ms);
            errdefer frame.abort();
            if (cs.fmt == .nv12) {
                try ingress.encodePatchifyEmbedNv12(&frame, active_frame, null, weight_bind, bias_bind, .f16, .f16, cfg.vision_hidden, geom, false, vision.NormParams.QWEN_VL_DEFAULT, 0, false);
            } else {
                try ingress.encodePatchifyEmbedBgra8(&frame, active_frame, null, weight_bind, bias_bind, .f16, .f16, cfg.vision_hidden, geom, vision.NormParams.QWEN_VL_DEFAULT, 0, false);
            }
            const gsig = try frame.commit();
            try compute.wait(gsig, cfg.timeout_ms);
        }
        const gpu_t1 = try vmstat.nowNs();
        const heap_after = try vmstat.Snapshot.capture();
        const gpu_vision_us: f64 = @as(f64, @floatFromInt(gpu_t1 - gpu_t0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);
        const total_us = vt_decode_us + gpu_vision_us;
        const fps: f64 = if (total_us > 0.0) 1_000_000.0 / total_us else 0.0;

        const frame_bytes: u64 = if (cs.fmt == .nv12)
            (@as(u64, cfg.vision_width) * cfg.vision_height * 3) / 2
        else
            @as(u64, cfg.vision_width) * cfg.vision_height * 4;
        const embed_traffic_bytes: u64 = frame_bytes +
            @as(u64, cfg.vision_hidden) * token_in_dim * @sizeOf(f16) +
            @as(u64, cfg.vision_hidden) * @sizeOf(f16) +
            @as(u64, num_tokens) * cfg.vision_hidden * @sizeOf(f16);
        const gpu_gbs: f64 = if (gpu_vision_us > 0.0)
            @as(f64, @floatFromInt(embed_traffic_bytes)) / (gpu_vision_us * 1_000.0)
        else
            0.0;

        rows[ci] = .{
            .label = cs.label,
            .width = cfg.vision_width,
            .height = cfg.vision_height,
            .vision_tokens = num_tokens,
            .hw_decoder = sinfo.usingHardwareDecoder(),
            .all_zero_copy = all_zc,
            .all_page_aligned = all_aligned,
            .vt_decode_us = vt_decode_us,
            .gpu_vision_us = gpu_vision_us,
            .total_us = total_us,
            .fps = fps,
            .gpu_gbs = gpu_gbs,
            .steady_malloc_blocks = vmstat.heapDelta(heap_before, heap_after).blocks_in_use,
        };
    }
    return rows;
}

fn fillM65KvTile(tile: metal.KvTile, seed: u64) metal.Error!void {
    var guard = try tile.lock(false);
    errdefer guard.release();
    const vals = guard.f16Slice();
    var x: u64 = seed *% 0x9E3779B97F4A7C15 +% 0xD1B54A32D192ED03;
    for (vals) |*dst| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u: u32 = @truncate((x *% 0x2545F4914F6CDD1D) >> 48);
        const f: f32 = (@as(f32, @floatFromInt(u)) / 65535.0 - 0.5) * 0.25;
        dst.* = @floatCast(f);
    }
    try guard.unlock();
}

fn runM65R5Bench(allocator: std.mem.Allocator, cfg: M65Config) !M65R5Report {
    const device = try metal.Device.open();
    defer device.close();
    const facts = try sysinfo.Facts.read();
    const dev_info = try device.info();
    const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});
    const library = try metal.Library.openEmbedded(device);
    defer library.close();
    const attn_pipes = try attention.AttentionPipelines.init(device, library);
    defer attn_pipes.close();
    var compute = try metal.Compute.init(device);
    defer compute.close();

    const total_chunks = cfg.r5_total_chunks;
    const active_chunks = cfg.r5_active_chunks;
    const retired_chunks = total_chunks - active_chunks;
    const seq_len: u32 = total_chunks * cfg.r5_chunk_tokens;
    const tree_m: u32 = cfg.r5_tree_nodes;
    const kv_rows: u32 = cfg.r5_kv_heads * cfg.r5_chunk_tokens;
    const q_dim: usize = @as(usize, cfg.r5_q_heads) * cfg.r5_head_dim;
    const kv_dim: usize = @as(usize, cfg.r5_kv_heads) * cfg.r5_head_dim;

    const total_tiles: usize = @as(usize, total_chunks) * 2;
    const tiles = try allocator.alloc(metal.KvTile, total_tiles);
    defer allocator.free(tiles);
    var created: usize = 0;
    var resident = false;
    defer {
        if (resident) {
            compute.removeTilesResident(tiles) catch |err| {
                std.debug.panic("removeTilesResident(m65 r5) failed: {}", .{err});
            };
        }
        for (0..created) |i| tiles[i].close();
    }
    for (0..total_tiles) |i| {
        tiles[i] = try metal.KvTile.init(device, cfg.r5_head_dim, kv_rows, .{});
        created += 1;
        try fillM65KvTile(tiles[i], i + 101);
    }
    try compute.makeTilesResident(tiles);
    resident = true;

    const retired_spec: attention.RetiredKvQ8PoolSpec = .{
        .num_kv_heads = cfg.r5_kv_heads,
        .head_dim = cfg.r5_head_dim,
        .chunk_tokens = cfg.r5_chunk_tokens,
        .max_chunks = retired_chunks,
    };
    const retired_arena_bytes = try attention.RetiredKvQ8Pool.requiredArenaBytes(retired_spec);
    const q_bytes = amf.align64(q_dim * @sizeOf(f16));
    const out_bytes = amf.align64(q_dim * @sizeOf(f16));
    const tree_q_bytes = amf.align64(@as(usize, tree_m) * q_dim * @sizeOf(f16));
    const tree_kv_bytes = amf.align64(@as(usize, tree_m) * kv_dim * @sizeOf(f16));
    const tree_out_bytes = amf.align64(@as(usize, tree_m) * q_dim * @sizeOf(f16));
    const tree_mask_bytes = amf.align64(@as(usize, tree_m) * @sizeOf(u64));
    const full_tbl_bytes = amf.align64(@as(usize, total_chunks) * @sizeOf(attention.KvTilePair));
    const act_tbl_bytes = amf.align64(@as(usize, active_chunks) * @sizeOf(attention.KvTilePair));
    const ret_ids_bytes = amf.align64(@as(usize, retired_chunks) * @sizeOf(u32));
    const dec_scratch = attention.gqaScratchLayout(cfg.r5_q_heads, cfg.r5_head_dim, attention.MAX_SPLITS);
    const tree_scratch = attention.gqaTreeScratchLayout(tree_m, cfg.r5_q_heads, cfg.r5_head_dim, attention.MAX_SPLITS);

    const arena_bytes = try page.alignUp(
        retired_arena_bytes + q_bytes + out_bytes + tree_q_bytes + tree_kv_bytes * 2 +
            tree_out_bytes + tree_mask_bytes + full_tbl_bytes + act_tbl_bytes + ret_ids_bytes +
            amf.align64(dec_scratch.total_bytes) + amf.align64(tree_scratch.total_bytes) + 8 * page.APPLE_PAGE_SIZE,
    );
    var arena = try arena_mod.WiredArena.init(arena_bytes, wired_budget);
    defer arena.deinit();

    var retired_pool = try attention.RetiredKvQ8Pool.init(&arena, retired_spec);
    const q_raw = try arena.allocAligned(q_bytes, 64);
    const out_raw = try arena.allocAligned(out_bytes, 64);
    const tree_q_raw = try arena.allocAligned(tree_q_bytes, 64);
    const tree_k_raw = try arena.allocAligned(tree_kv_bytes, 64);
    const tree_v_raw = try arena.allocAligned(tree_kv_bytes, 64);
    const tree_out_raw = try arena.allocAligned(tree_out_bytes, 64);
    const tree_mask_raw = try arena.allocAligned(tree_mask_bytes, 64);
    const full_tbl_raw = try arena.allocAligned(full_tbl_bytes, 64);
    const act_tbl_raw = try arena.allocAligned(act_tbl_bytes, 64);
    const ret_ids_raw = try arena.allocAligned(ret_ids_bytes, 64);
    const dec_sc_raw = try arena.allocAligned(amf.align64(dec_scratch.total_bytes), 64);
    const tree_sc_raw = try arena.allocAligned(amf.align64(tree_scratch.total_bytes), 64);

    // Populate deterministic Q, tree K/V, causal tree masks, and tile tables.
    const q_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, q_raw[0 .. q_dim * @sizeOf(f16)]));
    for (q_f16, 0..) |*dst, idx| {
        dst.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 7) % 19)) - 9)) * 0.04);
    }
    const tq_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, tree_q_raw[0 .. @as(usize, tree_m) * q_dim * @sizeOf(f16)]));
    for (tq_f16, 0..) |*dst, idx| {
        dst.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 5) % 17)) - 8)) * 0.04);
    }
    const tk_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, tree_k_raw[0 .. @as(usize, tree_m) * kv_dim * @sizeOf(f16)]));
    const tv_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, tree_v_raw[0 .. @as(usize, tree_m) * kv_dim * @sizeOf(f16)]));
    for (tk_f16, 0..) |*dst, idx| {
        dst.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 3) % 15)) - 7)) * 0.03);
        tv_f16[idx] = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 11) % 15)) - 7)) * 0.03);
    }
    const masks: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tree_mask_raw[0 .. @as(usize, tree_m) * @sizeOf(u64)]));
    for (masks, 0..) |*m, idx| {
        m.* = (@as(u64, 1) << @intCast(idx + 1)) - 1;
    }
    const full_tbl: []attention.KvTilePair = @alignCast(std.mem.bytesAsSlice(
        attention.KvTilePair,
        full_tbl_raw[0 .. @as(usize, total_chunks) * @sizeOf(attention.KvTilePair)],
    ));
    for (0..total_chunks) |c_idx| {
        full_tbl[c_idx] = attention.KvTilePair.fromTiles(tiles[c_idx * 2], tiles[c_idx * 2 + 1], .rgba16f);
    }
    const act_tbl: []attention.KvTilePair = @alignCast(std.mem.bytesAsSlice(
        attention.KvTilePair,
        act_tbl_raw[0 .. @as(usize, active_chunks) * @sizeOf(attention.KvTilePair)],
    ));
    for (0..active_chunks) |a_idx| {
        const c_idx = retired_chunks + a_idx;
        act_tbl[a_idx] = attention.KvTilePair.fromTiles(tiles[c_idx * 2], tiles[c_idx * 2 + 1], .rgba16f);
    }
    const ret_ids: []u32 = @alignCast(std.mem.bytesAsSlice(
        u32,
        ret_ids_raw[0 .. @as(usize, retired_chunks) * @sizeOf(u32)],
    ));
    for (0..retired_chunks) |r_idx| {
        ret_ids[r_idx] = try retired_pool.acquireSlot();
    }

    const buf = try metal.Buffer.wrap(device, arena.bytes());
    defer buf.close();
    try compute.makeResident(&.{buf});
    defer compute.removeResident(&.{buf}) catch |err| {
        std.debug.panic("removeResident(m65 r5) failed: {}", .{err});
    };

    const q_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(q_raw.ptr) };
    const out_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(out_raw.ptr) };
    const tq_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(tree_q_raw.ptr) };
    const tk_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(tree_k_raw.ptr) };
    const tv_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(tree_v_raw.ptr) };
    const tout_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(tree_out_raw.ptr) };
    const tmask_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(tree_mask_raw.ptr) };
    const full_tbl_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(full_tbl_raw.ptr) };
    const act_tbl_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(act_tbl_raw.ptr) };
    const ret_ids_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(ret_ids_raw.ptr) };
    const dec_sc_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(dec_sc_raw.ptr) };
    const tree_sc_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(tree_sc_raw.ptr) };

    const reps = @max(cfg.r5_reps, 2);

    // 1. Pure FP16 decode & tree verify baseline.
    for (0..2) |_| {
        var f = try compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try attn_pipes.encodeGqaDecodeAttn(&f, .{
            .q = q_bind,
            .kv_tiles = full_tbl_bind,
            .out = out_bind,
            .scratch = dec_sc_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_q_heads = cfg.r5_q_heads,
            .num_kv_heads = cfg.r5_kv_heads,
            .head_dim = cfg.r5_head_dim,
            .seq_len = seq_len,
            .chunk_tokens = cfg.r5_chunk_tokens,
        }, false);
        const sig = try f.commit();
        try compute.wait(sig, cfg.timeout_ms);
    }
    const dec_fp16_t0 = try vmstat.nowNs();
    for (0..reps) |_| {
        var f = try compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try attn_pipes.encodeGqaDecodeAttn(&f, .{
            .q = q_bind,
            .kv_tiles = full_tbl_bind,
            .out = out_bind,
            .scratch = dec_sc_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_q_heads = cfg.r5_q_heads,
            .num_kv_heads = cfg.r5_kv_heads,
            .head_dim = cfg.r5_head_dim,
            .seq_len = seq_len,
            .chunk_tokens = cfg.r5_chunk_tokens,
        }, false);
        const sig = try f.commit();
        try compute.wait(sig, cfg.timeout_ms);
    }
    const dec_fp16_t1 = try vmstat.nowNs();
    const fp16_decode_us = @as(f64, @floatFromInt(dec_fp16_t1 - dec_fp16_t0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);

    const ref_dec = try allocator.alloc(f16, q_dim);
    defer allocator.free(ref_dec);
    @memcpy(ref_dec, @as([]const f16, @alignCast(std.mem.bytesAsSlice(f16, out_raw[0 .. q_dim * @sizeOf(f16)]))));

    for (0..2) |_| {
        var f = try compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try attn_pipes.encodeGqaTreeVerifyAttn(&f, .{
            .q = tq_bind,
            .kv_tiles = full_tbl_bind,
            .k_tree = tk_bind,
            .v_tree = tv_bind,
            .ancestor_masks = tmask_bind,
            .out = tout_bind,
            .scratch = tree_sc_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_nodes = tree_m,
            .num_q_heads = cfg.r5_q_heads,
            .num_kv_heads = cfg.r5_kv_heads,
            .head_dim = cfg.r5_head_dim,
            .base_pos = seq_len,
            .chunk_tokens = cfg.r5_chunk_tokens,
        }, false);
        const sig = try f.commit();
        try compute.wait(sig, cfg.timeout_ms);
    }
    const tree_fp16_t0 = try vmstat.nowNs();
    for (0..reps) |_| {
        var f = try compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try attn_pipes.encodeGqaTreeVerifyAttn(&f, .{
            .q = tq_bind,
            .kv_tiles = full_tbl_bind,
            .k_tree = tk_bind,
            .v_tree = tv_bind,
            .ancestor_masks = tmask_bind,
            .out = tout_bind,
            .scratch = tree_sc_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_nodes = tree_m,
            .num_q_heads = cfg.r5_q_heads,
            .num_kv_heads = cfg.r5_kv_heads,
            .head_dim = cfg.r5_head_dim,
            .base_pos = seq_len,
            .chunk_tokens = cfg.r5_chunk_tokens,
        }, false);
        const sig = try f.commit();
        try compute.wait(sig, cfg.timeout_ms);
    }
    const tree_fp16_t1 = try vmstat.nowNs();
    const fp16_tree_us = @as(f64, @floatFromInt(tree_fp16_t1 - tree_fp16_t0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);

    const ref_tree = try allocator.alloc(f16, @as(usize, tree_m) * q_dim);
    defer allocator.free(ref_tree);
    @memcpy(ref_tree, @as([]const f16, @alignCast(std.mem.bytesAsSlice(f16, tree_out_raw[0 .. @as(usize, tree_m) * q_dim * @sizeOf(f16)]))));

    // 2. Retire `retired_chunks` tiles from FP16 IOSurface -> group-64 q8 on GPU.
    {
        var wf = try compute.beginFrame(cfg.timeout_ms);
        errdefer wf.abort();
        try attn_pipes.encodeKvRetireTileToQ8(&wf, .{
            .pool = &retired_pool,
            .pool_buf = buf,
            .k_tile = tiles[0],
            .v_tile = tiles[1],
            .dst_slot = ret_ids[0],
        }, false);
        const wsig = try wf.commit();
        try compute.wait(wsig, cfg.timeout_ms);
    }
    const ret_t0 = try vmstat.nowNs();
    {
        var rf = try compute.beginFrame(cfg.timeout_ms);
        errdefer rf.abort();
        for (0..retired_chunks) |c_idx| {
            try attn_pipes.encodeKvRetireTileToQ8(&rf, .{
                .pool = &retired_pool,
                .pool_buf = buf,
                .k_tile = tiles[c_idx * 2],
                .v_tile = tiles[c_idx * 2 + 1],
                .dst_slot = ret_ids[c_idx],
            }, false);
        }
        const rsig = try rf.commit();
        try compute.wait(rsig, cfg.timeout_ms);
    }
    const ret_t1 = try vmstat.nowNs();
    const retire_total_us = @as(f64, @floatFromInt(ret_t1 - ret_t0)) / 1000.0;
    const retire_chunk_us = retire_total_us / @as(f64, @floatFromInt(retired_chunks));

    // 3. Tiered q8 + active FP16 decode & tree verify attention.
    for (0..2) |_| {
        var f = try compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try attn_pipes.encodeGqaTieredDecodeAttn(&f, .{
            .q = q_bind,
            .kv_tiles = act_tbl_bind,
            .retired_pool = retired_pool.binding(buf),
            .retired_chunk_ids = ret_ids_bind,
            .out = out_bind,
            .scratch = dec_sc_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_q_heads = cfg.r5_q_heads,
            .num_kv_heads = cfg.r5_kv_heads,
            .head_dim = cfg.r5_head_dim,
            .seq_len = seq_len,
            .chunk_tokens = cfg.r5_chunk_tokens,
            .num_retired_chunks = retired_chunks,
            .retired_plane_stride_bytes = retired_pool.plane_stride_bytes,
            .retired_chunk_stride_bytes = retired_pool.chunk_stride_bytes,
        }, false);
        const sig = try f.commit();
        try compute.wait(sig, cfg.timeout_ms);
    }
    const dec_q8_t0 = try vmstat.nowNs();
    for (0..reps) |_| {
        var f = try compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try attn_pipes.encodeGqaTieredDecodeAttn(&f, .{
            .q = q_bind,
            .kv_tiles = act_tbl_bind,
            .retired_pool = retired_pool.binding(buf),
            .retired_chunk_ids = ret_ids_bind,
            .out = out_bind,
            .scratch = dec_sc_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_q_heads = cfg.r5_q_heads,
            .num_kv_heads = cfg.r5_kv_heads,
            .head_dim = cfg.r5_head_dim,
            .seq_len = seq_len,
            .chunk_tokens = cfg.r5_chunk_tokens,
            .num_retired_chunks = retired_chunks,
            .retired_plane_stride_bytes = retired_pool.plane_stride_bytes,
            .retired_chunk_stride_bytes = retired_pool.chunk_stride_bytes,
        }, false);
        const sig = try f.commit();
        try compute.wait(sig, cfg.timeout_ms);
    }
    const dec_q8_t1 = try vmstat.nowNs();
    const tiered_decode_us = @as(f64, @floatFromInt(dec_q8_t1 - dec_q8_t0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);

    const tiered_dec: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, out_raw[0 .. q_dim * @sizeOf(f16)]));
    var dec_max_err: f32 = 0.0;
    for (ref_dec, tiered_dec) |a, b| {
        dec_max_err = @max(dec_max_err, @abs(@as(f32, @floatCast(a)) - @as(f32, @floatCast(b))));
    }

    for (0..2) |_| {
        var f = try compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try attn_pipes.encodeGqaTieredTreeVerifyAttn(&f, .{
            .q = tq_bind,
            .kv_tiles = act_tbl_bind,
            .retired_pool = retired_pool.binding(buf),
            .retired_chunk_ids = ret_ids_bind,
            .k_tree = tk_bind,
            .v_tree = tv_bind,
            .ancestor_masks = tmask_bind,
            .out = tout_bind,
            .scratch = tree_sc_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_nodes = tree_m,
            .num_q_heads = cfg.r5_q_heads,
            .num_kv_heads = cfg.r5_kv_heads,
            .head_dim = cfg.r5_head_dim,
            .base_pos = seq_len,
            .chunk_tokens = cfg.r5_chunk_tokens,
            .num_retired_chunks = retired_chunks,
            .retired_plane_stride_bytes = retired_pool.plane_stride_bytes,
            .retired_chunk_stride_bytes = retired_pool.chunk_stride_bytes,
        }, false);
        const sig = try f.commit();
        try compute.wait(sig, cfg.timeout_ms);
    }
    const tree_q8_t0 = try vmstat.nowNs();
    for (0..reps) |_| {
        var f = try compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try attn_pipes.encodeGqaTieredTreeVerifyAttn(&f, .{
            .q = tq_bind,
            .kv_tiles = act_tbl_bind,
            .retired_pool = retired_pool.binding(buf),
            .retired_chunk_ids = ret_ids_bind,
            .k_tree = tk_bind,
            .v_tree = tv_bind,
            .ancestor_masks = tmask_bind,
            .out = tout_bind,
            .scratch = tree_sc_bind,
            .max_splits = attention.MAX_SPLITS,
            .num_nodes = tree_m,
            .num_q_heads = cfg.r5_q_heads,
            .num_kv_heads = cfg.r5_kv_heads,
            .head_dim = cfg.r5_head_dim,
            .base_pos = seq_len,
            .chunk_tokens = cfg.r5_chunk_tokens,
            .num_retired_chunks = retired_chunks,
            .retired_plane_stride_bytes = retired_pool.plane_stride_bytes,
            .retired_chunk_stride_bytes = retired_pool.chunk_stride_bytes,
        }, false);
        const sig = try f.commit();
        try compute.wait(sig, cfg.timeout_ms);
    }
    const tree_q8_t1 = try vmstat.nowNs();
    const tiered_tree_us = @as(f64, @floatFromInt(tree_q8_t1 - tree_q8_t0)) / (@as(f64, @floatFromInt(reps)) * 1000.0);

    const tiered_tree: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, tree_out_raw[0 .. @as(usize, tree_m) * q_dim * @sizeOf(f16)]));
    var tree_max_err: f32 = 0.0;
    for (ref_tree, tiered_tree) |a, b| {
        tree_max_err = @max(tree_max_err, @abs(@as(f32, @floatCast(a)) - @as(f32, @floatCast(b))));
    }

    const fp16_chunk_bytes: u64 = try attention.RetiredKvQ8Pool.fp16EquivalentChunkBytes(retired_spec);
    const pure_fp16_bytes: u64 = @as(u64, total_chunks) * fp16_chunk_bytes;
    const active_bytes: u64 = @as(u64, active_chunks) * fp16_chunk_bytes;
    const retired_bytes: u64 = retired_pool.bytes().len;
    const tiered_bytes: u64 = active_bytes + retired_bytes;
    const saved_bytes: u64 = pure_fp16_bytes -| tiered_bytes;
    const reduction_pct: f64 = if (pure_fp16_bytes > 0)
        (@as(f64, @floatFromInt(saved_bytes)) / @as(f64, @floatFromInt(pure_fp16_bytes))) * 100.0
    else
        0.0;

    const fp16_dec_gbs = @as(f64, @floatFromInt(pure_fp16_bytes)) / (fp16_decode_us * 1_000.0);
    const tiered_dec_gbs = @as(f64, @floatFromInt(tiered_bytes)) / (tiered_decode_us * 1_000.0);
    const fp16_tree_gbs = @as(f64, @floatFromInt(pure_fp16_bytes)) / (fp16_tree_us * 1_000.0);
    const tiered_tree_gbs = @as(f64, @floatFromInt(tiered_bytes)) / (tiered_tree_us * 1_000.0);

    return .{
        .q_heads = cfg.r5_q_heads,
        .kv_heads = cfg.r5_kv_heads,
        .head_dim = cfg.r5_head_dim,
        .chunk_tokens = cfg.r5_chunk_tokens,
        .total_chunks = total_chunks,
        .active_chunks = active_chunks,
        .retired_chunks = retired_chunks,
        .seq_len = seq_len,
        .tree_nodes = tree_m,
        .pure_fp16_bytes_per_layer = pure_fp16_bytes,
        .tiered_q8_bytes_per_layer = tiered_bytes,
        .active_iosurface_bytes_per_layer = active_bytes,
        .retired_q8_bytes_per_layer = retired_bytes,
        .wired_bytes_saved_per_layer = saved_bytes,
        .wired_reduction_pct = reduction_pct,
        .retire_chunk_us = retire_chunk_us,
        .retire_total_us = retire_total_us,
        .fp16_decode_us = fp16_decode_us,
        .fp16_decode_gbs = fp16_dec_gbs,
        .tiered_decode_us = tiered_decode_us,
        .tiered_decode_gbs = tiered_dec_gbs,
        .fp16_tree_us = fp16_tree_us,
        .fp16_tree_gbs = fp16_tree_gbs,
        .tiered_tree_us = tiered_tree_us,
        .tiered_tree_gbs = tiered_tree_gbs,
        .decode_max_abs_err = dec_max_err,
        .tree_max_abs_err = tree_max_err,
    };
}

fn runM65R8Bench(allocator: std.mem.Allocator, cfg: M65Config) !M65R8Report {
    const tmp_dir = try makeM6TempDir(allocator, "m65_r8");
    defer {
        removeDirRecursiveBestEffort(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }
    const amf_path = try std.fmt.allocPrintSentinel(allocator, "{s}/r8_dense.amf", .{tmp_dir}, 0);
    defer allocator.free(amf_path);

    const max_seq: u32 = ((cfg.r8_prefix_partial_tokens + cfg.r8_suffix_tokens + cfg.r8_chunk_tokens) / cfg.r8_chunk_tokens) * cfg.r8_chunk_tokens;
    const mcfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .hidden_size = cfg.r8_hidden,
        .num_hidden_layers = cfg.r8_layers,
        .num_attention_heads = cfg.r8_q_heads,
        .num_key_value_heads = cfg.r8_kv_heads,
        .head_dim = cfg.r8_head_dim,
        .intermediate_size = cfg.r8_inter,
        .vocab_size = cfg.r8_vocab,
        .max_position_embeddings = max_seq,
        .quant_bits = .q4,
        .tie_word_embeddings = false,
    };
    try writeSyntheticQwen3AmfFile(allocator, amf_path, mcfg, 0xA11CE65);

    var model = try qwen3.Qwen3Model.loadFromFile(allocator, amf_path, mcfg, .{
        .max_seq_len = max_seq,
        .chunk_tokens = cfg.r8_chunk_tokens,
        .max_tree_nodes = 64,
        .verify_crcs = false,
        .enable_ane_predictor = false,
    });
    defer model.deinit(allocator);

    var rt = try qwen3.Qwen3BatchRuntime.init(allocator, &model, .{
        .max_slots = cfg.r8_max_slots,
        .prefix_cache_chunks = 16,
    });
    defer rt.deinit(allocator);
    const backend = rt.batchBackend();

    const exact_len = cfg.r8_prefix_exact_tokens + cfg.r8_suffix_tokens;
    const partial_len = cfg.r8_prefix_partial_tokens + cfg.r8_suffix_tokens;
    const p_exact_a = try allocator.alloc(u32, exact_len);
    defer allocator.free(p_exact_a);
    const p_exact_b = try allocator.alloc(u32, exact_len);
    defer allocator.free(p_exact_b);
    const p_part_a = try allocator.alloc(u32, partial_len);
    defer allocator.free(p_part_a);
    const p_part_b = try allocator.alloc(u32, partial_len);
    defer allocator.free(p_part_b);

    for (0..partial_len) |i| {
        const tok: u32 = @intCast((i * 19 + 7) % cfg.r8_vocab);
        p_part_a[i] = tok;
        p_part_b[i] = if (i < cfg.r8_prefix_partial_tokens) tok else @intCast((i * 29 + 13) % cfg.r8_vocab);
        if (i < exact_len) {
            p_exact_a[i] = tok;
            p_exact_b[i] = if (i < cfg.r8_prefix_exact_tokens) tok else @intCast((i * 31 + 11) % cfg.r8_vocab);
        }
    }

    var dummy_rng = try rng_mod.RequestRng.init(42);

    // 1. Cold uncached prefill for `exact_len` (`1024 + 16`) -> populates PrefixCache!
    const unc_ex_t0 = try vmstat.nowNs();
    const lu_ex0 = backend.lookupPrefix(0, p_exact_a);
    const pr_ex0 = try backend.prefillSlot(&.{
        .slot_id = 0,
        .request_id = 1,
        .user_tag = 0,
        .start_pos = lu_ex0.matched_tokens,
        .total_prompt_len = @intCast(p_exact_a.len),
        .tokens = p_exact_a[lu_ex0.matched_tokens..],
        .is_final_chunk = true,
        .prefix_handle = lu_ex0.prefix_handle,
        .temperature = 0.0,
        .rng = &dummy_rng,
        .ngram_domain = "",
    });
    _ = pr_ex0;
    const unc_ex_t1 = try vmstat.nowNs();
    const uncached_exact_ms = @as(f64, @floatFromInt(unc_ex_t1 - unc_ex_t0)) / 1_000_000.0;

    // 2. Warm cached prefill for `exact_prefix_tokens` (`1024`) + unique `16`-tok suffix (`0` lookup CoW!).
    const cow_before_ex = rt.stats().prefix_cow_copies;
    const c_ex_t0 = try vmstat.nowNs();
    const lu_ex1 = backend.lookupPrefix(1, p_exact_b);
    const exact_cow_copies = rt.stats().prefix_cow_copies - cow_before_ex;
    _ = try backend.prefillSlot(&.{
        .slot_id = 1,
        .request_id = 2,
        .user_tag = 0,
        .start_pos = lu_ex1.matched_tokens,
        .total_prompt_len = @intCast(p_exact_b.len),
        .tokens = p_exact_b[lu_ex1.matched_tokens..],
        .is_final_chunk = true,
        .prefix_handle = lu_ex1.prefix_handle,
        .temperature = 0.0,
        .rng = &dummy_rng,
        .ngram_domain = "",
    });
    const c_ex_t1 = try vmstat.nowNs();
    const cached_exact_ms = @as(f64, @floatFromInt(c_ex_t1 - c_ex_t0)) / 1_000_000.0;
    backend.releaseSlot(0, lu_ex0.prefix_handle);
    backend.releaseSlot(1, lu_ex1.prefix_handle);

    // 3. Cold uncached prefill for `partial_len` (`1200 + 16`) on a fresh runtime (or reference uncached pass)
    //    to measure true uncached 1,216-tok latency & reference first token for `p_part_b`!
    const ref_unc_t0 = try vmstat.nowNs();
    const ref_tok_part_b = try model.prefillPrompt(p_part_b, true);
    const ref_unc_t1 = try vmstat.nowNs();
    const uncached_partial_ms = @as(f64, @floatFromInt(ref_unc_t1 - ref_unc_t0)) / 1_000_000.0;

    // Populate `p_part_a` (`1200 + 16`) into `PrefixCache` (2 full blocks + 1 partial tail block).
    const lu_pa0 = backend.lookupPrefix(0, p_part_a);
    _ = try backend.prefillSlot(&.{
        .slot_id = 0,
        .request_id = 3,
        .user_tag = 0,
        .start_pos = lu_pa0.matched_tokens,
        .total_prompt_len = @intCast(p_part_a.len),
        .tokens = p_part_a[lu_pa0.matched_tokens..],
        .is_final_chunk = true,
        .prefix_handle = lu_pa0.prefix_handle,
        .temperature = 0.0,
        .rng = &dummy_rng,
        .ngram_domain = "",
    });

    // Warm cached prefill for `p_part_b` (`1200`-tok shared prefix = 2 full 0-copy blocks + 176-tok GPU CoW tail + 16-tok suffix).
    const cow_before_part = rt.stats().prefix_cow_copies;
    const c_pa_t0 = try vmstat.nowNs();
    const lu_pa1 = backend.lookupPrefix(1, p_part_b);
    const partial_cow_copies = rt.stats().prefix_cow_copies - cow_before_part;
    const pr_pa1 = try backend.prefillSlot(&.{
        .slot_id = 1,
        .request_id = 4,
        .user_tag = 0,
        .start_pos = lu_pa1.matched_tokens,
        .total_prompt_len = @intCast(p_part_b.len),
        .tokens = p_part_b[lu_pa1.matched_tokens..],
        .is_final_chunk = true,
        .prefix_handle = lu_pa1.prefix_handle,
        .temperature = 0.0,
        .rng = &dummy_rng,
        .ngram_domain = "",
    });
    const c_pa_t1 = try vmstat.nowNs();
    const cached_partial_ms = @as(f64, @floatFromInt(c_pa_t1 - c_pa_t0)) / 1_000_000.0;
    const partial_bit_exact = (pr_pa1.first_token == ref_tok_part_b);
    backend.releaseSlot(0, lu_pa0.prefix_handle);
    backend.releaseSlot(1, lu_pa1.prefix_handle);

    // 4. Direct GPU CoW tail micro-timing (`ami_kv_tile_cow_copy` for `partial_prefix % chunk_tokens` tokens across all layers).
    const cow_tail_tokens: u32 = cfg.r8_prefix_partial_tokens % cfg.r8_chunk_tokens;
    var cow_tail_us: f64 = 0.0;
    if (cow_tail_tokens > 0) {
        const kv_rows = cfg.r8_kv_heads * cfg.r8_chunk_tokens;
        const src_k = try metal.KvTile.init(model.device, cfg.r8_head_dim, kv_rows, .{});
        defer src_k.close();
        const src_v = try metal.KvTile.init(model.device, cfg.r8_head_dim, kv_rows, .{});
        defer src_v.close();
        const dst_k = try metal.KvTile.init(model.device, cfg.r8_head_dim, kv_rows, .{});
        defer dst_k.close();
        const dst_v = try metal.KvTile.init(model.device, cfg.r8_head_dim, kv_rows, .{});
        defer dst_v.close();
        const cow_tiles = [_]metal.KvTile{ src_k, src_v, dst_k, dst_v };
        try model.compute.makeTilesResident(&cow_tiles);
        defer model.compute.removeTilesResident(&cow_tiles) catch |err| {
            std.debug.panic("removeTilesResident(m65 r8 cow) failed: {}", .{err});
        };
        const cow_reps: u32 = 16;
        for (0..2) |_| {
            var f = try model.compute.beginFrame(cfg.timeout_ms);
            errdefer f.abort();
            for (0..cfg.r8_layers) |_| {
                try model.attn_pipes.encodeKvTileCowCopy(&f, .{
                    .src_k = src_k,
                    .src_v = src_v,
                    .dst_k = dst_k,
                    .dst_v = dst_v,
                    .num_kv_heads = cfg.r8_kv_heads,
                    .head_dim = cfg.r8_head_dim,
                    .chunk_tokens = cfg.r8_chunk_tokens,
                    .valid_tokens = cow_tail_tokens,
                }, false);
            }
            const sig = try f.commit();
            try model.compute.wait(sig, cfg.timeout_ms);
        }
        const ct0 = try vmstat.nowNs();
        for (0..cow_reps) |_| {
            var f = try model.compute.beginFrame(cfg.timeout_ms);
            errdefer f.abort();
            for (0..cfg.r8_layers) |_| {
                try model.attn_pipes.encodeKvTileCowCopy(&f, .{
                    .src_k = src_k,
                    .src_v = src_v,
                    .dst_k = dst_k,
                    .dst_v = dst_v,
                    .num_kv_heads = cfg.r8_kv_heads,
                    .head_dim = cfg.r8_head_dim,
                    .chunk_tokens = cfg.r8_chunk_tokens,
                    .valid_tokens = cow_tail_tokens,
                }, false);
            }
            const sig = try f.commit();
            try model.compute.wait(sig, cfg.timeout_ms);
        }
        const ct1 = try vmstat.nowNs();
        cow_tail_us = @as(f64, @floatFromInt(ct1 - ct0)) / (@as(f64, @floatFromInt(cow_reps)) * 1000.0);
    }

    // Wired KV MiB saved when 4 or 8 concurrent slots share `exact_prefix_tokens` (e.g. 2 full chunks).
    const full_prefix_chunks: u64 = cfg.r8_prefix_exact_tokens / cfg.r8_chunk_tokens;
    const chunk_group_bytes: u64 = @as(u64, cfg.r8_layers) * 2 *
        (try page.alignUp(@as(usize, cfg.r8_kv_heads) * cfg.r8_chunk_tokens * cfg.r8_head_dim * @sizeOf(f16)));
    const slots_shared_4_saved_mib = @as(f64, @floatFromInt(3 * full_prefix_chunks * chunk_group_bytes)) / (1024.0 * 1024.0);
    const slots_shared_8_saved_mib = @as(f64, @floatFromInt(7 * full_prefix_chunks * chunk_group_bytes)) / (1024.0 * 1024.0);
    // Exact analytical 48-layer Qwen3-30B-A3B (`kv=4, d=128, chunk=512` = 1 MiB/layer/chunk) 8-slot saving for 2 shared full chunks:
    const qwen30b_chunk_group_bytes: u64 = 48 * 2 * (512 * 4 * 128 * 2);
    const qwen30b_48l_8slot_saved_mib = @as(f64, @floatFromInt(7 * full_prefix_chunks * qwen30b_chunk_group_bytes)) / (1024.0 * 1024.0);

    // 5. GDN recurrent state snapshot clone (`ami_gdn_clone_state`) across `r8_gdn_layers` layers.
    const hybrid_pipes = try hybrid.HybridPipelines.init(model.device, model.library);
    defer hybrid_pipes.close();
    const facts = try sysinfo.Facts.read();
    const dev_info = try model.device.info();
    const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});

    const state_f32_per_layer: u32 = cfg.r8_gdn_v_heads * cfg.r8_gdn_head_k * cfg.r8_gdn_head_v;
    const conv_dim: u32 = cfg.r8_gdn_k_heads * cfg.r8_gdn_head_k * 2 + cfg.r8_gdn_v_heads * cfg.r8_gdn_head_v;
    const conv_f16_per_layer: u32 = 3 * conv_dim;
    const state_layer_bytes: usize = amf.align64(@as(usize, state_f32_per_layer) * @sizeOf(f32));
    const conv_layer_bytes: usize = amf.align64(@as(usize, conv_f16_per_layer) * @sizeOf(f16));
    const single_snap_bytes: usize = @as(usize, cfg.r8_gdn_layers) * (state_layer_bytes + conv_layer_bytes);
    const gdn_arena_bytes = try page.alignUp(single_snap_bytes * 2 + 4 * page.APPLE_PAGE_SIZE);
    var gdn_arena = try arena_mod.WiredArena.init(gdn_arena_bytes, wired_budget);
    defer gdn_arena.deinit();

    const src_s_raw = try gdn_arena.allocAligned(@as(usize, cfg.r8_gdn_layers) * state_layer_bytes, 64);
    const dst_s_raw = try gdn_arena.allocAligned(@as(usize, cfg.r8_gdn_layers) * state_layer_bytes, 64);
    const src_c_raw = try gdn_arena.allocAligned(@as(usize, cfg.r8_gdn_layers) * conv_layer_bytes, 64);
    const dst_c_raw = try gdn_arena.allocAligned(@as(usize, cfg.r8_gdn_layers) * conv_layer_bytes, 64);

    const src_s_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, src_s_raw));
    for (0..@min(src_s_f32.len, 4096)) |idx| {
        src_s_f32[idx] = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 23)) - 11)) * 0.125;
    }
    src_s_f32[src_s_f32.len - 1] = 1.625;
    @memset(dst_s_raw, 0);
    const src_c_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, src_c_raw));
    for (0..@min(src_c_f16.len, 2048)) |idx| {
        src_c_f16[idx] = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 13)) - 6)) * 0.25);
    }
    src_c_f16[src_c_f16.len - 1] = @floatCast(-0.75);
    @memset(dst_c_raw, 0);

    const gdn_buf = try metal.Buffer.wrap(model.device, gdn_arena.bytes());
    defer gdn_buf.close();
    try model.compute.makeResident(&.{gdn_buf});
    defer model.compute.removeResident(&.{gdn_buf}) catch |err| {
        std.debug.panic("removeResident(m65 r8 gdn) failed: {}", .{err});
    };

    const clone_args: hybrid.GdnCloneStateArgs = .{
        .src_state = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(src_s_raw.ptr) },
        .dst_state = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(dst_s_raw.ptr) },
        .src_conv = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(src_c_raw.ptr) },
        .dst_conv = .{ .buffer = gdn_buf, .offset = gdn_arena.offsetOf(dst_c_raw.ptr) },
        .num_gdn_layers = cfg.r8_gdn_layers,
        .state_f32_per_layer = state_f32_per_layer,
        .src_state_layer_stride_f32 = @intCast(state_layer_bytes / @sizeOf(f32)),
        .dst_state_layer_stride_f32 = @intCast(state_layer_bytes / @sizeOf(f32)),
        .conv_f16_per_layer = conv_f16_per_layer,
        .src_conv_layer_stride_f16 = @intCast(conv_layer_bytes / @sizeOf(f16)),
        .dst_conv_layer_stride_f16 = @intCast(conv_layer_bytes / @sizeOf(f16)),
    };
    const gdn_reps = @max(cfg.r8_gdn_reps, 2);
    for (0..2) |_| {
        var f = try model.compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try hybrid_pipes.encodeGdnCloneState(&f, clone_args, false);
        const sig = try f.commit();
        try model.compute.wait(sig, cfg.timeout_ms);
    }
    const gt0 = try vmstat.nowNs();
    for (0..gdn_reps) |_| {
        var f = try model.compute.beginFrame(cfg.timeout_ms);
        errdefer f.abort();
        try hybrid_pipes.encodeGdnCloneState(&f, clone_args, false);
        const sig = try f.commit();
        try model.compute.wait(sig, cfg.timeout_ms);
    }
    const gt1 = try vmstat.nowNs();
    const gdn_clone_us = @as(f64, @floatFromInt(gt1 - gt0)) / (@as(f64, @floatFromInt(gdn_reps)) * 1000.0);
    // Read + Write = 2 * single_snap_bytes moved on unified memory bus.
    const gdn_clone_gbs = if (gdn_clone_us > 0.0)
        @as(f64, @floatFromInt(single_snap_bytes * 2)) / (gdn_clone_us * 1_000.0)
    else
        0.0;
    const dst_s_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, dst_s_raw));
    const dst_c_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, dst_c_raw));
    const gdn_bit_exact = (dst_s_f32[0] == src_s_f32[0]) and
        (dst_s_f32[dst_s_f32.len - 1] == src_s_f32[src_s_f32.len - 1]) and
        (dst_c_f16[0] == src_c_f16[0]) and
        (dst_c_f16[dst_c_f16.len - 1] == src_c_f16[src_c_f16.len - 1]);

    return .{
        .exact_prefix_tokens = cfg.r8_prefix_exact_tokens,
        .partial_prefix_tokens = cfg.r8_prefix_partial_tokens,
        .suffix_tokens = cfg.r8_suffix_tokens,
        .chunk_tokens = cfg.r8_chunk_tokens,
        .uncached_exact_ms = uncached_exact_ms,
        .cached_exact_ms = cached_exact_ms,
        .speedup_exact = if (cached_exact_ms > 0.0) uncached_exact_ms / cached_exact_ms else 0.0,
        .matched_exact_tokens = lu_ex1.matched_tokens,
        .exact_cow_copies = exact_cow_copies,
        .uncached_partial_ms = uncached_partial_ms,
        .cached_partial_ms = cached_partial_ms,
        .speedup_partial = if (cached_partial_ms > 0.0) uncached_partial_ms / cached_partial_ms else 0.0,
        .matched_partial_tokens = lu_pa1.matched_tokens,
        .partial_cow_copies = partial_cow_copies,
        .partial_bit_exact = partial_bit_exact,
        .cow_tail_tokens = cow_tail_tokens,
        .cow_tail_us = cow_tail_us,
        .slots_shared_4_saved_mib = slots_shared_4_saved_mib,
        .slots_shared_8_saved_mib = slots_shared_8_saved_mib,
        .qwen30b_48l_8slot_saved_mib = qwen30b_48l_8slot_saved_mib,
        .gdn_layers = cfg.r8_gdn_layers,
        .gdn_snapshot_bytes = single_snap_bytes,
        .gdn_clone_us = gdn_clone_us,
        .gdn_clone_gbs = gdn_clone_gbs,
        .gdn_clone_bit_exact = gdn_bit_exact,
    };
}

fn runM65BatchSweep(
    allocator: std.mem.Allocator,
    backend: batch_sched.BatchBackend,
    vocab: u32,
    prefill_tokens: u32,
    decode_steps: u32,
) ![4]M65BatchScalingRow {
    const batch_sizes = [_]u32{ 1, 2, 4, 8 };
    const prompt = try allocator.alloc(u32, prefill_tokens);
    defer allocator.free(prompt);

    var rows: [4]M65BatchScalingRow = undefined;
    var b1_agg: f64 = 0.0;

    var slot_rng_storage: [8]rng_mod.RequestRng = undefined;
    for (&slot_rng_storage, 0..) |*r, idx| {
        r.* = try rng_mod.RequestRng.init(100 + idx);
    }

    for (batch_sizes, 0..) |b_size, bi| {
        var slot_ids: [8]u16 = undefined;
        var req_ids: [8]u64 = undefined;
        var user_tags: [8]u64 = @splat(0);
        var tokens: [8]u32 = undefined;
        var positions: [8]u32 = undefined;
        var temps: [8]f32 = @splat(0.0);
        var rngs: [8]*rng_mod.RequestRng = undefined;
        var domains: [8][]const u8 = @splat("");
        var handles: [8]u64 = @splat(0);
        var out_toks: [8]u32 = @splat(0);

        for (0..b_size) |s| {
            rngs[s] = &slot_rng_storage[s];
            for (0..prefill_tokens) |p| {
                prompt[p] = @intCast((p * 13 + s * 7 + 3) % vocab);
            }
            const lu = backend.lookupPrefix(@intCast(s), prompt);
            const pr = try backend.prefillSlot(&.{
                .slot_id = @intCast(s),
                .request_id = @intCast(bi * 16 + s + 1),
                .user_tag = s,
                .start_pos = lu.matched_tokens,
                .total_prompt_len = prefill_tokens,
                .tokens = prompt[lu.matched_tokens..],
                .is_final_chunk = true,
                .prefix_handle = lu.prefix_handle,
                .temperature = 0.0,
                .rng = rngs[s],
                .ngram_domain = "",
            });
            slot_ids[s] = @intCast(s);
            req_ids[s] = @intCast(bi * 16 + s + 1);
            handles[s] = lu.prefix_handle;
            tokens[s] = pr.first_token;
            positions[s] = prefill_tokens;
        }
        defer {
            for (0..b_size) |s| backend.releaseSlot(@intCast(s), handles[s]);
        }

        // Warmup 2 batched decode steps so Metal 4 command-queue state is warmed.
        for (0..2) |_| {
            try backend.stepDecodeBatch(&.{
                .slot_ids = slot_ids[0..b_size],
                .request_ids = req_ids[0..b_size],
                .user_tags = user_tags[0..b_size],
                .input_tokens = tokens[0..b_size],
                .seq_positions = positions[0..b_size],
                .temperatures = temps[0..b_size],
                .rngs = rngs[0..b_size],
                .ngram_domains = domains[0..b_size],
                .prefix_handles = handles[0..b_size],
            }, out_toks[0..b_size]);
            for (0..b_size) |s| {
                tokens[s] = out_toks[s];
                positions[s] += 1;
            }
        }

        const steps = @max(decode_steps, 2);
        const heap_before = try vmstat.Snapshot.capture();
        const t0 = try vmstat.nowNs();
        for (0..steps) |_| {
            try backend.stepDecodeBatch(&.{
                .slot_ids = slot_ids[0..b_size],
                .request_ids = req_ids[0..b_size],
                .user_tags = user_tags[0..b_size],
                .input_tokens = tokens[0..b_size],
                .seq_positions = positions[0..b_size],
                .temperatures = temps[0..b_size],
                .rngs = rngs[0..b_size],
                .ngram_domains = domains[0..b_size],
                .prefix_handles = handles[0..b_size],
            }, out_toks[0..b_size]);
            for (0..b_size) |s| {
                tokens[s] = out_toks[s];
                positions[s] += 1;
            }
        }
        const t1 = try vmstat.nowNs();
        const heap_after = try vmstat.Snapshot.capture();

        const step_ms = (@as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(steps))) / 1_000_000.0;
        const per_slot_tok_s = if (step_ms > 0.0) 1000.0 / step_ms else 0.0;
        const agg_tok_s = per_slot_tok_s * @as(f64, @floatFromInt(b_size));
        if (bi == 0) b1_agg = agg_tok_s;

        rows[bi] = .{
            .batch_size = b_size,
            .step_ms = step_ms,
            .per_slot_tok_s = per_slot_tok_s,
            .agg_tok_s = agg_tok_s,
            .scaling_vs_b1 = if (b1_agg > 0.0) agg_tok_s / b1_agg else 0.0,
            .steady_malloc_blocks = vmstat.heapDelta(heap_before, heap_after).blocks_in_use,
        };
    }
    return rows;
}

fn extractAngSampleKeys(path: [:0]const u8, out_keys: [][4]u32) usize {
    var df = aio.DirectFile.openReadOnly(path) catch return 0;
    defer df.close();

    var hdr_buf: [page.APPLE_PAGE_SIZE]u8 align(page.APPLE_PAGE_SIZE) = undefined;
    if (std.c.pread(df.fd, &hdr_buf, hdr_buf.len, 0) != @as(isize, @intCast(hdr_buf.len))) return 0;
    const hdr: *const ngram_nvme.Header = @ptrCast(@alignCast(&hdr_buf));
    if (hdr.num_buckets == 0) return 0;

    var page_buf: [page.APPLE_PAGE_SIZE]u8 align(page.APPLE_PAGE_SIZE) = undefined;
    var found: usize = 0;
    const stride: u64 = @max(hdr.num_buckets / @as(u64, @max(out_keys.len, 1)), 1);
    var b: u64 = 0;
    while (b < hdr.num_buckets and found < out_keys.len) : (b += stride) {
        const off: i64 = @intCast(page.APPLE_PAGE_SIZE * (1 + b));
        if (std.c.pread(df.fd, &page_buf, page_buf.len, off) != @as(isize, @intCast(page_buf.len))) break;
        const slots: []const ngram_nvme.NgramSlot = @alignCast(std.mem.bytesAsSlice(ngram_nvme.NgramSlot, &page_buf));
        for (slots) |slot| {
            if (slot.ctx_len == 4 and slot.cont_len > 0) {
                out_keys[found] = slot.ctx_tail;
                found += 1;
                break; // One distinct bucket per key so cold F_NOCACHE queries miss LRU cache.
            }
        }
    }
    return found;
}

fn runM65NgramBench(allocator: std.mem.Allocator, cfg: M65Config) !M65NgramReport {
    var real_repo_buf: [std.fs.max_path_bytes]u8 = undefined;
    var real_docs_buf: [std.fs.max_path_bytes]u8 = undefined;
    const real_repo_opt = try paths.resolveModelFileZ(cfg.models_dir, &real_repo_buf, "amf/aminfer-repo.ang");
    const real_docs_opt = try paths.resolveModelFileZ(cfg.models_dir, &real_docs_buf, "amf/aminfer-docs.ang");

    var use_real = false;
    if (!cfg.use_synthetic_ngram_packs and real_repo_opt != null and real_docs_opt != null) {
        const fd1 = std.c.open(real_repo_opt.?.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd1 >= 0) {
            _ = std.c.close(fd1);
            const fd2 = std.c.open(real_docs_opt.?.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd2 >= 0) {
                _ = std.c.close(fd2);
                use_real = true;
            }
        }
    }

    var tmp_dir_opt: ?[]u8 = null;
    defer if (tmp_dir_opt) |td| {
        removeDirRecursiveBestEffort(allocator, td);
        allocator.free(td);
    };

    var synth_repo_opt: ?[:0]u8 = null;
    defer if (synth_repo_opt) |p| allocator.free(p);
    var synth_docs_opt: ?[:0]u8 = null;
    defer if (synth_docs_opt) |p| allocator.free(p);

    var repo_keys: [32][4]u32 = undefined;
    var docs_keys: [32][4]u32 = undefined;
    var repo_key_cnt: usize = 0;
    var docs_key_cnt: usize = 0;

    const repo_path: [:0]const u8 = if (use_real) real_repo_opt.? else blk: {
        const td = try makeM6TempDir(allocator, "m65_ngram");
        tmp_dir_opt = td;
        const p_repo = try std.fmt.allocPrintSentinel(allocator, "{s}/repo.ang", .{td}, 0);
        synth_repo_opt = p_repo;
        const p_docs = try std.fmt.allocPrintSentinel(allocator, "{s}/docs.ang", .{td}, 0);
        synth_docs_opt = p_docs;

        var repo_conts: [32][4]u32 = undefined;
        var docs_conts: [32][4]u32 = undefined;
        var repo_entries: [32]ngram_nvme.BuildEntry = undefined;
        var docs_entries: [32]ngram_nvme.BuildEntry = undefined;
        for (0..32) |i| {
            const base_r: u32 = @intCast(100 + i * 8);
            const base_d: u32 = @intCast(500 + i * 8);
            repo_keys[i] = .{ base_r, base_r + 1, base_r + 2, base_r + 3 };
            docs_keys[i] = .{ base_d, base_d + 1, base_d + 2, base_d + 3 };
            repo_conts[i] = .{ base_r + 4, base_r + 5, base_r + 6, base_r + 7 };
            docs_conts[i] = .{ base_d + 4, base_d + 5, base_d + 6, base_d + 7 };
            repo_entries[i] = .{
                .ctx = &repo_keys[i],
                .cont = &repo_conts[i],
                .hit_count = 10,
                .step_prob = 0.85,
            };
            docs_entries[i] = .{
                .ctx = &docs_keys[i],
                .cont = &docs_conts[i],
                .hit_count = 10,
                .step_prob = 0.85,
            };
        }
        _ = try ngram_nvme.writeTableFile(allocator, p_repo, &repo_entries, .{ .corpus_id = "synth-repo", .num_buckets = 16 });
        _ = try ngram_nvme.writeTableFile(allocator, p_docs, &docs_entries, .{ .corpus_id = "synth-docs", .num_buckets = 16 });
        repo_key_cnt = 32;
        docs_key_cnt = 32;
        break :blk p_repo;
    };
    const docs_path: [:0]const u8 = if (use_real) real_docs_opt.? else synth_docs_opt.?;

    if (use_real) {
        repo_key_cnt = extractAngSampleKeys(repo_path, &repo_keys);
        docs_key_cnt = extractAngSampleKeys(docs_path, &docs_keys);
    }

    var reg = try ngram_nvme.DomainNgramRegistry.init(allocator, .{ .cache_pages = 32 });
    defer reg.deinit(allocator);
    _ = try reg.registerPack("repo", repo_path, false);
    _ = try reg.registerPack("docs", docs_path, false);

    const n_q: usize = @max(@min(cfg.c14_ngram_queries, 32), 4);
    var cold_us_samples: [64]f64 = undefined;
    var sample_cnt: usize = 0;
    var out_cont: [ngram_nvme.MAX_CONT_LEN]u32 = undefined;
    var hits_repo: u64 = 0;
    var hits_docs: u64 = 0;

    // Cold F_NOCACHE NVMe reads across both domains (clear cache before each pass).
    try reg.clearCache();
    for (0..n_q) |i| {
        const rk = repo_keys[i % @max(repo_key_cnt, 1)];
        const t0 = try vmstat.nowNs();
        const r_res = try reg.queryDomain("repo", &rk, &out_cont);
        const t1 = try vmstat.nowNs();
        if (r_res.draft_len > 0) hits_repo += 1;
        if (sample_cnt < cold_us_samples.len) {
            cold_us_samples[sample_cnt] = @as(f64, @floatFromInt(t1 - t0)) / 1000.0;
            sample_cnt += 1;
        }

        const dk = docs_keys[i % @max(docs_key_cnt, 1)];
        const t2 = try vmstat.nowNs();
        const d_res = try reg.queryDomain("docs", &dk, &out_cont);
        const t3 = try vmstat.nowNs();
        if (d_res.draft_len > 0) hits_docs += 1;
        if (sample_cnt < cold_us_samples.len) {
            cold_us_samples[sample_cnt] = @as(f64, @floatFromInt(t3 - t2)) / 1000.0;
            sample_cnt += 1;
        }
    }
    std.mem.sort(f64, cold_us_samples[0..sample_cnt], {}, std.sort.asc(f64));
    const cold_p50_us = cold_us_samples[sample_cnt / 2];
    const cold_p99_us = cold_us_samples[(sample_cnt * 99) / 100];

    // Warmed LRU cache hit latency + selectDefaultDomain + steady-state malloc check.
    const hot_rk = repo_keys[0];
    const hot_dk = docs_keys[0];
    _ = try reg.queryDomain("repo", &hot_rk, &out_cont);
    _ = try reg.queryDomain("docs", &hot_dk, &out_cont);

    const heap_before = try vmstat.Snapshot.capture();
    const hit_iters: usize = 128;
    const ht0 = try vmstat.nowNs();
    for (0..hit_iters) |i| {
        if ((i & 1) == 0) {
            _ = try reg.queryDomain("repo", &hot_rk, &out_cont);
        } else {
            _ = try reg.queryDomain("docs", &hot_dk, &out_cont);
        }
    }
    const ht1 = try vmstat.nowNs();
    const st0 = try vmstat.nowNs();
    for (0..hit_iters) |i| {
        try reg.selectDefaultDomain(if ((i & 1) == 0) "docs" else "repo");
    }
    const st1 = try vmstat.nowNs();
    const heap_after = try vmstat.Snapshot.capture();

    // Live atomic `swapDomainPack` latency (zero-downtime double-buffered descriptor bank swap).
    const sw0 = try vmstat.nowNs();
    _ = try reg.swapDomainPack("docs", docs_path, false);
    const sw1 = try vmstat.nowNs();

    var infos: [ngram_nvme.MAX_DOMAIN_PACKS]ngram_nvme.DomainPackInfo = undefined;
    const pcount = reg.snapshotPacks(&infos);
    var total_entries: u64 = 0;
    for (infos[0..pcount]) |inf| total_entries += inf.total_entries;

    return .{
        .real_packs = use_real,
        .pack_count = pcount,
        .total_entries = total_entries,
        .wired_bytes = reg.totalWiredBytes(),
        .cold_p50_us = cold_p50_us,
        .cold_p99_us = cold_p99_us,
        .cache_hit_us = @as(f64, @floatFromInt(ht1 - ht0)) / (@as(f64, @floatFromInt(hit_iters)) * 1000.0),
        .select_default_ns = @as(f64, @floatFromInt(st1 - st0)) / @as(f64, @floatFromInt(hit_iters)),
        .swap_pack_us = @as(f64, @floatFromInt(sw1 - sw0)) / 1000.0,
        .hits_repo = hits_repo,
        .hits_docs = hits_docs,
        .steady_malloc_blocks = vmstat.heapDelta(heap_before, heap_after).blocks_in_use,
    };
}

pub fn runM65WithConfig(allocator: std.mem.Allocator, cfg: M65Config) !M65Report {
    const vm_before = try vmstat.Snapshot.capture();

    // Section 1: G14 Hardware VideoToolbox + Metal 4 Vision Ingress
    const vision_rows = try runM65VisionBench(allocator, cfg);

    // Section 2: R5 32K Retired q8 KV Tier
    const r5 = try runM65R5Bench(allocator, cfg);

    // Section 3: R8 PrefixCache + GPU CoW Tail + GDN Snapshot Clone
    const r8 = try runM65R8Bench(allocator, cfg);

    // Section 4a: C14 Continuous Batching (GQA + MoE q4)
    const c14_moe_rows = blk: {
        const td = try makeM6TempDir(allocator, "m65_c14_moe");
        defer {
            removeDirRecursiveBestEffort(allocator, td);
            allocator.free(td);
        }
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/c14_moe.amf", .{td}, 0);
        defer allocator.free(path);
        const mcfg: qwen3.ModelConfig = .{
            .arch = .qwen3_moe,
            .hidden_size = cfg.c14_moe_hidden,
            .num_hidden_layers = cfg.c14_moe_layers,
            .num_attention_heads = cfg.c14_moe_q_heads,
            .num_key_value_heads = cfg.c14_moe_kv_heads,
            .head_dim = cfg.c14_moe_head_dim,
            .intermediate_size = cfg.c14_moe_inter,
            .moe_intermediate_size = cfg.c14_moe_inter,
            .num_experts = cfg.c14_moe_num_experts,
            .num_experts_per_tok = cfg.c14_moe_top_k,
            .vocab_size = cfg.c14_moe_vocab,
            .max_position_embeddings = 512,
            .quant_bits = .q4,
            .tie_word_embeddings = false,
        };
        try writeSyntheticQwen3AmfFile(allocator, path, mcfg, 0xC1400E);
        var model = try qwen3.Qwen3Model.loadFromFile(allocator, path, mcfg, .{
            .max_seq_len = 256,
            .chunk_tokens = 256,
            .max_tree_nodes = 32,
            .verify_crcs = false,
            .enable_ane_predictor = false,
        });
        defer model.deinit(allocator);
        var rt = try qwen3.Qwen3BatchRuntime.init(allocator, &model, .{
            .max_slots = 8,
            .prefix_cache_chunks = 0,
        });
        defer rt.deinit(allocator);
        break :blk try runM65BatchSweep(allocator, rt.batchBackend(), cfg.c14_moe_vocab, cfg.c14_prefill_tokens, cfg.c14_decode_steps);
    };

    // Section 4b: C14 Continuous Batching (Hybrid GDN + QSA + MoE q4)
    const c14_hybrid_rows = blk: {
        var bundle = try graph.buildSynthQwen4Bundle(allocator, .{
            .hidden_size = cfg.c14_hybrid_hidden,
            .vocab_size = cfg.c14_hybrid_vocab,
            .num_attention_heads = cfg.c14_hybrid_q_heads,
            .num_key_value_heads = cfg.c14_hybrid_kv_heads,
            .head_dim = cfg.c14_hybrid_head_dim,
            .gdn_kh = cfg.c14_hybrid_gdn_kh,
            .gdn_vh = cfg.c14_hybrid_gdn_vh,
            .gdn_kd = cfg.c14_hybrid_gdn_kd,
            .gdn_vd = cfg.c14_hybrid_gdn_vd,
            .moe_inter = cfg.c14_hybrid_moe_inter,
            .shared_inter = cfg.c14_hybrid_moe_inter,
            .num_experts = cfg.c14_hybrid_num_experts,
            .top_k = cfg.c14_hybrid_top_k,
            .use_q4_experts = true,
        });
        defer bundle.deinit(allocator);
        var model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .chunk_tokens = 256,
            .max_tree_nodes = 32,
        });
        defer model.deinit(allocator);
        var rt = try graph.GraphBatchRuntime.init(allocator, &model, .{
            .max_slots = 8,
            .prefix_cache_chunks = 0,
        });
        defer rt.deinit(allocator);
        break :blk try runM65BatchSweep(allocator, rt.batchBackend(), cfg.c14_hybrid_vocab, cfg.c14_prefill_tokens, cfg.c14_decode_steps);
    };

    // Section 4c: C14 DomainNgramRegistry Multi-Pack Lookup & Atomic Swap
    const ngram = try runM65NgramBench(allocator, cfg);

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, cfg.swap_policy);

    return .{
        .vision_rows = vision_rows,
        .r5 = r5,
        .r8 = r8,
        .c14_moe_rows = c14_moe_rows,
        .c14_hybrid_rows = c14_hybrid_rows,
        .ngram = ngram,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM65(allocator: std.mem.Allocator) !M65Report {
    return runM65WithConfig(allocator, .{});
}

test "bytesMovedPerDispatch matches exact algorithmic traffic and validates shapes" {
    // q4 (2048, 2048), M=1: w = 2048*1024 = 2097152, sb = 2048*32*4 = 262144, x = 4096, y = 4096
    const q4_gemv = try bytesMovedPerDispatch(.{ .kind = .gemv_q4, .m = 1, .n = 2048, .k = 2048 });
    try std.testing.expectEqual(@as(u64, 2097152 + 262144 + 4096 + 4096), q4_gemv);

    // q3 (2048, 768), M=1: w = 2048*288 = 589824, sb = 2048*12*4 = 98304, x = 1536, y = 4096
    const q3_gemv = try bytesMovedPerDispatch(.{ .kind = .gemv_q3, .m = 1, .n = 2048, .k = 768 });
    try std.testing.expectEqual(@as(u64, 589824 + 98304 + 1536 + 4096), q3_gemv);

    // q4 (4096, 4096), M=16: w = 8388608, sb = 1048576, x = 16*4096*2 = 131072, y = 16*4096*2 = 131072
    const q4_gemm = try bytesMovedPerDispatch(.{ .kind = .gemm_q4, .m = 16, .n = 4096, .k = 4096 });
    try std.testing.expectEqual(@as(u64, 8388608 + 1048576 + 131072 + 131072), q4_gemm);

    try std.testing.expectError(error.InvalidConfig, bytesMovedPerDispatch(.{ .kind = .gemv_q4, .m = 2, .n = 64, .k = 64 }));
    try std.testing.expectError(error.ZeroDimension, bytesMovedPerDispatch(.{ .kind = .gemm_q3, .m = 0, .n = 64, .k = 64 }));
    try std.testing.expectError(error.UnalignedK, bytesMovedPerDispatch(.{ .kind = .gemv_q3, .m = 1, .n = 64, .k = 65 }));
}

test "CaseResult and S2Result compute decimal GB/s, bus %, and encode latencies accurately" {
    const r = CaseResult{
        .case = .{ .kind = .gemv_q4, .m = 1, .n = 2048, .k = 2048 },
        .bytes_per_dispatch = 2_400_000,
        .dispatches = 100,
        .weight_slots = 8,
        // 240,000,000 bytes in 2,500,000 ns => 96.0 GB/s (80.0% of 120 GB/s), 25.0 us/dispatch
        .elapsed_ns = 2_500_000,
    };
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), r.latencyUs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 96.0), r.effectiveBandwidthGbs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 80.0), r.busUtilizationPct(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 96.0), r.empiricalBusUtilPct(), 1e-6);

    const zero_snap = std.mem.zeroes(vmstat.Snapshot);
    const s2 = S2Result{
        .rounds = 1000,
        .dispatches_per_round = 32,
        .encode_ns = 16_000_000, // 16 us/round, 500 ns/dispatch
        .total_ns = 80_000_000, // 80 us/round
        .before = zero_snap,
        .after = zero_snap,
        .heap_delta = std.mem.zeroes(vmstat.HeapDelta),
    };
    try std.testing.expectApproxEqAbs(@as(f64, 16.0), s2.cpuEncodeUsPerRound(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 500.0), s2.cpuEncodeNsPerDispatch(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 80.0), s2.fullRoundUs(), 1e-6);
}

test "DEFAULT_CASES covers all 26 required M1 GEMV, GEMM, and C1 gemv_batch calibration shapes" {
    try std.testing.expectEqual(@as(usize, 26), DEFAULT_CASES.len);
    var batch_q4_mask: u32 = 0;
    var batch_q3_mask: u32 = 0;
    for (DEFAULT_CASES) |case| {
        const bytes = try bytesMovedPerDispatch(case);
        try std.testing.expect(bytes > 0);
        if (case.kind == .gemv_batch_q4) batch_q4_mask |= (@as(u32, 1) << @intCast(case.m));
        if (case.kind == .gemv_batch_q3) batch_q3_mask |= (@as(u32, 1) << @intCast(case.m));
    }
    const want_mask: u32 = (1 << 2) | (1 << 4) | (1 << 8) | (1 << 12) | (1 << 16);
    try std.testing.expectEqual(want_mask, batch_q4_mask);
    try std.testing.expectEqual(want_mask, batch_q3_mask);
}

test "runner smoke test exercises C9 kernels, Spike S2 ring, WiredArena and swap guard" {
    const gpa = std.testing.allocator;
    const smoke_cases = [_]Case{
        .{ .kind = .gemv_q4, .m = 1, .n = 64, .k = 128 },
        .{ .kind = .gemv_q3, .m = 1, .n = 64, .k = 128 },
        .{ .kind = .gemv_batch_q4, .m = 12, .n = 64, .k = 128 },
        .{ .kind = .gemv_batch_q3, .m = 16, .n = 64, .k = 128 },
        .{ .kind = .gemm_q4, .m = 16, .n = 64, .k = 128 },
        .{ .kind = .gemm_q3, .m = 16, .n = 64, .k = 128 },
    };

    var report = try run(gpa, .{
        .cases = &smoke_cases,
        .min_working_set_bytes = 0,
        .dvfs_warmup_batches = 0,
        .warmup_batches = 1,
        .gemv_timed_batches = 1,
        .gemv_dispatches_per_batch = 4,
        .gemm_timed_batches = 1,
        .gemm_dispatches_per_batch = 2,
        .s2_warmup_rounds = 4,
        .s2_rounds = 16,
        .s2_dispatches_per_round = 8,
        .timeout_ms = 5000,
    });
    defer report.deinit(gpa);

    try std.testing.expect(report.gpuName().len > 0);
    try std.testing.expect(report.arena_bytes > 0);
    try std.testing.expect(report.arena_bytes <= report.wired_budget_bytes);
    try std.testing.expectEqual(@as(usize, smoke_cases.len), report.results.len);
    for (report.results) |res| {
        try std.testing.expect(res.elapsed_ns > 0);
        try std.testing.expect(res.latencyUs() > 0.0);
        try std.testing.expect(res.effectiveBandwidthGbs() > 0.0);
        try std.testing.expect(res.weight_slots >= 1);
    }

    try std.testing.expectEqual(@as(u32, 16), report.s2.rounds);
    try std.testing.expectEqual(@as(u32, 8), report.s2.dispatches_per_round);
    try std.testing.expect(report.s2.encode_ns > 0);
    try std.testing.expect(report.s2.total_ns >= report.s2.encode_ns);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "gemv_q4") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "gemv_batch_q4") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "gemv_batch_q3") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "gemm_q3") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "s2.rounds") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "swap.status") != null);
}

test "runMoeBench verifies G3 M=1 and M=8 deduplicated expert bytes and bandwidth" {
    const gpa = std.testing.allocator;
    const cases = [_]MoeBenchCase{
        .{ .m = 1, .bits = .q3, .hidden_size = 128, .intermediate_size = 128, .num_experts = 16, .top_k = 4, .shared_pool = 4 },
        .{ .m = 8, .bits = .q3, .hidden_size = 128, .intermediate_size = 128, .num_experts = 16, .top_k = 4, .shared_pool = 6 },
    };
    var report = try runMoeBench(gpa, .{
        .cases = &cases,
        .dvfs_warmup_batches = 0,
        .warmup_batches = 1,
        .timed_batches = 2,
        .dispatches_per_batch = 2,
        .timeout_ms = 5000,
    });
    defer report.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 2), report.results.len);
    const m1 = report.results[0];
    const m8 = report.results[1];
    try std.testing.expectEqual(@as(u32, 4), m1.unique_experts);
    try std.testing.expect(m8.unique_experts <= 6);
    try std.testing.expect(m8.unique_experts < m8.case.m * m8.case.top_k);
    try std.testing.expect(m8.dedup_bytes < m8.naive_bytes);
    try std.testing.expect(m1.effectiveBandwidthGbs() > 0.0);
    try std.testing.expect(m8.effectiveBandwidthGbs() > 0.0);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "G3 MoE Deduplicated") != null);
}

test "runDecodeBenchFromFile measures real .amf greedy decode and linear layer scaling" {
    const gpa = std.testing.allocator;
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .vocab_size = 256,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const raw_path = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], ".zig-cache/tmp/{s}/tiny_moe.amf", .{tmp.sub_path});
    path_buf[raw_path.len] = 0;
    const amf_path: [:0]const u8 = path_buf[0..raw_path.len :0];

    try writeSyntheticQwen3AmfFile(gpa, amf_path, cfg, 42);

    const res = try runDecodeBenchFromFile(gpa, amf_path, cfg, .{
        .label = "tiny-moe-3bit",
        .scale_layers = 48,
        .prefill_tokens = 4,
        .warmup_steps = 1,
        .decode_steps = 4,
        .max_seq_len = 32,
        .verify_crcs = true,
    });
    try std.testing.expectEqual(@as(u32, 2), res.measured_layers);
    try std.testing.expectEqual(@as(u32, 48), res.scale_layers);
    try std.testing.expect(res.measuredMsPerTok() > 0.0);
    try std.testing.expect(res.extrapolatedMsPerTok() > res.measuredMsPerTok());
    try std.testing.expect(res.measured_bytes_per_tok > 0);
    try std.testing.expect(res.extrapolated_bytes_per_tok > res.measured_bytes_per_tok);
    try std.testing.expect(res.process_swap_passed);
}

test "denseBytesMovedPerDispatch and DEFAULT_M25_CASES cover all 16 FP16/BF16 shapes" {
    try std.testing.expectEqual(@as(usize, 16), DEFAULT_M25_CASES.len);
    // f16 (2048, 2048), M=1: w=2048*2048*2=8388608, x=4096, y=4096
    const f16_gemv = try denseBytesMovedPerDispatch(.{ .kind = .gemv_f16, .m = 1, .n = 2048, .k = 2048 });
    try std.testing.expectEqual(@as(u64, 8_388_608 + 4096 + 4096), f16_gemv);

    // bf16 (4096, 4096), M=16: w=33554432, x=131072, y=131072
    const bf16_gemm = try denseBytesMovedPerDispatch(.{ .kind = .gemm_bf16, .m = 16, .n = 4096, .k = 4096 });
    try std.testing.expectEqual(@as(u64, 33_554_432 + 131_072 + 131_072), bf16_gemm);

    for (DEFAULT_M25_CASES) |case| {
        const bytes = try denseBytesMovedPerDispatch(case);
        try std.testing.expect(bytes > 0);
    }
    try std.testing.expectError(error.InvalidConfig, denseBytesMovedPerDispatch(.{ .kind = .gemv_bf16, .m = 2, .n = 64, .k = 64 }));
    try std.testing.expectError(error.ZeroDimension, denseBytesMovedPerDispatch(.{ .kind = .gemm_f16, .m = 0, .n = 64, .k = 64 }));
}

test "runDenseBench and synthetic BF16 decode smoke test exercise M2.5 pipelines without swap" {
    const gpa = std.testing.allocator;
    const smoke_cases = [_]DenseCase{
        .{ .kind = .gemv_f16, .m = 1, .n = 64, .k = 128 },
        .{ .kind = .gemv_bf16, .m = 1, .n = 64, .k = 128 },
        .{ .kind = .gemm_f16, .m = 16, .n = 64, .k = 128 },
        .{ .kind = .gemm_bf16, .m = 16, .n = 64, .k = 128 },
    };
    var report = try runDenseBench(gpa, .{
        .cases = &smoke_cases,
        .min_working_set_bytes = 0,
        .dvfs_warmup_batches = 0,
        .warmup_batches = 1,
        .gemv_timed_batches = 1,
        .gemv_dispatches_per_batch = 4,
        .gemm_timed_batches = 1,
        .gemm_dispatches_per_batch = 2,
        .timeout_ms = 5000,
    });
    defer report.deinit(gpa);

    try std.testing.expectEqual(@as(usize, smoke_cases.len), report.results.len);
    for (report.results) |res| {
        try std.testing.expect(res.elapsed_ns > 0);
        try std.testing.expect(res.effectiveBandwidthGbs() > 0.0);
        try std.testing.expect(res.effectiveTflops() > 0.0);
    }
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "gemv_bf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "gemm_f16") != null);

    // Synthetic BF16 tied-embedding Qwen3 decode bench round-trip
    const bf16_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = null,
        .default_float_dtype = .bf16,
        .vocab_size = 256,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 384,
        .tie_word_embeddings = true,
    };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const raw_path = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], ".zig-cache/tmp/{s}/tiny_bf16.amf", .{tmp.sub_path});
    path_buf[raw_path.len] = 0;
    const amf_path: [:0]const u8 = path_buf[0..raw_path.len :0];

    try writeSyntheticQwen3AmfFile(gpa, amf_path, bf16_cfg, 600);
    const dec = try runDecodeBenchFromFile(gpa, amf_path, bf16_cfg, .{
        .label = "tiny-bf16",
        .scale_layers = 28,
        .prefill_tokens = 4,
        .warmup_steps = 1,
        .decode_steps = 4,
        .max_seq_len = 32,
        .verify_crcs = true,
    });
    try std.testing.expectEqualStrings("bf16", dec.precisionLabel());
    try std.testing.expect(dec.measuredMsPerTok() > 0.0);
    try std.testing.expect(dec.process_swap_passed);
}

test "runM3WithConfig exercises Spike S4, Spike S5, L1 SAM latency, and synthetic E2E spec decode" {
    const gpa = std.testing.allocator;
    const s5_ms = [_]u32{ 1, 4 };
    var report = try runM3WithConfig(gpa, .{
        .s4 = .{
            .handoff_c = 64,
            .handoff_s = 32,
            .handoff_warmup_iters = 1,
            .handoff_timed_iters = 3,
            .draft_hidden = 128,
            .draft_layers = 1,
            .draft_batch = 32,
            .draft_warmup_iters = 1,
            .draft_timed_iters = 3,
            .gpu_dispatches_per_batch = 2,
            .stream_hidden = 128,
            .stream_layers = 1,
            .stream_spatial = 32,
            .gpu_gemv_n = 128,
            .gpu_gemv_k = 128,
            .min_working_set_bytes = 0,
            .contention_warmup_batches = 1,
            .contention_timed_batches = 2,
            .contention_dispatches_per_batch = 2,
            .timeout_ms = 10_000,
        },
        .s5 = .{
            .bits = .q3,
            .num_experts = 16,
            .top_k = 4,
            .hidden_size = 128,
            .intermediate_size = 128,
            .m_values = &s5_ms,
            .num_routing_banks = 4,
            .min_working_set_bytes = 0,
            .dvfs_warmup_batches = 0,
            .warmup_batches = 1,
            .timed_batches = 2,
            .dispatches_per_batch = 2,
            .timeout_ms = 10_000,
        },
        .sam_context_tokens = 2048,
        .sam_queries = 500,
        .synth_gen_tokens = 6,
    });
    defer report.deinit(gpa);

    try std.testing.expect(report.sam.query_active_us < 50.0);
    try std.testing.expect(report.sam.seed_hits > 0);
    try std.testing.expect(report.synth_spec.lossless_match);
    try std.testing.expect(report.synth_spec.process_swap_passed);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "Spike S4 CoreML ANE") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "Spike S5 Unique Active Experts") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "L1 Suffix Automaton Latency") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "spec_synth.lossless_match") != null);
}

test "runM4WithConfig exercises Spike S3, Spike S6, A2, A1/G6 hybrid prefill, cold NVMe decode and D4 small draft" {
    const gpa = std.testing.allocator;
    const s3_blobs = [_]usize{64 * 1024};
    const s3_qds = [_]usize{ 1, 2 };
    const s3_workers = [_]usize{2};
    const hyb_lens = [_]u32{128};

    var report = try runM4WithConfig(gpa, .{
        .s3 = .{
            .temp_dir = null,
            .file_bytes = 512 * 1024,
            .blob_sizes = &s3_blobs,
            .queue_depths = &s3_qds,
            .pread_workers = &s3_workers,
            .io_policies = &.{.important},
            .warmup_reads = 2,
            .timed_reads = 4,
            .require_zero_swap = true,
            .timeout_ms = 10_000,
        },
        .s6 = .{
            .hidden_size = 128,
            .num_q_heads = 4,
            .num_kv_heads = 2,
            .head_dim = 64,
            .chunk_tokens = 64,
            .buckets = .{ 64, 128, 256, 512 },
            .moe_intermediate_size = 128,
            .num_experts = 8,
            .top_k = 2,
            .moe_bits = .q3,
            .wavefront_chunks = 2,
            .wavefront_layers = 2,
            .gpu_attn_tile = 32,
            .precision_sample_rows = 4,
            .warmup_iters = 1,
            .timed_iters = 2,
            .timeout_ms = 10_000,
        },
        .a2 = .{
            .num_layers = 4,
            .num_experts = 16,
            .hidden_size = 128,
            .top_k = 4,
            .lookahead_layers = 2,
            .batch_tokens = 1,
            .warmup_iters = 1,
            .timed_iters = 4,
        },
        .hybrid_prompt_lens = &hyb_lens,
        .hybrid_chunk_tokens = 64,
        .hybrid_hidden_size = 128,
        .hybrid_num_layers = 2,
        .hybrid_num_q_heads = 4,
        .hybrid_num_kv_heads = 2,
        .hybrid_head_dim = 64,
        .hybrid_moe_intermediate = 128,
        .hybrid_num_experts = 8,
        .hybrid_top_k = 2,
        .hybrid_timed_iters = 1,
        .cold_temp_dir = null,
        .cold_gen_tokens = 4,
        .d4_gen_tokens = 4,
    });
    defer report.deinit(gpa);

    try vmstat.checkProcessNoSwap(report.s3.vm_before, report.s3.vm_after);
    try std.testing.expect(report.cold_synth.bit_exact);
    try std.testing.expect(report.cold_synth.cold_wired_bytes < report.cold_synth.hot_wired_bytes);
    try std.testing.expect(report.d4_synth.lossless_match);
    try std.testing.expectEqual(@as(usize, 1), report.hybrid_prefill.results.len);
    try std.testing.expect(report.hybrid_prefill.results[0].all_outputs_zero_copy);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "Spike S3 NVMe Direct-I/O Sweep") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "Spike S6 Hybrid ANE/GPU Wavefront Prefill") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "A2 ANE Cross-Layer MoE Expert Predictor") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "cold_synth.bit_exact_vs_hot") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "d4_synth.lossless_match") != null);
}

test "runM45WithConfig exercises C13 concurrent GPU+SME2 bus gate, ldnt1b L2 preservation and router calibration" {
    const gpa = std.testing.allocator;
    const report = try runM45WithConfig(gpa, .{
        .run_full_s7 = false,
        .gpu_n = 256,
        .gpu_k = 256,
        .gpu_min_working_bytes = 0,
        .gpu_warmup_batches = 1,
        .gpu_timed_batches = 3,
        .gpu_dispatches_per_batch = 4,
        .sme_l2_m = 8,
        .sme_l2_n = 128,
        .sme_l2_k = 128,
        .sme_dram_m = 1,
        .sme_dram_n = 128,
        .sme_dram_k = 128,
        .sme_dram_min_working_bytes = 0,
        .l2_pres_hot_m = 8,
        .l2_pres_hot_n = 64,
        .l2_pres_hot_k = 128,
        .l2_pres_cold_h = 128,
        .l2_pres_cold_inter = 64,
        .l2_pres_cold_experts = 2,
        .l2_pres_reps = 2,
        .router_layers = 4,
        .router_experts = 16,
        .router_top_k = 2,
        .router_hidden = 128,
        .router_moe_inter = 64,
        .router_vocab = 64,
        .router_reps = 3,
        .timeout_ms = 10_000,
    });

    for (report.bus_rows) |row| {
        try std.testing.expect(row.gpu_solo_gbs > 0.0);
        try std.testing.expect(row.gpu_conc_gbs > 0.0);
        try std.testing.expect(row.sme_solo_us > 0.0);
    }
    try std.testing.expect(report.ldnt_l2.hot_baseline_us > 0.0);
    try std.testing.expect(report.ldnt_l2.cold_swiglu_ldnt1_us > 0.0);
    for (report.router_cal) |rc| {
        try std.testing.expect(rc.gpu_us > 0.0);
        try std.testing.expect(rc.sme2_us > 0.0);
        try std.testing.expect(rc.topk_agreement >= 0.90);
    }
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "C13 Concurrent Metal 4 GPU + CPU SME2") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "ldnt_l2.hot_after_ldnt1_us") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "router_cal.bank_kib") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m45.swap.status") != null);
}

test "runM5WithConfig exercises G13 q2/hetero-MoE, C6 F_NOCACHE ngram, D8 PEARL and C7/C8 kqueue server" {
    const gpa = std.testing.allocator;
    const smoke_q2 = [_]Case{
        .{ .kind = .gemv_q2, .m = 1, .n = 64, .k = 128 },
        .{ .kind = .gemm_q2, .m = 16, .n = 64, .k = 128 },
    };
    var report = try runM5WithConfig(gpa, .{
        .q2_cases = &smoke_q2,
        .q2_min_working_set_bytes = 0,
        .q2_warmup_batches = 1,
        .q2_gemv_timed_batches = 1,
        .q2_gemv_dispatches_per_batch = 4,
        .q2_gemm_timed_batches = 1,
        .q2_gemm_dispatches_per_batch = 2,
        .hetero_moe_hidden = 128,
        .hetero_moe_inter = 128,
        .hetero_moe_experts = 16,
        .hetero_moe_top_k = 4,
        .hetero_moe_shared_m8 = 8,
        .hetero_moe_warmup_batches = 1,
        .hetero_moe_timed_batches = 2,
        .hetero_moe_dispatches_per_batch = 2,
        .ngram_temp_dir = null,
        .ngram_buckets = 16,
        .ngram_entries_per_bucket = 2,
        .ngram_cache_pages = 4,
        .ngram_cold_queries = 8,
        .ngram_cache_queries = 16,
        .pearl_layers = 2,
        .pearl_hidden = 128,
        .pearl_inter = 256,
        .pearl_vocab = 64,
        .pearl_gen_tokens = 10,
        .server_health_iters = 8,
        .server_steady_iters = 4,
        .server_concurrent_clients = 4,
        .server_tokens_per_req = 8,
        .timeout_ms = 10_000,
    });
    defer report.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 2), report.q2_cases.len);
    for (report.q2_cases) |c| try std.testing.expect(c.effectiveBandwidthGbs() > 0.0);
    // Heterogeneous {q2,q3,q4} MoE uses strictly fewer bytes than uniform q4 at both M=1 and M=8.
    try std.testing.expect(report.hetero_moe_rows[3].vs_q4_bytes_pct < -20.0);
    try std.testing.expectEqual(@as(u32, 3), report.hetero_moe_rows[3].active_buckets);
    try std.testing.expect(report.hetero_moe_rows[7].vs_q4_bytes_pct < -20.0);
    try std.testing.expect(report.ngram.seed_hits > 0);
    try std.testing.expect(report.ngram.nvme_reads > 0);
    try std.testing.expect(report.pearl.has_own_queue);
    try std.testing.expect(report.pearl.bit_exact_off);
    try std.testing.expect(report.pearl.bit_exact_on);
    try std.testing.expect(report.pearl.pearl_rounds > 0);
    try std.testing.expect(report.server.all_ok);
    try std.testing.expectEqual(@as(i64, 0), report.server.steady_malloc_blocks_delta);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "gemv_q2") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "hetero_q2_q3_q4") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "ngram.cold_nvme_p50_us") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "pearl_synth.bit_exact_on") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "server.steady_malloc_blocks") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m5.swap.status") != null);
}

test "runM6WithConfig exercises G8/G9/G10/G7, C10 PLE, scale-qwen4-512e+MTP, D12 SelfSpecRecurrent and D13 cpu_sme2" {
    const gpa = std.testing.allocator;
    const report = try runM6WithConfig(gpa, .{
        .gdn_k_heads = 2,
        .gdn_v_heads = 4,
        .gdn_head_k = 64,
        .gdn_head_v = 64,
        .gdn_prefill_seq = 32,
        .gdn_reps = 4,
        .qsa_q_heads = 4,
        .qsa_kv_heads = 2,
        .qsa_head_dim = 64,
        .qsa_block_size = 16,
        .qsa_top_k_blocks = 2,
        .qsa_full_kv_len = 64,
        .qsa_swa_kv_len = 64,
        .qsa_reps = 4,
        .gr_hidden = 128,
        .gr_reps = 4,
        .moe512_num_experts = 512,
        .moe512_top_k = 10,
        .moe512_hidden = 128,
        .moe512_inter = 64,
        .moe512_shared_inter = 64,
        .moe512_reps = 2,
        .ple_num_shards = 4,
        .ple_rows_per_shard = 64,
        .ple_embed_dim = 64,
        .ple_cache_pages = 4,
        .ple_cold_queries = 6,
        .ple_hit_queries = 8,
        .ple_loop_steps = 4,
        .qwen4_hidden = 64,
        .qwen4_vocab = 128,
        .qwen4_moe_inter = 64,
        .qwen4_shared_inter = 64,
        .qwen4_num_experts = 512,
        .qwen4_top_k = 10,
        .qwen4_cold_per_layer = 16,
        .qwen4_ple_shards = 4,
        .qwen4_ple_rows = 64,
        .qwen4_gen_tokens = 6,
        .loop_hidden = 64,
        .loop_inter = 128,
        .loop_vocab = 128,
        .loop_num_layers = 4,
        .loop_num_heads = 2,
        .loop_num_kv_heads = 1,
        .loop_head_dim = 64,
        .loop_use_q4 = true,
        .loop_serial_steps = 3,
        .loop_batch_reps = 2,
        .loop_spec_tokens = 6,
        .d13_scale_down = 8,
        .d13_iters = 3,
        .d13_warmups = 1,
        .timeout_ms = 10_000,
    });

    try std.testing.expect(report.ops.gdn_stmp_isolated);
    try std.testing.expect(report.ops.gdn_decode_us > 0.0);
    try std.testing.expect(report.ops.qsa_full512_r0_us > 0.0);
    try std.testing.expect(report.ops.qsa_full512_reuse_us > 0.0);
    try std.testing.expect(report.ops.moe512_m1_unique == 10);
    try std.testing.expect(report.ple.r0_nvme_reads > 0);
    try std.testing.expectEqual(@as(u64, 0), report.ple.r_ge1_nvme_reads);
    try std.testing.expect(report.scale_qwen4.bit_exact_mtp);
    try std.testing.expectEqual(@as(u64, 0), report.scale_qwen4.ple_r_ge1_nvme_reads);
    for (report.self_spec.rows) |row| {
        try std.testing.expect(row.bit_exact);
        try std.testing.expect(row.serial_tok_per_s > 0.0);
    }
    for (report.d13_rows) |row| {
        try std.testing.expect(row.sme2_us > 0.0);
        try std.testing.expect(row.gpu_us > 0.0);
    }
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "g8.gdn.stmp_isolated") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "c10.ple.loop_r_ge1_nvme_reads") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "qwen4_512e.mtp_bit_exact_t0") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "D12 SelfSpecRecurrent Sweep") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "D13 Placement.cpu_sme2 vs .gpu") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m6.swap.status") != null);
}

test "runM65WithConfig exercises G14 vision, R5 q8 KV, R8 PrefixCache+GDN clone, and C14 batch+ngram" {
    const gpa = std.testing.allocator;
    const report = try runM65WithConfig(gpa, .{
        .vision_width = 112,
        .vision_height = 112,
        .vision_patch_size = 14,
        .vision_spatial_merge = 2,
        .vision_hidden = 128,
        .vision_frames = 2,
        .vision_reps = 2,
        .r5_q_heads = 8,
        .r5_kv_heads = 2,
        .r5_head_dim = 64,
        .r5_chunk_tokens = 64,
        .r5_total_chunks = 6,
        .r5_active_chunks = 2,
        .r5_tree_nodes = 4,
        .r5_reps = 2,
        .r8_layers = 2,
        .r8_hidden = 64,
        .r8_q_heads = 4,
        .r8_kv_heads = 2,
        .r8_head_dim = 64,
        .r8_inter = 128,
        .r8_vocab = 64,
        .r8_chunk_tokens = 64,
        .r8_prefix_exact_tokens = 128,
        .r8_prefix_partial_tokens = 150,
        .r8_suffix_tokens = 8,
        .r8_max_slots = 4,
        .r8_gdn_layers = 4,
        .r8_gdn_k_heads = 2,
        .r8_gdn_v_heads = 4,
        .r8_gdn_head_k = 64,
        .r8_gdn_head_v = 64,
        .r8_gdn_reps = 2,
        .c14_moe_layers = 2,
        .c14_moe_hidden = 64,
        .c14_moe_q_heads = 4,
        .c14_moe_kv_heads = 2,
        .c14_moe_head_dim = 64,
        .c14_moe_num_experts = 8,
        .c14_moe_top_k = 2,
        .c14_moe_inter = 64,
        .c14_moe_vocab = 64,
        .c14_hybrid_hidden = 64,
        .c14_hybrid_q_heads = 2,
        .c14_hybrid_kv_heads = 1,
        .c14_hybrid_head_dim = 64,
        .c14_hybrid_gdn_kh = 2,
        .c14_hybrid_gdn_vh = 2,
        .c14_hybrid_gdn_kd = 32,
        .c14_hybrid_gdn_vd = 32,
        .c14_hybrid_moe_inter = 64,
        .c14_hybrid_num_experts = 8,
        .c14_hybrid_top_k = 2,
        .c14_hybrid_vocab = 64,
        .c14_prefill_tokens = 8,
        .c14_decode_steps = 3,
        .c14_ngram_queries = 4,
        .use_synthetic_ngram_packs = true,
        .timeout_ms = 10_000,
    });

    for (report.vision_rows) |row| {
        try std.testing.expect(row.all_zero_copy);
        try std.testing.expect(row.all_page_aligned);
        try std.testing.expect(row.fps > 0.0);
    }
    try std.testing.expect(report.r5.wired_bytes_saved_per_layer > 0);
    try std.testing.expect(report.r5.decode_max_abs_err < 0.02);
    try std.testing.expect(report.r5.tree_max_abs_err < 0.02);
    try std.testing.expectEqual(@as(u32, 128), report.r8.matched_exact_tokens);
    try std.testing.expectEqual(@as(u64, 0), report.r8.exact_cow_copies);
    try std.testing.expectEqual(@as(u32, 150), report.r8.matched_partial_tokens);
    try std.testing.expect(report.r8.partial_cow_copies > 0);
    try std.testing.expect(report.r8.partial_bit_exact);
    try std.testing.expect(report.r8.gdn_clone_bit_exact);
    for (report.c14_moe_rows) |row| {
        try std.testing.expect(row.agg_tok_s > 0.0);
    }
    for (report.c14_hybrid_rows) |row| {
        try std.testing.expect(row.agg_tok_s > 0.0);
    }
    try std.testing.expectEqual(@as(usize, 2), report.ngram.pack_count);
    try std.testing.expect(report.ngram.hits_repo > 0);
    try std.testing.expect(report.ngram.hits_docs > 0);
    try std.testing.expect(report.ngram.steady_malloc_blocks <= 0);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "vt_hevc_nv12") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "r5.wired_saved_per_layer") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "r8.gdn_snapshot_clone") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "ngram.atomic_swap_pack_us") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m65.swap.status") != null);
}

// ===========================================================================
// Milestone M6.8: `aminfer bench-m68` Suite
// (G16 Canary/Apple10, G15 Wide Prefill & Tail Pruning, R9 Aliasing & Live RAM,
//  C15 Serving QoS Ledger & ChatML Message-Boundary PrefixCache)
// ===========================================================================

pub const M68Config = struct {
    /// Use real local `<models_dir>/amf/*.amf` checkpoints when present
    /// (resolved via `--models-dir` or `AMINFER_MODELS_DIR`).
    /// Unit tests set `false` for fast synthetic execution.
    use_real_checkpoints: bool = true,
    models_dir: ?[]const u8 = null,
    /// Prompt lengths for small `0.6B` checkpoints (`512` and `2048` by default).
    small_prompt_short: u32 = 512,
    small_prompt_long: u32 = 2048,
    /// Prompt length for large checkpoints (`14B`, `30B-A3B`) and synthetic `qwen4_exp`.
    large_prompt_tokens: u32 = 512,
    /// Long-context background prefill tokens for C15 QoS collision benchmark (`10,240` crosses the `8K` adaptive narrow threshold).
    qos_bg_prefill_tokens: u32 = 10240,
    /// Decode tokens generated per active decode slot during C15 QoS collision.
    qos_decode_steps: u32 = 32,
    /// Number of tokens generated in EAGLE-3 wide-prefill speculative verification.
    eagle3_gen_tokens: u32 = 16,
    /// Synthetic fallback sizes (used when `use_real_checkpoints == false`).
    synth_hidden: u32 = 128,
    synth_layers: u32 = 2,
    synth_vocab: u32 = 128,
    synth_qwen4_experts: u32 = 512,
    synth_qwen4_top_k: u32 = 10,
    timeout_ms: u64 = 60_000,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M68G16Report = struct {
    supports_apple10: bool,
    prefill_matmul_backend: []const u8,
    canary_cold_elapsed_us: f64,
    canary_warm_inbuf_elapsed_us: f64,
    max_abs_err_f16: f32,
    max_abs_err_bf16: f32,
    max_abs_err_q4: f32,
    corrupted_slice_rejected: bool,
};

pub const M68PrefillRow = struct {
    label_buf: [32]u8 = @splat(0),
    label_len: usize = 0,
    prompt_tokens: u32 = 0,
    real_checkpoint: bool = false,
    present: bool = false,
    tree64_ms: f64 = 0.0,
    wide_noprune_ms: f64 = 0.0,
    wide_ms: f64 = 0.0,
    speedup_vs_tree64: f64 = 0.0,
    wide_tok_per_s: f64 = 0.0,
    max_logit_diff: f32 = 0.0,
    greedy_match: bool = false,
    aliased_saved_bytes: usize = 0,
    wired_bytes: u64 = 0,
    canary_us: f64 = 0.0,

    pub fn label(self: *const M68PrefillRow) []const u8 {
        return self.label_buf[0..self.label_len];
    }

    fn initLabel(name: []const u8) struct { buf: [32]u8, len: usize } {
        var b: [32]u8 = @splat(0);
        const n = @min(name.len, b.len);
        @memcpy(b[0..n], name[0..n]);
        return .{ .buf = b, .len = n };
    }
};

pub const M68Eagle3WideReport = struct {
    present: bool = false,
    prompt_tokens: u32 = 0,
    wide_prefill_ms: f64 = 0.0,
    spec_tokens: u32 = 0,
    spec_tok_per_s: f64 = 0.0,
    mean_accept: f64 = 0.0,
    aliased_saved_bytes: usize = 0,
    cold_experts_per_layer: u32 = 0,
    wired_bytes: u64 = 0,
    greedy_match_vs_tree64: bool = false,
    steady_malloc_blocks: i64 = 0,
};

pub const M68QosStats = struct {
    decode_tpot_p50_ms: f64 = 0.0,
    decode_tpot_p99_ms: f64 = 0.0,
    bg_prefill_ttft_ms: f64 = 0.0,
    narrowed_prefill_chunks: u64 = 0,
    qos_decode_steps: u64 = 0,
    qos_prefill_steps: u64 = 0,
    decode_samples: usize = 0,
};

pub const M68C15Report = struct {
    real_checkpoint: bool = false,
    bg_prefill_tokens: u32 = 0,
    qos_off: M68QosStats = .{},
    qos_on: M68QosStats = .{},
    boundary_prompt_tokens: u32 = 0,
    boundary_token_pos: u32 = 0,
    boundary_off_hit_tokens: u32 = 0,
    boundary_on_hit_tokens: u32 = 0,
    boundary_off_ttft_ms: f64 = 0.0,
    boundary_on_ttft_ms: f64 = 0.0,
    boundary_hits: u64 = 0,
    boundary_greedy_match: bool = false,
    evict_first_evictions: u64 = 0,
    canonical_survived: bool = false,
};

pub const M68R9Report = struct {
    live_reclaimable_mib: u64 = 0,
    free_mib: u64 = 0,
    speculative_mib: u64 = 0,
    purgeable_mib: u64 = 0,
    external_mib: u64 = 0,
    inactive_mib: u64 = 0,
    internal_mib: u64 = 0,
    compressor_mib: u64 = 0,
    wired_mib: u64 = 0,
    soft_requested_chunks: u32 = 0,
    soft_granted_chunks: u32 = 0,
    soft_cache_scaled_down: bool = false,
    strict_rejected: bool = false,
};

pub const M68_MAX_PREFILL_ROWS = 7;

pub const M68Report = struct {
    g16: M68G16Report,
    prefill_rows: [M68_MAX_PREFILL_ROWS]M68PrefillRow,
    prefill_row_count: usize,
    eagle3: M68Eagle3WideReport,
    c15: M68C15Report,
    r9: M68R9Report,
    infer_swapouts_delta: u64 = 0,
    infer_pageouts_delta: u64 = 0,
    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn write(self: *const M68Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\=== M6.8 G16 Startup .metallib Numerical Canary & Apple10 (NAX) Probe ===
            \\g16.supports_apple10             {s}
            \\g16.prefill_matmul_backend       {s}
            \\g16.canary_cold_elapsed_us       {d:.1}
            \\g16.canary_warm_inbuf_elapsed_us {d:.1}
            \\g16.canary_max_abs_err           f16={d:.6} bf16={d:.6} q4={d:.6}
            \\g16.corrupted_slice_rejected     {s}
            \\
            \\=== M6.8 G15+R9 Wide-Chunk GPU Prefill, prompt_tail Pruning & Scratch Aliasing A/B ===
            \\model                 toks  real  tree64_ms  wide_nop_ms  wide_ms    speedup  wide_tok_s  max_diff  greedy  alias_mib  wired_mib
            \\
        , .{
            if (self.g16.supports_apple10) "yes" else "no",
            self.g16.prefill_matmul_backend,
            self.g16.canary_cold_elapsed_us,
            self.g16.canary_warm_inbuf_elapsed_us,
            self.g16.max_abs_err_f16,
            self.g16.max_abs_err_bf16,
            self.g16.max_abs_err_q4,
            if (self.g16.corrupted_slice_rejected) "yes" else "no",
        });

        for (self.prefill_rows[0..self.prefill_row_count]) |row| {
            if (!row.present) continue;
            try out.print(
                "{s:<21} {d:<5} {s:<5} {d:<10.2} {d:<12.2} {d:<10.2} {d:<7.2}x {d:<11.1} {d:<9.5} {s:<7} {d:<10.2} {d}\n",
                .{
                    row.label(),
                    row.prompt_tokens,
                    if (row.real_checkpoint) "yes" else "no",
                    row.tree64_ms,
                    row.wide_noprune_ms,
                    row.wide_ms,
                    row.speedup_vs_tree64,
                    row.wide_tok_per_s,
                    row.max_logit_diff,
                    if (row.greedy_match) "yes" else "no",
                    @as(f64, @floatFromInt(row.aliased_saved_bytes)) / (1024.0 * 1024.0),
                    row.wired_bytes >> 20,
                },
            );
        }

        if (self.eagle3.present) {
            try out.print(
                \\g15.eagle3_wide_spec             prompt={d} wide_prefill_ms={d:.2} spec_tokens={d} spec_tok_s={d:.2} mean_accept={d:.2} alias_mib={d:.2} cold_exp={d} wired_mib={d} greedy_match={s} malloc_blk={d}
                \\
            , .{
                self.eagle3.prompt_tokens,
                self.eagle3.wide_prefill_ms,
                self.eagle3.spec_tokens,
                self.eagle3.spec_tok_per_s,
                self.eagle3.mean_accept,
                @as(f64, @floatFromInt(self.eagle3.aliased_saved_bytes)) / (1024.0 * 1024.0),
                self.eagle3.cold_experts_per_layer,
                self.eagle3.wired_bytes >> 20,
                if (self.eagle3.greedy_match_vs_tree64) "yes" else "no",
                self.eagle3.steady_malloc_blocks,
            });
        }

        const p99_red: f64 = if (self.c15.qos_on.decode_tpot_p99_ms > 0.0)
            self.c15.qos_off.decode_tpot_p99_ms / self.c15.qos_on.decode_tpot_p99_ms
        else
            0.0;
        const ttft_sp: f64 = if (self.c15.boundary_on_ttft_ms > 0.0)
            self.c15.boundary_off_ttft_ms / self.c15.boundary_on_ttft_ms
        else
            0.0;
        try out.print(
            \\
            \\=== M6.8 C15 Concurrent Serving QoS & Multi-Turn ChatML Message-Boundary PrefixCache ===
            \\c15.workload                     real={s} bg_prefill_tokens={d}
            \\c15.qos_off                      decode_tpot_p50_ms={d:.2} decode_tpot_p99_ms={d:.2} bg_prefill_ttft_ms={d:.1} narrowed_chunks={d} qos_steps=d:{d}/p:{d} samples={d}
            \\c15.qos_on                       decode_tpot_p50_ms={d:.2} decode_tpot_p99_ms={d:.2} bg_prefill_ttft_ms={d:.1} narrowed_chunks={d} qos_steps=d:{d}/p:{d} samples={d} decode_share=0.50
            \\c15.qos_p99_ratio                {d:.2}x (qos_off_p99 / qos_on_p99)
            \\c15.boundary_off                 hit_tokens={d}/{d} boundary_pos={d} ttft_ms={d:.2}
            \\c15.boundary_on                  hit_tokens={d}/{d} boundary_pos={d} ttft_ms={d:.2} ttft_speedup={d:.2}x boundary_hits={d} greedy_match={s}
            \\c15.evict_first                  evictions={d} canonical_512_survived={s}
            \\
        , .{
            if (self.c15.real_checkpoint) "yes" else "no",
            self.c15.bg_prefill_tokens,
            self.c15.qos_off.decode_tpot_p50_ms,
            self.c15.qos_off.decode_tpot_p99_ms,
            self.c15.qos_off.bg_prefill_ttft_ms,
            self.c15.qos_off.narrowed_prefill_chunks,
            self.c15.qos_off.qos_decode_steps,
            self.c15.qos_off.qos_prefill_steps,
            self.c15.qos_off.decode_samples,
            self.c15.qos_on.decode_tpot_p50_ms,
            self.c15.qos_on.decode_tpot_p99_ms,
            self.c15.qos_on.bg_prefill_ttft_ms,
            self.c15.qos_on.narrowed_prefill_chunks,
            self.c15.qos_on.qos_decode_steps,
            self.c15.qos_on.qos_prefill_steps,
            self.c15.qos_on.decode_samples,
            p99_red,
            self.c15.boundary_off_hit_tokens,
            self.c15.boundary_prompt_tokens,
            self.c15.boundary_token_pos,
            self.c15.boundary_off_ttft_ms,
            self.c15.boundary_on_hit_tokens,
            self.c15.boundary_prompt_tokens,
            self.c15.boundary_token_pos,
            self.c15.boundary_on_ttft_ms,
            ttft_sp,
            self.c15.boundary_hits,
            if (self.c15.boundary_greedy_match) "yes" else "no",
            self.c15.evict_first_evictions,
            if (self.c15.canonical_survived) "yes" else "no",
        });
        try out.print(
            \\
            \\=== M6.8 R9 Live Non-Anonymous RAM Admission & Soft Cache Auto-Sizing ===
            \\r9.live_reclaimable_mib          {d} (free={d}, speculative={d}, purgeable={d}, external={d}; excluded: inactive={d}, internal={d}, compressor={d}, wired={d})
            \\r9.soft_cache_autosize           requested_chunks={d} -> granted_chunks={d} cache_scaled_down={s}
            \\r9.strict_live_ram_rejected      {s}
            \\m68.swap.status                  infer_swapouts_delta={d} infer_pageouts_delta={d} total_swapouts_delta={d} total_pageouts_delta={d}
            \\
        , .{
            self.r9.live_reclaimable_mib,
            self.r9.free_mib,
            self.r9.speculative_mib,
            self.r9.purgeable_mib,
            self.r9.external_mib,
            self.r9.inactive_mib,
            self.r9.internal_mib,
            self.r9.compressor_mib,
            self.r9.wired_mib,
            self.r9.soft_requested_chunks,
            self.r9.soft_granted_chunks,
            if (self.r9.soft_cache_scaled_down) "yes" else "no",
            if (self.r9.strict_rejected) "yes" else "no",
            self.infer_swapouts_delta,
            self.infer_pageouts_delta,
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

fn posixFileExists(path: [:0]const u8) bool {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return false;
    _ = std.c.close(fd);
    return true;
}

fn readPosixFileAlloc(allocator: std.mem.Allocator, path: [:0]const u8, max_bytes: usize) ![]u8 {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);

    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.ReadFailed;
    const size: usize = @intCast(st.size);
    if (size > max_bytes) return error.FileTooBig;

    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    var filled: usize = 0;
    while (filled < size) {
        const n = std.c.read(fd, buf.ptr + filled, size - filled);
        if (n <= 0) return error.ReadFailed;
        filled += @intCast(n);
    }
    return buf;
}

fn runM68G16Bench() !M68G16Report {
    var device = try metal.Device.open();
    defer device.close();
    const info = try device.info();
    const backend = dequant.selectPrefillMatmulBackend(info);
    const backend_label: []const u8 = switch (backend) {
        .simdgroup_apple9 => "simdgroup_apple9",
        .nax_apple10_reserved => "nax_apple10_reserved",
    };
    const lib = try metal.Library.openEmbedded(device);
    defer lib.close();
    const dq_pipes = try dequant.DequantPipelines.init(device, lib);
    defer dq_pipes.close();

    const prof = try dq_pipes.runStartupNumericalCanaryProfile(&device);
    const canary = prof.cold;

    // Negative test: verify `verifyCanarySlices` rejects a corrupted `.metallib` output.
    const ok_h = [_]f16{ @as(f16, 1.0), @as(f16, -2.0) };
    const ok_r = [_]f32{ 1.0, -2.0 };
    const bad_h = [_]f16{ @as(f16, 1.0), @as(f16, 99.0) };
    var corrupted_rejected = false;
    if (dequant.verifyCanarySlices(&ok_h, &ok_r, &bad_h, &ok_r, &ok_h, &ok_r)) |_| {
        corrupted_rejected = false;
    } else |err| {
        corrupted_rejected = (err == error.MetallibNumericalCanaryFailed);
    }

    return .{
        .supports_apple10 = info.supportsApple10(),
        .prefill_matmul_backend = backend_label,
        .canary_cold_elapsed_us = canary.elapsed_us,
        .canary_warm_inbuf_elapsed_us = prof.warm_elapsed_us,
        .max_abs_err_f16 = canary.max_abs_err_f16,
        .max_abs_err_bf16 = canary.max_abs_err_bf16,
        .max_abs_err_q4 = canary.max_abs_err_q4,
        .corrupted_slice_rejected = corrupted_rejected,
    };
}

fn benchQwen3PrefillPair(
    allocator: std.mem.Allocator,
    name_short: []const u8,
    name_long: ?[]const u8,
    amf_path: [:0]const u8,
    cfg: qwen3.ModelConfig,
    real_checkpoint: bool,
    tok_short: u32,
    tok_long: ?u32,
    out_rows: *[2]M68PrefillRow,
    infer_swap_acc: *u64,
    infer_page_acc: *u64,
    heat_path_opt: ?[:0]const u8,
) !usize {
    const max_p: u32 = if (tok_long) |tl| @max(tok_short, tl) else tok_short;
    // Keep `512`-token single-chunk checkpoints at exact `512` (`1` KV tile/layer) to minimize wired footprint.
    const max_seq: u32 = max_p;

    const prompt_all = try allocator.alloc(u32, max_p);
    defer allocator.free(prompt_all);
    for (0..max_p) |i| prompt_all[i] = @intCast((i * 31 + 17) % cfg.vocab_size);
    const warm_len: usize = @min(@as(usize, 64), prompt_all.len);

    const n_cases: usize = if (tok_long != null and name_long != null) 2 else 1;
    const lens = [_]u32{ tok_short, tok_long orelse tok_short };
    const names = [_][]const u8{ name_short, name_long orelse name_short };

    var tree_ms = [_]f64{ 0.0, 0.0 };
    var wide_nop_ms = [_]f64{ 0.0, 0.0 };
    var wide_ms = [_]f64{ 0.0, 0.0 };
    var tree_tok = [_]u32{ 0, 0 };
    var wide_tok = [_]u32{ 0, 0 };
    var max_diffs = [_]f32{ 0.0, 0.0 };

    // Save `tree64` last-token logits per case for numerical parity comparison.
    var saved_tree_logits: [2][]f16 = .{ &.{}, &.{} };
    defer for (saved_tree_logits) |s| if (s.len > 0) allocator.free(s);

    // R9 zero-swap guard for 10 GiB MoE checkpoints when live host RAM is tight (< 10.6 GiB).
    var cold_n: u32 = 0;
    var heat_bytes: ?[]u8 = null;
    defer if (heat_bytes) |hb| allocator.free(hb);
    if (heat_path_opt) |hp| {
        if (cfg.arch == .qwen3_moe and posixFileExists(hp)) {
            const cur_live_mib: u64 = (try vmstat.Snapshot.capture()).liveZeroSwapReclaimableBytes() >> 20;
            const safe_hot_mib: u64 = 10_600;
            if (cur_live_mib < safe_hot_mib) {
                const deficit_mib: u64 = safe_hot_mib - cur_live_mib;
                cold_n = @intCast(@min(@as(u64, 64), @max(@as(u64, 16), (deficit_mib + 71) / 72)));
                heat_bytes = try readPosixFileAlloc(allocator, hp, 16 * 1024 * 1024);
            }
        }
    }

    // Load model ONCE (`wide` + `max_tree_nodes = 64` + `P0-B2` aliased scratch + `G16` canary)
    // to avoid multi-10-GiB `mlock`/`munlock` churn and ensure identical weight residency across A/B modes.
    var m = try qwen3.Qwen3Model.loadFromFile(allocator, amf_path, cfg, .{
        .max_seq_len = max_seq,
        .chunk_tokens = 512,
        .max_tree_nodes = 64,
        .enable_feature_taps = false,
        .cold_experts_per_layer = cold_n,
        .heat_profile_json = heat_bytes,
        .cold_slot_count = if (cold_n > 0) @max(@as(u32, 64), cold_n + 8) else 64,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 512,
        .enable_prompt_tail_pruning = true,
        .alias_prefill_tree_scratch = true,
        .verify_crcs = false,
        .enable_ane_predictor = false,
        .startup_canary = true,
    });
    defer m.deinit(allocator);

    const aliased_saved = m.aliased_scratch_saved_bytes;
    const wide_wired = m.totalWiredBytes();
    const canary_us: f64 = if (m.canary_result) |cr| cr.elapsed_us else 0.0;

    const inf_vm_before = try vmstat.Snapshot.capture();

    // 1. Baseline `tree64` (`max_tree_nodes = 64`, `wide_tile = false`).
    m.gpu_prefill_mode = .tree64;
    _ = try m.prefillPrompt(prompt_all[0..warm_len], true);
    for (0..n_cases) |ci| {
        m.resetKvCache();
        const t0 = try vmstat.nowNs();
        tree_tok[ci] = try m.prefillPrompt(prompt_all[0..lens[ci]], true);
        const t1 = try vmstat.nowNs();
        tree_ms[ci] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
        saved_tree_logits[ci] = try allocator.dupe(f16, m.readLastLogitsF16());
    }

    // 2. `wide` without `prompt_tail` pruning (`enable_prompt_tail_pruning = false`).
    m.gpu_prefill_mode = .wide;
    m.enable_prompt_tail_pruning = false;
    m.resetKvCache();
    _ = try m.prefillChunkWithOptions(prompt_all[0..warm_len], 0, .{ .compute_logits = true, .preserve_all_top_hidden = false });
    for (0..n_cases) |ci| {
        m.resetKvCache();
        const t0 = try vmstat.nowNs();
        _ = try m.prefillChunkWithOptions(prompt_all[0..lens[ci]], 0, .{ .compute_logits = true, .preserve_all_top_hidden = false });
        const t1 = try vmstat.nowNs();
        wide_nop_ms[ci] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
    }

    // 3. Default M6.8 `wide` + `P0-B1` `prompt_tail` pruning + `P0-B2` aliased scratch.
    m.enable_prompt_tail_pruning = true;
    for (0..n_cases) |ci| {
        m.resetKvCache();
        const t0 = try vmstat.nowNs();
        wide_tok[ci] = try m.prefillChunkWithOptions(prompt_all[0..lens[ci]], 0, .{ .compute_logits = true, .preserve_all_top_hidden = false });
        const t1 = try vmstat.nowNs();
        wide_ms[ci] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
        const w_logits = m.readLastLogitsF16();
        var md: f32 = 0.0;
        for (saved_tree_logits[ci], w_logits) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > md) md = d;
        }
        max_diffs[ci] = md;
    }

    const inf_vm_after = try vmstat.Snapshot.capture();
    if (real_checkpoint) {
        try vmstat.checkNoSwap(inf_vm_before, inf_vm_after);
    } else {
        try vmstat.checkSwap(inf_vm_before, inf_vm_after, vmstat.defaultBenchPolicy());
    }
    infer_swap_acc.* += vmstat.Snapshot.swapoutDelta(inf_vm_before, inf_vm_after);
    infer_page_acc.* += vmstat.Snapshot.pageoutDelta(inf_vm_before, inf_vm_after);

    for (0..n_cases) |ci| {
        const lbl = M68PrefillRow.initLabel(names[ci]);
        out_rows[ci] = .{
            .label_buf = lbl.buf,
            .label_len = lbl.len,
            .prompt_tokens = lens[ci],
            .real_checkpoint = real_checkpoint,
            .present = true,
            .tree64_ms = tree_ms[ci],
            .wide_noprune_ms = wide_nop_ms[ci],
            .wide_ms = wide_ms[ci],
            .speedup_vs_tree64 = if (wide_ms[ci] > 0.0) tree_ms[ci] / wide_ms[ci] else 0.0,
            .wide_tok_per_s = if (wide_ms[ci] > 0.0) @as(f64, @floatFromInt(lens[ci])) * 1000.0 / wide_ms[ci] else 0.0,
            .max_logit_diff = max_diffs[ci],
            .greedy_match = (tree_tok[ci] == wide_tok[ci]),
            .aliased_saved_bytes = aliased_saved,
            .wired_bytes = wide_wired,
            .canary_us = canary_us,
        };
    }
    return n_cases;
}

fn benchQwen4ExpWidePrefill(
    allocator: std.mem.Allocator,
    cfg: M68Config,
) !M68PrefillRow {
    var bundle = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = 256,
        .vocab_size = 256,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .gdn_kh = 2,
        .gdn_vh = 4,
        .gdn_kd = 32,
        .gdn_vd = 32,
        .moe_inter = 128,
        .shared_inter = 128,
        .num_experts = cfg.synth_qwen4_experts,
        .top_k = cfg.synth_qwen4_top_k,
        .max_loops = 2,
        .use_q4_experts = true,
    });
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;
    bundle.cfg.qsa_top_k_blocks = 16;

    const plen: u32 = cfg.large_prompt_tokens;
    const max_seq: u32 = plen + 64;
    const prompt = try allocator.alloc(u32, plen);
    defer allocator.free(prompt);
    for (0..plen) |i| prompt[i] = @intCast((i * 19 + 3) % bundle.cfg.vocab_size);
    const warm_len: usize = @min(@as(usize, 64), prompt.len);

    var m = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = max_seq,
        .max_tree_nodes = 64,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 512,
        .enable_prompt_tail_pruning = true,
        .alias_prefill_tree_scratch = true,
        .startup_canary = true,
    });
    defer m.deinit(allocator);

    const aliased_saved = m.aliased_scratch_saved_bytes;
    const wide_wired = m.totalWiredBytes();
    const canary_us: f64 = if (m.canary_result) |cr| cr.elapsed_us else 0.0;

    m.gpu_prefill_mode = .tree64;
    _ = try m.prefillChunk(prompt[0..warm_len], 0, true);
    m.resetKvCache();
    const t0_tree = try vmstat.nowNs();
    const tree_tok = try m.prefillChunk(prompt, 0, true);
    const t1_tree = try vmstat.nowNs();
    const tree_ms = @as(f64, @floatFromInt(t1_tree - t0_tree)) / 1_000_000.0;
    const saved_tree = try allocator.dupe(f16, m.readLastLogitsF16());
    defer allocator.free(saved_tree);

    m.gpu_prefill_mode = .wide;
    m.enable_prompt_tail_pruning = false;
    m.resetKvCache();
    _ = try m.prefillChunk(prompt[0..warm_len], 0, true);
    m.resetKvCache();
    const t0_wn = try vmstat.nowNs();
    _ = try m.prefillChunk(prompt, 0, true);
    const t1_wn = try vmstat.nowNs();
    const wide_nop_ms = @as(f64, @floatFromInt(t1_wn - t0_wn)) / 1_000_000.0;

    m.enable_prompt_tail_pruning = true;
    m.resetKvCache();
    const t0_w = try vmstat.nowNs();
    const wide_tok = try m.prefillChunk(prompt, 0, true);
    const t1_w = try vmstat.nowNs();
    const wide_ms = @as(f64, @floatFromInt(t1_w - t0_w)) / 1_000_000.0;
    var max_diff: f32 = 0.0;
    for (saved_tree, m.readLastLogitsF16()) |a, b| {
        const d = @abs(@as(f32, a) - @as(f32, b));
        if (d > max_diff) max_diff = d;
    }

    const lbl = M68PrefillRow.initLabel("qwen4_exp-512e-R2");
    return .{
        .label_buf = lbl.buf,
        .label_len = lbl.len,
        .prompt_tokens = plen,
        .real_checkpoint = false,
        .present = true,
        .tree64_ms = tree_ms,
        .wide_noprune_ms = wide_nop_ms,
        .wide_ms = wide_ms,
        .speedup_vs_tree64 = if (wide_ms > 0.0) tree_ms / wide_ms else 0.0,
        .wide_tok_per_s = if (wide_ms > 0.0) @as(f64, @floatFromInt(plen)) * 1000.0 / wide_ms else 0.0,
        .max_logit_diff = max_diff,
        .greedy_match = (tree_tok == wide_tok),
        .aliased_saved_bytes = aliased_saved,
        .wired_bytes = wide_wired,
        .canary_us = canary_us,
    };
}

fn benchRealEagle3WideSpec(
    allocator: std.mem.Allocator,
    target_amf: [:0]const u8,
    target_cfg: qwen3.ModelConfig,
    eagle_amf: [:0]const u8,
    eagle_cfg: draft_mod.DraftConfig,
    tok_path: [:0]const u8,
    heat_path: [:0]const u8,
    max_seq: u32,
    gen_tokens: u32,
    initial_live_mib: u64,
    infer_swap_acc: *u64,
    infer_page_acc: *u64,
) !M68Eagle3WideReport {
    const prompt_tokens: u32 = if (max_seq > gen_tokens + 16) (max_seq - gen_tokens - 16) else (max_seq / 2);

    const tok_bytes = try readPosixFileAlloc(allocator, tok_path, 64 * 1024 * 1024);
    defer allocator.free(tok_bytes);
    var tok = try tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
    defer tok.deinit(allocator);

    const base_text =
        "The aminfer inference engine executes Metal 4 compute kernels over 16 KiB page-aligned unified memory on Apple Silicon. " ++
        "Wide-chunk GPU prefill writes K and V directly into bindless IOSurface RGBA16Float tiles while preserving zero-swap headroom. ";
    const base_ids = try tok.encodeAlloc(allocator, base_text);
    defer allocator.free(base_ids);

    const prompt = try allocator.alloc(u32, prompt_tokens);
    defer allocator.free(prompt);
    for (0..prompt_tokens) |i| {
        prompt[i] = if (base_ids.len > 0) base_ids[i % base_ids.len] else @intCast((i * 13 + 7) % target_cfg.vocab_size);
    }

    // R9 live zero-swap RAM gate: size `cold_experts_per_layer` via `qwen3-30b-a3b-heat.json`
    // against `min(initial_live_mib, current_live_mib)` with a full 3.0 GiB zero-swap headroom
    // margin (ADR-0012) so `30B` + `EAGLE-3` stays comfortably below ~8.2 GiB on 24 GiB M4.
    const live_snap = try vmstat.Snapshot.capture();
    const cur_live_mib: u64 = live_snap.liveZeroSwapReclaimableBytes() >> 20;
    const eff_live_mib: u64 = @min(initial_live_mib, cur_live_mib);
    const full_hot_combined_mib: u64 = 11_300;
    const zero_swap_margin_mib: u64 = 3_072;
    const needed_mib: u64 = full_hot_combined_mib + zero_swap_margin_mib;
    var cold_n: u32 = 0;
    var heat_bytes: ?[]u8 = null;
    defer if (heat_bytes) |hb| allocator.free(hb);
    if (eff_live_mib < needed_mib and posixFileExists(heat_path)) {
        const deficit_mib: u64 = needed_mib - eff_live_mib;
        // ~72 MiB reclaimed per cold expert/layer across 48 layers on `qwen3-30b-a3b-gsq-rco`.
        const est_cold: u64 = (deficit_mib + 71) / 72;
        cold_n = @intCast(@min(@as(u64, 96), @max(@as(u64, 24), est_cold)));
        heat_bytes = try readPosixFileAlloc(allocator, heat_path, 16 * 1024 * 1024);
    }

    var target = try qwen3.Qwen3Model.loadFromFile(allocator, target_amf, target_cfg, .{
        .max_seq_len = max_seq,
        .chunk_tokens = 512,
        .max_tree_nodes = 16,
        .enable_feature_taps = true,
        .aux_layer_ids = eagle_cfg.aux_layer_ids,
        .cold_experts_per_layer = cold_n,
        .heat_profile_json = heat_bytes,
        .cold_slot_count = if (cold_n > 0) @max(@as(u32, 64), cold_n + 16) else 64,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 512,
        .enable_prompt_tail_pruning = true,
        .alias_prefill_tree_scratch = true,
        .verify_crcs = false,
        .enable_ane_predictor = false,
        .startup_canary = true,
    });
    defer target.deinit(allocator);
    const m = &target;

    const ref_gen = try allocator.alloc(u32, gen_tokens);
    defer allocator.free(ref_gen);
    const spec_gen = try allocator.alloc(u32, gen_tokens);
    defer allocator.free(spec_gen);

    // Load EAGLE-3 draft head BEFORE capturing `inf_vm_before` (matching `spec-decode` methodology).
    var dh = try draft_mod.DraftHead.loadFromFile(allocator, m, eagle_amf, eagle_cfg, .{
        .placement = .gpu,
        .max_seq_len = max_seq,
        .max_tree_slots = 24,
        .verify_crcs = false,
    });
    defer dh.deinit(allocator, m);

    var eng = try engine_mod.SpecEngine.init(allocator, m, &dh, .{
        .mode = .eagle3,
        .placement = .gpu,
        .max_tree_nodes = 16,
        .max_draft_depth = 4,
        .branch_width = 2,
        .top_k_per_node = 3,
        .temperature = 0.0,
        .enable_pruning = true,
    });
    defer eng.deinit(allocator);

    const inf_vm_before = try vmstat.Snapshot.capture();

    // Reference greedy tokens under `tree64` prefill + serial decode on the SAME model.
    m.gpu_prefill_mode = .tree64;
    m.resetKvCache();
    var cur = try m.prefillPrompt(prompt, true);
    ref_gen[0] = cur;
    for (1..gen_tokens) |s| {
        cur = try m.stepDecode(cur, prompt_tokens + @as(u32, @intCast(s - 1)));
        ref_gen[s] = cur;
    }

    // Switch to `wide` prefill + `P0-B2` aliased scratch -> `EAGLE-3` speculative decoding.
    m.gpu_prefill_mode = .wide;
    m.enable_prompt_tail_pruning = true;
    m.resetKvCache();

    const p0 = try vmstat.nowNs();
    const first_tok = try eng.prefill(prompt, null);
    const p1 = try vmstat.nowNs();
    spec_gen[0] = first_tok;
    var count: usize = 1;
    var rbuf: [engine_mod.MAX_TREE_NODES]u32 = undefined;

    const heap_b = try vmstat.Snapshot.capture();
    const d0 = try vmstat.nowNs();
    while (count < gen_tokens) {
        const cap = @min(gen_tokens - count, rbuf.len);
        const rs = try eng.stepRound(null, rbuf[0..cap]);
        for (rbuf[0..rs.emitted_count]) |tid| {
            if (count < gen_tokens) {
                spec_gen[count] = tid;
                count += 1;
            }
        }
    }
    const d1 = try vmstat.nowNs();
    const heap_a = try vmstat.Snapshot.capture();
    const inf_vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkNoSwap(inf_vm_before, inf_vm_after);
    infer_swap_acc.* += vmstat.Snapshot.swapoutDelta(inf_vm_before, inf_vm_after);
    infer_page_acc.* += vmstat.Snapshot.pageoutDelta(inf_vm_before, inf_vm_after);

    const dec_s = @as(f64, @floatFromInt(d1 - d0)) / 1_000_000_000.0;
    const dec_toks = if (count > 1) count - 1 else 1;
    return .{
        .present = true,
        .prompt_tokens = prompt_tokens,
        .wide_prefill_ms = @as(f64, @floatFromInt(p1 - p0)) / 1_000_000.0,
        .spec_tokens = @intCast(count),
        .spec_tok_per_s = if (dec_s > 0.0) @as(f64, @floatFromInt(dec_toks)) / dec_s else 0.0,
        .mean_accept = if (eng.stats.rounds > 0)
            @as(f64, @floatFromInt(eng.stats.emitted_tokens)) / @as(f64, @floatFromInt(eng.stats.rounds))
        else
            0.0,
        .aliased_saved_bytes = m.aliased_scratch_saved_bytes,
        .cold_experts_per_layer = cold_n,
        .wired_bytes = eng.totalWiredBytes(),
        .greedy_match_vs_tree64 = std.mem.eql(u32, ref_gen[0..count], spec_gen[0..count]),
        .steady_malloc_blocks = vmstat.heapDelta(heap_b, heap_a).blocks_in_use,
    };
}

fn m68PercentileF64(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 0) return 0.0;
    if (sorted.len == 1) return sorted[0];
    const idx_f = p * @as(f64, @floatFromInt(sorted.len - 1));
    const idx: usize = @min(sorted.len - 1, @as(usize, @intFromFloat(@round(idx_f))));
    return sorted[idx];
}

fn runM68QosPass(
    allocator: std.mem.Allocator,
    model: *qwen3.Qwen3Model,
    vocab_size: u32,
    bg_prefill_tokens: u32,
    decode_steps: u32,
    qos_on: bool,
) !M68QosStats {
    const chunks_needed: u32 = (bg_prefill_tokens + model.chunk_tokens - 1) / model.chunk_tokens + 6;
    var rt = try qwen3.Qwen3BatchRuntime.init(allocator, model, .{
        .max_slots = 3,
        .prefix_cache_chunks = 0,
        .kv_pool_chunk_groups = chunks_needed,
        .gpu_prefill_mode = .wide,
    });
    defer rt.deinit(allocator);

    var sched = try batch_sched.BatchScheduler.init(allocator, .{
        .max_batch_size = 3,
        .max_prefill_chunk_tokens = 512,
        .max_prompt_tokens = bg_prefill_tokens + 64,
        .decode_share = if (qos_on) batch_sched.DEFAULT_DECODE_SHARE else 0.0,
        .adaptive_prefill_narrow = qos_on,
        .message_boundary_cache = false,
    });
    defer sched.deinit(allocator);

    var short_p: [32]u32 = undefined;
    for (&short_p, 0..) |*t, i| t.* = @intCast((i * 11 + 5) % vocab_size);
    const long_p = try allocator.alloc(u32, bg_prefill_tokens);
    defer allocator.free(long_p);
    for (0..bg_prefill_tokens) |i| long_p[i] = @intCast((i * 29 + 13) % vocab_size);

    const Collector = struct {
        last_tok_ns: [3]u64 = @splat(0),
        bg_start_ns: u64 = 0,
        bg_ttft_ms: f64 = 0.0,
        bg_done_prefill: bool = false,
        tpot_samples: []f64,
        sample_count: usize = 0,

        fn onPrefillDone(ctx: *anyopaque, _: u16, tag: u64, _: u32, _: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const now = vmstat.nowNs() catch return true;
            if (tag == 2) {
                self.bg_done_prefill = true;
                self.bg_ttft_ms = @as(f64, @floatFromInt(now -| self.bg_start_ns)) / 1_000_000.0;
            } else {
                self.last_tok_ns[@intCast(tag)] = now;
            }
            return true;
        }
        fn onToken(ctx: *anyopaque, _: u16, tag: u64, _: u32, _: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (tag >= 2) return true;
            const now = vmstat.nowNs() catch return true;
            const idx: usize = @intCast(tag);
            if (!self.bg_done_prefill and self.last_tok_ns[idx] > 0 and self.sample_count < self.tpot_samples.len) {
                self.tpot_samples[self.sample_count] = @as(f64, @floatFromInt(now -| self.last_tok_ns[idx])) / 1_000_000.0;
                self.sample_count += 1;
            }
            self.last_tok_ns[idx] = now;
            return true;
        }
    };

    const samples = try allocator.alloc(f64, @as(usize, decode_steps) * 24);
    defer allocator.free(samples);
    var col: Collector = .{ .tpot_samples = samples };
    const obs: batch_sched.StepObserver = .{
        .ctx = &col,
        .onPrefillDoneFn = Collector.onPrefillDone,
        .onTokenFn = Collector.onToken,
    };
    const backend = rt.batchBackend();

    // Seed 2 short decode slots until both enter active `decoding` state.
    var next_req_id: u64 = 1;
    _ = try sched.enqueue(&short_p, .{ .request_id = next_req_id, .user_tag = 0, .max_tokens = decode_steps, .ignore_eos = true });
    next_req_id += 1;
    _ = try sched.enqueue(&short_p, .{ .request_id = next_req_id, .user_tag = 1, .max_tokens = decode_steps, .ignore_eos = true });
    next_req_id += 1;
    while (sched.decodingSlotCount() < 2 and sched.activeSlotCount() > 0) {
        _ = sched.step(backend, obs);
    }

    // Now collide with the long-context background prefill!
    col.bg_start_ns = try vmstat.nowNs();
    const t_reset = col.bg_start_ns;
    col.last_tok_ns[0] = t_reset;
    col.last_tok_ns[1] = t_reset;
    _ = try sched.enqueue(long_p, .{ .request_id = next_req_id, .user_tag = 2, .max_tokens = 2, .ignore_eos = true });
    next_req_id += 1;

    // Periodically re-seed 2-slot foreground decode bursts while the background prefill
    // is in flight so foreground decode also overlaps past `seq_pos >= 8,192` and exercises
    // depth-scaled adaptive chunk narrowing (`512 -> 256`) alongside `decode-share` QoS.
    var fg_bursts: u32 = 1;
    var idle_bg_steps: u32 = 0;
    while (sched.activeSlotCount() > 0) {
        _ = sched.step(backend, obs);
        if (!col.bg_done_prefill and sched.decodingSlotCount() == 0 and sched.activeSlotCount() == 1 and fg_bursts < 10) {
            idle_bg_steps += 1;
            if (idle_bg_steps >= 2) {
                idle_bg_steps = 0;
                col.last_tok_ns[0] = 0;
                col.last_tok_ns[1] = 0;
                _ = try sched.enqueue(&short_p, .{ .request_id = next_req_id, .user_tag = 0, .max_tokens = decode_steps, .ignore_eos = true });
                next_req_id += 1;
                _ = try sched.enqueue(&short_p, .{ .request_id = next_req_id, .user_tag = 1, .max_tokens = decode_steps, .ignore_eos = true });
                next_req_id += 1;
                fg_bursts += 1;
            }
        }
    }

    const used = samples[0..col.sample_count];
    std.mem.sort(f64, used, {}, std.sort.asc(f64));
    const tel = sched.telemetry();
    return .{
        .decode_tpot_p50_ms = m68PercentileF64(used, 0.50),
        .decode_tpot_p99_ms = m68PercentileF64(used, 0.99),
        .bg_prefill_ttft_ms = col.bg_ttft_ms,
        .narrowed_prefill_chunks = tel.narrowed_prefill_chunks,
        .qos_decode_steps = tel.qos_decode_steps,
        .qos_prefill_steps = tel.qos_prefill_steps,
        .decode_samples = col.sample_count,
    };
}

fn runM68C15Bench(allocator: std.mem.Allocator, cfg: M68Config) !M68C15Report {
    var real_amf_buf: [std.fs.max_path_bytes]u8 = undefined;
    var real_cfg_buf: [std.fs.max_path_bytes]u8 = undefined;
    var real_tok_buf: [std.fs.max_path_bytes]u8 = undefined;
    const real_amf_opt = try paths.resolveModelFileZ(cfg.models_dir, &real_amf_buf, "amf/qwen3-0.6b-gsq-rco.amf");
    const real_cfg_opt = try paths.resolveModelFileZ(cfg.models_dir, &real_cfg_buf, "Qwen3-0.6B/config.json");
    const real_tok_opt = try paths.resolveModelFileZ(cfg.models_dir, &real_tok_buf, "Qwen3-0.6B/tokenizer.json");
    const use_real = cfg.use_real_checkpoints and
        real_amf_opt != null and real_cfg_opt != null and real_tok_opt != null and
        posixFileExists(real_amf_opt.?) and posixFileExists(real_cfg_opt.?) and posixFileExists(real_tok_opt.?);

    var tmp_dir_opt: ?[]u8 = null;
    defer if (tmp_dir_opt) |td| {
        removeDirRecursiveBestEffort(allocator, td);
        allocator.free(td);
    };
    var synth_path_opt: ?[:0]u8 = null;
    defer if (synth_path_opt) |p| allocator.free(p);

    var mcfg: qwen3.ModelConfig = undefined;
    var amf_path: [:0]const u8 = if (use_real) real_amf_opt.? else undefined;
    const bg_tokens: u32 = if (use_real) cfg.qos_bg_prefill_tokens else 512;
    const chunk_toks: u32 = if (use_real) 512 else 64;

    if (use_real) {
        const cfg_bytes = try readPosixFileAlloc(allocator, real_cfg_opt.?, 4 * 1024 * 1024);
        defer allocator.free(cfg_bytes);
        mcfg = try qwen3.ModelConfig.fromJson(allocator, cfg_bytes);
    } else {
        const td = try makeM6TempDir(allocator, "m68_c15");
        tmp_dir_opt = td;
        const p = try std.fmt.allocPrintSentinel(allocator, "{s}/c15.amf", .{td}, 0);
        synth_path_opt = p;
        amf_path = p;
        mcfg = .{
            .arch = .qwen3_moe,
            .hidden_size = cfg.synth_hidden,
            .num_hidden_layers = cfg.synth_layers,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .intermediate_size = cfg.synth_hidden,
            .moe_intermediate_size = cfg.synth_hidden,
            .num_experts = 4,
            .num_experts_per_tok = 2,
            .vocab_size = cfg.synth_vocab,
            .max_position_embeddings = 1024,
            .quant_bits = .q4,
            .tie_word_embeddings = false,
        };
        try writeSyntheticQwen3AmfFile(allocator, p, mcfg, 0x68_C151);
    }

    var model = try qwen3.Qwen3Model.loadFromFile(allocator, amf_path, mcfg, .{
        .max_seq_len = bg_tokens + 256,
        .chunk_tokens = chunk_toks,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 512,
        .verify_crcs = false,
        .enable_ane_predictor = false,
        .startup_canary = false,
    });
    defer model.deinit(allocator);

    // 1. Concurrent Serving QoS A/B (QoS OFF vs QoS ON).
    const qos_off = try runM68QosPass(allocator, &model, mcfg.vocab_size, bg_tokens, cfg.qos_decode_steps, false);
    const qos_on = try runM68QosPass(allocator, &model, mcfg.vocab_size, bg_tokens, cfg.qos_decode_steps, true);

    // 2. Multi-Turn ChatML Message-Boundary PrefixCache A/B.
    var p_turn1_buf: []u32 = &.{};
    defer if (p_turn1_buf.len > 0) allocator.free(p_turn1_buf);
    var p_turn2_buf: []u32 = &.{};
    defer if (p_turn2_buf.len > 0) allocator.free(p_turn2_buf);
    var boundary_pos: u32 = 0;

    if (use_real) {
        const tok_bytes = try readPosixFileAlloc(allocator, real_tok_opt.?, 64 * 1024 * 1024);
        defer allocator.free(tok_bytes);
        var tok = try tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
        defer tok.deinit(allocator);

        // Build a ~380-token multi-turn ChatML history (`< 512`, ending mid-tile 0),
        // while Turn 1's final user message extends past `512` tokens (`~580` tokens total).
        // Without `--message-boundary-cache`, Turn 1 only commits root canonical block `[0..512)`
        // (mixing history `[0..380)` with Turn 1's user message), so editing Turn 1 -> Turn 2
        // misses root block 0 (`hit_tokens = 0`).
        // With `--message-boundary-cache`, Turn 1 checkpoints exact `boundary_pos` (~380) as an
        // `evict_first` root boundary entry, so Turn 2 hits all `~380` history tokens!
        var hist: std.ArrayListUnmanaged(u8) = .empty;
        defer hist.deinit(allocator);
        try hist.appendSlice(allocator, "<|im_start|>system\nYou are a bare-metal Apple Silicon systems engineer.<|im_end|>\n");
        for (0..8) |ti| {
            var line_buf: [256]u8 = undefined;
            const line = try std.fmt.bufPrint(
                &line_buf,
                "<|im_start|>user\nExplain tile group {d} page alignment and zero-copy IOSurface residency.<|im_end|>\n<|im_start|>assistant\nTile {d} aligns to 16384 bytes in wired DRAM.<|im_end|>\n",
                .{ ti, ti },
            );
            try hist.appendSlice(allocator, line);
        }
        var sa_buf: std.ArrayListUnmanaged(u8) = .empty;
        defer sa_buf.deinit(allocator);
        try sa_buf.appendSlice(allocator, "<|im_start|>user\nReview the following deployment checklist and summarize M6.8 wide prefill invariants:\n");
        for (0..10) |ci| {
            var item_buf: [160]u8 = undefined;
            const item = try std.fmt.bufPrint(
                &item_buf,
                "- Item {d}: verify 16 KiB page alignment, zero-copy IOSurface residency, and zero swapouts under load.\n",
                .{ci},
            );
            try sa_buf.appendSlice(allocator, item);
        }
        try sa_buf.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n");
        const suffix_b = "<|im_start|>user\nList three invariants enforced by ADR-0020 without swap.<|im_end|>\n<|im_start|>assistant\n";

        const hist_ids = try tok.encodeAlloc(allocator, hist.items);
        defer allocator.free(hist_ids);
        const sa_ids = try tok.encodeAlloc(allocator, sa_buf.items);
        defer allocator.free(sa_ids);
        const sb_ids = try tok.encodeAlloc(allocator, suffix_b);
        defer allocator.free(sb_ids);

        boundary_pos = @intCast(hist_ids.len);
        p_turn1_buf = try allocator.alloc(u32, hist_ids.len + sa_ids.len);
        @memcpy(p_turn1_buf[0..hist_ids.len], hist_ids);
        @memcpy(p_turn1_buf[hist_ids.len..], sa_ids);

        p_turn2_buf = try allocator.alloc(u32, hist_ids.len + sb_ids.len);
        @memcpy(p_turn2_buf[0..hist_ids.len], hist_ids);
        @memcpy(p_turn2_buf[hist_ids.len..], sb_ids);
    } else {
        // Synthetic: `chunk_toks = 64`, `boundary_pos = 44` (`< 64`),
        // Turn 1 extends past `64` to `80` tokens so root canonical block `[0..64)` mixes Turn 1's suffix!
        boundary_pos = chunk_toks - 20;
        p_turn1_buf = try allocator.alloc(u32, chunk_toks + 16);
        p_turn2_buf = try allocator.alloc(u32, boundary_pos + 18);
        for (0..boundary_pos) |i| {
            const tid: u32 = @intCast((i * 7 + 3) % (mcfg.vocab_size - 20));
            p_turn1_buf[i] = tid;
            p_turn2_buf[i] = tid;
        }
        for (boundary_pos..p_turn1_buf.len) |i| p_turn1_buf[i] = @intCast((mcfg.vocab_size - 20) + (i - boundary_pos) % 10);
        for (boundary_pos..p_turn2_buf.len) |i| p_turn2_buf[i] = @intCast((mcfg.vocab_size - 10) + (i - boundary_pos) % 10);
    }

    const BoundaryPass = struct {
        hit_tokens: u32 = 0,
        ttft_ms: f64 = 0.0,
        boundary_hits: u64 = 0,
        gen_toks: [4]u32 = @splat(0),
    };

    var pass_off: BoundaryPass = .{};
    var pass_on: BoundaryPass = .{};

    for ([_]bool{ false, true }) |enable_bc| {
        var rt = try qwen3.Qwen3BatchRuntime.init(allocator, &model, .{
            .max_slots = 2,
            .prefix_cache_chunks = 8,
            .kv_pool_chunk_groups = 16,
            .gpu_prefill_mode = .wide,
        });
        defer rt.deinit(allocator);
        var sched = try batch_sched.BatchScheduler.init(allocator, .{
            .max_batch_size = 2,
            .max_prefill_chunk_tokens = 512,
            .max_prompt_tokens = bg_tokens + 256,
            .message_boundary_cache = enable_bc,
        });
        defer sched.deinit(allocator);

        const Rec = struct {
            t2_hit: u32 = 0,
            t2_toks: [4]u32 = @splat(0),
            t2_cnt: usize = 0,
            fn onPrefillDone(ctx: *anyopaque, _: u16, tag: u64, _: u32, hit: u32) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (tag == 1) self.t2_hit = hit;
                return true;
            }
            fn onToken(ctx: *anyopaque, _: u16, tag: u64, tid: u32, _: u32) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (tag == 1 and self.t2_cnt < 4) {
                    self.t2_toks[self.t2_cnt] = tid;
                    self.t2_cnt += 1;
                }
                return true;
            }
        };
        var rec: Rec = .{};
        const obs: batch_sched.StepObserver = .{
            .ctx = &rec,
            .onPrefillDoneFn = Rec.onPrefillDone,
            .onTokenFn = Rec.onToken,
        };
        const backend = rt.batchBackend();

        // Turn 1 populates PrefixCache.
        _ = try sched.enqueue(p_turn1_buf, .{
            .request_id = 1,
            .user_tag = 0,
            .max_tokens = 2,
            .ignore_eos = true,
            .message_boundary_token = if (enable_bc) boundary_pos else null,
        });
        while (sched.activeSlotCount() > 0) _ = sched.step(backend, obs);

        // Turn 2 (edited final user turn) measures boundary cache hit & TTFT.
        const t0 = try vmstat.nowNs();
        _ = try sched.enqueue(p_turn2_buf, .{
            .request_id = 2,
            .user_tag = 1,
            .max_tokens = 4,
            .ignore_eos = true,
            .message_boundary_token = if (enable_bc) boundary_pos else null,
        });
        while (rec.t2_cnt == 0 and sched.activeSlotCount() > 0) _ = sched.step(backend, obs);
        const t1 = try vmstat.nowNs();
        while (sched.activeSlotCount() > 0) _ = sched.step(backend, obs);

        const res: BoundaryPass = .{
            .hit_tokens = rec.t2_hit,
            .ttft_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0,
            .boundary_hits = rt.stats().boundary_hits,
            .gen_toks = rec.t2_toks,
        };
        if (enable_bc) pass_on = res else pass_off = res;
    }

    // 3. `evict_first` eviction proof: canonical 512-tok tile survives when tight cache fills!
    var evict_first_evictions: u64 = 0;
    var canonical_survived = false;
    {
        const pc_spec: prefix_cache.PrefixCacheSpec = .{
            .max_entries = 2,
            .block_tokens = 512,
            .num_kv_layers = 1,
        };
        const pc_bytes = try page.alignUp((try prefix_cache.PrefixCache.requiredBytes(pc_spec)) + page.APPLE_PAGE_SIZE);
        const facts = try sysinfo.Facts.read();
        const dev = try metal.Device.open();
        defer dev.close();
        const dinfo = try dev.info();
        const wb = budget_mod.Budget.fromHost(facts, dinfo, .{});
        var pc_arena = try arena_mod.WiredArena.init(pc_bytes, wb);
        defer pc_arena.deinit();
        var pc = try prefix_cache.PrefixCache.init(&pc_arena, pc_spec);

        var blk_a: [512]u32 = undefined;
        var blk_b: [512]u32 = undefined;
        var mid_tail: [64]u32 = undefined;
        for (0..512) |i| {
            blk_a[i] = @intCast(i + 1);
            blk_b[i] = @intCast(i + 1000);
        }
        for (0..64) |i| mid_tail[i] = @intCast(i + 5000);
        const h_a = [_]prefix_cache.KvBlockHandle{.{ .k_tex_id = 1, .v_tex_id = 2, .pool_slot_id = 0, .storage = .active_tile }};
        const h_mid = [_]prefix_cache.KvBlockHandle{.{ .k_tex_id = 3, .v_tex_id = 4, .pool_slot_id = 1, .storage = .active_tile }};
        const h_b = [_]prefix_cache.KvBlockHandle{.{ .k_tex_id = 5, .v_tex_id = 6, .pool_slot_id = 2, .storage = .active_tile }};

        const ins_a = try pc.insertFullBlock(prefix_cache.NONE_ID, &blk_a, &h_a, .{});
        _ = try pc.insertBoundaryCheckpoint(ins_a.entry_id, &mid_tail, &h_mid, .{});
        // Cache now full (`2/2`): evicting LRU must evict `evict_first` `mid_tail`, NOT canonical `blk_a`!
        _ = try pc.evictLru(null);
        _ = try pc.insertFullBlock(prefix_cache.NONE_ID, &blk_b, &h_b, .{});
        evict_first_evictions = pc.evict_first_evictions;
        var full_ids: [2]u32 = undefined;
        var lk = try pc.matchAndPin(&blk_a, &full_ids, .{});
        canonical_survived = (lk.matched_tokens == 512);
        try pc.releaseMatch(&lk, full_ids[0..lk.full_block_count]);
    }

    return .{
        .real_checkpoint = use_real,
        .bg_prefill_tokens = bg_tokens,
        .qos_off = qos_off,
        .qos_on = qos_on,
        .boundary_prompt_tokens = @intCast(p_turn2_buf.len),
        .boundary_token_pos = boundary_pos,
        .boundary_off_hit_tokens = pass_off.hit_tokens,
        .boundary_on_hit_tokens = pass_on.hit_tokens,
        .boundary_off_ttft_ms = pass_off.ttft_ms,
        .boundary_on_ttft_ms = pass_on.ttft_ms,
        .boundary_hits = pass_on.boundary_hits,
        .boundary_greedy_match = std.mem.eql(u32, &pass_off.gen_toks, &pass_on.gen_toks),
        .evict_first_evictions = evict_first_evictions,
        .canonical_survived = canonical_survived,
    };
}

fn runM68R9Bench() !M68R9Report {
    const snap = try vmstat.Snapshot.capture();
    const ps: u64 = if (snap.page_size > 0) snap.page_size else page.APPLE_PAGE_SIZE;

    const facts = try sysinfo.Facts.read();
    const dev = try metal.Device.open();
    defer dev.close();
    const info = try dev.info();
    const wired_budget = budget_mod.Budget.fromHost(facts, info, .{});

    // Demonstrate P1-B soft cache auto-sizing under tight live RAM (`1 GiB` reclaimable,
    // `512 MiB` margin -> `512 MiB` live budget vs `256 MiB` required + `64 * 16 MiB` optional chunks).
    const chunk_bytes: u64 = 16 * 1024 * 1024;
    const req_chunks: u32 = 64;
    const req_wired: u64 = 256 * 1024 * 1024;
    const soft_plan = try wired_budget.planWithLiveRam(
        req_wired,
        @as(u64, req_chunks) * chunk_bytes,
        1024 * 1024 * 1024, // 1 GiB synthetic tight live reclaimable RAM
        .{
            .live_safety_margin_bytes = budget_mod.DEFAULT_LIVE_SAFETY_MARGIN_BYTES,
            .strict_live_ram = false,
        },
    );
    const granted_chunks: u32 = @intCast(budget_mod.scaleOptionalCount(
        req_chunks,
        chunk_bytes,
        soft_plan.granted_optional_cache_bytes,
        0,
    ));

    // Demonstrate `--strict-live-ram` rejection when required wired exceeds live budget.
    var strict_rejected = false;
    if (wired_budget.planWithLiveRam(
        1024 * 1024 * 1024,
        0,
        256 * 1024 * 1024,
        .{ .strict_live_ram = true },
    )) |_| {
        strict_rejected = false;
    } else |err| {
        strict_rejected = (err == error.ExceedsLiveZeroSwapRam);
    }

    return .{
        .live_reclaimable_mib = snap.liveZeroSwapReclaimableBytes() >> 20,
        .free_mib = (snap.free_pages *| ps) >> 20,
        .speculative_mib = (snap.speculative_pages *| ps) >> 20,
        .purgeable_mib = (snap.purgeable_pages *| ps) >> 20,
        .external_mib = (snap.external_pages *| ps) >> 20,
        .inactive_mib = (snap.inactive_pages *| ps) >> 20,
        .internal_mib = (snap.internal_pages *| ps) >> 20,
        .compressor_mib = (snap.compressor_pages *| ps) >> 20,
        .wired_mib = (snap.wire_pages *| ps) >> 20,
        .soft_requested_chunks = req_chunks,
        .soft_granted_chunks = granted_chunks,
        .soft_cache_scaled_down = soft_plan.cache_scaled_down,
        .strict_rejected = strict_rejected,
    };
}

pub fn runM68WithConfig(allocator: std.mem.Allocator, cfg: M68Config) !M68Report {
    const vm_before = try vmstat.Snapshot.capture();
    var infer_swap_acc: u64 = 0;
    var infer_page_acc: u64 = 0;

    // Section 1: G16 Startup `.metallib` Numerical Canary & Apple10 (`NAX`) Probe.
    const g16_b = try vmstat.Snapshot.capture();
    const g16 = try runM68G16Bench();
    const g16_a = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(g16_b, g16_a, cfg.swap_policy);
    infer_swap_acc += vmstat.Snapshot.swapoutDelta(g16_b, g16_a);
    infer_page_acc += vmstat.Snapshot.pageoutDelta(g16_b, g16_a);

    // Section 4 (captured upfront on clean host state before multi-GiB model loads):
    // R9 Live Non-Anonymous RAM Admission & Soft Cache Auto-Sizing.
    const r9 = try runM68R9Bench();

    // Section 2: G15 + R9 Real-Checkpoint & Synthetic `qwen4_exp` Prefill A/B.
    // Execute `30B-A3B + EAGLE-3` BEFORE `qwen4_exp` and `C15`, and run `14B-4bit` AFTER `C15`,
    // so the two largest checkpoints (`10.9 GiB` and `8.2 GiB`) never overlap Metal's async
    // GPU unmap window, while presenting rows in canonical model-size order.
    var rows: [M68_MAX_PREFILL_ROWS]M68PrefillRow = @splat(.{});
    var row_cnt: usize = 0;
    var eagle3_rep: M68Eagle3WideReport = .{};
    var row_14b: M68PrefillRow = .{};
    var row_30b: M68PrefillRow = .{};

    const models_root_opt = if (cfg.use_real_checkpoints) paths.resolveModelsDir(cfg.models_dir) else null;
    var p_buf: [std.fs.max_path_bytes]u8 = undefined;
    var c_buf: [std.fs.max_path_bytes]u8 = undefined;
    var p30_buf: [std.fs.max_path_bytes]u8 = undefined;
    var c30_buf: [std.fs.max_path_bytes]u8 = undefined;
    var t30_buf: [std.fs.max_path_bytes]u8 = undefined;
    var h30_buf: [std.fs.max_path_bytes]u8 = undefined;

    if (models_root_opt) |models_root| {
        const c06 = try paths.joinPathZ(&c_buf, models_root, "Qwen3-0.6B/config.json");
        if (posixFileExists(c06)) {
            const p06_bf16 = try paths.joinPathZ(&p_buf, models_root, "amf/qwen3-0.6b-bf16.amf");
            if (posixFileExists(p06_bf16)) {
                const cb = try readPosixFileAlloc(allocator, c06, 4 * 1024 * 1024);
                defer allocator.free(cb);
                const mcfg = try qwen3.ModelConfig.fromJson(allocator, cb);
                var pair: [2]M68PrefillRow = @splat(.{});
                const n = try benchQwen3PrefillPair(allocator, "qwen3-0.6b-bf16", "qwen3-0.6b-bf16", p06_bf16, mcfg, true, cfg.small_prompt_short, cfg.small_prompt_long, &pair, &infer_swap_acc, &infer_page_acc, null);
                for (0..n) |i| {
                    rows[row_cnt] = pair[i];
                    row_cnt += 1;
                }
            }
            const p06_gsq = try paths.joinPathZ(&p_buf, models_root, "amf/qwen3-0.6b-gsq-rco.amf");
            if (posixFileExists(p06_gsq)) {
                const cb = try readPosixFileAlloc(allocator, c06, 4 * 1024 * 1024);
                defer allocator.free(cb);
                const mcfg = try qwen3.ModelConfig.fromJson(allocator, cb);
                var pair: [2]M68PrefillRow = @splat(.{});
                const n = try benchQwen3PrefillPair(allocator, "qwen3-0.6b-gsq-rco", "qwen3-0.6b-gsq-rco", p06_gsq, mcfg, true, cfg.small_prompt_short, cfg.small_prompt_long, &pair, &infer_swap_acc, &infer_page_acc, null);
                for (0..n) |i| {
                    rows[row_cnt] = pair[i];
                    row_cnt += 1;
                }
            }
        }
    }
    var cfg_30b_opt: ?qwen3.ModelConfig = null;
    var p30_opt: ?[:0]const u8 = null;
    var h30_opt: ?[:0]const u8 = null;
    if (models_root_opt) |models_root| {
        const p30 = try paths.joinPathZ(&p30_buf, models_root, "amf/qwen3-30b-a3b-gsq-rco.amf");
        const c30 = try paths.joinPathZ(&c30_buf, models_root, "Qwen3-30B-A3B-3bit/config.json");
        const h30 = try paths.joinPathZ(&h30_buf, models_root, "amf/qwen3-30b-a3b-heat.json");
        if (posixFileExists(p30) and posixFileExists(c30)) {
            p30_opt = p30;
            h30_opt = h30;
            const cb = try readPosixFileAlloc(allocator, c30, 4 * 1024 * 1024);
            defer allocator.free(cb);
            const mcfg = try qwen3.ModelConfig.fromJson(allocator, cb);
            cfg_30b_opt = mcfg;
            var pair: [2]M68PrefillRow = @splat(.{});
            const n = try benchQwen3PrefillPair(
                allocator,
                "qwen3-30b-a3b-gsq",
                null,
                p30,
                mcfg,
                true,
                cfg.large_prompt_tokens,
                null,
                &pair,
                &infer_swap_acc,
                &infer_page_acc,
                h30,
            );
            if (n > 0) row_30b = pair[0];
        }
    }

    // Synthetic `qwen4_exp` (`GDN + QSA + 512-expert MoE + LoopSchedule R=2`, `512` tokens).
    const q4_b = try vmstat.Snapshot.capture();
    const row_qwen4 = try benchQwen4ExpWidePrefill(allocator, cfg);
    const q4_a = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(q4_b, q4_a, cfg.swap_policy);
    infer_swap_acc += vmstat.Snapshot.swapoutDelta(q4_b, q4_a);
    infer_page_acc += vmstat.Snapshot.pageoutDelta(q4_b, q4_a);

    // Run `30B + EAGLE-3` AFTER `30B` prefill A/B (`max_tree_nodes=64`) has released its wired pages,
    // sizing `cold_experts_per_layer` via R9 live zero-swap RAM so total wired RAM never triggers swap.
    if (cfg_30b_opt) |mcfg| {
        const models_root = models_root_opt.?;
        const pe3 = try paths.joinPathZ(&p_buf, models_root, "amf/qwen3-30b-a3b-eagle3.amf");
        const ce3 = try paths.joinPathZ(&c_buf, models_root, "Qwen3-30B-A3B-Eagle3/config.json");
        const t30 = try paths.joinPathZ(&t30_buf, models_root, "Qwen3-30B-A3B-3bit/tokenizer.json");
        if (posixFileExists(pe3) and posixFileExists(ce3) and posixFileExists(t30)) {
            const ecb = try readPosixFileAlloc(allocator, ce3, 4 * 1024 * 1024);
            defer allocator.free(ecb);
            var ecfg = try draft_mod.DraftConfig.fromJson(allocator, ecb);
            ecfg.format = .eagle3;
            eagle3_rep = try benchRealEagle3WideSpec(
                allocator,
                p30_opt.?,
                mcfg,
                pe3,
                ecfg,
                t30,
                h30_opt.?,
                cfg.large_prompt_tokens,
                cfg.eagle3_gen_tokens,
                r9.live_reclaimable_mib,
                &infer_swap_acc,
                &infer_page_acc,
            );
        }
    }

    // Section 3: C15 Concurrent Serving QoS & Multi-Turn ChatML Message-Boundary PrefixCache.
    const c15_b = try vmstat.Snapshot.capture();
    const c15 = try runM68C15Bench(allocator, cfg);
    const c15_a = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(c15_b, c15_a, cfg.swap_policy);
    infer_swap_acc += vmstat.Snapshot.swapoutDelta(c15_b, c15_a);
    infer_page_acc += vmstat.Snapshot.pageoutDelta(c15_b, c15_a);

    // Run `14B-4bit` (`8.2 GiB`) after `C15` so `30B+EAGLE-3` pages have fully returned to free pool.
    if (models_root_opt) |models_root| {
        const p14 = try paths.joinPathZ(&p_buf, models_root, "amf/qwen3-14b-4bit.amf");
        const c14 = try paths.joinPathZ(&c_buf, models_root, "Qwen3-14B-4bit/config.json");
        if (posixFileExists(p14) and posixFileExists(c14)) {
            const cb = try readPosixFileAlloc(allocator, c14, 4 * 1024 * 1024);
            defer allocator.free(cb);
            const mcfg = try qwen3.ModelConfig.fromJson(allocator, cb);
            var pair: [2]M68PrefillRow = @splat(.{});
            const n = try benchQwen3PrefillPair(allocator, "qwen3-14b-4bit", null, p14, mcfg, true, cfg.large_prompt_tokens, null, &pair, &infer_swap_acc, &infer_page_acc, null);
            if (n > 0) row_14b = pair[0];
        }
    }

    if (row_14b.present and row_cnt < rows.len) {
        rows[row_cnt] = row_14b;
        row_cnt += 1;
    }
    if (row_30b.present and row_cnt < rows.len) {
        rows[row_cnt] = row_30b;
        row_cnt += 1;
    }

    if (row_cnt == 0) {
        // Synthetic fallback for unit tests / hosts without local checkpoints.
        const td = try makeM6TempDir(allocator, "m68_synth_q3");
        defer {
            removeDirRecursiveBestEffort(allocator, td);
            allocator.free(td);
        }
        const spath = try std.fmt.allocPrintSentinel(allocator, "{s}/synth_q3.amf", .{td}, 0);
        defer allocator.free(spath);
        const scfg: qwen3.ModelConfig = .{
            .arch = .qwen3_moe,
            .hidden_size = cfg.synth_hidden,
            .num_hidden_layers = cfg.synth_layers,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .intermediate_size = cfg.synth_hidden,
            .moe_intermediate_size = cfg.synth_hidden,
            .num_experts = 4,
            .num_experts_per_tok = 2,
            .vocab_size = cfg.synth_vocab,
            .max_position_embeddings = 1024,
            .quant_bits = .q4,
            .tie_word_embeddings = false,
        };
        try writeSyntheticQwen3AmfFile(allocator, spath, scfg, 0x68_0003);
        var pair: [2]M68PrefillRow = @splat(.{});
        const n = try benchQwen3PrefillPair(allocator, "synth-qwen3-moe", null, spath, scfg, false, cfg.small_prompt_short, null, &pair, &infer_swap_acc, &infer_page_acc, null);
        for (0..n) |i| {
            rows[row_cnt] = pair[i];
            row_cnt += 1;
        }
    }

    if (row_cnt < rows.len) {
        rows[row_cnt] = row_qwen4;
        row_cnt += 1;
    }

    const vm_after = try vmstat.Snapshot.capture();
    var ran_real_checkpoint = eagle3_rep.present;
    for (rows[0..row_cnt]) |row| {
        if (row.real_checkpoint) ran_real_checkpoint = true;
    }
    const m68_swap_policy: vmstat.SwapPolicy = if (ran_real_checkpoint) .host_strict else cfg.swap_policy;
    try vmstat.checkSwap(vm_before, vm_after, m68_swap_policy);
    if (m68_swap_policy == .host_strict and infer_swap_acc > 0) return error.SwapOccurred;

    return .{
        .g16 = g16,
        .prefill_rows = rows,
        .prefill_row_count = row_cnt,
        .eagle3 = eagle3_rep,
        .c15 = c15,
        .r9 = r9,
        .infer_swapouts_delta = infer_swap_acc,
        .infer_pageouts_delta = infer_page_acc,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM68(allocator: std.mem.Allocator) !M68Report {
    return runM68WithConfig(allocator, .{});
}

test "runM68WithConfig exercises G16 canary/Apple10, G15 wide prefill/tail-pruning A/B, C15 QoS/boundary cache, and R9 live-RAM" {
    const gpa = std.testing.allocator;
    const report = try runM68WithConfig(gpa, .{
        .use_real_checkpoints = false,
        .small_prompt_short = 128,
        .small_prompt_long = 128,
        .large_prompt_tokens = 128,
        .qos_bg_prefill_tokens = 256,
        .qos_decode_steps = 8,
        .synth_qwen4_experts = 16,
        .synth_qwen4_top_k = 2,
    });

    try std.testing.expect(report.g16.corrupted_slice_rejected);
    try std.testing.expect(report.g16.canary_cold_elapsed_us > 0.0);
    try std.testing.expect(report.g16.canary_warm_inbuf_elapsed_us > 0.0);
    try std.testing.expect(report.g16.max_abs_err_f16 < dequant.CANARY_TOL_F16);
    try std.testing.expect(report.prefill_row_count >= 2);
    for (report.prefill_rows[0..report.prefill_row_count]) |row| {
        try std.testing.expect(row.present);
        try std.testing.expect(row.wide_ms > 0.0);
        try std.testing.expect(row.aliased_saved_bytes > 0);
        try std.testing.expect(row.max_logit_diff < 0.05);
    }
    try std.testing.expect(report.c15.boundary_on_hit_tokens > report.c15.boundary_off_hit_tokens);
    try std.testing.expect(report.c15.boundary_hits >= 1);
    try std.testing.expect(report.c15.boundary_greedy_match);
    try std.testing.expect(report.c15.evict_first_evictions >= 1);
    try std.testing.expect(report.c15.canonical_survived);
    try std.testing.expect(report.r9.soft_cache_scaled_down);
    try std.testing.expect(report.r9.soft_granted_chunks < report.r9.soft_requested_chunks);
    try std.testing.expect(report.r9.strict_rejected);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "g16.corrupted_slice_rejected") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "qwen4_exp-512e-R2") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "c15.boundary_on") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "r9.strict_live_ram_rejected") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m68.swap.status") != null);
}

// ---------------------------------------------------------------------------
// M6.9 Multi-Generation Apple Silicon & NAX TensorOps Harness (`C16`, `G17`, Spike `S8`, ADR-0021)
// ---------------------------------------------------------------------------

pub const M69Config = struct {
    prefill_backend_mode: dequant.PrefillBackendMode = .auto,
    strict_nax: bool = false,
    bus_bandwidth_gbs_override: ?f64 = null,
    warmup_batches: u32 = 4,
    timed_batches: u32 = 4,
    dispatches_per_batch: u32 = 8,
    timeout_ms: u64 = 30_000,
    /// When `true` on `Apple10+` (`Spike S8`), sweeps `M = 64, 128, 512, 1024`
    /// across `N,K = 2048/4096`. Unit tests can pass `false` for compact shapes.
    full_s8_shapes: bool = true,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M69NaxKernelKind = enum(u8) {
    dense_f16 = 0,
    dense_bf16 = 1,
    dequant_q2 = 2,
    dequant_q3 = 3,
    dequant_q4 = 4,
    fp4_e2m1 = 5,

    pub fn label(self: M69NaxKernelKind) []const u8 {
        return switch (self) {
            .dense_f16 => "dense_f16",
            .dense_bf16 => "dense_bf16",
            .dequant_q2 => "dequant_q2",
            .dequant_q3 => "dequant_q3",
            .dequant_q4 => "dequant_q4",
            .fp4_e2m1 => "fp4_e2m1",
        };
    }

    pub fn hasSimdgroupBaseline(self: M69NaxKernelKind) bool {
        return self != .fp4_e2m1;
    }
};

pub const M69NaxSweepRow = struct {
    kind: M69NaxKernelKind = .dense_f16,
    m: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
    nax_us: f64 = 0.0,
    nax_tflops: f64 = 0.0,
    nax_gbs: f64 = 0.0,
    nax_bus_pct: f64 = 0.0,
    nax_stream_bus_pct: f64 = 0.0,
    simdgroup_us: f64 = 0.0,
    simdgroup_tflops: f64 = 0.0,
    speedup_vs_simdgroup: f64 = 0.0,
    max_abs_err_vs_cpu: f32 = 0.0,
    max_abs_err_vs_simdgroup: f32 = 0.0,
};

pub const M69_MAX_S8_ROWS: usize = 48;

pub const M69Report = struct {
    chip_profile: chip_profile_mod.ChipProfile,
    gpu_name_buf: [64]u8,
    gpu_name_len: usize,
    cpu_brand_buf: [128]u8,
    cpu_brand_len: usize,
    hw_model_buf: [128]u8,
    hw_model_len: usize,
    supports_apple9: bool,
    supports_apple10: bool,
    supports_apple11: bool,
    supports_nax: bool,

    has_dense_gemm_nax: bool,
    has_dequant_gemm_nax: bool,
    has_fp4_e2m1_gemm_nax: bool,

    requested_mode: dequant.PrefillBackendMode,
    requested_strict_nax: bool,
    requested_active_backend: dequant.PrefillMatmulBackend,
    requested_fallback_reason: dequant.NaxFallbackReason,
    canary_cold_elapsed_us: f64,
    canary_warm_inbuf_elapsed_us: f64,
    canary_max_abs_err_f16: f32,
    canary_max_abs_err_bf16: f32,
    canary_max_abs_err_q4: f32,
    canary_nax_tested: bool,
    canary_nax_demoted: bool,

    auto_gate_ok: bool,
    simdgroup_gate_ok: bool,
    nax_soft_gate_ok: bool,
    nax_strict_gate_ok: bool,
    sim_canary_demotion_ok: bool,
    sim_canary_strict_reject_ok: bool,

    s8_executed: bool,
    s8_rows: [M69_MAX_S8_ROWS]M69NaxSweepRow,
    s8_row_count: usize,

    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn gpuName(self: *const M69Report) []const u8 {
        return self.gpu_name_buf[0..self.gpu_name_len];
    }

    pub fn cpuBrand(self: *const M69Report) []const u8 {
        return self.cpu_brand_buf[0..self.cpu_brand_len];
    }

    pub fn hwModel(self: *const M69Report) []const u8 {
        return self.hw_model_buf[0..self.hw_model_len];
    }

    pub fn write(self: *const M69Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try out.print(
            \\M6.9 Multi-Generation ChipProfile & Metal 4 NAX TensorOps Gates (ADR-0021)
            \\m69.chip.generation              {s}
            \\m69.chip.tier                    {s}
            \\m69.chip.cpu_brand               {s}
            \\m69.chip.hw_model                {s}
            \\m69.chip.spec_bus_gbs            {d:.2}
            \\m69.chip.empirical_stream_gbs    {d:.2}
            \\m69.chip.bus_denominators        spec={d:.1} GB/s, empirical_stream={d:.1} GB/s
            \\m69.chip.bandwidth_source        {s}
            \\m69.gpu.name                     {s}
            \\m69.gpu.apple_family             {d}
            \\m69.gpu.supports_apple9          {s}
            \\m69.gpu.supports_apple10         {s}
            \\m69.gpu.supports_apple11         {s}
            \\m69.gpu.supports_nax             {s}
            \\m69.metallib.has_dense_gemm_nax  {s}
            \\m69.metallib.has_dequant_gemm_nax {s}
            \\m69.metallib.has_fp4_e2m1_gemm_nax {s}
            \\
        , .{
            self.chip_profile.generation.label(),
            self.chip_profile.tier.label(),
            self.cpuBrand(),
            self.hwModel(),
            self.chip_profile.spec_bus_gbs,
            self.chip_profile.empirical_stream_gbs,
            self.chip_profile.spec_bus_gbs,
            self.chip_profile.empirical_stream_gbs,
            self.chip_profile.bandwidth_source.label(),
            self.gpuName(),
            self.chip_profile.gpu_apple_family,
            if (self.supports_apple9) "yes" else "no",
            if (self.supports_apple10) "yes" else "no",
            if (self.supports_apple11) "yes" else "no",
            if (self.supports_nax) "yes" else "no",
            if (self.has_dense_gemm_nax) "yes" else "no",
            if (self.has_dequant_gemm_nax) "yes" else "no",
            if (self.has_fp4_e2m1_gemm_nax) "yes" else "no",
        });
        try out.print(
            \\m69.requested.backend_mode       {s}
            \\m69.requested.strict_nax         {s}
            \\m69.requested.active_backend     {s}
            \\m69.requested.fallback_reason    {s}
            \\m69.canary.cold_elapsed_us       {d:.1}
            \\m69.canary.warm_inbuf_elapsed_us {d:.1}
            \\m69.canary.max_abs_err_f16       {d:.6}
            \\m69.canary.max_abs_err_bf16      {d:.6}
            \\m69.canary.max_abs_err_q4        {d:.6}
            \\m69.canary.nax_tested            {s}
            \\m69.canary.nax_demoted           {s}
            \\m69.gate.auto                    {s}
            \\m69.gate.simdgroup               {s}
            \\m69.gate.nax_soft_fallback       {s}
            \\m69.gate.nax_strict              {s}
            \\m69.gate.sim_canary_demotion     {s}
            \\m69.gate.sim_canary_strict_rej   {s}
            \\
        , .{
            self.requested_mode.label(),
            if (self.requested_strict_nax) "yes" else "no",
            self.requested_active_backend.label(),
            self.requested_fallback_reason.label(),
            self.canary_cold_elapsed_us,
            self.canary_warm_inbuf_elapsed_us,
            self.canary_max_abs_err_f16,
            self.canary_max_abs_err_bf16,
            self.canary_max_abs_err_q4,
            if (self.canary_nax_tested) "yes" else "no",
            if (self.canary_nax_demoted) "yes" else "no",
            if (self.auto_gate_ok) "pass" else "fail",
            if (self.simdgroup_gate_ok) "pass" else "fail",
            if (self.nax_soft_gate_ok) "pass" else "fail",
            if (self.nax_strict_gate_ok) "pass" else "fail",
            if (self.sim_canary_demotion_ok) "pass" else "fail",
            if (self.sim_canary_strict_reject_ok) "pass" else "fail",
        });

        try out.writeAll("\nSpike S8 Apple10+ NAX Hardware Parity & TFLOP/s Sweep\n");
        if (!self.s8_executed) {
            try out.writeAll("spike_s8.nax_hw_status=skipped_requires_apple10\n");
        } else {
            try out.writeAll(
                \\spike_s8.nax_hw_status=executed
                \\kernel       shape              nax(us)   nax(TF/s)   nax(GB/s)   bus(%)    stream(%)   sg(us)    sg(TF/s)   speedup   max_err_cpu   max_err_sg
                \\
            );
            for (self.s8_rows[0..self.s8_row_count]) |row| {
                var sbuf: [40]u8 = undefined;
                const shape = std.fmt.bufPrint(&sbuf, "{d}x{d}x{d}", .{ row.m, row.n, row.k }) catch unreachable;
                try out.print(
                    \\{s: <12} {s: <18} {d: >7.1}   {d: >9.3}   {d: >9.2}   {d: >6.1}   {d: >9.1}   {d: >7.1}   {d: >9.3}   {d: >7.2}x   {d: >11.6}   {d: >10.6}
                    \\
                , .{
                    row.kind.label(),
                    shape,
                    row.nax_us,
                    row.nax_tflops,
                    row.nax_gbs,
                    row.nax_bus_pct,
                    row.nax_stream_bus_pct,
                    row.simdgroup_us,
                    row.simdgroup_tflops,
                    row.speedup_vs_simdgroup,
                    row.max_abs_err_vs_cpu,
                    row.max_abs_err_vs_simdgroup,
                });
            }
        }

        try out.print(
            \\
            \\M6.9 Overall Swap Check
            \\m69.swap.status                  ok
            \\m69.swap.swapouts_delta          {d}
            \\m69.swap.pageouts_delta          {d}
            \\
        , .{
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

const NaxFp4Params = extern struct {
    m: u32,
    n: u32,
    k: u32,
    num_groups: u32,
    row_bytes: u32,
    group_size: u32,
};

const M69_FP4_E2M1_LUT = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

fn decodeM69Fp4E2m1Nibble(nibble: u8) f32 {
    const mag = M69_FP4_E2M1_LUT[nibble & 7];
    return if ((nibble & 8) != 0) -mag else mag;
}

fn runM69SpikeS8Case(
    device: metal.Device,
    wired_budget: budget_mod.Budget,
    chip_profile: chip_profile_mod.ChipProfile,
    nax_pipes: dequant.DequantPipelines,
    sg_pipes: dequant.DequantPipelines,
    fp4_pipe: metal.Pipeline,
    compute: *metal.Compute,
    kind: M69NaxKernelKind,
    m: u32,
    n: u32,
    k: u32,
    cfg: M69Config,
) !M69NaxSweepRow {
    const m_sz: usize = m;
    const n_sz: usize = n;
    const k_sz: usize = k;
    const x_bytes: usize = amf.align64(m_sz * k_sz * @sizeOf(f16));
    const y_bytes: usize = amf.align64(m_sz * n_sz * @sizeOf(f16));

    const w_bytes_exact, const aux_bytes_exact, const bytes_per_dispatch = switch (kind) {
        .dense_f16, .dense_bf16 => blk: {
            const wb = n_sz * k_sz * @sizeOf(u16);
            break :blk .{ wb, @as(usize, 0), @as(u64, wb + m_sz * k_sz * 2 + m_sz * n_sz * 2) };
        },
        .dequant_q2 => blk: {
            const wb = try Q2.packedWeightBytes(n, k);
            const sb = try Q2.scaleBiasBytes(n, k);
            break :blk .{ wb, sb, @as(u64, wb + sb + m_sz * k_sz * 2 + m_sz * n_sz * 2) };
        },
        .dequant_q3 => blk: {
            const wb = try Q3.packedWeightBytes(n, k);
            const sb = try Q3.scaleBiasBytes(n, k);
            break :blk .{ wb, sb, @as(u64, wb + sb + m_sz * k_sz * 2 + m_sz * n_sz * 2) };
        },
        .dequant_q4 => blk: {
            const wb = try Q4.packedWeightBytes(n, k);
            const sb = try Q4.scaleBiasBytes(n, k);
            break :blk .{ wb, sb, @as(u64, wb + sb + m_sz * k_sz * 2 + m_sz * n_sz * 2) };
        },
        .fp4_e2m1 => blk: {
            const row_b = k_sz / 2;
            const num_g = k_sz / 64;
            const wb = n_sz * row_b;
            const sc = n_sz * num_g * @sizeOf(f16);
            break :blk .{ wb, sc, @as(u64, wb + sc + m_sz * k_sz * 2 + m_sz * n_sz * 2) };
        },
    };

    const w_bytes = amf.align64(w_bytes_exact);
    const aux_bytes = amf.align64(@max(aux_bytes_exact, 64));
    const arena_bytes = try page.alignUp(x_bytes + w_bytes + aux_bytes + 2 * y_bytes + 4 * page.APPLE_PAGE_SIZE);

    var arena = try arena_mod.WiredArena.init(arena_bytes, wired_budget);
    defer arena.deinit();

    const x_raw = try arena.allocAligned(x_bytes, 64);
    const w_raw = try arena.allocAligned(w_bytes, 64);
    const aux_raw = try arena.allocAligned(aux_bytes, 64);
    const y_nax_raw = try arena.allocAligned(y_bytes, 64);
    const y_sg_raw = try arena.allocAligned(y_bytes, 64);
    @memset(y_nax_raw, 0);
    @memset(y_sg_raw, 0);

    // Deterministic bounded signed activations in [-0.25, +0.25].
    const x_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, x_raw[0 .. m_sz * k_sz * 2]));
    for (0..m_sz) |mi| {
        for (0..k_sz) |ki| {
            const c: i32 = @as(i32, @intCast((mi * 17 + ki * 13 + 3) % 9)) - 4;
            x_f16[mi * k_sz + ki] = @floatCast(@as(f32, @floatFromInt(c)) * 0.0625);
        }
    }

    // Populate deterministic weights per kernel kind.
    switch (kind) {
        .dense_f16 => {
            const w_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, w_raw[0..w_bytes_exact]));
            for (0..n_sz) |ni| {
                for (0..k_sz) |ki| {
                    const c: i32 = @as(i32, @intCast((ni * 11 + ki * 7 + 5) % 9)) - 4;
                    w_f16[ni * k_sz + ki] = @floatCast(@as(f32, @floatFromInt(c)) * 0.03125);
                }
            }
        },
        .dense_bf16 => {
            const w_bf16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, w_raw[0..w_bytes_exact]));
            for (0..n_sz) |ni| {
                for (0..k_sz) |ki| {
                    const c: i32 = @as(i32, @intCast((ni * 11 + ki * 7 + 5) % 9)) - 4;
                    w_bf16[ni * k_sz + ki] = quant.f32ToBf16(@as(f32, @floatFromInt(c)) * 0.03125);
                }
            }
        },
        .dequant_q2, .dequant_q3, .dequant_q4 => {
            const num_g = k_sz / 64;
            const sbs: []quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, aux_raw[0..aux_bytes_exact]));
            var codes: [64]u8 = undefined;
            const mask: usize = switch (kind) {
                .dequant_q2 => 3,
                .dequant_q3 => 7,
                .dequant_q4 => 15,
                else => unreachable,
            };
            const bias_f: f32 = switch (kind) {
                .dequant_q2 => -0.046875,
                .dequant_q3 => -0.109375,
                .dequant_q4 => -0.1171875,
                else => unreachable,
            };
            const scale_f: f32 = if (kind == .dequant_q4) 0.015625 else 0.03125;
            const row_b = w_bytes_exact / n_sz;
            const grp_b = row_b / num_g;
            for (0..n_sz) |ni| {
                for (0..num_g) |gi| {
                    for (0..64) |i| {
                        codes[i] = @intCast((ni * 7 + gi * 5 + i * 3 + 1) & mask);
                    }
                    const dst = w_raw[ni * row_b + gi * grp_b ..][0..grp_b];
                    switch (kind) {
                        .dequant_q2 => Q2.packGroup(&codes, dst[0..comptime Q2.groupWeightBytes()]),
                        .dequant_q3 => Q3.packGroup(&codes, dst[0..comptime Q3.groupWeightBytes()]),
                        .dequant_q4 => Q4.packGroup(&codes, dst[0..comptime Q4.groupWeightBytes()]),
                        else => unreachable,
                    }
                    sbs[ni * num_g + gi] = .{
                        .scale = @floatCast(scale_f),
                        .bias = @floatCast(bias_f),
                    };
                }
            }
        },
        .fp4_e2m1 => {
            const row_b = k_sz / 2;
            const num_g = k_sz / 64;
            const scales: []f16 = @alignCast(std.mem.bytesAsSlice(f16, aux_raw[0..aux_bytes_exact]));
            for (0..n_sz) |ni| {
                for (0..row_b) |bi| {
                    const lo: u8 = @intCast((ni * 5 + bi * 3 + 1) & 0xF);
                    const hi: u8 = @intCast((ni * 7 + bi * 5 + 2) & 0xF);
                    w_raw[ni * row_b + bi] = lo | (hi << 4);
                }
                for (0..num_g) |gi| {
                    scales[ni * num_g + gi] = @floatCast(@as(f32, 0.015625));
                }
            }
        },
    }

    const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
    defer gpu_buf.close();
    try compute.makeResident(&.{gpu_buf});
    defer compute.removeResident(&.{gpu_buf}) catch |err| {
        std.debug.panic("removeResident failed during M6.9 S8 case cleanup: {}", .{err});
    };

    const x_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(x_raw.ptr) };
    const w_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(w_raw.ptr) };
    const aux_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(aux_raw.ptr) };
    const y_nax_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(y_nax_raw.ptr) };
    const y_sg_bind: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(y_sg_raw.ptr) };

    const encodeKernel = struct {
        fn run(
            pipes: dequant.DequantPipelines,
            fp4_p: metal.Pipeline,
            frame: *metal.Compute.Frame,
            k_kind: M69NaxKernelKind,
            xb: metal.BufferBinding,
            wb: metal.BufferBinding,
            ab: metal.BufferBinding,
            yb: metal.BufferBinding,
            mm: u32,
            nn: u32,
            kk: u32,
            barrier: bool,
        ) !void {
            switch (k_kind) {
                .dense_f16 => try pipes.encodePrefillDenseGemm(frame, .f16, .{
                    .x = xb,
                    .weight = wb,
                    .y = yb,
                    .m = mm,
                    .n = nn,
                    .k = kk,
                    .wide_tile = true,
                }, barrier),
                .dense_bf16 => try pipes.encodePrefillDenseGemm(frame, .bf16, .{
                    .x = xb,
                    .weight = wb,
                    .y = yb,
                    .m = mm,
                    .n = nn,
                    .k = kk,
                    .wide_tile = true,
                }, barrier),
                .dequant_q2 => try pipes.encodePrefillGemm(frame, .q2, .{
                    .x = xb,
                    .qweight = wb,
                    .scale_bias = ab,
                    .y = yb,
                    .m = mm,
                    .n = nn,
                    .k = kk,
                    .wide_tile = true,
                }, barrier),
                .dequant_q3 => try pipes.encodePrefillGemm(frame, .q3, .{
                    .x = xb,
                    .qweight = wb,
                    .scale_bias = ab,
                    .y = yb,
                    .m = mm,
                    .n = nn,
                    .k = kk,
                    .wide_tile = true,
                }, barrier),
                .dequant_q4 => try pipes.encodePrefillGemm(frame, .q4, .{
                    .x = xb,
                    .qweight = wb,
                    .scale_bias = ab,
                    .y = yb,
                    .m = mm,
                    .n = nn,
                    .k = kk,
                    .wide_tile = true,
                }, barrier),
                .fp4_e2m1 => {
                    const params: NaxFp4Params = .{
                        .m = mm,
                        .n = nn,
                        .k = kk,
                        .num_groups = kk / 64,
                        .row_bytes = kk / 2,
                        .group_size = 64,
                    };
                    const gx: u64 = (@as(u64, nn) + 63) / 64;
                    const gy: u64 = (@as(u64, mm) + 63) / 64;
                    try frame.encodeThreadgroups(
                        fp4_p,
                        &.{ xb, wb, ab, yb },
                        std.mem.asBytes(&params),
                        .{ gx, gy, 1 },
                        .{ 128, 1, 1 },
                        barrier,
                    );
                },
            }
        }
    }.run;

    const total_disps: u64 = @as(u64, cfg.timed_batches) * cfg.dispatches_per_batch;
    const flops_per_disp: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));

    // Warmup & time NAX kernel.
    var wsig: u64 = 0;
    for (0..cfg.warmup_batches) |_| {
        var frame = try compute.beginFrame(cfg.timeout_ms);
        errdefer frame.abort();
        for (0..cfg.dispatches_per_batch) |d| {
            try encodeKernel(nax_pipes, fp4_pipe, &frame, kind, x_bind, w_bind, aux_bind, y_nax_bind, m, n, k, d > 0);
        }
        wsig = try frame.commit();
    }
    try compute.wait(wsig, cfg.timeout_ms);

    var nax_sig: u64 = 0;
    const t_nax_0 = try vmstat.nowNs();
    for (0..cfg.timed_batches) |_| {
        var frame = try compute.beginFrame(cfg.timeout_ms);
        errdefer frame.abort();
        for (0..cfg.dispatches_per_batch) |d| {
            try encodeKernel(nax_pipes, fp4_pipe, &frame, kind, x_bind, w_bind, aux_bind, y_nax_bind, m, n, k, d > 0);
        }
        nax_sig = try frame.commit();
    }
    try compute.wait(nax_sig, cfg.timeout_ms);
    const t_nax_1 = try vmstat.nowNs();
    const nax_ns: u64 = @max(t_nax_1 -| t_nax_0, 1);
    const nax_us: f64 = (@as(f64, @floatFromInt(nax_ns)) / @as(f64, @floatFromInt(total_disps))) / 1000.0;
    const nax_tflops: f64 = (flops_per_disp * @as(f64, @floatFromInt(total_disps)) / @as(f64, @floatFromInt(nax_ns))) / 1000.0;
    const nax_gbs: f64 = (@as(f64, @floatFromInt(bytes_per_dispatch)) * @as(f64, @floatFromInt(total_disps))) / @as(f64, @floatFromInt(nax_ns));
    const nax_bus_pct: f64 = chip_profile.percentOfBus(nax_gbs);
    const nax_stream_bus_pct: f64 = chip_profile.empiricalBusUtilPct(nax_gbs);

    // Warmup & time `simdgroup_matrix` (`*_wide`) baseline when available.
    var sg_us: f64 = 0.0;
    var sg_tflops: f64 = 0.0;
    var speedup: f64 = 0.0;
    if (kind.hasSimdgroupBaseline()) {
        for (0..cfg.warmup_batches) |_| {
            var frame = try compute.beginFrame(cfg.timeout_ms);
            errdefer frame.abort();
            for (0..cfg.dispatches_per_batch) |d| {
                try encodeKernel(sg_pipes, fp4_pipe, &frame, kind, x_bind, w_bind, aux_bind, y_sg_bind, m, n, k, d > 0);
            }
            wsig = try frame.commit();
        }
        try compute.wait(wsig, cfg.timeout_ms);

        var sg_sig: u64 = 0;
        const t_sg_0 = try vmstat.nowNs();
        for (0..cfg.timed_batches) |_| {
            var frame = try compute.beginFrame(cfg.timeout_ms);
            errdefer frame.abort();
            for (0..cfg.dispatches_per_batch) |d| {
                try encodeKernel(sg_pipes, fp4_pipe, &frame, kind, x_bind, w_bind, aux_bind, y_sg_bind, m, n, k, d > 0);
            }
            sg_sig = try frame.commit();
        }
        try compute.wait(sg_sig, cfg.timeout_ms);
        const t_sg_1 = try vmstat.nowNs();
        const sg_ns: u64 = @max(t_sg_1 -| t_sg_0, 1);
        sg_us = (@as(f64, @floatFromInt(sg_ns)) / @as(f64, @floatFromInt(total_disps))) / 1000.0;
        sg_tflops = (flops_per_disp * @as(f64, @floatFromInt(total_disps)) / @as(f64, @floatFromInt(sg_ns))) / 1000.0;
        speedup = if (sg_tflops > 0.0) nax_tflops / sg_tflops else 0.0;
    }

    // Full-tensor finiteness & `NAX vs simdgroup` parity check + sampled exact CPU fp32 reference check.
    const y_nax: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, y_nax_raw[0 .. m_sz * n_sz * 2]));
    const y_sg: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, y_sg_raw[0 .. m_sz * n_sz * 2]));
    var max_err_sg: f32 = 0.0;
    for (0..m_sz * n_sz) |idx| {
        const gn: f32 = @floatCast(y_nax[idx]);
        if (!std.math.isFinite(gn)) return error.NonFiniteOutput;
        if (kind.hasSimdgroupBaseline()) {
            const gs: f32 = @floatCast(y_sg[idx]);
            if (!std.math.isFinite(gs)) return error.NonFiniteOutput;
            const d = @abs(gn - gs);
            if (d > max_err_sg) max_err_sg = d;
        }
    }

    const row_samples: usize = @min(m_sz, 16);
    const col_samples: usize = @min(n_sz, 32);
    const row_step: usize = @max(@as(usize, 1), m_sz / row_samples);
    const col_step: usize = @max(@as(usize, 1), n_sz / col_samples);
    var max_err_cpu: f32 = 0.0;
    var deq_grp: [64]f32 = undefined;
    var ri: usize = 0;
    while (ri < m_sz) : (ri += row_step) {
        const x_row = x_f16[ri * k_sz ..][0..k_sz];
        var ci: usize = 0;
        while (ci < n_sz) : (ci += col_step) {
            var acc: f32 = 0.0;
            switch (kind) {
                .dense_f16 => {
                    const w_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, w_raw[0..w_bytes_exact]));
                    const w_row = w_f16[ci * k_sz ..][0..k_sz];
                    for (0..k_sz) |ki| acc += @as(f32, @floatCast(x_row[ki])) * @as(f32, @floatCast(w_row[ki]));
                },
                .dense_bf16 => {
                    const w_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, w_raw[0..w_bytes_exact]));
                    const w_row = w_bf16[ci * k_sz ..][0..k_sz];
                    for (0..k_sz) |ki| acc += @as(f32, @floatCast(x_row[ki])) * quant.bf16ToF32(w_row[ki]);
                },
                .dequant_q2, .dequant_q3, .dequant_q4 => {
                    const num_g = k_sz / 64;
                    const row_b = w_bytes_exact / n_sz;
                    const grp_b = row_b / num_g;
                    const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, aux_raw[0..aux_bytes_exact]));
                    for (0..num_g) |gi| {
                        const src = w_raw[ci * row_b + gi * grp_b ..][0..grp_b];
                        const sb = sbs[ci * num_g + gi];
                        switch (kind) {
                            .dequant_q2 => Q2.dequantizeGroup(src[0..comptime Q2.groupWeightBytes()], sb, &deq_grp),
                            .dequant_q3 => Q3.dequantizeGroup(src[0..comptime Q3.groupWeightBytes()], sb, &deq_grp),
                            .dequant_q4 => Q4.dequantizeGroup(src[0..comptime Q4.groupWeightBytes()], sb, &deq_grp),
                            else => unreachable,
                        }
                        for (0..64) |i| {
                            acc += @as(f32, @floatCast(x_row[gi * 64 + i])) * deq_grp[i];
                        }
                    }
                },
                .fp4_e2m1 => {
                    const row_b = k_sz / 2;
                    const num_g = k_sz / 64;
                    const scales: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, aux_raw[0..aux_bytes_exact]));
                    for (0..num_g) |gi| {
                        const s: f32 = @floatCast(scales[ci * num_g + gi]);
                        for (0..32) |bi| {
                            const packed_byte = w_raw[ci * row_b + gi * 32 + bi];
                            const w0: f32 = @floatCast(@as(f16, @floatCast(decodeM69Fp4E2m1Nibble(packed_byte & 0xF) * s)));
                            const w1: f32 = @floatCast(@as(f16, @floatCast(decodeM69Fp4E2m1Nibble(packed_byte >> 4) * s)));
                            acc += @as(f32, @floatCast(x_row[gi * 64 + bi * 2])) * w0;
                            acc += @as(f32, @floatCast(x_row[gi * 64 + bi * 2 + 1])) * w1;
                        }
                    }
                },
            }
            const got: f32 = @floatCast(y_nax[ri * n_sz + ci]);
            const d = @abs(got - acc);
            if (d > max_err_cpu) max_err_cpu = d;
        }
    }

    return .{
        .kind = kind,
        .m = m,
        .n = n,
        .k = k,
        .nax_us = nax_us,
        .nax_tflops = nax_tflops,
        .nax_gbs = nax_gbs,
        .nax_bus_pct = nax_bus_pct,
        .nax_stream_bus_pct = nax_stream_bus_pct,
        .simdgroup_us = sg_us,
        .simdgroup_tflops = sg_tflops,
        .speedup_vs_simdgroup = speedup,
        .max_abs_err_vs_cpu = max_err_cpu,
        .max_abs_err_vs_simdgroup = max_err_sg,
    };
}

/// Runs Milestone M6.9 (`C16` + `G17` + `Spike S8`, `ADR-0021`):
/// - Section 1 (any Apple Silicon host): validates unified `.metallib` `*_nax`
///   symbols, `ChipProfile` resolution, `.auto`/`.simdgroup`/`.nax` fallback &
///   strict-mode rejection, and simulated canary demotion.
/// - Section 2 (`Spike S8` on `Apple10+` GPUs only): sweeps `ami_dense_gemm_nax`
///   (`f16`, `bf16`), `ami_dequant_gemm_nax` (`q2`, `q3`, `q4` group-64), and
///   `ami_fp4_e2m1_gemm_nax` against `simdgroup_matrix` (`*_wide`) and CPU `fp32`
///   references. On `Apple9` (M4) and earlier, records `s8_executed = false` and
///   emits `spike_s8.nax_hw_status=skipped_requires_apple10` without fabricating
///   `NAX` hardware numbers.
pub fn runM69WithConfig(allocator: std.mem.Allocator, cfg: M69Config) !M69Report {
    _ = allocator;
    if (cfg.timed_batches == 0 or cfg.dispatches_per_batch == 0 or cfg.dispatches_per_batch > MAX_DISPATCHES_PER_FRAME) {
        return error.InvalidConfig;
    }

    const vm_before = try vmstat.Snapshot.capture();
    const facts = try sysinfo.Facts.read();
    var dev = try metal.Device.open();
    defer dev.close();
    const dev_info = try dev.info();
    const lib = try metal.Library.openEmbedded(dev);
    defer lib.close();

    const profile = chip_profile_mod.ChipProfile.resolve(
        facts,
        dev_info.name(),
        dev_info.appleGpuFamily(),
        cfg.bus_bandwidth_gbs_override,
    );

    const has_dense_nax = try lib.hasFunction("ami_dense_gemm_nax");
    const has_dequant_nax = try lib.hasFunction("ami_dequant_gemm_nax");
    const has_fp4_nax = try lib.hasFunction("ami_fp4_e2m1_gemm_nax");

    // Requested backend mode & startup canary check.
    var req_pipes = try dequant.DequantPipelines.initWithOptions(dev, lib, .{
        .backend_mode = cfg.prefill_backend_mode,
        .strict_nax = cfg.strict_nax,
    });
    defer req_pipes.close();
    const req_canary = try req_pipes.runStartupNumericalCanaryProfileMut(&dev);

    // Gate 1: `.auto` mode.
    var auto_gate_ok = false;
    {
        var p = try dequant.DequantPipelines.initWithOptions(dev, lib, .{ .backend_mode = .auto, .strict_nax = false });
        defer p.close();
        _ = try p.runStartupNumericalCanaryMut(&dev);
        auto_gate_ok = if (dev_info.supportsNaxTensorOps())
            (p.activeBackend().isNax() and p.naxFallbackReason() == .none)
        else
            (p.activeBackend() == .simdgroup_apple9 and p.naxFallbackReason() == .unsupported_gpu_family);
    }

    // Gate 2: `.simdgroup` forced mode.
    var simdgroup_gate_ok = false;
    {
        var p = try dequant.DequantPipelines.initWithOptions(dev, lib, .{ .backend_mode = .simdgroup, .strict_nax = false });
        defer p.close();
        _ = try p.runStartupNumericalCanaryMut(&dev);
        simdgroup_gate_ok = (p.activeBackend() == .simdgroup_apple9 and p.naxFallbackReason() == .forced_simdgroup);
    }

    // Gate 3: `.nax` soft mode (`strict_nax = false`).
    var nax_soft_gate_ok = false;
    {
        var p = try dequant.DequantPipelines.initWithOptions(dev, lib, .{ .backend_mode = .nax, .strict_nax = false });
        defer p.close();
        _ = try p.runStartupNumericalCanaryMut(&dev);
        nax_soft_gate_ok = if (dev_info.supportsNaxTensorOps())
            p.activeBackend().isNax()
        else
            (p.activeBackend() == .simdgroup_apple9 and p.naxFallbackReason() == .unsupported_gpu_family);
    }

    // Gate 4: `.nax` strict mode (`strict_nax = true`).
    var nax_strict_gate_ok = false;
    if (!dev_info.supportsNaxTensorOps()) {
        if (dequant.DequantPipelines.initWithOptions(dev, lib, .{ .backend_mode = .nax, .strict_nax = true })) |p| {
            p.close();
            nax_strict_gate_ok = false;
        } else |err| {
            nax_strict_gate_ok = (err == error.NaxRequiresApple10Gpu);
        }
    } else {
        var p = try dequant.DequantPipelines.initWithOptions(dev, lib, .{ .backend_mode = .nax, .strict_nax = true });
        defer p.close();
        _ = try p.runStartupNumericalCanaryMut(&dev);
        nax_strict_gate_ok = p.activeBackend().isNax();
    }

    // Gate 5: Simulated NAX canary failure -> automatic atomic demotion to `simdgroup_apple9`.
    var sim_canary_demotion_ok = false;
    {
        var p = try dequant.DequantPipelines.initWithOptions(dev, lib, .{
            .backend_mode = .auto,
            .strict_nax = false,
            .simulate_nax_canary_failure = true,
        });
        defer p.close();
        const prof = try p.runStartupNumericalCanaryProfileMut(&dev);
        sim_canary_demotion_ok = prof.cold.nax_tested and prof.cold.nax_demoted and
            p.activeBackend() == .simdgroup_apple9 and
            p.naxFallbackReason() == .nax_canary_failed;
    }

    // Gate 6: Simulated NAX canary failure under `strict_nax = true` -> hard error.
    var sim_canary_strict_reject_ok = false;
    {
        const p = try dequant.DequantPipelines.initWithOptions(dev, lib, .{
            .backend_mode = .auto,
            .strict_nax = true,
            .simulate_nax_canary_failure = true,
        });
        defer p.close();
        if (p.runStartupNumericalCanary(&dev)) |_| {
            sim_canary_strict_reject_ok = false;
        } else |err| {
            sim_canary_strict_reject_ok = (err == error.MetallibNumericalCanaryFailed);
        }
    }

    // Section 2: `Spike S8` hardware parity & TFLOP/s sweep (ONLY on `Apple10+`).
    var s8_rows: [M69_MAX_S8_ROWS]M69NaxSweepRow = @splat(.{});
    var s8_row_count: usize = 0;
    var s8_executed = false;

    if (dev_info.supportsNaxTensorOps()) {
        const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});
        var nax_pipes = try dequant.DequantPipelines.initWithOptions(dev, lib, .{
            .backend_mode = .nax,
            .strict_nax = cfg.strict_nax,
        });
        defer nax_pipes.close();
        _ = try nax_pipes.runStartupNumericalCanaryMut(&dev);

        if (nax_pipes.useNaxPrefill()) {
            const sg_pipes = try dequant.DequantPipelines.initWithOptions(dev, lib, .{
                .backend_mode = .simdgroup,
                .strict_nax = false,
            });
            defer sg_pipes.close();

            const fp4_pipe = try metal.Pipeline.initSpecialized(dev, lib, "ami_fp4_e2m1_gemm_nax", &.{
                .{ .index = 1, .value = .{ .u32 = 64 } },
            });
            defer fp4_pipe.close();

            var compute = try metal.Compute.initWithFrames(dev, 2);
            defer compute.close();

            const kinds = [_]M69NaxKernelKind{
                .dense_f16,
                .dense_bf16,
                .dequant_q2,
                .dequant_q3,
                .dequant_q4,
                .fp4_e2m1,
            };
            const full_ms = [_]u32{ 64, 128, 512, 1024 };
            const full_nks = [_][2]u32{ .{ 2048, 2048 }, .{ 4096, 4096 } };
            const test_ms = [_]u32{64};
            const test_nks = [_][2]u32{.{ 128, 128 }};

            const ms: []const u32 = if (cfg.full_s8_shapes) &full_ms else &test_ms;
            const nks: []const [2]u32 = if (cfg.full_s8_shapes) &full_nks else &test_nks;

            for (kinds) |kind| {
                for (nks) |nk| {
                    for (ms) |m| {
                        if (s8_row_count >= M69_MAX_S8_ROWS) break;
                        s8_rows[s8_row_count] = try runM69SpikeS8Case(
                            dev,
                            wired_budget,
                            profile,
                            nax_pipes,
                            sg_pipes,
                            fp4_pipe,
                            &compute,
                            kind,
                            m,
                            nk[0],
                            nk[1],
                            cfg,
                        );
                        s8_row_count += 1;
                    }
                }
            }
            s8_executed = (s8_row_count > 0);
        }
    }

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, cfg.swap_policy);

    var gpu_name_buf: [64]u8 = @splat(0);
    const gpu_s = dev_info.name();
    const gpu_len = @min(gpu_s.len, gpu_name_buf.len);
    @memcpy(gpu_name_buf[0..gpu_len], gpu_s[0..gpu_len]);

    var cpu_brand_buf: [128]u8 = @splat(0);
    const brand_s = facts.cpuBrand();
    const brand_len = @min(brand_s.len, cpu_brand_buf.len);
    @memcpy(cpu_brand_buf[0..brand_len], brand_s[0..brand_len]);

    var hw_model_buf: [128]u8 = @splat(0);
    const model_s = facts.hwModel();
    const model_len = @min(model_s.len, hw_model_buf.len);
    @memcpy(hw_model_buf[0..model_len], model_s[0..model_len]);

    return .{
        .chip_profile = profile,
        .gpu_name_buf = gpu_name_buf,
        .gpu_name_len = gpu_len,
        .cpu_brand_buf = cpu_brand_buf,
        .cpu_brand_len = brand_len,
        .hw_model_buf = hw_model_buf,
        .hw_model_len = model_len,
        .supports_apple9 = dev_info.supportsApple9(),
        .supports_apple10 = dev_info.supportsApple10(),
        .supports_apple11 = dev_info.supportsApple11(),
        .supports_nax = dev_info.supportsNaxTensorOps(),
        .has_dense_gemm_nax = has_dense_nax,
        .has_dequant_gemm_nax = has_dequant_nax,
        .has_fp4_e2m1_gemm_nax = has_fp4_nax,
        .requested_mode = cfg.prefill_backend_mode,
        .requested_strict_nax = cfg.strict_nax,
        .requested_active_backend = req_pipes.activeBackend(),
        .requested_fallback_reason = req_pipes.naxFallbackReason(),
        .canary_cold_elapsed_us = req_canary.cold.elapsed_us,
        .canary_warm_inbuf_elapsed_us = req_canary.warm_elapsed_us,
        .canary_max_abs_err_f16 = req_canary.cold.max_abs_err_f16,
        .canary_max_abs_err_bf16 = req_canary.cold.max_abs_err_bf16,
        .canary_max_abs_err_q4 = req_canary.cold.max_abs_err_q4,
        .canary_nax_tested = req_canary.cold.nax_tested,
        .canary_nax_demoted = req_canary.cold.nax_demoted,
        .auto_gate_ok = auto_gate_ok,
        .simdgroup_gate_ok = simdgroup_gate_ok,
        .nax_soft_gate_ok = nax_soft_gate_ok,
        .nax_strict_gate_ok = nax_strict_gate_ok,
        .sim_canary_demotion_ok = sim_canary_demotion_ok,
        .sim_canary_strict_reject_ok = sim_canary_strict_reject_ok,
        .s8_executed = s8_executed,
        .s8_rows = s8_rows,
        .s8_row_count = s8_row_count,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM69(allocator: std.mem.Allocator) !M69Report {
    return runM69WithConfig(allocator, .{});
}

test "runM69WithConfig verifies metallib NAX symbols, ChipProfile, fallback/demotion gates, and Apple9 S8 skip" {
    const gpa = std.testing.allocator;
    const report = try runM69WithConfig(gpa, .{
        .prefill_backend_mode = .auto,
        .strict_nax = false,
        .bus_bandwidth_gbs_override = 546.0,
        .warmup_batches = 1,
        .timed_batches = 1,
        .dispatches_per_batch = 2,
        .full_s8_shapes = false,
    });

    try std.testing.expectApproxEqAbs(@as(f64, 546.0), report.chip_profile.spec_bus_gbs, 1e-6);
    try std.testing.expectEqual(chip_profile_mod.BandwidthSource.user_override, report.chip_profile.bandwidth_source);
    try std.testing.expect(report.has_dense_gemm_nax);
    try std.testing.expect(report.has_dequant_gemm_nax);
    try std.testing.expect(report.has_fp4_e2m1_gemm_nax);
    try std.testing.expect(report.auto_gate_ok);
    try std.testing.expect(report.simdgroup_gate_ok);
    try std.testing.expect(report.nax_soft_gate_ok);
    try std.testing.expect(report.nax_strict_gate_ok);
    try std.testing.expect(report.sim_canary_demotion_ok);
    try std.testing.expect(report.sim_canary_strict_reject_ok);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m69.metallib.has_dense_gemm_nax  yes") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m69.metallib.has_dequant_gemm_nax yes") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m69.metallib.has_fp4_e2m1_gemm_nax yes") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m69.chip.empirical_stream_gbs") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m69.chip.bus_denominators        spec=546.0 GB/s, empirical_stream=455.0 GB/s") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m69.gate.sim_canary_demotion     pass") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "m69.gate.sim_canary_strict_rej   pass") != null);
    if (!report.supports_nax) {
        try std.testing.expect(!report.s8_executed);
        try std.testing.expectEqual(@as(usize, 0), report.s8_row_count);
        try std.testing.expect(std.mem.indexOf(u8, rendered, "spike_s8.nax_hw_status=skipped_requires_apple10") != null);
    } else {
        try std.testing.expect(report.s8_executed);
        try std.testing.expect(report.s8_row_count >= 6);
        try std.testing.expect(std.mem.indexOf(u8, rendered, "spike_s8.nax_hw_status=executed") != null);
    }
}

// ===========================================================================
// Milestone M7: `aminfer bench-m7` Suite
// (R7/G11 MLA+CSA2 FP4 KV, G10 Mega-mHC, C10 Engram, W11/D10 deepseek41 CED +
//  DSpark, X1-X3 TB4 TCP / TB5 RDMA-probed 2-rank & 4-rank Expert Parallelism)
// ===========================================================================

pub const M7Config = struct {
    bus_bandwidth_gbs_override: ?f64 = null,
    mla_kv_len: u32 = 2048,
    mla_swa_window: u32 = 256,
    mla_top_k_blocks: u32 = 16,
    mhc_hidden_size: u32 = 4096,
    gpu_warmup: u32 = 8,
    gpu_iters: u32 = 32,
    engram_rows: u32 = 2048,
    engram_cold_lookups: u32 = 16,
    engram_warm_lookups: u32 = 64,
    ced_decode_steps: u32 = 16,
    cluster_4rank_iters: u32 = 16,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M7Report = struct {
    chip_profile: chip_profile_mod.ChipProfile,
    gpu_name_buf: [64]u8,
    gpu_name_len: usize,

    // Section 1: R7 + G11 MLA FP4 KV (`890 B/tok`) & CSA2 (`Full` / `Reindex` / `Reuse` + SWA)
    deepseek41_fp4_bytes_per_tok: u32,
    deepseek41_fp16_mla_bytes_per_tok: u32,
    deepseek41_unabsorbed_fp16_bytes_per_tok: u32,
    fp4_latent_max_abs_err: f32,
    fp4_latent_rmse: f32,
    fp4_rope_e4m3_max_abs_err: f32,
    mla_bench_kv_len: u32,
    mla_kv_bytes_shared_3layers: usize,
    mla_kv_bytes_unshared_3layers: usize,
    mla_full_us: f64,
    mla_reindex_us: f64,
    mla_reuse_us: f64,
    mla_heap_delta: vmstat.HeapDelta,

    // Section 2: G10 Single-Pass Mega-mHC (`mhc_single_pass` + `mhc_post_mix`)
    mhc_streams: u32,
    mhc_hidden_size: u32,
    mhc_m1_us: f64,
    mhc_m1_gbs: f64,
    mhc_m64_us: f64,
    mhc_m64_gbs: f64,
    mhc_heap_delta: vmstat.HeapDelta,

    // Section 3: C10 Engram (`F_NOCACHE` multi-shard cold vs `PlePageCache` hit vs `r >= 1` reuse)
    engram_shards: u32,
    engram_rows: u32,
    engram_heads: u32,
    engram_cold_us: f64,
    engram_cold_nvme_reads: u64,
    engram_hit_us: f64,
    engram_hit_nvme_reads: u64,
    engram_loop_us: f64,
    engram_loop_nvme_reads: u64,
    engram_heap_delta: vmstat.HeapDelta,

    // Section 4: W11 + D10 Synthetic `deepseek41` CED 2-phase + `DSpark` speculative decoding
    ced_encoder_layers: u32,
    ced_decoder_layers: u32,
    ced_prefill_ms: f64,
    ced_decode_ms_per_tok: f64,
    ced_decode_tok_s: f64,
    ced_encoder_decode_dispatches: u64,
    ced_engram_r_ge1_nvme_reads: u64,
    ced_heap_delta: vmstat.HeapDelta,
    dspark_decode_ms_per_tok: f64,
    dspark_decode_tok_s: f64,
    dspark_mean_accept: f64,
    dspark_speedup: f64,
    dspark_greedy_match: bool,
    dspark_encoder_decode_dispatches: u64,
    dspark_heap_delta: vmstat.HeapDelta,

    // Section 5: X1-X3 TB5 RDMA probe + live 2-rank & 4-rank loopback TCP cluster
    rdma_probe: transport.RdmaProbeResult,
    auto_transport: transport.TransportKind,
    strict_tb5_reject_ok: bool,
    cluster_2r_greedy_match: bool,
    cluster_2r_encoder_decode_dispatches: u64,
    cluster_2r_dispatches: u64,
    cluster_2r_remote_assignments: u64,
    cluster_2r_rpc_us: f64,
    cluster_2r_bytes_transferred: u64,
    cluster_2r_heap_delta: vmstat.HeapDelta,
    cluster_4r_m1_max_abs_err: f32,
    cluster_4r_m8_max_abs_err: f32,
    cluster_4r_dispatches: u64,
    cluster_4r_remote_assignments: u64,
    cluster_4r_rpc_us: f64,
    cluster_4r_bytes_transferred: u64,
    cluster_4r_heap_delta: vmstat.HeapDelta,

    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn gpuName(self: *const M7Report) []const u8 {
        return self.gpu_name_buf[0..self.gpu_name_len];
    }

    pub fn write(self: *const M7Report, out: *std.Io.Writer) std.Io.Writer.Error!void {
        const ratio_vs_fp16_mla = @as(f64, @floatFromInt(self.deepseek41_fp16_mla_bytes_per_tok)) /
            @as(f64, @floatFromInt(self.deepseek41_fp4_bytes_per_tok));
        const ratio_vs_unabsorbed = @as(f64, @floatFromInt(self.deepseek41_unabsorbed_fp16_bytes_per_tok)) /
            @as(f64, @floatFromInt(self.deepseek41_fp4_bytes_per_tok));
        const kv_saved_bytes = self.mla_kv_bytes_unshared_3layers - self.mla_kv_bytes_shared_3layers;
        const kv_saved_pct = if (self.mla_kv_bytes_unshared_3layers > 0)
            (@as(f64, @floatFromInt(kv_saved_bytes)) / @as(f64, @floatFromInt(self.mla_kv_bytes_unshared_3layers))) * 100.0
        else
            0.0;
        const bus_gbs = if (self.chip_profile.spec_bus_gbs > 0.0) self.chip_profile.spec_bus_gbs else M4_BUS_BANDWIDTH_GBS;
        const auto_label: []const u8 = switch (self.auto_transport) {
            .tb4_tcp => "tb4_tcp",
            .tb5_rdma => "tb5_rdma",
            .auto => "auto",
        };

        try out.print(
            \\== aminfer M7 benchmark (R7/G11 MLA+CSA2 FP4, G10 Mega-mHC, C10 Engram, W11/D10 deepseek41 CED+DSpark, X1-X3 Cluster) ==
            \\m7.host.gpu                      {s} ({s})
            \\m7.host.spec_bus_gbs             {d:.1}
            \\
            \\-- Section 1: R7 + G11 MLA FP4 KV (890 B/tok) & CSA2 (Full/Reindex/Reuse + SWA) --
            \\m7.r7.deepseek41_fp4_b_per_tok   {d} (ratio={d:.2}x vs {d} B/tok FP16-MLA; {d:.1}x vs {d} B/tok unabsorbed FP16 K+V)
            \\m7.r7.fp4_latent_err             max_abs={d:.4} rmse={d:.4}
            \\m7.r7.fp4_rope_e4m3_err          max_abs={d:.4}
            \\m7.g11.mla_csa2_kv_len           {d}
            \\m7.g11.mla_csa2_kv_bytes_3layer  shared={d} unshared={d} saved={d} ({d:.1}%)
            \\m7.g11.mla_csa2_latency_us       full={d:.2} reindex={d:.2} reuse={d:.2}
            \\m7.g11.malloc_blocks_delta       {d}
            \\
            \\-- Section 2: G10 Single-Pass Mega-mHC (4 streams, Sinkhorn-Knopp Birkhoff) --
            \\m7.g10.mhc_shape                 streams={d} hidden={d}
            \\m7.g10.mhc_m1_decode             latency_us={d:.2} effective_gbs={d:.2} ({d:.1}% of bus)
            \\m7.g10.mhc_m64_prefill           latency_us={d:.2} effective_gbs={d:.2} ({d:.1}% of bus)
            \\m7.g10.malloc_blocks_delta       {d}
            \\
        , .{
            self.gpuName(),
            self.chip_profile.generation.label(),
            bus_gbs,
            self.deepseek41_fp4_bytes_per_tok,
            ratio_vs_fp16_mla,
            self.deepseek41_fp16_mla_bytes_per_tok,
            ratio_vs_unabsorbed,
            self.deepseek41_unabsorbed_fp16_bytes_per_tok,
            self.fp4_latent_max_abs_err,
            self.fp4_latent_rmse,
            self.fp4_rope_e4m3_max_abs_err,
            self.mla_bench_kv_len,
            self.mla_kv_bytes_shared_3layers,
            self.mla_kv_bytes_unshared_3layers,
            kv_saved_bytes,
            kv_saved_pct,
            self.mla_full_us,
            self.mla_reindex_us,
            self.mla_reuse_us,
            self.mla_heap_delta.blocks_in_use,
            self.mhc_streams,
            self.mhc_hidden_size,
            self.mhc_m1_us,
            self.mhc_m1_gbs,
            (self.mhc_m1_gbs / bus_gbs) * 100.0,
            self.mhc_m64_us,
            self.mhc_m64_gbs,
            (self.mhc_m64_gbs / bus_gbs) * 100.0,
            self.mhc_heap_delta.blocks_in_use,
        });
        try out.print(
            \\-- Section 3: C10 Engram Multi-Head F_NOCACHE Lookup & Loop Reuse --
            \\m7.c10.engram_config             shards={d} rows={d} heads={d}
            \\m7.c10.engram_cold_ssd           latency_us={d:.2} nvme_reads={d}
            \\m7.c10.engram_cache_hit          latency_us={d:.2} nvme_reads={d}
            \\m7.c10.engram_loop_r_ge1         latency_us={d:.2} nvme_reads={d}
            \\m7.c10.malloc_blocks_delta       {d}
            \\
            \\-- Section 4: W11 + D10 Synthetic deepseek41 CED 2-Phase + DSpark Speculative Decode --
            \\m7.w11.ced_layers                encoder={d} decoder={d}
            \\m7.w11.ced_prefill_ms            {d:.3}
            \\m7.w11.ced_decode                ms_per_tok={d:.3} tok_s={d:.2} encoder_decode_dispatches={d} engram_r_ge1_nvme_reads={d}
            \\m7.w11.malloc_blocks_delta       {d}
            \\m7.d10.dspark_decode             ms_per_tok={d:.3} tok_s={d:.2} mean_accept={d:.2} speedup={d:.2}x greedy_match={s} encoder_decode_dispatches={d}
            \\m7.d10.malloc_blocks_delta       {d}
            \\
        , .{
            self.engram_shards,
            self.engram_rows,
            self.engram_heads,
            self.engram_cold_us,
            self.engram_cold_nvme_reads,
            self.engram_hit_us,
            self.engram_hit_nvme_reads,
            self.engram_loop_us,
            self.engram_loop_nvme_reads,
            self.engram_heap_delta.blocks_in_use,
            self.ced_encoder_layers,
            self.ced_decoder_layers,
            self.ced_prefill_ms,
            self.ced_decode_ms_per_tok,
            self.ced_decode_tok_s,
            self.ced_encoder_decode_dispatches,
            self.ced_engram_r_ge1_nvme_reads,
            self.ced_heap_delta.blocks_in_use,
            self.dspark_decode_ms_per_tok,
            self.dspark_decode_tok_s,
            self.dspark_mean_accept,
            self.dspark_speedup,
            if (self.dspark_greedy_match) "yes" else "no",
            self.dspark_encoder_decode_dispatches,
            self.dspark_heap_delta.blocks_in_use,
        });
        try out.print(
            \\-- Section 5: X1-X3 TB5 RDMA Probe & Live Loopback TCP Cluster --
            \\m7.x1.tb5_rdma_hw                {s} (driver_lib_found={s} devices={d} reason={s})
            \\m7.x1.transport_selection        auto={s} strict_tb5_reject={s}
            \\m7.x2.cluster_2rank_ced          greedy_match={s} encoder_decode_dispatches={d} dispatches={d} remote_assignments={d} rpc_us={d:.2} bytes_transferred={d}
            \\m7.x2.cluster_2rank_malloc_delta {d}
            \\m7.x3.cluster_4rank_moe          m1_max_err={d:.6} m8_max_err={d:.6} dispatches={d} remote_assignments={d} rpc_us={d:.2} bytes_transferred={d}
            \\m7.x3.cluster_4rank_malloc_delta {d}
            \\tier3_full_552b_status=deferred_requires_512gb_ultra_or_multi_mac_tb5_rdma_cluster
            \\m7.vm.swapouts_delta             {d}
            \\m7.vm.pageouts_delta             {d}
            \\
        , .{
            if (self.rdma_probe.available) "available" else "unavailable",
            if (self.rdma_probe.driver_lib_found) "yes" else "no",
            self.rdma_probe.device_count,
            self.rdma_probe.reason,
            auto_label,
            if (self.strict_tb5_reject_ok) "pass" else "fail",
            if (self.cluster_2r_greedy_match) "yes" else "no",
            self.cluster_2r_encoder_decode_dispatches,
            self.cluster_2r_dispatches,
            self.cluster_2r_remote_assignments,
            self.cluster_2r_rpc_us,
            self.cluster_2r_bytes_transferred,
            self.cluster_2r_heap_delta.blocks_in_use,
            self.cluster_4r_m1_max_abs_err,
            self.cluster_4r_m8_max_abs_err,
            self.cluster_4r_dispatches,
            self.cluster_4r_remote_assignments,
            self.cluster_4r_rpc_us,
            self.cluster_4r_bytes_transferred,
            self.cluster_4r_heap_delta.blocks_in_use,
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
            vmstat.Snapshot.pageoutDelta(self.vm_before, self.vm_after),
        });
    }
};

pub fn runM7WithConfig(allocator: std.mem.Allocator, cfg: M7Config) !M7Report {
    const facts = try sysinfo.Facts.read();
    const dev = try metal.Device.open();
    defer dev.close();
    const dev_info = try dev.info();
    const lib = try metal.Library.openEmbedded(dev);
    defer lib.close();
    const profile = chip_profile_mod.ChipProfile.resolve(
        facts,
        dev_info.name(),
        dev_info.appleGpuFamily(),
        cfg.bus_bandwidth_gbs_override,
    );
    const wired_budget = budget_mod.Budget.fromHost(facts, dev_info, .{});

    var gpu_name_buf: [64]u8 = @splat(0);
    const gpu_s = dev_info.name();
    const gpu_len = @min(gpu_s.len, gpu_name_buf.len);
    @memcpy(gpu_name_buf[0..gpu_len], gpu_s[0..gpu_len]);

    const vm_before = try vmstat.Snapshot.capture();

    // -----------------------------------------------------------------------
    // Section 1: R7 + G11 MLA FP4 KV (890 B/tok) & CSA2 GPU Benchmark
    // -----------------------------------------------------------------------
    const ds_full_spec = hybrid.MlaFp4KvSpec.deepseek41Full(1024, 1);
    const ds_fp4_bpt = ds_full_spec.bytesPerToken();
    const ds_fp16_mla_bpt: u32 = (ds_full_spec.kv_lora_rank + ds_full_spec.qk_rope_dim) * 2;
    const ds_unabsorbed_fp16_bpt: u32 = 128 * (128 + 128 + 26) * 2;

    var src_lat: [hybrid.DEEPSEEK41_KV_LORA_RANK]f32 = undefined;
    for (0..src_lat.len) |i| {
        const x: f32 = @floatFromInt(i);
        src_lat[i] = @sin(x * 0.173) * 1.15 + @cos(x * 0.041) * 0.45;
    }
    var lat_e2m1: [hybrid.DEEPSEEK41_KV_LORA_RANK / 2]u8 = undefined;
    var lat_scales: [hybrid.DEEPSEEK41_KV_LORA_RANK / hybrid.MLA_FP4_GROUP_SIZE]u8 = undefined;
    var dec_lat: [hybrid.DEEPSEEK41_KV_LORA_RANK]f32 = undefined;
    hybrid.encodeMlaFp4LatentRowCpu(&src_lat, &lat_e2m1, &lat_scales);
    hybrid.decodeMlaFp4LatentRowCpu(&lat_e2m1, &lat_scales, &dec_lat);

    var fp4_lat_max_err: f32 = 0.0;
    var fp4_lat_sq_sum: f64 = 0.0;
    for (0..src_lat.len) |i| {
        const diff = @abs(src_lat[i] - dec_lat[i]);
        fp4_lat_max_err = @max(fp4_lat_max_err, diff);
        fp4_lat_sq_sum += @as(f64, diff) * @as(f64, diff);
    }
    const fp4_lat_rmse: f32 = @floatCast(@sqrt(fp4_lat_sq_sum / @as(f64, @floatFromInt(src_lat.len))));

    var src_rope: [hybrid.DEEPSEEK41_QK_ROPE_DIM]f32 = undefined;
    for (0..src_rope.len) |i| {
        src_rope[i] = @cos(@as(f32, @floatFromInt(i)) * 0.29) * 1.5;
    }
    var rope_e4m3: [hybrid.DEEPSEEK41_QK_ROPE_DIM]u8 = undefined;
    var dec_rope: [hybrid.DEEPSEEK41_QK_ROPE_DIM]f32 = undefined;
    hybrid.encodeMlaRopeRowCpu(&src_rope, .e4m3, &rope_e4m3);
    hybrid.decodeMlaRopeRowCpu(&rope_e4m3, .e4m3, &dec_rope);
    var fp4_rope_max_err: f32 = 0.0;
    for (0..src_rope.len) |i| {
        fp4_rope_max_err = @max(fp4_rope_max_err, @abs(src_rope[i] - dec_rope[i]));
    }

    var mla_full_us: f64 = 0.0;
    var mla_reindex_us: f64 = 0.0;
    var mla_reuse_us: f64 = 0.0;
    var mla_kv_shared: usize = 0;
    var mla_kv_unshared: usize = 0;
    var mla_heap_delta: vmstat.HeapDelta = std.mem.zeroes(vmstat.HeapDelta);
    {
        const hpipes = try hybrid.HybridPipelines.init(dev, lib);
        defer hpipes.close();
        var compute = try metal.Compute.initWithFrames(dev, 2);
        defer compute.close();

        const kv_rank: u32 = 512;
        const rope_dim: u32 = 64;
        const n_heads: u32 = 16;
        const kv_len: u32 = cfg.mla_kv_len;
        const max_toks: u32 = kv_len + 16;
        const swa_win: u32 = @min(cfg.mla_swa_window, kv_len);
        const block_tokens: u32 = 16;
        const top_k_blocks: u32 = cfg.mla_top_k_blocks;

        const kv_spec: hybrid.MlaFp4KvSpec = .{
            .num_kv_layers = 1,
            .max_tokens = max_toks,
            .kv_lora_rank = kv_rank,
            .qk_rope_dim = rope_dim,
            .rope_tail_format = .f16,
        };
        const unshared_spec: hybrid.MlaFp4KvSpec = .{
            .num_kv_layers = 3,
            .max_tokens = max_toks,
            .kv_lora_rank = kv_rank,
            .qk_rope_dim = rope_dim,
            .rope_tail_format = .f16,
        };
        mla_kv_shared = try hybrid.MlaFp4KvArena.requiredBytes(kv_spec);
        mla_kv_unshared = try hybrid.MlaFp4KvArena.requiredBytes(unshared_spec);

        const sum_spec: hybrid.Csa2SummarySpec = .{
            .num_kv_layers = 1,
            .max_tokens = max_toks,
            .index_dim = kv_rank,
            .block_tokens = block_tokens,
        };
        const swa_spec: hybrid.MlaSwaRingSpec = .{
            .num_kv_layers = 1,
            .swa_window = swa_win,
            .kv_lora_rank = kv_rank,
            .qk_rope_dim = rope_dim,
        };
        const idx_spec: hybrid.Csa2IndexBufferSpec = .{
            .max_nodes = 1,
            .top_k_blocks = top_k_blocks,
        };

        const q_nope_bytes = try page.alignUp(@as(usize, n_heads) * kv_rank * 2);
        const q_pe_bytes = try page.alignUp(@as(usize, n_heads) * rope_dim * 2);
        const out_bytes = try page.alignUp(@as(usize, n_heads) * kv_rank * 2);
        const lat_prefill_bytes = try page.alignUp(@as(usize, kv_len) * kv_rank * 2);
        const rope_prefill_bytes = try page.alignUp(@as(usize, kv_len) * rope_dim * 2);
        const total_arena = mla_kv_shared +
            (try hybrid.Csa2SummaryArena.requiredBytes(sum_spec)) +
            (try hybrid.MlaSwaRingArena.requiredBytes(swa_spec)) +
            (try hybrid.Csa2IndexBuffer.requiredBytes(idx_spec)) +
            q_nope_bytes + q_pe_bytes + out_bytes + lat_prefill_bytes + rope_prefill_bytes + page.APPLE_PAGE_SIZE * 4;

        var arena = try arena_mod.WiredArena.init(total_arena, wired_budget);
        defer arena.deinit();
        const mbuf = try metal.Buffer.wrap(dev, arena.bytes());
        defer mbuf.close();
        try compute.makeResident(&.{mbuf});

        var kv_arena = try hybrid.MlaFp4KvArena.init(&arena, kv_spec);
        var sum_arena = try hybrid.Csa2SummaryArena.init(&arena, sum_spec);
        var swa_arena = try hybrid.MlaSwaRingArena.init(&arena, swa_spec);
        var idx_buf = try hybrid.Csa2IndexBuffer.init(&arena, idx_spec);

        const q_nope_raw = try arena.allocPages(q_nope_bytes);
        const q_pe_raw = try arena.allocPages(q_pe_bytes);
        const out_raw = try arena.allocPages(out_bytes);
        const lat_raw = try arena.allocPages(lat_prefill_bytes);
        const rope_raw = try arena.allocPages(rope_prefill_bytes);

        const q_nope_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, q_nope_raw[0 .. @as(usize, n_heads) * kv_rank * 2]));
        for (q_nope_f16, 0..) |*v, i| v.* = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.25);
        const q_pe_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, q_pe_raw[0 .. @as(usize, n_heads) * rope_dim * 2]));
        for (q_pe_f16, 0..) |*v, i| v.* = @floatCast(@cos(@as(f32, @floatFromInt(i)) * 0.031) * 0.25);
        const lat_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, lat_raw[0 .. @as(usize, kv_len) * kv_rank * 2]));
        for (lat_f16, 0..) |*v, i| v.* = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.007) * 0.5);
        const rope_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, rope_raw[0 .. @as(usize, kv_len) * rope_dim * 2]));
        for (rope_f16, 0..) |*v, i| v.* = @floatCast(@cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.5);

        const q_nope_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(q_nope_raw.ptr) };
        const q_pe_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(q_pe_raw.ptr) };
        const out_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(out_raw.ptr) };
        const lat_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(lat_raw.ptr) };
        const rope_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(rope_raw.ptr) };

        // Populate `kv_len` FP4 KV entries (in `<= MAX_WIDE_PREFILL_TOKENS` chunks) + CSA2 summaries once before timing.
        {
            var f = try compute.beginFrame(5_000);
            var pos: u32 = 0;
            while (pos < kv_len) {
                const chunk: u32 = @min(kv_len - pos, hybrid.MAX_WIDE_PREFILL_TOKENS);
                try hpipes.encodeMlaFp4KvWrite(&f, .{
                    .latent_in = .{ .buffer = mbuf, .offset = lat_bind.offset + @as(u64, pos) * kv_rank * 2 },
                    .rope_in = .{ .buffer = mbuf, .offset = rope_bind.offset + @as(u64, pos) * rope_dim * 2 },
                    .kv_arena = &kv_arena,
                    .kv_metal_buf = mbuf,
                    .kv_slot = 0,
                    .swa_ring = &swa_arena,
                    .swa_metal_buf = mbuf,
                    .num_tokens = chunk,
                    .start_pos = pos,
                    .is_encoder_projection = false,
                }, pos > 0);
                pos += chunk;
            }
            try hpipes.encodeCsa2UpdateSummaries(&f, .{
                .kv_arena = &kv_arena,
                .kv_metal_buf = mbuf,
                .summary_arena = &sum_arena,
                .summary_metal_buf = mbuf,
                .kv_slot = 0,
                .kv_len = kv_len,
                .start_coarse_block = 0,
            }, true);
            const sig = try f.commit();
            try compute.wait(sig, 5_000);
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kv_rank + rope_dim)));
        const makeArgs = struct {
            fn call(
                mode: hybrid.Csa2Mode,
                kv_a: *const hybrid.MlaFp4KvArena,
                sum_a: *const hybrid.Csa2SummaryArena,
                swa_a: *const hybrid.MlaSwaRingArena,
                idx_b: *const hybrid.Csa2IndexBuffer,
                buf: metal.Buffer,
                qn: metal.BufferBinding,
                qp: metal.BufferBinding,
                ob: metal.BufferBinding,
                lb: metal.BufferBinding,
                rb: metal.BufferBinding,
                klen: u32,
                swin: u32,
                btoks: u32,
                tkb: u32,
                nh: u32,
                sc: f32,
            ) hybrid.MlaCsa2LayerArgs {
                return .{
                    .mode = mode,
                    .loop_step = 0,
                    .shared_kv_owner = 0,
                    .kv_arena = kv_a,
                    .kv_metal_buf = buf,
                    .summary_arena = sum_a,
                    .summary_metal_buf = buf,
                    .swa_ring = swa_a,
                    .swa_metal_buf = buf,
                    .index_buf = idx_b,
                    .index_metal_buf = buf,
                    .write_latent_in = if (mode == .full) lb else null,
                    .write_rope_in = if (mode == .full) rb else null,
                    .write_num_tokens = if (mode == .full) 1 else 0,
                    .write_start_pos = klen,
                    .q_nope = qn,
                    .q_pe = qp,
                    .out = ob,
                    .num_nodes = 1,
                    .num_q_heads = nh,
                    .kv_len = klen + 1,
                    .encoder_prefix_len = 0,
                    .causal_q_start_pos = klen,
                    .swa_window = swin,
                    .block_tokens = btoks,
                    .top_k_blocks = tkb,
                    .top_k_coarse = @min(@as(u32, 4), tkb),
                    .num_local_blocks = 2,
                    .scale = sc,
                };
            }
        }.call;

        const modes = [_]hybrid.Csa2Mode{ .full, .reindex, .reuse };
        // Warmup all three modes so Metal 4 residency/PSO caches are completely steady.
        for (0..cfg.gpu_warmup) |_| {
            for (modes) |m| {
                var f = try compute.beginFrame(5_000);
                _ = try hpipes.encodeMlaCsa2Layer(&f, makeArgs(m, &kv_arena, &sum_arena, &swa_arena, &idx_buf, mbuf, q_nope_bind, q_pe_bind, out_bind, lat_bind, rope_bind, kv_len, swa_win, block_tokens, top_k_blocks, n_heads, scale), false);
                const sig = try f.commit();
                try compute.wait(sig, 5_000);
            }
        }

        const hb = try vmstat.Snapshot.capture();
        var mode_us: [3]f64 = .{ 0.0, 0.0, 0.0 };
        for (modes, 0..) |m, mi| {
            const t0 = try vmstat.nowNs();
            for (0..cfg.gpu_iters) |_| {
                var f = try compute.beginFrame(5_000);
                _ = try hpipes.encodeMlaCsa2Layer(&f, makeArgs(m, &kv_arena, &sum_arena, &swa_arena, &idx_buf, mbuf, q_nope_bind, q_pe_bind, out_bind, lat_bind, rope_bind, kv_len, swa_win, block_tokens, top_k_blocks, n_heads, scale), false);
                const sig = try f.commit();
                try compute.wait(sig, 5_000);
            }
            const t1 = try vmstat.nowNs();
            mode_us[mi] = (@as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(cfg.gpu_iters))) / 1000.0;
        }
        const ha = try vmstat.Snapshot.capture();
        mla_heap_delta = vmstat.heapDelta(hb, ha);
        mla_full_us = mode_us[0];
        mla_reindex_us = mode_us[1];
        mla_reuse_us = mode_us[2];
    }

    // -----------------------------------------------------------------------
    // Section 2: G10 Single-Pass Mega-mHC (`m = 1` decode & `m = 64` prefill)
    // -----------------------------------------------------------------------
    const mhc_streams: u32 = 4;
    const mhc_h: u32 = cfg.mhc_hidden_size;
    var mhc_m1_us: f64 = 0.0;
    var mhc_m1_gbs: f64 = 0.0;
    var mhc_m64_us: f64 = 0.0;
    var mhc_m64_gbs: f64 = 0.0;
    var mhc_heap_delta: vmstat.HeapDelta = std.mem.zeroes(vmstat.HeapDelta);
    {
        const hpipes = try hybrid.HybridPipelines.init(dev, lib);
        defer hpipes.close();
        var compute = try metal.Compute.initWithFrames(dev, 2);
        defer compute.close();

        const max_m: u32 = 64;
        const mhc_spec: hybrid.MhcStreamSpec = .{
            .max_tokens = max_m,
            .num_streams = mhc_streams,
            .hidden_size = mhc_h,
            .dtype = .f16,
        };
        const stream_bytes = try hybrid.MhcStreamArena.requiredBytes(mhc_spec);
        const branch_bytes = try page.alignUp(@as(usize, max_m) * mhc_h * 2);
        const norm_bytes = try page.alignUp(@as(usize, mhc_h) * 2);
        const coeff_bytes = try page.alignUp(@as(usize, mhc_streams) * mhc_streams * 4);
        var arena = try arena_mod.WiredArena.init(stream_bytes + branch_bytes + norm_bytes + coeff_bytes * 3 + page.APPLE_PAGE_SIZE * 2, wired_budget);
        defer arena.deinit();
        const mbuf = try metal.Buffer.wrap(dev, arena.bytes());
        defer mbuf.close();
        try compute.makeResident(&.{mbuf});

        const s_arena = try hybrid.MhcStreamArena.init(&arena, mhc_spec);
        const branch_raw = try arena.allocPages(branch_bytes);
        const norm_raw = try arena.allocPages(norm_bytes);
        const hpre_raw = try arena.allocPages(coeff_bytes);
        const hpost_raw = try arena.allocPages(coeff_bytes);
        const hres_raw = try arena.allocPages(coeff_bytes);

        const norm_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, norm_raw[0 .. @as(usize, mhc_h) * 2]));
        @memset(norm_f16, @as(f16, 1.0));
        const hpre_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hpre_raw[0 .. @as(usize, mhc_streams) * 4]));
        const hpost_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hpost_raw[0 .. @as(usize, mhc_streams) * 4]));
        const hres_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hres_raw[0 .. @as(usize, mhc_streams) * mhc_streams * 4]));
        for (0..mhc_streams) |s| {
            hpre_f32[s] = 0.25;
            hpost_f32[s] = 0.25;
            for (0..mhc_streams) |t| {
                hres_f32[s * mhc_streams + t] = if (s == t) 0.5 else 0.1;
            }
        }

        const mhc_cfg: hybrid.MhcConfig = .{
            .num_streams = mhc_streams,
            .hidden_size = mhc_h,
            .stream_dtype = .f16,
            .act_dtype = .f16,
            .norm_dtype = .f16,
            .sinkhorn_iters = 4,
            .apply_h_res_pre = false,
            .apply_h_res_post = true,
            .activate_coeffs = true,
            .shared_coeffs = true,
            .post_scale = 2.0,
        };
        const s_bind = s_arena.binding(mbuf);
        const b_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(branch_raw.ptr) };
        const n_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(norm_raw.ptr) };
        const hp_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(hpre_raw.ptr) };
        const hpo_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(hpost_raw.ptr) };
        const hr_bind: metal.BufferBinding = .{ .buffer = mbuf, .offset = arena.offsetOf(hres_raw.ptr) };

        const ms = [_]u32{ 1, 64 };
        for (0..cfg.gpu_warmup) |_| {
            for (ms) |m| {
                var f = try compute.beginFrame(5_000);
                try hpipes.encodeMegaMhc(&f, .{
                    .config = mhc_cfg,
                    .streams = s_bind,
                    .h_pre = hp_bind,
                    .h_res = null,
                    .norm_w = n_bind,
                    .branch_out = b_bind,
                    .m = m,
                }, false);
                try hpipes.encodeMegaMhcPostMix(&f, .{
                    .config = mhc_cfg,
                    .streams = s_bind,
                    .sublayer_out = b_bind,
                    .h_post = hpo_bind,
                    .h_res = hr_bind,
                    .m = m,
                }, true);
                const sig = try f.commit();
                try compute.wait(sig, 5_000);
            }
        }

        const hb = try vmstat.Snapshot.capture();
        const dispatches_per_frame: u32 = 8;
        var mhc_us: [2]f64 = .{ 0.0, 0.0 };
        var mhc_gbs: [2]f64 = .{ 0.0, 0.0 };
        for (ms, 0..) |m, mi| {
            const t0 = try vmstat.nowNs();
            for (0..cfg.gpu_iters) |_| {
                var f = try compute.beginFrame(5_000);
                for (0..dispatches_per_frame) |d| {
                    try hpipes.encodeMegaMhc(&f, .{
                        .config = mhc_cfg,
                        .streams = s_bind,
                        .h_pre = hp_bind,
                        .h_res = null,
                        .norm_w = n_bind,
                        .branch_out = b_bind,
                        .m = m,
                    }, d > 0);
                    try hpipes.encodeMegaMhcPostMix(&f, .{
                        .config = mhc_cfg,
                        .streams = s_bind,
                        .sublayer_out = b_bind,
                        .h_post = hpo_bind,
                        .h_res = hr_bind,
                        .m = m,
                    }, true);
                }
                const sig = try f.commit();
                try compute.wait(sig, 5_000);
            }
            const t1 = try vmstat.nowNs();
            const pair_ns = @as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(@as(u64, cfg.gpu_iters) * dispatches_per_frame));
            mhc_us[mi] = pair_ns / 1000.0;
            // Logical global memory traffic for pre (`S*H` read + `H` norm read + `H` write) +
            // post (`S*H` read + `H` read + `S*H` write) = `(3*S + 2) * m * H * 2 + H * 2` bytes.
            const logical_bytes: f64 = @floatFromInt((@as(u64, 3 * mhc_streams + 2) * m * mhc_h + mhc_h) * 2);
            mhc_gbs[mi] = if (pair_ns > 0.0) logical_bytes / pair_ns else 0.0;
        }
        const ha = try vmstat.Snapshot.capture();
        mhc_heap_delta = vmstat.heapDelta(hb, ha);
        mhc_m1_us = mhc_us[0];
        mhc_m1_gbs = mhc_gbs[0];
        mhc_m64_us = mhc_us[1];
        mhc_m64_gbs = mhc_gbs[1];
    }

    // -----------------------------------------------------------------------
    // Shared synthetic `deepseek41` bundle for Sections 3, 4 & 5
    // -----------------------------------------------------------------------
    const tmp_dir = try graph.makeTestTempDir(allocator, "bench-m7");
    defer allocator.free(tmp_dir);
    defer graph.removeTestDir(allocator, tmp_dir);

    var bundle = try graph.buildSynthDeepSeek41Bundle(allocator, .{
        .num_encoder_layers = 2,
        .num_decoder_layers = 4,
        .hidden_size = 256,
        .kv_lora_rank = 128,
        .q_lora_rank = 128,
        .num_attention_heads = 4,
        .qk_nope_head_dim = 32,
        .qk_rope_head_dim = 16,
        .v_head_dim = 32,
        .moe_inter = 128,
        .shared_inter = 128,
        .num_experts = 8,
        .encoder_moe_top_k = 2,
        .decoder_moe_top_k = 2,
        .max_loops = 2,
        .engram_rows = cfg.engram_rows,
        .engram_num_shards = 2,
        .engram_num_heads = 2,
        .engram_orders = .{ 2, 3, 0, 0, 0, 0, 0, 0 },
        .include_dspark = true,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(allocator);

    const eng_const = try allocator.alloc([:0]const u8, bundle.engram_paths.len);
    defer allocator.free(eng_const);
    for (bundle.engram_paths, 0..) |p, i| eng_const[i] = p;

    // -----------------------------------------------------------------------
    // Section 3: C10 Engram (`F_NOCACHE` cold SSD vs cache hit vs `r >= 1` reuse)
    // -----------------------------------------------------------------------
    var engram_cold_us: f64 = 0.0;
    var engram_cold_reads: u64 = 0;
    var engram_hit_us: f64 = 0.0;
    var engram_hit_reads: u64 = 0;
    var engram_loop_us: f64 = 0.0;
    var engram_loop_reads: u64 = 0;
    var engram_heap_delta: vmstat.HeapDelta = std.mem.zeroes(vmstat.HeapDelta);
    {
        var store = try ple.PleStore.open(allocator, eng_const, .{
            .cache = .{
                .cache_pages = 128,
                .budget_override = wired_budget,
            },
            .table_kind = .engram_conditional,
        });
        defer store.deinit(allocator);

        var scratch = try ple.LoopPleScratch.initEngram(
            allocator,
            @intCast(bundle.cfg.num_hidden_layers),
            1,
            2,
            bundle.cfg.hidden_size,
            wired_budget,
        );
        defer scratch.deinit(allocator);

        const orders = [_]u8{ 2, 3 };
        const h_dim: usize = bundle.cfg.hidden_size;
        const h_in = try allocator.alloc(f16, h_dim);
        defer allocator.free(h_in);
        const h_out = try allocator.alloc(f16, h_dim);
        defer allocator.free(h_out);
        for (0..h_dim) |d| h_in[d] = @floatCast(@sin(@as(f32, @floatFromInt(d)) * 0.05) * 0.4);

        var tok_wins: [64][4]u32 = undefined;
        const n_cold = @min(cfg.engram_cold_lookups, 64);
        for (0..n_cold) |i| {
            const base: u32 = @intCast(i * 197 + 13);
            tok_wins[i] = .{ base, base + 7, base + 31, base + 97 };
        }

        const hb = try vmstat.Snapshot.capture();
        // 3a. Cold lookups (`F_NOCACHE` page misses from SSD).
        const reads_c0 = store.stats().nvme_reads;
        const ct0 = try vmstat.nowNs();
        for (0..n_cold) |i| {
            const win_slice = [_][]const u32{&tok_wins[i]};
            try store.lookupEngramConditional(0, &win_slice, &orders, h_in, 0, &scratch, h_out);
        }
        const ct1 = try vmstat.nowNs();
        engram_cold_reads = store.stats().nvme_reads - reads_c0;
        engram_cold_us = (@as(f64, @floatFromInt(ct1 - ct0)) / @as(f64, @floatFromInt(n_cold))) / 1000.0;

        // 3b. Warm `PlePageCache` hits (`r = 0`, 0 new SSD reads).
        const reads_h0 = store.stats().nvme_reads;
        const ht0 = try vmstat.nowNs();
        for (0..cfg.engram_warm_lookups) |i| {
            const win_slice = [_][]const u32{&tok_wins[i % n_cold]};
            try store.lookupEngramConditional(0, &win_slice, &orders, h_in, 0, &scratch, h_out);
        }
        const ht1 = try vmstat.nowNs();
        engram_hit_reads = store.stats().nvme_reads - reads_h0;
        engram_hit_us = (@as(f64, @floatFromInt(ht1 - ht0)) / @as(f64, @floatFromInt(cfg.engram_warm_lookups))) / 1000.0;

        // 3c. Loop `r >= 1` scratch reuse (`ADR-0019` Isolation #2, strictly 0 SSD reads).
        const win0 = [_][]const u32{&tok_wins[0]};
        try store.lookupEngramConditional(0, &win0, &orders, h_in, 0, &scratch, h_out);
        const reads_l0 = store.stats().nvme_reads;
        const lt0 = try vmstat.nowNs();
        for (0..cfg.engram_warm_lookups) |i| {
            const r_step: u32 = @intCast((i % 2) + 1);
            try store.lookupEngramConditional(0, &win0, &orders, h_in, r_step, &scratch, h_out);
        }
        const lt1 = try vmstat.nowNs();
        engram_loop_reads = store.stats().nvme_reads - reads_l0;
        engram_loop_us = (@as(f64, @floatFromInt(lt1 - lt0)) / @as(f64, @floatFromInt(cfg.engram_warm_lookups))) / 1000.0;
        const ha = try vmstat.Snapshot.capture();
        engram_heap_delta = vmstat.heapDelta(hb, ha);
    }

    // -----------------------------------------------------------------------
    // Section 4: W11 + D10 Synthetic `deepseek41` CED + `DSpark` Spec Decode
    // -----------------------------------------------------------------------
    const prompt = [_]u32{ 5, 11, 23, 7, 19, 31, 5, 11, 23, 7, 19, 31, 13, 41, 17, 29 };
    const n_steps: usize = @max(@as(usize, 6), cfg.ced_decode_steps);
    const ref_toks = try allocator.alloc(u32, n_steps);
    defer allocator.free(ref_toks);

    var ced_prefill_ms: f64 = 0.0;
    var ced_dec_ms: f64 = 0.0;
    var ced_dec_tok_s: f64 = 0.0;
    var ced_enc_dec_disp: u64 = 0;
    var ced_engram_r_ge1_reads: u64 = 0;
    var ced_heap_delta: vmstat.HeapDelta = std.mem.zeroes(vmstat.HeapDelta);
    {
        var ref_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 32,
            .ple_paths = eng_const,
            .wired_budget_override = wired_budget,
            .startup_canary = false,
        });
        defer ref_model.deinit(allocator);

        const pt0 = try vmstat.nowNs();
        ref_toks[0] = try ref_model.prefillChunk(&prompt, 0, true);
        const pt1 = try vmstat.nowNs();
        ced_prefill_ms = @as(f64, @floatFromInt(pt1 - pt0)) / 1_000_000.0;

        // Warm up both frame slots of the 2-frame Metal 4 ring before steady-state malloc check.
        ref_toks[1] = try ref_model.stepDecode(ref_toks[0], @intCast(prompt.len));
        ref_toks[2] = try ref_model.stepDecode(ref_toks[1], @intCast(prompt.len + 1));
        ref_model.resetM7Stats();
        ref_model.resetLoopIsolationStats();

        const hb = try vmstat.Snapshot.capture();
        const dt0 = try vmstat.nowNs();
        for (3..n_steps) |s| {
            ref_toks[s] = try ref_model.stepDecode(ref_toks[s - 1], @intCast(prompt.len + s - 1));
        }
        const dt1 = try vmstat.nowNs();
        const ha = try vmstat.Snapshot.capture();
        ced_heap_delta = vmstat.heapDelta(hb, ha);
        const timed_n: f64 = @floatFromInt(n_steps - 3);
        ced_dec_ms = (@as(f64, @floatFromInt(dt1 - dt0)) / timed_n) / 1_000_000.0;
        ced_dec_tok_s = if (ced_dec_ms > 0.0) 1000.0 / ced_dec_ms else 0.0;
        ced_enc_dec_disp = ref_model.m7Stats().encoder_layer_dispatches_decode;
        ced_engram_r_ge1_reads = ref_model.loopIsolationStats().ple_r_ge1_nvme_reads;
    }

    var dspark_dec_ms: f64 = 0.0;
    var dspark_dec_tok_s: f64 = 0.0;
    var dspark_mean_accept: f64 = 0.0;
    var dspark_greedy_match = true;
    var dspark_enc_dec_disp: u64 = 0;
    var dspark_heap_delta: vmstat.HeapDelta = std.mem.zeroes(vmstat.HeapDelta);
    {
        var spec_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 32,
            .ple_paths = eng_const,
            .wired_budget_override = wired_budget,
            .startup_canary = false,
        });
        defer spec_model.deinit(allocator);

        var dspark_loaded = try engine_mod.LoadedDSparkProposer.loadFromFile(
            allocator,
            &spec_model,
            bundle.dspark_amf_path.?,
            null,
            wired_budget,
        );
        defer dspark_loaded.deinit(allocator);

        var eng = try engine_mod.SpecEngine.initWithDSpark(allocator, &spec_model, &dspark_loaded.proposer, .{
            .mode = .dspark,
            .max_tree_nodes = 16,
            .max_draft_depth = 4,
            .temperature = 0.0,
            .enable_pruning = false,
        });
        defer eng.deinit(allocator);

        const spec_toks = try allocator.alloc(u32, n_steps);
        defer allocator.free(spec_toks);

        spec_toks[0] = try eng.prefill(&prompt, null);
        var produced: usize = 1;
        var round_buf: [engine_mod.MAX_TREE_NODES]u32 = undefined;

        // Warmup first verifyTree round before steady-state malloc measurement.
        if (produced < n_steps) {
            const rs0 = try eng.stepRound(null, round_buf[0..@min(n_steps - produced, round_buf.len)]);
            for (round_buf[0..rs0.emitted_count]) |tid| {
                if (produced < n_steps) {
                    spec_toks[produced] = tid;
                    produced += 1;
                }
            }
        }
        spec_model.resetM7Stats();
        const timed_start_produced = produced;
        const hb = try vmstat.Snapshot.capture();
        const st0 = try vmstat.nowNs();
        while (produced < n_steps) {
            const rem = n_steps - produced;
            const rs = try eng.stepRound(null, round_buf[0..@min(rem, round_buf.len)]);
            for (round_buf[0..rs.emitted_count]) |tid| {
                if (produced < n_steps) {
                    spec_toks[produced] = tid;
                    produced += 1;
                }
            }
        }
        const st1 = try vmstat.nowNs();
        const ha = try vmstat.Snapshot.capture();
        dspark_heap_delta = vmstat.heapDelta(hb, ha);

        for (0..n_steps) |i| {
            if (spec_toks[i] != ref_toks[i]) {
                dspark_greedy_match = false;
                break;
            }
        }
        const timed_toks: usize = if (produced > timed_start_produced) produced - timed_start_produced else 1;
        dspark_dec_ms = (@as(f64, @floatFromInt(st1 - st0)) / @as(f64, @floatFromInt(timed_toks))) / 1_000_000.0;
        dspark_dec_tok_s = if (dspark_dec_ms > 0.0) 1000.0 / dspark_dec_ms else 0.0;
        dspark_mean_accept = eng.stats.meanAcceptanceLength();
        dspark_enc_dec_disp = spec_model.m7Stats().encoder_layer_dispatches_decode;
    }

    // -----------------------------------------------------------------------
    // Section 5: X1-X3 TB5 RDMA Probe & Live 2-Rank / 4-Rank Loopback TCP Cluster
    // -----------------------------------------------------------------------
    const rdma_probe = transport.probeTb5Rdma();
    const auto_resolved = try transport.selectTransportWithProbe(.auto, rdma_probe);
    const strict_tb5_reject_ok = if (rdma_probe.available)
        true
    else if (transport.selectTransportWithProbe(.tb5_rdma, rdma_probe)) |_|
        false
    else |err|
        (err == error.Tb5RdmaUnavailable);

    // 5a. Live 2-rank loopback TCP end-to-end `deepseek41` CED decode (Rank 0 + Rank 1).
    var c2_match = true;
    var c2_enc_dec_disp: u64 = 0;
    var c2_dispatches: u64 = 0;
    var c2_remote_assign: u64 = 0;
    var c2_rpc_us: f64 = 0.0;
    var c2_bytes: u64 = 0;
    var c2_heap_delta: vmstat.HeapDelta = std.mem.zeroes(vmstat.HeapDelta);
    {
        const plan_r1 = try expert_parallel.ExpertPartitionPlan.init(
            2,
            1,
            @intCast(bundle.cfg.num_hidden_layers),
            @intCast(bundle.cfg.num_experts),
            .contiguous_by_rank,
        );
        var store_r1 = try graph.LoadedCpuMoeStore.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, plan_r1, wired_budget);
        defer store_r1.deinit(allocator);

        var worker1 = try expert_parallel.PeerWorkerServer.init(.{
            .plan = plan_r1,
            .host = .{ 127, 0, 0, 1 },
            .port = 0,
            .hidden_size = bundle.cfg.hidden_size,
            .max_tokens = 64,
            .max_assignments = 64 * 8,
            .backend = store_r1.backend(),
        });
        defer worker1.deinit();
        try worker1.start();
        defer worker1.stop();

        const plan_r0 = try expert_parallel.ExpertPartitionPlan.init(
            2,
            0,
            @intCast(bundle.cfg.num_hidden_layers),
            @intCast(bundle.cfg.num_experts),
            .contiguous_by_rank,
        );
        var store_r0 = try graph.LoadedCpuMoeStore.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, plan_r0, wired_budget);
        defer store_r0.deinit(allocator);

        const peers = [_]expert_parallel.PeerEndpoint{.{
            .rank = 1,
            .host = .{ 127, 0, 0, 1 },
            .port = worker1.boundPort(),
        }};
        var coord = try expert_parallel.ExpertParallelCoordinator.init(.{
            .plan = plan_r0,
            .peers = &peers,
            .hidden_size = bundle.cfg.hidden_size,
            .max_tokens = 64,
            .max_assignments = 64 * 8,
            .local_backend = store_r0.backend(),
            .transport_kind = .auto,
        });
        defer coord.deinit();

        var dist_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 32,
            .ple_paths = eng_const,
            .wired_budget_override = wired_budget,
            .startup_canary = false,
            .cluster_coordinator = &coord,
        });
        defer dist_model.deinit(allocator);

        const dist_steps = @min(n_steps, 8);
        const dist_toks = try allocator.alloc(u32, dist_steps);
        defer allocator.free(dist_toks);
        dist_toks[0] = try dist_model.prefillChunk(&prompt, 0, true);
        dist_toks[1] = try dist_model.stepDecode(dist_toks[0], @intCast(prompt.len));
        dist_toks[2] = try dist_model.stepDecode(dist_toks[1], @intCast(prompt.len + 1));
        dist_model.resetM7Stats();

        const hb = try vmstat.Snapshot.capture();
        for (3..dist_steps) |s| {
            dist_toks[s] = try dist_model.stepDecode(dist_toks[s - 1], @intCast(prompt.len + s - 1));
        }
        const ha = try vmstat.Snapshot.capture();
        c2_heap_delta = vmstat.heapDelta(hb, ha);

        for (0..dist_steps) |i| {
            if (dist_toks[i] != ref_toks[i]) {
                c2_match = false;
                break;
            }
        }
        const m7s = dist_model.m7Stats();
        c2_enc_dec_disp = m7s.encoder_layer_dispatches_decode;
        c2_dispatches = m7s.cluster_dispatches;
        c2_remote_assign = m7s.cluster_remote_assignments;
        c2_bytes = m7s.cluster_bytes_transferred;
        c2_rpc_us = if (m7s.cluster_dispatches > 0)
            (@as(f64, @floatFromInt(m7s.cluster_remote_rpc_ns)) / @as(f64, @floatFromInt(m7s.cluster_dispatches))) / 1000.0
        else
            0.0;
    }

    // 5b. Live 4-rank loopback TCP MoE layer dispatch (Rank 0 + Ranks 1, 2, 3) vs 1-rank reference.
    var c4_m1_err: f32 = 0.0;
    var c4_m8_err: f32 = 0.0;
    var c4_dispatches: u64 = 0;
    var c4_remote_assign: u64 = 0;
    var c4_rpc_us: f64 = 0.0;
    var c4_bytes: u64 = 0;
    var c4_heap_delta: vmstat.HeapDelta = std.mem.zeroes(vmstat.HeapDelta);
    {
        const n_layers16: u16 = @intCast(bundle.cfg.num_hidden_layers);
        const n_experts16: u16 = @intCast(bundle.cfg.num_experts);
        const h_dim: usize = bundle.cfg.hidden_size;

        const plan_full = try expert_parallel.ExpertPartitionPlan.init(1, 0, n_layers16, n_experts16, .contiguous_by_rank);
        var store_full = try graph.LoadedCpuMoeStore.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, plan_full, wired_budget);
        defer store_full.deinit(allocator);

        var stores: [4]graph.LoadedCpuMoeStore = undefined;
        var loaded_stores: usize = 0;
        errdefer for (0..loaded_stores) |i| stores[i].deinit(allocator);
        for (0..4) |r| {
            const pr = try expert_parallel.ExpertPartitionPlan.init(4, @intCast(r), n_layers16, n_experts16, .contiguous_by_rank);
            stores[r] = try graph.LoadedCpuMoeStore.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, pr, wired_budget);
            loaded_stores += 1;
        }
        defer for (0..4) |i| stores[i].deinit(allocator);

        var workers: [3]expert_parallel.PeerWorkerServer = undefined;
        var init_workers: usize = 0;
        errdefer for (0..init_workers) |i| workers[i].deinit();
        for (0..3) |wi| {
            const rank: u16 = @intCast(wi + 1);
            const pr = try expert_parallel.ExpertPartitionPlan.init(4, rank, n_layers16, n_experts16, .contiguous_by_rank);
            workers[wi] = try expert_parallel.PeerWorkerServer.init(.{
                .plan = pr,
                .host = .{ 127, 0, 0, 1 },
                .port = 0,
                .hidden_size = bundle.cfg.hidden_size,
                .max_tokens = 16,
                .max_assignments = 16 * 8,
                .backend = stores[rank].backend(),
            });
            init_workers += 1;
        }
        defer for (0..3) |i| workers[i].deinit();
        for (0..3) |wi| try workers[wi].start();
        defer for (0..3) |wi| workers[wi].stop();

        const peers = [_]expert_parallel.PeerEndpoint{
            .{ .rank = 1, .host = .{ 127, 0, 0, 1 }, .port = workers[0].boundPort() },
            .{ .rank = 2, .host = .{ 127, 0, 0, 1 }, .port = workers[1].boundPort() },
            .{ .rank = 3, .host = .{ 127, 0, 0, 1 }, .port = workers[2].boundPort() },
        };
        const plan_r0 = try expert_parallel.ExpertPartitionPlan.init(4, 0, n_layers16, n_experts16, .contiguous_by_rank);
        var coord4 = try expert_parallel.ExpertParallelCoordinator.init(.{
            .plan = plan_r0,
            .peers = &peers,
            .hidden_size = bundle.cfg.hidden_size,
            .max_tokens = 16,
            .max_assignments = 16 * 8,
            .local_backend = stores[0].backend(),
            .transport_kind = .auto,
        });
        defer coord4.deinit();

        const x_in = try allocator.alloc(f16, 8 * h_dim);
        defer allocator.free(x_in);
        for (x_in, 0..) |*v, i| v.* = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.037) * 0.45);
        const ref_out = try allocator.alloc(f32, 8 * h_dim);
        defer allocator.free(ref_out);
        const dist_out = try allocator.alloc(f32, 8 * h_dim);
        defer allocator.free(dist_out);

        // Route across all 4 ranks (experts 0, 2, 4, 6 -> ranks 0, 1, 2, 3).
        const assigns_m1 = [_]transport.Assignment{
            .{ .token_idx = 0, .expert_id = 0, .weight = 0.25 },
            .{ .token_idx = 0, .expert_id = 2, .weight = 0.25 },
            .{ .token_idx = 0, .expert_id = 4, .weight = 0.25 },
            .{ .token_idx = 0, .expert_id = 6, .weight = 0.25 },
        };
        var assigns_m8: [16]transport.Assignment = undefined;
        for (0..8) |t| {
            assigns_m8[t * 2 + 0] = .{ .token_idx = @intCast(t), .expert_id = @intCast(t % 8), .weight = 0.6 };
            assigns_m8[t * 2 + 1] = .{ .token_idx = @intCast(t), .expert_id = @intCast((t + 3) % 8), .weight = 0.4 };
        }

        // Exact 1-rank references for m=1 and m=8.
        @memset(ref_out[0..h_dim], 0.0);
        _ = try store_full.backend().evalLocalSubset(0, 1, x_in[0..h_dim], &assigns_m1, ref_out[0..h_dim]);
        _ = try coord4.dispatchLayerExperts(0, 1, x_in[0..h_dim], &assigns_m1, dist_out[0..h_dim]);
        for (0..h_dim) |i| c4_m1_err = @max(c4_m1_err, @abs(ref_out[i] - dist_out[i]));

        @memset(ref_out[0 .. 8 * h_dim], 0.0);
        _ = try store_full.backend().evalLocalSubset(1, 8, x_in[0 .. 8 * h_dim], &assigns_m8, ref_out[0 .. 8 * h_dim]);
        _ = try coord4.dispatchLayerExperts(1, 8, x_in[0 .. 8 * h_dim], &assigns_m8, dist_out[0 .. 8 * h_dim]);
        for (0..8 * h_dim) |i| c4_m8_err = @max(c4_m8_err, @abs(ref_out[i] - dist_out[i]));

        // Timed steady-state 4-rank dispatches (`0` heap allocations).
        var total_rpc_ns: u64 = 0;
        const hb = try vmstat.Snapshot.capture();
        for (0..cfg.cluster_4rank_iters) |it| {
            const layer_i: u16 = @intCast(it % bundle.cfg.num_hidden_layers);
            const ds = try coord4.dispatchLayerExperts(layer_i, 1, x_in[0..h_dim], &assigns_m1, dist_out[0..h_dim]);
            c4_dispatches += 1;
            c4_remote_assign += ds.remote_assignments;
            c4_bytes += ds.bytes_transferred;
            total_rpc_ns += ds.remote_rpc_ns;
        }
        const ha = try vmstat.Snapshot.capture();
        c4_heap_delta = vmstat.heapDelta(hb, ha);
        c4_rpc_us = (@as(f64, @floatFromInt(total_rpc_ns)) / @as(f64, @floatFromInt(c4_dispatches))) / 1000.0;
    }

    const vm_after = try vmstat.Snapshot.capture();
    try vmstat.checkSwap(vm_before, vm_after, cfg.swap_policy);

    return .{
        .chip_profile = profile,
        .gpu_name_buf = gpu_name_buf,
        .gpu_name_len = gpu_len,
        .deepseek41_fp4_bytes_per_tok = ds_fp4_bpt,
        .deepseek41_fp16_mla_bytes_per_tok = ds_fp16_mla_bpt,
        .deepseek41_unabsorbed_fp16_bytes_per_tok = ds_unabsorbed_fp16_bpt,
        .fp4_latent_max_abs_err = fp4_lat_max_err,
        .fp4_latent_rmse = fp4_lat_rmse,
        .fp4_rope_e4m3_max_abs_err = fp4_rope_max_err,
        .mla_bench_kv_len = cfg.mla_kv_len,
        .mla_kv_bytes_shared_3layers = mla_kv_shared,
        .mla_kv_bytes_unshared_3layers = mla_kv_unshared,
        .mla_full_us = mla_full_us,
        .mla_reindex_us = mla_reindex_us,
        .mla_reuse_us = mla_reuse_us,
        .mla_heap_delta = mla_heap_delta,
        .mhc_streams = mhc_streams,
        .mhc_hidden_size = mhc_h,
        .mhc_m1_us = mhc_m1_us,
        .mhc_m1_gbs = mhc_m1_gbs,
        .mhc_m64_us = mhc_m64_us,
        .mhc_m64_gbs = mhc_m64_gbs,
        .mhc_heap_delta = mhc_heap_delta,
        .engram_shards = 2,
        .engram_rows = cfg.engram_rows,
        .engram_heads = 2,
        .engram_cold_us = engram_cold_us,
        .engram_cold_nvme_reads = engram_cold_reads,
        .engram_hit_us = engram_hit_us,
        .engram_hit_nvme_reads = engram_hit_reads,
        .engram_loop_us = engram_loop_us,
        .engram_loop_nvme_reads = engram_loop_reads,
        .engram_heap_delta = engram_heap_delta,
        .ced_encoder_layers = bundle.cfg.num_encoder_layers,
        .ced_decoder_layers = bundle.cfg.num_decoder_layers,
        .ced_prefill_ms = ced_prefill_ms,
        .ced_decode_ms_per_tok = ced_dec_ms,
        .ced_decode_tok_s = ced_dec_tok_s,
        .ced_encoder_decode_dispatches = ced_enc_dec_disp,
        .ced_engram_r_ge1_nvme_reads = ced_engram_r_ge1_reads,
        .ced_heap_delta = ced_heap_delta,
        .dspark_decode_ms_per_tok = dspark_dec_ms,
        .dspark_decode_tok_s = dspark_dec_tok_s,
        .dspark_mean_accept = dspark_mean_accept,
        .dspark_speedup = if (ced_dec_tok_s > 0.0) dspark_dec_tok_s / ced_dec_tok_s else 0.0,
        .dspark_greedy_match = dspark_greedy_match,
        .dspark_encoder_decode_dispatches = dspark_enc_dec_disp,
        .dspark_heap_delta = dspark_heap_delta,
        .rdma_probe = rdma_probe,
        .auto_transport = auto_resolved.kind,
        .strict_tb5_reject_ok = strict_tb5_reject_ok,
        .cluster_2r_greedy_match = c2_match,
        .cluster_2r_encoder_decode_dispatches = c2_enc_dec_disp,
        .cluster_2r_dispatches = c2_dispatches,
        .cluster_2r_remote_assignments = c2_remote_assign,
        .cluster_2r_rpc_us = c2_rpc_us,
        .cluster_2r_bytes_transferred = c2_bytes,
        .cluster_2r_heap_delta = c2_heap_delta,
        .cluster_4r_m1_max_abs_err = c4_m1_err,
        .cluster_4r_m8_max_abs_err = c4_m8_err,
        .cluster_4r_dispatches = c4_dispatches,
        .cluster_4r_remote_assignments = c4_remote_assign,
        .cluster_4r_rpc_us = c4_rpc_us,
        .cluster_4r_bytes_transferred = c4_bytes,
        .cluster_4r_heap_delta = c4_heap_delta,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM7(allocator: std.mem.Allocator) !M7Report {
    return runM7WithConfig(allocator, .{});
}

test "runM7WithConfig verifies R7/G11, G10 Mega-mHC, C10 Engram, W11/D10 deepseek41 CED+DSpark, and X1-X3 2-rank & 4-rank loopback TCP cluster" {
    const gpa = std.testing.allocator;
    const report = try runM7WithConfig(gpa, .{
        .mla_kv_len = 256,
        .mla_swa_window = 64,
        .mla_top_k_blocks = 8,
        .mhc_hidden_size = 512,
        .gpu_warmup = 8,
        .gpu_iters = 2,
        .engram_rows = 256,
        .engram_cold_lookups = 4,
        .engram_warm_lookups = 8,
        .ced_decode_steps = 6,
        .cluster_4rank_iters = 4,
    });

    try std.testing.expectEqual(@as(u32, 890), report.deepseek41_fp4_bytes_per_tok);
    try std.testing.expect(report.fp4_latent_rmse < 0.25);
    try std.testing.expect(report.mla_kv_bytes_shared_3layers < report.mla_kv_bytes_unshared_3layers);
    try std.testing.expect(report.engram_cold_nvme_reads > 0);
    try std.testing.expectEqual(@as(u64, 0), report.engram_hit_nvme_reads);
    try std.testing.expectEqual(@as(u64, 0), report.engram_loop_nvme_reads);
    try std.testing.expect(report.engram_heap_delta.blocks_in_use <= 0);
    try std.testing.expectEqual(@as(u64, 0), report.ced_encoder_decode_dispatches);
    try std.testing.expectEqual(@as(u64, 0), report.ced_engram_r_ge1_nvme_reads);
    try std.testing.expect(report.dspark_greedy_match);
    try std.testing.expectEqual(@as(u64, 0), report.dspark_encoder_decode_dispatches);
    try std.testing.expect(report.strict_tb5_reject_ok);
    try std.testing.expect(report.cluster_2r_greedy_match);
    try std.testing.expectEqual(@as(u64, 0), report.cluster_2r_encoder_decode_dispatches);
    try std.testing.expect(report.cluster_2r_remote_assignments > 0);
    try std.testing.expect(report.cluster_4r_m1_max_abs_err <= 1e-4);
    try std.testing.expect(report.cluster_4r_m8_max_abs_err <= 1e-4);
    try std.testing.expect(report.cluster_4r_remote_assignments > 0);
    try std.testing.expect(report.cluster_4r_heap_delta.blocks_in_use <= 0);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "tier3_full_552b_status=deferred_requires_512gb_ultra_or_multi_mac_tb5_rdma_cluster") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "greedy_match=yes") != null);
}

// ===========================================================================
// Milestone M7.5 Benchmark Suite (`W18`, `W19`, `C22`, `C19`, `C21`, `R10`, `C17`)
// ===========================================================================

pub const M75Config = struct {
    inspect_iters: u32 = 32,
    lora_decode_steps: u32 = 16,
    lora_rank: u32 = 8,
    grammar_vocab_size: u32 = 4096,
    grammar_eval_iters: u32 = 64,
    c22_scale_vocab_qwen3: u32 = 151_936,
    c22_scale_vocab_qwen4: u32 = 248_077,
    c22_scale_iters: u32 = 16,
    telemetry_iters: u32 = 8,
    embed_iters: u32 = 16,
    rerank_iters: u32 = 8,
    disk_prefix_tokens: u32 = 512,
    disk_prefix_kv_bytes: usize = 256 * 1024,
    r10_m5_payload_cap_bytes: usize = 0,
    sdk_create_destroy_iters: u32 = 4,
    skip_real_checkpoints: bool = false,
    models_dir: ?[]const u8 = null,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M75R10M5Point = struct {
    prefix_label: []const u8 = "",
    prefix_tokens: u32 = 0,
    payload_bytes: usize = 0,
    write_chunk_bytes: usize = 0,
    spill_us: f64 = 0.0,
    spill_mbs: f64 = 0.0,
    reload_us: f64 = 0.0,
    reload_mbs: f64 = 0.0,
    io_yields_for_cold_reads: u64 = 0,
    preempt_latency_us: f64 = 0.0,
    verified: bool = false,
};

pub const M75CheckpointCheck = struct {
    present: bool = false,
    executed: bool = false,
    status: []const u8 = "absent",
    wired_mib: u64 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms_per_tok: f64 = 0.0,
    decode_tok_s: f64 = 0.0,
};

pub const M75C22ScalePoint = struct {
    label: []const u8 = "",
    vocab_size: u32 = 0,
    precomp_mask_kib: usize = 0,
    direct_us: f64 = 0.0,
    cold_us: f64 = 0.0,
    warm_us: f64 = 0.0,
    is_allowed_ns: f64 = 0.0,
    cold_speedup: f64 = 0.0,
    warm_speedup: f64 = 0.0,
    parity_ok: bool = false,
    heap_delta: vmstat.HeapDelta = .{
        .blocks_in_use = 0,
        .size_in_use = 0,
        .max_size_in_use = 0,
        .size_allocated = 0,
    },
};

pub const M75Report = struct {
    chip_profile: chip_profile_mod.ChipProfile,
    gpu_name_buf: [128]u8,
    gpu_name_len: usize,

    // W18: single-file .amf header-only inspect (`0` wired bytes) & auto-config load
    w18_inspect_us: f64,
    w18_inspect_wired_bytes_delta: i64,
    w18_auto_config_load_ms: f64,
    w18_auto_config_parity: bool,
    w18_file_bytes: u64,
    w18_wired_weight_bytes: u64,
    w18_meta_blob_bytes: u64,

    // W19: zero-overhead `active_adapters == 0` fast path vs active rank-8 LoRA delta (`<= 4 MiB` L2 pool)
    w19_pool_capacity_bytes: usize,
    w19_adapter_wired_bytes: usize,
    w19_rank: u32,
    w19_base_decode_us: f64,
    w19_zero_adapter_decode_us: f64,
    w19_active_lora_decode_us: f64,
    w19_delta_overhead_us: f64,
    w19_zero_adapter_exact_match: bool,
    w19_unload_restores_exact: bool,
    w19_heap_delta: vmstat.HeapDelta,

    // C22: preallocated `json_schema` bitmask compilation & per-step evaluation (`0` per-step heap alloc)
    c22_vocab_size: u32,
    c22_compile_us: f64,
    c22_mask_eval_us: f64,
    c22_schema_valid_match: bool,
    c22_heap_delta: vmstat.HeapDelta,
    c22_scale_points: [2]M75C22ScalePoint = @splat(.{}),
    c22_scale_count: usize = 0,

    // C19: rootless `aminfer monitor --json` telemetry sample
    c19_sample_us: f64,
    c19_p_cores: u32,
    c19_e_cores: u32,
    c19_wired_limit_mib: u64,
    c19_live_reclaimable_mib: u64,
    c19_json_bytes: usize,
    c19_heap_delta: vmstat.HeapDelta,

    // C21: `lm_head`-elided `prefillEmbeddings` & cross-encoder `rerank`
    c21_embed_dim: u32,
    c21_embed_us: f64,
    c21_embed_l2_norm: f32,
    c21_rerank_docs: u32,
    c21_rerank_us: f64,
    c21_rerank_sorted_ok: bool,
    c21_heap_delta: vmstat.HeapDelta,

    // R10: `DiskPrefixCache` `F_NOCACHE` 16 KiB-aligned spill & cold-restart reload
    r10_artifact_bytes: usize,
    r10_spill_us: f64,
    r10_spill_gbs: f64,
    r10_reload_us: f64,
    r10_reload_gbs: f64,
    r10_token_verified: bool,
    r10_collision_rejected: bool,
    r10_m5_sweep: [9]M75R10M5Point = @splat(.{}),
    r10_m5_count: usize = 0,

    // M9.25: SerialDiskCache v2 SARIA deferred spill & cold reload (R10/R11, ADR-0035)
    m925_serial_spill_us: f64 = 0.0,
    m925_serial_reload_us: f64 = 0.0,
    m925_saria_deferred_ok: bool = false,
    m925_media_isolated: bool = false,
    m925_parity_ok: bool = false,
    m925_malloc_delta: i64 = 0,

    // C17: C-ABI `libaminfer` create/destroy loop (`0` leaked wired pages, `0` swapouts) + optional real checkpoints
    c17_dylib_loaded: bool,
    c17_cycles: u32,
    c17_cycle_ms: f64,
    c17_leaked_wired_pages: i64,
    qwen3_06b: M75CheckpointCheck,
    qwen3_14b: M75CheckpointCheck,

    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn gpuName(self: *const M75Report) []const u8 {
        return self.gpu_name_buf[0..self.gpu_name_len];
    }

    pub fn write(self: *const M75Report, out: *std.Io.Writer) !void {
        try out.print(
            \\bench.m75.device                 {s} ({s} {s}, bus={d:.1} GB/s)
            \\bench.m75.w18.single_file_amf    inspect_us={d:.2} inspect_wired_delta_B={d} auto_load_ms={d:.3} parity={s} (file_B={d}, wired_weight_B={d}, meta_blob_B={d})
            \\bench.m75.w19.multi_lora         rank={d} pool_KiB={d} adapter_KiB={d} base_us={d:.2} zero_adapter_us={d:.2} active_lora_us={d:.2} delta_us={d:.2} zero_bypass_match={s} unload_match={s} malloc_blocks_delta={d}
            \\
        , .{
            self.gpuName(),
            self.chip_profile.generation.label(),
            self.chip_profile.tier.label(),
            self.chip_profile.spec_bus_gbs,
            self.w18_inspect_us,
            self.w18_inspect_wired_bytes_delta,
            self.w18_auto_config_load_ms,
            if (self.w18_auto_config_parity) "yes" else "no",
            self.w18_file_bytes,
            self.w18_wired_weight_bytes,
            self.w18_meta_blob_bytes,
            self.w19_rank,
            self.w19_pool_capacity_bytes / 1024,
            self.w19_adapter_wired_bytes / 1024,
            self.w19_base_decode_us,
            self.w19_zero_adapter_decode_us,
            self.w19_active_lora_decode_us,
            self.w19_delta_overhead_us,
            if (self.w19_zero_adapter_exact_match) "yes" else "no",
            if (self.w19_unload_restores_exact) "yes" else "no",
            self.w19_heap_delta.blocks_in_use,
        });
        try out.print(
            \\bench.m75.c22.grammar_bitmask    vocab={d} compile_us={d:.2} mask_eval_us={d:.2} schema_match={s} malloc_blocks_delta={d} malloc_bytes_delta={d}
            \\bench.m75.c19.monitor_json       sample_us={d:.2} cores={d}P+{d}E wired_limit_MiB={d} live_reclaimable_MiB={d} json_B={d} malloc_blocks_delta={d}
            \\
        , .{
            self.c22_vocab_size,
            self.c22_compile_us,
            self.c22_mask_eval_us,
            if (self.c22_schema_valid_match) "yes" else "no",
            self.c22_heap_delta.blocks_in_use,
            self.c22_heap_delta.size_in_use,
            self.c19_sample_us,
            self.c19_p_cores,
            self.c19_e_cores,
            self.c19_wired_limit_mib,
            self.c19_live_reclaimable_mib,
            self.c19_json_bytes,
            self.c19_heap_delta.blocks_in_use,
        });
        for (self.c22_scale_points[0..self.c22_scale_count]) |sp| {
            try out.print(
                "bench.m75.c22.xgrammar_scale     vocab={s}({d}) precomp_KiB={d} direct_us={d:.2} cold_us={d:.2} warm_us={d:.2} cold_speedup={d:.2}x warm_speedup={d:.1}x is_allowed_ns={d:.1} parity={s} malloc_blocks_delta={d}\n",
                .{
                    sp.label,
                    sp.vocab_size,
                    sp.precomp_mask_kib,
                    sp.direct_us,
                    sp.cold_us,
                    sp.warm_us,
                    sp.cold_speedup,
                    sp.warm_speedup,
                    sp.is_allowed_ns,
                    if (sp.parity_ok) "yes" else "no",
                    sp.heap_delta.blocks_in_use,
                },
            );
        }
        try out.print(
            \\bench.m75.c21.embed_rerank       embed_dim={d} embed_us={d:.2} l2_norm={d:.4} rerank_docs={d} rerank_us={d:.2} sorted_ok={s} malloc_blocks_delta={d}
            \\bench.m75.r10.disk_prefix_cache  artifact_KiB={d} spill_us={d:.2} spill_GBs={d:.2} cold_reload_us={d:.2} reload_GBs={d:.2} token_verified={s} collision_rejected={s}
            \\
        , .{
            self.c21_embed_dim,
            self.c21_embed_us,
            self.c21_embed_l2_norm,
            self.c21_rerank_docs,
            self.c21_rerank_us,
            if (self.c21_rerank_sorted_ok) "yes" else "no",
            self.c21_heap_delta.blocks_in_use,
            self.r10_artifact_bytes / 1024,
            self.r10_spill_us,
            self.r10_spill_gbs,
            self.r10_reload_us,
            self.r10_reload_gbs,
            if (self.r10_token_verified) "yes" else "no",
            if (self.r10_collision_rejected) "yes" else "no",
        });
        for (self.r10_m5_sweep[0..self.r10_m5_count]) |pt| {
            try out.print(
                "bench.m75.r10.m5_sweep           prefix={s} tok={d} payload_KiB={d} chunk_KiB={d} spill_MBs={d:.2} reload_MBs={d:.2} cold_yields={d} preempt_us={d:.2} verified={s}\n",
                .{
                    pt.prefix_label,
                    pt.prefix_tokens,
                    pt.payload_bytes / 1024,
                    pt.write_chunk_bytes / 1024,
                    pt.spill_mbs,
                    pt.reload_mbs,
                    pt.io_yields_for_cold_reads,
                    pt.preempt_latency_us,
                    if (pt.verified) "yes" else "no",
                },
            );
        }
        if (self.r10_m5_count > 0) {
            var max_spill_mbs: f64 = 0.0;
            var max_reload_mbs: f64 = 0.0;
            var all_ok = true;
            for (self.r10_m5_sweep[0..self.r10_m5_count]) |pt| {
                if (pt.spill_mbs > max_spill_mbs) max_spill_mbs = pt.spill_mbs;
                if (pt.reload_mbs > max_reload_mbs) max_reload_mbs = pt.reload_mbs;
                if (!pt.verified) all_ok = false;
            }
            try out.print(
                "bench.m75.r10.m5_summary         points={d} max_spill_MBs={d:.2} max_reload_MBs={d:.2} all_verified={s}\n",
                .{
                    self.r10_m5_count,
                    max_spill_mbs,
                    max_reload_mbs,
                    if (all_ok) "yes" else "no",
                },
            );
        }
        try out.print(
            "bench.m75.m925.serial_disk_cache  spill_us={d:.2} reload_us={d:.2} saria_deferred={s} media_isolated={s} parity={s} malloc_delta={d}\n",
            .{
                self.m925_serial_spill_us,
                self.m925_serial_reload_us,
                if (self.m925_saria_deferred_ok) "yes" else "no",
                if (self.m925_media_isolated) "yes" else "no",
                if (self.m925_parity_ok) "yes" else "no",
                self.m925_malloc_delta,
            },
        );
        try out.print(
            \\bench.m75.c17.c_abi_lifecycle    dylib_dlopen={s} cycles={d} mean_cycle_ms={d:.3} leaked_wired_pages={d}
            \\bench.m75.real.qwen3_0_6b        status={s} wired_MiB={d} prefill_ms={d:.3} decode_ms_per_tok={d:.3} decode_tok_s={d:.2}
            \\bench.m75.real.qwen3_14b_4bit    status={s} wired_MiB={d} prefill_ms={d:.3} decode_ms_per_tok={d:.3} decode_tok_s={d:.2}
            \\bench.m75.swapouts_delta         {d}
            \\
        , .{
            if (self.c17_dylib_loaded) "yes" else "in_process",
            self.c17_cycles,
            self.c17_cycle_ms,
            self.c17_leaked_wired_pages,
            self.qwen3_06b.status,
            self.qwen3_06b.wired_mib,
            self.qwen3_06b.prefill_ms,
            self.qwen3_06b.decode_ms_per_tok,
            self.qwen3_06b.decode_tok_s,
            self.qwen3_14b.status,
            self.qwen3_14b.wired_mib,
            self.qwen3_14b.prefill_ms,
            self.qwen3_14b.decode_ms_per_tok,
            self.qwen3_14b.decode_tok_s,
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
        });
    }
};

fn runOptionalRealCheckpointM75(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    cfg_path: [:0]const u8,
) M75CheckpointCheck {
    const fd = std.c.open(amf_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return .{ .present = false, .executed = false, .status = "absent" };
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.size <= 0) {
        _ = std.c.close(fd);
        return .{ .present = false, .executed = false, .status = "absent" };
    }
    const file_bytes: u64 = @intCast(st.size);
    _ = std.c.close(fd);

    const cfd = std.c.open(cfg_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (cfd < 0) return .{ .present = true, .executed = false, .status = "missing_config" };
    var cst: std.c.Stat = undefined;
    if (std.c.fstat(cfd, &cst) != 0 or cst.size <= 0 or cst.size > 4 * 1024 * 1024) {
        _ = std.c.close(cfd);
        return .{ .present = true, .executed = false, .status = "missing_config" };
    }
    const cfg_len: usize = @intCast(cst.size);
    const cfg_bytes = allocator.alloc(u8, cfg_len) catch {
        _ = std.c.close(cfd);
        return .{ .present = true, .executed = false, .status = "oom" };
    };
    defer allocator.free(cfg_bytes);
    var rd: usize = 0;
    while (rd < cfg_len) {
        const rc = std.c.pread(cfd, cfg_bytes.ptr + rd, cfg_len - rd, @intCast(rd));
        if (rc <= 0) {
            _ = std.c.close(cfd);
            return .{ .present = true, .executed = false, .status = "io_error" };
        }
        rd += @intCast(rc);
    }
    _ = std.c.close(cfd);

    const vm_now = vmstat.Snapshot.capture() catch {
        return .{ .present = true, .executed = false, .status = "vmstat_error" };
    };
    const required_with_margin = file_bytes + (768 * 1024 * 1024);
    if (vm_now.liveZeroSwapReclaimableBytes() < required_with_margin) {
        return .{
            .present = true,
            .executed = false,
            .status = "skipped_live_ram_headroom",
            .wired_mib = file_bytes >> 20,
        };
    }

    const qcfg = qwen3.ModelConfig.fromJson(allocator, cfg_bytes) catch {
        return .{ .present = true, .executed = false, .status = "config_parse_error" };
    };
    var model = qwen3.Qwen3Model.loadFromFile(allocator, amf_path, qcfg, .{
        .max_seq_len = 512,
        .max_tree_nodes = 1,
        .verify_crcs = false,
        .startup_canary = false,
    }) catch {
        return .{ .present = true, .executed = false, .status = "skipped_budget_headroom", .wired_mib = file_bytes >> 20 };
    };
    defer model.deinit(allocator);

    const prompt = [_]u32{ 1, 15, 42, 87, 103, 211, 319, 405, 512, 601, 712, 834, 921, 1011, 1105, 1209 };
    const t0 = vmstat.nowNs() catch 0;
    var tok = model.prefillPrompt(&prompt, true) catch {
        return .{ .present = true, .executed = false, .status = "prefill_error" };
    };
    const t1 = vmstat.nowNs() catch t0;
    var pos: u32 = prompt.len;
    const decode_steps: u32 = 8;
    for (0..decode_steps) |_| {
        tok = model.stepDecode(tok, pos) catch {
            return .{ .present = true, .executed = false, .status = "decode_error" };
        };
        pos += 1;
    }
    const t2 = vmstat.nowNs() catch t1;
    const prefill_ms = @as(f64, @floatFromInt(t1 -| t0)) / 1_000_000.0;
    const dec_ms = (@as(f64, @floatFromInt(t2 -| t1)) / @as(f64, @floatFromInt(decode_steps))) / 1_000_000.0;
    const tok_s = if (dec_ms > 0.0) 1000.0 / dec_ms else 0.0;
    return .{
        .present = true,
        .executed = true,
        .status = "verified_zero_swap",
        .wired_mib = model.totalWiredBytes() >> 20,
        .prefill_ms = prefill_ms,
        .decode_ms_per_tok = dec_ms,
        .decode_tok_s = tok_s,
    };
}

fn runM75C22ScalePoint(
    allocator: std.mem.Allocator,
    label: []const u8,
    vocab_size_u32: u32,
    eval_iters_raw: u32,
) !M75C22ScalePoint {
    const v: usize = @max(@as(usize, 512), @min(@as(usize, vocab_size_u32), grammar.MAX_VOCAB_SIZE));
    const eval_iters: usize = @max(@as(usize, 2), @as(usize, eval_iters_raw));
    const direct_iters: usize = @max(@as(usize, 1), @min(eval_iters, @as(usize, 4)));

    const tok_slices = try allocator.alloc(?[]const u8, v);
    defer allocator.free(tok_slices);
    const pool = try allocator.alloc(u8, v * 16);
    defer allocator.free(pool);

    var p_off: usize = 0;
    tok_slices[0] = null; // EOS special token
    for (1..257) |ti| {
        pool[p_off] = @intCast(ti - 1);
        tok_slices[ti] = pool[p_off .. p_off + 1];
        p_off += 1;
    }

    const struct_lits = [_][]const u8{
        "{\"name\":\"",
        "\",\"score\":",
        ",\"ratio\":",
        ",\"active\":",
        "true",
        "false",
        "null",
        ",\"tags\":[\"",
        "\"]}",
        "\"}",
        "\",",
        "</think>",
        "<think>",
        "</th",
        "<tool_call>",
        "\\n",
        "\\u00",
        "\\\"",
        "\"aminfer",
        "a<b",
    };
    const alpha = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_ ";
    for (257..v) |ti| {
        const start_off = p_off;
        const k = ti - 257;
        const bucket = k % 20;
        if (k < struct_lits.len) {
            tok_slices[ti] = struct_lits[k];
            continue;
        }
        if (bucket < 9) {
            // ~45%: unique plain-ASCII BPE words/subwords (3..8 bytes)
            const len: usize = 3 + (k % 6);
            var x: usize = k *% 2654435761 +% 17;
            for (0..len) |_| {
                pool[p_off] = alpha[x % alpha.len];
                p_off += 1;
                x = (x >> 5) ^ (x *% 31 +% 7);
            }
            tok_slices[ti] = pool[start_off..p_off];
        } else if (bucket < 15) {
            // ~30%: unique multi-byte UTF-8 CJK / accented / emoji tokens (3..9 bytes)
            const n_chars: usize = 1 + (k % 3);
            var x: usize = k;
            for (0..n_chars) |ci| {
                if ((k + ci) % 11 == 0) {
                    // 4-byte emoji U+1F600..U+1F63F
                    const cp: u21 = 0x1F600 + @as(u21, @intCast(x % 64));
                    p_off += std.unicode.utf8Encode(cp, pool[p_off .. p_off + 4]) catch 0;
                } else if ((k + ci) % 5 == 0) {
                    // 2-byte Latin U+00C0..U+023F
                    const cp: u21 = 0x00C0 + @as(u21, @intCast(x % 384));
                    p_off += std.unicode.utf8Encode(cp, pool[p_off .. p_off + 4]) catch 0;
                } else {
                    // 3-byte CJK U+4E00..U+9EBF
                    const cp: u21 = 0x4E00 + @as(u21, @intCast(x % 20_672));
                    p_off += std.unicode.utf8Encode(cp, pool[p_off .. p_off + 4]) catch 0;
                }
                x = x / 7 + 13;
            }
            tok_slices[ti] = pool[start_off..p_off];
        } else if (bucket < 17) {
            // ~10%: unique numeric / integer / float / exponent tokens
            const s = switch (k % 4) {
                0 => std.fmt.bufPrint(pool[p_off .. p_off + 12], "{d}", .{k % 100_000}) catch "0",
                1 => std.fmt.bufPrint(pool[p_off .. p_off + 12], "-{d}", .{1 + (k % 9_999)}) catch "-1",
                2 => std.fmt.bufPrint(pool[p_off .. p_off + 12], ".{d}", .{k % 10_000}) catch ".5",
                else => std.fmt.bufPrint(pool[p_off .. p_off + 12], "e+{d}", .{k % 99}) catch "e+1",
            };
            p_off += s.len;
            tok_slices[ti] = pool[start_off..p_off];
        } else if (bucket == 17) {
            // ~5%: whitespace / indent tokens
            const ws_chars = [_]u8{ ' ', ' ', '\n', '\t' };
            const len: usize = 1 + (k % 6);
            for (0..len) |wi| {
                pool[p_off] = ws_chars[(k + wi) % ws_chars.len];
                p_off += 1;
            }
            tok_slices[ti] = pool[start_off..p_off];
        } else if (bucket == 18) {
            // ~5%: mixed punctuation, quotes, escapes, `<` tokens
            const pfx_kind = k % 5;
            const s = switch (pfx_kind) {
                0 => std.fmt.bufPrint(pool[p_off .. p_off + 12], "\"k{d}", .{k % 9999}) catch "\"k",
                1 => std.fmt.bufPrint(pool[p_off .. p_off + 12], "v{d}\"", .{k % 9999}) catch "v\"",
                2 => std.fmt.bufPrint(pool[p_off .. p_off + 12], "a{d}<b", .{k % 999}) catch "a<b",
                3 => std.fmt.bufPrint(pool[p_off .. p_off + 12], "t{d}\\n", .{k % 999}) catch "t\\n",
                else => std.fmt.bufPrint(pool[p_off .. p_off + 12], "{d},", .{k % 9999}) catch "1,",
            };
            p_off += s.len;
            tok_slices[ti] = pool[start_off..p_off];
        } else {
            // ~5%: partial UTF-8 BPE byte fragments & control-containing tokens
            if (k % 2 == 0) {
                pool[p_off] = 0xE4 + @as(u8, @intCast(k % 6));
                pool[p_off + 1] = 0x80 + @as(u8, @intCast((k >> 3) & 0x3F));
                p_off += 2;
            } else {
                pool[p_off] = 0xF0;
                pool[p_off + 1] = 0x90 + @as(u8, @intCast(k & 0x2F));
                p_off += 2;
            }
            tok_slices[ti] = pool[start_off..p_off];
        }
    }

    const eos_ids = [_]u32{0};
    var vocab_index = try grammar.VocabIndex.initFromSlices(allocator, tok_slices, &eos_ids);
    defer vocab_index.deinit(allocator);

    var pc_cache = try grammar.PcMaskCache.init(allocator, v, 32);
    defer pc_cache.deinit(allocator);

    const schema_json =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "name": {"type": "string"},
        \\    "score": {"type": "integer"},
        \\    "ratio": {"type": "number"},
        \\    "active": {"type": "boolean"},
        \\    "tags": {"type": "array", "items": {"type": "string"}}
        \\  },
        \\  "required": ["name", "score", "ratio", "active", "tags"],
        \\  "additionalProperties": false
        \\}
    ;
    const gprog = try allocator.create(grammar.GrammarProgram);
    defer allocator.destroy(gprog);
    try grammar.compileJsonSchemaWithEnvelope(gprog, schema_json, .{
        .thinking_mode = .already_in_think,
        .think_open = "<think>",
        .think_close = "</think>",
    });

    const state_prefixes = [_][]const u8{
        "thinking step 1 ",
        "plan</think>{\"name\":\"aminfer",
        "plan</think>{\"name\":\"aminfer\",\"score\":",
        "plan</think>{\"name\":\"aminfer\",\"score\":42,\"ratio\":3",
    };
    var states: [state_prefixes.len]grammar.GrammarState = undefined;
    for (state_prefixes, 0..) |pfx, si| {
        states[si] = gprog.initialState();
        if (!gprog.advanceBytes(&states[si], pfx)) return error.InvalidConfig;
    }

    const mask_words = grammar.bitmaskWordCount(v);
    const mask_dir = try allocator.alloc(u32, mask_words);
    defer allocator.free(mask_dir);
    const mask_cold = try allocator.alloc(u32, mask_words);
    defer allocator.free(mask_cold);
    const mask_warm = try allocator.alloc(u32, mask_words);
    defer allocator.free(mask_warm);

    // 1. Verify 100% bit-for-bit parity across all states (and prime warm PcMaskCache).
    var parity_ok = true;
    for (&states) |*st| {
        grammar.fillAllowedTokenBitmaskDirect(gprog, st, tok_slices, &eos_ids, mask_dir);
        vocab_index.fillAllowedTokenBitmask(gprog, st, mask_cold);
        vocab_index.fillAllowedTokenBitmaskCached(gprog, st, &pc_cache, mask_warm);
        if (!std.mem.eql(u32, mask_dir, mask_cold) or !std.mem.eql(u32, mask_dir, mask_warm)) {
            parity_ok = false;
        }
        // Spot-check `isTokenAllowed` parity across evenly strided tokens across the entire vocab.
        const stride: usize = @max(@as(usize, 1), v / 256);
        var tid: usize = 0;
        while (tid < v) : (tid += stride) {
            if (vocab_index.isTokenAllowed(gprog, st, @intCast(tid)) != grammar.isTokenAllowed(mask_dir, @intCast(tid))) {
                parity_ok = false;
            }
        }
    }

    // 2. Measure `fillAllowedTokenBitmaskDirect` baseline latency.
    const d_t0 = try vmstat.nowNs();
    for (0..direct_iters) |_| {
        for (&states) |*st| {
            grammar.fillAllowedTokenBitmaskDirect(gprog, st, tok_slices, &eos_ids, mask_dir);
        }
    }
    const d_t1 = try vmstat.nowNs();
    const direct_us = (@as(f64, @floatFromInt(d_t1 -| d_t0)) / @as(f64, @floatFromInt(direct_iters * states.len))) / 1000.0;

    // 3. Measure accelerated cold (`fillAllowedTokenBitmask`), warm `PcMaskCache`, and T=0 `isTokenAllowed`
    //    inside a zero-allocation malloc window.
    const hb = try vmstat.Snapshot.capture();
    const c_t0 = try vmstat.nowNs();
    for (0..eval_iters) |_| {
        for (&states) |*st| {
            vocab_index.fillAllowedTokenBitmask(gprog, st, mask_cold);
        }
    }
    const c_t1 = try vmstat.nowNs();

    const w_t0 = try vmstat.nowNs();
    const warm_iters = eval_iters * 8;
    for (0..warm_iters) |_| {
        for (&states) |*st| {
            vocab_index.fillAllowedTokenBitmaskCached(gprog, st, &pc_cache, mask_warm);
        }
    }
    const w_t1 = try vmstat.nowNs();

    const probe_iters: usize = 4096;
    const p_t0 = try vmstat.nowNs();
    var allowed_acc: usize = 0;
    for (0..probe_iters) |pi| {
        const st = &states[pi & 3];
        const tid: u32 = @intCast((pi *% 7919) % v);
        if (vocab_index.isTokenAllowed(gprog, st, tid)) allowed_acc += 1;
    }
    std.mem.doNotOptimizeAway(allowed_acc);
    const p_t1 = try vmstat.nowNs();
    const ha = try vmstat.Snapshot.capture();

    const cold_us = (@as(f64, @floatFromInt(c_t1 -| c_t0)) / @as(f64, @floatFromInt(eval_iters * states.len))) / 1000.0;
    const warm_us = (@as(f64, @floatFromInt(w_t1 -| w_t0)) / @as(f64, @floatFromInt(warm_iters * states.len))) / 1000.0;
    const is_allowed_ns = @as(f64, @floatFromInt(p_t1 -| p_t0)) / @as(f64, @floatFromInt(probe_iters));

    return .{
        .label = label,
        .vocab_size = @intCast(v),
        .precomp_mask_kib = vocab_index.precomputedMaskBytes() / 1024,
        .direct_us = direct_us,
        .cold_us = cold_us,
        .warm_us = warm_us,
        .is_allowed_ns = is_allowed_ns,
        .cold_speedup = if (cold_us > 0.0) direct_us / cold_us else 0.0,
        .warm_speedup = if (warm_us > 0.0) direct_us / warm_us else 0.0,
        .parity_ok = parity_ok,
        .heap_delta = vmstat.heapDelta(hb, ha),
    };
}

fn m925SyntheticByte(seed: u64, tag: u64, boundary: u32, extra: u32, index: usize) u8 {
    var x: u64 = seed ^ tag;
    x ^= @as(u64, boundary) *% 0x9E37_79B9_7F4A_7C15;
    x ^= @as(u64, extra) *% 0xC2B2_AE3D_27D4_EB4F;
    x ^= @as(u64, @intCast(index)) *% 0x1656_67B1_9E37_79F9;
    x ^= x >> 29;
    x *%= 0xBF58_476D_1CE4_E5B9;
    x ^= x >> 32;
    return @truncate(x);
}

const M925SyntheticTarget = struct {
    seed: u64,
    restore_ok: bool = false,
    last_boundary: u32 = 0,
    last_mrope_next_pos: u32 = 0,

    const kv_len: usize = 64 * 1024;
    const state_len: usize = 4 * 1024;

    fn encode(
        ctx: *anyopaque,
        boundary: u32,
        mrope_next_pos: u32,
        kv_out: []u8,
        state_out: []u8,
    ) anyerror!serial_disk_cache.EncodedSizes {
        const self: *M925SyntheticTarget = @ptrCast(@alignCast(ctx));
        if (kv_out.len < kv_len or state_out.len < state_len) return error.BufferTooSmall;
        for (kv_out[0..kv_len], 0..) |*byte, i| {
            byte.* = m925SyntheticByte(self.seed, 0x4B56, boundary, mrope_next_pos, i);
        }
        for (state_out[0..state_len], 0..) |*byte, i| {
            byte.* = m925SyntheticByte(self.seed, 0x5354, boundary, mrope_next_pos, i);
        }
        return .{ .kv_bytes = kv_len, .state_bytes = state_len };
    }

    fn restore(
        ctx: *anyopaque,
        kv_in: []const u8,
        state_in: []const u8,
        expected: serial_disk_envelope.Expected,
    ) anyerror!void {
        const self: *M925SyntheticTarget = @ptrCast(@alignCast(ctx));
        if (kv_in.len != kv_len or state_in.len != state_len) return error.InvalidData;
        for (kv_in, 0..) |byte, i| {
            if (byte != m925SyntheticByte(self.seed, 0x4B56, expected.boundary_seq_len, expected.mrope_next_pos, i)) return error.InvalidData;
        }
        for (state_in, 0..) |byte, i| {
            if (byte != m925SyntheticByte(self.seed, 0x5354, expected.boundary_seq_len, expected.mrope_next_pos, i)) return error.InvalidData;
        }
        self.restore_ok = true;
        self.last_boundary = expected.boundary_seq_len;
        self.last_mrope_next_pos = expected.mrope_next_pos;
    }
};

const M925SyntheticSpec = struct {
    seed: u64,
    validate_ok: bool = false,
    apply_ok: bool = false,

    const state_len: usize = 1024;

    fn encode(ctx: *anyopaque, boundary: u32, lookahead_token: u32, out: []u8) anyerror![]const u8 {
        const self: *M925SyntheticSpec = @ptrCast(@alignCast(ctx));
        if (out.len < state_len) return error.BufferTooSmall;
        for (out[0..state_len], 0..) |*byte, i| {
            byte.* = m925SyntheticByte(self.seed, 0x5350, boundary, lookahead_token, i);
        }
        return out[0..state_len];
    }

    fn validate(ctx: *anyopaque, bytes: []const u8, expected: serial_disk_cache.SpecExpected) anyerror!void {
        const self: *M925SyntheticSpec = @ptrCast(@alignCast(ctx));
        if (bytes.len != state_len) return error.InvalidData;
        for (bytes, 0..) |byte, i| {
            if (byte != m925SyntheticByte(self.seed, 0x5350, expected.boundary_seq_len, expected.lookahead_token, i)) return error.InvalidData;
        }
        self.validate_ok = true;
    }

    fn apply(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *M925SyntheticSpec = @ptrCast(@alignCast(ctx));
        if (bytes.len != state_len) return error.InvalidData;
        self.apply_ok = true;
    }
};

pub fn runM75WithConfig(allocator: std.mem.Allocator, cfg: M75Config) !M75Report {
    const vm_before = try vmstat.Snapshot.capture();
    const facts = try sysinfo.Facts.read();
    var dev = try metal.Device.open();
    defer dev.close();
    const dev_info = try dev.info();
    const profile = chip_profile_mod.ChipProfile.resolve(
        facts,
        dev_info.name(),
        dev_info.appleGpuFamily(),
        null,
    );
    var gpu_name_buf: [128]u8 = @splat(0);
    const gname = dev_info.name();
    const gpu_len = @min(gname.len, gpu_name_buf.len);
    @memcpy(gpu_name_buf[0..gpu_len], gname[0..gpu_len]);

    // Build temporary directory in `TMPDIR` (or `/tmp` fallback) and clean up unconditionally.
    const tmp_root_z = std.c.getenv("TMPDIR") orelse "/tmp";
    const tmp_root = std.mem.trimEnd(u8, std.mem.span(tmp_root_z), "/");
    const pid: u32 = @bitCast(std.c.getpid());
    const stamp: u64 = try vmstat.nowNs();

    const qcfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .vocab_size = 512,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 256,
        .tie_word_embeddings = false,
    };
    const base_amf = try qwen3.buildSyntheticAmfImageWithSpec(allocator, qcfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x75);
    defer allocator.free(base_amf);

    const cfg_json =
        \\{
        \\  "model_type": "qwen3",
        \\  "architectures": ["Qwen3ForCausalLM"],
        \\  "vocab_size": 512,
        \\  "hidden_size": 128,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 64,
        \\  "intermediate_size": 256,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 1000000.0,
        \\  "max_position_embeddings": 2048,
        \\  "tie_word_embeddings": false,
        \\  "quantization": {"bits": 4, "group_size": 64}
        \\}
    ;
    const tok_json =
        \\{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]},"added_tokens":[{"id":4,"content":"<|im_start|>","special":true},{"id":5,"content":"<|im_end|>","special":true}]}
    ;

    const sf_amf = try amf.embedMetadataIntoAmfBytes(allocator, base_amf, &.{
        .{ .name = amf.META_CONFIG_JSON, .payload = cfg_json },
        .{ .name = amf.META_TOKENIZER_JSON, .payload = tok_json },
    });
    defer allocator.free(sf_amf);

    var sf_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const sf_raw = try std.fmt.bufPrint(sf_path_buf[0 .. sf_path_buf.len - 1], "{s}/aminfer_m75_sf_{d}_{d}.amf", .{ tmp_root, pid, stamp });
    sf_path_buf[sf_raw.len] = 0;
    const sf_path: [:0]const u8 = sf_path_buf[0..sf_raw.len :0];
    {
        const fd = std.c.open(sf_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.FileOpenFailed;
        defer _ = std.c.close(fd);
        var wr: usize = 0;
        while (wr < sf_amf.len) {
            const rc = std.c.write(fd, sf_amf.ptr + wr, sf_amf.len - wr);
            if (rc <= 0) return error.FileWriteFailed;
            wr += @intCast(rc);
        }
    }
    defer _ = std.c.unlink(sf_path.ptr);

    // -----------------------------------------------------------------------
    // 1. W18: Header-only `inspectAmfPath` (`0` weight mlock) & auto-config load
    // -----------------------------------------------------------------------
    const inspect_iters = @max(@as(u32, 1), cfg.inspect_iters);
    var first_info = try amf.inspectAmfPath(allocator, sf_path);
    defer first_info.deinit(allocator);
    const w18_wired_b = page.currentProcessWiredBytes();
    const ins_t0 = try vmstat.nowNs();
    for (0..inspect_iters) |_| {
        var inf = try amf.inspectAmfPath(allocator, sf_path);
        inf.deinit(allocator);
    }
    const ins_t1 = try vmstat.nowNs();
    const w18_wired_a = page.currentProcessWiredBytes();
    const w18_inspect_us = (@as(f64, @floatFromInt(ins_t1 -| ins_t0)) / @as(f64, @floatFromInt(inspect_iters))) / 1000.0;
    const w18_wired_delta: i64 = if (w18_wired_a >= w18_wired_b)
        @intCast(@min(w18_wired_a - w18_wired_b, @as(u64, std.math.maxInt(i64))))
    else
        -@as(i64, @intCast(@min(w18_wired_b - w18_wired_a, @as(u64, std.math.maxInt(i64)))));

    const load_t0 = try vmstat.nowNs();
    var model = try qwen3.Qwen3Model.loadFromFileAutoConfig(allocator, sf_path, null, .{
        .max_seq_len = 256,
        .max_tree_nodes = 1,
        .startup_canary = false,
    });
    var model_alive = true;
    defer if (model_alive) model.deinit(allocator);
    const load_t1 = try vmstat.nowNs();
    const w18_auto_load_ms = @as(f64, @floatFromInt(load_t1 -| load_t0)) / 1_000_000.0;

    var ref_model = try qwen3.Qwen3Model.loadFromBytes(allocator, base_amf, qcfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 1,
        .startup_canary = false,
    });
    var ref_model_alive = true;
    defer if (ref_model_alive) ref_model.deinit(allocator);

    const prompt_ids = [_]u32{ 3, 17, 42, 99, 128, 255 };
    const tok_auto = try model.prefillPrompt(&prompt_ids, true);
    const tok_ref = try ref_model.prefillPrompt(&prompt_ids, true);
    ref_model.deinit(allocator);
    ref_model_alive = false;
    const w18_parity = (tok_auto == tok_ref) and
        (first_info.config_meta.present and first_info.config_meta.crc_valid) and
        (first_info.tokenizer_meta.present and first_info.tokenizer_meta.crc_valid);

    // -----------------------------------------------------------------------
    // 2. W19: `active_adapters == 0` zero-overhead fast path vs rank-8 LoRA delta
    // -----------------------------------------------------------------------
    const lora_steps = @max(@as(u32, 2), cfg.lora_decode_steps);
    var base_logits_snap: [512]f16 = undefined;
    model.seq_len = 0;
    _ = try model.prefillPrompt(&prompt_ids, true);
    @memcpy(&base_logits_snap, model.readLastLogitsF16()[0..512]);

    const base_t0 = try vmstat.nowNs();
    var step_tok = tok_auto;
    for (0..lora_steps) |si| {
        step_tok = try model.stepDecode(step_tok, @intCast(prompt_ids.len + si));
    }
    const base_t1 = try vmstat.nowNs();
    const w19_base_us = (@as(f64, @floatFromInt(base_t1 -| base_t0)) / @as(f64, @floatFromInt(lora_steps))) / 1000.0;

    var lora_reg = try lora.LoraRegistry.init(.{
        .pool_bytes = 512 * 1024,
        .allocator = allocator,
        .base_shape = model.baseLoraShape(),
        .sme_dispatcher = if (model.sme_rt) |srt| &srt.dispatcher else null,
    });
    defer lora_reg.deinit(allocator);
    model.attachLoraRegistry(&lora_reg);

    model.seq_len = 0;
    _ = try model.prefillPrompt(&prompt_ids, true);
    var zero_bypass_match = true;
    for (model.readLastLogitsF16()[0..512], 0..) |v, idx| {
        if (@as(u16, @bitCast(v)) != @as(u16, @bitCast(base_logits_snap[idx]))) {
            zero_bypass_match = false;
            break;
        }
    }
    const z_t0 = try vmstat.nowNs();
    step_tok = tok_auto;
    for (0..lora_steps) |si| {
        step_tok = try model.stepDecode(step_tok, @intCast(prompt_ids.len + si));
    }
    const z_t1 = try vmstat.nowNs();
    const w19_zero_us = (@as(f64, @floatFromInt(z_t1 -| z_t0)) / @as(f64, @floatFromInt(lora_steps))) / 1000.0;

    // Build rank-8 `.amlora` across all layers for `q_proj` and `v_proj`
    const r = cfg.lora_rank;
    const h = qcfg.hidden_size;
    const q_dim = qcfg.qDim();
    const kv_dim = qcfg.kvDim();
    const a_q = try allocator.alloc(f32, @as(usize, r) * h);
    defer allocator.free(a_q);
    const b_q = try allocator.alloc(f32, @as(usize, q_dim) * r);
    defer allocator.free(b_q);
    const a_v = try allocator.alloc(f32, @as(usize, r) * h);
    defer allocator.free(a_v);
    const b_v = try allocator.alloc(f32, @as(usize, kv_dim) * r);
    defer allocator.free(b_v);
    for (a_q, 0..) |*x, i| x.* = 0.02 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3));
    for (b_q, 0..) |*x, i| x.* = 0.02 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2));
    for (a_v, 0..) |*x, i| x.* = 0.015 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4));
    for (b_v, 0..) |*x, i| x.* = 0.015 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3));

    const lspecs = [_]lora.SyntheticLoraSpec{
        .{ .layer = 0, .target = .q_proj, .n = q_dim, .k = h, .rank = r, .a_f32 = a_q, .b_f32 = b_q },
        .{ .layer = 0, .target = .v_proj, .n = kv_dim, .k = h, .rank = r, .a_f32 = a_v, .b_f32 = b_v },
        .{ .layer = 1, .target = .q_proj, .n = q_dim, .k = h, .rank = r, .a_f32 = a_q, .b_f32 = b_q },
        .{ .layer = 1, .target = .v_proj, .n = kv_dim, .k = h, .rank = r, .a_f32 = a_v, .b_f32 = b_v },
    };
    const amlora_bytes = try lora.buildSyntheticAmloraBytes(allocator, "coder_r8", r, @floatFromInt(r * 2), &lspecs);
    defer allocator.free(amlora_bytes);

    _ = try lora_reg.loadAdapterFromBytes(allocator, "coder_r8", amlora_bytes);
    const w19_adapter_wired = lora_reg.stats().pool_used_bytes;
    try model.selectModelAdapter("qwen3:coder_r8");

    model.seq_len = 0;
    _ = try model.prefillPrompt(&prompt_ids, true);
    step_tok = try model.stepDecode(tok_auto, @intCast(prompt_ids.len));
    step_tok = try model.stepDecode(step_tok, @intCast(prompt_ids.len + 1));
    const hb_lora = try vmstat.Snapshot.capture();
    const act_t0 = try vmstat.nowNs();
    for (0..lora_steps) |si| {
        step_tok = try model.stepDecode(step_tok, @intCast(prompt_ids.len + 2 + si));
    }
    const act_t1 = try vmstat.nowNs();
    const ha_lora = try vmstat.Snapshot.capture();
    const w19_heap_delta = vmstat.heapDelta(hb_lora, ha_lora);
    const w19_active_us = (@as(f64, @floatFromInt(act_t1 -| act_t0)) / @as(f64, @floatFromInt(lora_steps))) / 1000.0;

    try lora_reg.unloadAdapter(allocator, "coder_r8");
    model.setActiveLoraSlot(lora.NO_ADAPTER);
    model.seq_len = 0;
    _ = try model.prefillPrompt(&prompt_ids, true);
    var unload_match = true;
    for (model.readLastLogitsF16()[0..512], 0..) |v, idx| {
        if (@as(u16, @bitCast(v)) != @as(u16, @bitCast(base_logits_snap[idx]))) {
            unload_match = false;
            break;
        }
    }
    model.attachLoraRegistry(null);

    // -----------------------------------------------------------------------
    // 3. C22: Preallocated `json_schema` bitmask compile & per-step eval (`0` alloc)
    // -----------------------------------------------------------------------
    const g_vocab: usize = @max(@as(usize, 256), @as(usize, cfg.grammar_vocab_size));
    const tok_slices = try allocator.alloc(?[]const u8, g_vocab);
    defer allocator.free(tok_slices);
    var single_bytes: [256][1]u8 = undefined;
    for (0..256) |b| {
        single_bytes[b][0] = @intCast(b);
        tok_slices[b] = single_bytes[b][0..1];
    }
    const multichar_lits = [_][]const u8{
        "{\"name\":\"",  "\",\"score\":", ",\"active\":", "true", "false",
        ",\"tags\":[\"", "\"]}",          "\"aminfer\"",  "100",  "42",
    };
    for (256..g_vocab) |ti| {
        tok_slices[ti] = multichar_lits[(ti - 256) % multichar_lits.len];
    }
    const eos_ids = [_]u32{0};
    var vocab_index = try grammar.VocabIndex.initFromSlices(allocator, tok_slices, &eos_ids);
    defer vocab_index.deinit(allocator);

    const schema_json =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "name": {"type": "string"},
        \\    "score": {"type": "integer"},
        \\    "active": {"type": "boolean"},
        \\    "tags": {"type": "array", "items": {"type": "string"}}
        \\  },
        \\  "required": ["name", "score", "active", "tags"],
        \\  "additionalProperties": false
        \\}
    ;
    var gprog = try allocator.create(grammar.GrammarProgram);
    defer allocator.destroy(gprog);
    const comp_t0 = try vmstat.nowNs();
    try grammar.compileJsonSchema(gprog, schema_json);
    const comp_t1 = try vmstat.nowNs();
    const c22_compile_us = @as(f64, @floatFromInt(comp_t1 -| comp_t0)) / 1000.0;

    const mask_words = (g_vocab + 31) / 32;
    const bitmask = try allocator.alloc(u32, mask_words);
    defer allocator.free(bitmask);
    var gstate = gprog.initialState();
    _ = gprog.advanceBytes(&gstate, "{\"name\":\"am");

    const eval_iters = @max(@as(u32, 1), cfg.grammar_eval_iters);
    const hb_c22 = try vmstat.Snapshot.capture();
    const ev_t0 = try vmstat.nowNs();
    for (0..eval_iters) |_| {
        vocab_index.fillAllowedTokenBitmask(gprog, &gstate, bitmask);
    }
    const ev_t1 = try vmstat.nowNs();
    const ha_c22 = try vmstat.Snapshot.capture();
    const c22_heap_delta = vmstat.heapDelta(hb_c22, ha_c22);
    const c22_mask_eval_us = (@as(f64, @floatFromInt(ev_t1 -| ev_t0)) / @as(f64, @floatFromInt(eval_iters))) / 1000.0;
    const c22_valid = gprog.matchesComplete("{\"name\":\"aminfer\",\"score\":100,\"active\":true,\"tags\":[\"m4\"]}") and
        (grammar.countAllowedTokens(bitmask, g_vocab) > 0);

    // 3b. M9.24 (`#56`, `C22`, ADR-0035): 151K (`Qwen3`) & 248K (`Qwen4`) XGrammar scale microbench
    var c22_scale_points: [2]M75C22ScalePoint = @splat(.{});
    var c22_scale_count: usize = 0;
    if (cfg.c22_scale_vocab_qwen3 > 0) {
        c22_scale_points[c22_scale_count] = try runM75C22ScalePoint(
            allocator,
            "Qwen3-151K",
            cfg.c22_scale_vocab_qwen3,
            cfg.c22_scale_iters,
        );
        c22_scale_count += 1;
    }
    if (cfg.c22_scale_vocab_qwen4 > 0) {
        c22_scale_points[c22_scale_count] = try runM75C22ScalePoint(
            allocator,
            "Qwen4-248K",
            cfg.c22_scale_vocab_qwen4,
            cfg.c22_scale_iters,
        );
        c22_scale_count += 1;
    }

    // -----------------------------------------------------------------------
    // 4. C19: Rootless `aminfer monitor --json` telemetry snapshot latency
    // -----------------------------------------------------------------------
    var sampler = try telemetry.Sampler.init();
    const palette = theme_mod.Theme.TRANS_PRIDE;
    const srv_empty: tui.ServerTelemetry = .{};
    var json_buf: [tui.JSON_BUF_CAP]u8 = undefined;
    _ = try sampler.sample();

    const tel_iters = @max(@as(u32, 1), cfg.telemetry_iters);
    var last_host: telemetry.HostSnapshot = try sampler.sample();
    var last_json_len: usize = (try tui.writeJsonSnapshot(&json_buf, &palette, &last_host, &srv_empty)).len;
    const tel_t0 = try vmstat.nowNs();
    for (0..tel_iters) |_| {
        last_host = try sampler.sample();
    }
    const hb_c19 = try vmstat.Snapshot.capture();
    for (0..tel_iters) |_| {
        const jb = try tui.writeJsonSnapshot(&json_buf, &palette, &last_host, &srv_empty);
        last_json_len = jb.len;
    }
    const tel_t1 = try vmstat.nowNs();
    const ha_c19 = try vmstat.Snapshot.capture();
    const c19_heap_delta = vmstat.heapDelta(hb_c19, ha_c19);
    const c19_sample_us = (@as(f64, @floatFromInt(tel_t1 -| tel_t0)) / @as(f64, @floatFromInt(tel_iters))) / 1000.0;

    // -----------------------------------------------------------------------
    // 5. C21: `lm_head`-elided `prefillEmbeddings` & cross-encoder `rerank`
    // -----------------------------------------------------------------------
    const embed_dim: u32 = 64;
    var emb_out: [64]f32 = undefined;
    const emb_iters = @max(@as(u32, 1), cfg.embed_iters);
    const doc0 = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const doc1 = [_]u32{ 12, 23, 34, 45, 56, 67, 78, 89 };
    const doc2 = [_]u32{ 13, 24, 35, 46, 57, 68, 79, 90 };
    const doc3 = [_]u32{ 14, 25, 36, 47, 58, 69, 80, 91 };
    const docs = [_][]const u32{ &doc0, &doc1, &doc2, &doc3 };
    var rerank_scores: [4]embed_rerank.RerankScore = undefined;

    for (0..2) |_| {
        _ = try model.prefillEmbeddings(&prompt_ids, .{
            .pooling = .mean,
            .dimensions = embed_dim,
            .normalize = true,
        }, &emb_out);
        _ = try model.rerankSequences(&docs, .{
            .mode = .yes_no_sigmoid,
            .positive_token_id = 10,
            .negative_token_id = 11,
            .temperature = 1.0,
        }, &rerank_scores);
    }

    const hb_c21 = try vmstat.Snapshot.capture();
    const emb_t0 = try vmstat.nowNs();
    for (0..emb_iters) |_| {
        _ = try model.prefillEmbeddings(&prompt_ids, .{
            .pooling = .mean,
            .dimensions = embed_dim,
            .normalize = true,
        }, &emb_out);
    }
    const emb_t1 = try vmstat.nowNs();
    const rrk_iters = @max(@as(u32, 1), cfg.rerank_iters);
    for (0..rrk_iters) |_| {
        _ = try model.rerankSequences(&docs, .{
            .mode = .yes_no_sigmoid,
            .positive_token_id = 10,
            .negative_token_id = 11,
            .temperature = 1.0,
        }, &rerank_scores);
    }
    const rrk_t1 = try vmstat.nowNs();
    const ha_c21 = try vmstat.Snapshot.capture();
    const c21_heap_delta = vmstat.heapDelta(hb_c21, ha_c21);

    const c21_embed_us = (@as(f64, @floatFromInt(emb_t1 -| emb_t0)) / @as(f64, @floatFromInt(emb_iters))) / 1000.0;
    const c21_rerank_us = (@as(f64, @floatFromInt(rrk_t1 -| emb_t1)) / @as(f64, @floatFromInt(rrk_iters))) / 1000.0;
    var norm_sq: f32 = 0.0;
    for (emb_out) |v| norm_sq += v * v;
    const c21_l2_norm = @sqrt(norm_sq);
    const c21_sorted_ok = (rerank_scores[0].score >= rerank_scores[1].score) and
        (rerank_scores[1].score >= rerank_scores[2].score) and
        (rerank_scores[2].score >= rerank_scores[3].score);
    model.deinit(allocator);
    model_alive = false;

    // -----------------------------------------------------------------------
    // 6. R10: `DiskPrefixCache` `F_NOCACHE` 16 KiB-aligned spill & cold reload
    // -----------------------------------------------------------------------
    var dpc_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dpc_raw = try std.fmt.bufPrint(dpc_dir_buf[0 .. dpc_dir_buf.len - 1], "{s}/aminfer_m75_dpc_{d}_{d}", .{ tmp_root, pid, stamp });
    dpc_dir_buf[dpc_raw.len] = 0;
    const dpc_dir: [:0]const u8 = dpc_dir_buf[0..dpc_raw.len :0];

    const r10_tok_cnt = @max(@as(u32, 64), cfg.disk_prefix_tokens);
    const r10_kv_bytes = try page.alignUp(@max(@as(usize, page.APPLE_PAGE_SIZE), cfg.disk_prefix_kv_bytes));
    const r10_tokens = try allocator.alloc(u32, r10_tok_cnt);
    defer allocator.free(r10_tokens);
    for (r10_tokens, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % 512);
    const r10_kv_src = try allocator.alloc(u8, r10_kv_bytes);
    defer allocator.free(r10_kv_src);
    for (r10_kv_src, 0..) |*b, i| b.* = @intCast((i * 31 + 17) & 0xFF);
    const r10_kv_dst = try allocator.alloc(u8, r10_kv_bytes);
    defer allocator.free(r10_kv_dst);

    const p_hash = prefix_cache.hashPrefix(r10_tokens, r10_tok_cnt);
    var art_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const art_raw = try std.fmt.bufPrint(art_path_buf[0 .. art_path_buf.len - 1], "{s}/pc_{x:0>8}_{x:0>8}_{x:0>16}.amkvc", .{
        dpc_dir,
        first_info.header_crc32,
        first_info.directory_crc32,
        p_hash,
    });
    art_path_buf[art_raw.len] = 0;
    const art_path_z: [:0]const u8 = art_path_buf[0..art_raw.len :0];
    defer {
        _ = std.c.unlink(art_path_z.ptr);
        _ = std.c.rmdir(dpc_dir.ptr);
    }
    var r10_spill_us: f64 = 0.0;
    var r10_reload_us: f64 = 0.0;
    var r10_verified = false;
    var r10_collision_rejected = false;

    {
        var disk_writer = try prefix_cache.DiskPrefixCache.init(allocator, .{
            .cache_dir = dpc_dir,
            .amf_header_crc32 = first_info.header_crc32,
            .amf_dir_crc32 = first_info.directory_crc32,
            .max_tokens_per_artifact = r10_tok_cnt,
            .max_kv_bytes_per_artifact = r10_kv_bytes,
            .max_gdn_bytes_per_artifact = 0,
            .enable_async_worker = false,
        });
        defer disk_writer.deinit(allocator);

        const sp_t0 = try vmstat.nowNs();
        try disk_writer.spillSync(.{
            .prefix_hash = p_hash,
            .parent_hash = 0,
            .tokens = r10_tokens,
            .num_kv_layers = 2,
            .kv_format = .retired_q8,
            .quant_profile_tag = 4,
            .kv_bytes_per_layer = @intCast(r10_kv_bytes / 2),
            .kv_bytes = r10_kv_src,
            .gdn_bytes = null,
        });
        const sp_t1 = try vmstat.nowNs();
        r10_spill_us = @as(f64, @floatFromInt(sp_t1 -| sp_t0)) / 1000.0;
    }

    // Cold-restart reload in a brand-new `DiskPrefixCache` instance + collision check.
    {
        var disk_reader = try prefix_cache.DiskPrefixCache.init(allocator, .{
            .cache_dir = dpc_dir,
            .amf_header_crc32 = first_info.header_crc32,
            .amf_dir_crc32 = first_info.directory_crc32,
            .max_tokens_per_artifact = r10_tok_cnt,
            .max_kv_bytes_per_artifact = r10_kv_bytes,
            .max_gdn_bytes_per_artifact = 0,
            .enable_async_worker = false,
        });
        defer disk_reader.deinit(allocator);

        const rl_t0 = try vmstat.nowNs();
        const reload_opt = try disk_reader.reload(p_hash, r10_tokens, .retired_q8, 4, r10_kv_dst, null);
        const rl_t1 = try vmstat.nowNs();
        r10_reload_us = @as(f64, @floatFromInt(rl_t1 -| rl_t0)) / 1000.0;
        if (reload_opt) |rr| {
            r10_verified = (rr.kv_bytes_loaded == r10_kv_bytes) and std.mem.eql(u8, r10_kv_src, r10_kv_dst);
        }

        // Mutate one token while passing the same `p_hash` -> must reject with `null` (`0` collision risk).
        const saved_tok = r10_tokens[0];
        r10_tokens[0] = saved_tok ^ 1;
        const bad_reload = try disk_reader.reload(p_hash, r10_tokens, .retired_q8, 4, r10_kv_dst, null);
        r10_tokens[0] = saved_tok;
        r10_collision_rejected = (bad_reload == null) and (disk_reader.stats().reloads_rejected_collision == 1);
    }
    const r10_spill_gbs = if (r10_spill_us > 0.0)
        (@as(f64, @floatFromInt(r10_kv_bytes)) / (r10_spill_us * 1000.0))
    else
        0.0;
    const r10_reload_gbs = if (r10_reload_us > 0.0)
        (@as(f64, @floatFromInt(r10_kv_bytes)) / (r10_reload_us * 1000.0))
    else
        0.0;

    // 6b. M5: Multi-MiB (256 KiB / 4 MiB / 64 MiB; 2K / 8K / 32K) & chunk-size (64 / 256 / 1024 KiB) NVMe sweep
    var m5_sweep: [9]M75R10M5Point = @splat(.{});
    var m5_count: usize = 0;
    {
        const PayloadSpec = struct {
            label: []const u8,
            prefix_tokens: u32,
            bytes: usize,
        };
        const payload_specs = [_]PayloadSpec{
            .{ .label = "2K", .prefix_tokens = 2048, .bytes = 256 * 1024 },
            .{ .label = "8K", .prefix_tokens = 8192, .bytes = 4 * 1024 * 1024 },
            .{ .label = "32K", .prefix_tokens = 32768, .bytes = 64 * 1024 * 1024 },
        };
        const chunk_sizes = [_]usize{ 64 * 1024, 256 * 1024, 1024 * 1024 };

        const max_m5_bytes_raw: usize = if (cfg.r10_m5_payload_cap_bytes > 0)
            @min(@as(usize, 64 * 1024 * 1024), cfg.r10_m5_payload_cap_bytes)
        else
            64 * 1024 * 1024;
        const max_m5_bytes = try page.alignUp(@max(@as(usize, page.APPLE_PAGE_SIZE), max_m5_bytes_raw));
        const max_m5_tokens: u32 = 32768;

        const m5_tokens = try allocator.alloc(u32, max_m5_tokens);
        defer allocator.free(m5_tokens);
        for (m5_tokens, 0..) |*t, i| t.* = @intCast((i * 19 + 11) % 32768);

        const m5_src = try allocator.alloc(u8, max_m5_bytes);
        defer allocator.free(m5_src);
        for (m5_src, 0..) |*b, i| b.* = @intCast((i * 37 + 23) & 0xFF);

        const m5_dst = try allocator.alloc(u8, max_m5_bytes);
        defer allocator.free(m5_dst);

        var m5_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const m5_dir_raw = try std.fmt.bufPrint(m5_dir_buf[0 .. m5_dir_buf.len - 1], "{s}/aminfer_m75_m5_{d}_{d}", .{ tmp_root, pid, stamp });
        m5_dir_buf[m5_dir_raw.len] = 0;
        const m5_dir: [:0]const u8 = m5_dir_buf[0..m5_dir_raw.len :0];
        defer _ = std.c.rmdir(m5_dir.ptr);

        for (payload_specs) |ps| {
            const pay_bytes = if (cfg.r10_m5_payload_cap_bytes > 0)
                try page.alignUp(@max(@as(usize, page.APPLE_PAGE_SIZE), @min(ps.bytes, cfg.r10_m5_payload_cap_bytes)))
            else
                ps.bytes;
            const tok_slice = m5_tokens[0..ps.prefix_tokens];
            const base_hash = prefix_cache.hashPrefix(tok_slice, ps.prefix_tokens);

            for (chunk_sizes) |chunk_bytes| {
                const sync_hash = base_hash ^ @as(u64, chunk_bytes);
                const preempt_hash = sync_hash ^ 0xA5A5_5A5A;

                var sync_path_buf: [std.fs.max_path_bytes]u8 = undefined;
                const sync_path_raw = try std.fmt.bufPrint(sync_path_buf[0 .. sync_path_buf.len - 1], "{s}/pc_{x:0>8}_{x:0>8}_{x:0>16}.amkvc", .{
                    m5_dir,
                    first_info.header_crc32,
                    first_info.directory_crc32,
                    sync_hash,
                });
                sync_path_buf[sync_path_raw.len] = 0;
                const sync_path_z: [:0]const u8 = sync_path_buf[0..sync_path_raw.len :0];
                defer _ = std.c.unlink(sync_path_z.ptr);

                var preempt_path_buf: [std.fs.max_path_bytes]u8 = undefined;
                const preempt_path_raw = try std.fmt.bufPrint(preempt_path_buf[0 .. preempt_path_buf.len - 1], "{s}/pc_{x:0>8}_{x:0>8}_{x:0>16}.amkvc", .{
                    m5_dir,
                    first_info.header_crc32,
                    first_info.directory_crc32,
                    preempt_hash,
                });
                preempt_path_buf[preempt_path_raw.len] = 0;
                const preempt_path_z: [:0]const u8 = preempt_path_buf[0..preempt_path_raw.len :0];
                defer _ = std.c.unlink(preempt_path_z.ptr);

                var sp_us: f64 = 0.0;
                {
                    var m5_writer = try prefix_cache.DiskPrefixCache.init(allocator, .{
                        .cache_dir = m5_dir,
                        .amf_header_crc32 = first_info.header_crc32,
                        .amf_dir_crc32 = first_info.directory_crc32,
                        .max_tokens_per_artifact = ps.prefix_tokens,
                        .max_kv_bytes_per_artifact = pay_bytes,
                        .max_gdn_bytes_per_artifact = 0,
                        .max_pending_spills = 1,
                        .write_chunk_bytes = chunk_bytes,
                        .enable_async_worker = false,
                        .durability = .best_effort,
                    });
                    defer m5_writer.deinit(allocator);

                    const t0 = try vmstat.nowNs();
                    try m5_writer.spillSync(.{
                        .prefix_hash = sync_hash,
                        .tokens = tok_slice,
                        .num_kv_layers = 2,
                        .kv_format = .retired_q8,
                        .quant_profile_tag = 4,
                        .kv_bytes_per_layer = @intCast(pay_bytes / 2),
                        .kv_bytes = m5_src[0..pay_bytes],
                    });
                    const t1 = try vmstat.nowNs();
                    sp_us = @as(f64, @floatFromInt(t1 -| t0)) / 1000.0;
                }

                var rl_us: f64 = 0.0;
                var verified = false;
                {
                    var m5_reader = try prefix_cache.DiskPrefixCache.init(allocator, .{
                        .cache_dir = m5_dir,
                        .amf_header_crc32 = first_info.header_crc32,
                        .amf_dir_crc32 = first_info.directory_crc32,
                        .max_tokens_per_artifact = ps.prefix_tokens,
                        .max_kv_bytes_per_artifact = pay_bytes,
                        .max_gdn_bytes_per_artifact = 0,
                        .max_pending_spills = 1,
                        .enable_async_worker = false,
                    });
                    defer m5_reader.deinit(allocator);

                    @memset(m5_dst[0..pay_bytes], 0);
                    const t0 = try vmstat.nowNs();
                    const hit_opt = try m5_reader.reload(sync_hash, tok_slice, .retired_q8, 4, m5_dst[0..pay_bytes], null);
                    const t1 = try vmstat.nowNs();
                    rl_us = @as(f64, @floatFromInt(t1 -| t0)) / 1000.0;
                    if (hit_opt) |hit| {
                        verified = (hit.kv_bytes_loaded == pay_bytes) and
                            std.mem.eql(u8, m5_src[0..pay_bytes], m5_dst[0..pay_bytes]);
                    }
                }

                // Cold-read preemption yield probe with simulated atomic toggle.
                var cold_yields: u64 = 0;
                var preempt_us: f64 = 0.0;
                {
                    var sim_cold_read: std.atomic.Value(u32) = .init(0);
                    var m5_preempt = try prefix_cache.DiskPrefixCache.init(allocator, .{
                        .cache_dir = m5_dir,
                        .amf_header_crc32 = first_info.header_crc32,
                        .amf_dir_crc32 = first_info.directory_crc32,
                        .max_tokens_per_artifact = ps.prefix_tokens,
                        .max_kv_bytes_per_artifact = pay_bytes,
                        .max_gdn_bytes_per_artifact = 0,
                        .max_pending_spills = 1,
                        .write_chunk_bytes = chunk_bytes,
                        .enable_async_worker = true,
                        .durability = .best_effort,
                        .external_cold_read_inflight = &sim_cold_read,
                    });
                    defer m5_preempt.deinit(allocator);

                    const accepted = try m5_preempt.spillAsync(.{
                        .prefix_hash = preempt_hash,
                        .tokens = tok_slice,
                        .num_kv_layers = 2,
                        .kv_format = .retired_q8,
                        .quant_profile_tag = 4,
                        .kv_bytes_per_layer = @intCast(pay_bytes / 2),
                        .kv_bytes = m5_src[0..pay_bytes],
                    });
                    if (accepted) {
                        var poll_ts: std.c.timespec = .{ .sec = 0, .nsec = 10_000 }; // 10 us
                        const start_wait = try vmstat.nowNs();
                        while (m5_preempt.stats().bytes_written == 0 and m5_preempt.stats().spills_completed == 0) {
                            if ((try vmstat.nowNs()) -| start_wait > 10_000_000) break;
                            _ = std.c.nanosleep(&poll_ts, null);
                        }
                        if (m5_preempt.stats().spills_completed == 0) {
                            const y_before = m5_preempt.stats().io_yields_for_cold_reads;
                            sim_cold_read.store(1, .release);
                            const t_req = try vmstat.nowNs();
                            while (m5_preempt.stats().io_yields_for_cold_reads == y_before and
                                m5_preempt.stats().spills_completed == 0)
                            {
                                if ((try vmstat.nowNs()) -| t_req > 50_000_000) break;
                                _ = std.c.nanosleep(&poll_ts, null);
                            }
                            const t_yield = try vmstat.nowNs();
                            preempt_us = @as(f64, @floatFromInt(t_yield -| t_req)) / 1000.0;
                            var hold_ts: std.c.timespec = .{ .sec = 0, .nsec = 500_000 };
                            _ = std.c.nanosleep(&hold_ts, null);
                            sim_cold_read.store(0, .release);
                        }
                        m5_preempt.flush();
                        cold_yields = m5_preempt.stats().io_yields_for_cold_reads;
                        if (cold_yields == 0) {
                            // Small payload completed before mid-flight toggle: probe initial-chunk yield.
                            sim_cold_read.store(1, .release);
                            const y_accepted = try m5_preempt.spillAsync(.{
                                .prefix_hash = preempt_hash,
                                .tokens = tok_slice,
                                .num_kv_layers = 2,
                                .kv_format = .retired_q8,
                                .quant_profile_tag = 4,
                                .kv_bytes_per_layer = @intCast(pay_bytes / 2),
                                .kv_bytes = m5_src[0..pay_bytes],
                            });
                            if (y_accepted) {
                                const t_req = try vmstat.nowNs();
                                while (m5_preempt.stats().io_yields_for_cold_reads == 0) {
                                    if ((try vmstat.nowNs()) -| t_req > 50_000_000) break;
                                    _ = std.c.nanosleep(&poll_ts, null);
                                }
                                const t_yield = try vmstat.nowNs();
                                preempt_us = @as(f64, @floatFromInt(t_yield -| t_req)) / 1000.0;
                            }
                            sim_cold_read.store(0, .release);
                            m5_preempt.flush();
                            cold_yields = m5_preempt.stats().io_yields_for_cold_reads;
                        }
                    }
                }

                const sp_mbs = if (sp_us > 0.0) (@as(f64, @floatFromInt(pay_bytes)) / sp_us) else 0.0;
                const rl_mbs = if (rl_us > 0.0) (@as(f64, @floatFromInt(pay_bytes)) / rl_us) else 0.0;
                m5_sweep[m5_count] = .{
                    .prefix_label = ps.label,
                    .prefix_tokens = ps.prefix_tokens,
                    .payload_bytes = pay_bytes,
                    .write_chunk_bytes = chunk_bytes,
                    .spill_us = sp_us,
                    .spill_mbs = sp_mbs,
                    .reload_us = rl_us,
                    .reload_mbs = rl_mbs,
                    .io_yields_for_cold_reads = cold_yields,
                    .preempt_latency_us = preempt_us,
                    .verified = verified,
                };
                m5_count += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 6c. M9.25: `SerialDiskCache` v2 SARIA deferred spill & cold reload (R10/R11, ADR-0035)
    // -----------------------------------------------------------------------
    var m925_serial_spill_us: f64 = 0.0;
    var m925_serial_reload_us: f64 = 0.0;
    var m925_saria_deferred_ok = false;
    var m925_media_isolated = false;
    var m925_parity_ok = false;
    var m925_malloc_delta: i64 = 0;
    {
        var m925_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const m925_dir_raw = try std.fmt.bufPrint(m925_dir_buf[0 .. m925_dir_buf.len - 1], "{s}/aminfer_m75_m925_{d}_{d}", .{ tmp_root, pid, stamp });
        m925_dir_buf[m925_dir_raw.len] = 0;
        const m925_dir: [:0]const u8 = m925_dir_buf[0..m925_dir_raw.len :0];
        defer removeDirRecursiveBestEffort(allocator, m925_dir);

        var tokens_520: [520]u32 = undefined;
        for (&tokens_520, 0..) |*t, i| t.* = @intCast(i + 1);

        const m925_cfg = serial_disk_cache.Config{
            .cache_dir = m925_dir,
            .amf_header_crc32 = first_info.header_crc32,
            .amf_dir_crc32 = first_info.directory_crc32,
            .namespace_seed = 0x4D39_3235_0000_0001,
            .kv_format = .fp16_tile,
            .max_kv_bytes = 64 * 1024,
            .max_target_state_bytes = 4 * 1024,
            .max_spec_state_bytes = 1024,
            .max_envelope_bytes = 32 * 1024,
            .max_deferred_boundaries = 2,
            .write_chunk_bytes = 64 * 1024,
            .enable_async_worker = false,
            .saria = .{ .enabled = true, .min_hit_count = 1, .min_prefix_tokens = 512 },
        };

        {
            var writer_target: M925SyntheticTarget = .{ .seed = 0x4D39_3235_5447_5431 };
            var writer_spec: M925SyntheticSpec = .{ .seed = 0x4D39_3235_5350_4331 };
            var cache_writer = try serial_disk_cache.SerialDiskCache.init(allocator, m925_cfg, .{
                .ctx = &writer_target,
                .encode = M925SyntheticTarget.encode,
                .restore = M925SyntheticTarget.restore,
            }, .{
                .ctx = &writer_spec,
                .encode = M925SyntheticSpec.encode,
                .validate = M925SyntheticSpec.validate,
                .apply = M925SyntheticSpec.apply,
            });
            defer cache_writer.deinit();

            // Turn 1 (single-shot): SARIA defers the boundary in RAM (zero SSD writes).
            const turn1_spilled = try cache_writer.spillBoundary(&tokens_520, 512, tokens_520[512], 512, 0, 0, 0, false);
            const after_turn1 = cache_writer.stats();
            const turn1_deferred = !turn1_spilled and after_turn1.spills_completed == 0 and after_turn1.spills_rejected_low_hits >= 1;

            // Turn 2 (RAM reuse confirmation): promote the deferred boundary to an SSD spill.
            const spill_t0 = try vmstat.nowNs();
            cache_writer.noteRamReuse(tokens_520[0..512], 0, 0);
            cache_writer.flush();
            const spill_t1 = try vmstat.nowNs();
            m925_serial_spill_us = @as(f64, @floatFromInt(spill_t1 -| spill_t0)) / 1000.0;
            const after_turn2 = cache_writer.stats();
            m925_saria_deferred_ok = turn1_deferred and after_turn2.spills_completed == 1;
        }

        // Cold restart in a brand-new instance: exact target + spec payload parity.
        {
            var cold_target: M925SyntheticTarget = .{ .seed = 0x4D39_3235_5447_5431 };
            var cold_spec: M925SyntheticSpec = .{ .seed = 0x4D39_3235_5350_4331 };
            var cold_cache = try serial_disk_cache.SerialDiskCache.init(allocator, m925_cfg, .{
                .ctx = &cold_target,
                .encode = M925SyntheticTarget.encode,
                .restore = M925SyntheticTarget.restore,
            }, .{
                .ctx = &cold_spec,
                .encode = M925SyntheticSpec.encode,
                .validate = M925SyntheticSpec.validate,
                .apply = M925SyntheticSpec.apply,
            });
            defer cold_cache.deinit();

            // Warm up lazy one-time init outside the measured malloc window.
            _ = try cold_cache.restorePrefix(&tokens_520, 0, 0);

            const heap_before = try vmstat.Snapshot.capture();
            const reload_t0 = try vmstat.nowNs();
            const res = try cold_cache.restorePrefix(&tokens_520, 0, 0);
            const reload_t1 = try vmstat.nowNs();
            const heap_after = try vmstat.Snapshot.capture();
            m925_serial_reload_us = @as(f64, @floatFromInt(reload_t1 -| reload_t0)) / 1000.0;
            m925_malloc_delta = vmstat.heapDelta(heap_before, heap_after).blocks_in_use;
            m925_parity_ok = res.restored_tokens == 512 and res.reloads_hit == 1 and
                cold_target.restore_ok and cold_spec.validate_ok and cold_spec.apply_ok and
                cold_target.last_boundary == 512 and cold_target.last_mrope_next_pos == 512;

            // Multimodal `media_digest` collision isolation on the same tokens.
            const mm_res = try cold_cache.restorePrefix(&tokens_520, 0xCAFE_BABE_0000_0001, 0);
            m925_media_isolated = mm_res.restored_tokens == 0 and mm_res.reloads_hit == 0;
        }
    }

    // -----------------------------------------------------------------------
    // 7. C17: C-ABI `libaminfer` create/destroy loop (`0` leaked wired pages)
    // -----------------------------------------------------------------------
    const sdk_cycles = @max(@as(u32, 1), cfg.sdk_create_destroy_iters);
    var dylib_loaded = false;
    var vm_c17_b = try vmstat.Snapshot.capture();
    var vm_c17_a = vm_c17_b;
    var c17_proc_wired_b: u64 = 0;
    var c17_proc_wired_a: u64 = 0;
    var c17_t0 = try vmstat.nowNs();
    var c17_t1 = c17_t0;

    const dylib_handle = std.c.dlopen("zig-out/lib/libaminfer.dylib", .{ .LAZY = true, .LOCAL = true });
    if (dylib_handle) |h_dl| {
        defer _ = std.c.dlclose(h_dl);
        const CEngineOptions = extern struct {
            struct_size: u32,
            abi_version: u32,
            amf_path: ?[*:0]const u8,
            config_json_path: ?[*:0]const u8,
            tokenizer_json_path: ?[*:0]const u8,
            wired_budget_bytes: u64,
            headroom_bytes: u64,
            live_safety_margin_bytes: u64,
            live_reclaimable_override_bytes: u64,
            has_live_reclaimable_override: u32,
            strict_live_ram: u32,
            max_seq_len: u32,
            verify_crcs: u32,
            startup_canary: u32,
            reserved: u32,
            cold_media_path: ?[*:0]const u8,
        };
        comptime {
            // `src/sdk/c_api.zig` lives in `sdk_mod` (which imports `aminfer` and `aminfer_sdk_c`),
            // so `runner.zig` mirrors `EngineOptions` / `ami_sdk_engine_options` and locks its layout.
            if (@sizeOf(CEngineOptions) != 96) {
                @compileError("CEngineOptions must match 96-byte sdk/c_api.zig EngineOptions C ABI");
            }
            if (@offsetOf(CEngineOptions, "cold_media_path") != 88) {
                @compileError("CEngineOptions.cold_media_path offset must match EngineOptions (88)");
            }
        }
        const InitOptsFn = *const fn (*CEngineOptions) callconv(.c) void;
        const CreateFn = *const fn (*const CEngineOptions, *?*anyopaque) callconv(.c) i32;
        const DestroyFn = *const fn (?*anyopaque) callconv(.c) void;

        const init_sym = std.c.dlsym(h_dl, "ami_sdk_engine_options_init");
        const create_sym = std.c.dlsym(h_dl, "ami_sdk_engine_create");
        const destroy_sym = std.c.dlsym(h_dl, "ami_sdk_engine_destroy");
        if (init_sym != null and create_sym != null and destroy_sym != null) {
            dylib_loaded = true;
            const initOpts: InitOptsFn = @ptrCast(@alignCast(init_sym.?));
            const createEng: CreateFn = @ptrCast(@alignCast(create_sym.?));
            const destroyEng: DestroyFn = @ptrCast(@alignCast(destroy_sym.?));

            // Guard pad prevents silent stack OOB if `libaminfer.dylib` ever grows `EngineOptions`.
            const CEngineOptionsSlot = extern struct {
                opts: CEngineOptions,
                abi_guard_pad: [160]u8,
            };
            var eopts_slot: CEngineOptionsSlot = std.mem.zeroes(CEngineOptionsSlot);
            const eopts = &eopts_slot.opts;
            initOpts(eopts);
            if (eopts.struct_size != @sizeOf(CEngineOptions)) return error.SdkEngineAbiMismatch;
            for (eopts_slot.abi_guard_pad) |b| {
                if (b != 0) return error.SdkEngineAbiMismatch;
            }
            eopts.amf_path = sf_path.ptr;
            eopts.config_json_path = null;
            eopts.tokenizer_json_path = null;
            eopts.cold_media_path = null;
            eopts.max_seq_len = 128;
            eopts.startup_canary = 0;

            // Warm up 1 create/destroy cycle so one-time IOGPU/Metal driver
            // singleton pages are settled before measuring per-cycle wired delta.
            {
                var warm_ptr: ?*anyopaque = null;
                const wrc = createEng(eopts, &warm_ptr);
                if (wrc != 0 or warm_ptr == null) return error.SdkEngineCreateFailed;
                destroyEng(warm_ptr);
            }
            vm_c17_b = try vmstat.Snapshot.capture();
            c17_t0 = try vmstat.nowNs();
            for (0..sdk_cycles) |_| {
                var eng_ptr: ?*anyopaque = null;
                const rc = createEng(eopts, &eng_ptr);
                if (rc != 0 or eng_ptr == null) return error.SdkEngineCreateFailed;
                destroyEng(eng_ptr);
            }
            c17_t1 = try vmstat.nowNs();
            vm_c17_a = try vmstat.Snapshot.capture();
        }
    }
    if (!dylib_loaded) {
        {
            var warm_m = try qwen3.Qwen3Model.loadFromFileAutoConfig(allocator, sf_path, null, .{
                .max_seq_len = 128,
                .max_tree_nodes = 1,
                .startup_canary = false,
            });
            warm_m.deinit(allocator);
        }
        c17_proc_wired_b = page.currentProcessWiredBytes();
        c17_t0 = try vmstat.nowNs();
        for (0..sdk_cycles) |_| {
            var tmp_m = try qwen3.Qwen3Model.loadFromFileAutoConfig(allocator, sf_path, null, .{
                .max_seq_len = 128,
                .max_tree_nodes = 1,
                .startup_canary = false,
            });
            _ = try tmp_m.prefillPrompt(&prompt_ids, true);
            tmp_m.deinit(allocator);
        }
        c17_t1 = try vmstat.nowNs();
        c17_proc_wired_a = page.currentProcessWiredBytes();
    }
    const c17_cycle_ms = (@as(f64, @floatFromInt(c17_t1 -| c17_t0)) / @as(f64, @floatFromInt(sdk_cycles))) / 1_000_000.0;
    const c17_leaked_pages: i64 = if (dylib_loaded) blk: {
        const proc_wired_delta_pages = vmstat.processWiredPageDelta(vm_c17_b, vm_c17_a);
        // Preserve 64-page (1 MiB) Metal/ObjC driver singleton jitter margin across dylib cycles.
        break :blk if (proc_wired_delta_pages > 64) @intCast(proc_wired_delta_pages) else 0;
    } else blk: {
        const proc_leaked_bytes = c17_proc_wired_a -| c17_proc_wired_b;
        break :blk if (proc_leaked_bytes > 0)
            @intCast((proc_leaked_bytes + page.APPLE_PAGE_SIZE - 1) / page.APPLE_PAGE_SIZE)
        else
            0;
    };

    // Optional real checkpoint checks (`<models_dir>/amf/qwen3-0.6b-bf16.amf` & `qwen3-14b-4bit.amf`)
    var q06b: M75CheckpointCheck = .{ .present = false, .executed = false, .status = "skipped_in_unit_test" };
    var q14b: M75CheckpointCheck = .{ .present = false, .executed = false, .status = "skipped_in_unit_test" };
    if (!cfg.skip_real_checkpoints) {
        var amf06_buf: [std.fs.max_path_bytes]u8 = undefined;
        var cfg06_buf: [std.fs.max_path_bytes]u8 = undefined;
        var amf14_buf: [std.fs.max_path_bytes]u8 = undefined;
        var cfg14_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (try paths.resolveModelFileZ(cfg.models_dir, &amf06_buf, "amf/qwen3-0.6b-bf16.amf")) |amf06| {
            const cfg06 = (try paths.resolveModelFileZ(cfg.models_dir, &cfg06_buf, "Qwen3-0.6B/config.json")).?;
            const amf14 = (try paths.resolveModelFileZ(cfg.models_dir, &amf14_buf, "amf/qwen3-14b-4bit.amf")).?;
            const cfg14 = (try paths.resolveModelFileZ(cfg.models_dir, &cfg14_buf, "Qwen3-14B-4bit/config.json")).?;
            // Release synthetic `model` and `ref_model` arenas before loading multi-GB real checkpoints!
            q06b = runOptionalRealCheckpointM75(allocator, amf06, cfg06);
            q14b = runOptionalRealCheckpointM75(allocator, amf14, cfg14);
        } else {
            q06b = .{ .present = false, .executed = false, .status = "absent" };
            q14b = .{ .present = false, .executed = false, .status = "absent" };
        }
    }

    const vm_after = try vmstat.Snapshot.capture();
    const m75_swap_policy: vmstat.SwapPolicy = if (q06b.executed or q14b.executed) .host_strict else cfg.swap_policy;
    try vmstat.checkSwap(vm_before, vm_after, m75_swap_policy);

    return .{
        .chip_profile = profile,
        .gpu_name_buf = gpu_name_buf,
        .gpu_name_len = gpu_len,
        .w18_inspect_us = w18_inspect_us,
        .w18_inspect_wired_bytes_delta = w18_wired_delta,
        .w18_auto_config_load_ms = w18_auto_load_ms,
        .w18_auto_config_parity = w18_parity,
        .w18_file_bytes = first_info.file_bytes,
        .w18_wired_weight_bytes = first_info.wired_weight_bytes,
        .w18_meta_blob_bytes = first_info.metadata_blob_bytes,
        .w19_pool_capacity_bytes = 512 * 1024,
        .w19_adapter_wired_bytes = w19_adapter_wired,
        .w19_rank = r,
        .w19_base_decode_us = w19_base_us,
        .w19_zero_adapter_decode_us = w19_zero_us,
        .w19_active_lora_decode_us = w19_active_us,
        .w19_delta_overhead_us = @max(0.0, w19_active_us - w19_base_us),
        .w19_zero_adapter_exact_match = zero_bypass_match,
        .w19_unload_restores_exact = unload_match,
        .w19_heap_delta = w19_heap_delta,
        .c22_vocab_size = @intCast(g_vocab),
        .c22_compile_us = c22_compile_us,
        .c22_mask_eval_us = c22_mask_eval_us,
        .c22_schema_valid_match = c22_valid,
        .c22_heap_delta = c22_heap_delta,
        .c22_scale_points = c22_scale_points,
        .c22_scale_count = c22_scale_count,
        .c19_sample_us = c19_sample_us,
        .c19_p_cores = last_host.cpu.p_core_count,
        .c19_e_cores = last_host.cpu.e_core_count,
        .c19_wired_limit_mib = last_host.mem.wired_budget_bytes >> 20,
        .c19_live_reclaimable_mib = last_host.mem.reclaimable_zero_swap_bytes >> 20,
        .c19_json_bytes = last_json_len,
        .c19_heap_delta = c19_heap_delta,
        .c21_embed_dim = embed_dim,
        .c21_embed_us = c21_embed_us,
        .c21_embed_l2_norm = c21_l2_norm,
        .c21_rerank_docs = 4,
        .c21_rerank_us = c21_rerank_us,
        .c21_rerank_sorted_ok = c21_sorted_ok,
        .c21_heap_delta = c21_heap_delta,
        .r10_artifact_bytes = r10_kv_bytes,
        .r10_spill_us = r10_spill_us,
        .r10_spill_gbs = r10_spill_gbs,
        .r10_reload_us = r10_reload_us,
        .r10_reload_gbs = r10_reload_gbs,
        .r10_token_verified = r10_verified,
        .r10_collision_rejected = r10_collision_rejected,
        .r10_m5_sweep = m5_sweep,
        .r10_m5_count = m5_count,
        .m925_serial_spill_us = m925_serial_spill_us,
        .m925_serial_reload_us = m925_serial_reload_us,
        .m925_saria_deferred_ok = m925_saria_deferred_ok,
        .m925_media_isolated = m925_media_isolated,
        .m925_parity_ok = m925_parity_ok,
        .m925_malloc_delta = m925_malloc_delta,
        .c17_dylib_loaded = dylib_loaded,
        .c17_cycles = sdk_cycles,
        .c17_cycle_ms = c17_cycle_ms,
        .c17_leaked_wired_pages = c17_leaked_pages,
        .qwen3_06b = q06b,
        .qwen3_14b = q14b,
        .vm_before = vm_before,
        .vm_after = vm_after,
    };
}

pub fn runM75(allocator: std.mem.Allocator) !M75Report {
    return runM75WithConfig(allocator, .{});
}

test "runM75WithConfig verifies W18 single-file AMF, W19 multi-LoRA, C22 grammar bitmask, C19 monitor JSON, C21 embed/rerank, R10 DiskPrefixCache, and C17 lifecycle" {
    const gpa = std.testing.allocator;
    const report = try runM75WithConfig(gpa, .{
        .inspect_iters = 4,
        .lora_decode_steps = 4,
        .lora_rank = 8,
        .grammar_vocab_size = 512,
        .grammar_eval_iters = 8,
        .c22_scale_vocab_qwen3 = 2048,
        .c22_scale_vocab_qwen4 = 4096,
        .c22_scale_iters = 4,
        .telemetry_iters = 2,
        .embed_iters = 4,
        .rerank_iters = 2,
        .disk_prefix_tokens = 128,
        .disk_prefix_kv_bytes = 64 * 1024,
        .r10_m5_payload_cap_bytes = 2 * 1024 * 1024,
        .sdk_create_destroy_iters = 2,
        .skip_real_checkpoints = true,
    });

    try std.testing.expectEqual(@as(i64, 0), report.w18_inspect_wired_bytes_delta);
    try std.testing.expect(report.w18_auto_config_parity);
    try std.testing.expect(report.w19_zero_adapter_exact_match);
    try std.testing.expect(report.w19_unload_restores_exact);
    try std.testing.expect(report.c22_schema_valid_match);
    try std.testing.expect(report.c22_heap_delta.blocks_in_use <= 0);
    try std.testing.expectEqual(@as(usize, 2), report.c22_scale_count);
    for (report.c22_scale_points[0..report.c22_scale_count]) |sp| {
        try std.testing.expect(sp.parity_ok);
        try std.testing.expect(sp.heap_delta.blocks_in_use <= 0);
        try std.testing.expect(sp.precomp_mask_kib <= 2048);
    }
    try std.testing.expect(report.c19_json_bytes > 64);
    try std.testing.expect(report.c19_heap_delta.blocks_in_use <= 0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), report.c21_embed_l2_norm, 1e-3);
    try std.testing.expect(report.c21_rerank_sorted_ok);
    try std.testing.expect(report.r10_token_verified);
    try std.testing.expect(report.r10_collision_rejected);
    try std.testing.expectEqual(@as(usize, 9), report.r10_m5_count);
    for (report.r10_m5_sweep[0..report.r10_m5_count]) |pt| {
        try std.testing.expect(pt.verified);
        try std.testing.expect(pt.io_yields_for_cold_reads >= 1);
    }
    try std.testing.expect(report.m925_saria_deferred_ok);
    try std.testing.expect(report.m925_media_isolated);
    try std.testing.expect(report.m925_parity_ok);
    try std.testing.expectEqual(@as(i64, 0), report.c17_leaked_wired_pages);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "bench.m75.w18.single_file_amf") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "bench.m75.c22.xgrammar_scale") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "bench.m75.r10.disk_prefix_cache") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "bench.m75.r10.m5_sweep") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "bench.m75.r10.m5_summary") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "bench.m75.m925.serial_disk_cache") != null);
}

// ===========================================================================
// Milestone M7.8 Benchmark Suite (`G18`–`G22`, `C23`–`C24`, `W20`, ADR-0023)
// ===========================================================================

pub const M78Config = struct {
    warmup_iters: u32 = 3,
    measure_iters: u32 = 8,
    c23_iters: u32 = 2000,
    c24_iters: u32 = 16,
    g21_vocab_size: u32 = 248_077,
    g21_iters: u32 = 16,
    bus_bandwidth_gbs_override: ?f64 = null,
    skip_real_checkpoints: bool = false,
    models_dir: ?[]const u8 = null,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M78CheckpointAB = struct {
    present: bool = false,
    executed: bool = false,
    status: []const u8 = "absent",
    wired_mib: u64 = 0,
    prefill_unfused_ms: f64 = 0.0,
    prefill_fused_ms: f64 = 0.0,
    decode_unfused_ms: f64 = 0.0,
    decode_fused_ms: f64 = 0.0,
    decode_unfused_tok_s: f64 = 0.0,
    decode_fused_tok_s: f64 = 0.0,
    token_parity: bool = false,
};

pub const G19SweepPoint = struct {
    q_len: u32,
    kv_len: u32,
    default_backend: attention.PrefillAttnBackend,
    vector_us: f64,
    mma_us: f64,
    max_abs_diff: f32,
};

pub const M78Report = struct {
    chip_profile: chip_profile_mod.ChipProfile,
    gpu_name_buf: [128]u8,
    gpu_name_len: usize,

    // G18: kernel/barrier fusion + G16/G18 canary + M4 non-regression
    g18_canary_warm_us: f64,
    g18_canary_ok: bool,
    g18_canary_passed: bool,
    g18_mixed_gsq_guard_ok: bool,
    g18_synth_prefill64_unfused_ms: f64,
    g18_synth_prefill64_fused_ms: f64,
    g18_synth_decode_unfused_us: f64,
    g18_synth_decode_fused_us: f64,
    g18_synth_parity_ok: bool,
    qwen3_06b: M78CheckpointAB,
    qwen3_14b: M78CheckpointAB,
    qwen3_30b: M78CheckpointAB,

    // G19: MMA FlashAttention-2 vs scalar/vector prefill across Q_len = 1,16,32,64,512
    g19_sweep: [5]G19SweepPoint,
    g19_guard_ok: bool,
    g19_parity_ok: bool,

    // G20: indirect vs direct MoE dispatch
    g20_guard_ok: bool,
    g20_m1_direct_us: f64,
    g20_m1_indirect_us: f64,
    g20_m16_direct_us: f64,
    g20_m16_indirect_us: f64,
    g20_parity_ok: bool,

    // G21 + C22: 248K GPU sampler + unconstrained greedy bypass + C22 speculative acceptance
    g21_vocab_size: u32,
    g21_greedy_us: f64,
    g21_constrained_us: f64,
    g21_sync_roundtrip_us: f64,
    g21_spec_unconstrained_accept: f64,
    g21_spec_constrained_accept: f64,
    g21_spec_all_valid: bool,

    // C23: NEON vs scalar JSON string/whitespace + BPE pre-token scan
    c23_json_scalar_gbs: f64,
    c23_json_neon_gbs: f64,
    c23_bpe_scalar_gbs: f64,
    c23_bpe_neon_gbs: f64,
    c23_parity_ok: bool,

    // C24: SME2 LUTI2 / LUT4 throughput + hoisted multi-LoRA <= 4 MiB L2 & C13 bus gate
    c24_has_sme2: bool,
    c24_luti2_m1_us: f64,
    c24_luti2_m16_us: f64,
    c24_scalar_m16_us: f64,
    c24_luti2_m16_gops: f64,
    c24_hoisted_lora_us: f64,
    c24_l2_cap_bytes: usize,
    c24_bus_gate_ok: bool,

    // G22 + W20: synthetic multi-layer ViT + PatchMerger + AnyRes + 0B aliased decode scratch + 0-overhead text path
    g22_text_fastpath_ok: bool,
    g22_aliased_saved_bytes: usize,
    g22_owned_wired_bytes: usize,
    g22_vit_layers: u32,
    g22_vit_tokens: u32,
    g22_vit_encode_ms: f64,
    g22_vit_zero_copy: bool,
    g22_nax_hw_status: []const u8,

    vm_before: vmstat.Snapshot,
    vm_after: vmstat.Snapshot,

    pub fn gpuName(self: *const M78Report) []const u8 {
        return self.gpu_name_buf[0..self.gpu_name_len];
    }

    pub fn write(self: *const M78Report, out: *std.Io.Writer) !void {
        try out.print(
            \\bench.m78.device                 {s} ({s} {s}, bus={d:.1} GB/s, has_nax={s})
            \\bench.m78.g18.canary             warm_us={d:.2} (<350us) passed={s} mixed_gsq_guard={s}
            \\bench.m78.g18.synth_dense_ab     prefill64_unfused_ms={d:.3} prefill64_fused_ms={d:.3} decode_unfused_us={d:.2} decode_fused_us={d:.2} parity={s}
            \\
        , .{
            self.gpuName(),
            self.chip_profile.generation.label(),
            self.chip_profile.tier.label(),
            self.chip_profile.spec_bus_gbs,
            if (self.chip_profile.has_nax) "yes" else "no",
            self.g18_canary_warm_us,
            if (self.g18_canary_passed) "yes" else "no",
            if (self.g18_mixed_gsq_guard_ok) "yes" else "no",
            self.g18_synth_prefill64_unfused_ms,
            self.g18_synth_prefill64_fused_ms,
            self.g18_synth_decode_unfused_us,
            self.g18_synth_decode_fused_us,
            if (self.g18_synth_parity_ok) "yes" else "no",
        });

        for ([_]struct { label: []const u8, ab: M78CheckpointAB }{
            .{ .label = "bench.m78.g18.real.qwen3_06b", .ab = self.qwen3_06b },
            .{ .label = "bench.m78.g18.real.qwen3_14b", .ab = self.qwen3_14b },
            .{ .label = "bench.m78.g18.real.qwen3_30b", .ab = self.qwen3_30b },
        }) |row| {
            try out.print(
                "{s: <32} status={s} wired_MiB={d} prefill_unfused_ms={d:.3} prefill_fused_ms={d:.3} decode_unfused_tok_s={d:.2} decode_fused_tok_s={d:.2} parity={s}\n",
                .{
                    row.label,
                    row.ab.status,
                    row.ab.wired_mib,
                    row.ab.prefill_unfused_ms,
                    row.ab.prefill_fused_ms,
                    row.ab.decode_unfused_tok_s,
                    row.ab.decode_fused_tok_s,
                    if (row.ab.token_parity) "yes" else "no",
                },
            );
        }

        for (self.g19_sweep) |pt| {
            const sp = if (pt.mma_us > 0.0) pt.vector_us / pt.mma_us else 0.0;
            try out.print(
                "bench.m78.g19.q{d}_kv{d}         route={s} vector_us={d:.2} mma_us={d:.2} speedup={d:.2}x max_diff={d:.5}\n",
                .{ pt.q_len, pt.kv_len, @tagName(pt.default_backend), pt.vector_us, pt.mma_us, sp, pt.max_abs_diff },
            );
        }

        const jsp = if (self.c23_json_scalar_gbs > 0.0) self.c23_json_neon_gbs / self.c23_json_scalar_gbs else 0.0;
        const bsp = if (self.c23_bpe_scalar_gbs > 0.0) self.c23_bpe_neon_gbs / self.c23_bpe_scalar_gbs else 0.0;
        const c24_sp = if (self.c24_luti2_m16_us > 0.0) self.c24_scalar_m16_us / self.c24_luti2_m16_us else 0.0;
        try out.print(
            \\bench.m78.g19.summary            guard_ok={s} parity_ok={s} nax_hw={s}
            \\bench.m78.g20.indirect_moe       guard_ok={s} m1_direct_us={d:.2} m1_indirect_us={d:.2} m16_direct_us={d:.2} m16_indirect_us={d:.2} parity={s}
            \\bench.m78.g21.sampler_248k       vocab={d} greedy_us={d:.2} constrained_radix_us={d:.2} sync_roundtrip_us={d:.2}
            \\bench.m78.g21.c22_spec_accept    unconstrained_accept={d:.2} constrained_accept={d:.2} all_nodes_valid={s}
            \\
        , .{
            if (self.g19_guard_ok) "yes" else "no",
            if (self.g19_parity_ok) "yes" else "no",
            self.g22_nax_hw_status,
            if (self.g20_guard_ok) "yes" else "no",
            self.g20_m1_direct_us,
            self.g20_m1_indirect_us,
            self.g20_m16_direct_us,
            self.g20_m16_indirect_us,
            if (self.g20_parity_ok) "yes" else "no",
            self.g21_vocab_size,
            self.g21_greedy_us,
            self.g21_constrained_us,
            self.g21_sync_roundtrip_us,
            self.g21_spec_unconstrained_accept,
            self.g21_spec_constrained_accept,
            if (self.g21_spec_all_valid) "yes" else "no",
        });
        try out.print(
            \\bench.m78.c23.neon_simd          json_scalar_GBs={d:.2} json_neon_GBs={d:.2} json_speedup={d:.2}x bpe_scalar_GBs={d:.2} bpe_neon_GBs={d:.2} bpe_speedup={d:.2}x parity={s}
            \\bench.m78.c24.sme2_luti2         sme2={s} luti2_m1_us={d:.2} luti2_m16_us={d:.2} scalar_m16_us={d:.2} speedup={d:.2}x m16_GOPS={d:.2} hoisted_lora_us={d:.2} l2_cap_KiB={d} bus_gate_ok={s}
            \\bench.m78.g22.vit_tower          text_fastpath_ok={s} layers={d} vis_tokens={d} aliased_saved_KiB={d} owned_wired_B={d} vit_encode_ms={d:.3} zero_copy={s}
            \\bench.m78.swapouts_delta         {d}
            \\
        , .{
            self.c23_json_scalar_gbs,
            self.c23_json_neon_gbs,
            jsp,
            self.c23_bpe_scalar_gbs,
            self.c23_bpe_neon_gbs,
            bsp,
            if (self.c23_parity_ok) "yes" else "no",
            if (self.c24_has_sme2) "yes" else "no",
            self.c24_luti2_m1_us,
            self.c24_luti2_m16_us,
            self.c24_scalar_m16_us,
            c24_sp,
            self.c24_luti2_m16_gops,
            self.c24_hoisted_lora_us,
            self.c24_l2_cap_bytes / 1024,
            if (self.c24_bus_gate_ok) "yes" else "no",
            if (self.g22_text_fastpath_ok) "yes" else "no",
            self.g22_vit_layers,
            self.g22_vit_tokens,
            self.g22_aliased_saved_bytes / 1024,
            self.g22_owned_wired_bytes,
            self.g22_vit_encode_ms,
            if (self.g22_vit_zero_copy) "yes" else "no",
            vmstat.Snapshot.swapoutDelta(self.vm_before, self.vm_after),
        });
    }
};

fn benchWriteBytesFile(path: [:0]const u8, bytes: []const u8) !void {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    var written: usize = 0;
    while (written < bytes.len) {
        const rc = std.c.write(fd, bytes.ptr + written, bytes.len - written);
        if (rc <= 0) return error.WriteFailed;
        written += @intCast(rc);
    }
}

fn measureQwen3G18Pass(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    qcfg: qwen3.ModelConfig,
    enable_fusion: bool,
) !struct { wired_mib: u64, prefill_ms: f64, decode_ms: f64, first_tok: u32, tok1: u32 } {
    var model = try qwen3.Qwen3Model.loadFromFile(allocator, amf_path, qcfg, .{
        .max_seq_len = 512,
        .max_tree_nodes = 1,
        .verify_crcs = false,
        .startup_canary = false,
        .enable_g18_fusion = enable_fusion,
    });
    defer model.deinit(allocator);

    const prompt = [_]u32{
        1, 15, 42, 87,  103, 211, 319, 405, 512, 601, 712, 834, 921, 1011, 1105, 1209,
        2, 19, 53, 91,  117, 233, 347, 421, 541, 619, 733, 859, 937, 1031, 1129, 1223,
        3, 23, 59, 97,  127, 241, 353, 431, 557, 631, 743, 863, 941, 1039, 1151, 1231,
        4, 29, 61, 101, 131, 251, 359, 439, 563, 641, 751, 877, 947, 1049, 1153, 1237,
    };
    // Warm up wide prefill PSO before measuring steady-state prefill.
    for (0..2) |_| {
        _ = try model.prefillPrompt(&prompt, true);
        model.resetKvCache();
    }
    const pf_runs: u32 = 3;
    var pf_ns_sum: u64 = 0;
    var first_tok: u32 = 0;
    for (0..pf_runs) |ri| {
        if (ri > 0) model.resetKvCache();
        const tp0 = try vmstat.nowNs();
        first_tok = try model.prefillPrompt(&prompt, true);
        const tp1 = try vmstat.nowNs();
        pf_ns_sum += (tp1 -| tp0);
    }

    var pos: u32 = prompt.len;
    var tok = first_tok;
    for (0..8) |_| {
        tok = try model.stepDecode(tok, pos);
        pos += 1;
    }
    const tok_ref = tok;

    const decode_steps: u32 = 32;
    const td0 = try vmstat.nowNs();
    for (0..decode_steps) |_| {
        tok = try model.stepDecode(tok, pos);
        pos += 1;
    }
    const td1 = try vmstat.nowNs();

    return .{
        .wired_mib = model.totalWiredBytes() >> 20,
        .prefill_ms = (@as(f64, @floatFromInt(pf_ns_sum)) / @as(f64, @floatFromInt(pf_runs))) / 1_000_000.0,
        .decode_ms = (@as(f64, @floatFromInt(td1 -| td0)) / @as(f64, @floatFromInt(decode_steps))) / 1_000_000.0,
        .first_tok = first_tok,
        .tok1 = tok_ref,
    };
}

fn runOptionalRealCheckpointM78G18(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    cfg_path: [:0]const u8,
) M78CheckpointAB {
    const fd = std.c.open(amf_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return .{ .present = false, .executed = false, .status = "absent" };
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.size <= 0) {
        _ = std.c.close(fd);
        return .{ .present = false, .executed = false, .status = "absent" };
    }
    const file_bytes: u64 = @intCast(st.size);
    _ = std.c.close(fd);

    const cfd = std.c.open(cfg_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (cfd < 0) return .{ .present = true, .executed = false, .status = "missing_config" };
    var cst: std.c.Stat = undefined;
    if (std.c.fstat(cfd, &cst) != 0 or cst.size <= 0 or cst.size > 4 * 1024 * 1024) {
        _ = std.c.close(cfd);
        return .{ .present = true, .executed = false, .status = "missing_config" };
    }
    const cfg_len: usize = @intCast(cst.size);
    const cfg_bytes = allocator.alloc(u8, cfg_len) catch {
        _ = std.c.close(cfd);
        return .{ .present = true, .executed = false, .status = "oom" };
    };
    defer allocator.free(cfg_bytes);
    var rd: usize = 0;
    while (rd < cfg_len) {
        const rc = std.c.pread(cfd, cfg_bytes.ptr + rd, cfg_len - rd, @intCast(rd));
        if (rc <= 0) {
            _ = std.c.close(cfd);
            return .{ .present = true, .executed = false, .status = "io_error" };
        }
        rd += @intCast(rc);
    }
    _ = std.c.close(cfd);

    const vm_now = vmstat.Snapshot.capture() catch {
        return .{ .present = true, .executed = false, .status = "vmstat_error" };
    };
    const required_with_margin = file_bytes + (768 * 1024 * 1024);
    if (vm_now.liveZeroSwapReclaimableBytes() < required_with_margin) {
        return .{
            .present = true,
            .executed = false,
            .status = "skipped_live_ram_headroom",
            .wired_mib = file_bytes >> 20,
        };
    }

    const qcfg = qwen3.ModelConfig.fromJson(allocator, cfg_bytes) catch {
        return .{ .present = true, .executed = false, .status = "config_parse_error" };
    };
    const unfused = measureQwen3G18Pass(allocator, amf_path, qcfg, false) catch {
        return .{ .present = true, .executed = false, .status = "skipped_budget_headroom", .wired_mib = file_bytes >> 20 };
    };
    const fused = measureQwen3G18Pass(allocator, amf_path, qcfg, true) catch {
        return .{ .present = true, .executed = false, .status = "skipped_budget_headroom", .wired_mib = file_bytes >> 20 };
    };

    const u_tok_s = if (unfused.decode_ms > 0.0) 1000.0 / unfused.decode_ms else 0.0;
    const f_tok_s = if (fused.decode_ms > 0.0) 1000.0 / fused.decode_ms else 0.0;
    return .{
        .present = true,
        .executed = true,
        .status = "verified_zero_swap",
        .wired_mib = fused.wired_mib,
        .prefill_unfused_ms = unfused.prefill_ms,
        .prefill_fused_ms = fused.prefill_ms,
        .decode_unfused_ms = unfused.decode_ms,
        .decode_fused_ms = fused.decode_ms,
        .decode_unfused_tok_s = u_tok_s,
        .decode_fused_tok_s = f_tok_s,
        .token_parity = (unfused.first_tok == fused.first_tok and unfused.tok1 == fused.tok1),
    };
}

fn benchM78G18Synthetic(
    allocator: std.mem.Allocator,
    device: metal.Device,
    library: metal.Library,
    compute: *metal.Compute,
    budget: budget_mod.Budget,
    report: *M78Report,
) !void {
    var dequant_pipes = try dequant.DequantPipelines.init(device, library);
    defer dequant_pipes.close();
    const attn_pipes = try attention.AttentionPipelines.init(device, library);
    defer attn_pipes.close();

    var c_arena = try arena_mod.WiredArena.init(page.APPLE_PAGE_SIZE * 2, budget);
    defer c_arena.deinit();
    const c_buf = try metal.Buffer.wrap(device, c_arena.bytes());
    defer c_buf.close();
    try compute.makeResident(&.{c_buf});
    defer compute.removeResident(&.{c_buf}) catch |err| {
        std.debug.panic("removeResident(m78_canary) failed: {}", .{err});
    };

    for (0..3) |_| {
        _ = try attn_pipes.runCombinedStartupCanaryInBufferMut(&dequant_pipes, compute, c_buf, c_arena.bytes());
    }
    var best_canary_us: f64 = std.math.inf(f64);
    var canary_ok = true;
    for (0..8) |_| {
        const comb = try attn_pipes.runCombinedStartupCanaryInBufferMut(&dequant_pipes, compute, c_buf, c_arena.bytes());
        if (comb.elapsed_us < best_canary_us) best_canary_us = comb.elapsed_us;
        canary_ok = canary_ok and
            (comb.dequant.g18_max_abs_err <= dequant.CANARY_TOL_Q4) and
            (comb.fused_norm.max_abs_err_f16 <= dequant.CANARY_TOL_F16) and
            (comb.fused_norm.max_abs_err_bf16 <= dequant.CANARY_TOL_BF16);
    }
    report.g18_canary_warm_us = best_canary_us;
    report.g18_canary_ok = canary_ok;
    report.g18_canary_passed = canary_ok and (best_canary_us < 350.0);

    report.g18_mixed_gsq_guard_ok = !dequant.canFuseQkv(.q2_affine, .q4_affine, .q4_affine) and
        dequant.canFuseQkv(.q4_affine, .q4_affine, .q4_affine) and
        !dequant.canFuseGateUp(.q2_affine, .q4_affine) and
        dequant.canFuseGateUp(.bf16, .bf16);

    var bundle = try graph.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 1024,
        .vocab_size = 256,
        .num_layers = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 8,
        .head_dim = 64,
        .intermediate_size = 3072,
        .start_layer = 0,
        .end_layer = 4,
        .mode = .single_pass,
        .max_loops = 1,
        .include_early_exit = false,
        .include_steplora = false,
    });
    defer bundle.deinit(allocator);

    var prompt64: [64]u32 = undefined;
    for (&prompt64, 0..) |*p, i| p.* = @intCast((i * 19 + 5) % bundle.cfg.vocab_size);

    const runSynth = struct {
        fn exec(alloc: std.mem.Allocator, b: *const graph.SynthLoopDenseBundle, p: []const u32, fused: bool) !struct { pf_ms: f64, dec_us: f64, tok_pf: u32, tok0: u32, tok_last: u32, logits_pf: [256]f16 } {
            var m = try graph.GraphModel.loadFromBytes(alloc, b.amf_bytes, b.cfg, .{
                .max_seq_len = 128,
                .max_tree_nodes = 32,
                .startup_canary = false,
                .enable_g18_fusion = fused,
                .g18_qkv_gemm_min_m = 64,
                .g18_swiglu_gemm_min_m = 32,
            });
            defer m.deinit(alloc);

            for (0..2) |_| {
                _ = try m.prefillChunk(p, 0, true);
                m.resetKvCache();
            }
            const pf_runs: u32 = 4;
            var pf_ns_sum: u64 = 0;
            var tok_pf: u32 = 0;
            for (0..pf_runs) |ri| {
                if (ri > 0) m.resetKvCache();
                const tp0 = try vmstat.nowNs();
                tok_pf = try m.prefillChunk(p, 0, true);
                const tp1 = try vmstat.nowNs();
                pf_ns_sum += (tp1 -| tp0);
            }
            var logits_pf: [256]f16 = undefined;
            @memcpy(&logits_pf, m.readLastLogitsF16()[0..256]);

            var cur = tok_pf;
            var pos: u32 = @intCast(p.len);
            for (0..8) |_| {
                cur = try m.stepDecode(cur, pos);
                pos += 1;
            }
            const tok_ref = cur;
            const steps: u32 = 32;
            const td0 = try vmstat.nowNs();
            for (0..steps) |_| {
                cur = try m.stepDecode(cur, pos);
                pos += 1;
            }
            const td1 = try vmstat.nowNs();
            return .{
                .pf_ms = (@as(f64, @floatFromInt(pf_ns_sum)) / @as(f64, @floatFromInt(pf_runs))) / 1_000_000.0,
                .dec_us = (@as(f64, @floatFromInt(td1 -| td0)) / @as(f64, @floatFromInt(steps))) / 1000.0,
                .tok_pf = tok_pf,
                .tok0 = tok_ref,
                .tok_last = cur,
                .logits_pf = logits_pf,
            };
        }
    }.exec;

    const u_res = try runSynth(allocator, &bundle, &prompt64, false);
    const f_res = try runSynth(allocator, &bundle, &prompt64, true);
    var max_pf_diff: f32 = 0.0;
    for (u_res.logits_pf, f_res.logits_pf) |a, b| {
        max_pf_diff = @max(max_pf_diff, @abs(@as(f32, @floatCast(a)) - @as(f32, @floatCast(b))));
    }
    report.g18_synth_prefill64_unfused_ms = u_res.pf_ms;
    report.g18_synth_prefill64_fused_ms = f_res.pf_ms;
    report.g18_synth_decode_unfused_us = u_res.dec_us;
    report.g18_synth_decode_fused_us = f_res.dec_us;
    report.g18_synth_parity_ok = (u_res.tok_pf == f_res.tok_pf and u_res.tok0 == f_res.tok0 and max_pf_diff <= 2e-2);
}

fn benchM78G19(
    device: metal.Device,
    library: metal.Library,
    compute: *metal.Compute,
    cfg: M78Config,
    report: *M78Report,
) !void {
    const pipes = try attention.AttentionPipelines.init(device, library);
    defer pipes.close();

    const q_lens = [_]u32{ 1, 16, 32, 64, 512 };
    const kv_len: u32 = 512;
    const num_q_heads: u32 = 16;
    const num_kv_heads: u32 = 2;
    const head_dim: u32 = 128;

    const max_q: usize = 512;
    const max_q_elems = max_q * num_q_heads * head_dim;
    const kv_elems: usize = @as(usize, kv_len) * num_kv_heads * head_dim;
    const arena_cap = try page.alignUp(3 * max_q_elems * 2 + 2 * kv_elems * 2 + 8192) + page.APPLE_PAGE_SIZE;
    const tight_b = budget_mod.Budget.compute(.{
        .memory_bytes = arena_cap + 16 * page.APPLE_PAGE_SIZE,
        .user_wire_limit = arena_cap,
        .global_user_wire_limit = arena_cap,
        .gpu_working_set_bytes = arena_cap,
        .configured_cap = null,
        .headroom_bytes = page.APPLE_PAGE_SIZE,
    });
    var arena = try arena_mod.WiredArena.init(arena_cap, tight_b);
    defer arena.deinit();

    const q_raw = try arena.allocAligned(max_q_elems * 2, 64);
    const k_raw = try arena.allocAligned(kv_elems * 2, 64);
    const v_raw = try arena.allocAligned(kv_elems * 2, 64);
    const out_vec_raw = try arena.allocAligned(max_q_elems * 2, 64);
    const out_mma_raw = try arena.allocAligned(max_q_elems * 2, 64);
    const tab_raw = try arena.allocAligned(@sizeOf(attention.KvTilePair), 64);

    for (@as([]f16, @alignCast(std.mem.bytesAsSlice(f16, q_raw))), 0..) |*x, i| {
        x.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + 3) % 25)) - 12)) * 0.0625);
    }
    for (@as([]f16, @alignCast(std.mem.bytesAsSlice(f16, k_raw))), 0..) |*x, i| {
        x.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + 7) % 23)) - 11)) * 0.0625);
    }
    for (@as([]f16, @alignCast(std.mem.bytesAsSlice(f16, v_raw))), 0..) |*x, i| {
        x.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 5) % 27)) - 13)) * 0.0625);
    }

    var tile_k = try metal.KvTile.init(device, head_dim, num_kv_heads * kv_len, .{});
    defer tile_k.close();
    var tile_v = try metal.KvTile.init(device, head_dim, num_kv_heads * kv_len, .{});
    defer tile_v.close();
    const tab: []attention.KvTilePair = @alignCast(std.mem.bytesAsSlice(attention.KvTilePair, tab_raw));
    tab[0] = attention.KvTilePair.fromTiles(tile_k, tile_v, .rgba16f);

    const gpu_buf = try metal.Buffer.wrap(device, arena.bytes());
    defer gpu_buf.close();
    try compute.makeResident(&.{gpu_buf});
    defer compute.removeResident(&.{gpu_buf}) catch |err| {
        std.debug.panic("removeResident(g19) failed: {}", .{err});
    };
    try compute.makeTilesResident(&.{ tile_k, tile_v });
    defer compute.removeTilesResident(&.{ tile_k, tile_v }) catch |err| {
        std.debug.panic("removeTilesResident(g19) failed: {}", .{err});
    };

    const q_b: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(q_raw.ptr) };
    const k_b: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(k_raw.ptr) };
    const v_b: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(v_raw.ptr) };
    const tab_b: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(tab_raw.ptr) };
    const out_vec_b: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(out_vec_raw.ptr) };
    const out_mma_b: metal.BufferBinding = .{ .buffer = gpu_buf, .offset = arena.offsetOf(out_mma_raw.ptr) };

    {
        var init_f = try compute.beginFrame(5000);
        errdefer init_f.abort();
        try pipes.encodePrefillQkNormRopeKvWrite(&init_f, .{
            .q = q_b,
            .k = k_b,
            .v = v_b,
            .kv_tiles = tab_b,
            .num_tokens = kv_len,
            .num_q_heads = num_q_heads,
            .num_kv_heads = num_kv_heads,
            .head_dim = head_dim,
            .start_pos = 0,
            .chunk_tokens = kv_len,
            .kv_only = true,
        }, false);
        const s = try init_f.commit();
        try compute.wait(s, 5000);
    }

    const out_vec: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out_vec_raw));
    const out_mma: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out_mma_raw));
    var all_guard_ok = !attention.shouldUseG19MmaPrefill(1, kv_len) and
        !attention.shouldUseG19MmaPrefill(16, kv_len) and
        !attention.shouldUseG19MmaPrefill(31, kv_len) and
        !attention.shouldUseG19MmaPrefill(64, 32) and
        attention.shouldUseG19MmaPrefill(32, 64);
    var all_parity_ok = true;
    const iters = @max(@as(u32, 1), cfg.measure_iters);

    for (q_lens, 0..) |ql, qi| {
        const route = pipes.selectPrefillAttnBackend(ql, kv_len);
        if (ql < 32 and route != .scalar_vector) all_guard_ok = false;
        if (ql >= 32 and route == .scalar_vector) all_guard_ok = false;
        const q_start = kv_len - ql;

        const runBackend = struct {
            fn go(
                p: attention.AttentionPipelines,
                comp: *metal.Compute,
                qb: metal.BufferBinding,
                tb: metal.BufferBinding,
                ob: metal.BufferBinding,
                nq: u32,
                qs: u32,
                kvl: u32,
                nqh: u32,
                nkvh: u32,
                hd: u32,
                be: attention.PrefillAttnBackend,
                w_it: u32,
                m_it: u32,
            ) !f64 {
                for (0..w_it) |_| {
                    var f = try comp.beginFrame(5000);
                    errdefer f.abort();
                    try p.encodeGqaCausalPrefillFlashAttn(&f, .{
                        .q = qb,
                        .kv_tiles = tb,
                        .out = ob,
                        .num_q = nq,
                        .q_start_pos = qs,
                        .kv_len = kvl,
                        .num_q_heads = nqh,
                        .num_kv_heads = nkvh,
                        .head_dim = hd,
                        .chunk_tokens = kvl,
                        .backend_override = be,
                    }, false);
                    const s = try f.commit();
                    try comp.wait(s, 5000);
                }
                var best_us: f64 = std.math.inf(f64);
                for (0..3) |_| {
                    const t0 = try vmstat.nowNs();
                    var f = try comp.beginFrame(5000);
                    errdefer f.abort();
                    for (0..m_it) |mi| {
                        try p.encodeGqaCausalPrefillFlashAttn(&f, .{
                            .q = qb,
                            .kv_tiles = tb,
                            .out = ob,
                            .num_q = nq,
                            .q_start_pos = qs,
                            .kv_len = kvl,
                            .num_q_heads = nqh,
                            .num_kv_heads = nkvh,
                            .head_dim = hd,
                            .chunk_tokens = kvl,
                            .backend_override = be,
                        }, mi > 0);
                    }
                    const s = try f.commit();
                    try comp.wait(s, 5000);
                    const us = @as(f64, @floatFromInt(try vmstat.nowNs() -| t0)) / (@as(f64, @floatFromInt(m_it)) * 1000.0);
                    if (us < best_us) best_us = us;
                }
                return best_us;
            }
        }.go;

        const vec_us = try runBackend(pipes, compute, q_b, tab_b, out_vec_b, ql, q_start, kv_len, num_q_heads, num_kv_heads, head_dim, .scalar_vector, cfg.warmup_iters, iters);
        const mma_us = try runBackend(pipes, compute, q_b, tab_b, out_mma_b, ql, q_start, kv_len, num_q_heads, num_kv_heads, head_dim, .mma_apple9, cfg.warmup_iters, iters);

        const q_elems = @as(usize, ql) * num_q_heads * head_dim;
        var max_diff: f32 = 0.0;
        for (0..q_elems) |i| {
            const d = @abs(@as(f32, @floatCast(out_vec[i])) - @as(f32, @floatCast(out_mma[i])));
            if (d > max_diff) max_diff = d;
        }
        if (max_diff > 5e-3) all_parity_ok = false;

        report.g19_sweep[qi] = .{
            .q_len = ql,
            .kv_len = kv_len,
            .default_backend = route,
            .vector_us = vec_us,
            .mma_us = mma_us,
            .max_abs_diff = max_diff,
        };
    }
    report.g19_guard_ok = all_guard_ok;
    report.g19_parity_ok = all_parity_ok;
}

fn benchM78G20(
    device: metal.Device,
    library: metal.Library,
    compute: *metal.Compute,
    cfg: M78Config,
    report: *M78Report,
) !void {
    const pipes = try moe.MoePipelines.init(device, library);
    defer pipes.close();

    report.g20_guard_ok = !moe.shouldUseIndirectDispatch(1, 1) and
        moe.shouldUseIndirectDispatch(1, 2) and
        moe.shouldUseIndirectDispatch(16, 1);

    const m_max: u32 = 16;
    const num_experts: u32 = 32;
    const top_k: u32 = 4;
    const hidden_size: u32 = 512;
    const inter_size: u32 = 512;
    const ws_spec: moe.WorkspaceSpec = .{
        .max_tokens = m_max,
        .num_experts = num_experts,
        .top_k = top_k,
        .hidden_size = hidden_size,
        .intermediate_size = inter_size,
    };
    const ws_bytes = try moe.MoeWorkspace.requiredBytes(ws_spec);
    const gu_qw_b = try Q4.rowWeightBytes(hidden_size) * inter_size;
    const gu_sb_b = try Q4.groupsPerRow(hidden_size) * inter_size * @sizeOf(quant.ScaleBias);
    const dn_qw_b = try Q4.rowWeightBytes(inter_size) * hidden_size;
    const dn_sb_b = try Q4.groupsPerRow(inter_size) * hidden_size * @sizeOf(quant.ScaleBias);
    const exp_bytes = num_experts * (gu_qw_b * 2 + gu_sb_b * 2 + dn_qw_b + dn_sb_b + 512);
    const total = try page.alignUp(ws_bytes * 2 + exp_bytes + 256 * 1024);

    const tight_b = budget_mod.Budget.compute(.{
        .memory_bytes = total + 16 * page.APPLE_PAGE_SIZE,
        .user_wire_limit = total,
        .global_user_wire_limit = total,
        .gpu_working_set_bytes = total,
        .configured_cap = null,
        .headroom_bytes = page.APPLE_PAGE_SIZE,
    });
    var arena = try arena_mod.WiredArena.init(total, tight_b);
    defer arena.deinit();

    var ws_dir = try moe.MoeWorkspace.init(&arena, ws_spec);
    var ws_ind = try moe.MoeWorkspace.init(&arena, ws_spec);
    const x_raw = try arena.allocAligned(m_max * hidden_size * 2, 64);
    const logits_raw = try arena.allocAligned(m_max * num_experts * 4, 64);
    const out_dir_raw = try arena.allocAligned(m_max * hidden_size * 2, 64);
    const out_ind_raw = try arena.allocAligned(m_max * hidden_size * 2, 64);
    const table_raw = try arena.allocAligned(num_experts * @sizeOf(moe.ExpertWeights), 64);

    for (@as([]f16, @alignCast(std.mem.bytesAsSlice(f16, x_raw))), 0..) |*v, i| {
        v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 5) % 19)) - 9)) * 0.0625);
    }
    const logits_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, logits_raw));
    for (0..m_max) |tok| {
        for (0..num_experts) |e| {
            logits_f32[tok * num_experts + e] = if (e < 8)
                4.0 + @as(f32, @floatFromInt((tok + e * 3) % 7)) * 0.25
            else
                -6.0 - @as(f32, @floatFromInt(e)) * 0.05;
        }
    }
    const table: []moe.ExpertWeights = @alignCast(std.mem.bytesAsSlice(moe.ExpertWeights, table_raw));
    for (0..num_experts) |e| {
        const gq = try arena.allocAligned(gu_qw_b, 64);
        const gs = try arena.allocAligned(gu_sb_b, 64);
        const uq = try arena.allocAligned(gu_qw_b, 64);
        const us = try arena.allocAligned(gu_sb_b, 64);
        const dq = try arena.allocAligned(dn_qw_b, 64);
        const ds = try arena.allocAligned(dn_sb_b, 64);
        for (gq, 0..) |*b, i| b.* = @truncate((e * 29 + i * 7 + 3) & 0xFF);
        for (uq, 0..) |*b, i| b.* = @truncate((e * 31 + i * 11 + 5) & 0xFF);
        for (dq, 0..) |*b, i| b.* = @truncate((e * 37 + i * 13 + 7) & 0xFF);
        for ([_][]u8{ gs, us, ds }) |sbs| {
            for (std.mem.bytesAsSlice(quant.ScaleBias, sbs)) |*sb| {
                sb.* = .{ .scale = @floatCast(@as(f32, 0.015)), .bias = @floatCast(@as(f32, -0.10)) };
            }
        }
        table[e] = .{
            .gate_qweight_offset = arena.offsetOf(gq.ptr),
            .gate_sb_offset = arena.offsetOf(gs.ptr),
            .up_qweight_offset = arena.offsetOf(uq.ptr),
            .up_sb_offset = arena.offsetOf(us.ptr),
            .down_qweight_offset = arena.offsetOf(dq.ptr),
            .down_sb_offset = arena.offsetOf(ds.ptr),
        };
    }

    const buf = try metal.Buffer.wrap(device, arena.bytes());
    defer buf.close();
    try compute.makeResident(&.{buf});
    defer compute.removeResident(&.{buf}) catch |err| {
        std.debug.panic("removeResident(g20) failed: {}", .{err});
    };

    const runMode = struct {
        fn exec(
            p: moe.MoePipelines,
            comp: *metal.Compute,
            b: metal.Buffer,
            xb: metal.BufferBinding,
            lb: metal.BufferBinding,
            tb: metal.BufferBinding,
            ws: *moe.MoeWorkspace,
            ob: metal.BufferBinding,
            m: u32,
            indirect: bool,
            w_it: u32,
            m_it: u32,
        ) !f64 {
            for (0..w_it) |_| {
                var f = try comp.beginFrame(5000);
                errdefer f.abort();
                try p.encodeRouteTopK(&f, .f32, .{ .logits = lb, .workspace = ws, .workspace_buf = b, .m = m, .num_experts = 32, .top_k = 4, .hidden_size = 512, .intermediate_size = 512 }, false);
                try p.encodeGateUpSwiglu(&f, .q4, .{ .x = xb, .weights_base = .{ .buffer = b, .offset = 0 }, .expert_table = tb, .workspace = ws, .workspace_buf = b, .m = m, .num_experts = 32, .top_k = 4, .hidden_size = 512, .intermediate_size = 512, .use_indirect = indirect }, true);
                try p.encodeDownProj(&f, .q4, .{ .weights_base = .{ .buffer = b, .offset = 0 }, .expert_table = tb, .workspace = ws, .workspace_buf = b, .m = m, .num_experts = 32, .top_k = 4, .hidden_size = 512, .intermediate_size = 512, .use_indirect = indirect }, true);
                try p.encodeReduce(&f, .{ .workspace = ws, .workspace_buf = b, .out = ob, .m = m, .hidden_size = 512, .top_k = 4 }, true);
                const sig = try f.commit();
                try comp.wait(sig, 5000);
            }
            var best: f64 = std.math.inf(f64);
            for (0..3) |_| {
                const t0 = try vmstat.nowNs();
                var f = try comp.beginFrame(5000);
                errdefer f.abort();
                for (0..m_it) |mi| {
                    try p.encodeRouteTopK(&f, .f32, .{ .logits = lb, .workspace = ws, .workspace_buf = b, .m = m, .num_experts = 32, .top_k = 4, .hidden_size = 512, .intermediate_size = 512 }, mi > 0);
                    try p.encodeGateUpSwiglu(&f, .q4, .{ .x = xb, .weights_base = .{ .buffer = b, .offset = 0 }, .expert_table = tb, .workspace = ws, .workspace_buf = b, .m = m, .num_experts = 32, .top_k = 4, .hidden_size = 512, .intermediate_size = 512, .use_indirect = indirect }, true);
                    try p.encodeDownProj(&f, .q4, .{ .weights_base = .{ .buffer = b, .offset = 0 }, .expert_table = tb, .workspace = ws, .workspace_buf = b, .m = m, .num_experts = 32, .top_k = 4, .hidden_size = 512, .intermediate_size = 512, .use_indirect = indirect }, true);
                    try p.encodeReduce(&f, .{ .workspace = ws, .workspace_buf = b, .out = ob, .m = m, .hidden_size = 512, .top_k = 4 }, true);
                }
                const sig = try f.commit();
                try comp.wait(sig, 5000);
                const us = @as(f64, @floatFromInt(try vmstat.nowNs() -| t0)) / (@as(f64, @floatFromInt(m_it)) * 1000.0);
                if (us < best) best = us;
            }
            return best;
        }
    }.exec;

    const xb: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(x_raw.ptr) };
    const lb: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(logits_raw.ptr) };
    const tb: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(table_raw.ptr) };
    const ob_d: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(out_dir_raw.ptr) };
    const ob_i: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(out_ind_raw.ptr) };
    const iters = @max(@as(u32, 1), cfg.measure_iters);

    report.g20_m1_direct_us = try runMode(pipes, compute, buf, xb, lb, tb, &ws_dir, ob_d, 1, false, cfg.warmup_iters, iters);
    report.g20_m1_indirect_us = try runMode(pipes, compute, buf, xb, lb, tb, &ws_ind, ob_i, 1, true, cfg.warmup_iters, iters);
    report.g20_m16_direct_us = try runMode(pipes, compute, buf, xb, lb, tb, &ws_dir, ob_d, 16, false, cfg.warmup_iters, iters);
    report.g20_m16_indirect_us = try runMode(pipes, compute, buf, xb, lb, tb, &ws_ind, ob_i, 16, true, cfg.warmup_iters, iters);
    report.g20_parity_ok = std.mem.eql(u8, out_dir_raw, out_ind_raw);
}

fn benchM78G21(
    allocator: std.mem.Allocator,
    device: metal.Device,
    library: metal.Library,
    compute: *metal.Compute,
    budget: budget_mod.Budget,
    cfg: M78Config,
    report: *M78Report,
) !void {
    const vocab_size: u32 = cfg.g21_vocab_size;
    var sampler = try sampler_mod.GpuSampler.initStandalone(device, library, .{
        .max_vocab_size = sampler_mod.MAX_VOCAB_SIZE,
        .max_batch_slots = 1,
    });
    defer sampler.close();
    try sampler.registerResident(compute.*);

    const bm_words = grammar.bitmaskWordCount(vocab_size);
    const bm_bytes = amf.align64(bm_words * @sizeOf(u32));
    const arena_bytes = try page.alignUp(vocab_size * @sizeOf(f16) + bm_bytes + 64 * 1024);
    var arena = try arena_mod.WiredArena.init(arena_bytes, budget);
    defer arena.deinit();

    const logits_raw = try arena.allocAligned(vocab_size * @sizeOf(f16), 64);
    const bm_raw = try arena.allocAligned(bm_bytes, 64);
    for (@as([]f16, @alignCast(std.mem.bytesAsSlice(f16, logits_raw))), 0..) |*slot, i| {
        const x = @as(f32, @floatFromInt((i *% 37 +% 13) & 1023)) / 128.0 - 4.0;
        slot.* = @floatCast(x);
    }
    @memset(@as([]u32, @alignCast(std.mem.bytesAsSlice(u32, bm_raw))), 0xFFFF_FFFF);

    const buf = try metal.Buffer.wrap(device, arena.bytes());
    defer buf.close();
    try compute.makeResident(&.{buf});
    defer compute.removeResident(&.{buf}) catch |err| {
        std.debug.panic("removeResident(g21) failed: {}", .{err});
    };

    const logits_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(logits_raw.ptr) };
    const bm_bind: metal.BufferBinding = .{ .buffer = buf, .offset = arena.offsetOf(bm_raw.ptr) };
    const biases = [_]sampler_mod.LogitBiasEntry{
        .{ .token_id = 42, .bias = 1.5 },
        .{ .token_id = 100_000, .bias = -2.0 },
    };
    const seen = try allocator.alloc(sampler_mod.TokenFreqEntry, 128);
    defer allocator.free(seen);
    for (seen, 0..) |*e, i| e.* = .{ .token_id = @intCast(i * 17 + 5), .count = @intCast((i % 4) + 1) };
    try sampler.uploadOverrides(0, vocab_size, &biases, seen);

    const cparams: sampler_mod.SampleParams = .{
        .temperature = 0.8,
        .top_k = 50,
        .min_p = 0.05,
        .top_p = 0.9,
        .presence_penalty = 0.3,
        .frequency_penalty = 0.2,
        .repetition_penalty = 1.1,
        .logit_bias = &biases,
    };

    for (0..4) |_| {
        _ = try sampler.sampleSync(compute, .{ .logits = logits_bind, .logits_dtype = .f16, .vocab_size = vocab_size, .params = .{} }, 5000);
        _ = try sampler.sampleSync(compute, .{ .logits = logits_bind, .logits_dtype = .f16, .vocab_size = vocab_size, .params = cparams, .seen_frequencies = null, .rng_seed = 0x1234_5678, .external_bitmask = bm_bind }, 5000);
    }

    const iters: usize = @max(@as(usize, 1), cfg.g21_iters);
    var best_greedy: f64 = std.math.inf(f64);
    var best_const: f64 = std.math.inf(f64);
    for (0..3) |_| {
        const t0 = try vmstat.nowNs();
        var fg = try compute.beginFrame(5000);
        errdefer fg.abort();
        for (0..iters) |i| {
            try sampler.encodeSample(&fg, .{ .logits = logits_bind, .logits_dtype = .f16, .vocab_size = vocab_size, .params = .{} }, i > 0);
        }
        const sg = try fg.commit();
        try compute.wait(sg, 5000);
        const usg = @as(f64, @floatFromInt(try vmstat.nowNs() -| t0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);
        if (usg < best_greedy) best_greedy = usg;

        const t1 = try vmstat.nowNs();
        var fc = try compute.beginFrame(5000);
        errdefer fc.abort();
        for (0..iters) |i| {
            try sampler.encodeSample(&fc, .{ .logits = logits_bind, .logits_dtype = .f16, .vocab_size = vocab_size, .params = cparams, .seen_frequencies = null, .rng_seed = 0x9000_0001, .external_bitmask = bm_bind }, i > 0);
        }
        const sc = try fc.commit();
        try compute.wait(sc, 5000);
        const usc = @as(f64, @floatFromInt(try vmstat.nowNs() -| t1)) / (@as(f64, @floatFromInt(iters)) * 1000.0);
        if (usc < best_const) best_const = usc;
    }

    const ts0 = try vmstat.nowNs();
    for (0..8) |i| {
        _ = try sampler.sampleSync(compute, .{ .logits = logits_bind, .logits_dtype = .f16, .vocab_size = vocab_size, .params = cparams, .seen_frequencies = null, .rng_seed = 0xA000 + @as(u64, i), .external_bitmask = bm_bind }, 5000);
    }
    const sync_us = @as(f64, @floatFromInt(try vmstat.nowNs() -| ts0)) / (8.0 * 1000.0);

    report.g21_vocab_size = vocab_size;
    report.g21_greedy_us = best_greedy;
    report.g21_constrained_us = best_const;
    report.g21_sync_roundtrip_us = sync_us;

    // Speculative C22 JSON-schema acceptance benchmark on `D12` self-recurrent LoopLM/GraphModel.
    const prog = try allocator.create(grammar.GrammarProgram);
    defer allocator.destroy(prog);
    try grammar.compileJsonSchema(prog, "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"],\"additionalProperties\":false}");

    var sb = try graph.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 128,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 256,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .native_recurrent,
        .max_loops = 2,
        .include_early_exit = false,
        .include_steplora = false,
    });
    defer sb.deinit(allocator);

    const vocab = try allocator.alloc(?[]const u8, sb.cfg.vocab_size);
    defer allocator.free(vocab);
    @memset(vocab, "prose ");
    vocab[0] = null;
    vocab[1] = "{";
    vocab[2] = "\"";
    vocab[3] = "ok";
    vocab[4] = "\":";
    vocab[5] = "true";
    vocab[6] = "false";
    vocab[7] = "}";
    const eos = [_]u32{0};
    var vocab_idx = try grammar.VocabIndex.initFromSlices(allocator, vocab, &eos);
    defer vocab_idx.deinit(allocator);

    var smodel = try graph.GraphModel.loadFromBytes(allocator, sb.amf_bytes, sb.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .startup_canary = false,
    });
    defer smodel.deinit(allocator);

    var eng = try engine_mod.SpecEngine.initWithGraph(allocator, &smodel, null, .{
        .mode = .self_recurrent,
        .max_tree_nodes = 16,
        .max_draft_depth = 4,
        .branch_width = 2,
        .top_k_per_node = 2,
        .enable_pruning = false,
        .temperature = 0.0,
        .enable_gpu_sampler = true,
    });
    defer eng.deinit(allocator);

    const prompt = [_]u32{ 10, 11, 12, 13, 14, 15 };
    var out_buf: [12]u32 = undefined;

    // Run unconstrained baseline rounds
    eng.clearConstraints();
    _ = try eng.prefill(&prompt, null);
    var unc_toks: usize = 0;
    var unc_rounds: usize = 0;
    while (unc_toks < 8) : (unc_rounds += 1) {
        const rs = try eng.stepRound(null, out_buf[0..]);
        unc_toks += rs.emitted_count;
    }

    // Run strict JSON-schema C22 constrained rounds
    eng.setConstraints(.{
        .grammar_program = prog,
        .vocab_index = &vocab_idx,
        .token_slices = vocab,
        .eos_token_ids = &eos,
        .sampling = .{ .temperature = 0.0 },
        .prompt_history = &prompt,
    });
    _ = try eng.prefill(&prompt, null);
    var con_toks: usize = 0;
    var con_rounds: usize = 0;
    var all_valid = true;
    while (con_toks < 8 and con_rounds < 8) : (con_rounds += 1) {
        const rs = try eng.stepRound(null, out_buf[0..]);
        for (0..eng.draft_tree.count) |ni| {
            if (!eng.node_grammar_valid[ni]) all_valid = false;
        }
        con_toks += rs.emitted_count;
        if (rs.emitted_count > 0 and out_buf[rs.emitted_count - 1] == 0) break;
    }

    report.g21_spec_unconstrained_accept = @as(f64, @floatFromInt(unc_toks)) / @as(f64, @floatFromInt(@max(@as(usize, 1), unc_rounds)));
    report.g21_spec_constrained_accept = @as(f64, @floatFromInt(con_toks)) / @as(f64, @floatFromInt(@max(@as(usize, 1), con_rounds)));
    report.g21_spec_all_valid = all_valid;
}

fn benchM78C23(allocator: std.mem.Allocator, cfg: M78Config, report: *M78Report) !void {
    const chunk_len: usize = 16 * 1024;
    const json_buf = try allocator.alloc(u8, chunk_len);
    defer allocator.free(json_buf);
    const bpe_buf = try allocator.alloc(u8, chunk_len);
    defer allocator.free(bpe_buf);

    for (0..chunk_len) |i| {
        const m = i % 128;
        json_buf[i] = if (m == 126) '"' else if (m == 127) '\\' else 'a' + @as(u8, @intCast(i % 26));
        bpe_buf[i] = if (m < 88)
            'a' + @as(u8, @intCast(i % 26))
        else if (m < 116)
            "!#$%&()*+,-./:;<=>?@[]^_{|}~"[m - 88]
        else
            ' ';
    }

    const scalarJsonScan = struct {
        fn findSpecial(bytes: []const u8) usize {
            for (bytes, 0..) |b, idx| {
                if (b == '"' or b == '\\' or b < 0x20) return idx;
            }
            return bytes.len;
        }
    }.findSpecial;

    // Verify exact parity including short tails (< 16 B) across JSON NEON and BPE PreTokenIterator.
    var parity_ok = true;
    for ([_]usize{ 0, 7, 15, 63, 128, chunk_len }) |sub_end| {
        var cur: usize = 0;
        while (cur < sub_end) {
            const s1 = scalarJsonScan(json_buf[cur..sub_end]);
            const n1 = server_mod.neonFindJsonStringSpecial(json_buf[cur..sub_end]);
            if (s1 != n1) parity_ok = false;
            cur += n1 + 1;
        }
        cur = 0;
        var it_p = tokenizer.PreTokenIterator.initWithKind(bpe_buf[0..sub_end], .qwen);
        while (cur < sub_end) {
            const s_len = tokenizer.matchQwenPreTokenScalarRef(bpe_buf[cur..sub_end]);
            const got = it_p.next() orelse {
                parity_ok = false;
                break;
            };
            if (!std.mem.eql(u8, bpe_buf[cur .. cur + s_len], got)) parity_ok = false;
            cur += s_len;
        }
        if (it_p.next() != null) parity_ok = false;
    }

    const iters: usize = @max(@as(usize, 1), cfg.c23_iters);
    const total_bytes: f64 = @as(f64, @floatFromInt(iters * chunk_len));

    const ts0 = try vmstat.nowNs();
    var acc_s: usize = 0;
    for (0..iters) |_| {
        var pos: usize = 0;
        while (pos < chunk_len) {
            const k = scalarJsonScan(json_buf[pos..]);
            acc_s +%= k;
            pos += k + 1;
        }
    }
    const ts1 = try vmstat.nowNs();
    std.mem.doNotOptimizeAway(acc_s);

    const tn0 = try vmstat.nowNs();
    var acc_n: usize = 0;
    for (0..iters) |_| {
        var pos: usize = 0;
        while (pos < chunk_len) {
            const k = server_mod.neonFindJsonStringSpecial(json_buf[pos..]);
            acc_n +%= k;
            pos += k + 1;
        }
    }
    const tn1 = try vmstat.nowNs();
    std.mem.doNotOptimizeAway(acc_n);

    const bs0 = try vmstat.nowNs();
    var bacc_s: usize = 0;
    for (0..iters) |_| {
        var pos: usize = 0;
        while (pos < chunk_len) {
            const k = tokenizer.matchQwenPreTokenScalarRef(bpe_buf[pos..]);
            bacc_s +%= k;
            pos += @max(@as(usize, 1), k);
        }
    }
    const bs1 = try vmstat.nowNs();
    std.mem.doNotOptimizeAway(bacc_s);

    const bn0 = try vmstat.nowNs();
    var bacc_n: usize = 0;
    for (0..iters) |_| {
        var pit = tokenizer.PreTokenIterator.initWithKind(bpe_buf, .qwen);
        while (pit.next()) |tok_slice| {
            bacc_n +%= tok_slice.len;
        }
    }
    const bn1 = try vmstat.nowNs();
    std.mem.doNotOptimizeAway(bacc_n);

    if (acc_s != acc_n or bacc_s != bacc_n) parity_ok = false;
    report.c23_json_scalar_gbs = total_bytes / @as(f64, @floatFromInt(@max(@as(u64, 1), ts1 -| ts0)));
    report.c23_json_neon_gbs = total_bytes / @as(f64, @floatFromInt(@max(@as(u64, 1), tn1 -| tn0)));
    report.c23_bpe_scalar_gbs = total_bytes / @as(f64, @floatFromInt(@max(@as(u64, 1), bs1 -| bs0)));
    report.c23_bpe_neon_gbs = total_bytes / @as(f64, @floatFromInt(@max(@as(u64, 1), bn1 -| bn0)));
    report.c23_parity_ok = parity_ok;
}

fn benchM78C24(
    allocator: std.mem.Allocator,
    chip: chip_profile_mod.ChipProfile,
    budget: budget_mod.Budget,
    cfg: M78Config,
    report: *M78Report,
) !void {
    const caps = try sme.SmeCaps.probe();
    var disp = try sme.SmeDispatcher.init(allocator, .{ .caps_override = caps, .total_threads = 2 });
    defer disp.deinit();

    const m: usize = 16;
    const n: usize = 512;
    const k: usize = 512;
    const groups = k / sme.GROUP_SIZE;
    const panels = (n + sme.PANEL_COLS - 1) / sme.PANEL_COLS;

    const a_u16 = try allocator.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), m * k);
    defer allocator.free(a_u16);
    for (a_u16, 0..) |*v, i| v.* = quant.f32ToFloatBits(.f16, @as(f32, @floatFromInt((i % 13))) * 0.05);

    const w_bytes = try sme.packedBlobBytes(.q2_affine, n, k);
    const w_packed = try allocator.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), w_bytes);
    defer allocator.free(w_packed);
    const codes = try allocator.alloc(u8, n * k);
    defer allocator.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate((i * 7 + 3) & 3);
    const codebooks = try allocator.alloc([4]f16, panels * groups);
    defer allocator.free(codebooks);
    for (codebooks) |*cb| cb.* = .{ @floatCast(-0.75), @floatCast(-0.25), @floatCast(0.25), @floatCast(0.75) };
    try sme.packQuantLut4Panel64(codes, codebooks, null, n, k, w_packed);

    const out_f32 = try allocator.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m * n);
    defer allocator.free(out_f32);

    const op_m1 = [_]sme.BatchLinearOp{.{
        .weight = .{ .dtype = .q2_affine, .param_kind = .lut4_codebook, .cache_hint = .temporal, .n = n, .k = k, .w_packed = w_packed },
        .a_u16 = a_u16[0..k],
        .out_bytes = std.mem.sliceAsBytes(out_f32[0..n]),
        .m = 1,
    }};
    const op_m16 = [_]sme.BatchLinearOp{.{
        .weight = .{ .dtype = .q2_affine, .param_kind = .lut4_codebook, .cache_hint = .temporal, .n = n, .k = k, .w_packed = w_packed },
        .a_u16 = a_u16,
        .out_bytes = std.mem.sliceAsBytes(out_f32),
        .m = m,
    }};

    const iters: usize = @max(@as(usize, 1), cfg.c24_iters);
    const use_be: ?sme.ExecutionBackend = if (caps.supportsSme2()) .sme2 else .scalar_fallback;

    for (0..3) |_| {
        try disp.evalLinearBatchHoisted(&op_m1, use_be);
        try disp.evalLinearBatchHoisted(&op_m16, use_be);
        try disp.evalLinearBatchHoisted(&op_m16, .scalar_fallback);
    }

    const t1_0 = try vmstat.nowNs();
    for (0..iters) |_| try disp.evalLinearBatchHoisted(&op_m1, use_be);
    const luti2_m1_us = @as(f64, @floatFromInt(try vmstat.nowNs() -| t1_0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);

    const t16_0 = try vmstat.nowNs();
    for (0..iters) |_| try disp.evalLinearBatchHoisted(&op_m16, use_be);
    const luti2_m16_us = @as(f64, @floatFromInt(try vmstat.nowNs() -| t16_0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);

    const ts_0 = try vmstat.nowNs();
    for (0..iters) |_| try disp.evalLinearBatchHoisted(&op_m16, .scalar_fallback);
    const scalar_m16_us = @as(f64, @floatFromInt(try vmstat.nowNs() -| ts_0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);

    // Hoisted multi-LoRA adapters (`<= 4 MiB` L2 cap + C13 bus gate)
    const lora_r: usize = 16;
    const lora_n: usize = 256;
    const lora_k: usize = 256;
    const w_a_b = try sme.packedBlobBytes(.q2_affine, lora_r, lora_k);
    const w_b_b = try sme.packedBlobBytes(.q2_affine, lora_n, sme.GROUP_SIZE);
    const adp_a = try allocator.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), w_a_b);
    defer allocator.free(adp_a);
    const adp_b = try allocator.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), w_b_b);
    defer allocator.free(adp_b);

    const a_codes = try allocator.alloc(u8, lora_r * lora_k);
    defer allocator.free(a_codes);
    @memset(a_codes, 2);
    const a_cbs = try allocator.alloc([4]f16, 1 * (lora_k / sme.GROUP_SIZE));
    defer allocator.free(a_cbs);
    for (a_cbs) |*cb| cb.* = .{ @floatCast(0.0), @floatCast(0.25), @floatCast(0.5), @floatCast(1.0) };
    try sme.packQuantLut4Panel64(a_codes, a_cbs, null, lora_r, lora_k, adp_a);

    const b_codes = try allocator.alloc(u8, lora_n * lora_r);
    defer allocator.free(b_codes);
    @memset(b_codes, 1);
    const b_cbs = try allocator.alloc([4]f16, (lora_n + sme.PANEL_COLS - 1) / sme.PANEL_COLS);
    defer allocator.free(b_cbs);
    for (b_cbs) |*cb| cb.* = .{ @floatCast(0.0), @floatCast(0.25), @floatCast(0.5), @floatCast(1.0) };
    try sme.packStepLoraBQ2Lut4Panel64(b_codes, b_cbs, null, lora_n, lora_r, adp_b);

    const adp = try sme.SmeStepLoraAdapter.fromWeights(
        .{ .dtype = .q2_affine, .param_kind = .lut4_codebook, .cache_hint = .temporal, .n = lora_r, .k = lora_k, .w_packed = adp_a },
        .{ .dtype = .q2_affine, .param_kind = .lut4_codebook, .cache_hint = .temporal, .n = lora_n, .k = sme.GROUP_SIZE, .w_packed = adp_b },
        0.5,
    );
    const adps = [_]sme.SmeStepLoraAdapter{ adp, adp, adp };
    var lora_scratch = try sme.StepLoraScratch.init(4, lora_r, 0, budget);
    defer lora_scratch.deinit();
    var y_lora: [lora_n]f32 = @splat(0.0);
    for (0..2) |_| {
        try sme.SmeStepLoraAdapter.evalMultiAdapterHoisted(&adps, &disp, &lora_scratch, a_u16[0..lora_k], &y_lora, 1, chip, false, null, 0, null);
    }
    const tl0 = try vmstat.nowNs();
    for (0..iters) |_| {
        try sme.SmeStepLoraAdapter.evalMultiAdapterHoisted(&adps, &disp, &lora_scratch, a_u16[0..lora_k], &y_lora, 1, chip, false, null, 0, null);
    }
    const lora_us = @as(f64, @floatFromInt(try vmstat.nowNs() -| tl0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);

    const l2_cap = caps.hotAdapterL2BudgetBytes();
    const gate_ok = (l2_cap <= 4 * 1024 * 1024) and
        (!caps.supportsSme2() or
            (sme.evaluateC13BusGate(caps, chip, l2_cap, true, null, 0) == .sme2_l2_temporal and
                sme.evaluateC13BusGate(caps, chip, l2_cap + 4096, true, 1.02, 0) == .defer_gpu_bus_saturated and
                sme.evaluateC13BusGate(caps, chip, l2_cap + 4096, true, 1.20, 0) == .sme2_streaming_nt));

    const ops_f64: f64 = 2.0 * @as(f64, m) * @as(f64, n) * @as(f64, k);
    report.c24_has_sme2 = caps.supportsSme2();
    report.c24_luti2_m1_us = luti2_m1_us;
    report.c24_luti2_m16_us = luti2_m16_us;
    report.c24_scalar_m16_us = scalar_m16_us;
    report.c24_luti2_m16_gops = if (luti2_m16_us > 0.0) (ops_f64 / (luti2_m16_us * 1e-6)) / 1e9 else 0.0;
    report.c24_hoisted_lora_us = lora_us;
    report.c24_l2_cap_bytes = l2_cap;
    report.c24_bus_gate_ok = gate_ok;
}

fn benchM78G22(allocator: std.mem.Allocator, report: *M78Report) !void {
    const tmp_dir = try graph.makeTestTempDir(allocator, "bench_m78_g22");
    defer {
        graph.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var q4_b = try graph.buildSynthQwen4Bundle(allocator, .{ .num_experts = 8, .top_k = 2 });
    defer q4_b.deinit(allocator);
    q4_b.cfg.qsa_window_size = 0;

    // 1. Zero-overhead text-only fast path (`initTextOnly`).
    var text_m = try graph.GraphModel.loadFromBytes(allocator, q4_b.amf_bytes, q4_b.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
        .startup_canary = false,
    });
    defer text_m.deinit(allocator);

    // 2. Full 3-layer Q4+F16 W20 ViT tower + PatchMerger sidecar with aliased 0B decode scratch.
    const vis_bytes = try graph.buildSynthVisionTowerAmfBytes(allocator, .{
        .num_layers = 3,
        .vis_hidden = 64,
        .vis_intermediate = 128,
        .lm_hidden = q4_b.cfg.hidden_size,
        .merger_hidden = 128,
        .patch_size = 16,
        .t_patch = 2,
        .spatial_merge = 2,
        .q4_qkv = true,
    });
    defer allocator.free(vis_bytes);
    const vis_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "vision.amf" });
    defer allocator.free(vis_path);
    try benchWriteBytesFile(vis_path, vis_bytes);

    var vis_m = try graph.GraphModel.loadFromBytes(allocator, q4_b.amf_bytes, q4_b.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
        .startup_canary = false,
        .vision_amf_path = vis_path,
        .vision_max_patches = 64,
    });
    defer vis_m.deinit(allocator);

    const clip = try metal.VtClip.encodeTestClip(.hevc, 128, 128, 2, 30);
    defer clip.close();
    const dec = try metal.VtDecodeSession.init(vis_m.device, clip, .nv12);
    defer dec.close();
    const f0 = try dec.decodeFrame(clip, 0);
    defer f0.close();
    const f1 = try dec.decodeFrame(clip, 1);
    defer f1.close();

    const prefix = [_]u32{ 1, 5, 9 };
    const suffix = [_]u32{ 11, 14 };
    _ = try vis_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ f0, f1 }, .{ .anyres_mode = .smart_resize });
    const mm = try vis_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ f0, f1 }, .{ .anyres_mode = .smart_resize });

    report.g22_text_fastpath_ok = !text_m.hasVisionTower() and (text_m.visionOwnedWiredBytes() == 0);
    report.g22_aliased_saved_bytes = vis_m.visionAliasedSavedBytes();
    report.g22_owned_wired_bytes = vis_m.visionOwnedWiredBytes();
    report.g22_vit_layers = vis_m.visionTowerConfig().num_layers;
    report.g22_vit_tokens = mm.vision_tokens;
    report.g22_vit_encode_ms = mm.vision_encode_us / 1000.0;
    report.g22_vit_zero_copy = mm.vision_tower_active and mm.all_frames_zero_copy;
}

pub fn runM78WithConfig(allocator: std.mem.Allocator, cfg: M78Config) !M78Report {
    const vm_before = try vmstat.Snapshot.capture();
    const facts = try sysinfo.Facts.read();
    var dev = try metal.Device.open();
    defer dev.close();
    const dev_info = try dev.info();
    const lib = try metal.Library.openEmbedded(dev);
    defer lib.close();
    var compute = try metal.Compute.initWithFrames(dev, 2);
    defer compute.close();

    const profile = chip_profile_mod.ChipProfile.resolve(
        facts,
        dev_info.name(),
        dev_info.appleGpuFamily(),
        cfg.bus_bandwidth_gbs_override,
    );
    const budget = budget_mod.Budget.fromHost(facts, dev_info, .{});

    var gpu_name_buf: [128]u8 = @splat(0);
    const gname = dev_info.name();
    const gname_len = @min(gname.len, gpu_name_buf.len);
    @memcpy(gpu_name_buf[0..gname_len], gname[0..gname_len]);

    var report: M78Report = std.mem.zeroes(M78Report);
    report.chip_profile = profile;
    report.gpu_name_buf = gpu_name_buf;
    report.gpu_name_len = gname_len;
    report.g22_nax_hw_status = if (profile.has_nax) "apple10_active" else "gated_on_spike_s8_apple9_m4_host";

    try benchM78G18Synthetic(allocator, dev, lib, &compute, budget, &report);
    try benchM78G19(dev, lib, &compute, cfg, &report);
    try benchM78G20(dev, lib, &compute, cfg, &report);
    try benchM78G21(allocator, dev, lib, &compute, budget, cfg, &report);
    try benchM78C23(allocator, cfg, &report);
    try benchM78C24(allocator, profile, budget, cfg, &report);
    try benchM78G22(allocator, &report);

    report.qwen3_06b = .{ .present = false, .executed = false, .status = "skipped" };
    report.qwen3_14b = .{ .present = false, .executed = false, .status = "skipped" };
    report.qwen3_30b = .{ .present = false, .executed = false, .status = "skipped" };
    if (!cfg.skip_real_checkpoints) {
        var amf_buf: [std.fs.max_path_bytes]u8 = undefined;
        var cfg_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (paths.resolveModelsDir(cfg.models_dir)) |models_root| {
            report.qwen3_06b = runOptionalRealCheckpointM78G18(
                allocator,
                try paths.joinPathZ(&amf_buf, models_root, "amf/qwen3-0.6b-bf16.amf"),
                try paths.joinPathZ(&cfg_buf, models_root, "Qwen3-0.6B/config.json"),
            );
            report.qwen3_14b = runOptionalRealCheckpointM78G18(
                allocator,
                try paths.joinPathZ(&amf_buf, models_root, "amf/qwen3-14b-4bit.amf"),
                try paths.joinPathZ(&cfg_buf, models_root, "Qwen3-14B-4bit/config.json"),
            );
            report.qwen3_30b = runOptionalRealCheckpointM78G18(
                allocator,
                try paths.joinPathZ(&amf_buf, models_root, "amf/qwen3-30b-a3b-3bit.amf"),
                try paths.joinPathZ(&cfg_buf, models_root, "Qwen3-30B-A3B-3bit/config.json"),
            );
        } else {
            report.qwen3_06b = .{ .present = false, .executed = false, .status = "absent" };
            report.qwen3_14b = .{ .present = false, .executed = false, .status = "absent" };
            report.qwen3_30b = .{ .present = false, .executed = false, .status = "absent" };
        }
    }

    report.vm_before = vm_before;
    report.vm_after = try vmstat.Snapshot.capture();
    const m78_swap_policy: vmstat.SwapPolicy = if (report.qwen3_06b.executed or report.qwen3_14b.executed or report.qwen3_30b.executed)
        .host_strict
    else
        cfg.swap_policy;
    try vmstat.checkSwap(report.vm_before, report.vm_after, m78_swap_policy);
    return report;
}

pub fn runM78(allocator: std.mem.Allocator) !M78Report {
    return runM78WithConfig(allocator, .{});
}

test "runM78WithConfig verifies G18-G22 and C23-C24 M7.8 benchmark tracks with zero swapouts" {
    const gpa = std.testing.allocator;
    const report = try runM78WithConfig(gpa, .{
        .warmup_iters = 1,
        .measure_iters = 2,
        .c23_iters = 32,
        .c24_iters = 2,
        .g21_vocab_size = 32_768,
        .g21_iters = 2,
        .skip_real_checkpoints = true,
    });

    try std.testing.expect(report.g18_canary_ok);
    try std.testing.expect(std.math.isFinite(report.g18_canary_warm_us) and report.g18_canary_warm_us > 0.0);
    try std.testing.expect(report.g18_mixed_gsq_guard_ok);
    try std.testing.expect(report.g18_synth_parity_ok);
    try std.testing.expect(report.g19_guard_ok);
    try std.testing.expect(report.g19_parity_ok);
    try std.testing.expect(report.g20_guard_ok);
    try std.testing.expect(report.g20_parity_ok);
    try std.testing.expect(report.g21_greedy_us > 0.0);
    try std.testing.expect(report.g21_spec_all_valid);
    try std.testing.expect(report.c23_parity_ok);
    try std.testing.expect(report.c24_bus_gate_ok);
    try std.testing.expect(report.g22_text_fastpath_ok);
    try std.testing.expect(report.g22_aliased_saved_bytes > 0);
    try std.testing.expectEqual(@as(usize, 0), report.g22_owned_wired_bytes);
    try std.testing.expect(report.g22_vit_zero_copy);
    try vmstat.checkProcessNoSwap(report.vm_before, report.vm_after);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try report.write(&aw.writer);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "bench.m78.g18.canary") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "bench.m78.g22.vit_tower") != null);
}

test "M9.13 GraphDecodeBenchResult.write and DecodeBenchResult.write emit cold and phase telemetry" {
    const gpa = std.testing.allocator;
    const cold_stats: qwen3.ColdExpertStats = .{
        .total_cold_experts = 64,
        .slot_count = 32,
        .io_backend = .ecore_pread,
        .ane_predictor_active = true,
        .ane_predictor_uses_ne = true,
        .ane_predictor_compile_ms = 5.0,
        .cache_telemetry = .{
            .unused_prefetched_experts = 4,
            .unused_prefetched_resident = 2,
            .acquire_wall_ns = 3100,
        },
    };

    var g_aw: std.Io.Writer.Allocating = .init(gpa);
    defer g_aw.deinit();
    const g_res: GraphDecodeBenchResult = .{
        .attention_summary = "gqa",
        .ffn_label = "moe",
        .residual_label = "norm",
        .loop_label = "fixed",
        .measured_layers = 1,
        .effective_loops = 1,
        .seq_len = 8,
        .decode_steps = 4,
        .shard_count = 1,
        .wired_bytes = 1024 * 1024,
        .load_ms = 1.0,
        .prefill_ms = 2.0,
        .decode_ns = 4_000_000,
        .bytes_per_tok = 1024,
        .loop_isolation = .{},
        .ple_stats = .{ .nvme_reads = 9, .cache_hits = 15 },
        .decode_phase_timings = .{
            .flush_frame_ns = 11_000,
            .flush_frame_count = 2,
            .prepare_ple_ns = 22_000,
            .prepare_ple_count = 3,
            .acquire_cold_ns = 33_000,
            .acquire_cold_count = 4,
            .drain_ane_ns = 4_400,
            .drain_ane_count = 5,
            .early_ple_frame_commits = 1,
            .two_stage_moe_overlaps = 3,
            .two_stage_moe_wait_ns = 12_500,
        },
        .cold_stats = cold_stats,
        .heap_delta = std.mem.zeroes(vmstat.HeapDelta),
        .swapouts_delta = 0,
        .pageouts_delta = 0,
    };
    try g_res.write(&g_aw.writer);
    const g_txt = g_aw.written();
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.ple_nvme_reads       9\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.ple_cache_hits       15\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.cold_unused_prefetched_resident 2\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.cold_acquire_wall_us 3.1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.phase.flush_frame_us          11.0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.phase.drain_ane_overlapped    0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.phase.ane_bypass_layers       0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.phase.early_ple_frame_commits 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.phase.two_stage_moe_overlaps  3\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, g_txt, "graph_bench.phase.two_stage_moe_wait_us   12.5\n") != null);

    var d_aw: std.Io.Writer.Allocating = .init(gpa);
    defer d_aw.deinit();
    var label_buf: [64]u8 = @splat(0);
    @memcpy(label_buf[0..4], "test");
    const d_res: DecodeBenchResult = .{
        .label_buf = label_buf,
        .label_len = 4,
        .arch = .qwen3_moe,
        .quant_bits = .q4,
        .measured_layers = 1,
        .scale_layers = 1,
        .seq_len = 8,
        .decode_steps = 4,
        .shard_count = 1,
        .wired_bytes = 1024 * 1024,
        .load_ms = 1.0,
        .full_step_ns = 4_000_000,
        .layers_only_ns = 3_000_000,
        .measured_bytes_per_tok = 1024,
        .extrapolated_bytes_per_tok = 1024,
        .cold_stats = cold_stats,
        .heap_delta = std.mem.zeroes(vmstat.HeapDelta),
        .swapouts_delta = 0,
        .pageouts_delta = 0,
    };
    try d_res.write(&d_aw.writer);
    const d_txt = d_aw.written();
    try std.testing.expect(std.mem.indexOf(u8, d_txt, "decode_bench.cold_unused_prefetched_resident 2\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, d_txt, "decode_bench.cold_acquire_wall_us 3.1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, d_txt, "decode_bench.bus_denominators    spec=120.0 GB/s, empirical_stream=100.0 GB/s\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, d_txt, "decode_bench.measured_bus_pct    ") != null);
    try std.testing.expect(std.mem.indexOf(u8, d_txt, "decode_bench.scaled_bus_pct      ") != null);
}

test "M9.15 GraphDecodeBenchOptions defaults, A/B toggles, and two-stage MoE phase telemetry" {
    const alloc = std.testing.allocator;
    const def_opts: GraphDecodeBenchOptions = .{};
    try std.testing.expect(def_opts.enable_two_stage_moe_overlap);
    try std.testing.expect(def_opts.enable_g18_fusion);

    const tmp_dir = try graph.makeTestTempDir(alloc, "m915_bench_ab");
    defer {
        graph.removeTestDir(alloc, tmp_dir);
        alloc.free(tmp_dir);
    }

    var bundle = try graph.buildSynthQwen4Bundle(alloc, .{
        .num_experts = 8,
        .top_k = 4,
        .cold_experts_per_layer = 4,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(alloc);
    const amf_path = bundle.amf_file_path.?;

    // Default `enable_two_stage_moe_overlap = true` + `enable_g18_fusion = true` engages two-stage MoE overlap.
    const res_on = try runGraphDecodeBenchFromFile(alloc, amf_path, bundle.cfg, .{
        .prefill_tokens = 4,
        .decode_steps = 4,
        .warmup_steps = 1,
        .max_seq_len = 32,
        .cold_slot_count = 4,
        .enable_ane_predictor = false,
    });
    try std.testing.expect(res_on.decode_phase_timings.two_stage_moe_overlaps > 0);

    var on_aw: std.Io.Writer.Allocating = .init(alloc);
    defer on_aw.deinit();
    try res_on.write(&on_aw.writer);
    try std.testing.expect(std.mem.indexOf(u8, on_aw.written(), "graph_bench.phase.two_stage_moe_overlaps  ") != null);
    try std.testing.expect(std.mem.indexOf(u8, on_aw.written(), "graph_bench.phase.two_stage_moe_wait_us   ") != null);

    // Explicitly disabling `enable_two_stage_moe_overlap` and `enable_g18_fusion` yields 0 two-stage overlaps.
    const res_off = try runGraphDecodeBenchFromFile(alloc, amf_path, bundle.cfg, .{
        .prefill_tokens = 4,
        .decode_steps = 4,
        .warmup_steps = 1,
        .max_seq_len = 32,
        .cold_slot_count = 4,
        .enable_ane_predictor = false,
        .enable_two_stage_moe_overlap = false,
        .enable_g18_fusion = false,
    });
    try std.testing.expectEqual(@as(u64, 0), res_off.decode_phase_timings.two_stage_moe_overlaps);
    try std.testing.expectEqual(@as(u64, 0), res_off.decode_phase_timings.two_stage_moe_wait_ns);
}

test {
    _ = m81;
    _ = m82;
    _ = m825;
}
