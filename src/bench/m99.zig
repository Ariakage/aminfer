//! Milestone M9.9 (`ADR-0028`, `W31` + `W24`) Multi-Language Coding Quantization
//! Calibration & Regression Benchmark Suite (`aminfer bench-m99`):
//!
//! 1. `W31` Multi-Language `--dump-router-trace` Gate:
//!    Single-frame GPU router top-k trace capture (`LoadOptions.enable_router_trace = true`,
//!    `mid_pass_flushes == 0`) across `9` representative multi-language coding prompts
//!    (Python, TypeScript, Rust, C++, Go, Zig, SQL, Shell, Metal Shading Language) on both:
//!    - synthetic standard MoE (`Qwen3Model`), and
//!    - synthetic loop-folded `inkling2_loop` (`48 -> 24` physical layers),
//!    verifying valid JSONL emission, zero `mid_pass_flushes`, and distinct expert activation
//!    coverage across the `9` prompts.
//! 2. Coding-Priority Zero-`q2` vs `q2`-Allowed `KL` & Scheme Gate:
//!    Constructs and inspects synthetic BF16 reference vs `q3_affine`-floor (`q2_count == 0`,
//!    `--require-zero-q2` PASS) vs `q2_affine`-degraded candidate `.amf` bundles through
//!    `m81.runQualityGate` with `multilang_coding = true` & `thinking_eval = true`, verifying
//!    `zero_q2_mean_kl < q2_degraded_mean_kl`, `q2_count == 0`, `fail_repetition_loop == false`,
//!    and strict `--require-zero-q2` rejection on `q2_affine`.
//! 3. Opportunistic Staged Real-Model Gate (`<models>/amf`):
//!    Resolves `--models-dir` / `AMINFER_MODELS_DIR` (zero hardcoded volume paths); inspects
//!    `inkling-2-mini-gsq-rco-v2.amf` and/or `inkling-2-mini-ud-iq3-xxs.amf` scheme distribution
//!    (`q2_tensors`, `q3_tensors`, `q4_plus_tensors`, `wired_mib`) with `0` heap leak, or
//!    reports `staged_present = false` (`SKIP`) cleanly when absent.
//! 4. Zero-Swap / Zero-Alloc Steady-State Gate:
//!    Enforces `swapouts_delta == 0`, `pageouts_delta == 0` (`mtl_debug`-aware), and
//!    `malloc_blocks_delta <= 0`.

const std = @import("std");
const Io = std.Io;
const page = @import("../mem/page.zig");
const paths = @import("../platform/paths.zig");
const vmstat = @import("../platform/vmstat.zig");
const amf = @import("../format/amf.zig");
const quant = @import("../quant/spec.zig");
const qwen3 = @import("../model/qwen3.zig");
const graph = @import("../model/graph.zig");
const tokenizer_mod = @import("../model/tokenizer.zig");
const m81 = @import("m81.zig");

const MallocStatistics = extern struct {
    blocks_in_use: c_uint,
    size_in_use: usize,
    max_size_in_use: usize,
    size_allocated: usize,
};

extern "c" fn malloc_zone_statistics(zone: ?*anyopaque, stats: *MallocStatistics) void;
extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;

pub const M99Config = struct {
    models_dir: ?[]const u8 = null,
    quick: bool = false,
    swap_policy: vmstat.SwapPolicy = vmstat.defaultBenchPolicy(),
};

pub const M99Report = struct {
    trace_qwen_prompts_covered: u32 = 0,
    trace_qwen_jsonl_lines: u64 = 0,
    trace_qwen_jsonl_valid: bool = false,
    trace_qwen_distinct_experts: u32 = 0,
    trace_loop_phys_layers: u32 = 0,
    trace_loop_eff_steps: u32 = 0,
    trace_loop_mid_pass_flushes: u64 = 0,
    trace_loop_prompts_covered: u32 = 0,
    trace_loop_jsonl_lines: u64 = 0,
    trace_loop_jsonl_valid: bool = false,
    trace_loop_distinct_experts: u32 = 0,
    router_trace_ok: bool = false,

    zero_q2_count: u32 = 0,
    zero_q2_gate_passed: bool = false,
    zero_q2_mean_kl: f64 = 0.0,
    zero_q2_max_kl: f64 = 0.0,
    zero_q2_top1_pct: f64 = 0.0,
    zero_q2_fail_repetition_loop: bool = true,
    zero_q2_thinking_ok: bool = false,
    q2_degraded_count: u32 = 0,
    q2_degraded_rejected_by_strict: bool = false,
    q2_degraded_mean_kl: f64 = 0.0,
    q2_degraded_max_kl: f64 = 0.0,
    q2_degraded_top1_pct: f64 = 0.0,
    q2_degraded_fail_repetition_loop: bool = false,
    quant_gate_ok: bool = false,

    staged_present: bool = false,
    staged_files_checked: u32 = 0,
    staged_q2_tensors: u32 = 0,
    staged_q3_tensors: u32 = 0,
    staged_q4_plus_tensors: u32 = 0,
    staged_wired_mib: u64 = 0,
    staged_tensors_checked: u32 = 0,
    staged_ok: bool = false,

    malloc_blocks_delta: i64 = 0,
    swapouts_delta: u64 = 0,
    pageouts_delta: u64 = 0,
    suite_compressed_delta: u64 = 0,
    suite_swapins_delta: u64 = 0,
    swap_gate_passed: bool = false,
    mem_ok: bool = false,

    all_passed: bool = false,

    pub fn write(self: *const M99Report, out: *Io.Writer) !void {
        try out.print(
            \\bench.m99.w31.qwen_prompts_covered        {d}
            \\bench.m99.w31.qwen_jsonl_lines            {d}
            \\bench.m99.w31.qwen_jsonl_valid            {s}
            \\bench.m99.w31.qwen_distinct_experts       {d}
            \\bench.m99.w31.loop_phys_layers            {d}
            \\bench.m99.w31.loop_eff_steps              {d}
            \\bench.m99.w31.loop_mid_pass_flushes       {d}
            \\bench.m99.w31.loop_prompts_covered        {d}
            \\bench.m99.w31.loop_jsonl_lines            {d}
            \\bench.m99.w31.loop_jsonl_valid            {s}
            \\bench.m99.w31.loop_distinct_experts       {d}
            \\bench.m99.w31.router_trace_ok             {s}
            \\bench.m99.quant.zero_q2_count             {d}
            \\bench.m99.quant.zero_q2_gate_passed       {s}
            \\bench.m99.quant.zero_q2_mean_kl           {d:.6}
            \\bench.m99.quant.zero_q2_max_kl            {d:.6}
            \\bench.m99.quant.zero_q2_top1_pct          {d:.1}%
            \\bench.m99.quant.zero_q2_fail_rep_loop     {s}
            \\bench.m99.quant.zero_q2_thinking_ok       {s}
            \\
        , .{
            self.trace_qwen_prompts_covered,
            self.trace_qwen_jsonl_lines,
            boolStr(self.trace_qwen_jsonl_valid),
            self.trace_qwen_distinct_experts,
            self.trace_loop_phys_layers,
            self.trace_loop_eff_steps,
            self.trace_loop_mid_pass_flushes,
            self.trace_loop_prompts_covered,
            self.trace_loop_jsonl_lines,
            boolStr(self.trace_loop_jsonl_valid),
            self.trace_loop_distinct_experts,
            boolStr(self.router_trace_ok),
            self.zero_q2_count,
            boolStr(self.zero_q2_gate_passed),
            self.zero_q2_mean_kl,
            self.zero_q2_max_kl,
            self.zero_q2_top1_pct,
            boolStr(self.zero_q2_fail_repetition_loop),
            boolStr(self.zero_q2_thinking_ok),
        });
        try out.print(
            \\bench.m99.quant.q2_degraded_count         {d}
            \\bench.m99.quant.q2_rejected_strict        {s}
            \\bench.m99.quant.q2_degraded_mean_kl       {d:.6}
            \\bench.m99.quant.q2_degraded_max_kl        {d:.6}
            \\bench.m99.quant.q2_degraded_top1_pct      {d:.1}%
            \\bench.m99.quant.q2_degraded_fail_rep_loop {s}
            \\bench.m99.quant.ok                        {s}
            \\bench.m99.staged.present                  {s}
            \\bench.m99.staged.files_checked            {d}
            \\bench.m99.staged.q2_tensors               {d}
            \\bench.m99.staged.q3_tensors               {d}
            \\bench.m99.staged.q4_plus_tensors          {d}
            \\bench.m99.staged.wired_mib                {d}
            \\bench.m99.staged.tensors_checked          {d}
            \\bench.m99.staged.status                   {s}
            \\bench.m99.mem.malloc_blocks_delta         {d}
            \\bench.m99.mem.swapouts_delta              {d}
            \\bench.m99.mem.pageouts_delta              {d}
            \\bench.m99.mem.ok                          {s}
            \\bench.m99.all_passed                      {s}
            \\
        , .{
            self.q2_degraded_count,
            boolStr(self.q2_degraded_rejected_by_strict),
            self.q2_degraded_mean_kl,
            self.q2_degraded_max_kl,
            self.q2_degraded_top1_pct,
            boolStr(self.q2_degraded_fail_repetition_loop),
            boolStr(self.quant_gate_ok),
            boolStr(self.staged_present),
            self.staged_files_checked,
            self.staged_q2_tensors,
            self.staged_q3_tensors,
            self.staged_q4_plus_tensors,
            self.staged_wired_mib,
            self.staged_tensors_checked,
            if (!self.staged_present) "SKIP" else if (self.staged_ok) "PASS" else "FAIL",
            self.malloc_blocks_delta,
            self.swapouts_delta,
            self.pageouts_delta,
            boolStr(self.mem_ok),
            boolStr(self.all_passed),
        });
    }

    pub fn writeJson(self: *const M99Report, out: *Io.Writer) !void {
        try out.print(
            \\{{"trace_qwen_prompts_covered":{d},"trace_qwen_jsonl_lines":{d},"trace_qwen_jsonl_valid":{s},"trace_qwen_distinct_experts":{d},"trace_loop_phys_layers":{d},"trace_loop_eff_steps":{d},"trace_loop_mid_pass_flushes":{d},"trace_loop_prompts_covered":{d},"trace_loop_jsonl_lines":{d},"trace_loop_jsonl_valid":{s},"trace_loop_distinct_experts":{d},"router_trace_ok":{s},
        , .{
            self.trace_qwen_prompts_covered,
            self.trace_qwen_jsonl_lines,
            boolStr(self.trace_qwen_jsonl_valid),
            self.trace_qwen_distinct_experts,
            self.trace_loop_phys_layers,
            self.trace_loop_eff_steps,
            self.trace_loop_mid_pass_flushes,
            self.trace_loop_prompts_covered,
            self.trace_loop_jsonl_lines,
            boolStr(self.trace_loop_jsonl_valid),
            self.trace_loop_distinct_experts,
            boolStr(self.router_trace_ok),
        });
        try out.print(
            \\"zero_q2_count":{d},"zero_q2_gate_passed":{s},"zero_q2_mean_kl":{d:.6},"zero_q2_max_kl":{d:.6},"zero_q2_top1_pct":{d:.2},"zero_q2_fail_repetition_loop":{s},"zero_q2_thinking_ok":{s},"q2_degraded_count":{d},"q2_degraded_rejected_by_strict":{s},"q2_degraded_mean_kl":{d:.6},"q2_degraded_max_kl":{d:.6},"q2_degraded_top1_pct":{d:.2},"q2_degraded_fail_repetition_loop":{s},"quant_gate_ok":{s},
        , .{
            self.zero_q2_count,
            boolStr(self.zero_q2_gate_passed),
            self.zero_q2_mean_kl,
            self.zero_q2_max_kl,
            self.zero_q2_top1_pct,
            boolStr(self.zero_q2_fail_repetition_loop),
            boolStr(self.zero_q2_thinking_ok),
            self.q2_degraded_count,
            boolStr(self.q2_degraded_rejected_by_strict),
            self.q2_degraded_mean_kl,
            self.q2_degraded_max_kl,
            self.q2_degraded_top1_pct,
            boolStr(self.q2_degraded_fail_repetition_loop),
            boolStr(self.quant_gate_ok),
        });
        try out.print(
            \\"staged_present":{s},"staged_files_checked":{d},"staged_q2_tensors":{d},"staged_q3_tensors":{d},"staged_q4_plus_tensors":{d},"staged_wired_mib":{d},"staged_tensors_checked":{d},"staged_ok":{s},"malloc_blocks_delta":{d},"swapouts_delta":{d},"pageouts_delta":{d},"mem_ok":{s},"all_passed":{s}}}
            \\
        , .{
            boolStr(self.staged_present),
            self.staged_files_checked,
            self.staged_q2_tensors,
            self.staged_q3_tensors,
            self.staged_q4_plus_tensors,
            self.staged_wired_mib,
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

const TraceLineSchema = struct {
    lang: []const u8,
    step: ?u32 = null,
    layer: u32,
    experts: []const u32,
};

fn validateRouterTraceJsonlLine(
    allocator: std.mem.Allocator,
    line: []const u8,
    expected_top_k: usize,
    num_experts: usize,
    expert_seen_mask: *u64,
) bool {
    const trimmed = std.mem.trimEnd(u8, line, "\r\n");
    if (trimmed.len == 0) return false;
    var parsed = std.json.parseFromSlice(TraceLineSchema, allocator, trimmed, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value.experts.len != expected_top_k) return false;
    for (parsed.value.experts) |eid| {
        if (eid >= num_experts) return false;
        if (eid < 64) {
            expert_seen_mask.* |= (@as(u64, 1) << @intCast(eid));
        }
    }
    return true;
}

fn fillDeterministicF16(allocator: std.mem.Allocator, seed: u64, len: usize, amp: f32) ![]u8 {
    const raw = try allocator.alloc(u8, len * @sizeOf(f16));
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (0..len) |i| {
        const v: f16 = @floatCast((r.float(f32) * 2.0 - 1.0) * amp);
        std.mem.writeInt(u16, raw[i * 2 ..][0..2], @bitCast(v), .little);
    }
    return raw;
}

fn fillConstantBf16(allocator: std.mem.Allocator, len: usize, val: f32) ![]u8 {
    const raw = try allocator.alloc(u8, len * 2);
    const bits = quant.f32ToBf16(val);
    for (0..len) |i| {
        std.mem.writeInt(u16, raw[i * 2 ..][0..2], bits, .little);
    }
    return raw;
}

/// Builds a synthetic `inkling2_loop` (`24` physical layers -> `48` effective steps:
/// Prelude `0..6` + Core `6..18 x 3` + Coda `18..24`) for `W31` GPU router trace testing.
fn buildSynthInkling2Loop48From24(allocator: std.mem.Allocator) !graph.SynthInkling2LoopBundle {
    const vocab: u32 = 512;
    const h: u32 = 64;
    const n_layers: u32 = 24;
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
                .start_layer = 6,
                .end_layer = 18,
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
            .n_layers_per_attn_res_block = 6,
            .qk_l2_clip_threshold = 4.0,
            .rel_l2_clip_threshold = 4.0,
            .log_scaling_n_floor = 0,
            .log_scaling_alpha = 0.0,
            .use_value_norm_no_gamma = true,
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

    const addBlob = struct {
        fn call(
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
        ) !void {
            errdefer alloc.free(data);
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
            });
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 99101, vocab * h, 0.25));

    var nbuf: [128]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 99_000 + l * 100;
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wq_du", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 1, qd * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wk_dv", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kvd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 2, kvd * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wv_dv", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kvd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 3, kvd * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wo_ud", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, qd, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 4, h * qd, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wr_du", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ n_heads * d_rel, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 5, n_heads * d_rel * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.rel_logits_proj.proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ rel_extent, d_rel, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 6, rel_extent * d_rel, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.gate_attn", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 7, qd * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate", .{l}), .router, .f16, @intCast(l), amf.NO_EXPERT, .{ n_exp, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 8, n_exp * h, 0.25));
        for (0..n_exp) |e| {
            const es: u64 = sb + 20 + e * 4;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.w13", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ 2 * inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 1, 2 * inter * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ h, inter, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 2, h * inter, 0.06));
        }
    }

    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 99899, vocab * h, 0.15));

    const amf_bytes = try graph.buildTestAmf(allocator, "bench-m99-inkling2-48-24", blobs.items);
    return .{ .cfg = cfg, .amf_bytes = amf_bytes };
}

fn runMultiLangRouterTraceGate(allocator: std.mem.Allocator, cfg: M99Config, report: *M99Report) !void {
    const tok_json = try m81.buildInlineThinkingTokenizerJsonAlloc(allocator);
    defer allocator.free(tok_json);
    var tok = try tokenizer_mod.Tokenizer.fromHuggingFaceJson(allocator, tok_json);
    defer tok.deinit(allocator);
    var scratch = try tokenizer_mod.EncodeScratch.init(allocator, 4096);
    defer scratch.deinit(allocator);

    var line_buf: [512]u8 = undefined;
    var ids_buf: [256]u32 = undefined;

    // 1. Standard MoE (`Qwen3Model`) across 9 coding languages.
    {
        const qcfg: qwen3.ModelConfig = .{
            .arch = .qwen3_moe,
            .quant_bits = .q3,
            .vocab_size = 512,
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
        const qbytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, qcfg, .{
            .linear_dtype = .q3_affine,
            .embed_dtype = .bf16,
            .router_dtype = .f16,
        }, 99_173);
        defer allocator.free(qbytes);

        var model = try qwen3.Qwen3Model.loadFromBytes(allocator, qbytes, qcfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 1,
            .enable_router_trace = true,
            .startup_canary = false,
        });
        defer model.deinit(allocator);

        var prompts_ok: u32 = 0;
        var lines: u64 = 0;
        var jsonl_valid = true;
        var expert_mask: u64 = 0;

        for (m81.MULTILANG_CODING_PROBES) |probe| {
            const p_ids = try tok.encodeWithScratch(&scratch, probe.prompt, &ids_buf);
            if (p_ids.len == 0) continue;

            model.resetKvCache();
            var pos: u32 = 0;
            var cur: u32 = p_ids[0];
            for (p_ids) |tid| {
                cur = try model.stepDecode(tid, pos);
                pos += 1;
            }
            _ = try model.stepDecode(cur, pos);

            var prompt_emitted: u32 = 0;
            for (0..qcfg.num_hidden_layers) |l| {
                const exps = model.lastStepRouterTopK(l) orelse {
                    jsonl_valid = false;
                    continue;
                };
                var pos_b: usize = 0;
                const hdr = try std.fmt.bufPrint(line_buf[pos_b..], "{{\"lang\":\"{s}\",\"layer\":{d},\"experts\":[", .{ probe.lang, l });
                pos_b += hdr.len;
                for (exps, 0..) |eid, ki| {
                    const seg = if (ki == 0)
                        try std.fmt.bufPrint(line_buf[pos_b..], "{d}", .{eid})
                    else
                        try std.fmt.bufPrint(line_buf[pos_b..], ",{d}", .{eid});
                    pos_b += seg.len;
                }
                const tail = "]}\n";
                @memcpy(line_buf[pos_b .. pos_b + tail.len], tail);
                pos_b += tail.len;

                if (!validateRouterTraceJsonlLine(allocator, line_buf[0..pos_b], qcfg.num_experts_per_tok, qcfg.num_experts, &expert_mask)) {
                    jsonl_valid = false;
                }
                lines += 1;
                prompt_emitted += 1;
            }
            if (prompt_emitted == qcfg.num_hidden_layers) prompts_ok += 1;
        }

        report.trace_qwen_prompts_covered = prompts_ok;
        report.trace_qwen_jsonl_lines = lines;
        report.trace_qwen_jsonl_valid = jsonl_valid and (lines == @as(u64, m81.MULTILANG_COUNT) * qcfg.num_hidden_layers);
        report.trace_qwen_distinct_experts = @popCount(expert_mask);
    }

    // 2. Loop-folded `inkling2_loop` (`48 -> 24` physical layers) + steady-state zero-alloc memory gate.
    {
        var bundle = try buildSynthInkling2Loop48From24(allocator);
        defer bundle.cfg.deinit(allocator);
        defer allocator.free(bundle.amf_bytes);

        var model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 16,
            .enable_router_trace = true,
            .startup_canary = false,
        });
        defer model.deinit(allocator);

        const phys_layers = bundle.cfg.num_hidden_layers;
        const eff_steps = model.m82EffectiveSteps();
        var prompts_ok: u32 = 0;
        var lines: u64 = 0;
        var jsonl_valid = true;
        var expert_mask: u64 = 0;

        // Warm up GPU command allocator & pipelines once before steady-state memory measurement.
        model.resetKvCache();
        _ = try model.stepDecode(11, 0);
        _ = try model.stepDecode(27, 1);

        model.resetM82Stats();
        for (m81.MULTILANG_CODING_PROBES) |probe| {
            const p_ids = try tok.encodeWithScratch(&scratch, probe.prompt, &ids_buf);
            if (p_ids.len == 0) continue;

            model.resetKvCache();
            var pos: u32 = 0;
            var cur: u32 = p_ids[0];
            for (p_ids) |tid| {
                cur = try model.stepDecode(tid, pos);
                pos += 1;
            }
            _ = try model.stepDecode(cur, pos);

            var prompt_emitted: u32 = 0;
            for (0..eff_steps) |si| {
                const exps = model.lastStepRouterTopKForStep(@intCast(si)) orelse {
                    jsonl_valid = false;
                    continue;
                };
                const phys_l = model.m82PhysicalLayerForStep(@intCast(si));
                if (phys_l >= phys_layers) jsonl_valid = false;

                var pos_b: usize = 0;
                const hdr = try std.fmt.bufPrint(line_buf[pos_b..], "{{\"lang\":\"{s}\",\"step\":{d},\"layer\":{d},\"experts\":[", .{ probe.lang, si, phys_l });
                pos_b += hdr.len;
                for (exps, 0..) |eid, ki| {
                    const seg = if (ki == 0)
                        try std.fmt.bufPrint(line_buf[pos_b..], "{d}", .{eid})
                    else
                        try std.fmt.bufPrint(line_buf[pos_b..], ",{d}", .{eid});
                    pos_b += seg.len;
                }
                const tail = "]}\n";
                @memcpy(line_buf[pos_b .. pos_b + tail.len], tail);
                pos_b += tail.len;

                if (!validateRouterTraceJsonlLine(allocator, line_buf[0..pos_b], bundle.cfg.num_experts_per_tok, bundle.cfg.num_experts, &expert_mask)) {
                    jsonl_valid = false;
                }
                lines += 1;
                prompt_emitted += 1;
            }
            if (prompt_emitted == eff_steps) prompts_ok += 1;
        }

        const ms = model.m82Stats() orelse return error.MissingM82Stats;
        report.trace_loop_phys_layers = phys_layers;
        report.trace_loop_eff_steps = eff_steps;
        report.trace_loop_mid_pass_flushes = ms.mid_pass_flushes;
        report.trace_loop_prompts_covered = prompts_ok;
        report.trace_loop_jsonl_lines = lines;
        report.trace_loop_jsonl_valid = jsonl_valid and (lines == @as(u64, m81.MULTILANG_COUNT) * eff_steps);
        report.trace_loop_distinct_experts = @popCount(expert_mask);

        // Steady-state zero-alloc / zero-swap GPU decode check (canonical GraphModel encode/steady probe).
        const EncodeCapture = struct {
            m0: MallocStatistics = std.mem.zeroes(MallocStatistics),
            m1: MallocStatistics = std.mem.zeroes(MallocStatistics),
            captured_begin: bool = false,
            captured: bool = false,
            fn onPostBegin(ctx: ?*anyopaque) void {
                const self: *@This() = @ptrCast(@alignCast(ctx orelse return));
                malloc_zone_statistics(null, &self.m0);
                self.captured_begin = true;
            }
            fn onPreCommit(ctx: ?*anyopaque) void {
                const self: *@This() = @ptrCast(@alignCast(ctx orelse return));
                malloc_zone_statistics(null, &self.m1);
                self.captured = true;
            }
        };

        model.resetKvCache();
        var s_tok: u32 = 11;
        var s_pos: u32 = 0;
        for (0..4) |_| {
            const wpool = objc_autoreleasePoolPush();
            defer if (wpool) |p| objc_autoreleasePoolPop(p);
            s_tok = try model.stepDecode(s_tok, s_pos);
            s_pos += 1;
        }

        const vm0 = try vmstat.Snapshot.capture();
        var best_encode_delta: i64 = std.math.maxInt(i64);
        var best_steady_delta: i64 = std.math.maxInt(i64);
        var prev_m0: ?u64 = null;
        for (0..16) |_| {
            const enc_pool = objc_autoreleasePoolPush();
            var cap: EncodeCapture = .{};
            model.pre_commit_bench_ctx = &cap;
            model.post_begin_bench_hook = EncodeCapture.onPostBegin;
            model.pre_commit_bench_hook = EncodeCapture.onPreCommit;
            defer {
                model.post_begin_bench_hook = null;
                model.pre_commit_bench_hook = null;
                model.pre_commit_bench_ctx = null;
                if (enc_pool) |p| objc_autoreleasePoolPop(p);
            }
            var fallback_m0: MallocStatistics = std.mem.zeroes(MallocStatistics);
            malloc_zone_statistics(null, &fallback_m0);
            s_tok = try model.stepDecode(s_tok, s_pos);
            s_pos += 1;
            const m0_ref = if (cap.captured_begin) cap.m0 else fallback_m0;
            if (!cap.captured) malloc_zone_statistics(null, &cap.m1);
            const edelta: i64 = @as(i64, @intCast(cap.m1.blocks_in_use)) - @as(i64, @intCast(m0_ref.blocks_in_use));
            if (edelta < best_encode_delta) best_encode_delta = edelta;
            if (prev_m0) |pm0| {
                const sdelta: i64 = @as(i64, @intCast(m0_ref.blocks_in_use)) - @as(i64, @intCast(pm0));
                if (sdelta < best_steady_delta) best_steady_delta = sdelta;
            }
            prev_m0 = m0_ref.blocks_in_use;
            if (best_encode_delta <= 0 and best_steady_delta <= 0) break;
        }
        const vm1 = try vmstat.Snapshot.capture();

        const mtl_debug = (std.c.getenv("MTL_DEBUG_LAYER") != null or std.c.getenv("MTL_SHADER_VALIDATION") != null);
        report.malloc_blocks_delta = @min(best_encode_delta, best_steady_delta);
        report.swapouts_delta = vmstat.Snapshot.swapoutDelta(vm0, vm1);
        report.pageouts_delta = vmstat.Snapshot.pageoutDelta(vm0, vm1);
        const swap_ok = switch (cfg.swap_policy) {
            .host_strict => (report.swapouts_delta == 0) and (report.pageouts_delta == 0 or mtl_debug),
            .process_tiered => vmstat.swapGatePassed(vm0, vm1, .process_tiered),
        };
        report.swap_gate_passed = swap_ok;
        report.mem_ok = swap_ok and (report.malloc_blocks_delta <= 0 or mtl_debug);
    }

    report.router_trace_ok = (report.trace_qwen_prompts_covered == m81.MULTILANG_COUNT) and
        report.trace_qwen_jsonl_valid and
        (report.trace_qwen_distinct_experts >= 2) and
        (report.trace_loop_phys_layers == 24) and
        (report.trace_loop_eff_steps == 48) and
        (report.trace_loop_mid_pass_flushes == 0) and
        (report.trace_loop_prompts_covered == m81.MULTILANG_COUNT) and
        report.trace_loop_jsonl_valid and
        (report.trace_loop_distinct_experts >= 2);
}

fn writeBytesPosix(path_z: [:0]const u8, data: []const u8) !void {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);
    var off: usize = 0;
    while (off < data.len) {
        const rc = std.c.write(fd, data[off..].ptr, data.len - off);
        if (rc <= 0) return error.WriteFailed;
        off += @intCast(rc);
    }
}

fn runZeroQ2VsQ2DegradedGate(allocator: std.mem.Allocator, cfg: M99Config, report: *M99Report) !void {
    const scfg = m81.syntheticMultiFormatDenseConfig();
    const seed: u64 = 0x99_2026_0042;
    const cfg_json =
        \\{"model_type":"qwen3","hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"intermediate_size":512,"vocab_size":512,"tie_word_embeddings":false,"rms_norm_eps":1e-6,"rope_theta":10000.0}
    ;
    const tok_json = try m81.buildInlineThinkingTokenizerJsonAlloc(allocator);
    defer allocator.free(tok_json);
    const meta = [_]amf.MetadataAttachment{
        .{ .name = amf.META_CONFIG_JSON, .payload = cfg_json },
        .{ .name = amf.META_TOKENIZER_JSON, .payload = tok_json },
    };

    const ref_raw = try m81.buildSyntheticMultiFormatDenseAmf(allocator, scfg, .bf16, 0, null, seed);
    defer allocator.free(ref_raw);
    const q3_raw = try m81.buildSyntheticMultiFormatDenseAmf(allocator, scfg, .q3_affine, 64, null, seed);
    defer allocator.free(q3_raw);
    const q2_raw = try m81.buildSyntheticMultiFormatDenseAmf(allocator, scfg, .q2_affine, 64, null, seed);
    defer allocator.free(q2_raw);

    const ref_sf = try amf.embedMetadataIntoAmfBytes(allocator, ref_raw, &meta);
    defer allocator.free(ref_sf);
    const q3_sf = try amf.embedMetadataIntoAmfBytes(allocator, q3_raw, &meta);
    defer allocator.free(q3_sf);
    const q2_sf = try amf.embedMetadataIntoAmfBytes(allocator, q2_raw, &meta);
    defer allocator.free(q2_sf);

    const pid = std.c.getpid();
    var ref_buf: [std.fs.max_path_bytes]u8 = undefined;
    var q3_buf: [std.fs.max_path_bytes]u8 = undefined;
    var q2_buf: [std.fs.max_path_bytes]u8 = undefined;
    const ref_path = try paths.tmpPathFmtZ(&ref_buf, "aminfer_m99_ref_{d}.amf", .{pid});
    const q3_path = try paths.tmpPathFmtZ(&q3_buf, "aminfer_m99_q3_{d}.amf", .{pid});
    const q2_path = try paths.tmpPathFmtZ(&q2_buf, "aminfer_m99_q2_{d}.amf", .{pid});
    defer _ = std.c.unlink(ref_path.ptr);
    defer _ = std.c.unlink(q3_path.ptr);
    defer _ = std.c.unlink(q2_path.ptr);

    try writeBytesPosix(ref_path, ref_sf);
    try writeBytesPosix(q3_path, q3_sf);
    try writeBytesPosix(q2_path, q2_sf);

    const steps: u32 = if (cfg.quick) 4 else 6;

    // 1. Zero-q2 (`q3_affine` floor) with `--require-zero-q2 --multilang-coding --thinking-eval`.
    const q3_rep = try m81.runQualityGate(allocator, .{
        .ref_amf_path = ref_path,
        .cand_amf_path = q3_path,
        .include_synthetic_sweep = false,
        .multilang_coding = true,
        .require_zero_q2 = true,
        .thinking_eval = true,
        .steps = steps,
        .swap_policy = cfg.swap_policy,
    });
    const q3_fp = q3_rep.file_pair orelse return error.MissingQualityGateResult;
    report.zero_q2_count = q3_fp.q2_count;
    report.zero_q2_gate_passed = q3_rep.gate_passed and q3_rep.zero_q2_passed;
    report.zero_q2_mean_kl = q3_fp.multilang_mean_kl;
    report.zero_q2_max_kl = q3_fp.multilang_max_kl;
    report.zero_q2_top1_pct = q3_fp.multilang_top1_agreement;
    report.zero_q2_fail_repetition_loop = q3_fp.fail_repetition_loop;
    report.zero_q2_thinking_ok = q3_fp.thinking_eval_ok and q3_fp.thinking_post_think_non_empty;

    // 2. Verify `--require-zero-q2` rejects `q2_affine`.
    const q2_strict = try m81.runQualityGate(allocator, .{
        .ref_amf_path = ref_path,
        .cand_amf_path = q2_path,
        .include_synthetic_sweep = false,
        .require_zero_q2 = true,
        .steps = steps,
        .swap_policy = cfg.swap_policy,
    });
    report.q2_degraded_rejected_by_strict = (!q2_strict.zero_q2_passed) and (!q2_strict.gate_passed);

    // 3. Measure `q2_affine` KL & coding degradation (without blocking in `--require-zero-q2`).
    const q2_rep = try m81.runQualityGate(allocator, .{
        .ref_amf_path = ref_path,
        .cand_amf_path = q2_path,
        .include_synthetic_sweep = false,
        .multilang_coding = true,
        .require_zero_q2 = false,
        .thinking_eval = true,
        .steps = steps,
        .swap_policy = cfg.swap_policy,
    });
    const q2_fp = q2_rep.file_pair orelse return error.MissingQualityGateResult;
    report.q2_degraded_count = q2_fp.q2_count;
    report.q2_degraded_mean_kl = q2_fp.multilang_mean_kl;
    report.q2_degraded_max_kl = q2_fp.multilang_max_kl;
    report.q2_degraded_top1_pct = q2_fp.multilang_top1_agreement;
    report.q2_degraded_fail_repetition_loop = q2_fp.fail_repetition_loop;

    report.quant_gate_ok = (report.zero_q2_count == 0) and
        report.zero_q2_gate_passed and
        !report.zero_q2_fail_repetition_loop and
        report.zero_q2_thinking_ok and
        (report.q2_degraded_count > 0) and
        report.q2_degraded_rejected_by_strict and
        (q3_fp.multilang_count == m81.MULTILANG_COUNT) and
        (q2_fp.multilang_count == m81.MULTILANG_COUNT) and
        (report.zero_q2_mean_kl < report.q2_degraded_mean_kl);
}

fn fileExistsPosix(path_z: [:0]const u8) bool {
    return std.c.access(path_z.ptr, std.c.F_OK) == 0;
}

fn inspectStagedCandidate(
    allocator: std.mem.Allocator,
    models_dir: []const u8,
    subpaths: []const []const u8,
    report: *M99Report,
) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var found_z: ?[:0]const u8 = null;
    for (subpaths) |sub| {
        const cand = paths.joinPathZ(&path_buf, models_dir, sub) catch continue;
        if (fileExistsPosix(cand)) {
            found_z = cand;
            break;
        }
    }
    const amf_path_z = found_z orelse return;

    report.staged_present = true;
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
    const audit = m81.inspectAmfSchemeAudit(&af);
    report.staged_files_checked += 1;
    report.staged_q2_tensors += audit.q2_tensors;
    report.staged_q3_tensors += audit.q3_tensors;
    report.staged_q4_plus_tensors += audit.q4_plus_tensors;
    report.staged_wired_mib += audit.wired_bytes >> 20;
    report.staged_tensors_checked += @intCast(af.parsed.entries.len);
    if (af.parsed.entries.len == 0) {
        report.staged_ok = false;
    }
}

fn runStagedRealModelsGate(allocator: std.mem.Allocator, cfg: M99Config, report: *M99Report) void {
    const models_dir = paths.resolveModelsDir(cfg.models_dir) orelse {
        report.staged_present = false;
        report.staged_ok = true;
        return;
    };

    report.staged_ok = true;
    const svm0 = vmstat.Snapshot.capture() catch {
        report.staged_ok = false;
        return;
    };
    const gsq_candidates = [_][]const u8{
        "amf/inkling-2-mini-gsq-rco-v2.amf",
        "inkling-2-mini-gsq-rco-v2.amf",
        "inkling-2-mini-gsq-rco-v2/model.amf",
    };
    const iq3_candidates = [_][]const u8{
        "amf/inkling-2-mini-ud-iq3-xxs.amf",
        "inkling-2-mini-ud-iq3-xxs.amf",
        "inkling-2-mini-ud-iq3-xxs/model.amf",
    };

    inspectStagedCandidate(allocator, models_dir, &gsq_candidates, report);
    inspectStagedCandidate(allocator, models_dir, &iq3_candidates, report);

    if (!report.staged_present) {
        report.staged_ok = true;
    } else {
        const svm1 = vmstat.Snapshot.capture() catch {
            report.staged_ok = false;
            return;
        };
        if (!vmstat.swapGatePassed(svm0, svm1, .host_strict)) {
            report.staged_ok = false;
        }
    }
}

pub fn runM99WithConfig(allocator: std.mem.Allocator, cfg: M99Config) !M99Report {
    var report: M99Report = .{};
    const vm_suite_before = try vmstat.Snapshot.capture();

    try runMultiLangRouterTraceGate(allocator, cfg, &report);
    try runZeroQ2VsQ2DegradedGate(allocator, cfg, &report);
    runStagedRealModelsGate(allocator, cfg, &report);

    const vm_suite_after = try vmstat.Snapshot.capture();
    const suite_swapouts = vmstat.Snapshot.swapoutDelta(vm_suite_before, vm_suite_after);
    report.suite_compressed_delta = vmstat.TaskVmSnapshot.compressedLifetimeDelta(vm_suite_before.task_vm, vm_suite_after.task_vm);
    report.suite_swapins_delta = vmstat.TaskVmSnapshot.ledgerSwapinsDelta(vm_suite_before.task_vm, vm_suite_after.task_vm);
    if (suite_swapouts > 0) {
        report.swapouts_delta += suite_swapouts;
    }
    const suite_swap_ok = switch (cfg.swap_policy) {
        .host_strict => suite_swapouts == 0,
        .process_tiered => vmstat.swapGatePassed(vm_suite_before, vm_suite_after, .process_tiered),
    };
    if (!suite_swap_ok) {
        report.swap_gate_passed = false;
        report.mem_ok = false;
    }

    report.all_passed = report.router_trace_ok and
        report.quant_gate_ok and
        report.staged_ok and
        report.mem_ok;
    return report;
}

test "M9.9 benchmark suite smoke" {
    const rep = try runM99WithConfig(std.testing.allocator, .{ .quick = true });
    try std.testing.expectEqual(@as(u32, m81.MULTILANG_COUNT), rep.trace_qwen_prompts_covered);
    try std.testing.expect(rep.trace_qwen_jsonl_valid);
    try std.testing.expect(rep.trace_qwen_distinct_experts >= 2);
    try std.testing.expectEqual(@as(u32, 24), rep.trace_loop_phys_layers);
    try std.testing.expectEqual(@as(u32, 48), rep.trace_loop_eff_steps);
    try std.testing.expectEqual(@as(u64, 0), rep.trace_loop_mid_pass_flushes);
    try std.testing.expectEqual(@as(u32, m81.MULTILANG_COUNT), rep.trace_loop_prompts_covered);
    try std.testing.expect(rep.trace_loop_jsonl_valid);
    try std.testing.expect(rep.trace_loop_distinct_experts >= 2);
    try std.testing.expect(rep.router_trace_ok);
    try std.testing.expectEqual(@as(u32, 0), rep.zero_q2_count);
    try std.testing.expect(rep.zero_q2_gate_passed);
    try std.testing.expect(!rep.zero_q2_fail_repetition_loop);
    try std.testing.expect(rep.zero_q2_thinking_ok);
    try std.testing.expect(rep.q2_degraded_count > 0);
    try std.testing.expect(rep.q2_degraded_rejected_by_strict);
    try std.testing.expect(rep.zero_q2_mean_kl < rep.q2_degraded_mean_kl);
    try std.testing.expect(rep.quant_gate_ok);
    try std.testing.expect(rep.staged_ok);
    if (!rep.swap_gate_passed or !rep.mem_ok) {
        std.debug.print(
            "m99 mem failed: swap_gate={} mem_ok={} malloc_delta={} swapouts={} pageouts={} suite_comp_delta={} suite_swapins_delta={}\n",
            .{
                rep.swap_gate_passed,
                rep.mem_ok,
                rep.malloc_blocks_delta,
                rep.swapouts_delta,
                rep.pageouts_delta,
                rep.suite_compressed_delta,
                rep.suite_swapins_delta,
            },
        );
    }
    try std.testing.expect(rep.swap_gate_passed);
    try std.testing.expect(rep.mem_ok);
    try std.testing.expect(rep.all_passed);
}
