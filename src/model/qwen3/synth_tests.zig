//! Synthetic `.amf` fixture generator (`buildSyntheticAmfImageWithSpec`),
//! FP32 CPU reference transformer, and unit tests for `Qwen3Model` and
//! `Qwen3BatchRuntime`.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const quant = @import("../../quant/spec.zig");
const amf = @import("../../format/amf.zig");
const dequant = @import("../../gpu/dequant.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const chip_profile_mod = @import("../../platform/chip_profile.zig");
const vmstat = @import("../../platform/vmstat.zig");
const paths = @import("../../platform/paths.zig");
const tree_mod = @import("../../spec/tree.zig");
const aio = @import("../../storage/aio.zig");
const wavefront = @import("../../ane/wavefront.zig");
const sme = @import("../../cpu/sme.zig");
const rng_mod = @import("../../runtime/rng.zig");
const batch_sched = @import("../../runtime/batch_scheduler.zig");
const lora = @import("../lora.zig");
const embed_rerank = @import("../embed_rerank.zig");
const config_loader = @import("config_loader.zig");
const RouterPredBackend = config_loader.RouterPredBackend;
const ModelArch = config_loader.ModelArch;
const ModelConfig = config_loader.ModelConfig;
const MAX_EXPERT_PRED_LAYERS = config_loader.MAX_EXPERT_PRED_LAYERS;
const Qwen3Model = config_loader.Qwen3Model;
const sme2_lora = @import("sme2_lora.zig");
const batch_runtime = @import("batch_runtime.zig");
const Qwen3BatchRuntime = batch_runtime.Qwen3BatchRuntime;
const repackAmfBytesToSme2 = sme2_lora.repackAmfBytesToSme2;

test "ModelConfig.fromJson parses MLX quantized and HF unquantized BF16/FP16 configs" {
    const gpa = std.testing.allocator;
    const moe_json =
        \\{
        \\  "model_type": "qwen3_moe",
        \\  "vocab_size": 151936,
        \\  "hidden_size": 2048,
        \\  "num_hidden_layers": 48,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 128,
        \\  "moe_intermediate_size": 768,
        \\  "num_experts": 128,
        \\  "num_experts_per_tok": 8,
        \\  "norm_topk_prob": true,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 1000000.0,
        \\  "max_position_embeddings": 32768,
        \\  "tie_word_embeddings": false,
        \\  "bos_token_id": 151643,
        \\  "eos_token_id": [151645, 151643],
        \\  "quantization": { "bits": 3, "group_size": 64 }
        \\}
    ;
    const moe_cfg = try ModelConfig.fromJson(gpa, moe_json);
    try std.testing.expectEqual(ModelArch.qwen3_moe, moe_cfg.arch);
    try std.testing.expectEqual(@as(?quant.QuantBits, .q3), moe_cfg.quant_bits);
    try std.testing.expectEqualStrings("q3", moe_cfg.precisionLabel());
    try std.testing.expectEqual(@as(u32, 4096), moe_cfg.qDim());
    try std.testing.expectEqual(@as(u32, 512), moe_cfg.kvDim());
    try std.testing.expectEqual(@as(u32, 128), moe_cfg.num_experts);
    try std.testing.expectEqual(@as(u32, 8), moe_cfg.num_experts_per_tok);
    try std.testing.expectEqual(@as(?u32, 151645), moe_cfg.eos_token_id);

    // MLX config using `quantization_config` only
    const dense_json =
        \\{
        \\  "model_type": "qwen3",
        \\  "vocab_size": 151936,
        \\  "hidden_size": 5120,
        \\  "num_hidden_layers": 40,
        \\  "num_attention_heads": 40,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "intermediate_size": 17408,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 1000000.0,
        \\  "tie_word_embeddings": true,
        \\  "eos_token_id": 151645,
        \\  "quantization_config": { "bits": 4, "group_size": 64 }
        \\}
    ;
    const dense_cfg = try ModelConfig.fromJson(gpa, dense_json);
    try std.testing.expectEqual(ModelArch.qwen3_dense, dense_cfg.arch);
    try std.testing.expectEqual(@as(?quant.QuantBits, .q4), dense_cfg.quant_bits);
    try std.testing.expectEqualStrings("q4", dense_cfg.precisionLabel());
    try std.testing.expectEqual(@as(u32, 17408), dense_cfg.intermediate_size);
    try std.testing.expect(dense_cfg.tie_word_embeddings);

    // Unquantized HuggingFace Qwen3-0.6B BF16 config (`qDim = 2048 != hidden_size = 1024`)
    const bf16_json =
        \\{
        \\  "model_type": "qwen3",
        \\  "vocab_size": 151936,
        \\  "hidden_size": 1024,
        \\  "num_hidden_layers": 28,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "intermediate_size": 3072,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 1000000,
        \\  "max_position_embeddings": 40960,
        \\  "tie_word_embeddings": true,
        \\  "torch_dtype": "bfloat16",
        \\  "bos_token_id": 151643,
        \\  "eos_token_id": 151645
        \\}
    ;
    const bf16_cfg = try ModelConfig.fromJson(gpa, bf16_json);
    try std.testing.expectEqual(ModelArch.qwen3_dense, bf16_cfg.arch);
    try std.testing.expectEqual(@as(?quant.QuantBits, null), bf16_cfg.quant_bits);
    try std.testing.expectEqual(quant.FloatDType.bf16, bf16_cfg.default_float_dtype);
    try std.testing.expectEqualStrings("bf16", bf16_cfg.precisionLabel());
    try std.testing.expectEqual(@as(u32, 2048), bf16_cfg.qDim());
    try std.testing.expectEqual(@as(u32, 1024), bf16_cfg.hidden_size);
    try std.testing.expect(bf16_cfg.tie_word_embeddings);

    // Unquantized FP16 config relaxes % 64 == 0 to % 4 == 0
    const fp16_relaxed_json =
        \\{
        \\  "model_type": "qwen3",
        \\  "vocab_size": 512,
        \\  "hidden_size": 132,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 64,
        \\  "intermediate_size": 196,
        \\  "torch_dtype": "float16"
        \\}
    ;
    var fp16_cfg = try ModelConfig.fromJson(gpa, fp16_relaxed_json);
    try std.testing.expectEqual(@as(?quant.QuantBits, null), fp16_cfg.quant_bits);
    try std.testing.expectEqual(quant.FloatDType.f16, fp16_cfg.default_float_dtype);
    try std.testing.expectEqualStrings("f16", fp16_cfg.precisionLabel());
    // Same non-64-aligned geometry must be rejected when quantized:
    fp16_cfg.quant_bits = .q4;
    try std.testing.expectError(error.InvalidConfig, fp16_cfg.validate());

    try std.testing.expectError(error.UnsupportedArchitecture, ModelConfig.fromJson(gpa, "{\"model_type\":\"llama\"}"));
    try std.testing.expectError(error.InvalidJson, ModelConfig.fromJson(gpa, "{broken"));
}

test "M1 ModelConfig.fromJson fails closed on unsupported rope_scaling and rope_parameters types" {
    const gpa = std.testing.allocator;
    const base_prefix =
        \\{"model_type":"qwen3","vocab_size":512,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"intermediate_size":512,
    ;

    // Supported: null, default, mrope, and rope_parameters default with rope_theta.
    {
        const cfg_null = try ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":null}");
        try std.testing.expectEqual(@as(f32, 1_000_000.0), cfg_null.rope_theta);

        const cfg_def = try ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"rope_type\":\"default\",\"factor\":1.0}}");
        try std.testing.expectEqual(@as(f32, 1_000_000.0), cfg_def.rope_theta);

        const cfg_mrope = try ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"type\":\"mrope\",\"mrope_section\":[11,11,10]}}");
        try std.testing.expectEqual([3]u32{ 11, 11, 10 }, cfg_mrope.mrope_section.?.section);

        const cfg_rp = try ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":5000000.0}}");
        try std.testing.expectEqual(@as(f32, 5_000_000.0), cfg_rp.rope_theta);
    }

    // Unsupported scaling types and non-unit factors must fail closed.
    try std.testing.expectError(error.UnsupportedRopeScaling, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0}}"));
    try std.testing.expectError(error.UnsupportedRopeScaling, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"type\":\"linear\",\"factor\":2.0}}"));
    try std.testing.expectError(error.UnsupportedRopeScaling, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"rope_type\":\"dynamic\",\"factor\":2.0}}"));
    try std.testing.expectError(error.UnsupportedRopeScaling, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0}}"));
    try std.testing.expectError(error.UnsupportedRopeScaling, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0}}"));
    try std.testing.expectError(error.UnsupportedRopeScaling, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"factor\":4.0}}"));
    try std.testing.expectError(error.UnsupportedRopeScaling, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"rope_type\":\"default\",\"factor\":4.0}}"));
    try std.testing.expectError(error.UnsupportedRopeScaling, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_parameters\":{\"full_attention\":{\"rope_type\":\"linear\",\"factor\":8.0},\"sliding_attention\":{\"rope_type\":\"default\"}}}"));
    try std.testing.expectError(error.InvalidConfig, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"rope_type\":\"default\",\"factor\":-2.0}}"));
    try std.testing.expectError(error.InvalidConfig, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"rope_type\":\"default\",\"factor\":0.0}}"));
    try std.testing.expectError(error.InvalidJson, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":123}"));
    try std.testing.expectError(error.InvalidJson, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"rope_type\":42}}"));
    try std.testing.expectError(error.InvalidJson, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_scaling\":{\"factor\":\"bad\"}}"));
    try std.testing.expectError(error.InvalidJson, ModelConfig.fromJson(gpa, base_prefix ++ "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":\"bad\"}}"));
}

const SyntheticRecord = struct {
    name: []const u8,
    kind: amf.TensorKind,
    dtype: amf.DType,
    quant_bits: u8,
    group_size: u16,
    layer: u16,
    expert: u16,
    shape: [4]u32,
    rank: u8,
    data: []u8,
    params: []u8,
};

pub const SynthDTypeSpec = struct {
    linear_dtype: quant.WeightDType,
    embed_dtype: quant.WeightDType,
    norm_dtype: quant.FloatDType = .f16,
    router_dtype: amf.DType = .f16,
    expert_dtype: ?quant.WeightDType = null,
    /// Optional per-expert scheme cycle (`expert_dtypes_cycle[e % len]`) for G13 tests.
    expert_dtypes_cycle: ?[]const quant.WeightDType = null,
    /// Optional per-layer linear scheme cycle (`layer_linear_dtypes_cycle[l % len]`) for mixed-layer dense tests.
    layer_linear_dtypes_cycle: ?[]const quant.WeightDType = null,
    /// When true, intentionally mismatches layer 0 expert 0 `up_proj` dtype to test strict per-expert rejection.
    mismatch_expert0_up: bool = false,
    use_weight_suffix: bool = false,
};

fn nextRng(state: *u64) u64 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state.* = x;
    return x;
}

fn fillQuantTensor(
    allocator: std.mem.Allocator,
    bits: quant.QuantBits,
    n: u32,
    k: u32,
    scale_base: f32,
    seed: u64,
) !struct { data: []u8, params: []u8 } {
    var rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    const w_bytes = switch (bits) {
        .q2 => try quant.QuantOps(.{ .bits = .q2, .group_size = 64 }).packedWeightBytes(n, k),
        .q3 => try quant.QuantOps(.{ .bits = .q3, .group_size = 64 }).packedWeightBytes(n, k),
        .q4 => try quant.QuantOps(.{ .bits = .q4, .group_size = 64 }).packedWeightBytes(n, k),
    };
    const sb_bytes = switch (bits) {
        .q2 => try quant.QuantOps(.{ .bits = .q2, .group_size = 64 }).scaleBiasBytes(n, k),
        .q3 => try quant.QuantOps(.{ .bits = .q3, .group_size = 64 }).scaleBiasBytes(n, k),
        .q4 => try quant.QuantOps(.{ .bits = .q4, .group_size = 64 }).scaleBiasBytes(n, k),
    };
    const data = try allocator.alloc(u8, w_bytes);
    errdefer allocator.free(data);
    for (data) |*b| b.* = @truncate(nextRng(&rng));

    const params = try allocator.alloc(u8, sb_bytes);
    errdefer allocator.free(params);
    const n_sb = sb_bytes / @sizeOf(quant.ScaleBias);
    const mid: f32 = switch (bits) {
        .q2 => 1.5,
        .q3 => 3.5,
        .q4 => 7.5,
    };
    for (0..n_sb) |si| {
        const u = @as(f32, @floatFromInt(nextRng(&rng) & 0xFF)) / 255.0;
        const s = scale_base * (0.75 + 0.5 * u);
        const jitter = (@as(f32, @floatFromInt(nextRng(&rng) & 0xFF)) / 255.0 - 0.5) * 0.25 * s;
        const sb: quant.ScaleBias = .{
            .scale = @floatCast(s),
            .bias = @floatCast(-mid * s + jitter),
        };
        const off = si * @sizeOf(quant.ScaleBias);
        @memcpy(params[off..][0..@sizeOf(quant.ScaleBias)], std.mem.asBytes(&sb));
    }
    return .{ .data = data, .params = params };
}

fn fillFloat16Tensor(
    allocator: std.mem.Allocator,
    dtype: quant.FloatDType,
    elems: usize,
    amp: f32,
    centered_one: bool,
    seed: u64,
) ![]u8 {
    var rng = seed ^ 0xA076_1D64_78BD_642F;
    const raw = try allocator.alloc(u8, elems * @sizeOf(u16));
    for (0..elems) |i| {
        const u = @as(f32, @floatFromInt(nextRng(&rng) & 0xFFFF)) / 65535.0;
        const f = if (centered_one) (0.95 + 0.1 * u) else ((u * 2.0 - 1.0) * amp);
        std.mem.writeInt(u16, raw[i * 2 ..][0..2], quant.f32ToFloatBits(dtype, f), .little);
    }
    return raw;
}

fn weightDTypeToAmf(wdt: quant.WeightDType) amf.DType {
    return switch (wdt) {
        .f16 => .f16,
        .bf16 => .bf16,
        .q4_affine => .q4_affine,
        .q3_affine => .q3_affine,
        .q2_affine => .q2_affine,
    };
}

fn floatDTypeToAmf(fdt: quant.FloatDType) amf.DType {
    return switch (fdt) {
        .f16 => .f16,
        .bf16 => .bf16,
    };
}

pub fn buildSyntheticAmfImageWithSpec(
    allocator: std.mem.Allocator,
    cfg: ModelConfig,
    spec: SynthDTypeSpec,
    seed: u64,
) ![]u8 {
    var recs: std.ArrayList(SyntheticRecord) = .empty;
    defer {
        for (recs.items) |r| {
            allocator.free(r.name);
            allocator.free(r.data);
            allocator.free(r.params);
        }
        recs.deinit(allocator);
    }

    const h = cfg.hidden_size;
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();
    const exp_wdt = spec.expert_dtype orelse spec.linear_dtype;
    var t_idx: u64 = 1;

    const addWeight2D = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayList(SyntheticRecord),
            base_name: []const u8,
            use_suffix: bool,
            kind: amf.TensorKind,
            wdt: quant.WeightDType,
            layer: u16,
            expert: u16,
            n: u32,
            k: u32,
            amp_or_scale: f32,
            s: u64,
        ) !void {
            const is_float = (wdt == .f16 or wdt == .bf16);
            const name = if (use_suffix and is_float)
                try std.fmt.allocPrint(alloc, "{s}.weight", .{base_name})
            else
                try alloc.dupe(u8, base_name);
            errdefer alloc.free(name);

            switch (wdt) {
                .f16, .bf16 => {
                    const fdt: quant.FloatDType = if (wdt == .f16) .f16 else .bf16;
                    const data = try fillFloat16Tensor(alloc, fdt, @as(usize, n) * k, amp_or_scale, false, s);
                    errdefer alloc.free(data);
                    try list.append(alloc, .{
                        .name = name,
                        .kind = kind,
                        .dtype = floatDTypeToAmf(fdt),
                        .quant_bits = 0,
                        .group_size = 0,
                        .layer = layer,
                        .expert = expert,
                        .shape = .{ n, k, 0, 0 },
                        .rank = 2,
                        .data = data,
                        .params = try alloc.alloc(u8, 0),
                    });
                },
                .q2_affine, .q3_affine, .q4_affine => {
                    const qb: quant.QuantBits = switch (wdt) {
                        .q2_affine => .q2,
                        .q3_affine => .q3,
                        .q4_affine => .q4,
                        else => unreachable,
                    };
                    const q = try fillQuantTensor(alloc, qb, n, k, amp_or_scale, s);
                    errdefer {
                        alloc.free(q.data);
                        alloc.free(q.params);
                    }
                    try list.append(alloc, .{
                        .name = name,
                        .kind = kind,
                        .dtype = weightDTypeToAmf(wdt),
                        .quant_bits = qb.bitWidth(),
                        .group_size = 64,
                        .layer = layer,
                        .expert = expert,
                        .shape = .{ n, k, 0, 0 },
                        .rank = 2,
                        .data = q.data,
                        .params = q.params,
                    });
                },
            }
        }
    }.call;

    const addNorm1D = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayList(SyntheticRecord),
            name: []u8,
            fdt: quant.FloatDType,
            layer: u16,
            dim: u32,
            s: u64,
        ) !void {
            errdefer alloc.free(name);
            const data = try fillFloat16Tensor(alloc, fdt, dim, 0.05, true, s);
            errdefer alloc.free(data);
            try list.append(alloc, .{
                .name = name,
                .kind = .norm,
                .dtype = floatDTypeToAmf(fdt),
                .quant_bits = 0,
                .group_size = 0,
                .layer = layer,
                .expert = amf.NO_EXPERT,
                .shape = .{ dim, 0, 0, 0 },
                .rank = 1,
                .data = data,
                .params = try alloc.alloc(u8, 0),
            });
        }
    }.call;

    const scaleFor = struct {
        fn call(wdt: quant.WeightDType, inv_sqrt: f32) f32 {
            return switch (wdt) {
                .q2_affine => 0.65 * inv_sqrt,
                .q3_affine => 0.35 * inv_sqrt,
                .q4_affine => 0.17 * inv_sqrt,
                .f16, .bf16 => 1.0 * inv_sqrt,
            };
        }
    }.call;

    // embed_tokens
    const emb_scale: f32 = switch (spec.embed_dtype) {
        .q2_affine => 0.15,
        .q3_affine => 0.08,
        .q4_affine => 0.04,
        .f16, .bf16 => 0.25,
    };
    try addWeight2D(allocator, &recs, "embed_tokens", spec.use_weight_suffix, .embedding, spec.embed_dtype, amf.NO_LAYER, amf.NO_EXPERT, cfg.vocab_size, h, emb_scale, seed + t_idx);
    t_idx += 1;

    const inv_sqrt_h = 1.0 / @sqrt(@as(f32, @floatFromInt(h)));
    const inv_sqrt_q = 1.0 / @sqrt(@as(f32, @floatFromInt(q_dim)));

    var name_buf: [64]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l_usize| {
        const l: u16 = @intCast(l_usize);
        const layer_lin_dt: quant.WeightDType = if (spec.layer_linear_dtypes_cycle) |cyc|
            cyc[l_usize % cyc.len]
        else
            spec.linear_dtype;
        try addNorm1D(allocator, &recs, try std.fmt.allocPrint(allocator, "layers.{d}.input_layernorm.weight", .{l}), spec.norm_dtype, l, h, seed + t_idx);
        t_idx += 1;
        try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj", .{l}) catch unreachable, spec.use_weight_suffix, .dense, layer_lin_dt, l, amf.NO_EXPERT, q_dim, h, scaleFor(layer_lin_dt, inv_sqrt_h), seed + t_idx);
        t_idx += 1;
        try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj", .{l}) catch unreachable, spec.use_weight_suffix, .dense, layer_lin_dt, l, amf.NO_EXPERT, kv_dim, h, scaleFor(layer_lin_dt, inv_sqrt_h), seed + t_idx);
        t_idx += 1;
        try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj", .{l}) catch unreachable, spec.use_weight_suffix, .dense, layer_lin_dt, l, amf.NO_EXPERT, kv_dim, h, scaleFor(layer_lin_dt, inv_sqrt_h), seed + t_idx);
        t_idx += 1;
        try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable, spec.use_weight_suffix, .dense, layer_lin_dt, l, amf.NO_EXPERT, h, q_dim, scaleFor(layer_lin_dt, inv_sqrt_q), seed + t_idx);
        t_idx += 1;
        try addNorm1D(allocator, &recs, try std.fmt.allocPrint(allocator, "layers.{d}.self_attn.q_norm.weight", .{l}), spec.norm_dtype, l, cfg.head_dim, seed + t_idx);
        t_idx += 1;
        try addNorm1D(allocator, &recs, try std.fmt.allocPrint(allocator, "layers.{d}.self_attn.k_norm.weight", .{l}), spec.norm_dtype, l, cfg.head_dim, seed + t_idx);
        t_idx += 1;
        try addNorm1D(allocator, &recs, try std.fmt.allocPrint(allocator, "layers.{d}.post_attention_layernorm.weight", .{l}), spec.norm_dtype, l, h, seed + t_idx);
        t_idx += 1;

        if (cfg.arch == .qwen3_moe) {
            const router_base = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate", .{l}) catch unreachable;
            switch (spec.router_dtype) {
                .f16 => try addWeight2D(allocator, &recs, router_base, true, .router, .f16, l, amf.NO_EXPERT, cfg.num_experts, h, 0.6 * inv_sqrt_h, seed + t_idx),
                .bf16 => try addWeight2D(allocator, &recs, router_base, true, .router, .bf16, l, amf.NO_EXPERT, cfg.num_experts, h, 0.6 * inv_sqrt_h, seed + t_idx),
                .q2_affine => try addWeight2D(allocator, &recs, router_base, false, .router, .q2_affine, l, amf.NO_EXPERT, cfg.num_experts, h, 0.45 * inv_sqrt_h, seed + t_idx),
                .q3_affine => try addWeight2D(allocator, &recs, router_base, false, .router, .q3_affine, l, amf.NO_EXPERT, cfg.num_experts, h, 0.25 * inv_sqrt_h, seed + t_idx),
                .q4_affine => try addWeight2D(allocator, &recs, router_base, false, .router, .q4_affine, l, amf.NO_EXPERT, cfg.num_experts, h, 0.12 * inv_sqrt_h, seed + t_idx),
                else => return error.UnexpectedTensorDType,
            }
            t_idx += 1;
            const inv_sqrt_mi = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.moe_intermediate_size)));
            for (0..cfg.num_experts) |e_usize| {
                const e: u16 = @intCast(e_usize);
                const e_dt: quant.WeightDType = if (spec.expert_dtypes_cycle) |cyc|
                    cyc[(l_usize + e_usize) % cyc.len]
                else
                    exp_wdt;
                const up_dt: quant.WeightDType = if (spec.mismatch_expert0_up and l == 0 and e == 0)
                    (if (e_dt == .q2_affine) .q4_affine else .q2_affine)
                else
                    e_dt;
                try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }) catch unreachable, spec.use_weight_suffix, .hot_expert, e_dt, l, e, cfg.moe_intermediate_size, h, scaleFor(e_dt, inv_sqrt_h), seed + t_idx);
                t_idx += 1;
                try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }) catch unreachable, spec.use_weight_suffix, .hot_expert, up_dt, l, e, cfg.moe_intermediate_size, h, scaleFor(up_dt, inv_sqrt_h), seed + t_idx);
                t_idx += 1;
                try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }) catch unreachable, spec.use_weight_suffix, .hot_expert, e_dt, l, e, h, cfg.moe_intermediate_size, scaleFor(e_dt, inv_sqrt_mi), seed + t_idx);
                t_idx += 1;
            }
        } else {
            const inv_sqrt_di = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.intermediate_size)));
            try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj", .{l}) catch unreachable, spec.use_weight_suffix, .dense, layer_lin_dt, l, amf.NO_EXPERT, cfg.intermediate_size, h, scaleFor(layer_lin_dt, inv_sqrt_h), seed + t_idx);
            t_idx += 1;
            try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj", .{l}) catch unreachable, spec.use_weight_suffix, .dense, layer_lin_dt, l, amf.NO_EXPERT, cfg.intermediate_size, h, scaleFor(layer_lin_dt, inv_sqrt_h), seed + t_idx);
            t_idx += 1;
            try addWeight2D(allocator, &recs, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj", .{l}) catch unreachable, spec.use_weight_suffix, .dense, layer_lin_dt, l, amf.NO_EXPERT, h, cfg.intermediate_size, scaleFor(layer_lin_dt, inv_sqrt_di), seed + t_idx);
            t_idx += 1;
        }
    }

    try addNorm1D(allocator, &recs, try allocator.dupe(u8, "norm.weight"), spec.norm_dtype, amf.NO_LAYER, h, seed + t_idx);
    t_idx += 1;
    if (!cfg.tie_word_embeddings) {
        try addWeight2D(allocator, &recs, "lm_head", spec.use_weight_suffix, .lm_head, spec.linear_dtype, amf.NO_LAYER, amf.NO_EXPERT, cfg.vocab_size, h, 0.5 * scaleFor(spec.linear_dtype, inv_sqrt_h), seed + t_idx);
    }

    // Serialize all records into a valid 16 KiB-aligned .amf v0 image.
    const dir_offset: usize = page.APPLE_PAGE_SIZE;
    const dir_raw_len: usize = recs.items.len * @sizeOf(amf.TensorEntry);
    const dir_bytes: usize = try page.alignUp(dir_raw_len);

    var total_size: usize = dir_offset + dir_bytes;
    for (recs.items) |r| {
        const p_off = if (r.params.len > 0) amf.align64(r.data.len) else 0;
        const content_len = if (r.params.len > 0) p_off + r.params.len else r.data.len;
        total_size += try page.alignUp(content_len);
    }

    const image = try allocator.alloc(u8, total_size);
    errdefer allocator.free(image);
    @memset(image, 0);

    var cursor: usize = dir_offset + dir_bytes;
    const entries = try allocator.alloc(amf.TensorEntry, recs.items.len);
    defer allocator.free(entries);

    for (recs.items, 0..) |r, i| {
        const p_off: usize = if (r.params.len > 0) amf.align64(r.data.len) else 0;
        const content_len: usize = if (r.params.len > 0) p_off + r.params.len else r.data.len;
        const blob_bytes: usize = try page.alignUp(content_len);

        @memcpy(image[cursor .. cursor + r.data.len], r.data);
        if (r.params.len > 0) {
            @memcpy(image[cursor + p_off .. cursor + p_off + r.params.len], r.params);
        }
        const crc = std.hash.Crc32.hash(image[cursor .. cursor + blob_bytes]);

        var e = amf.TensorEntry.zeroed(r.name, r.kind, r.dtype);
        e.quant_bits = r.quant_bits;
        e.rank = r.rank;
        e.group_size = r.group_size;
        e.layer = r.layer;
        e.expert = r.expert;
        e.shape = r.shape;
        e.blob_offset = cursor;
        e.blob_bytes = blob_bytes;
        e.data_bytes = r.data.len;
        e.params_offset = p_off;
        e.params_bytes = r.params.len;
        e.blob_crc32 = crc;
        entries[i] = e;
        cursor += blob_bytes;
    }

    const dir_bytes_slice = std.mem.sliceAsBytes(entries);
    @memcpy(image[dir_offset .. dir_offset + dir_bytes_slice.len], dir_bytes_slice);
    const dir_crc = std.hash.Crc32.hash(dir_bytes_slice);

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
    const mid = "qwen3-test";
    @memcpy(hdr.model_id[0..mid.len], mid);
    hdr.header_crc32 = amf.computeHeaderCrc32(&hdr);
    @memcpy(image[0..@sizeOf(amf.Header)], std.mem.asBytes(&hdr));
    return image;
}

fn buildSyntheticAmfImage(
    allocator: std.mem.Allocator,
    cfg: ModelConfig,
    embed_f16: bool,
    seed: u64,
) ![]u8 {
    const lin_wdt: quant.WeightDType = if (cfg.quant_bits) |qb|
        quant.WeightDType.fromQuant(qb)
    else
        quant.WeightDType.fromFloat(cfg.default_float_dtype);
    return buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = lin_wdt,
        .embed_dtype = if (embed_f16) .f16 else lin_wdt,
        .norm_dtype = .f16,
        .router_dtype = .f16,
    }, seed);
}

/// Full CPU fp32 reference transformer executing the exact same `.amf` weights
/// step-for-step for FP16, BF16, 3-bit/4-bit, and mixed-precision Qwen3 models.
const CpuTransformerRef = struct {
    cfg: ModelConfig,
    bytes: []const u8,
    parsed: amf.Parsed,
    max_seq_len: u32,
    k_cache: []f16, // [num_layers, max_seq_len, kv_dim]
    v_cache: []f16, // [num_layers, max_seq_len, kv_dim]
    logits: []f32,

    fn init(allocator: std.mem.Allocator, bytes: []const u8, cfg: ModelConfig, max_seq_len: u32) !CpuTransformerRef {
        var parsed = try amf.Parsed.parseBytes(allocator, bytes);
        errdefer parsed.deinit(allocator);
        const kv_elems: usize = @as(usize, cfg.num_hidden_layers) * max_seq_len * cfg.kvDim();
        const k_cache = try allocator.alloc(f16, kv_elems);
        errdefer allocator.free(k_cache);
        const v_cache = try allocator.alloc(f16, kv_elems);
        errdefer allocator.free(v_cache);
        const logits = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(logits);
        @memset(k_cache, @as(f16, @floatCast(0.0)));
        @memset(v_cache, @as(f16, @floatCast(0.0)));
        @memset(logits, 0.0);
        return .{
            .cfg = cfg,
            .bytes = bytes,
            .parsed = parsed,
            .max_seq_len = max_seq_len,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .logits = logits,
        };
    }

    fn deinit(self: *CpuTransformerRef, allocator: std.mem.Allocator) void {
        allocator.free(self.logits);
        allocator.free(self.v_cache);
        allocator.free(self.k_cache);
        self.parsed.deinit(allocator);
    }

    fn normBits(self: *const CpuTransformerRef, name: []const u8) !struct { dtype: quant.FloatDType, bits: []const u16 } {
        const e = self.parsed.find(name) orelse return error.MissingTensor;
        const dt = try e.dataType();
        const fdt: quant.FloatDType = switch (dt) {
            .f16 => .f16,
            .bf16 => .bf16,
            else => return error.UnexpectedTensorDType,
        };
        const start: usize = @intCast(e.blob_offset);
        const len: usize = @intCast(e.data_bytes);
        return .{
            .dtype = fdt,
            .bits = @alignCast(std.mem.bytesAsSlice(u16, self.bytes[start .. start + len])),
        };
    }

    fn linearMatvec(self: *const CpuTransformerRef, base_name: []const u8, x: []const f16, y: []f32) !void {
        const e = try config_loader.findLinear(&self.parsed, base_name);
        const blob_start: usize = @intCast(e.blob_offset);
        const raw = self.bytes[blob_start .. blob_start + @as(usize, @intCast(e.data_bytes))];
        const dt = try e.dataType();
        switch (dt) {
            .f16 => {
                const w_bits: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                try quant.denseGemvCpuRef(.f16, x, w_bits, y, e.shape[0], e.shape[1]);
            },
            .bf16 => {
                const w_bits: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                try quant.denseGemvCpuRef(.bf16, x, w_bits, y, e.shape[0], e.shape[1]);
            },
            .q2_affine, .q3_affine, .q4_affine => {
                const sb_start = blob_start + @as(usize, @intCast(e.params_offset));
                const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                    quant.ScaleBias,
                    self.bytes[sb_start .. sb_start + @as(usize, @intCast(e.params_bytes))],
                ));
                switch (dt) {
                    .q2_affine => try quant.QuantOps(.{ .bits = .q2, .group_size = 64 }).matmulRef(x, raw, sbs, y, 1, e.shape[0], e.shape[1]),
                    .q3_affine => try quant.QuantOps(.{ .bits = .q3, .group_size = 64 }).matmulRef(x, raw, sbs, y, 1, e.shape[0], e.shape[1]),
                    .q4_affine => try quant.QuantOps(.{ .bits = .q4, .group_size = 64 }).matmulRef(x, raw, sbs, y, 1, e.shape[0], e.shape[1]),
                    else => unreachable,
                }
            },
            .f32 => {
                const wf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
                const n: usize = e.shape[0];
                const k: usize = e.shape[1];
                for (0..n) |row| {
                    var acc: f32 = 0.0;
                    for (0..k) |j| acc += @as(f32, @floatCast(x[j])) * wf[row * k + j];
                    y[row] = acc;
                }
            },
            else => return error.UnexpectedTensorDType,
        }
    }

    fn embedLookup(self: *const CpuTransformerRef, token_id: u32, out_f16: []f16) !void {
        const e = try config_loader.findLinear(&self.parsed, "embed_tokens");
        const h: usize = self.cfg.hidden_size;
        const blob_start: usize = @intCast(e.blob_offset);
        const dt = try e.dataType();
        switch (dt) {
            .f16 => {
                const all: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, self.bytes[blob_start .. blob_start + @as(usize, @intCast(e.data_bytes))]));
                @memcpy(out_f16, all[@as(usize, token_id) * h ..][0..h]);
            },
            .bf16 => {
                const all: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, self.bytes[blob_start .. blob_start + @as(usize, @intCast(e.data_bytes))]));
                const row = all[@as(usize, token_id) * h ..][0..h];
                for (0..h) |j| {
                    const v = std.math.clamp(quant.bf16ToF32(row[j]), -65504.0, 65504.0);
                    out_f16[j] = @floatCast(v);
                }
            },
            .q2_affine => {
                const Q2 = quant.QuantOps(.{ .bits = .q2, .group_size = 64 });
                const rb = try Q2.rowWeightBytes(h);
                const gs = try Q2.groupsPerRow(h);
                const qrow = self.bytes[blob_start + @as(usize, token_id) * rb ..][0..rb];
                const sb_start = blob_start + @as(usize, @intCast(e.params_offset));
                const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                    quant.ScaleBias,
                    self.bytes[sb_start .. sb_start + @as(usize, @intCast(e.params_bytes))],
                ));
                const sb_row = sbs[@as(usize, token_id) * gs ..][0..gs];
                var tmp: [64]f32 = undefined;
                for (0..gs) |g| {
                    Q2.dequantizeGroup(qrow[g * Q2.groupWeightBytes() ..][0..Q2.groupWeightBytes()], sb_row[g], &tmp);
                    for (0..64) |j| out_f16[g * 64 + j] = @floatCast(tmp[j]);
                }
            },
            .q3_affine => {
                const Q3 = quant.QuantOps(.{ .bits = .q3, .group_size = 64 });
                const rb = try Q3.rowWeightBytes(h);
                const gs = try Q3.groupsPerRow(h);
                const qrow = self.bytes[blob_start + @as(usize, token_id) * rb ..][0..rb];
                const sb_start = blob_start + @as(usize, @intCast(e.params_offset));
                const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                    quant.ScaleBias,
                    self.bytes[sb_start .. sb_start + @as(usize, @intCast(e.params_bytes))],
                ));
                const sb_row = sbs[@as(usize, token_id) * gs ..][0..gs];
                var tmp: [64]f32 = undefined;
                for (0..gs) |g| {
                    Q3.dequantizeGroup(qrow[g * Q3.groupWeightBytes() ..][0..Q3.groupWeightBytes()], sb_row[g], &tmp);
                    for (0..64) |j| out_f16[g * 64 + j] = @floatCast(tmp[j]);
                }
            },
            .q4_affine => {
                const Q4 = quant.QuantOps(.{ .bits = .q4, .group_size = 64 });
                const rb = try Q4.rowWeightBytes(h);
                const gs = try Q4.groupsPerRow(h);
                const qrow = self.bytes[blob_start + @as(usize, token_id) * rb ..][0..rb];
                const sb_start = blob_start + @as(usize, @intCast(e.params_offset));
                const sbs: []const quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(
                    quant.ScaleBias,
                    self.bytes[sb_start .. sb_start + @as(usize, @intCast(e.params_bytes))],
                ));
                const sb_row = sbs[@as(usize, token_id) * gs ..][0..gs];
                var tmp: [64]f32 = undefined;
                for (0..gs) |g| {
                    Q4.dequantizeGroup(qrow[g * Q4.groupWeightBytes() ..][0..Q4.groupWeightBytes()], sb_row[g], &tmp);
                    for (0..64) |j| out_f16[g * 64 + j] = @floatCast(tmp[j]);
                }
            },
            else => return error.UnexpectedTensorDType,
        }
    }

    fn step(self: *CpuTransformerRef, allocator: std.mem.Allocator, token_id: u32, pos: u32) !u32 {
        const h: usize = self.cfg.hidden_size;
        const q_dim: usize = self.cfg.qDim();
        const kv_dim: usize = self.cfg.kvDim();
        const hd: usize = self.cfg.head_dim;

        const x = try allocator.alloc(f16, h);
        defer allocator.free(x);
        const x_norm_f32 = try allocator.alloc(f32, h);
        defer allocator.free(x_norm_f32);
        const x_norm = try allocator.alloc(f16, h);
        defer allocator.free(x_norm);
        const q_f32 = try allocator.alloc(f32, q_dim);
        defer allocator.free(q_f32);
        const q_f16 = try allocator.alloc(f16, q_dim);
        defer allocator.free(q_f16);
        const k_f32 = try allocator.alloc(f32, kv_dim);
        defer allocator.free(k_f32);
        const k_f16 = try allocator.alloc(f16, kv_dim);
        defer allocator.free(k_f16);
        const v_f32 = try allocator.alloc(f32, kv_dim);
        defer allocator.free(v_f32);
        const v_f16 = try allocator.alloc(f16, kv_dim);
        defer allocator.free(v_f16);
        const head_tmp = try allocator.alloc(f32, hd);
        defer allocator.free(head_tmp);
        const attn_out_f32 = try allocator.alloc(f32, q_dim);
        defer allocator.free(attn_out_f32);
        const attn_out_f16 = try allocator.alloc(f16, q_dim);
        defer allocator.free(attn_out_f16);
        const proj_f32 = try allocator.alloc(f32, h);
        defer allocator.free(proj_f32);

        try self.embedLookup(token_id, x);

        var name_buf: [64]u8 = undefined;
        for (0..self.cfg.num_hidden_layers) |l| {
            const in_ln = try self.normBits(try std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}));
            attention.rmsNormCpuRefDType(x, in_ln.dtype, in_ln.bits, x_norm_f32, 1, h, self.cfg.rms_norm_eps);
            for (0..h) |i| x_norm[i] = @floatCast(x_norm_f32[i]);

            try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj", .{l}), x_norm, q_f32);
            try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj", .{l}), x_norm, k_f32);
            try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj", .{l}), x_norm, v_f32);
            for (0..q_dim) |i| q_f16[i] = @floatCast(q_f32[i]);
            for (0..kv_dim) |i| {
                k_f16[i] = @floatCast(k_f32[i]);
                v_f16[i] = @floatCast(v_f32[i]);
            }

            const qn = try self.normBits(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}));
            const kn = try self.normBits(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}));
            for (0..self.cfg.num_attention_heads) |qh| {
                attention.qkNormRopeHeadCpuRefDType(q_f16[qh * hd ..][0..hd], qn.dtype, qn.bits, head_tmp, pos, self.cfg.rms_norm_eps, self.cfg.rope_theta);
                for (0..hd) |d| q_f16[qh * hd + d] = @floatCast(head_tmp[d]);
            }
            const layer_kv_base = l * @as(usize, self.max_seq_len) * kv_dim;
            const pos_kv_base = layer_kv_base + @as(usize, pos) * kv_dim;
            for (0..self.cfg.num_key_value_heads) |kvh| {
                attention.qkNormRopeHeadCpuRefDType(k_f16[kvh * hd ..][0..hd], kn.dtype, kn.bits, head_tmp, pos, self.cfg.rms_norm_eps, self.cfg.rope_theta);
                for (0..hd) |d| {
                    self.k_cache[pos_kv_base + kvh * hd + d] = @floatCast(head_tmp[d]);
                    self.v_cache[pos_kv_base + kvh * hd + d] = v_f16[kvh * hd + d];
                }
            }

            try attention.gqaDecodeCpuRef(
                allocator,
                q_f16,
                self.k_cache[layer_kv_base .. layer_kv_base + (@as(usize, pos) + 1) * kv_dim],
                self.v_cache[layer_kv_base .. layer_kv_base + (@as(usize, pos) + 1) * kv_dim],
                attn_out_f32,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                self.cfg.head_dim,
                pos + 1,
                1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim))),
            );
            for (0..q_dim) |i| attn_out_f16[i] = @floatCast(attn_out_f32[i]);

            try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}), attn_out_f16, proj_f32);
            for (0..h) |i| {
                const delta: f32 = @floatCast(@as(f16, @floatCast(proj_f32[i])));
                x[i] = @floatCast(@as(f32, @floatCast(x[i])) + delta);
            }

            const post_ln = try self.normBits(try std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}));
            attention.rmsNormCpuRefDType(x, post_ln.dtype, post_ln.bits, x_norm_f32, 1, h, self.cfg.rms_norm_eps);
            for (0..h) |i| x_norm[i] = @floatCast(x_norm_f32[i]);

            if (self.cfg.arch == .qwen3_moe) {
                const r_logits = try allocator.alloc(f32, self.cfg.num_experts);
                defer allocator.free(r_logits);
                try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate", .{l}), x_norm, r_logits);
                var route = try moe.routeTopKRef(allocator, r_logits, 1, self.cfg.num_experts, self.cfg.num_experts_per_tok, self.cfg.norm_topk_prob);
                defer route.deinit(allocator);

                const mi: usize = self.cfg.moe_intermediate_size;
                const g_f32 = try allocator.alloc(f32, mi);
                defer allocator.free(g_f32);
                const u_f32 = try allocator.alloc(f32, mi);
                defer allocator.free(u_f32);
                const act_f16 = try allocator.alloc(f16, mi);
                defer allocator.free(act_f16);
                const sum_f32 = try allocator.alloc(f32, h);
                defer allocator.free(sum_f32);
                @memset(sum_f32, 0.0);

                for (0..self.cfg.num_experts_per_tok) |k_idx| {
                    const eid = route.topk_experts[k_idx];
                    const rw = route.topk_weights[k_idx];
                    try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, eid }), x_norm, g_f32);
                    try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, eid }), x_norm, u_f32);
                    for (0..mi) |i| act_f16[i] = @floatCast(moe.siluF32(g_f32[i]) * u_f32[i]);
                    try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, eid }), act_f16, proj_f32);
                    for (0..h) |i| sum_f32[i] += rw * proj_f32[i];
                }
                for (0..h) |i| x[i] = @floatCast(@as(f32, @floatCast(x[i])) + sum_f32[i]);
            } else {
                const di: usize = self.cfg.intermediate_size;
                const g_f32 = try allocator.alloc(f32, di);
                defer allocator.free(g_f32);
                const u_f32 = try allocator.alloc(f32, di);
                defer allocator.free(u_f32);
                const act_f16 = try allocator.alloc(f16, di);
                defer allocator.free(act_f16);
                try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj", .{l}), x_norm, g_f32);
                try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj", .{l}), x_norm, u_f32);
                for (0..di) |i| {
                    const gf: f32 = @floatCast(@as(f16, @floatCast(g_f32[i])));
                    const uf: f32 = @floatCast(@as(f16, @floatCast(u_f32[i])));
                    act_f16[i] = @floatCast(moe.siluF32(gf) * uf);
                }
                try self.linearMatvec(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj", .{l}), act_f16, proj_f32);
                for (0..h) |i| {
                    const delta: f32 = @floatCast(@as(f16, @floatCast(proj_f32[i])));
                    x[i] = @floatCast(@as(f32, @floatCast(x[i])) + delta);
                }
            }
        }

        const final_ln = try self.normBits("norm.weight");
        attention.rmsNormCpuRefDType(x, final_ln.dtype, final_ln.bits, x_norm_f32, 1, h, self.cfg.rms_norm_eps);
        for (0..h) |i| x_norm[i] = @floatCast(x_norm_f32[i]);

        const head_name = if (self.cfg.tie_word_embeddings) "embed_tokens" else "lm_head";
        try self.linearMatvec(head_name, x_norm, self.logits);

        const logits_f16 = try allocator.alloc(f16, self.cfg.vocab_size);
        defer allocator.free(logits_f16);
        for (0..self.cfg.vocab_size) |i| logits_f16[i] = @floatCast(self.logits[i]);
        return moe.argmaxRef(logits_f16);
    }
};

test "Qwen3-MoE 3-bit greedy multi-token decode from .amf matches CPU fp32 reference step-for-step" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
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

    const image = try buildSyntheticAmfImage(gpa, cfg, false, 42);
    defer gpa.free(image);

    var cpu_ref = try CpuTransformerRef.init(gpa, image, cfg, 64);
    defer cpu_ref.deinit(gpa);

    // Force multi-shard allocation (`max_shard_bytes = 768 KiB`) to exercise >13.3 GiB sharding path!
    var model = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{
        .max_seq_len = 64,
        .max_shard_bytes = 768 * 1024,
    });
    defer model.deinit(gpa);

    try std.testing.expect(model.shardCount() >= 2);
    try std.testing.expect(model.bytesPerDecodeToken(1) > 0);
    try std.testing.expect(model.bytesPerLayerToken(1) > 0);
    try std.testing.expect(model.bytesGlobalHead() > 0);

    var tok: u32 = 17;
    var generated: [6]u32 = undefined;
    for (0..6) |step_idx| {
        const pos: u32 = @intCast(step_idx);
        const expected_next = try cpu_ref.step(gpa, tok, pos);
        const gpu_next = try model.stepDecode(tok, pos);

        const gpu_logits = model.readLogitsF16();
        try std.testing.expectEqual(@as(usize, cfg.vocab_size), gpu_logits.len);
        for (0..cfg.vocab_size) |v| {
            const got: f32 = @floatCast(gpu_logits[v]);
            const exp: f32 = cpu_ref.logits[v];
            try std.testing.expectApproxEqAbs(exp, got, @max(0.05, @abs(exp) * 0.04));
        }
        try std.testing.expectEqual(expected_next, gpu_next);
        generated[step_idx] = gpu_next;
        tok = gpu_next;
    }

    // Verify resetKvCache + prefillToken produces identical deterministic replay.
    model.resetKvCache();
    try model.prefillToken(17, 0);
    const replay_tok1 = try model.stepDecode(generated[0], 1);
    try std.testing.expectEqual(generated[1], replay_tok1);

    // Steady-state zero-swap check over repeated decode steps.
    const vm0 = try vmstat.Snapshot.capture();
    _ = try model.stepDecode(generated[1], 2);
    const vm1 = try vmstat.Snapshot.capture();
    try vmstat.checkProcessNoSwap(vm0, vm1);
}

test "Qwen3-Dense 4-bit greedy multi-token decode (tied and untied f16 embed) matches CPU fp32 reference" {
    const gpa = std.testing.allocator;
    for ([_]struct { tied: bool, f16_emb: bool }{
        .{ .tied = false, .f16_emb = true },
        .{ .tied = true, .f16_emb = false },
    }) |mode| {
        const cfg: ModelConfig = .{
            .arch = .qwen3_dense,
            .quant_bits = .q4,
            .vocab_size = 256,
            .hidden_size = 128,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .intermediate_size = 256,
            .tie_word_embeddings = mode.tied,
        };

        const image = try buildSyntheticAmfImage(gpa, cfg, mode.f16_emb, 1337);
        defer gpa.free(image);

        var cpu_ref = try CpuTransformerRef.init(gpa, image, cfg, 64);
        defer cpu_ref.deinit(gpa);

        var model = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{ .max_seq_len = 64 });
        defer model.deinit(gpa);

        var tok: u32 = 5;
        for (0..6) |step_idx| {
            const pos: u32 = @intCast(step_idx);
            const expected_next = try cpu_ref.step(gpa, tok, pos);
            const gpu_next = try model.stepDecode(tok, pos);

            const gpu_logits = model.readLogitsF16();
            for (0..cfg.vocab_size) |v| {
                const got: f32 = @floatCast(gpu_logits[v]);
                const exp: f32 = cpu_ref.logits[v];
                try std.testing.expectApproxEqAbs(exp, got, @max(0.05, @abs(exp) * 0.04));
            }
            try std.testing.expectEqual(expected_next, gpu_next);
            tok = gpu_next;
        }
    }
}

test "Qwen3Model enforces wired budget limit at startup without falling back to pageable memory" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .vocab_size = 256,
        .hidden_size = 128,
        .num_hidden_layers = 1,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 256,
        .tie_word_embeddings = true,
    };
    const image = try buildSyntheticAmfImage(gpa, cfg, false, 7);
    defer gpa.free(image);

    const tiny_budget = budget_mod.Budget.compute(.{
        .memory_bytes = 64 * page.APPLE_PAGE_SIZE,
        .user_wire_limit = 2 * page.APPLE_PAGE_SIZE,
        .global_user_wire_limit = 2 * page.APPLE_PAGE_SIZE,
        .gpu_working_set_bytes = 2 * page.APPLE_PAGE_SIZE,
        .configured_cap = null,
        .headroom_bytes = page.APPLE_PAGE_SIZE,
    });
    try std.testing.expectError(error.BudgetExceeded, Qwen3Model.loadFromBytes(gpa, image, cfg, .{
        .max_seq_len = 64,
        .budget_override = tiny_budget,
    }));
}

test "Qwen3Model loads from F_NOCACHE disk .amf and matches CPU reference across KV chunk boundaries" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .vocab_size = 256,
        .hidden_size = 128,
        .num_hidden_layers = 1,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
    };
    const image = try buildSyntheticAmfImage(gpa, cfg, false, 2026);
    defer gpa.free(image);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "qwen3_moe.amf", .data = image });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const raw_path = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], ".zig-cache/tmp/{s}/qwen3_moe.amf", .{tmp.sub_path});
    path_buf[raw_path.len] = 0;
    const rel_path: [:0]const u8 = path_buf[0..raw_path.len :0];

    var cpu_ref = try CpuTransformerRef.init(gpa, image, cfg, 24);
    defer cpu_ref.deinit(gpa);

    // Small chunk_tokens = 8 forces KV cache transitions across chunks 0 -> 1 -> 2.
    var model = try Qwen3Model.loadFromFile(gpa, rel_path, cfg, .{
        .max_seq_len = 24,
        .chunk_tokens = 8,
    });
    defer model.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 3), model.num_chunks);
    var tok: u32 = 31;
    for (0..12) |step_idx| {
        const pos: u32 = @intCast(step_idx);
        const expected = try cpu_ref.step(gpa, tok, pos);
        const got = try model.stepDecode(tok, pos);
        try std.testing.expectEqual(expected, got);
        tok = got;
    }
}

test "Qwen3-Dense pure BF16 (tie_word_embeddings, qDim != hidden_size, .weight names) matches CPU fp32 reference" {
    const gpa = std.testing.allocator;
    // Mirrors Qwen3-0.6B layout: qDim = 4*64 = 256 != hidden_size = 128,
    // tie_word_embeddings = true, all tensors BF16 with `.weight` suffixes.
    const cfg: ModelConfig = .{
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
    const image = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
        .use_weight_suffix = true,
    }, 600);
    defer gpa.free(image);

    var cpu_ref = try CpuTransformerRef.init(gpa, image, cfg, 64);
    defer cpu_ref.deinit(gpa);

    var model = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{ .max_seq_len = 64 });
    defer model.deinit(gpa);

    // Zero-duplicate tie_word_embeddings: lm_head reuses embed_tokens's exact wired offset & buffer.
    try std.testing.expectEqual(model.embed.weight.offset, model.lm_head.weight.offset);
    try std.testing.expectEqual(quant.WeightDType.bf16, model.embed.dtype);
    try std.testing.expectEqual(quant.WeightDType.bf16, model.lm_head.dtype);
    try std.testing.expectEqual(quant.FloatDType.bf16, model.final_norm.dtype);

    var tok: u32 = 19;
    for (0..6) |step_idx| {
        const pos: u32 = @intCast(step_idx);
        const expected = try cpu_ref.step(gpa, tok, pos);
        const got = try model.stepDecode(tok, pos);

        const gpu_logits = model.readLogitsF16();
        for (0..cfg.vocab_size) |v| {
            const g: f32 = @floatCast(gpu_logits[v]);
            const e: f32 = cpu_ref.logits[v];
            try std.testing.expectApproxEqAbs(e, g, @max(0.05, @abs(e) * 0.04));
        }
        try std.testing.expectEqual(expected, got);
        tok = got;
    }
}

test "Qwen3-Dense pure FP16 and Qwen3-MoE pure BF16 match CPU fp32 reference step-for-step" {
    const gpa = std.testing.allocator;

    // 1. Pure FP16 untied dense with relaxed (% 4 == 0, non-64) hidden & intermediate dims
    {
        const cfg: ModelConfig = .{
            .arch = .qwen3_dense,
            .quant_bits = null,
            .default_float_dtype = .f16,
            .vocab_size = 192,
            .hidden_size = 132,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .intermediate_size = 196,
            .tie_word_embeddings = false,
        };
        const image = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
            .linear_dtype = .f16,
            .embed_dtype = .f16,
            .norm_dtype = .f16,
            .use_weight_suffix = true,
        }, 1600);
        defer gpa.free(image);

        var cpu_ref = try CpuTransformerRef.init(gpa, image, cfg, 32);
        defer cpu_ref.deinit(gpa);

        var model = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{ .max_seq_len = 32 });
        defer model.deinit(gpa);

        var tok: u32 = 11;
        for (0..5) |step_idx| {
            const pos: u32 = @intCast(step_idx);
            const expected = try cpu_ref.step(gpa, tok, pos);
            const got = try model.stepDecode(tok, pos);

            const gpu_logits = model.readLogitsF16();
            for (0..cfg.vocab_size) |v| {
                const g: f32 = @floatCast(gpu_logits[v]);
                const e: f32 = cpu_ref.logits[v];
                try std.testing.expectApproxEqAbs(e, g, @max(0.05, @abs(e) * 0.04));
            }
            try std.testing.expectEqual(expected, got);
            tok = got;
        }
    }

    // 2. Pure BF16 MoE (bf16 experts + bf16 router + bf16 norms)
    {
        const cfg: ModelConfig = .{
            .arch = .qwen3_moe,
            .quant_bits = null,
            .default_float_dtype = .bf16,
            .vocab_size = 192,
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
        const image = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
            .linear_dtype = .bf16,
            .embed_dtype = .bf16,
            .norm_dtype = .bf16,
            .router_dtype = .bf16,
            .expert_dtype = .bf16,
            .use_weight_suffix = true,
        }, 2600);
        defer gpa.free(image);

        var cpu_ref = try CpuTransformerRef.init(gpa, image, cfg, 32);
        defer cpu_ref.deinit(gpa);

        var model = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{ .max_seq_len = 32 });
        defer model.deinit(gpa);

        var tok: u32 = 23;
        for (0..5) |step_idx| {
            const pos: u32 = @intCast(step_idx);
            const expected = try cpu_ref.step(gpa, tok, pos);
            const got = try model.stepDecode(tok, pos);

            const gpu_logits = model.readLogitsF16();
            for (0..cfg.vocab_size) |v| {
                const g: f32 = @floatCast(gpu_logits[v]);
                const e: f32 = cpu_ref.logits[v];
                try std.testing.expectApproxEqAbs(e, g, @max(0.05, @abs(e) * 0.04));
            }
            try std.testing.expectEqual(expected, got);
            tok = got;
        }
    }
}

test "Qwen3-MoE mixed-precision (q3 experts + q3 router + q3 embed + bf16 norms) matches CPU fp32 reference" {
    const gpa = std.testing.allocator;
    // Mirrors real mlx-community/Qwen3-30B-A3B-3bit layout:
    // q3 attention/experts/router/embed/lm_head + bf16 norms.
    const cfg: ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .default_float_dtype = .bf16,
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
    const image = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .q3_affine,
        .norm_dtype = .bf16,
        .router_dtype = .q3_affine,
        .expert_dtype = .q3_affine,
        .use_weight_suffix = false,
    }, 3030);
    defer gpa.free(image);

    var cpu_ref = try CpuTransformerRef.init(gpa, image, cfg, 64);
    defer cpu_ref.deinit(gpa);

    var model = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{ .max_seq_len = 64 });
    defer model.deinit(gpa);

    var tok: u32 = 41;
    for (0..6) |step_idx| {
        const pos: u32 = @intCast(step_idx);
        const expected = try cpu_ref.step(gpa, tok, pos);
        const got = try model.stepDecode(tok, pos);

        const gpu_logits = model.readLogitsF16();
        for (0..cfg.vocab_size) |v| {
            const g: f32 = @floatCast(gpu_logits[v]);
            const e: f32 = cpu_ref.logits[v];
            try std.testing.expectApproxEqAbs(e, g, @max(0.05, @abs(e) * 0.04));
        }
        try std.testing.expectEqual(expected, got);
        tok = got;
    }
}

test "verifyTree + commitTreeKv + feature taps match stepDecode bit-for-bit across chunk boundaries on MoE and Dense BF16" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { cfg: ModelConfig, spec: SynthDTypeSpec }{
        .{
            .cfg = .{
                .arch = .qwen3_moe,
                .quant_bits = .q3,
                .default_float_dtype = .bf16,
                .vocab_size = 256,
                .hidden_size = 128,
                .num_hidden_layers = 5,
                .num_attention_heads = 4,
                .num_key_value_heads = 2,
                .head_dim = 64,
                .moe_intermediate_size = 128,
                .num_experts = 8,
                .num_experts_per_tok = 2,
                .norm_topk_prob = true,
            },
            .spec = .{
                .linear_dtype = .q3_affine,
                .embed_dtype = .q3_affine,
                .norm_dtype = .bf16,
                .router_dtype = .q3_affine,
                .expert_dtype = .q3_affine,
            },
        },
        .{
            .cfg = .{
                .arch = .qwen3_dense,
                .quant_bits = null,
                .default_float_dtype = .bf16,
                .vocab_size = 256,
                .hidden_size = 128,
                .num_hidden_layers = 3,
                .num_attention_heads = 4,
                .num_key_value_heads = 2,
                .head_dim = 64,
                .intermediate_size = 256,
                .tie_word_embeddings = true,
            },
            .spec = .{
                .linear_dtype = .bf16,
                .embed_dtype = .bf16,
                .norm_dtype = .bf16,
                .use_weight_suffix = true,
            },
        },
    };

    for (cases, 0..) |tc, ci| {
        const image = try buildSyntheticAmfImageWithSpec(gpa, tc.cfg, tc.spec, 777 + ci);
        defer gpa.free(image);

        // Reference sequential greedy sequence of 14 tokens across chunk_tokens = 8 boundary.
        var ref_model = try Qwen3Model.loadFromBytes(gpa, image, tc.cfg, .{
            .max_seq_len = 32,
            .chunk_tokens = 8,
            .enable_feature_taps = true,
        });
        defer ref_model.deinit(gpa);

        var seq: [15]u32 = undefined;
        seq[0] = 19;
        var pos: u32 = 0;
        for (0..14) |s| {
            seq[s + 1] = try ref_model.stepDecode(seq[s], pos);
            pos += 1;
        }
        // Capture single-token feature taps at pos = 5 for cross-checking against verifyTree.
        ref_model.resetKvCache();
        for (0..6) |s| {
            _ = try ref_model.stepDecode(seq[s], @intCast(s));
        }
        const ref_aux_pos5 = try gpa.dupe(f16, ref_model.readAuxConcatF16(1));
        defer gpa.free(ref_aux_pos5);
        const ref_top_pos5 = try gpa.dupe(f16, ref_model.readTopHiddenF16(1));
        defer gpa.free(ref_top_pos5);

        // Speculative tree model with chunk_tokens = 8 (forces chunk 0 -> 1 boundary commit!).
        var tree_model = try Qwen3Model.loadFromBytes(gpa, image, tc.cfg, .{
            .max_seq_len = 32,
            .chunk_tokens = 8,
            .max_tree_nodes = 16,
            .enable_feature_taps = true,
        });
        defer tree_model.deinit(gpa);

        // Prefill 0..5 via prefillChunk (5 tokens) so base_pos = 5 -> commit of 5 tokens crosses 8!
        _ = try tree_model.prefillChunk(seq[0..5], 0, false);
        try std.testing.expectEqual(@as(u32, 5), tree_model.seq_len);

        // Build a branching tree at base_pos = 5 where:
        //   node 0: seq[5] (pos 5, root)
        //   node 1: wrong sibling of root (pos 6, mask 0b000011)
        //   node 2: seq[6] (pos 6, mask 0b000101)  -- correct child!
        //   node 3: seq[7] (pos 7, mask 0b001101)  -- correct child!
        //   node 4: wrong child of node 2 (pos 7, mask 0b010101)
        //   node 5: seq[8] (pos 8, mask 0b101101)  -- crosses chunk 0->1!
        //   node 6: seq[9] (pos 9, mask 0b1101101) -- chunk 1!
        const wrong_tok: u32 = (seq[6] + 1) % tc.cfg.vocab_size;
        const wrong_tok2: u32 = (seq[7] + 1) % tc.cfg.vocab_size;
        const tokens = [_]u32{ seq[5], wrong_tok, seq[6], seq[7], wrong_tok2, seq[8], seq[9] };
        const positions = [_]u32{ 5, 6, 6, 7, 7, 8, 9 };
        const masks = [_]u64{
            0b0000001,
            0b0000011,
            0b0000101,
            0b0001101,
            0b0010101,
            0b0101101,
            0b1101101,
        };

        const vr = try tree_model.verifyTree(&tokens, &positions, &masks, 5, true);
        try std.testing.expectEqual(@as(u32, 7), vr.num_nodes);
        try std.testing.expectEqual(seq[6], vr.argmax_tokens[0]);
        try std.testing.expectEqual(seq[7], vr.argmax_tokens[2]);
        try std.testing.expectEqual(seq[8], vr.argmax_tokens[3]);
        try std.testing.expectEqual(seq[9], vr.argmax_tokens[5]);
        try std.testing.expectEqual(seq[10], vr.argmax_tokens[6]);
        if (tc.cfg.arch == .qwen3_moe) {
            try std.testing.expect(vr.total_unique_experts >= tc.cfg.num_hidden_layers * tc.cfg.num_experts_per_tok);
            try std.testing.expect(vr.avg_unique_experts_per_layer >= @as(f64, @floatFromInt(tc.cfg.num_experts_per_tok)));
        }
        try std.testing.expect(vr.actual_bytes_moved > 0);

        // Verify node 0's tapped features match single-token stepDecode at pos 5 closely.
        const tree_aux0 = tree_model.readAuxConcatF16(1);
        const tree_top0 = tree_model.readTopHiddenF16(1);
        for (ref_aux_pos5, tree_aux0) |a, b| {
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(a)), @as(f32, @floatCast(b)), 2e-2);
        }
        for (ref_top_pos5, tree_top0) |a, b| {
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(a)), @as(f32, @floatCast(b)), 2e-2);
        }

        // Commit accepted path [0, 2, 3, 5, 6] across chunk boundary 5..9 -> seq_len = 10.
        const accepted = [_]u16{ 0, 2, 3, 5, 6 };
        try tree_model.commitTreeKv(5, &accepted);
        try std.testing.expectEqual(@as(u32, 10), tree_model.seq_len);

        // Verify accepted_aux_host[0] and accepted_top_host[0] gathered cleanly.
        const h: usize = tc.cfg.hidden_size;
        try std.testing.expectEqualSlices(f16, tree_aux0[0 .. 3 * h], tree_model.accepted_aux_host[0 .. 3 * h]);
        try std.testing.expectEqualSlices(f16, tree_top0[0..h], tree_model.accepted_top_host[0..h]);

        // Subsequent stepDecode steps 10..14 must match sequential reference bit-for-bit!
        var cur = seq[10];
        for (10..14) |s| {
            const nxt = try tree_model.stepDecode(cur, @intCast(s));
            try std.testing.expectEqual(seq[s + 1], nxt);
            cur = nxt;
        }

        // Exercise router-based MoE expert prediction helper (D7).
        if (tc.cfg.arch == .qwen3_moe) {
            var bitsets: [7 * MAX_EXPERT_PRED_LAYERS]tree_mod.ExpertBitset = undefined;
            const sampled = try tree_model.predictMoEExpertsForTokens(&tokens, &bitsets);
            try std.testing.expectEqual(tc.cfg.num_hidden_layers, sampled);
            for (0..tokens.len * sampled) |bi| {
                try std.testing.expectEqual(tc.cfg.num_experts_per_tok, bitsets[bi].count());
            }
        }
    }
}

test "M4 W8 heat profile JSON parser selects per-layer cold experts" {
    const gpa = std.testing.allocator;
    const sample_json =
        \\{
        \\  "schema_version": 1,
        \\  "num_layers": 2,
        \\  "num_experts": 8,
        \\  "layers": [
        \\    { "layer": 0, "ranked_hot_to_cold": [5, 1, 2, 0, 7, 3, 6, 4], "cold_experts": [3, 6, 4] },
        \\    { "layer": 1, "ranked_hot_to_cold": [0, 2, 4, 6, 1, 3, 5, 7], "cold_experts": [1, 3, 5, 7] }
        \\  ]
        \\}
    ;
    var masks = [_]tree_mod.ExpertBitset{ tree_mod.ExpertBitset.empty(), tree_mod.ExpertBitset.empty() };
    try config_loader.parseHeatProfileColdMask(gpa, sample_json, 2, 8, 0, &masks);
    try std.testing.expectEqual(@as(u32, 3), masks[0].count());
    try std.testing.expect(masks[0].contains(3) and masks[0].contains(6) and masks[0].contains(4));
    try std.testing.expectEqual(@as(u32, 4), masks[1].count());
    try std.testing.expect(masks[1].contains(1) and masks[1].contains(7));

    // Override count uses tail of `ranked_hot_to_cold`
    var masks2 = [_]tree_mod.ExpertBitset{ tree_mod.ExpertBitset.empty(), tree_mod.ExpertBitset.empty() };
    try config_loader.parseHeatProfileColdMask(gpa, sample_json, 2, 8, 2, &masks2);
    try std.testing.expectEqual(@as(u32, 2), masks2[0].count());
    try std.testing.expect(masks2[0].contains(6) and masks2[0].contains(4));
    try std.testing.expectEqual(@as(u32, 2), masks2[1].count());
    try std.testing.expect(masks2[1].contains(5) and masks2[1].contains(7));

    try std.testing.expectError(error.InvalidHeatProfile, config_loader.parseHeatProfileColdMask(gpa, "{\"schema_version\":2}", 2, 8, 0, &masks2));
}

test "M4 cold-expert NVMe streaming decode and verifyTree match all-hot bit-for-bit with ANE predictor" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .default_float_dtype = .bf16,
        .vocab_size = 256,
        .hidden_size = 128,
        .num_hidden_layers = 3,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 16,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
    };
    const image = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .q3_affine,
        .norm_dtype = .bf16,
        .router_dtype = .q3_affine,
        .expert_dtype = .q3_affine,
    }, 4040);
    defer gpa.free(image);

    // Write temporary `.amf` under `TMPDIR` (fallback `/tmp`, never repo!).
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_path = try paths.tmpPathFmtZ(&tmp_buf, "aminfer-test-m4-cold-{d}.amf", .{std.c.getpid()});
    {
        const fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        var written: usize = 0;
        while (written < image.len) {
            const rc = std.c.write(fd, image.ptr + written, image.len - written);
            try std.testing.expect(rc > 0);
            written += @intCast(rc);
        }
    }
    defer _ = std.c.unlink(tmp_path.ptr);

    var hot_model = try Qwen3Model.loadFromFile(gpa, tmp_path, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 32,
        .max_tree_nodes = 8,
    });
    defer hot_model.deinit(gpa);

    var hot_seq: [9]u32 = undefined;
    hot_seq[0] = 17;
    for (0..8) |s| {
        hot_seq[s + 1] = try hot_model.stepDecode(hot_seq[s], @intCast(s));
    }

    const vm0 = try vmstat.Snapshot.capture();
    const backends = [_]aio.IoBackend{ .ecore_pread, .kqueue_aio };
    for (backends) |be| {
        var cold_model = try Qwen3Model.loadFromFile(gpa, tmp_path, cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 32,
            .max_tree_nodes = 8,
            .cold_experts_per_layer = 8,
            .cold_slot_count = 16,
            .io_backend = be,
            .enable_ane_predictor = true,
        });
        defer cold_model.deinit(gpa);

        try std.testing.expect(cold_model.hasColdExperts());
        try std.testing.expect(cold_model.totalWiredBytes() < hot_model.totalWiredBytes());

        const st0 = cold_model.coldStats().?;
        try std.testing.expectEqual(@as(u32, 24), st0.total_cold_experts);
        try std.testing.expectEqual(be, st0.io_backend);
        try std.testing.expect(st0.ane_predictor_active);
        try std.testing.expect(st0.ane_predictor_uses_ne);

        // 100% bit-for-bit decode parity vs all-hot baseline!
        var cur: u32 = hot_seq[0];
        for (0..8) |s| {
            const got = try cold_model.stepDecode(cur, @intCast(s));
            try std.testing.expectEqual(hot_seq[s + 1], got);
            cur = got;
        }

        // 100% bit-for-bit verifyTree parity on cold-expert model!
        cold_model.resetKvCache();
        for (0..3) |s| try cold_model.prefillToken(hot_seq[s], @intCast(s));
        const tree_toks = [_]u32{ hot_seq[3], hot_seq[4], hot_seq[5] };
        const tree_pos = [_]u32{ 3, 4, 5 };
        const tree_masks = [_]u64{ 0b001, 0b011, 0b111 };
        const vr = try cold_model.verifyTree(&tree_toks, &tree_pos, &tree_masks, 3, true);
        try std.testing.expectEqual(hot_seq[4], vr.argmax_tokens[0]);
        try std.testing.expectEqual(hot_seq[5], vr.argmax_tokens[1]);
        try std.testing.expectEqual(hot_seq[6], vr.argmax_tokens[2]);

        const st1 = cold_model.coldStats().?;
        try std.testing.expect(st1.cache_telemetry.hot_hits > 0);
        try std.testing.expect(st1.cache_telemetry.totalColdAcquires() > 0);
        try std.testing.expect(st1.cache_telemetry.bytes_read > 0);

        // Verify D7 cold-mask export reports sampled layers.
        var cm: [MAX_EXPERT_PRED_LAYERS]tree_mod.ExpertBitset = undefined;
        try std.testing.expectEqual(cfg.num_hidden_layers, cold_model.fillSampledColdMasks(&cm));
    }
    const vm1 = try vmstat.Snapshot.capture();
    try vmstat.checkProcessNoSwap(vm0, vm1);
}

test "M4 G6 runLayerFfnChunk and A1 prefillHybridWavefront run zero-copy 2-chunk ANE/GPU prefill" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { cfg: ModelConfig, spec: SynthDTypeSpec }{
        .{
            .cfg = .{
                .arch = .qwen3_dense,
                .quant_bits = null,
                .default_float_dtype = .bf16,
                .vocab_size = 192,
                .hidden_size = 128,
                .num_hidden_layers = 2,
                .num_attention_heads = 4,
                .num_key_value_heads = 2,
                .head_dim = 64,
                .intermediate_size = 256,
                .tie_word_embeddings = true,
            },
            .spec = .{
                .linear_dtype = .bf16,
                .embed_dtype = .bf16,
                .norm_dtype = .bf16,
                .use_weight_suffix = true,
            },
        },
        .{
            .cfg = .{
                .arch = .qwen3_moe,
                .quant_bits = .q3,
                .default_float_dtype = .bf16,
                .vocab_size = 192,
                .hidden_size = 128,
                .num_hidden_layers = 2,
                .num_attention_heads = 4,
                .num_key_value_heads = 2,
                .head_dim = 64,
                .moe_intermediate_size = 128,
                .num_experts = 8,
                .num_experts_per_tok = 2,
                .norm_topk_prob = true,
            },
            .spec = .{
                .linear_dtype = .q3_affine,
                .embed_dtype = .q3_affine,
                .norm_dtype = .bf16,
                .router_dtype = .q3_affine,
                .expert_dtype = .q3_affine,
            },
        },
    };

    for (cases, 0..) |tc, ci| {
        const image = try buildSyntheticAmfImageWithSpec(gpa, tc.cfg, tc.spec, 5050 + ci);
        defer gpa.free(image);

        var model = try Qwen3Model.loadFromBytes(gpa, image, tc.cfg, .{
            .max_seq_len = 192,
            .chunk_tokens = 64,
            .max_tree_nodes = 16,
            .prefill_mode = .hybrid,
            .enable_hybrid_prefill = true,
            .hybrid_max_bucket = 128,
        });
        defer model.deinit(gpa);

        try std.testing.expect(model.hasHybridPrefill());

        var prompt: [128]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast((i * 7 + 5) % tc.cfg.vocab_size);

        const res = try model.prefillHybridWavefront(&prompt, true);
        try std.testing.expectEqual(@as(u32, 128), res.tokens_prefilled);
        try std.testing.expectEqual(@as(u32, 128), model.seq_len);
        try std.testing.expect(res.argmax_token < tc.cfg.vocab_size);
        try std.testing.expectEqual(@as(u32, 3), res.wavefront_stats.overlapped_steps);
        try std.testing.expect(res.all_outputs_zero_copy);
        try std.testing.expect(res.all_buckets_use_ane);

        // Decode seamlessly right after hybrid wavefront prefill over the ANE-written KV tiles!
        const next_tok = try model.stepDecode(res.argmax_token, 128);
        try std.testing.expect(next_tok < tc.cfg.vocab_size);
        for (model.readLogitsF16()) |lv| {
            try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(lv))));
        }
    }
}

test "M4.5 W15 single-owner sme2_panel64 routers and all-linear match row_major GPU decode and verifyTree" {
    const gpa = std.testing.allocator;

    // 1. MoE q3_affine with single-owner `sme2_panel64` routers-only (`--targets routers`)
    {
        const cfg: ModelConfig = .{
            .arch = .qwen3_moe,
            .quant_bits = .q3,
            .default_float_dtype = .bf16,
            .vocab_size = 128,
            .hidden_size = 128,
            .num_hidden_layers = 2,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .moe_intermediate_size = 128,
            .num_experts = 16,
            .num_experts_per_tok = 2,
            .norm_topk_prob = true,
        };
        const row_img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
            .linear_dtype = .q3_affine,
            .embed_dtype = .q3_affine,
            .norm_dtype = .bf16,
            .router_dtype = .q3_affine,
            .expert_dtype = .q3_affine,
        }, 0x4501);
        defer gpa.free(row_img);
        const sme_img = try repackAmfBytesToSme2(gpa, row_img, .routers, null);
        defer gpa.free(sme_img);

        var gpu_model = try Qwen3Model.loadFromBytes(gpa, row_img, cfg, .{
            .max_seq_len = 32,
            .chunk_tokens = 16,
            .max_tree_nodes = 8,
            .sme_router_mode = .gpu,
        });
        defer gpu_model.deinit(gpa);
        var sme_model = try Qwen3Model.loadFromBytes(gpa, sme_img, cfg, .{
            .max_seq_len = 32,
            .chunk_tokens = 16,
            .max_tree_nodes = 8,
            .sme_router_mode = .auto,
        });
        defer sme_model.deinit(gpa);

        try std.testing.expect(!gpu_model.hasSme2Weights());
        try std.testing.expect(sme_model.hasSme2Weights());
        const cal = sme_model.routerPredCalibration();
        try std.testing.expectEqual(RouterPredBackend.sme2_single_owner, cal.backend);
        try std.testing.expectEqual(@as(u64, 0), cal.bank_bytes); // single-owner: ZERO duplicate RAM!

        var cur_g: u32 = 11;
        var cur_s: u32 = 11;
        for (0..5) |step| {
            cur_g = try gpu_model.stepDecode(cur_g, @intCast(step));
            cur_s = try sme_model.stepDecode(cur_s, @intCast(step));
            try std.testing.expectEqual(cur_g, cur_s);
        }

        // Verify tree parity as well.
        gpu_model.resetKvCache();
        sme_model.resetKvCache();
        try gpu_model.prefillToken(11, 0);
        try sme_model.prefillToken(11, 0);
        const toks = [_]u32{ 5, 19, 37, 73 };
        const pos = [_]u32{ 1, 2, 2, 3 };
        const masks = [_]u64{ 0b0001, 0b0011, 0b0101, 0b1011 };
        const vr_g = try gpu_model.verifyTree(&toks, &pos, &masks, 1, true);
        const vr_s = try sme_model.verifyTree(&toks, &pos, &masks, 1, true);
        try std.testing.expectEqualSlices(u32, vr_g.argmax_tokens, vr_s.argmax_tokens);
    }

    // 2. MoE q4_affine all-linear with cold-tagged `ldnt1b` experts (`--targets all-linear`)
    {
        const cfg: ModelConfig = .{
            .arch = .qwen3_moe,
            .quant_bits = .q4,
            .default_float_dtype = .f16,
            .vocab_size = 96,
            .hidden_size = 128,
            .num_hidden_layers = 2,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .moe_intermediate_size = 128,
            .num_experts = 8,
            .num_experts_per_tok = 2,
            .norm_topk_prob = true,
        };
        const row_img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
            .linear_dtype = .q4_affine,
            .embed_dtype = .f16,
            .norm_dtype = .f16,
            .router_dtype = .f16,
            .expert_dtype = .q4_affine,
        }, 0x4502);
        defer gpa.free(row_img);
        const sme_img = try repackAmfBytesToSme2(gpa, row_img, .all_linear, 4);
        defer gpa.free(sme_img);

        var gpu_model = try Qwen3Model.loadFromBytes(gpa, row_img, cfg, .{
            .max_seq_len = 32,
            .chunk_tokens = 16,
            .max_tree_nodes = 8,
            .sme_router_mode = .gpu,
        });
        defer gpu_model.deinit(gpa);
        var sme_model = try Qwen3Model.loadFromBytes(gpa, sme_img, cfg, .{
            .max_seq_len = 32,
            .chunk_tokens = 16,
            .max_tree_nodes = 8,
            .sme_router_mode = .auto,
        });
        defer sme_model.deinit(gpa);

        try std.testing.expect(sme_model.hasSme2Weights());
        var cur: u32 = 7;
        for (0..4) |step| {
            const g_tok = try gpu_model.stepDecode(cur, @intCast(step));
            const s_tok = try sme_model.stepDecode(cur, @intCast(step));
            try std.testing.expectEqual(g_tok, s_tok);
            var max_diff: f32 = 0.0;
            for (gpu_model.readLogitsF16(), sme_model.readLogitsF16()) |a, b| {
                const d = @abs(@as(f32, @floatCast(a)) - @as(f32, @floatCast(b)));
                if (d > max_diff) max_diff = d;
            }
            try std.testing.expect(max_diff < 0.05);
            cur = g_tok;
        }
    }

    // 3. Dense bf16 all-linear (`--targets all-linear`)
    {
        const cfg: ModelConfig = .{
            .arch = .qwen3_dense,
            .quant_bits = null,
            .default_float_dtype = .bf16,
            .vocab_size = 96,
            .hidden_size = 128,
            .num_hidden_layers = 2,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .intermediate_size = 192,
            .tie_word_embeddings = false,
        };
        const row_img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
            .linear_dtype = .bf16,
            .embed_dtype = .bf16,
            .norm_dtype = .bf16,
            .use_weight_suffix = true,
        }, 0x4503);
        defer gpa.free(row_img);
        const sme_img = try repackAmfBytesToSme2(gpa, row_img, .all_linear, null);
        defer gpa.free(sme_img);

        var gpu_model = try Qwen3Model.loadFromBytes(gpa, row_img, cfg, .{
            .max_seq_len = 32,
            .chunk_tokens = 16,
            .max_tree_nodes = 8,
        });
        defer gpu_model.deinit(gpa);
        var sme_model = try Qwen3Model.loadFromBytes(gpa, sme_img, cfg, .{
            .max_seq_len = 32,
            .chunk_tokens = 16,
            .max_tree_nodes = 8,
        });
        defer sme_model.deinit(gpa);

        const toks = [_]u32{ 3, 9, 15, 21 };
        const pos = [_]u32{ 0, 1, 1, 2 };
        const masks = [_]u64{ 0b0001, 0b0011, 0b0101, 0b1011 };
        const vr_g = try gpu_model.verifyTree(&toks, &pos, &masks, 0, true);
        const vr_s = try sme_model.verifyTree(&toks, &pos, &masks, 0, true);
        try std.testing.expectEqualSlices(u32, vr_g.argmax_tokens, vr_s.argmax_tokens);
    }
}

test "M4.5 C13 L2-resident SME2 router prediction matches GPU bitsets and calibrates automatically" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .default_float_dtype = .bf16,
        .vocab_size = 128,
        .hidden_size = 256,
        .num_hidden_layers = 8,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 32,
        .num_experts_per_tok = 4,
        .norm_topk_prob = true,
    };
    const image = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .q3_affine,
        .norm_dtype = .bf16,
        .router_dtype = .bf16,
        .expert_dtype = .q3_affine,
    }, 0x4513);
    defer gpa.free(image);

    var model = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{
        .max_seq_len = 32,
        .chunk_tokens = 16,
        .max_tree_nodes = 16,
        .sme_router_mode = .auto,
    });
    defer model.deinit(gpa);

    const caps = try sme.SmeCaps.probe();
    const cal = model.routerPredCalibration();
    if (caps.supportsSme2()) {
        try std.testing.expectEqual(RouterPredBackend.sme2, cal.backend);
        try std.testing.expect(cal.sme2_us > 0.0 and cal.gpu_us > 0.0);
        try std.testing.expect(cal.sme2_us < cal.gpu_us);
        try std.testing.expect(cal.bank_bytes > 0);
        try std.testing.expectEqual(@as(u32, 8), cal.sampled_layers);
    }

    const toks = [_]u32{ 1, 7, 19, 43, 61, 89, 103, 121 };
    var gpu_bs: [8 * MAX_EXPERT_PRED_LAYERS]tree_mod.ExpertBitset = undefined;
    var sme_bs: [8 * MAX_EXPERT_PRED_LAYERS]tree_mod.ExpertBitset = undefined;
    const s_g = try model.predictMoEExpertsForTokensGpu(&toks, &gpu_bs);
    const s_s = try model.predictMoEExpertsForTokensSme2(&toks, &sme_bs);
    try std.testing.expectEqual(s_g, s_s);
    try std.testing.expectEqual(@as(u32, 8), s_s);

    var overlap: usize = 0;
    const total = toks.len * @as(usize, s_s) * cfg.num_experts_per_tok;
    for (0..toks.len * s_s) |i| {
        try std.testing.expectEqual(cfg.num_experts_per_tok, sme_bs[i].count());
        overlap += gpu_bs[i].intersectWith(sme_bs[i]).count();
    }
    // Folded f16 L2 router bank agrees >98% with GPU top-K expert sets.
    try std.testing.expect(@as(f64, @floatFromInt(overlap)) / @as(f64, @floatFromInt(total)) >= 0.98);
}

test "M4.5 C12 evalSwiGluExpertSme2 non-temporal ldnt1b matches FP32 reference across bf16, q4 and q3" {
    const gpa = std.testing.allocator;
    var disp = try sme.SmeDispatcher.init(gpa, .{});
    defer disp.deinit();

    const m: usize = 6;
    const h: usize = 128;
    const inter: usize = 64;
    const dtypes = [_]sme.PanelDType{ .bf16, .q4_affine, .q3_affine, .q2_affine };

    var rng_st: u64 = 0x51C1_0045;
    for (dtypes) |dt| {
        const act_fdt: quant.FloatDType = if (dt.activationIsBf16()) .bf16 else .f16;
        const x_u16 = try gpa.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), m * h);
        defer gpa.free(x_u16);
        const x_f32 = try gpa.alloc(f32, m * h);
        defer gpa.free(x_f32);
        const resid_f32 = try gpa.alloc(f32, m * h);
        defer gpa.free(resid_f32);
        for (0..m * h) |i| {
            const v = (@as(f32, @floatFromInt(nextRng(&rng_st) & 0xFFFF)) / 32768.0 - 1.0) * 0.5;
            x_u16[i] = quant.f32ToFloatBits(act_fdt, v);
            x_f32[i] = quant.floatBitsToF32(act_fdt, x_u16[i]);
            resid_f32[i] = (@as(f32, @floatFromInt(nextRng(&rng_st) & 0xFFFF)) / 32768.0 - 1.0) * 0.25;
        }

        const gate_bytes = try sme.packedBlobBytes(dt, inter, h);
        const down_bytes = try sme.packedBlobBytes(dt, h, inter);
        const gate_p = try gpa.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), gate_bytes);
        defer gpa.free(gate_p);
        const up_p = try gpa.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), gate_bytes);
        defer gpa.free(up_p);
        const down_p = try gpa.alignedAlloc(u8, .fromByteUnits(sme.SVL_BYTES), down_bytes);
        defer gpa.free(down_p);

        const gate_ref = try gpa.alloc(f32, inter * h);
        defer gpa.free(gate_ref);
        const up_ref = try gpa.alloc(f32, inter * h);
        defer gpa.free(up_ref);
        const down_ref = try gpa.alloc(f32, h * inter);
        defer gpa.free(down_ref);

        if (!dt.isQuantized()) {
            const g_u16 = try gpa.alloc(u16, inter * h);
            defer gpa.free(g_u16);
            const u_u16 = try gpa.alloc(u16, inter * h);
            defer gpa.free(u_u16);
            const d_u16 = try gpa.alloc(u16, h * inter);
            defer gpa.free(d_u16);
            for (0..inter * h) |i| {
                const gv = (@as(f32, @floatFromInt(nextRng(&rng_st) & 0xFFFF)) / 32768.0 - 1.0) * 0.2;
                const uv = (@as(f32, @floatFromInt(nextRng(&rng_st) & 0xFFFF)) / 32768.0 - 1.0) * 0.2;
                g_u16[i] = quant.f32ToFloatBits(act_fdt, gv);
                u_u16[i] = quant.f32ToFloatBits(act_fdt, uv);
                gate_ref[i] = quant.floatBitsToF32(act_fdt, g_u16[i]);
                up_ref[i] = quant.floatBitsToF32(act_fdt, u_u16[i]);
            }
            for (0..h * inter) |i| {
                const dv = (@as(f32, @floatFromInt(nextRng(&rng_st) & 0xFFFF)) / 32768.0 - 1.0) * 0.2;
                d_u16[i] = quant.f32ToFloatBits(act_fdt, dv);
                down_ref[i] = quant.floatBitsToF32(act_fdt, d_u16[i]);
            }
            try sme.packDensePanel64(dt, g_u16, inter, h, gate_p);
            try sme.packDensePanel64(dt, u_u16, inter, h, up_p);
            try sme.packDensePanel64(dt, d_u16, h, inter, down_p);
        } else {
            const mask: u8 = switch (dt) {
                .q4_affine => 0x0F,
                .q3_affine => 0x07,
                .q2_affine => 0x03,
                else => unreachable,
            };
            const g_codes = try gpa.alloc(u8, inter * h);
            defer gpa.free(g_codes);
            const u_codes = try gpa.alloc(u8, inter * h);
            defer gpa.free(u_codes);
            const d_codes = try gpa.alloc(u8, h * inter);
            defer gpa.free(d_codes);
            const g_sb = try gpa.alloc(quant.ScaleBias, inter * (h / 64));
            defer gpa.free(g_sb);
            const u_sb = try gpa.alloc(quant.ScaleBias, inter * (h / 64));
            defer gpa.free(u_sb);
            const d_sb = try gpa.alloc(quant.ScaleBias, h * (inter / 64));
            defer gpa.free(d_sb);
            for (g_sb) |*sb| sb.* = .{ .scale = 0.04, .bias = -0.15 };
            for (u_sb) |*sb| sb.* = .{ .scale = 0.04, .bias = -0.15 };
            for (d_sb) |*sb| sb.* = .{ .scale = 0.04, .bias = -0.15 };
            for (0..inter) |r| {
                for (0..h) |c| {
                    g_codes[r * h + c] = @as(u8, @truncate(nextRng(&rng_st))) & mask;
                    u_codes[r * h + c] = @as(u8, @truncate(nextRng(&rng_st))) & mask;
                    const gsb = g_sb[r * (h / 64) + c / 64];
                    const usb = u_sb[r * (h / 64) + c / 64];
                    gate_ref[r * h + c] = @as(f32, @floatFromInt(g_codes[r * h + c])) * @as(f32, @floatCast(gsb.scale)) + @as(f32, @floatCast(gsb.bias));
                    up_ref[r * h + c] = @as(f32, @floatFromInt(u_codes[r * h + c])) * @as(f32, @floatCast(usb.scale)) + @as(f32, @floatCast(usb.bias));
                }
            }
            for (0..h) |r| {
                for (0..inter) |c| {
                    d_codes[r * inter + c] = @as(u8, @truncate(nextRng(&rng_st))) & mask;
                    const dsb = d_sb[r * (inter / 64) + c / 64];
                    down_ref[r * inter + c] = @as(f32, @floatFromInt(d_codes[r * inter + c])) * @as(f32, @floatCast(dsb.scale)) + @as(f32, @floatCast(dsb.bias));
                }
            }
            try sme.packQuantAffinePanel64(dt, g_codes, g_sb, inter, h, gate_p);
            try sme.packQuantAffinePanel64(dt, u_codes, u_sb, inter, h, up_p);
            try sme.packQuantAffinePanel64(dt, d_codes, d_sb, h, inter, down_p);
        }

        const up_scratch = try gpa.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m * inter);
        defer gpa.free(up_scratch);
        const inter_u16 = try gpa.alignedAlloc(u16, .fromByteUnits(sme.SVL_BYTES), m * inter);
        defer gpa.free(inter_u16);
        const out_f32 = try gpa.alignedAlloc(f32, .fromByteUnits(sme.SVL_BYTES), m * h);
        defer gpa.free(out_f32);

        try Qwen3Model.evalSwiGluExpertSme2(
            &disp,
            dt,
            .affine_scale_bias,
            .non_temporal,
            gate_p,
            up_p,
            down_p,
            x_u16,
            up_scratch,
            inter_u16,
            out_f32,
            resid_f32,
            m,
            h,
            inter,
        );

        const ref_up = try gpa.alloc(f32, m * inter);
        defer gpa.free(ref_up);
        const ref_act = try gpa.alloc(f32, m * inter);
        defer gpa.free(ref_act);
        const ref_out = try gpa.alloc(f32, m * h);
        defer gpa.free(ref_out);
        sme.matmulRowMajorRefF32(x_f32, up_ref, null, .none, ref_up, m, inter, h);
        sme.matmulRowMajorRefF32(x_f32, gate_ref, ref_up, .swiglu_gate_up, ref_act, m, inter, h);
        for (ref_act) |*v| v.* = quant.floatBitsToF32(act_fdt, quant.f32ToFloatBits(act_fdt, v.*));
        sme.matmulRowMajorRefF32(ref_act, down_ref, resid_f32, .add_residual, ref_out, m, h, inter);

        for (out_f32, ref_out) |got, exp| {
            try std.testing.expectApproxEqAbs(exp, got, 1e-2);
        }
    }
}

test "M4.5 D11 sampleFromLastLogits uses Secure Enclave TRNG and replays bit-exact with explicit seed" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = null,
        .default_float_dtype = .bf16,
        .vocab_size = 128,
        .hidden_size = 64,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .tie_word_embeddings = true,
    };
    const img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
    }, 0xD110);
    defer gpa.free(img);

    var model = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{ .max_seq_len = 16, .chunk_tokens = 16 });
    defer model.deinit(gpa);

    _ = try model.stepDecode(5, 0);
    const p_res = try gpa.alloc(f32, cfg.vocab_size);
    defer gpa.free(p_res);

    var trng_a = try rng_mod.RequestRng.init(null);
    const trng_b = try rng_mod.RequestRng.init(null);
    try std.testing.expectEqual(rng_mod.SeedSource.hardware_trng, trng_a.seedSource());
    try std.testing.expect(trng_a.seed_used != trng_b.seed_used);

    var seq_a: [8]u32 = undefined;
    for (&seq_a) |*t| t.* = try model.sampleFromLastLogits(0.8, trng_a.random(), p_res);

    var replay = try rng_mod.RequestRng.init(trng_a.seed_used);
    try std.testing.expectEqual(rng_mod.SeedSource.explicit, replay.seedSource());
    var seq_replay: [8]u32 = undefined;
    for (&seq_replay) |*t| t.* = try model.sampleFromLastLogits(0.8, replay.random(), p_res);
    try std.testing.expectEqualSlices(u32, &seq_a, &seq_replay);
}

test "M5 G13 Qwen3Model heterogeneous per-expert MoE ({q2,q3,q4,f16,bf16}) matches CPU fp32 ref on decode and verifyTree" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q2,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 10,
        .num_experts_per_tok = 4,
        .norm_topk_prob = true,
        .tie_word_embeddings = false,
    };
    const all5 = [_]quant.WeightDType{ .q2_affine, .q3_affine, .q4_affine, .f16, .bf16 };
    const img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .q4_affine,
        .norm_dtype = .f16,
        .router_dtype = .q2_affine,
        .expert_dtypes_cycle = &all5,
    }, 0x5150_A115);
    defer gpa.free(img);

    var model = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 32,
        .chunk_tokens = 16,
        .max_tree_nodes = 8,
    });
    defer model.deinit(gpa);

    // Static metadata verification for SpecEngine D7 pruning.
    try std.testing.expect(model.isHeterogeneousMoe());
    try std.testing.expectEqual(@as(usize, 20), model.expertBytesFlatU32().len);
    for (0..cfg.num_hidden_layers) |l| {
        for (0..cfg.num_experts) |e| {
            const exp_dt = all5[(l + e) % all5.len];
            try std.testing.expectEqual(exp_dt, model.expertDType(l, e));
            const exp_b = try moe.singleExpertBytesForDType(exp_dt, cfg.hidden_size, cfg.moe_intermediate_size);
            try std.testing.expectEqual(exp_b, model.expertBytes(l, e));
            try std.testing.expectEqual(@as(u32, @intCast(exp_b)), model.expertBytesFlatU32()[l * cfg.num_experts + e]);
        }
    }

    var cpu = try CpuTransformerRef.init(gpa, img, cfg, 32);
    defer cpu.deinit(gpa);

    // 1. Multi-step decode parity vs CPU fp32 reference.
    const prompt = [_]u32{ 3, 17, 42, 9 };
    for (prompt, 0..) |tok, pos| {
        const gpu_next = try model.stepDecode(tok, @intCast(pos));
        const cpu_next = try cpu.step(gpa, tok, @intCast(pos));
        try std.testing.expectEqual(cpu_next, gpu_next);
        const gpu_logits = model.readLogitsF16();
        for (cpu.logits, 0..) |exp, i| {
            const got: f32 = @floatCast(gpu_logits[i]);
            try std.testing.expectApproxEqAbs(exp, got, @max(0.06, @abs(exp) * 0.04));
        }
    }

    // 2. Speculative tree verifyTree parity (4-node chain) vs sequential CPU ref.
    const tree_toks = [_]u32{ 11, 25, 61, 88 };
    const tree_pos = [_]u32{ 4, 5, 6, 7 };
    const tree_masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1111 };
    const vr = try model.verifyTree(&tree_toks, &tree_pos, &tree_masks, 4, true);
    for (tree_toks, 0..) |tok, i| {
        const cpu_next = try cpu.step(gpa, tok, tree_pos[i]);
        try std.testing.expectEqual(cpu_next, vr.argmax_tokens[i]);
    }
}

test "M5 ADR-0017 rejects intra-expert dtype mismatch and preserves uniform MoE fast path" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q2,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
        .tie_word_embeddings = true,
    };

    // 1. Mismatched up_proj inside expert 0 MUST fail with error.UnexpectedTensorDType.
    const bad_img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .q4_affine,
        .expert_dtype = .q2_affine,
        .mismatch_expert0_up = true,
    }, 0xBAD_E001);
    defer gpa.free(bad_img);
    try std.testing.expectError(
        error.UnexpectedTensorDType,
        Qwen3Model.loadFromBytes(gpa, bad_img, cfg, .{ .max_seq_len = 16, .chunk_tokens = 16 }),
    );

    // 2. Uniform q2_affine MoE keeps `isHeterogeneousMoe() == false` (untouched fast path) and matches CPU ref.
    const uni_img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q2_affine,
        .embed_dtype = .q2_affine,
        .router_dtype = .q2_affine,
        .expert_dtype = .q2_affine,
    }, 0x0002_0002);
    defer gpa.free(uni_img);

    var uni_model = try Qwen3Model.loadFromBytes(gpa, uni_img, cfg, .{ .max_seq_len = 16, .chunk_tokens = 16 });
    defer uni_model.deinit(gpa);
    try std.testing.expect(!uni_model.isHeterogeneousMoe());

    var uni_cpu = try CpuTransformerRef.init(gpa, uni_img, cfg, 16);
    defer uni_cpu.deinit(gpa);
    for ([_]u32{ 5, 29, 77 }, 0..) |tok, pos| {
        const g = try uni_model.stepDecode(tok, @intCast(pos));
        const c = try uni_cpu.step(gpa, tok, @intCast(pos));
        try std.testing.expectEqual(c, g);
    }
}

test "M5 G13 mixed per-layer dense Qwen3 ({q2,q3,q4,bf16}) matches CPU fp32 ref" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q2,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 4,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 192,
        .tie_word_embeddings = false,
    };
    const layer_dts = [_]quant.WeightDType{ .bf16, .q4_affine, .q3_affine, .q2_affine };
    const img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .q4_affine,
        .norm_dtype = .bf16,
        .layer_linear_dtypes_cycle = &layer_dts,
    }, 0xDE11_5E05);
    defer gpa.free(img);

    var model = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 16,
        .chunk_tokens = 16,
        .max_tree_nodes = 4,
    });
    defer model.deinit(gpa);
    try std.testing.expect(!model.isHeterogeneousMoe());

    var cpu = try CpuTransformerRef.init(gpa, img, cfg, 16);
    defer cpu.deinit(gpa);
    for ([_]u32{ 2, 19, 63 }, 0..) |tok, pos| {
        const g = try model.stepDecode(tok, @intCast(pos));
        const c = try cpu.step(gpa, tok, @intCast(pos));
        try std.testing.expectEqual(c, g);
        const gpu_logits = model.readLogitsF16();
        for (cpu.logits, 0..) |exp, i| {
            const got: f32 = @floatCast(gpu_logits[i]);
            try std.testing.expectApproxEqAbs(exp, got, @max(0.06, @abs(exp) * 0.04));
        }
    }
}

test "M5 pure-CPU SME2 stepDraftTreeBatch and prefillChunk match GPU row_major parity" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 192,
        .tie_word_embeddings = true,
    };
    const layer_dts = [_]quant.WeightDType{ .q4_affine, .q3_affine };
    const row_img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .q4_affine,
        .norm_dtype = .bf16,
        .layer_linear_dtypes_cycle = &layer_dts,
    }, 0x5EE2_D801);
    defer gpa.free(row_img);

    const sme_img = try repackAmfBytesToSme2(gpa, row_img, .all_linear, null);
    defer gpa.free(sme_img);

    var gpu_m = try Qwen3Model.loadFromBytes(gpa, row_img, cfg, .{
        .max_seq_len = 32,
        .chunk_tokens = 8,
        .max_tree_nodes = 16,
    });
    defer gpu_m.deinit(gpa);
    try std.testing.expect(!gpu_m.hasPureCpuSme2Draft());

    var sme_m = try Qwen3Model.loadFromBytes(gpa, sme_img, cfg, .{
        .max_seq_len = 32,
        .chunk_tokens = 8,
        .max_tree_nodes = 16,
    });
    defer sme_m.deinit(gpa);
    try std.testing.expect(sme_m.hasPureCpuSme2Draft());

    // 1. Prefill chunk (across chunk boundary `chunk_tokens = 8`) must match top-1 token.
    const prompt = [_]u32{ 3, 17, 42, 9, 61, 88, 12, 5, 77 };
    const gpu_p0 = try gpu_m.prefillChunk(prompt[0..6], 0, false);
    const sme_p0 = try sme_m.prefillChunk(prompt[0..6], 0, false);
    try std.testing.expectEqual(gpu_p0, sme_p0);
    const gpu_p1 = try gpu_m.prefillChunk(prompt[6..9], 6, true);
    const sme_p1 = try sme_m.prefillChunk(prompt[6..9], 6, true);
    try std.testing.expectEqual(gpu_p1, sme_p1);
    try std.testing.expectEqual(gpu_m.seq_len, sme_m.seq_len);

    // 2. Tree-draft batch (3 nodes across 2 branches, `logits_last_row_only = false`, `commit_kv = false`).
    const toks = [_]u32{ gpu_p1, 21, 34 };
    const pos = [_]u32{ 9, 10, 10 };
    const masks = [_]u64{ 0b001, 0b011, 0b101 };
    const gpu_cands = try gpu_m.stepDraftTreeBatch(&toks, &pos, 0, &masks, 9, 3, false, false, null);
    const sme_cands = try sme_m.stepDraftTreeBatch(&toks, &pos, 0, &masks, 9, 3, false, false, null);
    try std.testing.expectEqual(gpu_cands.len, sme_cands.len);
    for (0..toks.len) |r| {
        try std.testing.expectEqual(gpu_cands[r * 3].token_id, sme_cands[r * 3].token_id);
        try std.testing.expectApproxEqAbs(gpu_cands[r * 3].prob, sme_cands[r * 3].prob, 0.03);
    }
}

test "M6.5 R5 Qwen3Model tiered q8 retired KV recycles IOSurface tiles and matches fp16 decode/tree-verify" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = null,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 192,
        .tie_word_embeddings = true,
    };
    const img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .f16,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0xA65_0001);
    defer gpa.free(img);

    // Reference: pure fp16 IOSurface across 4 chunks (chunk_tokens = 8, max_seq_len = 32).
    var fp16_m = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 32,
        .chunk_tokens = 8,
        .max_tree_nodes = 8,
        .kv_retire_q8_after_chunks = 0,
    });
    defer fp16_m.deinit(gpa);

    // Tiered R5: keep at most 1 active chunk, retire completed chunks to group-64 q8.
    var tiered_m = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 32,
        .chunk_tokens = 8,
        .max_tree_nodes = 8,
        .kv_retire_q8_after_chunks = 1,
    });
    defer tiered_m.deinit(gpa);

    try std.testing.expect(tiered_m.kvRetireEnabled());
    try std.testing.expect(tiered_m.activeKvWiredBytes() < fp16_m.activeKvWiredBytes());
    try std.testing.expect(tiered_m.retiredKvWiredBytes() > 0);

    // Prefill 18 tokens (crosses 2 full 8-token chunks -> 2 chunks retired!).
    var prompt: [18]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast((i * 11 + 5) % cfg.vocab_size);

    const fp16_first = try fp16_m.prefillPrompt(&prompt, true);
    const tiered_first = try tiered_m.prefillPrompt(&prompt, true);
    try std.testing.expectEqual(@as(u32, 2), tiered_m.retiredKvChunks());
    try std.testing.expectEqual(@as(u64, 2), tiered_m.kvRetireEvents());
    try std.testing.expectEqual(fp16_first, tiered_first);

    // Decode 8 more tokens crossing chunk 2 -> chunk 3 retirement with zero steady-state heap allocs.
    var tok_f = fp16_first;
    var tok_t = tiered_first;
    // Warm up 2 decode steps so both Metal 4 command-buffer ring frames cache their encoder state.
    for (0..2) |w| {
        const pos: u32 = @intCast(prompt.len + w);
        tok_f = try fp16_m.stepDecode(tok_f, pos);
        tok_t = try tiered_m.stepDecode(tok_t, pos);
        try std.testing.expectEqual(tok_f, tok_t);
    }
    const snap_before = try vmstat.Snapshot.capture();
    for (2..8) |step| {
        const pos: u32 = @intCast(prompt.len + step);
        tok_f = try fp16_m.stepDecode(tok_f, pos);
        tok_t = try tiered_m.stepDecode(tok_t, pos);
        try std.testing.expectEqual(tok_f, tok_t);
        const lf = fp16_m.readLastLogitsF16();
        const lt = tiered_m.readLastLogitsF16();
        var max_diff: f32 = 0.0;
        for (lf, lt) |a, b| {
            max_diff = @max(max_diff, @abs(@as(f32, @floatCast(a)) - @as(f32, @floatCast(b))));
        }
        try std.testing.expect(max_diff < 0.05);
    }
    const snap_after = try vmstat.Snapshot.capture();
    try std.testing.expectEqual(@as(u32, 3), tiered_m.retiredKvChunks());
    try vmstat.checkProcessNoSwap(snap_before, snap_after);

    // Verify speculative tree verification over 3 retired chunks + active chunk!
    const tree_toks = [_]u32{ tok_t, 7, 19, 31 };
    const tree_pos = [_]u32{ 26, 27, 27, 28 };
    const tree_masks = [_]u64{ 0b0001, 0b0011, 0b0101, 0b1011 };
    const vr_f = try fp16_m.verifyTree(&tree_toks, &tree_pos, &tree_masks, 26, true);
    const vr_t = try tiered_m.verifyTree(&tree_toks, &tree_pos, &tree_masks, 26, true);
    for (0..tree_toks.len) |i| {
        try std.testing.expectEqual(vr_f.argmax_tokens[i], vr_t.argmax_tokens[i]);
    }

    // Reset must restore clean retired pool and allow fresh reuse.
    tiered_m.resetKvCache();
    try std.testing.expectEqual(@as(u32, 0), tiered_m.retiredKvChunks());
    const reuse_tok = try tiered_m.prefillPrompt(prompt[0..10], true);
    try std.testing.expectEqual(@as(u32, 1), tiered_m.retiredKvChunks());
    try std.testing.expect(reuse_tok < cfg.vocab_size);
}

test "M6.5 C14+R8 Qwen3BatchRuntime continuous batching + PrefixCache CoW + D11 determinism" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
        .tie_word_embeddings = false,
    };
    const img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0xC14_8801);
    defer gpa.free(img);

    var serial_m = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
        .max_tree_nodes = 16,
    });
    defer serial_m.deinit(gpa);

    var batch_m = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
        .max_tree_nodes = 16,
    });
    defer batch_m.deinit(gpa);

    var rt = try Qwen3BatchRuntime.init(gpa, &batch_m, .{
        .max_slots = 4,
        .prefix_cache_chunks = 16,
    });
    defer rt.deinit(gpa);

    // 4 prompts sharing a 12-token prefix (1 full 8-tok chunk + 4-tok CoW tail) + distinct suffixes.
    const shared_prefix = [_]u32{ 3, 17, 42, 9, 61, 88, 12, 5, 77, 23, 54, 11 };
    const p0 = shared_prefix ++ [_]u32{ 1, 2, 3 };
    const p1 = shared_prefix ++ [_]u32{ 4, 5, 6 };
    const p2 = shared_prefix ++ [_]u32{ 7, 8, 9, 10 };
    const p3 = shared_prefix ++ [_]u32{ 4, 5, 6 }; // identical to p1, tested with explicit D11 seed!
    const prompts = [_][]const u32{ &p0, &p1, &p2, &p3 };
    const gen_len: usize = 6;

    // Reference serial greedy outputs for p0, p1, p2 and seeded T=0.8 output for p3.
    var ref_out: [4][gen_len]u32 = undefined;
    const p_res = try gpa.alloc(f32, cfg.vocab_size);
    defer gpa.free(p_res);
    for (prompts, 0..) |pr, idx| {
        serial_m.resetKvCache();
        var rng_s = rng_mod.RequestRng.initDeterministic(0xD11_BEEF);
        var tok = try serial_m.prefillPrompt(pr, true);
        if (idx == 3) {
            tok = try serial_m.sampleFromLastLogits(0.8, rng_s.random(), p_res);
        }
        ref_out[idx][0] = tok;
        for (1..gen_len) |step| {
            tok = try serial_m.stepDecode(tok, @intCast(pr.len + step - 1));
            if (idx == 3) {
                tok = try serial_m.sampleFromLastLogits(0.8, rng_s.random(), p_res);
            }
            ref_out[idx][step] = tok;
        }
    }

    // Run continuous batching: warm prefix with p0 first, then submit p1, p2, p3 concurrently!
    var sched = try batch_sched.BatchScheduler.init(gpa, .{
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 32,
        .max_prompt_tokens = 64,
    });
    defer sched.deinit(gpa);

    const Collector = struct {
        tokens: [4][gen_len]u32 = @splat(@splat(0)),
        counts: [4]usize = @splat(0),
        prefix_hits: [4]u32 = @splat(0),
        finished: [4]bool = @splat(false),

        fn onPrefillDone(ctx: *anyopaque, _: u16, tag: u64, _: u32, hit: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.prefix_hits[@intCast(tag)] = hit;
            return true;
        }
        fn onToken(ctx: *anyopaque, _: u16, tag: u64, tid: u32, _: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const i: usize = @intCast(tag);
            if (self.counts[i] < gen_len) {
                self.tokens[i][self.counts[i]] = tid;
                self.counts[i] += 1;
            }
            return true;
        }
        fn onFinish(ctx: *anyopaque, _: u16, tag: u64, _: batch_sched.FinishReason, _: u32, _: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.finished[@intCast(tag)] = true;
        }
    };
    var col: Collector = .{};
    const obs: batch_sched.StepObserver = .{
        .ctx = &col,
        .onPrefillDoneFn = Collector.onPrefillDone,
        .onTokenFn = Collector.onToken,
        .onFinishFn = Collector.onFinish,
    };
    const backend = rt.batchBackend();

    // Cold request 0 populates PrefixCache (block 0 + partial tail).
    _ = try sched.enqueue(prompts[0], .{ .request_id = 1, .user_tag = 0, .max_tokens = gen_len, .ignore_eos = true });
    while (sched.activeSlotCount() > 0) {
        _ = sched.step(backend, obs);
    }
    try std.testing.expectEqual(@as(u32, 0), col.prefix_hits[0]);
    try std.testing.expectEqualSlices(u32, &ref_out[0], &col.tokens[0]);

    // Warm concurrent batch of 3 requests (p1 greedy, p2 greedy, p3 T=0.8 seed=0xD11_BEEF).
    _ = try sched.enqueue(prompts[1], .{ .request_id = 2, .user_tag = 1, .max_tokens = gen_len, .ignore_eos = true });
    _ = try sched.enqueue(prompts[2], .{ .request_id = 3, .user_tag = 2, .max_tokens = gen_len, .ignore_eos = true });
    _ = try sched.enqueue(prompts[3], .{
        .request_id = 4,
        .user_tag = 3,
        .max_tokens = gen_len,
        .temperature = 0.8,
        .explicit_seed = 0xD11_BEEF,
        .ignore_eos = true,
    });

    // Warm first batch step, then verify zero steady-state heap allocations over remaining decode steps.
    _ = sched.step(backend, obs);
    const snap_before = try vmstat.Snapshot.capture();
    while (sched.activeSlotCount() > 0) {
        _ = sched.step(backend, obs);
    }
    const snap_after = try vmstat.Snapshot.capture();

    try vmstat.checkProcessNoSwap(snap_before, snap_after);
    try std.testing.expect(sched.telemetry().max_observed_batch_size >= 3);
    // All 3 warm requests must hit >= 12 shared prefix tokens (8 zero-copy + 4 CoW tail);
    // p1 and p3 share all 15 prompt tokens, so whichever prefills second hits 14 tokens!
    try std.testing.expectEqual(@as(u32, 12), col.prefix_hits[2]);
    const p1_p3_match = (col.prefix_hits[1] == 12 and col.prefix_hits[3] == 14) or
        (col.prefix_hits[1] == 14 and col.prefix_hits[3] == 12);
    try std.testing.expect(p1_p3_match);

    // Bit-exact parity for greedy slots AND D11 seeded T=0.8 slot under concurrent batching!
    try std.testing.expectEqualSlices(u32, &ref_out[1], &col.tokens[1]);
    try std.testing.expectEqualSlices(u32, &ref_out[2], &col.tokens[2]);
    try std.testing.expectEqualSlices(u32, &ref_out[3], &col.tokens[3]);

    // Every slot released cleanly: 0 pinned PrefixCache entries remain!
    const st = rt.stats();
    try std.testing.expectEqual(@as(u32, 0), st.prefix_cache_pinned_entries);
    try std.testing.expect(st.prefix_hits >= 3);
    try std.testing.expect(st.prefix_cow_copies >= 3);
}

test "M6.8 G15+G16+R9 Qwen3Model wide GPU prefill + prompt_tail pruning + scratch aliasing + canary + live-RAM" {
    const gpa = std.testing.allocator;

    const specs = [_]struct {
        cfg: ModelConfig,
        linear_dtype: quant.WeightDType,
        embed_dtype: quant.WeightDType,
        norm_dtype: quant.FloatDType,
        seed: u64,
    }{
        .{
            .cfg = .{
                .arch = .qwen3_moe,
                .quant_bits = .q4,
                .group_size = 64,
                .vocab_size = 128,
                .hidden_size = 128,
                .num_hidden_layers = 2,
                .num_attention_heads = 2,
                .num_key_value_heads = 1,
                .head_dim = 64,
                .moe_intermediate_size = 128,
                .num_experts = 4,
                .num_experts_per_tok = 2,
                .norm_topk_prob = true,
                .tie_word_embeddings = false,
            },
            .linear_dtype = .q4_affine,
            .embed_dtype = .f16,
            .norm_dtype = .f16,
            .seed = 0x68_A001,
        },
        .{
            .cfg = .{
                .arch = .qwen3_dense,
                .quant_bits = .q4,
                .group_size = 64,
                .vocab_size = 128,
                .hidden_size = 128,
                .num_hidden_layers = 2,
                .num_attention_heads = 2,
                .num_key_value_heads = 1,
                .head_dim = 64,
                .intermediate_size = 256,
                .tie_word_embeddings = true,
            },
            .linear_dtype = .bf16,
            .embed_dtype = .bf16,
            .norm_dtype = .bf16,
            .seed = 0x68_A002,
        },
    };

    var prompt: [150]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 17 + 5) % 120);

    for (specs) |sp| {
        const img = try buildSyntheticAmfImageWithSpec(gpa, sp.cfg, .{
            .linear_dtype = sp.linear_dtype,
            .embed_dtype = sp.embed_dtype,
            .norm_dtype = sp.norm_dtype,
        }, sp.seed);
        defer gpa.free(img);

        // Baseline legacy `tree64` mode (`max_tree_nodes = 16`, wide prefill off).
        var tree_m = try Qwen3Model.loadFromBytes(gpa, img, sp.cfg, .{
            .max_seq_len = 256,
            .chunk_tokens = 128,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .tree64,
            .startup_canary = true,
        });
        defer tree_m.deinit(gpa);
        try std.testing.expect(!tree_m.usesWideGpuPrefill());
        try std.testing.expect(tree_m.canary_result != null);
        try std.testing.expect(tree_m.canary_result.?.max_abs_err_q4 < 5.0e-2);

        // M6.8 `wide` mode (`wide_prefill_chunk_tokens = 128`, `P0-B1` pruning on, `P0-B2` aliased scratch on).
        var wide_m = try Qwen3Model.loadFromBytes(gpa, img, sp.cfg, .{
            .max_seq_len = 256,
            .chunk_tokens = 128,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 128,
            .alias_prefill_tree_scratch = true,
            .enable_prompt_tail_pruning = true,
            .startup_canary = true,
        });
        defer wide_m.deinit(gpa);
        try std.testing.expect(wide_m.usesWideGpuPrefill());
        try std.testing.expect(wide_m.canary_result != null);
        try std.testing.expect(wide_m.canary_result.?.max_abs_err_f16 < 1.0e-2);
        try std.testing.expect(wide_m.aliased_scratch_saved_bytes > 0);

        // Multi-chunk prefill (`150` tokens = `128` non-final pruned + `22` final `M=1` pruned).
        const t0_tree = try tree_m.prefillPrompt(&prompt, true);
        const t0_wide = try wide_m.prefillPrompt(&prompt, true);

        const tree_logits = tree_m.readLastLogitsF16();
        const wide_logits = wide_m.readLastLogitsF16();
        try std.testing.expectEqual(tree_logits.len, wide_logits.len);
        var max_diff: f32 = 0.0;
        for (tree_logits, wide_logits) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 5.0e-2);
        try std.testing.expectEqual(t0_tree, t0_wide);

        // 3 decode steps after wide prefill verify `L-1` KV cache parity across both chunks.
        var cur_tree = t0_tree;
        var cur_wide = t0_wide;
        for (0..3) |s| {
            const pos: u32 = @intCast(prompt.len + s);
            cur_tree = try tree_m.stepDecode(cur_tree, pos);
            cur_wide = try wide_m.stepDecode(cur_wide, pos);
            try std.testing.expectEqual(cur_tree, cur_wide);
        }

        // Seamless wide-prefill -> `verifyTree` + `commitTreeKv` transition over `P0-B2` aliased scratch!
        const base_pos: u32 = @intCast(prompt.len + 3);
        const cand_toks = [_]u32{ cur_wide, 7, 13 };
        const cand_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2 };
        const cand_masks = [_]u64{ 0b001, 0b011, 0b111 };
        const vr_wide = try wide_m.verifyTree(&cand_toks, &cand_pos, &cand_masks, base_pos, true);
        const vr_tree = try tree_m.verifyTree(&cand_toks, &cand_pos, &cand_masks, base_pos, true);
        try std.testing.expectEqualSlices(u32, vr_tree.argmax_tokens, vr_wide.argmax_tokens);
        const accepted = [_]u16{ 0, 1 };
        try wide_m.commitTreeKv(base_pos, &accepted);
        try tree_m.commitTreeKv(base_pos, &accepted);
        const post_wide = try wide_m.stepDecode(vr_wide.argmax_tokens[1], base_pos + 2);
        const post_tree = try tree_m.stepDecode(vr_tree.argmax_tokens[1], base_pos + 2);
        try std.testing.expectEqual(post_tree, post_wide);

        // `P1-B` live RAM admission guard: strict rejects, soft succeeds and records warning.
        try std.testing.expectError(
            error.ExceedsLiveZeroSwapRam,
            Qwen3Model.loadFromBytes(gpa, img, sp.cfg, .{
                .max_seq_len = 64,
                .chunk_tokens = 64,
                .strict_live_ram = true,
                .live_reclaimable_override = 16384,
            }),
        );
        var soft_m = try Qwen3Model.loadFromBytes(gpa, img, sp.cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 64,
            .strict_live_ram = false,
            .live_reclaimable_override = 16384,
            .startup_canary = false,
        });
        defer soft_m.deinit(gpa);
        try std.testing.expect(soft_m.live_admission.required_wired_bytes > soft_m.live_admission.live_budget_bytes);
    }
}

test "M6.8 C15 Qwen3BatchRuntime wide prefill + ChatML message-boundary PrefixCache checkpoint" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
        .tie_word_embeddings = false,
    };
    const img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x68_C150);
    defer gpa.free(img);

    var serial_m = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 192,
        .chunk_tokens = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 128,
    });
    defer serial_m.deinit(gpa);

    var batch_m = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
        .max_seq_len = 192,
        .chunk_tokens = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 128,
    });
    defer batch_m.deinit(gpa);

    var rt = try Qwen3BatchRuntime.init(gpa, &batch_m, .{
        .max_slots = 4,
        .prefix_cache_chunks = 8,
        .gpu_prefill_mode = .wide,
    });
    defer rt.deinit(gpa);

    // 70-token shared ChatML history (`64` full chunk + `6` intra-tile tokens),
    // followed by different final user turns!
    var p0: [82]u32 = undefined;
    var p1: [84]u32 = undefined;
    for (0..70) |i| {
        const tok: u32 = @intCast((i * 11 + 3) % 100);
        p0[i] = tok;
        p1[i] = tok;
    }
    for (70..82) |i| p0[i] = @intCast(100 + (i - 70));
    for (70..84) |i| p1[i] = @intCast(112 + (i - 70));

    const gen_len: usize = 4;
    var ref_p1: [gen_len]u32 = undefined;
    serial_m.resetKvCache();
    var tok = try serial_m.prefillPrompt(&p1, true);
    ref_p1[0] = tok;
    for (1..gen_len) |step| {
        tok = try serial_m.stepDecode(tok, @intCast(p1.len + step - 1));
        ref_p1[step] = tok;
    }

    var sched = try batch_sched.BatchScheduler.init(gpa, .{
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 128,
        .max_prompt_tokens = 192,
        .message_boundary_cache = true,
    });
    defer sched.deinit(gpa);

    const Collector = struct {
        tokens: [2][gen_len]u32 = @splat(@splat(0)),
        counts: [2]usize = @splat(0),
        hits: [2]u32 = @splat(0),
        fn onPrefillDone(ctx: *anyopaque, _: u16, tag: u64, _: u32, hit: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.hits[@intCast(tag)] = hit;
            return true;
        }
        fn onToken(ctx: *anyopaque, _: u16, tag: u64, tid: u32, _: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx: usize = @intCast(tag);
            if (self.counts[idx] < gen_len) {
                self.tokens[idx][self.counts[idx]] = tid;
                self.counts[idx] += 1;
            }
            return true;
        }
    };
    var col: Collector = .{};
    const obs: batch_sched.StepObserver = .{
        .ctx = &col,
        .onPrefillDoneFn = Collector.onPrefillDone,
        .onTokenFn = Collector.onToken,
    };
    const backend = rt.batchBackend();

    // Turn 1: caches canonical chunk `[0..64)` and `evict_first` boundary checkpoint at `70`.
    _ = try sched.enqueue(&p0, .{
        .request_id = 1,
        .user_tag = 0,
        .max_tokens = gen_len,
        .ignore_eos = true,
        .message_boundary_token = 70,
    });
    while (sched.activeSlotCount() > 0) _ = sched.step(backend, obs);
    try std.testing.expectEqual(@as(u32, 0), col.hits[0]);

    // Turn 2 (edited final user message): hits exact `70`-token message-boundary checkpoint!
    _ = try sched.enqueue(&p1, .{
        .request_id = 2,
        .user_tag = 1,
        .max_tokens = gen_len,
        .ignore_eos = true,
        .message_boundary_token = 70,
    });
    while (sched.activeSlotCount() > 0) _ = sched.step(backend, obs);

    try std.testing.expectEqual(@as(u32, 70), col.hits[1]);
    try std.testing.expectEqualSlices(u32, &ref_p1, &col.tokens[1]);
    const st = rt.stats();
    try std.testing.expect(st.boundary_hits >= 1);
    try std.testing.expectEqual(@as(u32, 0), st.prefix_cache_pinned_entries);
}

test "M6.9 C16+G17 Qwen3Model ChipProfile, NAX backend modes, strict-nax rejection, and bus override" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 64,
        .hidden_size = 64,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .tie_word_embeddings = false,
    };
    const img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x69_0001);
    defer gpa.free(img);

    const dev = try metal.Device.open();
    defer dev.close();
    const dev_info = try dev.info();

    // 1. `.auto` resolves host ChipProfile and wires startup canary.
    {
        var m_auto = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 128,
            .chunk_tokens = 64,
            .max_tree_nodes = 16,
            .prefill_backend_mode = .auto,
            .strict_nax = false,
            .startup_canary = true,
        });
        defer m_auto.deinit(gpa);
        try std.testing.expect(m_auto.chip_profile.spec_bus_gbs > 0.0);
        try std.testing.expectEqual(dev_info.appleGpuFamily(), m_auto.chip_profile.gpu_apple_family);
        try std.testing.expect(m_auto.canary_result != null);
        if (!dev_info.supportsNaxTensorOps()) {
            try std.testing.expectEqual(dequant.PrefillMatmulBackend.simdgroup_apple9, m_auto.dequant_pipes.activeBackend());
            try std.testing.expectEqual(dequant.NaxFallbackReason.unsupported_gpu_family, m_auto.dequant_pipes.naxFallbackReason());
        } else {
            try std.testing.expect(m_auto.dequant_pipes.activeBackend().isNax());
            try std.testing.expectEqual(dequant.NaxFallbackReason.none, m_auto.dequant_pipes.naxFallbackReason());
        }
        // Without hybrid_rt, wavefront gate stays false (GPU wide prefill).
        try std.testing.expect(!m_auto.shouldUseHybridWavefront(1024, null, null));
    }

    // 2. `.simdgroup` forces `simdgroup_apple9` + `--bus-bandwidth-gbs` override.
    {
        var m_sg = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 128,
            .chunk_tokens = 64,
            .max_tree_nodes = 16,
            .prefill_backend_mode = .simdgroup,
            .strict_nax = false,
            .bus_bandwidth_gbs_override = 546.0,
            .startup_canary = true,
        });
        defer m_sg.deinit(gpa);
        try std.testing.expectEqual(dequant.PrefillMatmulBackend.simdgroup_apple9, m_sg.dequant_pipes.activeBackend());
        try std.testing.expectEqual(dequant.NaxFallbackReason.forced_simdgroup, m_sg.dequant_pipes.naxFallbackReason());
        try std.testing.expectApproxEqAbs(@as(f64, 546.0), m_sg.chip_profile.spec_bus_gbs, 1e-6);
        try std.testing.expectEqual(chip_profile_mod.BandwidthSource.user_override, m_sg.chip_profile.bandwidth_source);
    }

    // 3. `.nax` with `strict_nax = false` falls back cleanly on M4 (`Apple9`).
    {
        var m_nax_soft = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 128,
            .chunk_tokens = 64,
            .max_tree_nodes = 16,
            .prefill_backend_mode = .nax,
            .strict_nax = false,
            .startup_canary = true,
        });
        defer m_nax_soft.deinit(gpa);
        if (!dev_info.supportsNaxTensorOps()) {
            try std.testing.expectEqual(dequant.PrefillMatmulBackend.simdgroup_apple9, m_nax_soft.dequant_pipes.activeBackend());
            try std.testing.expectEqual(dequant.NaxFallbackReason.unsupported_gpu_family, m_nax_soft.dequant_pipes.naxFallbackReason());
        } else {
            try std.testing.expect(m_nax_soft.dequant_pipes.activeBackend().isNax());
        }
    }

    // 4. `.nax` with `strict_nax = true` rejects `Apple9` with `error.NaxRequiresApple10Gpu`.
    if (!dev_info.supportsNaxTensorOps()) {
        try std.testing.expectError(
            error.NaxRequiresApple10Gpu,
            Qwen3Model.loadFromBytes(gpa, img, cfg, .{
                .max_seq_len = 128,
                .chunk_tokens = 64,
                .max_tree_nodes = 16,
                .prefill_backend_mode = .nax,
                .strict_nax = true,
                .startup_canary = true,
            }),
        );
    } else {
        var m_nax_strict = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 128,
            .chunk_tokens = 64,
            .max_tree_nodes = 16,
            .prefill_backend_mode = .nax,
            .strict_nax = true,
            .startup_canary = true,
        });
        defer m_nax_strict.deinit(gpa);
        try std.testing.expect(m_nax_strict.dequant_pipes.activeBackend().isNax());
    }
}

test "M7.5 W18+W19+C21 Qwen3Model single-file metadata, multi-LoRA single/batch routing, and embeddings/rerank" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .group_size = 64,
        .hidden_size = 64,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .vocab_size = 64,
        .tie_word_embeddings = false,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10000.0,
    };

    const base_img = try buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .f16,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x75_2026);
    defer gpa.free(base_img);

    // 1. W18: Embed config.json + tokenizer.json into single-file .amf and load with ZERO sidecar files!
    const cfg_json =
        \\{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"intermediate_size":128,"vocab_size":64,"tie_word_embeddings":false,"rms_norm_eps":1e-6,"rope_theta":10000.0}
    ;
    const tok_json =
        \\{"version":"1.0","model":{"type":"BPE","vocab":{"a":0},"merges":[]}}
    ;
    const sf_img = try amf.embedMetadataIntoAmfBytes(gpa, base_img, &.{
        .{ .name = amf.META_CONFIG_JSON, .payload = cfg_json },
        .{ .name = amf.META_TOKENIZER_JSON, .payload = tok_json },
    });
    defer gpa.free(sf_img);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "self_contained.amf", .data = sf_img });
    var sf_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const sf_raw = try std.fmt.bufPrint(sf_path_buf[0 .. sf_path_buf.len - 1], ".zig-cache/tmp/{s}/self_contained.amf", .{tmp.sub_path});
    sf_path_buf[sf_raw.len] = 0;
    const sf_path_z: [:0]const u8 = sf_path_buf[0..sf_raw.len :0];

    var model = try Qwen3Model.loadFromFileAutoConfig(gpa, sf_path_z, null, .{
        .max_seq_len = 128,
        .chunk_tokens = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 8,
    });
    defer model.deinit(gpa);

    // Baseline single-token step without any LoRA attached.
    const base_tok = try model.stepDecode(5, 0);
    var base_logits: [64]f16 = undefined;
    @memcpy(&base_logits, model.readLastLogitsF16());

    // 2. C21: Embeddings (`last_token`, `mean` multi-chunk across chunk_cap=8, `cls`, Matryoshka, base64) & Rerank!
    const embed_tokens = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 }; // 10 tokens > chunk_cap(8) -> exercises multi-chunk!
    var emb_last: [64]f32 = undefined;
    var emb_mean: [64]f32 = undefined;
    var emb_cls: [64]f32 = undefined;
    var emb_mrl: [32]f32 = undefined;

    const v_last = try model.prefillEmbeddings(&embed_tokens, .{ .pooling = .last_token, .normalize = true }, &emb_last);
    const v_mean = try model.prefillEmbeddings(&embed_tokens, .{ .pooling = .mean, .normalize = true }, &emb_mean);
    const v_cls = try model.prefillEmbeddings(&embed_tokens, .{ .pooling = .cls, .normalize = true }, &emb_cls);
    const v_mrl = try model.prefillEmbeddings(&embed_tokens, .{ .pooling = .last_token, .dimensions = 32, .normalize = true }, &emb_mrl);

    try std.testing.expectEqual(@as(usize, 64), v_last.len);
    try std.testing.expectEqual(@as(usize, 32), v_mrl.len);
    // Unit L2 norms verified.
    var norm_last: f32 = 0.0;
    for (v_last) |x| norm_last += x * x;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm_last, 1e-3);
    var norm_mean: f32 = 0.0;
    for (v_mean) |x| norm_mean += x * x;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm_mean, 1e-3);
    var norm_mrl: f32 = 0.0;
    for (v_mrl) |x| norm_mrl += x * x;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm_mrl, 1e-3);

    // Distinct pooling strategies produce distinct normalized directions on multi-token input.
    const sim_last_cls = try embed_rerank.cosineSimilarity(v_last, v_cls);
    try std.testing.expect(sim_last_cls < 0.9999);

    // Cross-encoder rerank over 3 token sequences.
    const doc_seqs = [_][]const u32{
        &.{ 1, 2, 3, 4 },
        &.{ 10, 20, 30, 40 },
        &.{ 5, 15, 25, 35 },
    };
    var rr_scores: [3]embed_rerank.RerankScore = undefined;
    const ranked = try model.rerankSequences(&doc_seqs, .{
        .mode = .yes_no_sigmoid,
        .positive_token_id = 1,
        .negative_token_id = 2,
        .top_n = 2,
    }, &rr_scores);
    try std.testing.expectEqual(@as(usize, 2), ranked.len);
    try std.testing.expect(ranked[0].score >= ranked[1].score);
    try std.testing.expect(ranked[0].score >= 0.0 and ranked[0].score <= 1.0);

    // 3. W19: Attach LoraRegistry, verify zero-overhead bypass when active_adapters == 0,
    //    then hot-load two adapters (row_major + sme2_panel64) and test single + C14 multi-slot batching!
    var lora_reg = try lora.LoraRegistry.init(.{
        .pool_bytes = 16 * page.APPLE_PAGE_SIZE,
        .allocator = gpa,
        .base_shape = model.baseLoraShape(),
    });
    defer lora_reg.deinit(gpa);
    model.attachLoraRegistry(&lora_reg);
    defer model.attachLoraRegistry(null);

    // active_adapters == 0 -> bit-exact match with base_logits!
    model.resetKvCache();
    const bypass_tok = try model.stepDecode(5, 0);
    try std.testing.expectEqual(base_tok, bypass_tok);
    try std.testing.expectEqualSlices(f16, &base_logits, model.readLastLogitsF16());

    const r: usize = 4;
    // q_proj has N = q_dim = 128, K = hidden_size = 64; o_proj has N = hidden_size = 64, K = q_dim = 128.
    var a_q_zero: [r * 64]f32 = @splat(0.0);
    var b_q_zero: [128 * r]f32 = @splat(0.0);
    var a_q_nz: [r * 64]f32 = undefined;
    var b_q_nz: [128 * r]f32 = undefined;
    var a_o_nz: [r * 128]f32 = undefined;
    var b_o_nz: [64 * r]f32 = undefined;
    for (&a_q_nz, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.4;
    for (&b_q_nz, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.6;
    for (&a_o_nz, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 7)) - 3)) * 0.4;
    for (&b_o_nz, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 2) % 5)) - 2)) * 0.6;

    const img_zero = try lora.buildSyntheticAmloraBytes(gpa, "zero-lora", r, 0.0, &.{
        .{ .layer = 0, .target = .q_proj, .n = 128, .k = 64, .rank = r, .layout = .row_major, .a_f32 = &a_q_zero, .b_f32 = &b_q_zero },
    });
    defer gpa.free(img_zero);
    const img_nz = try lora.buildSyntheticAmloraBytes(gpa, "active-lora", r, 16.0, &.{
        .{ .layer = 0, .target = .q_proj, .n = 128, .k = 64, .rank = r, .layout = .sme2_panel64, .a_f32 = &a_q_nz, .b_f32 = &b_q_nz },
        .{ .layer = 1, .target = .o_proj, .n = 64, .k = 128, .rank = r, .layout = .row_major, .a_f32 = &a_o_nz, .b_f32 = &b_o_nz },
    });
    defer gpa.free(img_nz);

    const slot_zero = try lora_reg.loadAdapterFromBytes(gpa, "zero", img_zero);
    const slot_nz = try lora_reg.loadAdapterFromBytes(gpa, "active", img_nz);

    // Zero-scale adapter yields bit-exact base logits!
    try model.selectModelAdapter("qwen3:zero");
    model.resetKvCache();
    _ = try model.stepDecode(5, 0);
    try std.testing.expectEqualSlices(f16, &base_logits, model.readLastLogitsF16());

    // Non-zero adapter perturbs logits deterministically!
    try model.selectModelAdapter("qwen3:active");
    model.resetKvCache();
    _ = try model.stepDecode(5, 0);
    var active_logits: [64]f16 = undefined;
    @memcpy(&active_logits, model.readLastLogitsF16());
    var max_diff: f32 = 0.0;
    for (base_logits, active_logits) |bl, al| {
        max_diff = @max(max_diff, @abs(@as(f32, @floatCast(al)) - @as(f32, @floatCast(bl))));
    }
    try std.testing.expect(max_diff > 1e-3);

    // C14 multi-slot heterogeneous batching: slot 0 = base, slot 1 = active LoRA, slot 2 = zero LoRA!
    model.setActiveLoraSlot(lora.NO_ADAPTER);
    var batch_rt = try Qwen3BatchRuntime.init(gpa, &model, .{
        .max_slots = 3,
        .prefix_cache_chunks = 4,
    });
    defer batch_rt.deinit(gpa);
    batch_rt.attachLoraRegistry(&lora_reg);

    _ = batch_rt.lookupPrefix(0, &.{5});
    _ = batch_rt.lookupPrefix(1, &.{5});
    _ = batch_rt.lookupPrefix(2, &.{5});
    try batch_rt.setSlotModelSelector(0, "qwen3");
    try batch_rt.setSlotModelSelector(1, "qwen3:active");
    try batch_rt.setSlotLora(2, slot_zero);
    try std.testing.expectEqual(slot_nz, batch_rt.slots[1].lora_slot);

    var rngs = [_]rng_mod.RequestRng{
        try rng_mod.RequestRng.init(1),
        try rng_mod.RequestRng.init(2),
        try rng_mod.RequestRng.init(3),
    };
    const rng_ptrs = [_]*rng_mod.RequestRng{ &rngs[0], &rngs[1], &rngs[2] };
    const slot_ids = [_]u16{ 0, 1, 2 };
    const in_toks = [_]u32{ 5, 5, 5 };
    const positions = [_]u32{ 0, 0, 0 };
    const temps = [_]f32{ 0.0, 0.0, 0.0 };
    var out_toks: [3]u32 = undefined;
    const req_ids = [_]u64{ 1, 2, 3 };
    const user_tags = [_]u64{ 1, 2, 3 };
    const domains = [_][]const u8{ "base", "active", "zero" };
    const prefix_handles = [_]u64{ 1, 2, 3 };
    const view: batch_sched.BatchStepView = .{
        .slot_ids = &slot_ids,
        .request_ids = &req_ids,
        .user_tags = &user_tags,
        .input_tokens = &in_toks,
        .seq_positions = &positions,
        .temperatures = &temps,
        .rngs = &rng_ptrs,
        .ngram_domains = &domains,
        .prefix_handles = &prefix_handles,
    };
    try batch_rt.stepDecodeBatch(&view, &out_toks);

    // Slot 0 (base) and Slot 2 (zero LoRA) must match base_logits, while Slot 1 matches active_logits!
    const row0 = model.logits_host[0..64];
    const row1 = model.logits_host[64..128];
    const row2 = model.logits_host[128..192];
    for (0..64) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(base_logits[v])), @as(f32, @floatCast(row0[v])), 1e-2);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(base_logits[v])), @as(f32, @floatCast(row2[v])), 1e-2);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(active_logits[v])), @as(f32, @floatCast(row1[v])), 1e-2);
    }
    var slot1_vs_slot0: f32 = 0.0;
    for (0..64) |v| {
        slot1_vs_slot0 = @max(slot1_vs_slot0, @abs(@as(f32, @floatCast(row1[v])) - @as(f32, @floatCast(row0[v]))));
    }
    try std.testing.expect(slot1_vs_slot0 > 1e-3);
}

test "M8.15 W8 enable_router_trace captures exact per-layer GPU top-K routing with 64B alignment" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{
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

    const image = try buildSyntheticAmfImage(gpa, cfg, false, 73);
    defer gpa.free(image);

    var ref_model = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{
        .max_seq_len = 32,
        .enable_router_trace = false,
    });
    defer ref_model.deinit(gpa);
    try std.testing.expect(!ref_model.router_trace_enabled);
    try std.testing.expectEqual(@as(usize, 0), ref_model.router_trace_host.len);
    try std.testing.expect(ref_model.lastStepRouterTopK(0) == null);

    var traced = try Qwen3Model.loadFromBytes(gpa, image, cfg, .{
        .max_seq_len = 32,
        .enable_router_trace = true,
    });
    defer traced.deinit(gpa);
    try std.testing.expect(traced.router_trace_enabled);
    try std.testing.expectEqual(@as(u64, 0), traced.router_trace_base_off % 64);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(traced.router_trace_host.ptr) % 64);
    try std.testing.expectEqual(@as(usize, cfg.num_hidden_layers) * moe.MAX_TOP_K, traced.router_trace_host.len);
    try std.testing.expect(traced.lastStepRouterTopK(cfg.num_hidden_layers) == null);

    const ref_hidden = try gpa.alloc(f16, @as(usize, cfg.num_hidden_layers) * cfg.hidden_size);
    defer gpa.free(ref_hidden);
    const ref_topk = try gpa.alloc(u32, @as(usize, cfg.num_hidden_layers) * cfg.num_experts_per_tok);
    defer gpa.free(ref_topk);

    var tok: u32 = 19;
    for (0..3) |step_idx| {
        const pos: u32 = @intCast(step_idx);
        const ref_next = try ref_model.stepDecodeCaptureLayerRouting(tok, pos, ref_hidden, ref_topk);
        const traced_next = try traced.stepDecode(tok, pos);
        try std.testing.expectEqual(ref_next, traced_next);

        for (0..cfg.num_hidden_layers) |l| {
            const got = traced.lastStepRouterTopK(l) orelse return error.TestUnexpectedResult;
            const exp = ref_topk[l * cfg.num_experts_per_tok .. (l + 1) * cfg.num_experts_per_tok];
            try std.testing.expectEqualSlices(u32, exp, got);
            for (got) |eid| {
                try std.testing.expect(eid < cfg.num_experts);
            }
        }
        tok = traced_next;
    }
}

test "F12.3 F14 L6 F22 Qwen3Model rejects NaN config, OOB token IDs, u32 position wrap, and pins batch LoRA" {
    const gpa = std.testing.allocator;
    const base_cfg: ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .vocab_size = 64,
        .hidden_size = 64,
        .num_hidden_layers = 1,
        .num_attention_heads = 1,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 64,
        .max_position_embeddings = 128,
    };
    try base_cfg.validate();

    // L6: reject NaN and non-positive `rms_norm_eps` / `rope_theta`.
    var nan_eps = base_cfg;
    nan_eps.rms_norm_eps = std.math.nan(f32);
    try std.testing.expectError(error.InvalidConfig, nan_eps.validate());
    var nan_theta = base_cfg;
    nan_theta.rope_theta = std.math.nan(f32);
    try std.testing.expectError(error.InvalidConfig, nan_theta.validate());
    var neg_eps = base_cfg;
    neg_eps.rms_norm_eps = 0.0;
    try std.testing.expectError(error.InvalidConfig, neg_eps.validate());

    const img = try buildSyntheticAmfImage(gpa, base_cfg, true, 0xF141_2026);
    defer gpa.free(img);

    var model = try Qwen3Model.loadFromBytes(gpa, img, base_cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 32,
        .max_tree_nodes = 8,
    });
    defer model.deinit(gpa);

    // F12.3 & F14: reject OOB token IDs across prefill/decode and u32 position overflow (L9).
    try std.testing.expectError(error.TokenOutOfRange, model.prefillChunkWithOptions(&.{base_cfg.vocab_size}, 0, .{}));
    try std.testing.expectError(error.TokenOutOfRange, model.stepDecode(base_cfg.vocab_size, 0));
    try std.testing.expectError(error.PositionOutOfRange, model.commitTreeKv(std.math.maxInt(u32), &.{0}));

    // F12.3 & F22.1: batch prefill rejects OOB token IDs and batch slot pins LoRA against unload.
    var reg = try lora.LoraRegistry.init(.{
        .pool_bytes = 2 * 1024 * 1024,
        .allocator = gpa,
        .base_shape = model.baseLoraShape(),
    });
    defer reg.deinit(gpa);
    var a_f32: [4 * 64]f32 = @splat(0.01);
    var b_f32: [64 * 4]f32 = @splat(0.01);
    const lspec = [_]lora.SyntheticLoraSpec{.{
        .layer = 0,
        .target = .q_proj,
        .n = 64,
        .k = 64,
        .rank = 4,
        .a_f32 = &a_f32,
        .b_f32 = &b_f32,
    }};
    const lbytes = try lora.buildSyntheticAmloraBytes(gpa, "pin-test", 4, 4.0, &lspec);
    defer gpa.free(lbytes);
    const lslot = try reg.loadAdapterFromBytes(gpa, "pin-test", lbytes);

    var batch_rt = try Qwen3BatchRuntime.init(gpa, &model, .{
        .max_slots = 2,
        .prefix_cache_chunks = 4,
    });
    defer batch_rt.deinit(gpa);
    batch_rt.attachLoraRegistry(&reg);

    var rng0 = try rng_mod.RequestRng.init(42);
    const bad_toks = [_]u32{base_cfg.vocab_size};
    try std.testing.expectError(error.PrefillFailed, batch_rt.prefillSlot(&.{
        .slot_id = 0,
        .request_id = 1,
        .user_tag = 0,
        .tokens = &bad_toks,
        .start_pos = 0,
        .total_prompt_len = 1,
        .is_final_chunk = true,
        .prefix_handle = 1,
        .temperature = 0.0,
        .rng = &rng0,
        .ngram_domain = "",
    }));

    try batch_rt.setSlotLora(0, lslot);
    try std.testing.expectEqual(@as(u32, 1), reg.slotPinCount(lslot));
    try std.testing.expectError(error.AdapterInUse, reg.unloadAdapter(gpa, "pin-test"));
    try batch_rt.setSlotLora(0, lora.NO_ADAPTER);
    try std.testing.expectEqual(@as(u32, 0), reg.slotPinCount(lslot));
    try reg.unloadAdapter(gpa, "pin-test");
}

test "M9.26 W35 Qwen3Model.collectImatrixPrompt E2E: synthetic dense (qDim != hidden_size) + MoE with exact greedy parity" {
    const imatrix_mod = @import("../../quant/imatrix.zig");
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

    // Part A: Synthetic Qwen3-Dense (`qDim = 128 != hidden_size = 64`).
    {
        const cfg: ModelConfig = .{
            .arch = .qwen3_dense,
            .quant_bits = .q4,
            .group_size = 64,
            .vocab_size = 64,
            .hidden_size = 64,
            .num_hidden_layers = 2,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .intermediate_size = 128,
            .rms_norm_eps = 1e-6,
            .rope_theta = 1_000_000.0,
            .max_position_embeddings = 128,
            .tie_word_embeddings = false,
        };
        const img = try buildSyntheticAmfImage(gpa, cfg, true, 0x35A0_DE01);
        defer gpa.free(img);

        var model = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 32,
            .max_tree_nodes = 8,
            .startup_canary = false,
        });
        defer model.deinit(gpa);

        const prompt = [_]u32{ 1, 5, 11, 19, 27 };
        model.resetKvCache();
        var base_tok: u32 = 0;
        for (prompt, 0..) |tid, pos| {
            base_tok = try model.stepDecode(tid, @intCast(pos));
        }

        var ic = try model.initImatrixCollector(gpa);
        defer ic.deinit(gpa);
        model.imatrix_collector = &ic;
        defer model.imatrix_collector = null;

        try model.collectImatrixPrompt(&prompt);
        try std.testing.expectEqual(base_tok, model.out_token_id_host.*);

        const dat_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/qwen3_dense.dat", .{tmp.sub_path});
        defer gpa.free(dat_path);
        const summary = try ic.writeDatFile(gpa, dat_path);
        try std.testing.expectEqual(@as(u64, 1), summary.prompts_processed);
        try std.testing.expectEqual(@as(u64, prompt.len), summary.tokens_processed);
        // 2 layers * 7 projections + lm_head = 15 entries.
        try std.testing.expectEqual(@as(u32, 15), summary.entries_written);

        const parsed = try imatrix_mod.parseDatFile(gpa, dat_path);
        defer imatrix_mod.freeParsedDatEntries(gpa, parsed);
        try std.testing.expectEqual(@as(usize, 15), parsed.len);

        var checked_o = false;
        var checked_down = false;
        var checked_lm = false;
        for (parsed) |e| {
            try std.testing.expectEqual(@as(i32, @intCast(prompt.len)), e.ncall);
            try assertPositiveFinite(e.values);
            if (std.mem.eql(u8, e.name, "layers.0.self_attn.o_proj.weight")) {
                try std.testing.expectEqual(@as(usize, 128), e.values.len); // qDim != hidden_size
                checked_o = true;
            } else if (std.mem.eql(u8, e.name, "layers.1.mlp.down_proj.weight")) {
                try std.testing.expectEqual(@as(usize, 128), e.values.len);
                checked_down = true;
            } else if (std.mem.eql(u8, e.name, "lm_head.weight")) {
                try std.testing.expectEqual(@as(usize, 64), e.values.len);
                checked_lm = true;
            }
        }
        try std.testing.expect(checked_o and checked_down and checked_lm);
    }

    // Part B: Synthetic Qwen3-MoE (`num_experts = 8`, `top_k = 2`).
    {
        const cfg: ModelConfig = .{
            .arch = .qwen3_moe,
            .quant_bits = .q3,
            .group_size = 64,
            .vocab_size = 64,
            .hidden_size = 64,
            .num_hidden_layers = 2,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .moe_intermediate_size = 64,
            .num_experts = 8,
            .num_experts_per_tok = 2,
            .norm_topk_prob = true,
            .rms_norm_eps = 1e-6,
            .rope_theta = 1_000_000.0,
            .max_position_embeddings = 128,
            .tie_word_embeddings = false,
        };
        const img = try buildSyntheticAmfImage(gpa, cfg, true, 0x35A0_AE02);
        defer gpa.free(img);

        var model = try Qwen3Model.loadFromBytes(gpa, img, cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 32,
            .max_tree_nodes = 8,
            .startup_canary = false,
        });
        defer model.deinit(gpa);

        const prompt = [_]u32{ 2, 7, 13, 21, 33, 47 };
        model.resetKvCache();
        var base_tok: u32 = 0;
        for (prompt, 0..) |tid, pos| {
            base_tok = try model.stepDecode(tid, @intCast(pos));
        }

        var ic = try model.initImatrixCollector(gpa);
        defer ic.deinit(gpa);
        model.imatrix_collector = &ic;
        defer model.imatrix_collector = null;

        try model.collectImatrixPrompt(&prompt);
        try std.testing.expectEqual(base_tok, model.out_token_id_host.*);

        const dat_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/qwen3_moe.dat", .{tmp.sub_path});
        defer gpa.free(dat_path);
        const summary = try ic.writeDatFile(gpa, dat_path);
        try std.testing.expectEqual(@as(u64, 1), summary.prompts_processed);
        try std.testing.expectEqual(@as(u64, prompt.len), summary.tokens_processed);
        try std.testing.expectEqual(@as(u64, 2 * 8), summary.total_experts);
        try std.testing.expect(summary.expert_entries_written > 0);

        const parsed = try imatrix_mod.parseDatFile(gpa, dat_path);
        defer imatrix_mod.freeParsedDatEntries(gpa, parsed);

        var found_gate = false;
        var found_pooled_down = false;
        var found_exp_gate = false;
        var found_exp_down = false;
        var found_lm = false;
        for (parsed) |e| {
            try assertPositiveFinite(e.values);
            if (std.mem.eql(u8, e.name, "layers.0.mlp.gate.weight")) found_gate = true;
            if (std.mem.eql(u8, e.name, "layers.1.ffn_down_exps.weight")) found_pooled_down = true;
            if (std.mem.indexOf(u8, e.name, ".mlp.experts.") != null and std.mem.endsWith(u8, e.name, ".gate_proj.weight")) found_exp_gate = true;
            if (std.mem.indexOf(u8, e.name, ".mlp.experts.") != null and std.mem.endsWith(u8, e.name, ".down_proj.weight")) found_exp_down = true;
            if (std.mem.eql(u8, e.name, "lm_head.weight")) found_lm = true;
        }
        try std.testing.expect(found_gate and found_pooled_down and found_exp_gate and found_exp_down and found_lm);
    }
}
