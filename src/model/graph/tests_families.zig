//! Architecture-family & runtime unit tests (M9.1 mimo_v2/qwen3_5, M9.2 glm_moe_dsa/glm5_next/vision, M9.3 Ling-3.1/C27, M9.4 Qwen3.8/DS-V4.1, L6, D17, C30, G30).

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const amf = @import("../../format/amf.zig");
const lora = @import("../lora.zig");
const vision_mod = @import("../../gpu/vision.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const rng_mod = @import("../../runtime/rng.zig");
const ink_gpu = @import("../../gpu/inkling2_hy4.zig");
const loop_cd_mod = @import("../../spec/loop_cd.zig");

const batch_runtime_mod = @import("batch_runtime.zig");
const config_mod = @import("config.zig");
const loader_mod = @import("loader.zig");
const model_types_mod = @import("model_types.zig");
const multimodal_lora_mod = @import("multimodal_lora.zig");
const synth_fixtures_mod = @import("synth_fixtures.zig");
const dflare_dfly = @import("../../spec/dflare_dfly.zig");

const DsaIndexerMode = config_mod.DsaIndexerMode;
const AttentionKind = config_mod.AttentionKind;
const FfnKind = config_mod.FfnKind;
const ResidualKind = config_mod.ResidualKind;
const GraphConfig = config_mod.GraphConfig;
const GraphModel = model_types_mod.GraphModel;
const inferVisionConfigFromEntries = multimodal_lora_mod.inferVisionConfigFromEntries;
const GraphBatchRuntime = batch_runtime_mod.GraphBatchRuntime;
const TestTensorBlob = synth_fixtures_mod.TestTensorBlob;
const buildTestAmf = synth_fixtures_mod.buildTestAmf;
const fillDeterministicF16 = synth_fixtures_mod.fillDeterministicF16;
const fillDeterministicBf16 = synth_fixtures_mod.fillDeterministicBf16;
const fillConstantBf16 = synth_fixtures_mod.fillConstantBf16;
const fillDeterministicF32 = synth_fixtures_mod.fillDeterministicF32;
const buildSynthQwen4TestBundle = synth_fixtures_mod.buildSynthQwen4TestBundle;
const buildSynthLoopDenseBundle = synth_fixtures_mod.buildSynthLoopDenseBundle;
const buildSynthLoopDenseTestBundle = synth_fixtures_mod.buildSynthLoopDenseTestBundle;
const writeBytesFile = synth_fixtures_mod.writeBytesFile;
const makeTestTempDir = synth_fixtures_mod.makeTestTempDir;
const removeTestFile = synth_fixtures_mod.removeTestFile;
const removeTestDir = synth_fixtures_mod.removeTestDir;
const buildSynthInkling2LoopBundle = synth_fixtures_mod.buildSynthInkling2LoopBundle;
const fillDeterministicF32Slice = synth_fixtures_mod.fillDeterministicF32Slice;
const fillTestSolidBgra8Frame = synth_fixtures_mod.fillTestSolidBgra8Frame;
const buildSynthGlm5VisionSidecarAmfBytes = synth_fixtures_mod.buildSynthGlm5VisionSidecarAmfBytes;
const fillDeterministicQ3 = synth_fixtures_mod.fillDeterministicQ3;
const fillDeterministicQ4 = synth_fixtures_mod.fillDeterministicQ4;
const sigmoidF32 = synth_fixtures_mod.sigmoidF32;
const cosSimF32 = synth_fixtures_mod.cosSimF32;
const cpuMatvecF16 = synth_fixtures_mod.cpuMatvecF16;
const cpuMatvecQ3 = synth_fixtures_mod.cpuMatvecQ3;
const cpuRmsNormBf16 = synth_fixtures_mod.cpuRmsNormBf16;
const cpuRopeInterleaveInPlace = synth_fixtures_mod.cpuRopeInterleaveInPlace;
const m94ResolveModelsDir = synth_fixtures_mod.m94ResolveModelsDir;
const m94LoadBundleConfig = synth_fixtures_mod.m94LoadBundleConfig;
const m94ArgmaxF16 = synth_fixtures_mod.m94ArgmaxF16;
const m94CosineSimF16 = synth_fixtures_mod.m94CosineSimF16;
const m94ExpectAllFiniteF16 = synth_fixtures_mod.m94ExpectAllFiniteF16;
const cosineSimilarityF16 = synth_fixtures_mod.cosineSimilarityF16;
const buildSynthInkling2LoopG30Bundle = synth_fixtures_mod.buildSynthInkling2LoopG30Bundle;
const SynthDmtpSpec = synth_fixtures_mod.SynthDmtpSpec;
const buildSynthDmtpBundle = synth_fixtures_mod.buildSynthDmtpBundle;
test "M9.1 G26: synthetic mimo_v2 (dense L0 + sigmoid+bias MoE L1..L4, 192/128 SWA 8KV + global 4KV, 5-tap DFlash) prefill/decode/verifyTree parity" {
    const allocator = std.testing.allocator;
    const mimo_cfg_json =
        \\{
        \\  "model_type": "mimo_v2",
        \\  "vocab_size": 128,
        \\  "hidden_size": 128,
        \\  "intermediate_size": 128,
        \\  "moe_intermediate_size": 64,
        \\  "num_hidden_layers": 5,
        \\  "num_attention_heads": 8,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 192,
        \\  "v_head_dim": 128,
        \\  "swa_num_attention_heads": 8,
        \\  "swa_num_key_value_heads": 8,
        \\  "swa_head_dim": 192,
        \\  "swa_v_head_dim": 128,
        \\  "sliding_window_size": 128,
        \\  "rope_theta": 10000000.0,
        \\  "swa_rope_theta": 10000.0,
        \\  "partial_rotary_factor": 0.3333333333333333,
        \\  "attention_value_scale": 0.707,
        \\  "add_swa_attention_sink_bias": true,
        \\  "layernorm_epsilon": 1e-6,
        \\  "hybrid_layer_pattern": [1, 1, 0, 1, 0],
        \\  "moe_layer_freq": [0, 1, 1, 1, 1],
        \\  "n_routed_experts": 16,
        \\  "num_experts_per_tok": 4,
        \\  "scoring_func": "sigmoid",
        \\  "norm_topk_prob": true,
        \\  "routed_scaling_factor": 1.5
        \\}
    ;

    var cfg = try GraphConfig.fromJson(allocator, mimo_cfg_json);
    defer cfg.deinit(allocator);
    try std.testing.expect(cfg.is_mimo_v2);
    try std.testing.expectEqual(@as(u32, 8), cfg.swaKvHeads());
    try std.testing.expectEqual(@as(u32, 4), cfg.num_key_value_heads);
    try std.testing.expectEqual(@as(u32, 192), cfg.swaKHeadDim());
    try std.testing.expectEqual(@as(u32, 128), cfg.swaVHeadDim());
    try std.testing.expectEqual(@as(u32, 64), cfg.effectiveRotaryDim(192));
    try std.testing.expectEqual(FfnKind.dense_swiglu, cfg.layerFfnKind(0));
    try std.testing.expectEqual(FfnKind.moe_swiglu, cfg.layerFfnKind(1));
    try std.testing.expectEqual(AttentionKind.swa_ring, cfg.axes.layer_attention_kinds[0]);
    try std.testing.expectEqual(AttentionKind.gqa_full, cfg.axes.layer_attention_kinds[2]);
    try std.testing.expect(cfg.moe_scoring_sigmoid);

    const h: u32 = cfg.hidden_size;
    const vocab: u32 = cfg.vocab_size;
    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(TestTensorBlob),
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
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
            });
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 301, vocab * h, 0.2));
    var nbuf: [160]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        const sbase: u64 = 5000 + l * 200;
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
        const is_swa = (cfg.axes.layer_attention_kinds[l] == .swa_ring);
        const q_dim = if (is_swa) cfg.swaQDim() else cfg.qDim();
        const k_dim = if (is_swa) cfg.swaKDim() else cfg.kvDim();
        const v_dim = if (is_swa) cfg.swaVDim() else cfg.globalVDim();
        const o_dim = if (is_swa) cfg.swaAttnOutDim() else cfg.globalAttnOutDim();
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 1, q_dim * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ k_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 2, k_dim * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ v_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 3, v_dim * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, o_dim, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 4, h * o_dim, 0.06));
        if (is_swa) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.sink_bias", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.swaQHeads(), 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 5, cfg.swaQHeads(), 1.2));
        }

        if (cfg.layerFfnKind(l) == .dense_swiglu) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 10, cfg.intermediate_size * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 11, cfg.intermediate_size * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, cfg.intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 12, h * cfg.intermediate_size, 0.06));
        } else {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}), .router, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.num_experts, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 20, cfg.num_experts * h, 0.12));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.bias", .{l}), .router, .f32, @intCast(l), amf.NO_EXPERT, .{ cfg.num_experts, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 21, cfg.num_experts, -0.3, 0.3));
            for (0..cfg.num_experts) |e| {
                const es = sbase * 100 + e * 7;
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ cfg.moe_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 1, cfg.moe_intermediate_size * h, 0.05));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ cfg.moe_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 2, cfg.moe_intermediate_size * h, 0.05));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ h, cfg.moe_intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 3, h * cfg.moe_intermediate_size, 0.05));
            }
        }
    }
    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 888, vocab * h, 0.14));

    const amf_bytes = try buildTestAmf(allocator, "synth-mimo-v2", blobs.items);
    defer allocator.free(amf_bytes);

    var serial_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
    });
    defer serial_m.deinit(allocator);

    var tree_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
    });
    defer tree_m.deinit(allocator);

    // Verify 5-tap pure-GraphModel DFlash configuration.
    try std.testing.expect(serial_m.hasDFlareCtxHistory());
    try std.testing.expectEqual(@as(usize, 5), serial_m.dflareTapCount());
    try std.testing.expectEqualSlices(u16, &[_]u16{ 0, 1, 2, 3, 4 }, serial_m.dflareTargetLayerIds());

    // Prefill 140 tokens (> 128 SWA window -> exercises wide-prefill circular wraparound!).
    var prompt: [140]u32 = undefined;
    for (0..prompt.len) |i| prompt[i] = @intCast((i * 13 + 5) % vocab);
    const s_p0 = try serial_m.prefillChunk(&prompt, 0, true);
    const t_p0 = try tree_m.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(s_p0, t_p0);

    // Verify DFlash context history populated across all 140 prompt tokens.
    const hist_after_p = serial_m.dflareGpuContextHistory().?;
    try std.testing.expectEqual(@as(u32, 140), hist_after_p.len);
    var tap_last: [128]f32 = undefined;
    try std.testing.expect(serial_m.readDFlareCtxTapF32(139, 4, &tap_last));
    const host_taps = serial_m.dflareTargetTaps();
    try std.testing.expectEqual(@as(usize, 5), host_taps.len);
    for (0..h) |d| {
        try std.testing.expect(std.math.isFinite(tap_last[d]));
        try std.testing.expectApproxEqAbs(tap_last[d], host_taps[4][d], 1e-5);
    }

    // Run 4 serial decodes vs 8-node branching verifyTree + commitTreeKv.
    const branch_toks = [_]u32{ s_p0, (s_p0 + 3) % vocab, (s_p0 + 7) % vocab, (s_p0 + 11) % vocab };
    var serial_preds: [4]u32 = undefined;
    for (0..4) |st| {
        serial_preds[st] = try serial_m.stepDecode(branch_toks[st], 140 + @as(u32, @intCast(st)));
    }

    // Build 8-node draft tree whose accepted branch is nodes {0, 2, 5, 7}.
    const tree_toks = [_]u32{
        branch_toks[0], // 0 (d0)
        99, // 1 (d1 decoy)
        branch_toks[1], // 2 (d1 accepted)
        100, // 3 (d2 decoy)
        101, // 4 (d2 decoy)
        branch_toks[2], // 5 (d2 accepted)
        102, // 6 (d3 decoy)
        branch_toks[3], // 7 (d3 accepted)
    };
    const tree_pos = [_]u32{ 140, 141, 141, 142, 142, 142, 143, 143 };
    const tree_masks = [_]u64{
        0b0000_0001, // 0
        0b0000_0011, // 1
        0b0000_0101, // 2: {0,2}
        0b0000_1011, // 3
        0b0001_0101, // 4
        0b0010_0101, // 5: {0,2,5}
        0b0100_1011, // 6
        0b1010_0101, // 7: {0,2,5,7}
    };
    const vr = try tree_m.verifyTree(&tree_toks, &tree_pos, &tree_masks, 140);
    const acc_nodes = [_]u16{ 0, 2, 5, 7 };
    for (acc_nodes, 0..) |nid, st| {
        try std.testing.expectEqual(serial_preds[st], vr.argmax_tokens[nid]);
    }
    try tree_m.commitTreeKv(140, &acc_nodes);

    // Follow-up decode after commitTreeKv must match serial decode + DFlash tap history!
    const follow_tok: u32 = serial_preds[3];
    const s_post = try serial_m.stepDecode(follow_tok, 144);
    const t_post = try tree_m.stepDecode(follow_tok, 144);
    try std.testing.expectEqual(s_post, t_post);
    var max_logit_diff: f32 = 0.0;
    const s_lg = serial_m.readLogitsF16();
    const t_lg = tree_m.readLogitsF16();
    for (0..vocab) |vi| {
        max_logit_diff = @max(max_logit_diff, @abs(@as(f32, @floatCast(s_lg[vi])) - @as(f32, @floatCast(t_lg[vi]))));
    }
    try std.testing.expect(max_logit_diff < 5e-2);

    // Verify DFlash context history ring parity between serial decode and verifyTree+commitTreeKv!
    try std.testing.expectEqual(@as(u32, 145), serial_m.dflareGpuContextHistory().?.len);
    try std.testing.expectEqual(@as(u32, 145), tree_m.dflareGpuContextHistory().?.len);
    var s_tap: [128]f32 = undefined;
    var t_tap: [128]f32 = undefined;
    for (0..5) |ti| {
        try std.testing.expect(serial_m.readDFlareCtxTapF32(143, @intCast(ti), &s_tap));
        try std.testing.expect(tree_m.readDFlareCtxTapF32(143, @intCast(ti), &t_tap));
        var max_td: f32 = 0.0;
        for (0..h) |d| max_td = @max(max_td, @abs(s_tap[d] - t_tap[d]));
        try std.testing.expect(max_td < 3e-2);
    }
}

test "M9.1 G26: synthetic qwen3_5 (rmsnorm_unit_offset, GDN + 256-dim partial-RoPE q_gate_proj GQA) prefill/decode/verifyTree parity" {
    const allocator = std.testing.allocator;
    const qwen35_cfg_json =
        \\{
        \\  "model_type": "qwen3_5_text",
        \\  "vocab_size": 128,
        \\  "hidden_size": 128,
        \\  "intermediate_size": 128,
        \\  "num_hidden_layers": 4,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 256,
        \\  "linear_num_key_heads": 2,
        \\  "linear_num_value_heads": 4,
        \\  "linear_key_head_dim": 64,
        \\  "linear_value_head_dim": 64,
        \\  "linear_conv_kernel_dim": 4,
        \\  "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        \\  "rope_parameters": {
        \\    "rope_theta": 10000000.0,
        \\    "partial_rotary_factor": 0.25,
        \\    "mrope_section": [11, 11, 10]
        \\  },
        \\  "rms_norm_eps": 1e-6,
        \\  "rmsnorm_unit_offset": true,
        \\  "attn_output_gate": true
        \\}
    ;

    var cfg = try GraphConfig.fromJson(allocator, qwen35_cfg_json);
    defer cfg.deinit(allocator);
    try std.testing.expect(cfg.is_qwen3_5);
    try std.testing.expect(cfg.rmsnorm_unit_offset);
    try std.testing.expect(cfg.attn_output_gate);
    try std.testing.expectEqual(@as(u32, 256), cfg.head_dim);
    try std.testing.expectEqual(@as(u32, 64), cfg.effectiveRotaryDim(256));
    try std.testing.expectEqual(AttentionKind.gated_deltanet, cfg.axes.layer_attention_kinds[0]);
    try std.testing.expectEqual(AttentionKind.gqa_full, cfg.axes.layer_attention_kinds[3]);

    const h: u32 = cfg.hidden_size;
    const vocab: u32 = cfg.vocab_size;
    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            dt: amf.DType,
            layer: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = amf.NO_EXPERT,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
            });
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 701, vocab * h, 0.22));
    var nbuf: [160]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        const sbase: u64 = 8000 + l * 200;
        // Zero-centered weights (around 0.05) -> `(1.0 + w)` produces ~1.05 when rmsnorm_unit_offset is active!
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 1, h, 0.05));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 2, h, 0.05));
        if (cfg.axes.layer_attention_kinds[l] == .gated_deltanet) {
            const qk = cfg.gdnQkDim();
            const vd = cfg.gdnVDim();
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.q_proj", .{l}), .dense, .f16, @intCast(l), .{ qk, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 10, qk * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.k_proj", .{l}), .dense, .f16, @intCast(l), .{ qk, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 11, qk * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.v_proj", .{l}), .dense, .f16, @intCast(l), .{ vd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 12, vd * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.g_proj", .{l}), .dense, .f16, @intCast(l), .{ vd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 13, vd * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.o_proj", .{l}), .dense, .f16, @intCast(l), .{ h, vd, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 14, h * vd, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.a_proj.weight", .{l}), .dense, .bf16, @intCast(l), .{ cfg.linear_num_value_heads, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 15, cfg.linear_num_value_heads * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.b_proj.weight", .{l}), .dense, .bf16, @intCast(l), .{ cfg.linear_num_value_heads, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 16, cfg.linear_num_value_heads * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.A_log", .{l}), .dense, .f32, @intCast(l), .{ cfg.linear_num_value_heads, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 17, cfg.linear_num_value_heads, -1.0, 0.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.dt_bias", .{l}), .dense, .f32, @intCast(l), .{ cfg.linear_num_value_heads, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 18, cfg.linear_num_value_heads, -0.2, 0.2));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.conv1d.weight", .{l}), .dense, .f32, @intCast(l), .{ 2 * qk + vd, 4, 0, 0 }, 2, try fillDeterministicF32(allocator, sbase + 19, (2 * qk + vd) * 4, -0.25, 0.25));
            // Plain weight `1.0` on `linear_attn.norm.weight` (NOT +1 offset!).
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.norm.weight", .{l}), .norm, .bf16, @intCast(l), .{ cfg.linear_value_head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.linear_value_head_dim, 1.0));
        } else {
            const qd = cfg.qDim();
            const kvd = cfg.kvDim();
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, .f16, @intCast(l), .{ qd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 20, qd * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_gate_proj", .{l}), .dense, .f16, @intCast(l), .{ qd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 21, qd * h, 0.12));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, .f16, @intCast(l), .{ kvd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 22, kvd * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, .f16, @intCast(l), .{ kvd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 23, kvd * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .f16, @intCast(l), .{ h, qd, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 24, h * qd, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), .norm, .bf16, @intCast(l), .{ cfg.head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 25, cfg.head_dim, 0.05));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), .norm, .bf16, @intCast(l), .{ cfg.head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 26, cfg.head_dim, 0.05));
        }
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj", .{l}), .dense, .f16, @intCast(l), .{ cfg.intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 30, cfg.intermediate_size * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj", .{l}), .dense, .f16, @intCast(l), .{ cfg.intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 31, cfg.intermediate_size * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj", .{l}), .dense, .f16, @intCast(l), .{ h, cfg.intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 32, h * cfg.intermediate_size, 0.06));
    }
    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 910, h, 0.05));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 920, vocab * h, 0.14));

    const amf_bytes = try buildTestAmf(allocator, "synth-qwen3-5", blobs.items);
    defer allocator.free(amf_bytes);

    var serial_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer serial_m.deinit(allocator);

    var tree_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer tree_m.deinit(allocator);

    // Control with rmsnorm_unit_offset = false to prove (1 + w) materially shifts output logits.
    var cfg_no_offset = cfg;
    cfg_no_offset.rmsnorm_unit_offset = false;
    cfg_no_offset.axes.layer_attention_kinds = try allocator.dupe(AttentionKind, cfg.axes.layer_attention_kinds);
    defer allocator.free(cfg_no_offset.axes.layer_attention_kinds);
    var ctrl_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg_no_offset, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer ctrl_m.deinit(allocator);

    const prompt = [_]u32{ 4, 19, 37, 81, 12, 55, 7, 104 };
    const s_p0 = try serial_m.prefillChunk(&prompt, 0, true);
    const t_p0 = try tree_m.prefillChunk(&prompt, 0, true);
    _ = try ctrl_m.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(s_p0, t_p0);

    // Verify rmsnorm_unit_offset had strong non-trivial effect (weights are ~0.05 vs ~1.05).
    var ctrl_diff: f32 = 0.0;
    for (0..vocab) |vi| {
        ctrl_diff = @max(ctrl_diff, @abs(@as(f32, @floatCast(serial_m.readLogitsF16()[vi])) - @as(f32, @floatCast(ctrl_m.readLogitsF16()[vi]))));
    }
    try std.testing.expect(ctrl_diff > 0.1);

    // Verify serial decode vs branching verifyTree + commitTreeKv across GDN + 256-dim q_gate_proj GQA.
    const step_toks = [_]u32{ s_p0, (s_p0 + 5) % vocab, (s_p0 + 9) % vocab };
    var serial_preds: [3]u32 = undefined;
    for (0..3) |st| {
        serial_preds[st] = try serial_m.stepDecode(step_toks[st], 8 + @as(u32, @intCast(st)));
    }
    const tree_toks = [_]u32{ step_toks[0], 33, step_toks[1], 44, step_toks[2] };
    const tree_pos = [_]u32{ 8, 9, 9, 10, 10 };
    const tree_masks = [_]u64{ 0b00001, 0b00011, 0b00101, 0b01011, 0b10101 };
    const vr = try tree_m.verifyTree(&tree_toks, &tree_pos, &tree_masks, 8);
    const acc = [_]u16{ 0, 2, 4 };
    for (acc, 0..) |nid, st| {
        try std.testing.expectEqual(serial_preds[st], vr.argmax_tokens[nid]);
    }
    try tree_m.commitTreeKv(8, &acc);

    const s_post = try serial_m.stepDecode(serial_preds[2], 11);
    const t_post = try tree_m.stepDecode(serial_preds[2], 11);
    try std.testing.expectEqual(s_post, t_post);
    var max_diff: f32 = 0.0;
    for (0..vocab) |vi| {
        max_diff = @max(max_diff, @abs(@as(f32, @floatCast(serial_m.readLogitsF16()[vi])) - @as(f32, @floatCast(tree_m.readLogitsF16()[vi]))));
    }
    try std.testing.expect(max_diff < 5e-2);
}

test "M9.2 G27: synthetic glm_moe_dsa (index_topk_freq=4 3/4 shared DSA, zero-reindex MTP indices, interleaved RoPE, sigmoid+bias MoE) parity" {
    const allocator = std.testing.allocator;
    const glm_dsa_json =
        \\{
        \\  "model_type": "glm_moe_dsa",
        \\  "vocab_size": 128,
        \\  "hidden_size": 128,
        \\  "intermediate_size": 128,
        \\  "moe_intermediate_size": 64,
        \\  "n_shared_experts": 1,
        \\  "num_hidden_layers": 5,
        \\  "first_k_dense_replace": 1,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 32,
        \\  "q_lora_rank": 64,
        \\  "kv_lora_rank": 64,
        \\  "qk_nope_head_dim": 32,
        \\  "qk_rope_head_dim": 16,
        \\  "v_head_dim": 32,
        \\  "index_n_heads": 4,
        \\  "index_head_dim": 32,
        \\  "index_topk": 6,
        \\  "index_topk_freq": 4,
        \\  "index_skip_topk_offset": 1,
        \\  "index_share_for_mtp_iteration": true,
        \\  "rope_interleave": true,
        \\  "indexer_rope_interleave": true,
        \\  "rope_parameters": { "rope_theta": 8000000.0, "rope_type": "default" },
        \\  "rms_norm_eps": 1e-5,
        \\  "n_routed_experts": 8,
        \\  "num_experts_per_tok": 2,
        \\  "scoring_func": "sigmoid",
        \\  "norm_topk_prob": true,
        \\  "routed_scaling_factor": 2.5,
        \\  "eos_token_id": [154820, 154827]
        \\}
    ;

    try std.testing.expect(GraphConfig.isGraphConfigJson(glm_dsa_json));
    var cfg = try GraphConfig.fromJson(allocator, glm_dsa_json);
    defer cfg.deinit(allocator);
    try std.testing.expect(cfg.is_glm_moe_dsa);
    try std.testing.expectEqual(@as(u32, 64), cfg.shared_expert_intermediate_size);
    try std.testing.expectEqual(FfnKind.dense_swiglu, cfg.layerFfnKind(0));
    try std.testing.expectEqual(FfnKind.moe_swiglu, cfg.layerFfnKind(1));
    try std.testing.expectEqual(DsaIndexerMode.full, cfg.dsaIndexerMode(0));
    try std.testing.expectEqual(DsaIndexerMode.shared, cfg.dsaIndexerMode(1));
    try std.testing.expectEqual(DsaIndexerMode.shared, cfg.dsaIndexerMode(2));
    try std.testing.expectEqual(DsaIndexerMode.shared, cfg.dsaIndexerMode(3));
    try std.testing.expectEqual(DsaIndexerMode.full, cfg.dsaIndexerMode(4));
    try std.testing.expect(cfg.index_share_for_mtp_iteration);

    // Verify W30 LoRA/DoRA target parsing covers GLM-5.2/5.3 MLA & GLM-5.3-Flash KDA modules.
    try std.testing.expectEqual(lora.TargetProjection.q_a_proj, lora.TargetProjection.parseModuleName("self_attn.q_a_proj").?);
    try std.testing.expectEqual(lora.TargetProjection.q_b_proj, lora.TargetProjection.parseModuleName("self_attn.q_b_proj").?);
    try std.testing.expectEqual(lora.TargetProjection.kv_a_proj, lora.TargetProjection.parseModuleName("self_attn.kv_a_proj_with_mqa").?);
    try std.testing.expectEqual(lora.TargetProjection.kv_b_proj, lora.TargetProjection.parseModuleName("self_attn.kv_b_proj").?);
    try std.testing.expectEqual(lora.TargetProjection.b_proj, lora.TargetProjection.parseModuleName("linear_attn.b_proj").?);
    try std.testing.expectEqual(lora.TargetProjection.f_a_proj, lora.TargetProjection.parseModuleName("linear_attn.f_a_proj").?);
    try std.testing.expectEqual(lora.TargetProjection.f_b_proj, lora.TargetProjection.parseModuleName("linear_attn.f_b_proj").?);
    try std.testing.expectEqual(lora.TargetProjection.g_a_proj, lora.TargetProjection.parseModuleName("linear_attn.g_a_proj").?);
    try std.testing.expectEqual(lora.TargetProjection.g_b_proj, lora.TargetProjection.parseModuleName("linear_attn.g_b_proj").?);

    const h: u32 = cfg.hidden_size;
    const vocab: u32 = cfg.vocab_size;
    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(TestTensorBlob),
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
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
            });
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 9101, vocab * h, 0.25));
    var nbuf: [160]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        const sbase: u64 = 12000 + l * 400;
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));

        // MLA weights (present on every layer)
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_a_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.q_lora_rank, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 1, cfg.q_lora_rank * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_a_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.q_lora_rank, 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.q_lora_rank, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_b_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.mlaQDim(), cfg.q_lora_rank, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 2, cfg.mlaQDim() * cfg.q_lora_rank, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_a_proj_with_mqa", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.mlaKvADim(), h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 3, cfg.mlaKvADim() * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_a_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.kv_lora_rank, 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.kv_lora_rank, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_b_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.mlaKvBDim(), cfg.kv_lora_rank, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 4, cfg.mlaKvBDim() * cfg.kv_lora_rank, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, cfg.mlaVDim(), 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 5, h * cfg.mlaVDim(), 0.08));

        // DSA Indexer weights ONLY on `"full"` layers (`L0` and `L4`; `L1..L3` have NO indexer weights at all!)
        if (cfg.dsaIndexerMode(l) == .full) {
            const idx_q_dim = cfg.index_n_heads * cfg.index_head_dim;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.wq_b", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ idx_q_dim, cfg.q_lora_rank, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 10, idx_q_dim * cfg.q_lora_rank, 0.12));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.wk", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_head_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 11, cfg.index_head_dim * h, 0.12));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.k_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.index_head_dim, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.k_norm.bias", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 12, cfg.index_head_dim, 0.05));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.weights_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_n_heads, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 13, cfg.index_n_heads * h, 0.15));
        }

        if (cfg.layerFfnKind(l) == .dense_swiglu) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 20, cfg.intermediate_size * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 21, cfg.intermediate_size * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, cfg.intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 22, h * cfg.intermediate_size, 0.07));
        } else {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}), .router, .f32, @intCast(l), amf.NO_EXPERT, .{ cfg.num_experts, h, 0, 0 }, 2, try fillDeterministicF32(allocator, sbase + 30, cfg.num_experts * h, -0.25, 0.25));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.bias", .{l}), .router, .f32, @intCast(l), amf.NO_EXPERT, .{ cfg.num_experts, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 31, cfg.num_experts, -0.1, 0.1));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_experts.gate_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.shared_expert_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 32, cfg.shared_expert_intermediate_size * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_experts.up_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.shared_expert_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 33, cfg.shared_expert_intermediate_size * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_experts.down_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, cfg.shared_expert_intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 34, h * cfg.shared_expert_intermediate_size, 0.07));
            for (0..cfg.num_experts) |e| {
                const es: u64 = sbase + 50 + e * 5;
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ cfg.moe_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 1, cfg.moe_intermediate_size * h, 0.06));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ cfg.moe_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 2, cfg.moe_intermediate_size * h, 0.06));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ h, cfg.moe_intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 3, h * cfg.moe_intermediate_size, 0.06));
            }
        }
    }
    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 9901, vocab * h, 0.14));

    const amf_bytes = try buildTestAmf(allocator, "synth-glm-moe-dsa", blobs.items);
    defer allocator.free(amf_bytes);

    var wide_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
    });
    defer wide_m.deinit(allocator);

    var serial_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
    });
    defer serial_m.deinit(allocator);

    var tree_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
    });
    defer tree_m.deinit(allocator);

    const prompt = [_]u32{ 5, 17, 42, 83, 11, 64, 9, 97, 23, 51 };
    const w_p0 = try wide_m.prefillChunk(&prompt, 0, true);
    var s_p0: u32 = 0;
    for (prompt, 0..) |tok, pi| {
        s_p0 = try serial_m.stepDecode(tok, @intCast(pi));
    }
    try std.testing.expectEqual(s_p0, w_p0);
    // Verify exact shared-DSA zero-dispatch counts: 2 full layers + 3 shared layers per pass!
    try std.testing.expectEqual(@as(u64, 2), wide_m.dsa_full_index_dispatches);
    try std.testing.expectEqual(@as(u64, 3), wide_m.dsa_shared_reuse_hits);
    try std.testing.expectEqual(@as(u64, 2 * prompt.len), serial_m.dsa_full_index_dispatches);
    try std.testing.expectEqual(@as(u64, 3 * prompt.len), serial_m.dsa_shared_reuse_hits);

    // Verify `sharedMtpSparseIndices()` hook for `1L` `MTP` (`index_share_for_mtp_iteration = true`)!
    const mtp_idx_w = wide_m.sharedMtpSparseIndices();
    try std.testing.expect(mtp_idx_w.valid);
    try std.testing.expectEqual(@as(u32, cfg.index_topk), mtp_idx_w.k_selected);
    try std.testing.expectEqual(@as(usize, cfg.index_topk), mtp_idx_w.host_indices.len);
    for (mtp_idx_w.host_indices) |ti| {
        try std.testing.expect(ti < prompt.len);
    }

    var prefill_diff: f32 = 0.0;
    for (0..vocab) |vi| {
        prefill_diff = @max(prefill_diff, @abs(@as(f32, @floatCast(wide_m.readLogitsF16()[vi])) - @as(f32, @floatCast(serial_m.readLogitsF16()[vi]))));
    }
    try std.testing.expect(prefill_diff < 5e-2);

    // Verify branching `verifyTree` + `commitTreeKv` vs sequential `stepDecode`.
    _ = try tree_m.prefillChunk(&prompt, 0, true);
    const step_toks = [_]u32{ s_p0, (s_p0 + 3) % vocab, (s_p0 + 7) % vocab };
    var serial_preds: [3]u32 = undefined;
    for (0..3) |st| {
        serial_preds[st] = try serial_m.stepDecode(step_toks[st], @as(u32, @intCast(prompt.len + st)));
    }
    const tree_toks = [_]u32{ step_toks[0], 29, step_toks[1], 41, step_toks[2] };
    const tree_pos = [_]u32{ 10, 11, 11, 12, 12 };
    const tree_masks = [_]u64{ 0b00001, 0b00011, 0b00101, 0b01011, 0b10101 };
    const vr = try tree_m.verifyTree(&tree_toks, &tree_pos, &tree_masks, 10);
    const acc = [_]u16{ 0, 2, 4 };
    for (acc, 0..) |nid, st| {
        try std.testing.expectEqual(serial_preds[st], vr.argmax_tokens[nid]);
    }
    try tree_m.commitTreeKv(10, &acc);

    const s_post = try serial_m.stepDecode(serial_preds[2], 13);
    const t_post = try tree_m.stepDecode(serial_preds[2], 13);
    try std.testing.expectEqual(s_post, t_post);
    const mtp_idx_post = tree_m.sharedMtpSparseIndices();
    try std.testing.expect(mtp_idx_post.valid);
    try std.testing.expectEqual(@as(u32, cfg.index_topk), mtp_idx_post.k_selected);
    var post_diff: f32 = 0.0;
    for (0..vocab) |vi| {
        post_diff = @max(post_diff, @abs(@as(f32, @floatCast(serial_m.readLogitsF16()[vi])) - @as(f32, @floatCast(tree_m.readLogitsF16()[vi]))));
    }
    try std.testing.expect(post_diff < 5e-2);
}

test "M9.2 G27: synthetic glm5_next (20-step hc_mult=4 mHC Sinkhorn + 3L KDA + 1L NoPE MLA index_kpool=4 + swiglu_limit=10.0 + DFlash2 taps) parity" {
    const allocator = std.testing.allocator;
    const glm5_next_json =
        \\{
        \\  "model_type": "glm5_next",
        \\  "text_config": {
        \\    "model_type": "glm5_next_text",
        \\    "vocab_size": 128,
        \\    "hidden_size": 128,
        \\    "intermediate_size": 128,
        \\    "moe_intermediate_size": 64,
        \\    "n_shared_experts": 1,
        \\    "num_hidden_layers": 4,
        \\    "first_k_dense_replace": 1,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 4,
        \\    "head_dim": 0,
        \\    "q_lora_rank": 64,
        \\    "kv_lora_rank": 64,
        \\    "qk_nope_head_dim": 32,
        \\    "qk_rope_head_dim": 0,
        \\    "v_head_dim": 32,
        \\    "mla_use_nope": true,
        \\    "mhc": true,
        \\    "hc_mult": 4,
        \\    "hc_sinkhorn_iters": 20,
        \\    "hc_eps": 1e-6,
        \\    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention"],
        \\    "linear_attn_config": {
        \\      "num_heads": 4,
        \\      "head_dim": 32,
        \\      "gate_lower_bound": -5.0,
        \\      "short_conv_kernel_size": 4
        \\    },
        \\    "index_n_heads": 4,
        \\    "index_head_dim": 32,
        \\    "index_topk": 8,
        \\    "index_kpool": 4,
        \\    "index_kpool_always_select_tail": true,
        \\    "index_share_for_mtp_iteration": true,
        \\    "rms_norm_eps": 1e-5,
        \\    "n_routed_experts": 8,
        \\    "num_experts_per_tok": 2,
        \\    "scoring_func": "sigmoid",
        \\    "norm_topk_prob": true,
        \\    "routed_scaling_factor": 2.5,
        \\    "swiglu_limit": 10.0,
        \\    "eos_token_id": [154820, 154827, 154829]
        \\  }
        \\}
    ;

    try std.testing.expect(GraphConfig.isGraphConfigJson(glm5_next_json));
    var cfg = try GraphConfig.fromJson(allocator, glm5_next_json);
    defer cfg.deinit(allocator);
    try std.testing.expect(cfg.is_glm5_next);
    try std.testing.expectEqual(ResidualKind.mhc_sinkhorn20, cfg.axes.residual_kind);
    try std.testing.expectEqual(@as(u32, 4), cfg.mhc_num_streams);
    try std.testing.expectEqual(@as(u32, 20), cfg.mhc_sinkhorn_iters);
    try std.testing.expectEqual(AttentionKind.kda_linear, cfg.axes.layer_attention_kinds[0]);
    try std.testing.expectEqual(AttentionKind.mla_dsa, cfg.axes.layer_attention_kinds[3]);
    try std.testing.expectEqual(@as(u32, 0), cfg.qk_rope_head_dim);
    try std.testing.expectEqual(@as(u32, 4), cfg.index_kpool);
    try std.testing.expect(cfg.index_kpool_always_select_tail);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), cfg.swiglu_limit, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -5.0), cfg.kda_lower_bound, 1e-5);

    const h: u32 = cfg.hidden_size;
    const vocab: u32 = cfg.vocab_size;
    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(TestTensorBlob),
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
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
            });
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 15101, vocab * h, 0.25));
    var nbuf: [160]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        const sbase: u64 = 20000 + l * 500;
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));

        // 20-step hc_mult=4 mHC weights for both `hc_attn` and `hc_ffn`
        for ([_][]const u8{ "attn", "ffn" }, 0..) |sub, si| {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.hc_{s}_fn", .{ l, sub }), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 24, 4 * h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 1 + si * 3, 24 * 4 * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.hc_{s}_base", .{ l, sub }), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ 24, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 2 + si * 3, 24, -0.3, 0.3));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.hc_{s}_scale", .{ l, sub }), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ 3, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 3 + si * 3, 3, 0.05, 0.25));
        }

        if (cfg.axes.layer_attention_kinds[l] == .kda_linear) {
            const qkv_d = cfg.kdaQkvDim();
            const lr = cfg.effectiveKdaLoraRank();
            // Exercise BOTH separate projections (`L0, L1`) and fused `fused_qkvbfg_a_proj` (`L2`).
            if (l == 2) {
                const fused_n = 3 * qkv_d + cfg.kda_num_heads + 2 * lr;
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.fused_qkvbfg_a_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ fused_n, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 10, fused_n * h, 0.07));
            } else {
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.q_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qkv_d, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 10, qkv_d * h, 0.07));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.k_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qkv_d, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 11, qkv_d * h, 0.07));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.v_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qkv_d, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 12, qkv_d * h, 0.07));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.b_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.kda_num_heads, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 13, cfg.kda_num_heads * h, 0.09));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.f_a_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ lr, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 14, lr * h, 0.08));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.g_a_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ lr, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 15, lr * h, 0.08));
            }
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.f_b_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qkv_d, lr, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 16, qkv_d * lr, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.g_b_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qkv_d, lr, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 17, qkv_d * lr, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.o_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, qkv_d, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 18, h * qkv_d, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.q_conv1d.weight", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ qkv_d, 4, 0, 0 }, 2, try fillDeterministicF32(allocator, sbase + 19, qkv_d * 4, -0.25, 0.25));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.k_conv1d.weight", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ qkv_d, 4, 0, 0 }, 2, try fillDeterministicF32(allocator, sbase + 20, qkv_d * 4, -0.25, 0.25));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.v_conv1d.weight", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ qkv_d, 4, 0, 0 }, 2, try fillDeterministicF32(allocator, sbase + 21, qkv_d * 4, -0.25, 0.25));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.A_log", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ cfg.kda_num_heads, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 22, cfg.kda_num_heads, -1.0, 0.5));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.dt_bias", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ qkv_d, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 23, qkv_d, -0.2, 0.2));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.o_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.kda_head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.kda_head_dim, 1.0));
        } else {
            // NoPE MLA (`qk_rope_head_dim = 0`) + `index_kpool = 4`
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_a_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.q_lora_rank, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 30, cfg.q_lora_rank * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_a_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.q_lora_rank, 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.q_lora_rank, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_b_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.mlaQDim(), cfg.q_lora_rank, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 31, cfg.mlaQDim() * cfg.q_lora_rank, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_a_proj_with_mqa", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.mlaKvADim(), h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 32, cfg.mlaKvADim() * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_a_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.kv_lora_rank, 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.kv_lora_rank, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_b_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.mlaKvBDim(), cfg.kv_lora_rank, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 33, cfg.mlaKvBDim() * cfg.kv_lora_rank, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, cfg.mlaVDim(), 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 34, h * cfg.mlaVDim(), 0.08));

            const idx_q_dim = cfg.index_n_heads * cfg.index_head_dim;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.wq_b", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ idx_q_dim, cfg.q_lora_rank, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 40, idx_q_dim * cfg.q_lora_rank, 0.12));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.wk", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_head_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 41, cfg.index_head_dim * h, 0.12));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.k_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.index_head_dim, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.k_norm.bias", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 42, cfg.index_head_dim, 0.05));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.weights_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_n_heads, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 43, cfg.index_n_heads * h, 0.15));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.kpool_gate", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_head_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 44, cfg.index_head_dim * h, 0.10));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.kpool_ape", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ cfg.index_kpool, cfg.index_head_dim, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 45, cfg.index_kpool * cfg.index_head_dim, 0.10));
        }

        if (cfg.layerFfnKind(l) == .dense_swiglu) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 60, cfg.intermediate_size * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 61, cfg.intermediate_size * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, cfg.intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 62, h * cfg.intermediate_size, 0.07));
        } else {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}), .router, .f32, @intCast(l), amf.NO_EXPERT, .{ cfg.num_experts, h, 0, 0 }, 2, try fillDeterministicF32(allocator, sbase + 70, cfg.num_experts * h, -0.25, 0.25));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.bias", .{l}), .router, .f32, @intCast(l), amf.NO_EXPERT, .{ cfg.num_experts, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 71, cfg.num_experts, -0.1, 0.1));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_experts.gate_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.shared_expert_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 72, cfg.shared_expert_intermediate_size * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_experts.up_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ cfg.shared_expert_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 73, cfg.shared_expert_intermediate_size * h, 0.07));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_experts.down_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, cfg.shared_expert_intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 74, h * cfg.shared_expert_intermediate_size, 0.07));
            for (0..cfg.num_experts) |e| {
                const es: u64 = sbase + 90 + e * 5;
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ cfg.moe_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 1, cfg.moe_intermediate_size * h, 0.06));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ cfg.moe_intermediate_size, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 2, cfg.moe_intermediate_size * h, 0.06));
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ h, cfg.moe_intermediate_size, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 3, h * cfg.moe_intermediate_size, 0.06));
            }
        }
    }
    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 29901, vocab * h, 0.14));

    const amf_bytes = try buildTestAmf(allocator, "synth-glm5-next", blobs.items);
    defer allocator.free(amf_bytes);

    var wide_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .dflare_ctx_hist_cap = 64,
    });
    defer wide_m.deinit(allocator);

    var serial_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .dflare_ctx_hist_cap = 64,
    });
    defer serial_m.deinit(allocator);

    var tree_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .dflare_ctx_hist_cap = 64,
    });
    defer tree_m.deinit(allocator);

    // 11 tokens = 2 complete kpool=4 pools (8 tokens) + 3 unpooled tail tokens!
    const prompt = [_]u32{ 3, 14, 27, 58, 91, 6, 44, 72, 19, 85, 31 };
    const w_p0 = try wide_m.prefillChunk(&prompt, 0, true);
    var s_p0: u32 = 0;
    for (prompt, 0..) |tok, pi| {
        s_p0 = try serial_m.stepDecode(tok, @intCast(pi));
    }
    try std.testing.expectEqual(s_p0, w_p0);
    try std.testing.expect(wide_m.hasDFlareCtxHistory());
    try std.testing.expectEqual(@as(u32, prompt.len), wide_m.dflare_ctx_hist_len);

    // Verify `sharedMtpSparseIndices()` selects top pools + all 3 unpooled tail tokens (`8 + 3 = 11`).
    const mtp_idx = wide_m.sharedMtpSparseIndices();
    try std.testing.expect(mtp_idx.valid);
    try std.testing.expectEqual(@as(u32, 11), mtp_idx.k_selected);
    var prefill_diff: f32 = 0.0;
    for (0..vocab) |vi| {
        prefill_diff = @max(prefill_diff, @abs(@as(f32, @floatCast(wide_m.readLogitsF16()[vi])) - @as(f32, @floatCast(serial_m.readLogitsF16()[vi]))));
    }
    try std.testing.expect(prefill_diff < 5e-2);

    // Verify branching `verifyTree` + `commitTreeKv` across 20-step mHC + 3L KDA (separate + fused) + NoPE MLA kpool=4!
    _ = try tree_m.prefillChunk(&prompt, 0, true);
    const step_toks = [_]u32{ s_p0, (s_p0 + 4) % vocab, (s_p0 + 9) % vocab };
    var serial_preds: [3]u32 = undefined;
    for (0..3) |st| {
        serial_preds[st] = try serial_m.stepDecode(step_toks[st], @as(u32, @intCast(prompt.len + st)));
    }
    const tree_toks = [_]u32{ step_toks[0], 22, step_toks[1], 67, step_toks[2] };
    const tree_pos = [_]u32{ 11, 12, 12, 13, 13 };
    const tree_masks = [_]u64{ 0b00001, 0b00011, 0b00101, 0b01011, 0b10101 };
    const vr = try tree_m.verifyTree(&tree_toks, &tree_pos, &tree_masks, 11);
    const acc = [_]u16{ 0, 2, 4 };
    for (acc, 0..) |nid, st| {
        try std.testing.expectEqual(serial_preds[st], vr.argmax_tokens[nid]);
    }
    try tree_m.commitTreeKv(11, &acc);

    const s_post = try serial_m.stepDecode(serial_preds[2], 14);
    const t_post = try tree_m.stepDecode(serial_preds[2], 14);
    try std.testing.expectEqual(s_post, t_post);
    var post_diff: f32 = 0.0;
    for (0..vocab) |vi| {
        post_diff = @max(post_diff, @abs(@as(f32, @floatCast(serial_m.readLogitsF16()[vi])) - @as(f32, @floatCast(tree_m.readLogitsF16()[vi]))));
    }
    try std.testing.expect(post_diff < 5e-2);
}

test "M9.2 Glm5NextVision sidecar VisionTowerConfig inference and image-dependent prefillMultimodal" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m92_glm5_vis");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try buildSynthQwen4TestBundle(allocator, 4, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    // Exercise exact `glm5-next-tiny-random-vision` head_dim=8 / vis_hidden=16 + 4D downsample + SwiGLU merger.
    const vis_bytes = try buildSynthGlm5VisionSidecarAmfBytes(
        allocator,
        2,
        16,
        8,
        32,
        bundle.cfg.hidden_size,
        48,
        14,
        2,
        2,
    );
    defer allocator.free(vis_bytes);
    const vis_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "glm5_vision.amf" });
    defer allocator.free(vis_path);
    try writeBytesFile(vis_path, vis_bytes);

    var m_a = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
        .vision_amf_path = vis_path,
        .vision_max_patches = 64,
    });
    defer m_a.deinit(allocator);

    try std.testing.expect(m_a.hasVisionTower());
    const vcfg = m_a.visionTowerConfig();
    try std.testing.expectEqual(@as(u32, 2), vcfg.num_layers);
    try std.testing.expectEqual(@as(u32, 16), vcfg.vis_hidden);
    try std.testing.expectEqual(@as(u32, 32), vcfg.vis_intermediate);
    try std.testing.expectEqual(@as(u32, 2), vcfg.num_heads);
    try std.testing.expectEqual(@as(u32, 8), vcfg.head_dim);
    try std.testing.expectEqual(@as(u32, 2), vcfg.spatial_merge);
    try std.testing.expectEqual(@as(u32, 48), vcfg.merger_hidden);
    try std.testing.expectEqual(vision_mod.VisionMlpKind.swiglu, vcfg.mlp_kind);
    try std.testing.expect(vcfg.rope_global_half_split);
    try std.testing.expect(vcfg.channel_first_spatial_merge);
    try std.testing.expect(vcfg.merger_is_swiglu);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), vcfg.swiglu_limit, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), vcfg.layer_norm_eps, 1e-8);
    try std.testing.expectEqual(@as(usize, 0), m_a.visionOwnedWiredBytes());

    var m_b = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
        .vision_amf_path = vis_path,
        .vision_max_patches = 64,
    });
    defer m_b.deinit(allocator);

    const f_a0 = try metal.VisionFrame.init(m_a.device, .bgra8, 56, 56);
    defer f_a0.close();
    const f_a1 = try metal.VisionFrame.init(m_a.device, .bgra8, 56, 56);
    defer f_a1.close();
    try fillTestSolidBgra8Frame(f_a0, 56, 56, 240, 10, 10);
    try fillTestSolidBgra8Frame(f_a1, 56, 56, 240, 10, 10);

    const f_b0 = try metal.VisionFrame.init(m_b.device, .bgra8, 56, 56);
    defer f_b0.close();
    const f_b1 = try metal.VisionFrame.init(m_b.device, .bgra8, 56, 56);
    defer f_b1.close();
    try fillTestSolidBgra8Frame(f_b0, 56, 56, 10, 10, 240);
    try fillTestSolidBgra8Frame(f_b1, 56, 56, 10, 10, 240);

    const prefix = [_]u32{ 1, 4 };
    const suffix = [_]u32{7};
    const mm_a = try m_a.prefillMultimodal(allocator, &prefix, &suffix, &.{ f_a0, f_a1 }, .{
        .anyres_mode = .smart_resize,
        .compute_logits = true,
    });
    const mm_b = try m_b.prefillMultimodal(allocator, &prefix, &suffix, &.{ f_b0, f_b1 }, .{
        .anyres_mode = .smart_resize,
        .compute_logits = true,
    });
    try std.testing.expect(mm_a.vision_tower_active and mm_b.vision_tower_active);
    try std.testing.expectEqual(@as(u32, 4), mm_a.vision_tokens);
    try std.testing.expectEqual(mm_a.vision_tokens, mm_b.vision_tokens);
    try std.testing.expect(mm_a.first_token < bundle.cfg.vocab_size);
    try std.testing.expect(mm_b.first_token < bundle.cfg.vocab_size);

    const la = m_a.readLastLogitsF16();
    const lb = m_b.readLastLogitsF16();
    var max_diff: f32 = 0.0;
    for (0..bundle.cfg.vocab_size) |vi| {
        const va: f32 = @floatCast(la[vi]);
        const vb: f32 = @floatCast(lb[vi]);
        try std.testing.expect(std.math.isFinite(va) and std.math.isFinite(vb));
        max_diff = @max(max_diff, @abs(va - vb));
    }
    try std.testing.expect(max_diff > 1e-4);
}

test "M9.2 Glm5NextVision real glm5-next-tiny-random-vision.amf sidecar verification (AMINFER_MODELS_DIR)" {
    const allocator = std.testing.allocator;
    const models_dir_c = std.c.getenv("AMINFER_MODELS_DIR") orelse return;
    const models_dir = std.mem.span(models_dir_c);
    if (models_dir.len == 0) return;

    const vis_path = try std.fs.path.joinZ(allocator, &.{ models_dir, "glm5-next-tiny-random-vision.amf" });
    defer allocator.free(vis_path);

    var vis_file = amf.AmfFile.open(allocator, vis_path) catch return;
    defer vis_file.close(allocator);

    // 1. Verify exact Glm5NextVision config inference from the real HF-converted sidecar.
    const vcfg = try inferVisionConfigFromEntries(.{ .sidecar = &vis_file.parsed }, 32, 64);
    try std.testing.expect(vcfg.has_vision);
    try std.testing.expectEqual(@as(u32, 2), vcfg.num_layers);
    try std.testing.expectEqual(@as(u32, 16), vcfg.vis_hidden);
    try std.testing.expectEqual(@as(u32, 32), vcfg.vis_intermediate);
    try std.testing.expectEqual(@as(u32, 2), vcfg.num_heads);
    try std.testing.expectEqual(@as(u32, 8), vcfg.head_dim);
    try std.testing.expectEqual(@as(u32, 32), vcfg.lm_hidden);
    try std.testing.expectEqual(@as(u32, 32), vcfg.merger_hidden);
    try std.testing.expectEqual(@as(u32, 14), vcfg.patch_size);
    try std.testing.expectEqual(@as(u32, 2), vcfg.t_patch);
    try std.testing.expectEqual(@as(u32, 2), vcfg.spatial_merge);
    try std.testing.expectEqual(vision_mod.VisionMlpKind.swiglu, vcfg.mlp_kind);
    try std.testing.expect(vcfg.rope_global_half_split);
    try std.testing.expect(vcfg.channel_first_spatial_merge);
    try std.testing.expect(vcfg.merger_is_swiglu);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), vcfg.swiglu_limit, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), vcfg.layer_norm_eps, 1e-8);

    // 2. Load the real `glm5-next-tiny-random.amf` + `glm5-next-tiny-random-vision.amf` pair if present.
    const main_path = try std.fs.path.joinZ(allocator, &.{ models_dir, "glm5-next-tiny-random.amf" });
    defer allocator.free(main_path);
    var main_file = amf.AmfFile.open(allocator, main_path) catch return;
    defer main_file.close(allocator);
    const cfg_json = (try main_file.readMetadataAlloc(allocator, amf.META_CONFIG_JSON)) orelse return;
    defer allocator.free(cfg_json);
    var gcfg = try GraphConfig.fromJson(allocator, cfg_json);
    defer gcfg.deinit(allocator);

    var m_a = try GraphModel.loadFromFile(allocator, main_path, gcfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .vision_amf_path = vis_path,
        .vision_max_patches = 64,
    });
    defer m_a.deinit(allocator);
    try std.testing.expect(m_a.hasVisionTower());
    try std.testing.expectEqual(@as(u32, 8), m_a.visionTowerConfig().head_dim);

    var m_b = try GraphModel.loadFromFile(allocator, main_path, gcfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .vision_amf_path = vis_path,
        .vision_max_patches = 64,
    });
    defer m_b.deinit(allocator);

    const f_a0 = try metal.VisionFrame.init(m_a.device, .bgra8, 56, 56);
    defer f_a0.close();
    const f_a1 = try metal.VisionFrame.init(m_a.device, .bgra8, 56, 56);
    defer f_a1.close();
    try fillTestSolidBgra8Frame(f_a0, 56, 56, 240, 10, 10);
    try fillTestSolidBgra8Frame(f_a1, 56, 56, 240, 10, 10);

    const f_b0 = try metal.VisionFrame.init(m_b.device, .bgra8, 56, 56);
    defer f_b0.close();
    const f_b1 = try metal.VisionFrame.init(m_b.device, .bgra8, 56, 56);
    defer f_b1.close();
    try fillTestSolidBgra8Frame(f_b0, 56, 56, 10, 10, 240);
    try fillTestSolidBgra8Frame(f_b1, 56, 56, 10, 10, 240);

    const prefix = [_]u32{ 1, 2 };
    const suffix = [_]u32{3};
    const mm_a = try m_a.prefillMultimodal(allocator, &prefix, &suffix, &.{ f_a0, f_a1 }, .{
        .anyres_mode = .smart_resize,
        .compute_logits = true,
    });
    const mm_b = try m_b.prefillMultimodal(allocator, &prefix, &suffix, &.{ f_b0, f_b1 }, .{
        .anyres_mode = .smart_resize,
        .compute_logits = true,
    });
    try std.testing.expect(mm_a.vision_tower_active and mm_b.vision_tower_active);
    try std.testing.expectEqual(@as(u32, 4), mm_a.vision_tokens);
    try std.testing.expect(mm_a.first_token < gcfg.vocab_size);
    try std.testing.expect(mm_b.first_token < gcfg.vocab_size);

    const la = m_a.readLastLogitsF16();
    const lb = m_b.readLastLogitsF16();
    var max_diff: f32 = 0.0;
    for (0..gcfg.vocab_size) |vi| {
        const va: f32 = @floatCast(la[vi]);
        const vb: f32 = @floatCast(lb[vi]);
        try std.testing.expect(std.math.isFinite(va) and std.math.isFinite(vb));
        max_diff = @max(max_diff, @abs(va - vb));
    }
    try std.testing.expect(max_diff > 1e-4);
}

test "M9.3 G28: bailing_hybrid (Ling-3.1) config, dense Q3 KDA, head_wise Gated MLA, group-limited top-2 MoE, per-layer swiglu_limit_list, W30 LoRA, and CPU fp32 == GPU parity" {
    const allocator = std.testing.allocator;

    // 1. Verify full 72-layer `Ling-3.1-flash-1019` HF `config.json` parser coverage.
    {
        const ling31_hf_json =
            \\{
            \\  "model_type": "bailing_hybrid",
            \\  "vocab_size": 157184,
            \\  "hidden_size": 4096,
            \\  "intermediate_size": 12288,
            \\  "moe_intermediate_size": 1536,
            \\  "num_hidden_layers": 72,
            \\  "first_k_dense_replace": 1,
            \\  "layer_group_size": 8,
            \\  "num_attention_heads": 64,
            \\  "num_key_value_heads": 64,
            \\  "q_lora_rank": 1536,
            \\  "kv_lora_rank": 512,
            \\  "qk_nope_head_dim": 128,
            \\  "qk_rope_head_dim": 64,
            \\  "v_head_dim": 128,
            \\  "linear_attn_kind": "kda",
            \\  "no_kda_lora": true,
            \\  "linear_num_value_heads": 32,
            \\  "linear_value_head_dim": 128,
            \\  "kda_lower_bound": -5.0,
            \\  "mla_gated_proj": true,
            \\  "gated_attention_proj_granularity_type": "head_wise",
            \\  "rope_theta": 6000000.0,
            \\  "rope_interleave": true,
            \\  "num_experts": 512,
            \\  "num_shared_experts": 1,
            \\  "num_experts_per_tok": 8,
            \\  "n_group": 8,
            \\  "topk_group": 4,
            \\  "score_function": "sigmoid",
            \\  "norm_topk_prob": true,
            \\  "routed_scaling_factor": 2.5,
            \\  "rms_norm_eps": 1e-6,
            \\  "expert_swiglu_limit_list": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,10,10,10,10,10,10],
            \\  "share_expert_swiglu_limit_list": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,10,10,10,10,10,10,10]
            \\}
        ;
        try std.testing.expect(GraphConfig.isGraphConfigJson(ling31_hf_json));
        var hf_cfg = try GraphConfig.fromJson(allocator, ling31_hf_json);
        defer hf_cfg.deinit(allocator);
        try std.testing.expect(hf_cfg.is_bailing_hybrid);
        try std.testing.expect(hf_cfg.no_kda_lora);
        try std.testing.expect(hf_cfg.mla_gated_proj);
        try std.testing.expect(hf_cfg.mla_gate_head_wise);
        try std.testing.expect(hf_cfg.rope_interleave);
        try std.testing.expectEqual(@as(u32, 64), hf_cfg.mlaGateDim());
        try std.testing.expectEqual(@as(u32, 512), hf_cfg.num_experts);
        try std.testing.expectEqual(@as(u32, 8), hf_cfg.moe_n_group);
        try std.testing.expectEqual(@as(u32, 4), hf_cfg.moe_topk_group);
        try std.testing.expectEqual(@as(u32, 2), hf_cfg.moe_group_score_topk);
        try std.testing.expectApproxEqAbs(@as(f32, 2.5), hf_cfg.moe_routed_scaling_factor, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 6_000_000.0), hf_cfg.rope_theta, 1.0);
        // 7:1 KDA:MLA pattern across 72 layers (`(l+1)%8 == 0` -> MLA full-causal `.none`, else KDA)
        for (0..72) |li| {
            if ((li + 1) % 8 == 0) {
                try std.testing.expectEqual(AttentionKind.mla_dsa, hf_cfg.axes.layer_attention_kinds[li]);
                try std.testing.expectEqual(DsaIndexerMode.none, hf_cfg.dsaIndexerMode(li));
            } else {
                try std.testing.expectEqual(AttentionKind.kda_linear, hf_cfg.axes.layer_attention_kinds[li]);
            }
        }
        // Per-layer `expert_swiglu_limit_list` (`[65..71] = 10`) vs `share_expert_swiglu_limit_list` (`[64..71] = 10`)!
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), hf_cfg.layerExpertSwigluLimit(64), 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), hf_cfg.layerSharedSwigluLimit(64), 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), hf_cfg.layerExpertSwigluLimit(65), 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), hf_cfg.layerSharedSwigluLimit(65), 1e-6);
    }

    // 2. Build 2-layer synthetic `bailing_hybrid` model (`L0`: `no_kda_lora` dense KDA with Q3 `{f,g}_proj`
    //    + dense FFN `swiglu_limit=0`; `L1`: full-causal `head_wise` Gated MLA + 16E group-limited top-2 MoE
    //    with `expert_swiglu_limit=10.0` & `share_expert_swiglu_limit=10.0`).
    const synth_json =
        \\{
        \\  "model_type": "bailing_hybrid",
        \\  "vocab_size": 64,
        \\  "hidden_size": 128,
        \\  "intermediate_size": 128,
        \\  "moe_intermediate_size": 64,
        \\  "num_hidden_layers": 2,
        \\  "first_k_dense_replace": 1,
        \\  "layer_group_size": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 4,
        \\  "q_lora_rank": 64,
        \\  "kv_lora_rank": 64,
        \\  "qk_nope_head_dim": 32,
        \\  "qk_rope_head_dim": 32,
        \\  "v_head_dim": 32,
        \\  "linear_attn_kind": "kda",
        \\  "no_kda_lora": true,
        \\  "linear_num_value_heads": 4,
        \\  "linear_value_head_dim": 32,
        \\  "kda_lower_bound": -5.0,
        \\  "short_conv_kernel_size": 4,
        \\  "mla_gated_proj": true,
        \\  "gated_attention_proj_granularity_type": "head_wise",
        \\  "rope_theta": 6000000.0,
        \\  "rope_interleave": true,
        \\  "num_experts": 16,
        \\  "num_shared_experts": 1,
        \\  "num_experts_per_tok": 4,
        \\  "n_group": 4,
        \\  "topk_group": 2,
        \\  "score_function": "sigmoid",
        \\  "norm_topk_prob": true,
        \\  "routed_scaling_factor": 2.5,
        \\  "rms_norm_eps": 1e-6,
        \\  "expert_swiglu_limit_list": [0.0, 10.0],
        \\  "share_expert_swiglu_limit_list": [0.0, 10.0]
        \\}
    ;
    var cfg = try GraphConfig.fromJson(allocator, synth_json);
    defer cfg.deinit(allocator);
    try std.testing.expectEqual(AttentionKind.kda_linear, cfg.axes.layer_attention_kinds[0]);
    try std.testing.expectEqual(AttentionKind.mla_dsa, cfg.axes.layer_attention_kinds[1]);
    try std.testing.expectEqual(DsaIndexerMode.none, cfg.dsaIndexerMode(1));

    const h: usize = cfg.hidden_size;
    const vocab: usize = cfg.vocab_size;
    const qkv_d: usize = cfg.kdaQkvDim();
    const n_heads: usize = cfg.num_attention_heads;
    const q_rank: usize = cfg.q_lora_rank;
    const kv_rank: usize = cfg.kv_lora_rank;
    const inter: usize = cfg.intermediate_size;
    const moe_i: usize = cfg.moe_intermediate_size;
    const sh_i: usize = cfg.shared_expert_intermediate_size;
    const n_exp: usize = cfg.num_experts;

    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
    var owned_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (blobs.items) |b| allocator.free(b.bytes);
        blobs.deinit(allocator);
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
    }

    const addB = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            dt: amf.DType,
            layer: u16,
            exp_id: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
            data_bytes_ov: u64,
            p_off: u64,
            p_bytes: u64,
        ) ![]const u8 {
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = exp_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
                .data_bytes_override = data_bytes_ov,
                .params_offset = p_off,
                .params_bytes = p_bytes,
            });
            return data;
        }
    }.call;

    const w_embed = try addB(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ @intCast(vocab), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31001, vocab * h, 0.25), 0, 0, 0);

    // Layer 0: Dense KDA (`no_kda_lora = true`, `RCO-Q3` `q3_affine` `f_proj` & `g_proj`) + Dense SwiGLU (`swiglu_limit = 0.0`)
    const l0_in_norm = try addB(allocator, &blobs, &owned_names, "layers.0.input_layernorm.weight", .norm, .bf16, 0, amf.NO_EXPERT, .{ @intCast(h), 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0, 0);
    const l0_post_norm = try addB(allocator, &blobs, &owned_names, "layers.0.post_attention_layernorm.weight", .norm, .bf16, 0, amf.NO_EXPERT, .{ @intCast(h), 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0, 0);
    const l0_q = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.q_proj", .dense, .f16, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31101, qkv_d * h, 0.08), 0, 0, 0);
    const l0_k = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.k_proj", .dense, .f16, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31102, qkv_d * h, 0.08), 0, 0, 0);
    const l0_v = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.v_proj", .dense, .f16, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31103, qkv_d * h, 0.08), 0, 0, 0);
    const l0_b = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.b_proj", .dense, .f16, 0, amf.NO_EXPERT, .{ @intCast(cfg.kda_num_heads), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31104, cfg.kda_num_heads * h, 0.10), 0, 0, 0);
    const f_q3 = try fillDeterministicQ3(allocator, 31105, qkv_d, h, 0.10);
    const l0_f = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.f_proj", .dense, .q3_affine, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), @intCast(h), 0, 0 }, 2, f_q3.bytes, f_q3.data_bytes, f_q3.params_offset, f_q3.params_bytes);
    const g_q3 = try fillDeterministicQ3(allocator, 31106, qkv_d, h, 0.10);
    const l0_g = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.g_proj", .dense, .q3_affine, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), @intCast(h), 0, 0 }, 2, g_q3.bytes, g_q3.data_bytes, g_q3.params_offset, g_q3.params_bytes);
    const l0_o = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.o_proj", .dense, .f16, 0, amf.NO_EXPERT, .{ @intCast(h), @intCast(qkv_d), 0, 0 }, 2, try fillDeterministicF16(allocator, 31107, h * qkv_d, 0.08), 0, 0, 0);
    const l0_qc = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.q_conv1d.weight", .dense, .f32, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), 4, 0, 0 }, 2, try fillDeterministicF32(allocator, 31108, qkv_d * 4, -0.25, 0.25), 0, 0, 0);
    const l0_kc = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.k_conv1d.weight", .dense, .f32, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), 4, 0, 0 }, 2, try fillDeterministicF32(allocator, 31109, qkv_d * 4, -0.25, 0.25), 0, 0, 0);
    const l0_vc = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.v_conv1d.weight", .dense, .f32, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), 4, 0, 0 }, 2, try fillDeterministicF32(allocator, 31110, qkv_d * 4, -0.25, 0.25), 0, 0, 0);
    const l0_alog = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.A_log", .dense, .f32, 0, amf.NO_EXPERT, .{ @intCast(cfg.kda_num_heads), 0, 0, 0 }, 1, try fillDeterministicF32(allocator, 31111, cfg.kda_num_heads, -0.8, 0.4), 0, 0, 0);
    const l0_dt = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.dt_bias", .dense, .f32, 0, amf.NO_EXPERT, .{ @intCast(qkv_d), 0, 0, 0 }, 1, try fillDeterministicF32(allocator, 31112, qkv_d, -0.2, 0.2), 0, 0, 0);
    const l0_onorm = try addB(allocator, &blobs, &owned_names, "layers.0.linear_attn.o_norm.weight", .norm, .bf16, 0, amf.NO_EXPERT, .{ @intCast(cfg.kda_head_dim), 0, 0, 0 }, 1, try fillConstantBf16(allocator, cfg.kda_head_dim, 1.0), 0, 0, 0);
    const l0_fg = try addB(allocator, &blobs, &owned_names, "layers.0.mlp.gate_proj", .dense, .f16, 0, amf.NO_EXPERT, .{ @intCast(inter), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31120, inter * h, 0.08), 0, 0, 0);
    const l0_fu = try addB(allocator, &blobs, &owned_names, "layers.0.mlp.up_proj", .dense, .f16, 0, amf.NO_EXPERT, .{ @intCast(inter), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31121, inter * h, 0.08), 0, 0, 0);
    const l0_fd = try addB(allocator, &blobs, &owned_names, "layers.0.mlp.down_proj", .dense, .f16, 0, amf.NO_EXPERT, .{ @intCast(h), @intCast(inter), 0, 0 }, 2, try fillDeterministicF16(allocator, 31122, h * inter, 0.08), 0, 0, 0);

    // Layer 1: Full-causal `head_wise` Gated MLA (`g_proj [n_heads, h]`) + 16E group-limited top-2 MoE (`swiglu_limit = 10.0`)
    const l1_in_norm = try addB(allocator, &blobs, &owned_names, "layers.1.input_layernorm.weight", .norm, .bf16, 1, amf.NO_EXPERT, .{ @intCast(h), 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0, 0);
    const l1_post_norm = try addB(allocator, &blobs, &owned_names, "layers.1.post_attention_layernorm.weight", .norm, .bf16, 1, amf.NO_EXPERT, .{ @intCast(h), 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0, 0);
    const l1_qa = try addB(allocator, &blobs, &owned_names, "layers.1.self_attn.q_a_proj", .dense, .f16, 1, amf.NO_EXPERT, .{ @intCast(q_rank), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31201, q_rank * h, 0.08), 0, 0, 0);
    const l1_qan = try addB(allocator, &blobs, &owned_names, "layers.1.self_attn.q_a_layernorm.weight", .norm, .bf16, 1, amf.NO_EXPERT, .{ @intCast(q_rank), 0, 0, 0 }, 1, try fillConstantBf16(allocator, q_rank, 1.0), 0, 0, 0);
    const l1_qb = try addB(allocator, &blobs, &owned_names, "layers.1.self_attn.q_b_proj", .dense, .f16, 1, amf.NO_EXPERT, .{ cfg.mlaQDim(), @intCast(q_rank), 0, 0 }, 2, try fillDeterministicF16(allocator, 31202, cfg.mlaQDim() * q_rank, 0.08), 0, 0, 0);
    const l1_kva = try addB(allocator, &blobs, &owned_names, "layers.1.self_attn.kv_a_proj_with_mqa", .dense, .f16, 1, amf.NO_EXPERT, .{ cfg.mlaKvADim(), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31203, cfg.mlaKvADim() * h, 0.08), 0, 0, 0);
    const l1_kvan = try addB(allocator, &blobs, &owned_names, "layers.1.self_attn.kv_a_layernorm.weight", .norm, .bf16, 1, amf.NO_EXPERT, .{ @intCast(kv_rank), 0, 0, 0 }, 1, try fillConstantBf16(allocator, kv_rank, 1.0), 0, 0, 0);
    const l1_kvb = try addB(allocator, &blobs, &owned_names, "layers.1.self_attn.kv_b_proj", .dense, .f16, 1, amf.NO_EXPERT, .{ cfg.mlaKvBDim(), @intCast(kv_rank), 0, 0 }, 2, try fillDeterministicF16(allocator, 31204, cfg.mlaKvBDim() * kv_rank, 0.08), 0, 0, 0);
    const l1_gproj = try addB(allocator, &blobs, &owned_names, "layers.1.self_attn.g_proj", .dense, .f16, 1, amf.NO_EXPERT, .{ @intCast(n_heads), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31205, n_heads * h, 0.35), 0, 0, 0);
    const l1_o = try addB(allocator, &blobs, &owned_names, "layers.1.self_attn.o_proj", .dense, .f16, 1, amf.NO_EXPERT, .{ @intCast(h), cfg.mlaVDim(), 0, 0 }, 2, try fillDeterministicF16(allocator, 31206, h * cfg.mlaVDim(), 0.08), 0, 0, 0);

    const l1_rw = try addB(allocator, &blobs, &owned_names, "layers.1.mlp.gate.weight", .router, .f32, 1, amf.NO_EXPERT, .{ @intCast(n_exp), @intCast(h), 0, 0 }, 2, try fillDeterministicF32(allocator, 31210, n_exp * h, -0.35, 0.35), 0, 0, 0);
    const l1_rb = try addB(allocator, &blobs, &owned_names, "layers.1.mlp.gate.bias", .router, .f32, 1, amf.NO_EXPERT, .{ @intCast(n_exp), 0, 0, 0 }, 1, try fillDeterministicF32(allocator, 31299, n_exp, -0.80, 0.80), 0, 0, 0);
    const l1_sg = try addB(allocator, &blobs, &owned_names, "layers.1.mlp.shared_experts.gate_proj", .dense, .f16, 1, amf.NO_EXPERT, .{ @intCast(sh_i), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31212, sh_i * h, 0.25), 0, 0, 0);
    const l1_su = try addB(allocator, &blobs, &owned_names, "layers.1.mlp.shared_experts.up_proj", .dense, .f16, 1, amf.NO_EXPERT, .{ @intCast(sh_i), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31213, sh_i * h, 0.25), 0, 0, 0);
    const l1_sd = try addB(allocator, &blobs, &owned_names, "layers.1.mlp.shared_experts.down_proj", .dense, .f16, 1, amf.NO_EXPERT, .{ @intCast(h), @intCast(sh_i), 0, 0 }, 2, try fillDeterministicF16(allocator, 31214, h * sh_i, 0.06), 0, 0, 0);

    var exp_g: [16][]const u8 = undefined;
    var exp_u: [16][]const u8 = undefined;
    var exp_d: [16][]const u8 = undefined;
    var nbuf: [128]u8 = undefined;
    for (0..n_exp) |e| {
        const es: u64 = 31300 + e * 5;
        exp_g[e] = try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.1.mlp.experts.{d}.gate_proj", .{e}), .hot_expert, .f16, 1, @intCast(e), .{ @intCast(moe_i), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, es + 1, moe_i * h, 0.22), 0, 0, 0);
        exp_u[e] = try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.1.mlp.experts.{d}.up_proj", .{e}), .hot_expert, .f16, 1, @intCast(e), .{ @intCast(moe_i), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, es + 2, moe_i * h, 0.22), 0, 0, 0);
        exp_d[e] = try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.1.mlp.experts.{d}.down_proj", .{e}), .hot_expert, .f16, 1, @intCast(e), .{ @intCast(h), @intCast(moe_i), 0, 0 }, 2, try fillDeterministicF16(allocator, es + 3, h * moe_i, 0.06), 0, 0, 0);
    }

    const w_fnorm = try addB(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ @intCast(h), 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0, 0);
    const w_lm = try addB(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ @intCast(vocab), @intCast(h), 0, 0 }, 2, try fillDeterministicF16(allocator, 31999, vocab * h, 0.16), 0, 0, 0);

    const amf_bytes = try buildTestAmf(allocator, "synth-ling31-bailing-hybrid", blobs.items);
    defer allocator.free(amf_bytes);

    var wide_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{ .max_seq_len = 64, .max_tree_nodes = 16 });
    defer wide_m.deinit(allocator);
    var serial_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{ .max_seq_len = 64, .max_tree_nodes = 16 });
    defer serial_m.deinit(allocator);
    var tree_m = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{ .max_seq_len = 64, .max_tree_nodes = 16 });
    defer tree_m.deinit(allocator);
    try std.testing.expect(serial_m.layers[0].attn.kda.no_kda_lora);
    try std.testing.expect(serial_m.layers[1].attn.mla_dsa.g_proj != null);
    try std.testing.expect(serial_m.layers[1].router_bias != null);
    try std.testing.expect(serial_m.layers[1].shared_expert != null);

    // 3. Exact CPU-FP32 forward reference for `bailing_hybrid` (dense Q3 KDA + head_wise Gated MLA + group-limited top-2 MoE)
    const prompt = [_]u32{ 5, 19, 33, 47, 12, 28 };
    const copyLeF16 = struct {
        fn go(alloc: std.mem.Allocator, raw: []const u8, count: usize) ![]f16 {
            const out = try alloc.alloc(f16, count);
            for (0..count) |i| {
                out[i] = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            }
            return out;
        }
    }.go;
    const copyLeF32 = struct {
        fn go(alloc: std.mem.Allocator, raw: []const u8, count: usize) ![]f32 {
            const out = try alloc.alloc(f32, count);
            for (0..count) |i| {
                out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            }
            return out;
        }
    }.go;
    const w_embed_h = try copyLeF16(allocator, w_embed, vocab * h);
    defer allocator.free(w_embed_h);
    const qc_f32 = try copyLeF32(allocator, l0_qc, qkv_d * 4);
    defer allocator.free(qc_f32);
    const kc_f32 = try copyLeF32(allocator, l0_kc, qkv_d * 4);
    defer allocator.free(kc_f32);
    const vc_f32 = try copyLeF32(allocator, l0_vc, qkv_d * 4);
    defer allocator.free(vc_f32);
    const alog_f32 = try copyLeF32(allocator, l0_alog, cfg.kda_num_heads);
    defer allocator.free(alog_f32);
    const dt_f32 = try copyLeF32(allocator, l0_dt, qkv_d);
    defer allocator.free(dt_f32);
    const rw_f32 = try copyLeF32(allocator, l1_rw, n_exp * h);
    defer allocator.free(rw_f32);
    const rb_f32 = try copyLeF32(allocator, l1_rb, n_exp);
    defer allocator.free(rb_f32);
    const kvb_h = try copyLeF16(allocator, l1_kvb, cfg.mlaKvBDim() * kv_rank);
    defer allocator.free(kvb_h);

    var cpu_conv_q: [3 * 128]f32 = @splat(0.0);
    var cpu_conv_k: [3 * 128]f32 = @splat(0.0);
    var cpu_conv_v: [3 * 128]f32 = @splat(0.0);
    var cpu_kda_state: [4 * 32 * 32]f32 = @splat(0.0);
    var cpu_mla_lat: [16][64]f32 = @splat(@splat(0.0));
    var cpu_mla_rope: [16][32]f32 = @splat(@splat(0.0));

    const runCpuStep = struct {
        fn step(
            tok: u32,
            pos: usize,
            emb_h: []const f16,
            l0_in_n: []const u8,
            l0_post_n: []const u8,
            w_q: []const u8,
            w_k: []const u8,
            w_v: []const u8,
            w_b: []const u8,
            w_f_q3: []const u8,
            f_poff: usize,
            w_g_q3: []const u8,
            g_poff: usize,
            w_o0: []const u8,
            qc: []const f32,
            kc: []const f32,
            vc: []const f32,
            alog: []const f32,
            dt: []const f32,
            onorm: []const u8,
            fg0: []const u8,
            fu0: []const u8,
            fd0: []const u8,
            l1_in_n: []const u8,
            l1_post_n: []const u8,
            qa: []const u8,
            qan: []const u8,
            qb: []const u8,
            kva: []const u8,
            kvan: []const u8,
            kvb: []const f16,
            gproj1: []const u8,
            o1: []const u8,
            rw: []const f32,
            rb: []const f32,
            sg1: []const u8,
            su1: []const u8,
            sd1: []const u8,
            eg: *const [16][]const u8,
            eu: *const [16][]const u8,
            ed: *const [16][]const u8,
            fnorm: []const u8,
            lm: []const u8,
            conv_q: *[3 * 128]f32,
            conv_k: *[3 * 128]f32,
            conv_v: *[3 * 128]f32,
            kda_s: *[4 * 32 * 32]f32,
            mla_lat: *[16][64]f32,
            mla_rope: *[16][32]f32,
            out_logits: *[64]f32,
        ) void {
            var x: [128]f32 = undefined;
            for (0..128) |i| x[i] = @floatCast(emb_h[@as(usize, tok) * 128 + i]);

            // Layer 0: KDA (`no_kda_lora = true`, Q3 `{f,g}_proj`)
            var xn: [128]f32 = undefined;
            cpuRmsNormBf16(&x, l0_in_n, &xn, 1e-6);
            var q_raw: [128]f32 = undefined;
            var k_raw: [128]f32 = undefined;
            var v_raw: [128]f32 = undefined;
            var b_raw: [4]f32 = undefined;
            var f_raw: [128]f32 = undefined;
            var z_raw: [128]f32 = undefined;
            cpuMatvecF16(w_q, &xn, &q_raw, 128, 128);
            cpuMatvecF16(w_k, &xn, &k_raw, 128, 128);
            cpuMatvecF16(w_v, &xn, &v_raw, 128, 128);
            cpuMatvecF16(w_b, &xn, &b_raw, 4, 128);
            cpuMatvecQ3(w_f_q3, f_poff, &xn, &f_raw, 128, 128);
            cpuMatvecQ3(w_g_q3, g_poff, &xn, &z_raw, 128, 128);

            var q_eff: [128]f32 = undefined;
            var k_eff: [128]f32 = undefined;
            var v_eff: [128]f32 = undefined;
            for (0..128) |c| {
                const aq = conv_q[0 * 128 + c] * qc[c * 4 + 0] + conv_q[1 * 128 + c] * qc[c * 4 + 1] + conv_q[2 * 128 + c] * qc[c * 4 + 2] + q_raw[c] * qc[c * 4 + 3];
                const ak = conv_k[0 * 128 + c] * kc[c * 4 + 0] + conv_k[1 * 128 + c] * kc[c * 4 + 1] + conv_k[2 * 128 + c] * kc[c * 4 + 2] + k_raw[c] * kc[c * 4 + 3];
                const av = conv_v[0 * 128 + c] * vc[c * 4 + 0] + conv_v[1 * 128 + c] * vc[c * 4 + 1] + conv_v[2 * 128 + c] * vc[c * 4 + 2] + v_raw[c] * vc[c * 4 + 3];
                q_eff[c] = aq * sigmoidF32(aq);
                k_eff[c] = ak * sigmoidF32(ak);
                v_eff[c] = av * sigmoidF32(av);
                conv_q[0 * 128 + c] = conv_q[1 * 128 + c];
                conv_q[1 * 128 + c] = conv_q[2 * 128 + c];
                conv_q[2 * 128 + c] = q_raw[c];
                conv_k[0 * 128 + c] = conv_k[1 * 128 + c];
                conv_k[1 * 128 + c] = conv_k[2 * 128 + c];
                conv_k[2 * 128 + c] = k_raw[c];
                conv_v[0 * 128 + c] = conv_v[1 * 128 + c];
                conv_v[1 * 128 + c] = conv_v[2 * 128 + c];
                conv_v[2 * 128 + c] = v_raw[c];
            }

            var kda_out: [128]f32 = undefined;
            for (0..4) |hd| {
                const beta_h = sigmoidF32(b_raw[hd]);
                const exp_a = @exp(alog[hd]);
                var q_sq: f32 = 0.0;
                var k_sq: f32 = 0.0;
                for (0..32) |dk| {
                    q_sq += q_eff[hd * 32 + dk] * q_eff[hd * 32 + dk];
                    k_sq += k_eff[hd * 32 + dk] * k_eff[hd * 32 + dk];
                }
                const q_fac = (1.0 / @sqrt(@as(f32, 32.0))) / @sqrt(q_sq + 1e-6);
                const k_fac = 1.0 / @sqrt(k_sq + 1e-6);
                var qh: [32]f32 = undefined;
                var kh: [32]f32 = undefined;
                var alph: [32]f32 = undefined;
                for (0..32) |dk| {
                    qh[dk] = q_eff[hd * 32 + dk] * q_fac;
                    kh[dk] = k_eff[hd * 32 + dk] * k_fac;
                    const g_val = -5.0 * sigmoidF32(exp_a * (f_raw[hd * 32 + dk] + dt[hd * 32 + dk]));
                    alph[dk] = @exp(g_val);
                }
                var oh: [32]f32 = undefined;
                for (0..32) |dv| {
                    var pred: f32 = 0.0;
                    for (0..32) |dk| {
                        const s_dec = kda_s[(hd * 32 + dk) * 32 + dv] * alph[dk];
                        kda_s[(hd * 32 + dk) * 32 + dv] = s_dec;
                        pred += s_dec * kh[dk];
                    }
                    const delta = beta_h * (v_eff[hd * 32 + dv] - pred);
                    var o_acc: f32 = 0.0;
                    for (0..32) |dk| {
                        const s_new = kda_s[(hd * 32 + dk) * 32 + dv] + kh[dk] * delta;
                        kda_s[(hd * 32 + dk) * 32 + dv] = s_new;
                        o_acc += s_new * qh[dk];
                    }
                    oh[dv] = o_acc;
                }
                var oh_n: [32]f32 = undefined;
                cpuRmsNormBf16(&oh, onorm, &oh_n, 1e-6);
                for (0..32) |dv| kda_out[hd * 32 + dv] = oh_n[dv] * sigmoidF32(z_raw[hd * 32 + dv]);
            }
            var proj0: [128]f32 = undefined;
            cpuMatvecF16(w_o0, &kda_out, &proj0, 128, 128);
            for (0..128) |i| x[i] += proj0[i];

            // Layer 0 Dense SwiGLU (`swiglu_limit = 0.0`)
            cpuRmsNormBf16(&x, l0_post_n, &xn, 1e-6);
            var g0: [128]f32 = undefined;
            var up0: [128]f32 = undefined;
            cpuMatvecF16(fg0, &xn, &g0, 128, 128);
            cpuMatvecF16(fu0, &xn, &up0, 128, 128);
            for (0..128) |i| g0[i] = (g0[i] * sigmoidF32(g0[i])) * up0[i];
            var d0: [128]f32 = undefined;
            cpuMatvecF16(fd0, &g0, &d0, 128, 128);
            for (0..128) |i| x[i] += d0[i];

            // Layer 1: Full-causal `head_wise` Gated MLA (`g_proj [4, 128]`)
            cpuRmsNormBf16(&x, l1_in_n, &xn, 1e-6);
            var qa_v: [64]f32 = undefined;
            var qan_v: [64]f32 = undefined;
            var qb_v: [4 * 64]f32 = undefined;
            cpuMatvecF16(qa, &xn, &qa_v, 64, 128);
            cpuRmsNormBf16(&qa_v, qan, &qan_v, 1e-6);
            cpuMatvecF16(qb, &qan_v, &qb_v, 4 * 64, 64);

            var kva_v: [96]f32 = undefined;
            cpuMatvecF16(kva, &xn, &kva_v, 96, 128);
            cpuRmsNormBf16(kva_v[0..64], kvan, &mla_lat[pos], 1e-6);
            @memcpy(&mla_rope[pos], kva_v[64..96]);
            cpuRopeInterleaveInPlace(&mla_rope[pos], 1, 32, @intCast(pos), 6_000_000.0);

            var q_pe: [4 * 32]f32 = undefined;
            for (0..4) |hd| {
                @memcpy(q_pe[hd * 32 ..][0..32], qb_v[hd * 64 + 32 ..][0..32]);
            }
            cpuRopeInterleaveInPlace(&q_pe, 4, 32, @intCast(pos), 6_000_000.0);

            var mla_gate: [4]f32 = undefined;
            cpuMatvecF16(gproj1, &xn, &mla_gate, 4, 128);

            const mla_scale = 1.0 / @sqrt(@as(f32, 32.0 + 32.0));
            var attn_v: [4 * 32]f32 = undefined;
            for (0..4) |hd| {
                // Absorb `q_nope` with `W_uk^T`: `kvb` has `[4 * (32 + 32), 64]`, k_nope rows `[hd*64 .. hd*64+32]`, v rows `[hd*64+32 .. hd*64+64]`.
                var q_abs: [64]f32 = @splat(0.0);
                for (0..32) |dn| {
                    const qv = qb_v[hd * 64 + dn];
                    const kb_row = kvb[(hd * 64 + dn) * 64 ..][0..64];
                    for (0..64) |r| q_abs[r] += qv * @as(f32, @floatCast(kb_row[r]));
                }
                var scores: [16]f32 = undefined;
                var mx: f32 = -std.math.inf(f32);
                for (0..pos + 1) |k| {
                    var dv: f32 = 0.0;
                    for (0..64) |r| dv += q_abs[r] * mla_lat[k][r];
                    for (0..32) |r| dv += q_pe[hd * 32 + r] * mla_rope[k][r];
                    scores[k] = dv * mla_scale;
                    mx = @max(mx, scores[k]);
                }
                var den: f32 = 0.0;
                for (0..pos + 1) |k| {
                    scores[k] = @exp(scores[k] - mx);
                    den += scores[k];
                }
                var ctx_lat: [64]f32 = @splat(0.0);
                for (0..pos + 1) |k| {
                    const p = scores[k] / den;
                    for (0..64) |r| ctx_lat[r] += p * mla_lat[k][r];
                }
                const g_hw = sigmoidF32(mla_gate[hd]);
                for (0..32) |dv| {
                    var acc: f32 = 0.0;
                    const vb_row = kvb[(hd * 64 + 32 + dv) * 64 ..][0..64];
                    for (0..64) |r| acc += @as(f32, @floatCast(vb_row[r])) * ctx_lat[r];
                    attn_v[hd * 32 + dv] = acc * g_hw;
                }
            }
            var proj1: [128]f32 = undefined;
            cpuMatvecF16(o1, &attn_v, &proj1, 128, 128);
            for (0..128) |i| x[i] += proj1[i];

            // Layer 1: 16E `group_limited_topk` (`n_group=4, topk_group=2, top-2 sum, top_k=4, scale=2.5`)
            // + shared expert, BOTH with `swiglu_limit = 10.0`!
            cpuRmsNormBf16(&x, l1_post_n, &xn, 1e-6);
            var sigs: [16]f32 = undefined;
            var choices: [16]f32 = undefined;
            for (0..16) |e| {
                var lg: f32 = 0.0;
                for (0..128) |c| lg += rw[e * 128 + c] * xn[c];
                sigs[e] = sigmoidF32(lg);
                choices[e] = sigs[e] + rb[e];
            }
            var g_sc: [4]f32 = undefined;
            for (0..4) |g| {
                var m1: f32 = -std.math.inf(f32);
                var m2: f32 = -std.math.inf(f32);
                for (0..4) |j| {
                    const ch = choices[g * 4 + j];
                    if (ch > m1) {
                        m2 = m1;
                        m1 = ch;
                    } else if (ch > m2) {
                        m2 = ch;
                    }
                }
                g_sc[g] = m1 + m2;
            }
            var g_ok: [4]bool = @splat(false);
            for (0..2) |_| {
                var bg: usize = 0;
                var bv: f32 = -std.math.inf(f32);
                for (0..4) |g| {
                    if (!g_ok[g] and g_sc[g] > bv) {
                        bv = g_sc[g];
                        bg = g;
                    }
                }
                g_ok[bg] = true;
            }
            var sel_e: [4]usize = undefined;
            var sel_w: [4]f32 = undefined;
            var used: [16]bool = @splat(false);
            var wsum: f32 = 0.0;
            for (0..4) |ki| {
                var be: usize = 0;
                var bc: f32 = -std.math.inf(f32);
                for (0..16) |e| {
                    if (!used[e] and g_ok[e / 4] and choices[e] > bc) {
                        bc = choices[e];
                        be = e;
                    }
                }
                used[be] = true;
                sel_e[ki] = be;
                sel_w[ki] = sigs[be];
                wsum += sigs[be];
            }

            var ffn_acc: [128]f32 = @splat(0.0);
            for (0..4) |ki| {
                const wt = (sel_w[ki] / (wsum + 1e-20)) * 2.5;
                var eg_v: [64]f32 = undefined;
                var eu_v: [64]f32 = undefined;
                var ed_v: [128]f32 = undefined;
                cpuMatvecF16(eg[sel_e[ki]], &xn, &eg_v, 64, 128);
                cpuMatvecF16(eu[sel_e[ki]], &xn, &eu_v, 64, 128);
                for (0..64) |i| {
                    const gv = @min(eg_v[i], 10.0);
                    const uv = std.math.clamp(eu_v[i], -10.0, 10.0);
                    eg_v[i] = (gv * sigmoidF32(gv)) * uv;
                }
                cpuMatvecF16(ed[sel_e[ki]], &eg_v, &ed_v, 128, 64);
                for (0..128) |i| ffn_acc[i] += wt * ed_v[i];
            }
            // Shared expert (`swiglu_limit = 10.0`)
            {
                var sg_v: [64]f32 = undefined;
                var su_v: [64]f32 = undefined;
                var sd_v: [128]f32 = undefined;
                cpuMatvecF16(sg1, &xn, &sg_v, 64, 128);
                cpuMatvecF16(su1, &xn, &su_v, 64, 128);
                for (0..64) |i| {
                    const gv = @min(sg_v[i], 10.0);
                    const uv = std.math.clamp(su_v[i], -10.0, 10.0);
                    sg_v[i] = (gv * sigmoidF32(gv)) * uv;
                }
                cpuMatvecF16(sd1, &sg_v, &sd_v, 128, 64);
                for (0..128) |i| ffn_acc[i] += sd_v[i];
            }
            for (0..128) |i| x[i] += ffn_acc[i];

            cpuRmsNormBf16(&x, fnorm, &xn, 1e-6);
            cpuMatvecF16(lm, &xn, out_logits, 64, 128);
        }
    }.step;

    var cpu_logits: [64]f32 = undefined;
    var s_p0: u32 = 0;
    for (prompt, 0..) |tok, pi| {
        s_p0 = try serial_m.stepDecode(tok, @intCast(pi));
        runCpuStep(
            tok,
            pi,
            w_embed_h,
            l0_in_norm,
            l0_post_norm,
            l0_q,
            l0_k,
            l0_v,
            l0_b,
            l0_f,
            @intCast(f_q3.params_offset),
            l0_g,
            @intCast(g_q3.params_offset),
            l0_o,
            qc_f32,
            kc_f32,
            vc_f32,
            alog_f32,
            dt_f32,
            l0_onorm,
            l0_fg,
            l0_fu,
            l0_fd,
            l1_in_norm,
            l1_post_norm,
            l1_qa,
            l1_qan,
            l1_qb,
            l1_kva,
            l1_kvan,
            kvb_h,
            l1_gproj,
            l1_o,
            rw_f32,
            rb_f32,
            l1_sg,
            l1_su,
            l1_sd,
            &exp_g,
            &exp_u,
            &exp_d,
            w_fnorm,
            w_lm,
            &cpu_conv_q,
            &cpu_conv_k,
            &cpu_conv_v,
            &cpu_kda_state,
            &cpu_mla_lat,
            &cpu_mla_rope,
            &cpu_logits,
        );
    }

    const w_p0 = try wide_m.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(s_p0, w_p0);

    var serial_logits: [64]f32 = undefined;
    var wide_logits: [64]f32 = undefined;
    for (0..vocab) |vi| {
        serial_logits[vi] = @floatCast(serial_m.readLogitsF16()[vi]);
        wide_logits[vi] = @floatCast(wide_m.readLogitsF16()[vi]);
    }
    try std.testing.expect(cosSimF32(&cpu_logits, &serial_logits) >= 0.9999);
    try std.testing.expect(cosSimF32(&cpu_logits, &wide_logits) >= 0.9999);

    // 4. Branching `verifyTree` + `commitTreeKv` + post-commit `stepDecode` parity against serial & CPU-FP32!
    _ = try tree_m.prefillChunk(&prompt, 0, true);
    const step_toks = [_]u32{ s_p0, (s_p0 + 5) % @as(u32, @intCast(vocab)), (s_p0 + 11) % @as(u32, @intCast(vocab)) };
    var serial_preds: [3]u32 = undefined;
    for (0..3) |st| {
        serial_preds[st] = try serial_m.stepDecode(step_toks[st], @intCast(prompt.len + st));
        runCpuStep(
            step_toks[st],
            prompt.len + st,
            w_embed_h,
            l0_in_norm,
            l0_post_norm,
            l0_q,
            l0_k,
            l0_v,
            l0_b,
            l0_f,
            @intCast(f_q3.params_offset),
            l0_g,
            @intCast(g_q3.params_offset),
            l0_o,
            qc_f32,
            kc_f32,
            vc_f32,
            alog_f32,
            dt_f32,
            l0_onorm,
            l0_fg,
            l0_fu,
            l0_fd,
            l1_in_norm,
            l1_post_norm,
            l1_qa,
            l1_qan,
            l1_qb,
            l1_kva,
            l1_kvan,
            kvb_h,
            l1_gproj,
            l1_o,
            rw_f32,
            rb_f32,
            l1_sg,
            l1_su,
            l1_sd,
            &exp_g,
            &exp_u,
            &exp_d,
            w_fnorm,
            w_lm,
            &cpu_conv_q,
            &cpu_conv_k,
            &cpu_conv_v,
            &cpu_kda_state,
            &cpu_mla_lat,
            &cpu_mla_rope,
            &cpu_logits,
        );
    }
    const tree_toks = [_]u32{ step_toks[0], 17, step_toks[1], 41, step_toks[2] };
    const tree_pos = [_]u32{ 6, 7, 7, 8, 8 };
    const tree_masks = [_]u64{ 0b00001, 0b00011, 0b00101, 0b01011, 0b10101 };
    const vr = try tree_m.verifyTree(&tree_toks, &tree_pos, &tree_masks, 6);
    const acc = [_]u16{ 0, 2, 4 };
    for (acc, 0..) |nid, st| {
        try std.testing.expectEqual(serial_preds[st], vr.argmax_tokens[nid]);
    }
    try tree_m.commitTreeKv(6, &acc);

    // Verify KDA committed state, KDA conv1d state, and MLA KV cache match after `commitTreeKv`!
    {
        const s_kda = try serial_m.kda_arena.?.committedLayerSlice(0);
        const t_kda = try tree_m.kda_arena.?.committedLayerSlice(0);
        var max_kda_diff: f32 = 0.0;
        var max_kda_cpu_diff: f32 = 0.0;
        for (s_kda, t_kda, cpu_kda_state) |sv, tv, cv| {
            max_kda_diff = @max(max_kda_diff, @abs(sv - tv));
            max_kda_cpu_diff = @max(max_kda_cpu_diff, @abs(sv - cv));
        }
        try std.testing.expect(max_kda_diff < 1e-4);
        try std.testing.expect(max_kda_cpu_diff < 2e-3);

        const s_raw = serial_m.scratch_arena.bytes();
        const t_raw = tree_m.scratch_arena.bytes();
        const s_kv_off: usize = @intCast((try serial_m.g27_mla_kv_arena.?.layerBinding(serial_m.scratch_buf, 0)).offset);
        const t_kv_off: usize = @intCast((try tree_m.g27_mla_kv_arena.?.layerBinding(tree_m.scratch_buf, 0)).offset);
        const s_kv: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, s_raw[s_kv_off..][0 .. 9 * 96 * 2]));
        const t_kv: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, t_raw[t_kv_off..][0 .. 9 * 96 * 2]));
        var max_kv_diff: f32 = 0.0;
        for (s_kv, t_kv) |sv, tv| {
            max_kv_diff = @max(max_kv_diff, @abs(@as(f32, @floatCast(sv)) - @as(f32, @floatCast(tv))));
        }
        try std.testing.expect(max_kv_diff < 5e-3);

        const s_cs_off: usize = @intCast(serial_m.layers[0].attn.kda.conv_state_off);
        const t_cs_off: usize = @intCast(tree_m.layers[0].attn.kda.conv_state_off);
        const s_cs: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, s_raw[s_cs_off..][0 .. 3 * 3 * 128 * 2]));
        const t_cs: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, t_raw[t_cs_off..][0 .. 3 * 3 * 128 * 2]));
        var max_cs_diff: f32 = 0.0;
        for (s_cs, t_cs) |sv, tv| max_cs_diff = @max(max_cs_diff, @abs(@as(f32, @floatCast(sv)) - @as(f32, @floatCast(tv))));
        try std.testing.expect(max_cs_diff < 1e-4);
    }

    const s_post = try serial_m.stepDecode(serial_preds[2], 9);
    const t_post = try tree_m.stepDecode(serial_preds[2], 9);
    runCpuStep(
        serial_preds[2],
        9,
        w_embed_h,
        l0_in_norm,
        l0_post_norm,
        l0_q,
        l0_k,
        l0_v,
        l0_b,
        l0_f,
        @intCast(f_q3.params_offset),
        l0_g,
        @intCast(g_q3.params_offset),
        l0_o,
        qc_f32,
        kc_f32,
        vc_f32,
        alog_f32,
        dt_f32,
        l0_onorm,
        l0_fg,
        l0_fu,
        l0_fd,
        l1_in_norm,
        l1_post_norm,
        l1_qa,
        l1_qan,
        l1_qb,
        l1_kva,
        l1_kvan,
        kvb_h,
        l1_gproj,
        l1_o,
        rw_f32,
        rb_f32,
        l1_sg,
        l1_su,
        l1_sd,
        &exp_g,
        &exp_u,
        &exp_d,
        w_fnorm,
        w_lm,
        &cpu_conv_q,
        &cpu_conv_k,
        &cpu_conv_v,
        &cpu_kda_state,
        &cpu_mla_lat,
        &cpu_mla_rope,
        &cpu_logits,
    );
    var tree_post_logits: [64]f32 = undefined;
    for (0..vocab) |vi| {
        serial_logits[vi] = @floatCast(serial_m.readLogitsF16()[vi]);
        tree_post_logits[vi] = @floatCast(tree_m.readLogitsF16()[vi]);
    }
    try std.testing.expectEqual(s_post, t_post);
    try std.testing.expect(cosSimF32(&cpu_logits, &serial_logits) >= 0.9999);
    try std.testing.expect(cosSimF32(&cpu_logits, &tree_post_logits) >= 0.9999);

    // H4: `GraphBatchRuntime.init` must reject `.kda` / `.mla_dsa` models upfront.
    try std.testing.expectError(
        error.UnsupportedArchitecture,
        GraphBatchRuntime.init(allocator, &serial_m, .{ .max_slots = 2 }),
    );

    // 5. W30 LoRA/DoRA coverage on `bailing_hybrid` `linear_attn.{f_proj,g_proj}` + `self_attn.g_proj`
    var reg = try lora.LoraRegistry.init(.{
        .pool_bytes = 4 * 1024 * 1024,
        .allocator = allocator,
        .base_shape = wide_m.baseModelShape(),
    });
    defer reg.deinit(allocator);
    try wide_m.attachLoraRegistry(&reg);
    defer wide_m.attachLoraRegistry(null) catch |err| {
        std.debug.panic("attachLoraRegistry(null) failed in G28 test defer: {}", .{err});
    };

    const r_l: usize = 4;
    const a0_f = try allocator.alloc(f32, r_l * h);
    defer allocator.free(a0_f);
    const b0_f = try allocator.alloc(f32, qkv_d * r_l);
    defer allocator.free(b0_f);
    const a0_g = try allocator.alloc(f32, r_l * h);
    defer allocator.free(a0_g);
    const b0_g = try allocator.alloc(f32, qkv_d * r_l);
    defer allocator.free(b0_g);
    const a1_g = try allocator.alloc(f32, r_l * h);
    defer allocator.free(a1_g);
    const b1_g = try allocator.alloc(f32, n_heads * r_l);
    defer allocator.free(b1_g);
    const m1_g = try allocator.alloc(f32, n_heads);
    defer allocator.free(m1_g);
    fillDeterministicF32Slice(a0_f, 41001, 0.20);
    fillDeterministicF32Slice(b0_f, 41002, 0.20);
    fillDeterministicF32Slice(a0_g, 41003, 0.20);
    fillDeterministicF32Slice(b0_g, 41004, 0.20);
    fillDeterministicF32Slice(a1_g, 41005, 0.25);
    fillDeterministicF32Slice(b1_g, 41006, 0.25);
    @memset(m1_g, 1.15);

    const g28_lora_specs = [_]lora.SyntheticLoraSpec{
        .{ .layer = 0, .target = .f_proj, .n = @intCast(qkv_d), .k = @intCast(h), .rank = @intCast(r_l), .layout = .row_major, .dtype = .f16, .a_f32 = a0_f, .b_f32 = b0_f, .custom_suffix = "linear_attn.f_proj" },
        .{ .layer = 0, .target = .gate_attn, .n = @intCast(qkv_d), .k = @intCast(h), .rank = @intCast(r_l), .layout = .row_major, .dtype = .f16, .a_f32 = a0_g, .b_f32 = b0_g, .custom_suffix = "linear_attn.g_proj" },
        .{ .layer = 1, .target = .gate_attn, .n = @intCast(n_heads), .k = @intCast(h), .rank = @intCast(r_l), .layout = .row_major, .dtype = .f16, .a_f32 = a1_g, .b_f32 = b1_g, .dora_mag_f32 = m1_g, .custom_suffix = "self_attn.g_proj" },
    };
    const g28_amlora = try lora.buildSyntheticAmloraBytes(allocator, "ling31-w30", @intCast(r_l), 16.0, &g28_lora_specs);
    defer allocator.free(g28_amlora);
    _ = try reg.loadAdapterFromBytes(allocator, "ling31-w30", g28_amlora);
    try wide_m.calibrateLoraDora(allocator);

    wide_m.resetKvCache();
    _ = try wide_m.prefillChunk(&prompt, 0, true);
    var base_bits: [64]u16 = undefined;
    for (wide_m.readLogitsF16()[0..vocab], 0..) |v, vi| base_bits[vi] = @bitCast(v);

    try wide_m.setActiveLoraAdapter("ling31-w30");
    wide_m.resetKvCache();
    _ = try wide_m.prefillChunk(&prompt, 0, true);
    var lora_delta: f32 = 0.0;
    for (wide_m.readLogitsF16()[0..vocab], 0..) |v, vi| {
        const bv: f32 = @floatCast(@as(f16, @bitCast(base_bits[vi])));
        const lv: f32 = @floatCast(v);
        try std.testing.expect(std.math.isFinite(lv));
        lora_delta = @max(lora_delta, @abs(lv - bv));
    }
    try std.testing.expect(lora_delta > 1e-3);

    // Clearing active adapter restores base logits bit-exactly!
    try wide_m.setActiveLoraAdapter(null);
    wide_m.resetKvCache();
    _ = try wide_m.prefillChunk(&prompt, 0, true);
    for (wide_m.readLogitsF16()[0..vocab], 0..) |v, vi| {
        try std.testing.expectEqual(base_bits[vi], @as(u16, @bitCast(v)));
    }
}

test "M9.3 C27: GraphModel dynamic two-tier cold cache + cold_expert_min_weight lossless 0.0 vs opt-in tail skipping" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "c27_graph_tier");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // Build identical-weight bundles: 100% hot reference vs 12/16 cold experts per layer!
    var b_hot = try buildSynthQwen4TestBundle(allocator, 16, 4, 0, 1, 0, null);
    defer {
        b_hot.cfg.deinit(allocator);
        allocator.free(b_hot.amf_bytes);
    }
    var b_cold = try buildSynthQwen4TestBundle(allocator, 16, 4, 12, 1, 0, tmp_dir);
    defer {
        b_cold.cfg.deinit(allocator);
        allocator.free(b_cold.amf_bytes);
        if (b_cold.amf_file_path) |p| {
            removeTestFile(p);
            allocator.free(p);
        }
    }

    var m_hot = try GraphModel.loadFromBytes(allocator, b_hot.amf_bytes, b_hot.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer m_hot.deinit(allocator);

    var m_lossless = try GraphModel.loadFromFile(allocator, b_cold.amf_file_path.?, b_cold.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .cold_slot_count = 16,
        .cold_expert_min_weight = 0.0,
    });
    defer m_lossless.deinit(allocator);

    var m_skip = try GraphModel.loadFromFile(allocator, b_cold.amf_file_path.?, b_cold.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .cold_slot_count = 16,
        .cold_expert_min_weight = 0.28,
    });
    defer m_skip.deinit(allocator);

    try std.testing.expectEqual(@as(f32, 0.0), m_lossless.coldExpertMinWeight());
    try std.testing.expectApproxEqAbs(@as(f32, 0.28), m_skip.coldExpertMinWeight(), 1e-6);
    try std.testing.expect(m_lossless.cold_rt.?.expert_cache.workingSetCap() > 0);

    const prompt = [_]u32{ 2, 9, 17, 25, 33, 41 };
    const t_hot = try m_hot.prefillChunk(&prompt, 0, true);
    const t_loss = try m_lossless.prefillChunk(&prompt, 0, true);
    _ = try m_skip.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(t_hot, t_loss);

    const h_dec = try m_hot.stepDecode(t_hot, @intCast(prompt.len));
    const l_dec = try m_lossless.stepDecode(t_loss, @intCast(prompt.len));
    _ = try m_skip.stepDecode(t_hot, @intCast(prompt.len));
    try std.testing.expectEqual(h_dec, l_dec);

    // 1. Default `cold_expert_min_weight = 0.0` is 100% bit-exact vs all-hot with 0 skipped!
    const lh = m_hot.readLogitsF16();
    const ll = m_lossless.readLogitsF16();
    for (0..b_hot.cfg.vocab_size) |vi| {
        try std.testing.expectEqual(@as(u16, @bitCast(lh[vi])), @as(u16, @bitCast(ll[vi])));
    }
    const loss_tel = m_lossless.cold_rt.?.expert_cache.telemetry();
    const skip_tel = m_skip.cold_rt.?.expert_cache.telemetry();
    try std.testing.expectEqual(@as(u64, 0), loss_tel.cold_skipped_min_weight);

    // 2. Opt-in `cold_expert_min_weight = 0.28` skips uncached low-weight cold tail misses and reduces NVMe sync misses!
    try std.testing.expect(skip_tel.cold_skipped_min_weight > 0);
    try std.testing.expect(skip_tel.sync_misses < loss_tel.sync_misses);

    // 3. Setting `cold_expert_min_weight` back to `0.0` at runtime immediately restores lossless execution (0 new skips)!
    const skipped_before = skip_tel.cold_skipped_min_weight;
    m_skip.setColdExpertMinWeight(0.0);
    _ = try m_skip.stepDecode(l_dec, @intCast(prompt.len + 1));
    try std.testing.expectEqual(skipped_before, m_skip.cold_rt.?.expert_cache.telemetry().cold_skipped_min_weight);
}

test "M9.4 Qwen3.8 real-HF synth bundle (4-stream HC + PLE shards + QSA real indexer + sigmoid gate + wide/decode/tree parity)" {
    const allocator = std.testing.allocator;
    const models_dir = m94ResolveModelsDir() orelse return error.SkipZigTest;
    const bundle_dir = try std.fs.path.join(allocator, &.{ models_dir, "qwen4-real-hf-synth" });
    defer allocator.free(bundle_dir);
    const model_path = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "model.amf" });
    defer allocator.free(model_path);

    var cfg = (try m94LoadBundleConfig(allocator, bundle_dir, model_path)) orelse return;
    defer cfg.deinit(allocator);

    const shard0 = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "ple-shard-00-of-02.amf" });
    defer allocator.free(shard0);
    const shard1 = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "ple-shard-01-of-02.amf" });
    defer allocator.free(shard1);
    const ple_paths = [_][:0]const u8{ shard0, shard1 };

    var m_wide = try GraphModel.loadFromFile(allocator, model_path, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
    });
    defer m_wide.deinit(allocator);

    var m_serial = try GraphModel.loadFromFile(allocator, model_path, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .tree64,
        .ple_paths = &ple_paths,
    });
    defer m_serial.deinit(allocator);

    // 1. Verify real-HF Qwen3.8 operator wiring.
    try std.testing.expect(m_wide.has_qwen4_hc);
    try std.testing.expect(m_wide.has_qwen4_ple);
    try std.testing.expect(m_wide.has_qsa_real_idx);
    try std.testing.expect(m_wide.qwen4_hc_mixer != null);
    try std.testing.expect(m_wide.config.rmsnorm_unit_offset);
    try std.testing.expect(m_wide.config.gdn_output_gate_sigmoid);
    try std.testing.expect(m_wide.layers[3].attn.qsa.q_gate_proj != null);
    try std.testing.expect(m_wide.layers[0].shared_gate_weight != null);

    // 2. Compare chunked prefill vs serial token-by-token prefill (6 tokens > compress_ratio=4 and PLE d=3).
    const prompt = [_]u32{ 3, 7, 11, 19, 23, 31 };
    const vocab = cfg.vocab_size;
    const t_wide = try m_wide.prefillChunk(&prompt, 0, true);
    var t_ser: u32 = 0;
    for (prompt, 0..) |tok, pi| {
        if (pi + 1 < prompt.len) {
            try m_serial.prefillToken(tok, @intCast(pi));
        } else {
            t_ser = try m_serial.stepDecode(tok, @intCast(pi));
        }
    }
    const lw = m_wide.readLastLogitsF16()[0..vocab];
    const ls = m_serial.readLastLogitsF16()[0..vocab];
    try m94ExpectAllFiniteF16(lw);
    try m94ExpectAllFiniteF16(ls);
    try std.testing.expectEqual(t_ser, t_wide);
    try std.testing.expect(m94CosineSimF16(lw, ls) >= 0.999);

    // Verify 4-stream hidden tap exposed for 1L qwen4_exp_mtp.
    const hs4 = m_wide.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 4) * cfg.hidden_size, hs4.len);
    var hs4_norm: f32 = 0.0;
    for (hs4) |v| {
        try std.testing.expect(std.math.isFinite(v));
        hs4_norm += v * v;
    }
    try std.testing.expect(hs4_norm > 0.0);

    // 3. Multi-step serial decode vs speculative `verifyTree` + `commitTreeKv` (including branching tree!).
    const base_pos: u32 = @intCast(prompt.len);
    const tree_toks = [_]u32{ t_ser, (t_ser + 3) % vocab, (t_ser + 7) % vocab, (t_ser + 11) % vocab };
    const tree_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2, base_pos + 1 };
    const tree_masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1001 }; // branch A: 0->1->2, branch B: 0->3
    const vr = try m_wide.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);

    // Run serial decode on branch A (0 -> 1 -> 2) and check node-by-node parity.
    for (0..3) |step_i| {
        const tok_ser_i = try m_serial.stepDecode(tree_toks[step_i], base_pos + @as(u32, @intCast(step_i)));
        const node_logits = vr.logits_f16[step_i * vocab ..][0..vocab];
        try m94ExpectAllFiniteF16(node_logits);
        try std.testing.expectEqual(tok_ser_i, m94ArgmaxF16(node_logits));
        try std.testing.expect(m94CosineSimF16(node_logits, m_serial.readLogitsF16()[0..vocab]) >= 0.999);
    }

    // Commit branch A `[0, 1, 2]` and verify the NEXT decode step stays bit-consistent with serial!
    try m_wide.commitTreeKv(base_pos, &.{ 0, 1, 2 });
    const next_in = (t_ser + 13) % vocab;
    const next_wide = try m_wide.stepDecode(next_in, base_pos + 3);
    const next_ser = try m_serial.stepDecode(next_in, base_pos + 3);
    try std.testing.expectEqual(next_ser, next_wide);
    try std.testing.expect(m94CosineSimF16(m_wide.readLogitsF16()[0..vocab], m_serial.readLogitsF16()[0..vocab]) >= 0.999);

    // 4. Verify `R = 2` looped execution performs zero `r >= 1` PLE NVMe re-reads.
    var m_r2 = try GraphModel.loadFromFile(allocator, model_path, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .max_loops_override = 2,
    });
    defer m_r2.deinit(allocator);
    const r2_p = try m_r2.prefillChunk(&prompt, 0, true);
    const r2_tok = try m_r2.stepDecode(r2_p, @intCast(prompt.len));
    try std.testing.expect(r2_tok < vocab);
    try m94ExpectAllFiniteF16(m_r2.readLogitsF16()[0..vocab]);
    try std.testing.expectEqual(@as(u64, 0), m_r2.loop_stats.ple_r_ge1_nvme_reads);
    try std.testing.expect(m_r2.loop_stats.ple_r_ge1_reuses > 0);
}

test "M9.4 Qwen3.8 real-HF qwen4-tiny-random-bf16 (no input/post/final layernorm, hc_mixer direct to lm_head)" {
    const allocator = std.testing.allocator;
    const models_dir = m94ResolveModelsDir() orelse return error.SkipZigTest;
    const bundle_dir = try std.fs.path.join(allocator, &.{ models_dir, "qwen4-tiny-random-bf16" });
    defer allocator.free(bundle_dir);
    const model_path = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "model.amf" });
    defer allocator.free(model_path);

    var cfg = (try m94LoadBundleConfig(allocator, bundle_dir, model_path)) orelse return;
    defer cfg.deinit(allocator);

    const shard0 = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "ple-shard-00-of-02.amf" });
    defer allocator.free(shard0);
    const shard1 = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "ple-shard-01-of-02.amf" });
    defer allocator.free(shard1);
    const ple_paths = [_][:0]const u8{ shard0, shard1 };

    var m_wide = try GraphModel.loadFromFile(allocator, model_path, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
    });
    defer m_wide.deinit(allocator);

    var m_ser = try GraphModel.loadFromFile(allocator, model_path, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .tree64,
        .ple_paths = &ple_paths,
    });
    defer m_ser.deinit(allocator);

    // Real HF checkpoint omits top-level `norm.weight` and per-layer `input/post_attention_layernorm`.
    try std.testing.expect(!m_wide.has_final_norm);
    try std.testing.expect(m_wide.has_qwen4_hc);
    try std.testing.expect(m_wide.qwen4_hc_mixer != null);
    try std.testing.expect(m_wide.has_qwen4_ple);
    try std.testing.expect(m_wide.has_qsa_real_idx);

    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21 };
    const t_wide = try m_wide.prefillChunk(&prompt, 0, true);
    var t_ser: u32 = 0;
    for (prompt, 0..) |tok, pi| {
        if (pi + 1 < prompt.len) {
            try m_ser.prefillToken(tok, @intCast(pi));
        } else {
            t_ser = try m_ser.stepDecode(tok, @intCast(pi));
        }
    }
    const vocab = cfg.vocab_size;
    try m94ExpectAllFiniteF16(m_wide.readLogitsF16()[0..vocab]);
    try m94ExpectAllFiniteF16(m_ser.readLogitsF16()[0..vocab]);
    try std.testing.expectEqual(t_ser, t_wide);
    try std.testing.expect(m94CosineSimF16(m_wide.readLogitsF16()[0..vocab], m_ser.readLogitsF16()[0..vocab]) >= 0.999);
    try std.testing.expect(m_wide.lastFourStreamHiddenF32() != null);

    // Speculative verifyTree + commitTreeKv vs serial stepDecode.
    const base_pos: u32 = @intCast(prompt.len);
    const draft_toks = [_]u32{ t_ser, (t_ser + 2) % vocab, (t_ser + 5) % vocab };
    const draft_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2 };
    const draft_masks = [_]u64{ 0b001, 0b011, 0b111 };
    const vr = try m_wide.verifyTree(&draft_toks, &draft_pos, &draft_masks, base_pos);
    for (0..3) |si| {
        const ser_tok = try m_ser.stepDecode(draft_toks[si], base_pos + @as(u32, @intCast(si)));
        const nlog = vr.logits_f16[si * vocab ..][0..vocab];
        try m94ExpectAllFiniteF16(nlog);
        try std.testing.expectEqual(ser_tok, m94ArgmaxF16(nlog));
        try std.testing.expect(m94CosineSimF16(nlog, m_ser.readLogitsF16()[0..vocab]) >= 0.999);
    }
    try m_wide.commitTreeKv(base_pos, &.{ 0, 1, 2 });
    const f_w = try m_wide.stepDecode((t_ser + 9) % vocab, base_pos + 3);
    const f_s = try m_ser.stepDecode((t_ser + 9) % vocab, base_pos + 3);
    try std.testing.expectEqual(f_s, f_w);
    try std.testing.expect(m94CosineSimF16(m_wide.readLogitsF16()[0..vocab], m_ser.readLogitsF16()[0..vocab]) >= 0.999);
}

test "M9.4 DeepSeek-V4.1 real-HF synth bundle (ds_v41_mla + compressor + indexer + sqrtsoftplus + MXFP8/MXFP4 + Engram + CED cold encoder)" {
    const allocator = std.testing.allocator;
    const models_dir = m94ResolveModelsDir() orelse return error.SkipZigTest;
    const bundle_dir = try std.fs.path.join(allocator, &.{ models_dir, "deepseek41-real-hf-synth" });
    defer allocator.free(bundle_dir);
    const model_path = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "model.amf" });
    defer allocator.free(model_path);

    var cfg = (try m94LoadBundleConfig(allocator, bundle_dir, model_path)) orelse return;
    defer cfg.deinit(allocator);

    const shard0 = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "engram-shard-00-of-02.amf" });
    defer allocator.free(shard0);
    const shard1 = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "engram-shard-01-of-02.amf" });
    defer allocator.free(shard1);
    const engram_paths = [_][:0]const u8{ shard0, shard1 };

    var m_tree = try GraphModel.loadFromFile(allocator, model_path, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .ple_paths = &engram_paths,
        .cold_slot_count = 16,
    });
    defer m_tree.deinit(allocator);

    var m_ser = try GraphModel.loadFromFile(allocator, model_path, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .ple_paths = &engram_paths,
        .cold_slot_count = 16,
    });
    defer m_ser.deinit(allocator);

    // 1. Verify real-HF DeepSeek-V4.1 config & operator binding.
    try std.testing.expect(m_tree.is_ds_v41_attn);
    try std.testing.expect(m_tree.has_ds_engram);
    try std.testing.expect(m_tree.ced_bridge == null);
    try std.testing.expect(m_tree.config.moe_scoring_sqrtsoftplus);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), m_tree.config.swiglu_limit, 1e-6);
    try std.testing.expect(m_tree.cold_rt != null);
    try std.testing.expectEqual([3]u32{ 0, 2, 3 }, m_tree.aux_layer_ids);

    // 2. Prefill runs encoder layers (cold experts) + decoder layers; encoder summary populated!
    const prompt = [_]u32{ 2, 6, 10, 14, 18, 22 };
    const t0_tree = try m_tree.prefillChunk(&prompt, 0, true);
    const t0_ser = try m_ser.prefillChunk(&prompt, 0, true);
    const vocab = cfg.vocab_size;
    try m94ExpectAllFiniteF16(m_tree.readLogitsF16()[0..vocab]);
    try std.testing.expectEqual(t0_ser, t0_tree);
    try std.testing.expect(m_tree.m7Stats().encoder_layer_dispatches_prefill > 0);
    const enc_sum = m_tree.encoderSummaryF32() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, cfg.hidden_size), enc_sum.len);
    for (enc_sum) |v| try std.testing.expect(std.math.isFinite(v));

    // 3. Multi-step decode vs verifyTree + commitTreeKv: 0 encoder dispatches during decode!
    const base_pos: u32 = @intCast(prompt.len);
    const draft_toks = [_]u32{ t0_ser, (t0_ser + 3) % vocab, (t0_ser + 5) % vocab };
    const draft_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2 };
    const draft_masks = [_]u64{ 0b001, 0b011, 0b111 };
    const vr = try m_tree.verifyTree(&draft_toks, &draft_pos, &draft_masks, base_pos);
    for (0..3) |si| {
        const ser_tok = try m_ser.stepDecode(draft_toks[si], base_pos + @as(u32, @intCast(si)));
        const nlog = vr.logits_f16[si * vocab ..][0..vocab];
        try m94ExpectAllFiniteF16(nlog);
        try std.testing.expectEqual(ser_tok, m94ArgmaxF16(nlog));
        try std.testing.expect(m94CosineSimF16(nlog, m_ser.readLogitsF16()[0..vocab]) >= 0.999);
    }
    try m_tree.commitTreeKv(base_pos, &.{ 0, 1, 2 });
    const next_t = try m_tree.stepDecode((t0_ser + 7) % vocab, base_pos + 3);
    const next_s = try m_ser.stepDecode((t0_ser + 7) % vocab, base_pos + 3);
    try std.testing.expectEqual(next_s, next_t);
    try std.testing.expect(m94CosineSimF16(m_tree.readLogitsF16()[0..vocab], m_ser.readLogitsF16()[0..vocab]) >= 0.999);

    // Hard CED invariant: ZERO encoder layer dispatches during decode / tree verify!
    try std.testing.expectEqual(@as(u64, 0), m_tree.m7Stats().encoder_layer_dispatches_decode);
    try std.testing.expectEqual(@as(u64, 0), m_ser.m7Stats().encoder_layer_dispatches_decode);
    try std.testing.expect(m_ser.m7Stats().decoder_layer_dispatches_decode > 0);
}

test "M9.4 DeepSeek-V4.1 in-memory real-HF layout (24x4H mHC Sinkhorn-20 handoff + grouped wo_a/wo_b + inv-RoPE + compressor + candidate indexer + 5H Engram)" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m94_ds_real_layout");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    const h: u32 = 64;
    const vocab: u32 = 48;
    const n_enc: u32 = 2;
    const n_dec: u32 = 2;
    const n_layers: u32 = n_enc + n_dec;
    const n_heads: u32 = 4;
    const head_dim: u32 = 64;
    const q_rank: u32 = 32;
    const o_groups: u32 = 2;
    const o_lora: u32 = 16;
    const n_exp: u32 = 4;
    const moe_inter: u32 = 64;
    const sh_inter: u32 = 64;
    const idx_heads: u32 = 2;
    const idx_dim: u32 = 32;
    const eng_dim: u32 = 64;
    const eng_rows: u32 = 64;

    const cfg_json =
        \\{
        \\  "model_type": "deepseek_v41",
        \\  "text_config": {
        \\    "model_type": "deepseek_v41_text",
        \\    "dim": 64,
        \\    "vocab_size": 48,
        \\    "n_layers": 4,
        \\    "num_encoder_layers": 2,
        \\    "num_decoder_layers": 2,
        \\    "n_heads": 4,
        \\    "head_dim": 64,
        \\    "q_lora_rank": 32,
        \\    "rope_head_dim": 16,
        \\    "o_groups": 2,
        \\    "o_lora_rank": 16,
        \\    "window_size": 16,
        \\    "compress_ratios": [0, 2, 0, 2],
        \\    "compress_rope_theta": 160000.0,
        \\    "candidate_source_layer_id": 1,
        \\    "candidate_block_size": 2,
        \\    "candidate_topk_blocks": 2,
        \\    "index_topk": 4,
        \\    "index_n_heads": 2,
        \\    "index_head_dim": 32,
        \\    "n_routed_experts": 4,
        \\    "n_activated_experts": 2,
        \\    "moe_inter_dim": 64,
        \\    "shared_expert_intermediate_size": 64,
        \\    "score_func": "sqrtsoftplus",
        \\    "route_scale": 1.5,
        \\    "swiglu_limit": 10.0,
        \\    "norm_eps": 1e-6,
        \\    "rope_theta": 10000.0,
        \\    "mhc_num_streams": 4,
        \\    "engram_layer_ids": [1, 3],
        \\    "engram_max_ngram_size": 3,
        \\    "engram_n_heads": 1,
        \\    "engram_vocab_size": 64,
        \\    "engram_pad_id": 0,
        \\    "dspark_target_layer_ids": [0, 2, 3]
        \\  }
        \\}
    ;
    var cfg = try GraphConfig.fromJson(allocator, cfg_json);
    defer cfg.deinit(allocator);

    // Build temp Engram shard file (layers 1 & 3, BF16 [64, 32] -> 2 orders * 1 head * 32 = 64 = eng_dim).
    var s_blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
    var s_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (s_blobs.items) |b| allocator.free(b.bytes);
        s_blobs.deinit(allocator);
        for (s_names.items) |n| allocator.free(n);
        s_names.deinit(allocator);
    }
    const eng_layers = [_]u16{ 1, 3 };
    var snbuf: [96]u8 = undefined;
    for (eng_layers, 0..) |el, ei| {
        const nm = try allocator.dupe(u8, std.fmt.bufPrint(&snbuf, "engram.layers.{d}.shard.0.weight", .{el}) catch unreachable);
        try s_names.append(allocator, nm);
        try s_blobs.append(allocator, .{
            .name = nm,
            .kind = .sparse_table,
            .dtype = .bf16,
            .layer = el,
            .expert = amf.NO_EXPERT,
            .shape = .{ eng_rows, eng_dim / 2, 0, 0 },
            .ndim = 2,
            .bytes = try fillDeterministicBf16(allocator, 9100 + @as(u64, ei) * 77, @as(usize, eng_rows) * (eng_dim / 2), 0.15),
        });
    }
    const shard_bytes = try buildTestAmf(allocator, "m94-ds-engram", s_blobs.items);
    defer allocator.free(shard_bytes);
    const shard_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "engram-shard-00-of-01.amf" });
    defer allocator.free(shard_path);
    {
        const sfd = std.c.open(shard_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (sfd < 0) return error.IoWriteFailed;
        defer _ = std.c.close(sfd);
        var off: usize = 0;
        while (off < shard_bytes.len) {
            const nw = std.c.write(sfd, shard_bytes.ptr + off, shard_bytes.len - off);
            if (nw <= 0) return error.IoWriteFailed;
            off += @intCast(nw);
        }
    }
    defer removeTestFile(shard_path);

    // Build main real-HF-shaped DeepSeek-V4.1 model in memory.
    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (blobs.items) |b| allocator.free(b.bytes);
        blobs.deinit(allocator);
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    const addT = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            ns: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            dt: amf.DType,
            layer: u16,
            expert_id: u16,
            shape: [4]u32,
            ndim: u8,
            bytes: []u8,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try ns.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = bytes,
            });
        }
    }.call;

    const inv_h: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(h)));
    const inv_q: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(q_rank)));
    const inv_hd: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const inv_grp: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt((n_heads / o_groups) * head_dim)));
    const inv_mid: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(o_groups * o_lora)));

    try addT(allocator, &blobs, &names, "embed.weight", .embedding, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, 8001, @as(usize, vocab) * h, 0.2));
    try addT(allocator, &blobs, &names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 8002, h, 1.0));
    try addT(allocator, &blobs, &names, "head.weight", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 8003, @as(usize, vocab) * h, inv_h));

    var nbuf: [128]u8 = undefined;
    for (0..n_layers) |l| {
        const l16: u16 = @intCast(l);
        const sb: u64 = 8100 + @as(u64, l) * 500;
        const is_comp = (l == 1 or l == 3);

        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn_norm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sb + 1, h, 1.0));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_norm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sb + 2, h, 1.0));

        // Real-HF 24 x 4H mHC Sinkhorn-20 handoff tensors!
        for ([_][]const u8{ "attn", "ffn" }, 0..) |sub, si| {
            const sub_s = sb + 10 + @as(u64, si) * 10;
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.hc_{s}_fn", .{ l, sub }) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ 24, 4 * h, 0, 0 }, 2, try fillDeterministicF16(allocator, sub_s + 1, 24 * 4 * h, 0.05));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.hc_{s}_base", .{ l, sub }) catch unreachable, .dense, .f32, l16, amf.NO_EXPERT, .{ 24, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sub_s + 2, 24, -0.1, 0.1));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.hc_{s}_scale", .{ l, sub }) catch unreachable, .dense, .f32, l16, amf.NO_EXPERT, .{ 3, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sub_s + 3, 3, 0.05, 0.15));
        }

        // Real-HF DeepSeek-V4.1 attention: wq_a, q_norm, wq_b, wkv, kv_norm, grouped wo_a [32, 128], wo_b [64, 32], attn_sink [4].
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wq_a.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ q_rank, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 40, @as(usize, q_rank) * h, inv_h));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.q_norm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ q_rank, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sb + 41, q_rank, 1.0));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wq_b.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ n_heads * head_dim, q_rank, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 42, @as(usize, n_heads) * head_dim * q_rank, inv_q));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wkv.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ head_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 43, @as(usize, head_dim) * h, inv_h));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.kv_norm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sb + 44, head_dim, 1.0));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wo_a.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ o_groups * o_lora, (n_heads / o_groups) * head_dim, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 45, @as(usize, o_groups) * o_lora * (n_heads / o_groups) * head_dim, inv_grp));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wo_b.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ h, o_groups * o_lora, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 46, @as(usize, h) * o_groups * o_lora, inv_mid));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.attn_sink", .{l}) catch unreachable, .dense, .f32, l16, amf.NO_EXPERT, .{ n_heads, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sb + 47, n_heads, -0.5, 0.5));

        if (is_comp) {
            // Real-HF compressor (`wkv.k == H`, element-wise `wgate [head_dim, H]`) + indexer + `5*H` Engram!
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.compressor.wkv.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ head_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 60, @as(usize, head_dim) * h, inv_h));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.compressor.wgate.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ head_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 61, @as(usize, head_dim) * h, inv_h));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.compressor.norm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sb + 62, head_dim, 1.0));

            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.indexer.wk.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ idx_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 70, @as(usize, idx_dim) * h, inv_h));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.indexer.wq_b.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ idx_heads * idx_dim, q_rank, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 71, @as(usize, idx_heads) * idx_dim * q_rank, inv_q));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.indexer.k_norm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ idx_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sb + 72, idx_dim, 1.0));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.attn.indexer.weights_proj.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ idx_heads, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 73, @as(usize, idx_heads) * h, inv_h));

            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.engram.wkv.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ 5 * h, eng_dim, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 80, @as(usize, 5 * h) * eng_dim, inv_hd));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.engram.q_weight", .{l}) catch unreachable, .norm, .f32, l16, amf.NO_EXPERT, .{ 4, h, 0, 0 }, 2, try fillDeterministicF32(allocator, sb + 81, 4 * h, 0.8, 1.2));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.engram.k_weight", .{l}) catch unreachable, .norm, .f32, l16, amf.NO_EXPERT, .{ 4, h, 0, 0 }, 2, try fillDeterministicF32(allocator, sb + 82, 4 * h, 0.8, 1.2));
        }

        // MoE FFN with `sqrtsoftplus` gate + `bias` + `bias_vl` + `shared_experts` + routed `experts.{E}.{w1,w2,w3}`.
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.gate.weight", .{l}) catch unreachable, .router, .f32, l16, amf.NO_EXPERT, .{ n_exp, h, 0, 0 }, 2, try fillDeterministicF32(allocator, sb + 100, @as(usize, n_exp) * h, -0.2, 0.2));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.gate.bias", .{l}) catch unreachable, .router, .f32, l16, amf.NO_EXPERT, .{ n_exp, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sb + 101, n_exp, -0.1, 0.1));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.gate.bias_vl", .{l}) catch unreachable, .router, .f32, l16, amf.NO_EXPERT, .{ n_exp, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sb + 102, n_exp, -0.1, 0.1));

        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.shared_experts.w1.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ sh_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 110, @as(usize, sh_inter) * h, inv_h));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.shared_experts.w3.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ sh_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 111, @as(usize, sh_inter) * h, inv_h));
        try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.shared_experts.w2.weight", .{l}) catch unreachable, .dense, .f16, l16, amf.NO_EXPERT, .{ h, sh_inter, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 112, @as(usize, h) * sh_inter, inv_h));

        for (0..n_exp) |e| {
            const e16: u16 = @intCast(e);
            const es: u64 = sb + 200 + @as(u64, e) * 16;
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.experts.{d}.w1.weight", .{ l, e }) catch unreachable, .hot_expert, .f16, l16, e16, .{ moe_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 1, @as(usize, moe_inter) * h, inv_h));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.experts.{d}.w3.weight", .{ l, e }) catch unreachable, .hot_expert, .f16, l16, e16, .{ moe_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 2, @as(usize, moe_inter) * h, inv_h));
            try addT(allocator, &blobs, &names, std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.experts.{d}.w2.weight", .{ l, e }) catch unreachable, .hot_expert, .f16, l16, e16, .{ h, moe_inter, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 3, @as(usize, h) * moe_inter, inv_h));
        }
    }

    const amf_bytes = try buildTestAmf(allocator, "m94-ds-v41-real-hf", blobs.items);
    defer allocator.free(amf_bytes);
    const eng_paths = [_][:0]const u8{shard_path};

    var m_a = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .ple_paths = &eng_paths,
    });
    defer m_a.deinit(allocator);

    var m_b = try GraphModel.loadFromBytes(allocator, amf_bytes, cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .ple_paths = &eng_paths,
    });
    defer m_b.deinit(allocator);

    // Verify exact real-HF layout flags were activated!
    try std.testing.expect(m_a.is_ds_v41_attn);
    try std.testing.expect(m_a.uses_ds_mhc_handoff);
    try std.testing.expect(m_a.has_ds_engram);
    try std.testing.expectEqual(@as(usize, o_groups), m_a.layers[0].attn.ds_v41_mla.wo_a_groups.len);
    try std.testing.expect(m_a.layers[0].attn.ds_v41_mla.apply_inv_rope);
    try std.testing.expect(!m_a.layers[1].attn.ds_v41_mla.compressor.?.input_is_kv);
    try std.testing.expectEqual(@as(u32, 5 * h), m_a.layers[1].ds_engram.?.wkv.n);

    const prompt = [_]u32{ 1, 4, 7, 10, 13, 16 };
    const t_a = try m_a.prefillChunk(&prompt, 0, true);
    const t_b = try m_b.prefillChunk(&prompt, 0, true);
    try m94ExpectAllFiniteF16(m_a.readLogitsF16()[0..vocab]);
    try std.testing.expectEqual(t_b, t_a);

    // Verify speculative tree + compressor replay on commitTreeKv matches serial decode across ratio=2 boundaries!
    const base_pos: u32 = @intCast(prompt.len);
    const draft_toks = [_]u32{ t_a, (t_a + 3) % vocab, (t_a + 9) % vocab };
    const draft_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2 };
    const draft_masks = [_]u64{ 0b001, 0b011, 0b111 };
    const vr = try m_a.verifyTree(&draft_toks, &draft_pos, &draft_masks, base_pos);
    for (0..3) |si| {
        const ser_tok = try m_b.stepDecode(draft_toks[si], base_pos + @as(u32, @intCast(si)));
        const nlog = vr.logits_f16[si * vocab ..][0..vocab];
        try m94ExpectAllFiniteF16(nlog);
        try std.testing.expectEqual(ser_tok, m94ArgmaxF16(nlog));
        try std.testing.expect(m94CosineSimF16(nlog, m_b.readLogitsF16()[0..vocab]) >= 0.999);
    }
    try m_a.commitTreeKv(base_pos, &.{ 0, 1, 2 });
    const next_a = try m_a.stepDecode((t_a + 11) % vocab, base_pos + 3);
    const next_b = try m_b.stepDecode((t_a + 11) % vocab, base_pos + 3);
    try std.testing.expectEqual(next_b, next_a);
    try std.testing.expect(m94CosineSimF16(m_a.readLogitsF16()[0..vocab], m_b.readLogitsF16()[0..vocab]) >= 0.999);
    try std.testing.expectEqual(@as(u64, 0), m_a.m7Stats().encoder_layer_dispatches_decode);
    try std.testing.expectEqual(@as(u64, 0), m_b.m7Stats().encoder_layer_dispatches_decode);

    // H4: `GraphBatchRuntime.init` must reject `.ds_v41_mla` / non-MLA-CSA2 `.causal_enc_dec` models upfront.
    try std.testing.expectError(
        error.UnsupportedArchitecture,
        GraphBatchRuntime.init(allocator, &m_a, .{ .max_slots = 2 }),
    );
}

test "L6 F12.3 F14 F22 GraphConfig rejects bits 256 and NaN params, GraphModel rejects OOB commitTreeKv nid and mismatched LoRA dims" {
    const allocator = std.testing.allocator;

    // L6: JSON quantization `bits: 256` and `group_size: 70000` must return `error.InvalidConfig` instead of `@intCast` panic.
    const bad_bits_json =
        \\{
        \\  "model_type": "qwen3",
        \\  "vocab_size": 64,
        \\  "hidden_size": 64,
        \\  "num_hidden_layers": 1,
        \\  "num_attention_heads": 2,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 32,
        \\  "intermediate_size": 64,
        \\  "quantization": { "bits": 256, "group_size": 64 }
        \\}
    ;
    try std.testing.expectError(error.InvalidConfig, GraphConfig.fromJson(allocator, bad_bits_json));

    const bad_gs_json =
        \\{
        \\  "model_type": "qwen3",
        \\  "vocab_size": 64,
        \\  "hidden_size": 64,
        \\  "num_hidden_layers": 1,
        \\  "num_attention_heads": 2,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 32,
        \\  "intermediate_size": 64,
        \\  "quantization": { "bits": 4, "group_size": 70000 }
        \\}
    ;
    try std.testing.expectError(error.InvalidConfig, GraphConfig.fromJson(allocator, bad_gs_json));

    // M1: Strict fail-closed `rope_type`/`type` validation in `GraphConfig.fromJson`.
    {
        const g_prefix =
            \\{"model_type":"qwen3","vocab_size":64,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"intermediate_size":64,
        ;

        // Supported: `default`, `mrope`, `yarn`, and `null`.
        var g_def = try GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":8000000.0}}");
        defer g_def.deinit(allocator);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), g_def.yarn.factor, 1e-6);

        var g_yarn = try GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"rope_type\":\"yarn\",\"type\":\"yarn\",\"factor\":4.0,\"mscale\":1.2,\"beta_fast\":32.0,\"beta_slow\":1.0,\"original_max_position_embeddings\":32768}}");
        defer g_yarn.deinit(allocator);
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), g_yarn.yarn.factor, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 1.2), g_yarn.yarn.mscale.?, 1e-6);
        try std.testing.expectEqual(@as(u32, 32768), g_yarn.yarn.original_max_pos);

        var g_null = try GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":null}");
        defer g_null.deinit(allocator);

        // Unsupported scaling types must fail closed instead of silently becoming YaRN.
        try std.testing.expectError(error.UnsupportedRopeScaling, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":4.0}}"));
        try std.testing.expectError(error.UnsupportedRopeScaling, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"type\":\"dynamic\",\"factor\":2.0}}"));
        try std.testing.expectError(error.UnsupportedRopeScaling, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_parameters\":{\"rope_type\":\"llama3\",\"factor\":8.0}}"));
        try std.testing.expectError(error.UnsupportedRopeScaling, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"factor\":4.0}}"));
        try std.testing.expectError(error.UnsupportedRopeScaling, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"rope_type\":\"default\",\"factor\":4.0}}"));
        try std.testing.expectError(error.UnsupportedRopeScaling, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_parameters\":{\"full_attention\":{\"rope_type\":\"linear\",\"factor\":8.0},\"sliding_attention\":{\"rope_type\":\"default\"}}}"));
        try std.testing.expectError(error.InvalidConfig, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"rope_type\":\"default\",\"type\":\"yarn\",\"factor\":4.0}}"));
        try std.testing.expectError(error.InvalidConfig, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0},\"rope_scaling\":{\"rope_type\":\"default\"}}"));
        try std.testing.expectError(error.InvalidConfig, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"rope_type\":\"default\",\"factor\":-1.0}}"));
        try std.testing.expectError(error.InvalidConfig, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"beta_fast\":0.0}}"));
        try std.testing.expectError(error.InvalidConfig, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":0}}"));
        try std.testing.expectError(error.InvalidJson, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"mscale\":\"bad\"}}"));
        try std.testing.expectError(error.InvalidJson, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":\"bad\"}}"));
        try std.testing.expectError(error.InvalidJson, GraphConfig.fromJson(allocator, g_prefix ++ "\"rope_parameters\":\"linear\"}"));

        // Nested VLM `text_config` must still validate outer root `rope_scaling`/`rope_parameters`.
        const vlm_outer_bad =
            \\{"model_type":"qwen3_5","text_config":{"vocab_size":64,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"intermediate_size":64,"layer_types":["full_attention"]},"rope_scaling":{"rope_type":"linear","factor":4.0}}
        ;
        try std.testing.expectError(error.UnsupportedRopeScaling, GraphConfig.fromJson(allocator, vlm_outer_bad));

        const vlm_outer_yarn =
            \\{"model_type":"qwen3_5","text_config":{"vocab_size":64,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"intermediate_size":64,"layer_types":["full_attention"]},"rope_parameters":{"rope_type":"yarn","factor":4.0,"rope_theta":5000000.0}}
        ;
        var g_vlm = try GraphConfig.fromJson(allocator, vlm_outer_yarn);
        defer g_vlm.deinit(allocator);
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), g_vlm.yarn.factor, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 5_000_000.0), g_vlm.rope_theta, 1.0);
    }

    // L6: `GraphConfig.validate` must reject NaN / non-positive `rms_norm_eps` and `rope_theta`.
    var bundle = try buildSynthLoopDenseTestBundle(allocator, .single_pass, 1, false, false);
    defer bundle.deinit(allocator);
    try bundle.cfg.validate();

    var bad_eps = bundle.cfg;
    bad_eps.rms_norm_eps = std.math.nan(f32);
    try std.testing.expectError(error.InvalidConfig, bad_eps.validate());
    var bad_theta = bundle.cfg;
    bad_theta.rope_theta = std.math.nan(f32);
    try std.testing.expectError(error.InvalidConfig, bad_theta.validate());
    var zero_theta = bundle.cfg;
    zero_theta.rope_theta = 0.0;
    try std.testing.expectError(error.InvalidConfig, zero_theta.validate());

    // F14 & L9: `GraphModel.commitTreeKv` rejects OOB `nid >= last_verified_nodes` and `u32` wraparound.
    var model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer model.deinit(allocator);

    _ = try model.verifyTree(&.{ 1, 2 }, &.{ 0, 1 }, &.{ 0b01, 0b11 }, 0);
    try std.testing.expectError(error.NodeOutOfRange, model.commitTreeKv(0, &.{2}));
    try std.testing.expectError(error.NodeOutOfRange, model.commitTreeKv(0, &.{99}));
    try std.testing.expectError(error.SequenceFull, model.commitTreeKv(std.math.maxInt(u32), &.{0}));
    try model.commitTreeKv(0, &.{ 0, 1 });

    // F12.3: `GraphBatchRuntime.prefillSlot` rejects OOB token IDs.
    var batch_rt = try GraphBatchRuntime.init(allocator, &model, .{
        .max_slots = 2,
        .prefix_cache_chunks = 4,
    });
    defer batch_rt.deinit(allocator);
    var rng0 = try rng_mod.RequestRng.init(77);
    const bad_toks = [_]u32{bundle.cfg.vocab_size};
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

    // F22.2: mismatched `(n, k)` LoRA dimensions must fail in `attachLoraRegistry` & `calibrateLoraDora`.
    var reg = try lora.LoraRegistry.init(.{
        .pool_bytes = 2 * 1024 * 1024,
        .allocator = allocator,
        .base_shape = model.baseModelShape(),
    });
    defer reg.deinit(allocator);
    const bad_n: u32 = bundle.cfg.qDim() + 16;
    const h: u32 = bundle.cfg.hidden_size;
    const a_f32 = try allocator.alloc(f32, 4 * @as(usize, h));
    defer allocator.free(a_f32);
    @memset(a_f32, 0.01);
    const b_f32 = try allocator.alloc(f32, @as(usize, bad_n) * 4);
    defer allocator.free(b_f32);
    @memset(b_f32, 0.01);
    const bad_spec = [_]lora.SyntheticLoraSpec{.{
        .layer = 0,
        .target = .q_proj,
        .n = bad_n,
        .k = h,
        .rank = 4,
        .a_f32 = a_f32,
        .b_f32 = b_f32,
    }};
    const bad_amlora = try lora.buildSyntheticAmloraBytes(allocator, "bad-dims", 4, 4.0, &bad_spec);
    defer allocator.free(bad_amlora);

    try model.attachLoraRegistry(&reg);
    defer model.attachLoraRegistry(null) catch |err| {
        std.debug.panic("attachLoraRegistry(null) failed in F22 test defer: {}", .{err});
    };
    _ = try reg.loadAdapterFromBytes(allocator, "bad-dims", bad_amlora);
    try std.testing.expectError(error.DimensionMismatch, model.calibrateLoraDora(allocator));
    try std.testing.expectError(error.DimensionMismatch, model.attachLoraRegistry(&reg));
}

test "D17 M82Runtime Inkling2 LoopCD zero-flush, KV/sconv/attn_res isolation, thinking skip, max-loops=2, and DFlare parity" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthInkling2LoopBundle(allocator);
    defer bundle.cfg.deinit(allocator);
    defer allocator.free(bundle.amf_bytes);

    var base_model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer base_model.deinit(allocator);

    var cd_model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer cd_model.deinit(allocator);

    const prompt = [_]u32{ 1, 2, 3 };
    const lcd_cfg: loop_cd_mod.LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1,
        .exclude_thinking = true,
        .max_loops_override = 0,
        .adaptive_alpha = true,
    };

    // 1. Verify thinking-block skip produces 0% auxiliary Coda overhead & bit-identical logits.
    try cd_model.setLoopCdConfig(lcd_cfg);
    cd_model.seedLoopCdPromptBytes("<think>\n");
    const base_first = try base_model.prefillChunk(&prompt, 0, true);
    const cd_think_first = try cd_model.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(base_first, cd_think_first);
    try std.testing.expectEqual(@as(u64, 0), cd_model.loopCdActiveSteps());
    try std.testing.expect(cd_model.loopCdSkippedThinkingSteps() >= 1);

    const base_tok1 = try base_model.stepDecode(base_first, 3);
    const cd_think_tok1 = try cd_model.stepDecode(cd_think_first, 3);
    try std.testing.expectEqual(base_tok1, cd_think_tok1);
    try std.testing.expectEqual(@as(u64, 0), cd_model.m82.?.stats.mid_pass_flushes);

    // 2. Verify active non-thinking LoopCD executes with 0 mid-pass flushes AND leaves live
    //    KV/sconv/attn_res state 100% bit-identical to baseline (verified by turning LoopCD off on next step!).
    base_model.resetKvCache();
    cd_model.resetKvCache();
    try cd_model.setLoopCdConfig(lcd_cfg);
    cd_model.seedLoopCdPromptBytes("<think>done</think>");

    _ = try base_model.prefillChunk(&prompt, 0, false);
    _ = try cd_model.prefillChunk(&prompt, 0, false);
    const cd_active_tok = try cd_model.stepDecode(4, 3);
    _ = try base_model.stepDecode(4, 3);
    try std.testing.expect(cd_active_tok < bundle.cfg.vocab_size);
    try std.testing.expectEqual(@as(u64, 1), cd_model.loopCdActiveSteps());
    try std.testing.expectEqual(@as(u64, 0), cd_model.m82.?.stats.mid_pass_flushes);

    // Disable LoopCD on step 4 -> if aux Coda mutated ANY live KV/sconv/attn_res state, step 4 logits would diverge!
    try cd_model.setLoopCdConfig(.{ .enabled = false });
    const base_after = try base_model.stepDecode(5, 4);
    const cd_after = try cd_model.stepDecode(5, 4);
    try std.testing.expectEqual(base_after, cd_after);
    const v_sz = bundle.cfg.vocab_size;
    for (0..v_sz) |vi| {
        try std.testing.expectEqual(base_model.logits_host[vi], cd_model.logits_host[vi]);
    }

    // 3. Verify `M = 4` DFlare batch verify under LoopCD (with mixed thinking/non-thinking mask)
    //    matches sequential single-token `stepDecode` under LoopCD (`Core x 3` and `--max-loops 2`)!
    const loop_overrides = [_]u32{ 0, 2 };
    for (loop_overrides) |max_l| {
        const cfg_r: loop_cd_mod.LoopCdConfig = .{
            .enabled = true,
            .max_alpha = 0.5,
            .beta = 0.1,
            .exclude_thinking = true,
            .max_loops_override = max_l,
            .adaptive_alpha = true,
        };
        base_model.resetKvCache();
        cd_model.resetKvCache();
        try base_model.setLoopCdConfig(cfg_r);
        try cd_model.setLoopCdConfig(cfg_r);
        if (max_l == 2) {
            try std.testing.expectEqual(@as(u32, 2), cd_model.effective_max_loops);
        }

        _ = try base_model.prefillChunk(&prompt, 0, false);
        _ = try cd_model.prefillChunk(&prompt, 0, false);

        // Chain of 4 tokens: row 0 inside `<think>` (mask bit 0 = 0), rows 1..3 answer tokens (bits 1..3 = 1).
        const chain = [_]u32{ 4, 5, 6, 7 };
        const pos = [_]u32{ 3, 4, 5, 6 };
        const masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1111 };

        // Sequential single-token reference on `base_model`:
        var seq_argmax: [4]u32 = undefined;
        base_model.seedLoopCdPromptBytes("<think>x");
        seq_argmax[0] = try base_model.stepDecode(chain[0], pos[0]);
        base_model.observeLoopCdBytes("</think>");
        seq_argmax[1] = try base_model.stepDecode(chain[1], pos[1]);
        seq_argmax[2] = try base_model.stepDecode(chain[2], pos[2]);
        seq_argmax[3] = try base_model.stepDecode(chain[3], pos[3]);

        // Batched `M = 4` verifyTree on `cd_model` with per-row mask `0b1110`:
        cd_model.setLoopCdRowMaskOverride(0b1110, null);
        defer cd_model.setLoopCdRowMaskOverride(null, null);
        const vr = try cd_model.verifyTree(&chain, &pos, &masks, 3);
        try std.testing.expectEqual(@as(u32, 4), vr.num_nodes);
        try std.testing.expectEqual(@as(u64, 0), cd_model.m82.?.stats.mid_pass_flushes);
        for (0..4) |ri| {
            try std.testing.expectEqual(seq_argmax[ri], vr.argmax_tokens[ri]);
        }

        // Commit accepted nodes `[0, 1, 2, 3]` cleanly even under `--max-loops 2`.
        const acc_nodes = [_]u16{ 0, 1, 2, 3 };
        try cd_model.commitTreeKv(3, &acc_nodes);
    }
}

test "D17 GraphModel LoopSchedule R>=2 LoopCD + dynamic max_loops_override without reload" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthLoopDenseBundle(allocator, .{ .mode = .native_recurrent, .max_loops = 3 });
    defer bundle.deinit(allocator);

    var ref_model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer ref_model.deinit(allocator);

    var cd_model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer cd_model.deinit(allocator);

    try std.testing.expect(cd_model.configured_max_loops >= 2);

    const prompt = [_]u32{ 1, 2, 3 };
    // Dynamic switch to LoopCD + `--max-loops 2` without reloading AMF weights.
    const cfg: loop_cd_mod.LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1,
        .exclude_thinking = true,
        .max_loops_override = 2,
        .adaptive_alpha = true,
    };
    try cd_model.setLoopCdConfig(cfg);
    try std.testing.expectEqual(@as(u32, 2), cd_model.effective_max_loops);
    try std.testing.expect(cd_model.getLoopCdConfig().enabled);

    _ = try ref_model.prefillChunk(&prompt, 0, false);
    _ = try cd_model.prefillChunk(&prompt, 0, false);

    // Inside `<think>` -> skipped cleanly (0 active steps, bit-identical to `ref_model` at R=2).
    try ref_model.setLoopCdConfig(.{ .enabled = false, .max_loops_override = 2 });
    cd_model.seedLoopCdPromptBytes("<think>");
    const r_tok = try ref_model.stepDecode(4, 3);
    const c_tok_skip = try cd_model.stepDecode(4, 3);
    try std.testing.expectEqual(r_tok, c_tok_skip);
    try std.testing.expectEqual(@as(u64, 0), cd_model.loopCdActiveSteps());
    try std.testing.expectEqual(@as(u64, 1), cd_model.loopCdSkippedThinkingSteps());

    // After `</think>` -> LoopCD active, and state remains isolated for subsequent non-LoopCD step!
    cd_model.observeLoopCdBytes("</think>");
    const c_tok_active = try cd_model.stepDecode(5, 4);
    _ = try ref_model.stepDecode(5, 4);
    try std.testing.expect(c_tok_active < bundle.cfg.vocab_size);
    try std.testing.expectEqual(@as(u64, 1), cd_model.loopCdActiveSteps());

    try cd_model.setLoopCdConfig(.{ .enabled = false, .max_loops_override = 2 });
    const r_after = try ref_model.stepDecode(6, 5);
    const c_after = try cd_model.stepDecode(6, 5);
    try std.testing.expectEqual(r_after, c_after);
}

test "C30 GraphBatchRuntime.rollbackBatchSlots handles heterogeneous per-row rollback and chunk release" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthLoopDenseBundle(allocator, .{ .mode = .native_recurrent, .max_loops = 3 });
    defer bundle.deinit(allocator);

    var model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer model.deinit(allocator);

    var rt = try GraphBatchRuntime.init(allocator, &model, .{
        .max_slots = 4,
    });
    defer rt.deinit(allocator);

    // Initialize 3 active concurrent slots at heterogeneous sequence lengths.
    rt.slots[0].in_use = true;
    rt.slots[0].seq_len = 12;
    rt.slots[0].swa_logical_cursor = 12;
    rt.slots[0].sconv_pos = 12;
    rt.slotThinkTrackerMut(0).?.seedFromPromptBytes("<think>abc");

    rt.slots[1].in_use = true;
    rt.slots[1].seq_len = 20;
    rt.slots[1].swa_logical_cursor = 20;
    rt.slots[1].sconv_pos = 20;
    rt.slotThinkTrackerMut(1).?.seedFromPromptBytes("final:");

    rt.slots[2].in_use = true;
    rt.slots[2].seq_len = 8;
    rt.slots[2].swa_logical_cursor = 8;
    rt.slots[2].sconv_pos = 8;
    rt.slotThinkTrackerMut(2).?.seedFromPromptBytes("ok");

    const sids = [_]u32{ 0, 1, 2 };
    const widths = [_]u32{ 4, 4, 4 };
    try rt.beginSpeculativeBatchSlots(&sids, &widths);

    // Advance speculative draft states by B = 4 tokens per slot.
    rt.slots[0].seq_len += 4;
    rt.slots[0].swa_logical_cursor += 4;
    rt.slots[0].sconv_pos += 4;
    rt.slotThinkTrackerMut(0).?.observeBytes("x");
    rt.slotThinkTrackerMut(0).?.observeBytes("</think>");
    rt.slotThinkTrackerMut(0).?.observeBytes("y");
    rt.slotThinkTrackerMut(0).?.observeBytes("z");

    rt.slots[1].seq_len += 4;
    rt.slots[1].swa_logical_cursor += 4;
    rt.slots[1].sconv_pos += 4;
    rt.slotThinkTrackerMut(1).?.observeBytes("1");
    rt.slotThinkTrackerMut(1).?.observeBytes("2");
    rt.slotThinkTrackerMut(1).?.observeBytes("<think>");
    rt.slotThinkTrackerMut(1).?.observeBytes("3");

    rt.slots[2].seq_len += 4;
    rt.slots[2].swa_logical_cursor += 4;
    rt.slots[2].sconv_pos += 4;
    for (0..4) |_| rt.slotThinkTrackerMut(2).?.observeBytes("k");

    // Roll back with heterogeneous accepted counts `[1, 2, 4]`:
    // - slot 0 rejects 3 (including `</think>` at step 2 -> returns to `in_thinking = true`)
    // - slot 1 rejects 2 (including `<think>` at step 3 -> returns to `in_thinking = false`)
    // - slot 2 accepts all 4 (0 rejected)
    const acc = [_]u32{ 1, 2, 4 };
    const sum = try rt.rollbackBatchSlots(&acc);
    try std.testing.expectEqual(@as(u32, 3), sum.slots_rolled_back);
    try std.testing.expectEqual(@as(u32, 7), sum.total_accepted);
    try std.testing.expectEqual(@as(u32, 5), sum.total_rejected);

    const info0 = rt.slotRollbackInfo(0).?;
    try std.testing.expectEqual(@as(u32, 13), info0.seq_len);
    try std.testing.expectEqual(@as(u32, 13), info0.swa_logical_cursor);
    try std.testing.expectEqual(@as(u32, 13), info0.sconv_pos);
    try std.testing.expect(info0.in_thinking);

    const info1 = rt.slotRollbackInfo(1).?;
    try std.testing.expectEqual(@as(u32, 22), info1.seq_len);
    try std.testing.expectEqual(@as(u32, 22), info1.swa_logical_cursor);
    try std.testing.expectEqual(@as(u32, 22), info1.sconv_pos);
    try std.testing.expect(!info1.in_thinking);

    const info2 = rt.slotRollbackInfo(2).?;
    try std.testing.expectEqual(@as(u32, 12), info2.seq_len);
    try std.testing.expectEqual(@as(u32, 12), info2.swa_logical_cursor);
    try std.testing.expectEqual(@as(u32, 12), info2.sconv_pos);
    try std.testing.expect(!info2.in_thinking);
}

test "H5 GraphBatchRuntime GDN hybrid partial-acceptance rollback restores bit-exact gdn_state, gdn_conv, and logits" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    var spec_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer spec_m.deinit(allocator);

    var ref_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer ref_m.deinit(allocator);

    // 1. Default `max_spec_draft_width = 0` rejects speculative batch drafting on GDN models cleanly.
    {
        var rt_no_spec = try GraphBatchRuntime.init(allocator, &spec_m, .{
            .max_slots = 4,
        });
        defer rt_no_spec.deinit(allocator);
        try std.testing.expect(rt_no_spec.num_gdn_layers > 0);
        try std.testing.expectError(
            error.DraftWidthExceedsCapacity,
            rt_no_spec.beginSpeculativeBatchSlots(&.{ 0, 1 }, &.{ 4, 4 }),
        );
    }

    const draft_width: u32 = 4;
    var rt_spec = try GraphBatchRuntime.init(allocator, &spec_m, .{
        .max_slots = 4,
        .max_spec_draft_width = draft_width,
    });
    defer rt_spec.deinit(allocator);
    try std.testing.expect(rt_spec.num_gdn_layers > 0);
    try std.testing.expect(rt_spec.gdn_conv_f16_per_layer > 0);

    var rt_ref = try GraphBatchRuntime.init(allocator, &ref_m, .{
        .max_slots = 4,
    });
    defer rt_ref.deinit(allocator);

    const p0 = [_]u32{ 3, 11, 27, 41, 7 };
    const p1 = [_]u32{ 9, 14, 22, 35, 51, 6 };
    const p2 = [_]u32{ 2, 18, 30, 44 };
    const prompts = [_][]const u32{ &p0, &p1, &p2 };

    var rng_spec = [_]rng_mod.RequestRng{
        rng_mod.RequestRng.initDeterministic(1),
        rng_mod.RequestRng.initDeterministic(2),
        rng_mod.RequestRng.initDeterministic(3),
    };
    var rng_ref = [_]rng_mod.RequestRng{
        rng_mod.RequestRng.initDeterministic(1),
        rng_mod.RequestRng.initDeterministic(2),
        rng_mod.RequestRng.initDeterministic(3),
    };
    var rng_spec_ptrs = [_]*rng_mod.RequestRng{ &rng_spec[0], &rng_spec[1], &rng_spec[2] };
    var rng_ref_ptrs = [_]*rng_mod.RequestRng{ &rng_ref[0], &rng_ref[1], &rng_ref[2] };

    var base_pos: [3]u32 = undefined;
    var base_tok: [3]u32 = undefined;
    for (0..3) |s| {
        const pr_s = try rt_spec.prefillSlot(&.{
            .slot_id = @intCast(s),
            .request_id = s + 1,
            .user_tag = s,
            .tokens = prompts[s],
            .start_pos = 0,
            .total_prompt_len = @intCast(prompts[s].len),
            .is_final_chunk = true,
            .prefix_handle = 0,
            .temperature = 0.0,
            .rng = rng_spec_ptrs[s],
            .ngram_domain = "",
        });
        const pr_r = try rt_ref.prefillSlot(&.{
            .slot_id = @intCast(s),
            .request_id = s + 1,
            .user_tag = s,
            .tokens = prompts[s],
            .start_pos = 0,
            .total_prompt_len = @intCast(prompts[s].len),
            .is_final_chunk = true,
            .prefix_handle = 0,
            .temperature = 0.0,
            .rng = rng_ref_ptrs[s],
            .ngram_domain = "",
        });
        try std.testing.expectEqual(pr_r.first_token, pr_s.first_token);
        base_pos[s] = @intCast(prompts[s].len);
        base_tok[s] = pr_s.first_token;
    }

    // 2. Speculative batch draft across 3 slots (`width = 4`), recording per-step checkpoints.
    const vocab = bundle.cfg.vocab_size;
    var draft_toks: [3][4]u32 = undefined;
    for (0..3) |s| {
        draft_toks[s][0] = base_tok[s];
        for (1..4) |k| {
            draft_toks[s][k] = @intCast((@as(usize, base_tok[s]) + (s + 1) * 7 + k * 13) % vocab);
        }
    }

    const sids_u32 = [_]u32{ 0, 1, 2 };
    const widths = [_]u32{ draft_width, draft_width, draft_width };
    try rt_spec.beginSpeculativeBatchSlots(&sids_u32, &widths);

    // Missing checkpoint guard: before recording step 2, requesting partial rollback to accepted=2 must fail cleanly.
    try std.testing.expectError(
        error.MissingSpeculativeCheckpoint,
        rt_spec.rollbackBatchSlots(&.{ 0, 2, 4 }),
    );
    try std.testing.expectError(error.InvalidDraftStep, rt_spec.recordSpeculativeBatchStep(0));

    const slot_ids_u16 = [_]u16{ 0, 1, 2 };
    const req_ids = [_]u64{ 1, 2, 3 };
    const tags = [_]u64{ 0, 1, 2 };
    const temps = [_]f32{ 0.0, 0.0, 0.0 };
    const domains = [_][]const u8{ "", "", "" };
    const handles = [_]u64{ 0, 0, 0 };
    var tmp_out = [_]u32{ 0, 0, 0 };

    for (0..draft_width) |k| {
        const in_k = [_]u32{ draft_toks[0][k], draft_toks[1][k], draft_toks[2][k] };
        const pos_k = [_]u32{
            base_pos[0] + @as(u32, @intCast(k)),
            base_pos[1] + @as(u32, @intCast(k)),
            base_pos[2] + @as(u32, @intCast(k)),
        };
        try rt_spec.stepDecodeBatch(&.{
            .slot_ids = &slot_ids_u16,
            .request_ids = &req_ids,
            .user_tags = &tags,
            .input_tokens = &in_k,
            .seq_positions = &pos_k,
            .temperatures = &temps,
            .rngs = &rng_spec_ptrs,
            .ngram_domains = &domains,
            .prefix_handles = &handles,
        }, &tmp_out);
        try rt_spec.recordSpeculativeBatchStep(@intCast(k + 1));
    }

    // Advance clean reference runtime strictly by accepted prefix `[0, 2, 4]`:
    // - slot 0: accepted = 0 (all 4 rejected)
    // - slot 1: accepted = 2 (partial acceptance: 2 accepted, 2 rejected)
    // - slot 2: accepted = 4 (all 4 accepted, 0 rejected)
    const accepted = [_]u32{ 0, 2, 4 };
    for (0..3) |s| {
        var sid_1 = [_]u16{@intCast(s)};
        var rid_1 = [_]u64{s + 1};
        var tag_1 = [_]u64{s};
        var tmp_1 = [_]f32{0.0};
        var rng_1 = [_]*rng_mod.RequestRng{rng_ref_ptrs[s]};
        var dom_1 = [_][]const u8{""};
        var hnd_1 = [_]u64{0};
        var out_1 = [_]u32{0};
        for (0..accepted[s]) |k| {
            var in_1 = [_]u32{draft_toks[s][k]};
            var pos_1 = [_]u32{base_pos[s] + @as(u32, @intCast(k))};
            try rt_ref.stepDecodeBatch(&.{
                .slot_ids = &sid_1,
                .request_ids = &rid_1,
                .user_tags = &tag_1,
                .input_tokens = &in_1,
                .seq_positions = &pos_1,
                .temperatures = &tmp_1,
                .rngs = &rng_1,
                .ngram_domains = &dom_1,
                .prefix_handles = &hnd_1,
            }, &out_1);
        }
    }

    // Prove slot 1's live pre-rollback GDN state & conv1d at `base+4` actually differ from `base+2`.
    try std.testing.expect(!std.mem.eql(f32, rt_spec.slotGdnStateSlice(0, 1), rt_ref.slotGdnStateSlice(0, 1)));
    try std.testing.expect(!std.mem.eql(f16, rt_spec.slotGdnConvSlice(0, 1), rt_ref.slotGdnConvSlice(0, 1)));

    // 3. Roll back heterogeneous accepted counts `[0, 2, 4]` and verify bit-exact GDN state & conv1d.
    const sum = try rt_spec.rollbackBatchSlots(&accepted);
    try std.testing.expectEqual(@as(u32, 3), sum.slots_rolled_back);
    try std.testing.expectEqual(@as(u32, 6), sum.total_accepted);
    try std.testing.expectEqual(@as(u32, 6), sum.total_rejected);

    for (0..3) |s| {
        const sid: u32 = @intCast(s);
        try std.testing.expectEqual(base_pos[s] + accepted[s], rt_spec.slotRollbackInfo(sid).?.seq_len);
        for (0..rt_spec.num_gdn_layers) |gi| {
            try std.testing.expectEqualSlices(
                f32,
                rt_ref.slotGdnStateSlice(@intCast(gi), sid),
                rt_spec.slotGdnStateSlice(@intCast(gi), sid),
            );
            try std.testing.expectEqualSlices(
                f16,
                rt_ref.slotGdnConvSlice(@intCast(gi), sid),
                rt_spec.slotGdnConvSlice(@intCast(gi), sid),
            );
        }
    }

    // 4. Advance one post-rollback decode step on both runtimes and verify bit-exact logits & argmax!
    const probe_toks = [_]u32{ 5, 19, 31 };
    const probe_pos = [_]u32{
        base_pos[0] + accepted[0],
        base_pos[1] + accepted[1],
        base_pos[2] + accepted[2],
    };
    var spec_next = [_]u32{ 0, 0, 0 };
    var ref_next = [_]u32{ 0, 0, 0 };
    try rt_spec.stepDecodeBatch(&.{
        .slot_ids = &slot_ids_u16,
        .request_ids = &req_ids,
        .user_tags = &tags,
        .input_tokens = &probe_toks,
        .seq_positions = &probe_pos,
        .temperatures = &temps,
        .rngs = &rng_spec_ptrs,
        .ngram_domains = &domains,
        .prefix_handles = &handles,
    }, &spec_next);
    try rt_ref.stepDecodeBatch(&.{
        .slot_ids = &slot_ids_u16,
        .request_ids = &req_ids,
        .user_tags = &tags,
        .input_tokens = &probe_toks,
        .seq_positions = &probe_pos,
        .temperatures = &temps,
        .rngs = &rng_ref_ptrs,
        .ngram_domains = &domains,
        .prefix_handles = &handles,
    }, &ref_next);

    try std.testing.expectEqualSlices(u32, &ref_next, &spec_next);
    for (0..3) |s| {
        const v_usize: usize = vocab;
        try std.testing.expectEqualSlices(
            f16,
            ref_m.logits_host[s * v_usize .. (s + 1) * v_usize],
            spec_m.logits_host[s * v_usize .. (s + 1) * v_usize],
        );
    }
}

test "G30 M82Runtime Inkling2 short-suffix SRAM-MMA M=32 prefill parity (uniform Q4 and hetero Q4/Q3)" {
    const allocator = std.testing.allocator;
    const hetero_modes = [_]bool{ false, true };

    var prompt32: [32]u32 = undefined;
    for (0..32) |i| prompt32[i] = @intCast((i * 5 + 3) % 64);

    for (hetero_modes) |is_hetero| {
        var bundle = try buildSynthInkling2LoopG30Bundle(allocator, is_hetero);
        defer bundle.cfg.deinit(allocator);
        defer allocator.free(bundle.amf_bytes);

        var model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 32,
        });
        defer model.deinit(allocator);

        // 1. Default enabled (`setShortSuffixMmaEnabled(true)`): `M = 16` prefill runs with
        //    `0` mid-pass flushes, and `M = 32` prefill uses G30 SRAM-MMA with zero extra MoE flushes.
        try std.testing.expect(model.shortSuffixMmaEnabled());
        _ = try model.prefillChunk(prompt32[0..16], 0, true);
        try std.testing.expect(model.shortSuffixMmaDispatches() > 0);
        try std.testing.expectEqual(@as(u64, 0), model.m82.?.stats.mid_pass_flushes);

        model.resetKvCache();
        model.resetM82Stats();
        const mma_tok = try model.prefillChunk(&prompt32, 0, true);
        try std.testing.expect(model.shortSuffixMmaDispatches() > 0);
        const mma_flushes = model.m82.?.stats.mid_pass_flushes;

        const v_sz = bundle.cfg.vocab_size;
        var mma_logits: [64]f16 = undefined;
        @memcpy(mma_logits[0..v_sz], model.readLastLogitsF16()[0..v_sz]);

        // 2. Toggle off (`setShortSuffixMmaEnabled(false)`): verify counter reset + G29 reference parity.
        model.resetKvCache();
        model.resetM82Stats();
        try std.testing.expectEqual(@as(u64, 0), model.shortSuffixMmaDispatches());

        model.setShortSuffixMmaEnabled(false);
        try std.testing.expect(!model.shortSuffixMmaEnabled());
        const ref_tok = try model.prefillChunk(&prompt32, 0, true);
        try std.testing.expectEqual(@as(u64, 0), model.shortSuffixMmaDispatches());
        try std.testing.expectEqual(model.m82.?.stats.mid_pass_flushes, mma_flushes);

        const cos = cosineSimilarityF16(mma_logits[0..v_sz], model.readLastLogitsF16()[0..v_sz]);
        try std.testing.expect(cos >= 0.9999);
        try std.testing.expectEqual(ref_tok, mma_tok);
    }
}

test "G30 M82Runtime Inkling2 fixed-256 Split-KV global attention (M=1 decode & M=4 verify exact row parity)" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthInkling2LoopG30Bundle(allocator, false);
    defer bundle.cfg.deinit(allocator);
    defer allocator.free(bundle.amf_bytes);

    var split_model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
    });
    defer split_model.deinit(allocator);

    var ref_model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
    });
    defer ref_model.deinit(allocator);

    try std.testing.expectEqual(ink_gpu.INKLING2_SPLIT_KV_DEFAULT_MIN_LEN, ref_model.globalSplitKvMinLen());
    split_model.setGlobalSplitKvMinLen(64);
    try std.testing.expectEqual(@as(u32, 64), split_model.globalSplitKvMinLen());

    var prompt64: [64]u32 = undefined;
    for (0..64) |i| prompt64[i] = @intCast((i * 7 + 1) % 64);

    // Prefill 64 tokens so logical KV length >= 64 on the next decode/verify steps.
    _ = try split_model.prefillChunk(&prompt64, 0, false);
    _ = try ref_model.prefillChunk(&prompt64, 0, false);
    split_model.resetM82Stats();
    ref_model.resetM82Stats();

    const chain = [_]u32{ 7, 13, 21, 29 };
    const pos = [_]u32{ 64, 65, 66, 67 };
    const masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1111 };
    const v_sz = bundle.cfg.vocab_size;

    // 1. Sequential `M = 1` decode under Split-KV (`min_len = 64`) vs single-pass (`min_len = 32768`).
    var split_m1_argmax: [4]u32 = undefined;
    var split_m1_logits: [4][64]f16 = undefined;
    for (0..4) |ri| {
        const s_tok = try split_model.stepDecode(chain[ri], pos[ri]);
        const r_tok = try ref_model.stepDecode(chain[ri], pos[ri]);
        split_m1_argmax[ri] = s_tok;
        @memcpy(split_m1_logits[ri][0..v_sz], split_model.readLastLogitsF16()[0..v_sz]);

        const cos = cosineSimilarityF16(split_model.readLastLogitsF16()[0..v_sz], ref_model.readLastLogitsF16()[0..v_sz]);
        try std.testing.expect(cos >= 0.9999);
        try std.testing.expectEqual(r_tok, s_tok);
    }
    try std.testing.expect(split_model.globalSplitKvDispatches() > 0);
    try std.testing.expectEqual(@as(u64, 0), ref_model.globalSplitKvDispatches());
    try std.testing.expectEqual(@as(u64, 0), split_model.m82.?.stats.mid_pass_flushes);

    // 2. Batched `M = 4` verifyTree under Split-KV vs single-pass & exact row parity against `M = 1` Split-KV!
    split_model.resetKvCache();
    ref_model.resetKvCache();
    _ = try split_model.prefillChunk(&prompt64, 0, false);
    _ = try ref_model.prefillChunk(&prompt64, 0, false);
    split_model.resetM82Stats();
    ref_model.resetM82Stats();

    const vr_split = try split_model.verifyTree(&chain, &pos, &masks, 64);
    const vr_ref = try ref_model.verifyTree(&chain, &pos, &masks, 64);
    try std.testing.expectEqual(@as(u32, 4), vr_split.num_nodes);
    try std.testing.expect(split_model.globalSplitKvDispatches() > 0);
    try std.testing.expectEqual(@as(u64, 0), ref_model.globalSplitKvDispatches());
    try std.testing.expectEqual(@as(u64, 0), split_model.m82.?.stats.mid_pass_flushes);

    for (0..4) |ri| {
        const split_row = vr_split.logits_f16[ri * v_sz ..][0..v_sz];
        const ref_row = vr_ref.logits_f16[ri * v_sz ..][0..v_sz];
        const cos_vs_ref = cosineSimilarityF16(split_row, ref_row);
        const cos_vs_m1 = cosineSimilarityF16(split_row, split_m1_logits[ri][0..v_sz]);
        try std.testing.expect(cos_vs_ref >= 0.9999);
        try std.testing.expect(cos_vs_m1 >= 0.99999);
        try std.testing.expectEqual(vr_ref.argmax_tokens[ri], vr_split.argmax_tokens[ri]);
        try std.testing.expectEqual(split_m1_argmax[ri], vr_split.argmax_tokens[ri]);
    }

    // 3. Commit verified nodes `[0, 1, 2, 3]` and confirm next decode step stays coherent.
    const acc = [_]u16{ 0, 1, 2, 3 };
    try split_model.commitTreeKv(64, &acc);
    try ref_model.commitTreeKv(64, &acc);
    const next_split = try split_model.stepDecode(31, 68);
    const next_ref = try ref_model.stepDecode(31, 68);
    try std.testing.expectEqual(next_ref, next_split);
    try std.testing.expect(cosineSimilarityF16(split_model.readLastLogitsF16()[0..v_sz], ref_model.readLastLogitsF16()[0..v_sz]) >= 0.9999);
}

test "G30 M82Runtime Inkling2 single-frame GPU LoopCD contrast parity vs CPU and C22 grammar fallback" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthInkling2LoopBundle(allocator);
    defer bundle.cfg.deinit(allocator);
    defer allocator.free(bundle.amf_bytes);

    var gpu_model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer gpu_model.deinit(allocator);

    var cpu_model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer cpu_model.deinit(allocator);

    const MaskCtx = struct {
        words: [2]u32,
        fn cb(ctx: *anyopaque, _: u32) ?[]const u32 {
            const self_ptr: *@This() = @ptrCast(@alignCast(ctx));
            return self_ptr.words[0..];
        }
    };
    var allow_all: MaskCtx = .{ .words = .{ 0xFFFF_FFFF, 0xFFFF_FFFF } };
    const allow_all_cb: loop_cd_mod.AllowedMaskCallback = .{
        .ctx = &allow_all,
        .fill_fn = MaskCtx.cb,
    };

    const prompt = [_]u32{ 1, 2, 3 };
    const v_sz = bundle.cfg.vocab_size;

    for ([_]bool{ true, false }) |adaptive| {
        const lcd_cfg: loop_cd_mod.LoopCdConfig = .{
            .enabled = true,
            .max_alpha = 0.5,
            .beta = 0.1,
            .exclude_thinking = true,
            .max_loops_override = 0,
            .adaptive_alpha = adaptive,
        };
        gpu_model.resetKvCache();
        cpu_model.resetKvCache();
        gpu_model.resetM82Stats();
        cpu_model.resetM82Stats();
        try gpu_model.setLoopCdConfig(lcd_cfg);
        try cpu_model.setLoopCdConfig(lcd_cfg);
        gpu_model.seedLoopCdPromptBytes("<think>done</think>");
        cpu_model.seedLoopCdPromptBytes("<think>done</think>");

        _ = try gpu_model.prefillChunk(&prompt, 0, false);
        _ = try cpu_model.prefillChunk(&prompt, 0, false);

        // 1. `M = 1` decode: GPU fast path (`allowed_mask_cb == null`) vs CPU `applyLoopCdContrastRow` (`allow_all_cb`).
        gpu_model.setLoopCdRowMaskOverride(null, null);
        cpu_model.setLoopCdRowMaskOverride(0b1, allow_all_cb);
        const gpu_tok = try gpu_model.stepDecode(4, 3);
        const cpu_tok = try cpu_model.stepDecode(4, 3);
        try std.testing.expectEqual(@as(u64, 1), gpu_model.loopCdGpuContrastDispatches());
        try std.testing.expectEqual(@as(u64, 0), cpu_model.loopCdGpuContrastDispatches());
        try std.testing.expectEqual(@as(u64, 0), gpu_model.m82.?.stats.mid_pass_flushes);
        try std.testing.expectEqual(cpu_tok, gpu_tok);

        const gpu_row = gpu_model.readLastLogitsF16()[0..v_sz];
        const cpu_row = cpu_model.readLastLogitsF16()[0..v_sz];
        var masked_idx: ?u32 = null;
        for (0..v_sz) |vi| {
            const gf: f32 = @floatCast(gpu_row[vi]);
            const cf: f32 = @floatCast(cpu_row[vi]);
            const g_fin = std.math.isFinite(gf);
            const c_fin = std.math.isFinite(cf);
            try std.testing.expectEqual(c_fin, g_fin);
            if (g_fin) {
                try std.testing.expectApproxEqAbs(cf, gf, 5e-2);
            } else if (masked_idx == null) {
                masked_idx = @intCast(vi);
            }
        }
        try std.testing.expect(cosineSimilarityF16(gpu_row, cpu_row) >= 0.9999);

        // 2. `M = 4` verifyTree with mixed mask `0b1110` (row 0 untouched, rows 1..3 contrasted).
        const chain = [_]u32{ 5, 6, 7, 8 };
        const pos = [_]u32{ 4, 5, 6, 7 };
        const masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1111 };

        gpu_model.setLoopCdRowMaskOverride(0b1110, null);
        cpu_model.setLoopCdRowMaskOverride(0b1110, allow_all_cb);
        defer {
            gpu_model.setLoopCdRowMaskOverride(null, null);
            cpu_model.setLoopCdRowMaskOverride(null, null);
        }

        const vr_gpu = try gpu_model.verifyTree(&chain, &pos, &masks, 4);
        const vr_cpu = try cpu_model.verifyTree(&chain, &pos, &masks, 4);
        try std.testing.expectEqual(@as(u64, 2), gpu_model.loopCdGpuContrastDispatches());
        try std.testing.expectEqual(@as(u64, 0), cpu_model.loopCdGpuContrastDispatches());
        try std.testing.expectEqual(@as(u64, 0), gpu_model.m82.?.stats.mid_pass_flushes);

        for (0..4) |ri| {
            try std.testing.expectEqual(vr_cpu.argmax_tokens[ri], vr_gpu.argmax_tokens[ri]);
            const gr = vr_gpu.logits_f16[ri * v_sz ..][0..v_sz];
            const cr = vr_cpu.logits_f16[ri * v_sz ..][0..v_sz];
            try std.testing.expect(cosineSimilarityF16(gr, cr) >= 0.9999);
        }

        // 3. `C22` grammar fallback (`V_head ∩ allowed == ∅`): force CPU fallback allowing ONLY a masked token.
        if (masked_idx) |only_tok| {
            var single_mask: MaskCtx = .{ .words = .{ 0, 0 } };
            single_mask.words[only_tok >> 5] = @as(u32, 1) << @intCast(only_tok & 31);
            const single_cb: loop_cd_mod.AllowedMaskCallback = .{
                .ctx = &single_mask,
                .fill_fn = MaskCtx.cb,
            };
            cpu_model.setLoopCdRowMaskOverride(0b1, single_cb);
            const fb_tok = try cpu_model.stepDecode(5, 4);
            try std.testing.expectEqual(@as(u64, 0), cpu_model.loopCdGpuContrastDispatches());
            try std.testing.expectEqual(only_tok, fb_tok);
        }
    }
}

test "M9.11 W32: Qwen4-35B-A3B (qwen4_moe) GraphConfig recognition, QSA layer_types, rmsnorm_unit_offset & serial batching" {
    const allocator = std.testing.allocator;

    // Real `Qwen/Qwen4-35B-A3B` `config.json` shape: root `model_type = "qwen4_moe"` with a
    // nested `text_config` carrying `model_type = "qwen4_moe_text"`.
    const cfg_json =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "image_token_id": 248056,
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "vocab_size": 248320,
        \\    "hidden_size": 2048,
        \\    "num_hidden_layers": 8,
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "partial_rotary_factor": 0.25,
        \\    "full_attention_interval": 4,
        \\    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention"],
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 32,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "num_experts": 256,
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": 512,
        \\    "shared_expert_intermediate_size": 512,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 256,
        \\    "output_gate_type": "sigmoid",
        \\    "indexer_n_heads": 4,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_head_dim": 128,
        \\    "indexer_budget": 2048,
        \\    "ple_embed_dim": 2048,
        \\    "ple_layer_ids": [1],
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 8,
        \\    "mtp_num_hidden_layers": 1,
        \\    "rms_norm_eps": 1e-06
        \\  }
        \\}
    ;

    try std.testing.expect(GraphConfig.isGraphConfigJson(cfg_json));

    var gcfg = try GraphConfig.fromJson(allocator, cfg_json);
    defer gcfg.deinit(allocator);

    // `qwen4_moe` / `qwen4_moe_text` must fold into the `qwen4_exp` hybrid backbone.
    try std.testing.expect(gcfg.is_qwen4_exp);
    try std.testing.expectEqual(@as(u32, 4), gcfg.axes.residual_branches);
    try std.testing.expectEqual(ResidualKind.gated_4branch, gcfg.axes.residual_kind);
    try std.testing.expectEqual(@as(u32, 256), gcfg.hc_lowrank);
    // `is_qwen4_real_hf` (`hc_lowrank > 0 or output_gate_type == "sigmoid"`) -> unit-offset RMSNorm.
    try std.testing.expect(gcfg.rmsnorm_unit_offset);
    try std.testing.expect(gcfg.gdn_output_gate_sigmoid);
    // `layer_types` must map `full_attention` -> `.qsa_sparse` (not `.gqa_full`) under `is_qwen4`.
    try std.testing.expectEqual(AttentionKind.gated_deltanet, gcfg.axes.layer_attention_kinds[0]);
    try std.testing.expectEqual(AttentionKind.qsa_sparse, gcfg.axes.layer_attention_kinds[3]);
    try std.testing.expectEqual(AttentionKind.qsa_sparse, gcfg.axes.layer_attention_kinds[7]);
    try std.testing.expect(gcfg.axes.hasGdn());
    try std.testing.expect(gcfg.axes.hasQsa());
    try std.testing.expectEqual(@as(u32, 248056), gcfg.image_token_id);
    try std.testing.expectEqual(@as(u32, 256), gcfg.num_experts);
    try std.testing.expectEqual(@as(u32, 8), gcfg.num_experts_per_tok);

    // Bare `qwen4_moe` (no nested `text_config`) must also be recognized.
    const flat_json =
        \\{"model_type":"qwen4_moe","vocab_size":512,"hidden_size":128,"intermediate_size":256,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"hc_count":4,"hc_lowrank":16,"output_gate_type":"sigmoid"}
    ;
    try std.testing.expect(GraphConfig.isGraphConfigJson(flat_json));
    var flat = try GraphConfig.fromJson(allocator, flat_json);
    defer flat.deinit(allocator);
    try std.testing.expect(flat.is_qwen4_exp);
    try std.testing.expect(flat.rmsnorm_unit_offset);
    try std.testing.expectEqual(AttentionKind.qsa_sparse, flat.axes.layer_attention_kinds[3]);
}

test "Qwen3.8 / Qwen3-VL vision sidecar posemb_grid_size, axial half-split RoPE, and image_token_id config" {
    const allocator = std.testing.allocator;

    const cfg_json =
        \\{
        \\  "model_type": "qwen4_exp",
        \\  "vocab_size": 248320,
        \\  "hidden_size": 32,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 8,
        \\  "intermediate_size": 64,
        \\  "linear_num_key_heads": 2,
        \\  "linear_num_value_heads": 2,
        \\  "linear_key_head_dim": 8,
        \\  "linear_value_head_dim": 8,
        \\  "image_token_id": 248056
        \\}
    ;
    var gcfg = try GraphConfig.fromJson(allocator, cfg_json);
    defer gcfg.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 248056), gcfg.image_token_id);

    const pe_w = try allocator.alloc(u8, 16 * 3 * 2 * 14 * 14 * 2);
    defer allocator.free(pe_w);
    @memset(pe_w, 0);
    const pos_w = try allocator.alloc(u8, 64 * 16 * 2);
    defer allocator.free(pos_w);
    @memset(pos_w, 0);
    const n1_w = try allocator.alloc(u8, 16 * 2);
    defer allocator.free(n1_w);
    @memset(n1_w, 0);
    const qkv_w = try allocator.alloc(u8, 48 * 16 * 2);
    defer allocator.free(qkv_w);
    @memset(qkv_w, 0);
    const proj_w = try allocator.alloc(u8, 16 * 16 * 2);
    defer allocator.free(proj_w);
    @memset(proj_w, 0);
    const fc1_w = try allocator.alloc(u8, 32 * 16 * 2);
    defer allocator.free(fc1_w);
    @memset(fc1_w, 0);
    const fc2_w = try allocator.alloc(u8, 16 * 32 * 2);
    defer allocator.free(fc2_w);
    @memset(fc2_w, 0);
    const m1_w = try allocator.alloc(u8, 64 * 64 * 2);
    defer allocator.free(m1_w);
    @memset(m1_w, 0);
    const m2_w = try allocator.alloc(u8, 32 * 64 * 2);
    defer allocator.free(m2_w);
    @memset(m2_w, 0);

    const blobs = [_]TestTensorBlob{
        .{ .name = "visual.patch_embed.proj.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 16, 3 * 2 * 14 * 14, 0, 0 }, .ndim = 2, .bytes = pe_w },
        .{ .name = "visual.pos_embed.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 64, 16, 0, 0 }, .ndim = 2, .bytes = pos_w },
        .{ .name = "visual.blocks.0.norm1.weight", .kind = .norm, .dtype = .bf16, .shape = .{ 16, 0, 0, 0 }, .ndim = 1, .bytes = n1_w },
        .{ .name = "visual.blocks.0.attn.qkv.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 48, 16, 0, 0 }, .ndim = 2, .bytes = qkv_w },
        .{ .name = "visual.blocks.0.attn.proj.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 16, 16, 0, 0 }, .ndim = 2, .bytes = proj_w },
        .{ .name = "visual.blocks.0.norm2.weight", .kind = .norm, .dtype = .bf16, .shape = .{ 16, 0, 0, 0 }, .ndim = 1, .bytes = n1_w },
        .{ .name = "visual.blocks.0.mlp.linear_fc1.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 32, 16, 0, 0 }, .ndim = 2, .bytes = fc1_w },
        .{ .name = "visual.blocks.0.mlp.linear_fc2.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 16, 32, 0, 0 }, .ndim = 2, .bytes = fc2_w },
        .{ .name = "visual.merger.norm.weight", .kind = .norm, .dtype = .bf16, .shape = .{ 16, 0, 0, 0 }, .ndim = 1, .bytes = n1_w },
        .{ .name = "visual.merger.linear_fc1.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 64, 64, 0, 0 }, .ndim = 2, .bytes = m1_w },
        .{ .name = "visual.merger.linear_fc2.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 32, 64, 0, 0 }, .ndim = 2, .bytes = m2_w },
    };
    const vis_amf = try buildTestAmf(allocator, "qwen38-vis-test", &blobs);
    defer allocator.free(vis_amf);
    var parsed = try amf.Parsed.parseBytes(allocator, vis_amf);
    defer parsed.deinit(allocator);
    const vcfg = try inferVisionConfigFromEntries(.{ .sidecar = &parsed }, 32, 256);
    try std.testing.expectEqual(@as(u32, 8), vcfg.posemb_grid_size);
    try std.testing.expect(vcfg.rope_global_half_split);
    try std.testing.expect(!vcfg.is_inkling2_vision);
    try std.testing.expect(!vcfg.merger_is_swiglu);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-6), vcfg.layer_norm_eps, 1e-9);
}

test "Wave 2 P4: cold-MoE wide prefill (M >= 32, single-window and tight-slot multi-window) matches tree64" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "wave2_p4_wide_cold");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // 24 experts/layer, 20 cold experts/layer, top_k = 4, Q4 affine weights.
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

    var bundle = try synth_fixtures_mod.buildSynthQwen4Bundle(allocator, .{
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
        if (bundle.amf_file_path) |p| removeTestFile(p);
        bundle.deinit(allocator);
    }

    var m_wide_hot = try GraphModel.loadFromBytes(allocator, bundle_hot.amf_bytes, bundle_hot.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .startup_canary = false,
    });
    defer m_wide_hot.deinit(allocator);

    var m_tree_hot = try GraphModel.loadFromBytes(allocator, bundle_hot.amf_bytes, bundle_hot.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer m_tree_hot.deinit(allocator);

    var m_tree = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .gpu_prefill_mode = .tree64,
        .cold_slot_count = 32,
        .startup_canary = false,
    });
    defer m_tree.deinit(allocator);

    var m_wide_single = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .cold_slot_count = 32,
        .startup_canary = false,
    });
    defer m_wide_single.deinit(allocator);

    // Tight slot pool: `max_tree_nodes = 1, top_k = 4 => cold_min_slots = 4`, request `6` slots
    // while `M = 32` activates ~20 unique cold experts/layer -> guaranteed multi-window fallback!
    var m_wide_tight = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 1,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .cold_slot_count = 6,
        .startup_canary = false,
    });
    defer m_wide_tight.deinit(allocator);

    try std.testing.expect(!m_tree.usesWideGpuPrefill());
    try std.testing.expect(m_wide_single.usesWideGpuPrefill());
    try std.testing.expect(m_wide_tight.usesWideGpuPrefill());
    try std.testing.expectEqual(@as(u32, 6), m_wide_tight.cold_rt.?.slot_count);

    var prompt: [32]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % bundle.cfg.vocab_size);

    const t_hot = try m_wide_hot.prefillChunk(&prompt, 0, true);
    const t_tree_hot = try m_tree_hot.prefillChunk(&prompt, 0, true);
    const t_tree = try m_tree.prefillChunk(&prompt, 0, true);
    const t_wide = try m_wide_single.prefillChunk(&prompt, 0, true);
    const t_tight = try m_wide_tight.prefillChunk(&prompt, 0, true);

    try std.testing.expectEqual(t_hot, t_wide);
    try std.testing.expectEqual(t_tree_hot, t_tree);
    try std.testing.expectEqual(t_tree, t_wide);
    try std.testing.expectEqual(t_tree, t_tight);

    // Zero leaked pins after both wide prefill paths.
    try std.testing.expect(!m_wide_single.cold_rt.?.pending_frame_pins);
    try std.testing.expect(!m_wide_tight.cold_rt.?.pending_frame_pins);
    try std.testing.expectEqual(@as(usize, 0), m_wide_single.cold_rt.?.expert_cache.pinned_slot_count);
    try std.testing.expectEqual(@as(usize, 0), m_wide_tight.cold_rt.?.expert_cache.pinned_slot_count);

    const v = bundle.cfg.vocab_size;
    var f_hot: [128]f32 = undefined;
    var f_tree_hot: [128]f32 = undefined;
    var f_tree: [128]f32 = undefined;
    var f_wide: [128]f32 = undefined;
    var f_tight: [128]f32 = undefined;
    const l_hot = m_wide_hot.readLastLogitsF16();
    const l_tree_hot = m_tree_hot.readLastLogitsF16();
    const l_tree = m_tree.readLastLogitsF16();
    const l_wide = m_wide_single.readLastLogitsF16();
    const l_tight = m_wide_tight.readLastLogitsF16();
    for (0..v) |i| {
        f_hot[i] = @floatCast(l_hot[i]);
        f_tree_hot[i] = @floatCast(l_tree_hot[i]);
        f_tree[i] = @floatCast(l_tree[i]);
        f_wide[i] = @floatCast(l_wide[i]);
        f_tight[i] = @floatCast(l_tight[i]);
        // Single-window and multi-window cold wide prefill are bit-identical!
        try std.testing.expectEqual(@as(u16, @bitCast(l_wide[i])), @as(u16, @bitCast(l_tight[i])));
    }
    try std.testing.expect(cosSimF32(f_tree_hot[0..v], f_tree[0..v]) >= 0.9999);
    try std.testing.expect(cosSimF32(f_hot[0..v], f_wide[0..v]) >= 0.9999);
    try std.testing.expect(cosSimF32(f_tree[0..v], f_wide[0..v]) >= 0.9999);
    try std.testing.expect(cosSimF32(f_tree[0..v], f_tight[0..v]) >= 0.9999);

    // Follow-up decode steps stay aligned across all three models.
    var cur = t_tree;
    for (0..2) |s| {
        const pos: u32 = @intCast(prompt.len + s);
        const dt = try m_tree.stepDecode(cur, pos);
        const dw = try m_wide_single.stepDecode(cur, pos);
        const dq = try m_wide_tight.stepDecode(cur, pos);
        try std.testing.expectEqual(dt, dw);
        try std.testing.expectEqual(dt, dq);
        cur = dt;
    }
}

test "Wave 2 P5.4 + P3.2: verifySingleAndCommit bit-exact parity vs verifyTree(M=1) + commitTreeKv" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "wave2_p54_single_commit");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try synth_fixtures_mod.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 128,
        .moe_inter = 64,
        .shared_inter = 64,
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 4,
        .max_loops = 1,
        .use_q4_experts = true,
        .tmp_dir = tmp_dir,
    });
    defer {
        if (bundle.amf_file_path) |p| removeTestFile(p);
        bundle.deinit(allocator);
    }

    var m_ref = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .cold_slot_count = 16,
        .enable_feature_taps = true,
        .enable_dflare_taps = true,
        .startup_canary = false,
    });
    defer m_ref.deinit(allocator);

    var m_fast = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .cold_slot_count = 16,
        .enable_feature_taps = true,
        .enable_dflare_taps = true,
        .startup_canary = false,
    });
    defer m_fast.deinit(allocator);

    const prompt = [_]u32{ 4, 15, 29, 42, 63, 77, 91, 105 };
    const t0_ref = try m_ref.prefillChunk(&prompt, 0, true);
    const t0_fast = try m_fast.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(t0_ref, t0_fast);

    m_fast.resetLoopIsolationStats();
    var cur = t0_ref;
    for (0..4) |s| {
        const pos: u32 = @intCast(prompt.len + s);
        const vr_ref = try m_ref.verifyTree(&.{cur}, &.{pos}, &.{1}, pos);
        try m_ref.commitTreeKv(pos, &.{0});

        const vr_fast = try m_fast.verifySingleAndCommit(cur, pos);

        try std.testing.expectEqual(vr_ref.num_nodes, vr_fast.num_nodes);
        try std.testing.expectEqual(vr_ref.argmax_tokens[0], vr_fast.argmax_tokens[0]);
        for (vr_ref.logits_f16, vr_fast.logits_f16) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        try std.testing.expectEqual(m_ref.seq_len, m_fast.seq_len);
        try std.testing.expectEqual(m_ref.mrope_next_pos, m_fast.mrope_next_pos);
        try std.testing.expectEqual(m_ref.token_history[pos], m_fast.token_history[pos]);
        try std.testing.expectEqual(m_ref.dflare_ctx_hist_len, m_fast.dflare_ctx_hist_len);

        // Verify feature taps match bit-identically.
        for (m_ref.readTopHiddenF16(1), m_fast.readTopHiddenF16(1)) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        for (m_ref.readAuxConcatF16(1), m_fast.readAuxConcatF16(1)) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }

        // Verify committed GDN state `S_t` matches bit-identically across all 3 GDN layers!
        const ga_ref = &(m_ref.gdn_arena.?);
        const ga_fast = &(m_fast.gdn_arena.?);
        for (0..3) |gi| {
            const off_r: usize = @intCast(try ga_ref.committedOffset(@intCast(gi)));
            const off_f: usize = @intCast(try ga_fast.committedOffset(@intCast(gi)));
            const sz: usize = ga_ref.layer_state_elems * @sizeOf(f32);
            const b_ref = m_ref.scratch_arena.bytes()[off_r .. off_r + sz];
            const b_fast = m_fast.scratch_arena.bytes()[off_f .. off_f + sz];
            try std.testing.expectEqualSlices(u8, b_ref, b_fast);
        }

        cur = vr_fast.argmax_tokens[0];
    }

    // Confirm in-place `m=1` GDN final commits executed.
    try std.testing.expect(m_fast.loopIsolationStats().gdn_final_commits >= 12);

    // Subsequent `stepDecode` token + logits match bit-identically!
    const next_pos: u32 = @intCast(prompt.len + 4);
    const tok_ref = try m_ref.stepDecode(cur, next_pos);
    const tok_fast = try m_fast.stepDecode(cur, next_pos);
    try std.testing.expectEqual(tok_ref, tok_fast);
    for (m_ref.readLastLogitsF16(), m_fast.readLastLogitsF16()) |a, b| {
        try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
    }
}

test "Wave 2 P2.1 + P3.1: multi-class Q3+Q4+Q6 cold ExpertSlotPool reduces wired bytes with bit-exact decode & tight wide prefill" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "wave2_p21_multiclass");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // `h = 256, moe_inter = 256` produces 3 distinct 16 KiB-aligned cold expert triple sizes:
    //   Q3_affine: 96 KiB (6 pages), Q4_affine: 144 KiB (9 pages), Q6_affine: 192 KiB (12 pages)!
    var b_hot = try synth_fixtures_mod.buildSynthQwen4Bundle(allocator, .{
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
        .cold_experts_per_layer = 0,
        .max_loops = 1,
        .mixed_q3_q4_q6_experts = true,
    });
    defer b_hot.deinit(allocator);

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
        if (b_cold.amf_file_path) |p| removeTestFile(p);
        b_cold.deinit(allocator);
    }

    var m_hot = try GraphModel.loadFromBytes(allocator, b_hot.amf_bytes, b_hot.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 4,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .startup_canary = false,
    });
    defer m_hot.deinit(allocator);

    var m_cold = try GraphModel.loadFromFile(allocator, b_cold.amf_file_path.?, b_cold.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 4,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .cold_slot_count = 36,
        .startup_canary = false,
    });
    defer m_cold.deinit(allocator);

    // Also test a tight 3-class pool (8 slots < 10 cold experts/layer) forcing heterogeneous sub-windowing!
    var m_cold_tight = try GraphModel.loadFromFile(allocator, b_cold.amf_file_path.?, b_cold.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 1,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .cold_slot_count = 8,
        .startup_canary = false,
    });
    defer m_cold_tight.deinit(allocator);

    const crt = m_cold.cold_rt.?;
    try std.testing.expect(crt.pool.is_multi_class);
    try std.testing.expectEqual(@as(u8, 3), crt.pool.class_count);
    try std.testing.expect(crt.pool.class_specs[0].slot_bytes < crt.pool.class_specs[1].slot_bytes);
    try std.testing.expect(crt.pool.class_specs[1].slot_bytes < crt.pool.class_specs[2].slot_bytes);
    try std.testing.expect(crt.pool.class_specs[2].num_slots <= 16);
    // Multi-class pool uses strictly fewer wired bytes than uniform worst-case Q6 sizing!
    const uniform_q6_bytes = @as(usize, crt.slot_count) * crt.pool.class_specs[2].slot_bytes;
    try std.testing.expect(crt.pool.backing.len < uniform_q6_bytes);

    var prompt: [32]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7 + 5) % b_hot.cfg.vocab_size);

    const t_hot = try m_hot.prefillChunk(&prompt, 0, true);
    const t_cold = try m_cold.prefillChunk(&prompt, 0, true);
    const t_tight = try m_cold_tight.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(t_hot, t_cold);
    try std.testing.expectEqual(t_hot, t_tight);

    var cur = t_hot;
    for (0..3) |s| {
        const pos: u32 = @intCast(prompt.len + s);
        const dh = try m_hot.stepDecode(cur, pos);
        const dc = try m_cold.stepDecode(cur, pos);
        const dt = try m_cold_tight.stepDecode(cur, pos);
        try std.testing.expectEqual(dh, dc);
        try std.testing.expectEqual(dh, dt);
        for (m_hot.readLastLogitsF16(), m_cold.readLastLogitsF16()) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        for (m_hot.readLastLogitsF16(), m_cold_tight.readLastLogitsF16()) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        cur = dh;
    }

    try std.testing.expect(!crt.pending_frame_pins);
    try std.testing.expectEqual(@as(usize, 0), crt.expert_cache.pinned_slot_count);
    try std.testing.expect(!m_cold_tight.cold_rt.?.pending_frame_pins);
    try std.testing.expectEqual(@as(usize, 0), m_cold_tight.cold_rt.?.expert_cache.pinned_slot_count);
}

test "M9.14 GraphLoadOptions dflare_ctx_hist_cap=2048 default and nl=40 is_qwen4_exp canonical [19,23,27,31,35] taps" {
    const default_opts: model_types_mod.GraphLoadOptions = .{};
    try std.testing.expectEqual(@as(u32, 2048), default_opts.dflare_ctx_hist_cap);

    const qwen4_cfg: GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .ffn_kind = .moe_swiglu,
            .residual_kind = .gated_4branch,
            .residual_branches = 4,
            .memory_lookup_kind = .ple_ngram,
        },
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .is_qwen4_exp = true,
    };

    var out_taps: [dflare_dfly.MAX_TARGET_TAPS]u16 = @splat(0);
    // Plain decode MUST NOT auto-enable DFlare taps on `is_qwen4_exp` (0 MiB overhead).
    const plain_n = try loader_mod.resolveDFlareTargetLayers(qwen4_cfg, .{}, &out_taps);
    try std.testing.expectEqual(@as(usize, 0), plain_n);

    // Enabling taps without explicit `dflare_target_layers` picks canonical `[19, 23, 27, 31, 35]`.
    const qwen4_n = try loader_mod.resolveDFlareTargetLayers(qwen4_cfg, .{ .enable_dflare_taps = true }, &out_taps);
    try std.testing.expectEqual(@as(usize, 5), qwen4_n);
    try std.testing.expectEqualSlices(u16, &[_]u16{ 19, 23, 27, 31, 35 }, out_taps[0..qwen4_n]);

    // Explicit `dflare_target_layers` overrides the canonical fallback.
    const explicit_layers = [_]u16{ 2, 10, 20 };
    const custom_n = try loader_mod.resolveDFlareTargetLayers(qwen4_cfg, .{
        .enable_dflare_taps = true,
        .dflare_target_layers = &explicit_layers,
    }, &out_taps);
    try std.testing.expectEqual(@as(usize, 3), custom_n);
    try std.testing.expectEqualSlices(u16, &explicit_layers, out_taps[0..custom_n]);
}

fn buildSynthQwen4HcDFlareAmf(allocator: std.mem.Allocator, hc_mixer_norm_val: f32) !struct { cfg: GraphConfig, bytes: []u8 } {
    const n_layers: u32 = 4;
    const h: u32 = 64;
    const vocab: u32 = 32;
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 32;
    const q_dim: u32 = n_heads * head_dim;
    const kv_dim: u32 = n_kv * head_dim;
    const dense_inter: u32 = 64;
    const hc_lr: u32 = 16;

    const layer_attns = try allocator.alloc(AttentionKind, n_layers);
    @memset(layer_attns, .gqa_full);

    const cfg: GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .dense_swiglu,
            .has_shared_expert = false,
            .residual_kind = .gated_4branch,
            .residual_branches = 4,
            .memory_lookup_kind = .none,
            .loop_schedule = .{
                .mode = .single_pass,
                .start_layer = 0,
                .end_layer = n_layers,
                .max_loops = 1,
            },
        },
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .intermediate_size = dense_inter,
        .hc_lowrank = hc_lr,
        .is_qwen4_exp = true,
        .rmsnorm_unit_offset = true,
    };

    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            dt: amf.DType,
            layer: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = amf.NO_EXPERT,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
            });
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 91401, vocab * h, 0.25));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.hc_norm.weight", .norm, .bf16, amf.NO_LAYER, .{ 4 * h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, 4 * h, hc_mixer_norm_val));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_dn", .dense, .f16, amf.NO_LAYER, .{ hc_lr, 4 * h, 0, 0 }, 2, try fillDeterministicF16(allocator, 91402, hc_lr * 4 * h, 0.08));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_up", .dense, .f16, amf.NO_LAYER, .{ 4 * h, hc_lr, 0, 0 }, 2, try fillDeterministicF16(allocator, 91403, 4 * h * hc_lr, 0.08));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .dense, .f16, amf.NO_LAYER, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 91404, vocab * h, 0.14));

    var nbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 92000 + l * 100;
        for ([_][]const u8{ "attn_hc", "mlp_hc" }, 0..) |sub, si| {
            const s0 = sb + si * 10;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.hc_norm.weight", .{ l, sub }), .norm, .bf16, @intCast(l), .{ 4 * h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, s0 + 0, 4 * h, 0.2));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_dn", .{ l, sub }), .dense, .f16, @intCast(l), .{ hc_lr, 4 * h, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 1, hc_lr * 4 * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_up", .{ l, sub }), .dense, .f16, @intCast(l), .{ 4 * h, hc_lr, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 2, 4 * h * hc_lr, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.blk_inj", .{ l, sub }), .dense, .f16, @intCast(l), .{ 4, 4 * h, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 3, 4 * 4 * h, 0.08));
        }

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, .f16, @intCast(l), .{ q_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 30, q_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, .f16, @intCast(l), .{ kv_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 31, kv_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, .f16, @intCast(l), .{ kv_dim, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 32, kv_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .f16, @intCast(l), .{ h, q_dim, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 33, h * q_dim, 0.08));

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj", .{l}), .dense, .f16, @intCast(l), .{ dense_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 40, dense_inter * h, 0.07));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj", .{l}), .dense, .f16, @intCast(l), .{ dense_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 41, dense_inter * h, 0.07));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj", .{l}), .dense, .f16, @intCast(l), .{ h, dense_inter, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 42, h * dense_inter, 0.07));
    }

    const bytes = try buildTestAmf(allocator, "test-m914-qwen4-hc-taps", blobs.items);
    return .{ .cfg = cfg, .bytes = bytes };
}

test "M9.14 Qwen4 HC pre-attention tap_l+1 capture parity across prefill, stepDecode, verifyTree+commitTreeKv, and nl-1 fallback" {
    const allocator = std.testing.allocator;
    var base_b = try buildSynthQwen4HcDFlareAmf(allocator, 0.5);
    defer {
        allocator.free(base_b.bytes);
        base_b.cfg.deinit(allocator);
    }
    var alt_mixer_b = try buildSynthQwen4HcDFlareAmf(allocator, 3.0);
    defer {
        allocator.free(alt_mixer_b.bytes);
        alt_mixer_b.cfg.deinit(allocator);
    }

    // `tap_l = 0` -> pre-attn `layers[1].attn_hc`, `tap_l = 2` -> pre-attn `layers[3].attn_hc`,
    // `tap_l = 3 == nl - 1` -> post-layer `qwen4_hc_mixer` fallback.
    const tap_layers = [_]u16{ 0, 2, 3 };
    const h: usize = base_b.cfg.hidden_size;

    var m_wide = try GraphModel.loadFromBytes(allocator, base_b.bytes, base_b.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .wide,
        .dflare_target_layers = &tap_layers,
        .startup_canary = false,
    });
    defer m_wide.deinit(allocator);

    var m_serial = try GraphModel.loadFromBytes(allocator, base_b.bytes, base_b.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .tree64,
        .dflare_target_layers = &tap_layers,
        .startup_canary = false,
    });
    defer m_serial.deinit(allocator);

    var m_alt_mixer = try GraphModel.loadFromBytes(allocator, alt_mixer_b.bytes, alt_mixer_b.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .wide,
        .dflare_target_layers = &tap_layers,
        .startup_canary = false,
    });
    defer m_alt_mixer.deinit(allocator);

    var m_nocap = try GraphModel.loadFromBytes(allocator, base_b.bytes, base_b.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .wide,
        .dflare_target_layers = &tap_layers,
        .dflare_ctx_hist_cap = 0,
        .startup_canary = false,
    });
    defer m_nocap.deinit(allocator);

    try std.testing.expect(m_wide.has_qwen4_hc);
    try std.testing.expect(m_wide.qwen4_hc_mixer != null);
    try std.testing.expect(m_wide.dflareGpuTargetTaps() != null);
    try std.testing.expect(m_wide.dflareGpuContextHistory() != null);
    try std.testing.expectEqual(@as(u32, 64), m_wide.dflareGpuContextHistory().?.cap);
    try std.testing.expect(!m_nocap.hasDFlareCtxHistory());
    try std.testing.expect(m_nocap.dflareGpuTargetTaps() != null);

    // 1. Prefill parity: wide prefill vs serial token-by-token prefill/stepDecode + `m_nocap` last-token tap.
    const prompt = [_]u32{ 2, 5, 9, 14, 19, 27 };
    const t_wide = try m_wide.prefillChunk(&prompt, 0, true);
    const t_nocap = try m_nocap.prefillChunk(&prompt, 0, true);
    _ = try m_alt_mixer.prefillChunk(&prompt, 0, true);
    var t_ser: u32 = 0;
    for (prompt, 0..) |tok, pi| {
        if (pi + 1 < prompt.len) {
            try m_serial.prefillToken(tok, @intCast(pi));
        } else {
            t_ser = try m_serial.stepDecode(tok, @intCast(pi));
        }
    }
    try std.testing.expectEqual(t_ser, t_wide);
    try std.testing.expectEqual(t_ser, t_nocap);
    try std.testing.expectEqual(@as(u32, prompt.len), m_wide.dflare_ctx_hist_len);
    try std.testing.expectEqual(@as(u32, prompt.len), m_serial.dflare_ctx_hist_len);

    var tap_w: [64]f32 = undefined;
    var tap_s: [64]f32 = undefined;
    var tap_a: [64]f32 = undefined;
    for (0..prompt.len) |pos_u| {
        const pos: u32 = @intCast(pos_u);
        for (0..tap_layers.len) |slot| {
            try std.testing.expect(m_wide.readDFlareCtxTapF32(pos, slot, &tap_w));
            try std.testing.expect(m_serial.readDFlareCtxTapF32(pos, slot, &tap_s));
            try std.testing.expect(m_alt_mixer.readDFlareCtxTapF32(pos, slot, &tap_a));
            var max_ws: f32 = 0.0;
            var max_wa: f32 = 0.0;
            var norm_sq: f32 = 0.0;
            for (0..h) |d| {
                try std.testing.expect(std.math.isFinite(tap_w[d]));
                norm_sq += tap_w[d] * tap_w[d];
                max_ws = @max(max_ws, @abs(tap_w[d] - tap_s[d]));
                max_wa = @max(max_wa, @abs(tap_w[d] - tap_a[d]));
            }
            try std.testing.expect(norm_sq > 0.0);
            try std.testing.expect(max_ws < 2e-2);
            if (slot < 2) {
                // Slots 0 & 1 (`tap_l = 0, 2`) capture `layers[1].attn_hc` & `layers[3].attn_hc`,
                // completely independent of terminal `hc_mixer`!
                try std.testing.expectEqual(@as(f32, 0.0), max_wa);
            } else {
                // Slot 2 (`tap_l = 3 == nl - 1`) uses the `qwen4_hc_mixer` fallback and MUST differ!
                try std.testing.expect(max_wa > 1e-2);
            }
        }
    }

    // Last-token tap (`dflareTargetTaps()`) after prefill matches across `m_wide`, `m_serial`, and `m_nocap`.
    const wtaps = m_wide.dflareTargetTaps();
    const ntaps = m_nocap.dflareTargetTaps();
    try std.testing.expectEqual(@as(usize, 3), wtaps.len);
    try std.testing.expectEqual(@as(usize, 3), ntaps.len);
    for (0..3) |slot| {
        for (0..h) |d| {
            try std.testing.expectApproxEqAbs(wtaps[slot][d], ntaps[slot][d], 1e-6);
        }
    }

    // 2. Branching `verifyTree` + `commitTreeKv` vs serial `stepDecode` tap parity!
    const base_pos: u32 = @intCast(prompt.len);
    const vocab = base_b.cfg.vocab_size;
    const tree_toks = [_]u32{ t_ser, (t_ser + 3) % vocab, (t_ser + 7) % vocab, (t_ser + 11) % vocab };
    const tree_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2, base_pos + 1 };
    const tree_masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1001 }; // accept branch A: 0 -> 1 -> 2
    _ = try m_wide.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    try m_wide.commitTreeKv(base_pos, &.{ 0, 1, 2 });
    _ = try m_alt_mixer.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    try m_alt_mixer.commitTreeKv(base_pos, &.{ 0, 1, 2 });

    for (0..3) |step_i| {
        _ = try m_serial.stepDecode(tree_toks[step_i], base_pos + @as(u32, @intCast(step_i)));
    }
    try std.testing.expectEqual(base_pos + 3, m_wide.dflare_ctx_hist_len);
    try std.testing.expectEqual(base_pos + 3, m_serial.dflare_ctx_hist_len);

    for (0..3) |step_i| {
        const pos = base_pos + @as(u32, @intCast(step_i));
        for (0..tap_layers.len) |slot| {
            try std.testing.expect(m_wide.readDFlareCtxTapF32(pos, slot, &tap_w));
            try std.testing.expect(m_serial.readDFlareCtxTapF32(pos, slot, &tap_s));
            try std.testing.expect(m_alt_mixer.readDFlareCtxTapF32(pos, slot, &tap_a));
            var max_ws: f32 = 0.0;
            var max_wa: f32 = 0.0;
            for (0..h) |d| {
                max_ws = @max(max_ws, @abs(tap_w[d] - tap_s[d]));
                max_wa = @max(max_wa, @abs(tap_w[d] - tap_a[d]));
            }
            try std.testing.expect(max_ws < 2e-2);
            if (slot < 2) {
                try std.testing.expectEqual(@as(f32, 0.0), max_wa);
            } else {
                try std.testing.expect(max_wa > 1e-2);
            }
        }
    }

    // 3. `verifySingleAndCommit` + subsequent `stepDecode` tap parity!
    const next_in = (t_ser + 13) % vocab;
    _ = try m_wide.verifySingleAndCommit(next_in, base_pos + 3);
    _ = try m_serial.stepDecode(next_in, base_pos + 3);
    try std.testing.expectEqual(base_pos + 4, m_wide.dflare_ctx_hist_len);
    for (0..tap_layers.len) |slot| {
        try std.testing.expect(m_wide.readDFlareCtxTapF32(base_pos + 3, slot, &tap_w));
        try std.testing.expect(m_serial.readDFlareCtxTapF32(base_pos + 3, slot, &tap_s));
        for (0..h) |d| {
            try std.testing.expect(@abs(tap_w[d] - tap_s[d]) < 2e-2);
            try std.testing.expectApproxEqAbs(tap_w[d], m_wide.dflareTargetTaps()[slot][d], 1e-6);
        }
    }
}

fn m915CosineSimF16(a: []const f16, b: []const f16) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const fa: f64 = @floatCast(av);
        const fb: f64 = @floatCast(bv);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    if (na == 0.0 and nb == 0.0) return 1.0;
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn m915CosineSimF32(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const fa: f64 = @floatCast(av);
        const fb: f64 = @floatCast(bv);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    if (na == 0.0 and nb == 0.0) return 1.0;
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn buildSynthM915Qwen4Bundle(
    allocator: std.mem.Allocator,
    tmp_dir: []const u8,
    tag: []const u8,
    use_q4: bool,
) !struct {
    cfg: GraphConfig,
    amf_path: [:0]u8,
    ple_path: [:0]u8,
    fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
        self.cfg.deinit(alloc);
        removeTestFile(self.amf_path);
        alloc.free(self.amf_path);
        removeTestFile(self.ple_path);
        alloc.free(self.ple_path);
    }
} {
    const n_layers: u32 = 4; // 3:1 GDN:QSA (L0,L1,L2 = GDN, L3 = QSA)
    const h: u32 = 64; // 4*H = 256, H % 8 == 0, (4*H) % 64 == 0
    const vocab: u32 = 64;
    const hc_lr: u32 = 64; // R % 64 == 0 for Q4_AFFINE g=64 Stage 2
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 32;
    const q_dim: u32 = n_heads * head_dim; // 64
    const kv_dim: u32 = n_kv * head_dim; // 32
    const gdn_kh: u32 = 2;
    const gdn_vh: u32 = 2;
    const gdn_kd: u32 = 32;
    const gdn_vd: u32 = 32;
    const gdn_qk: u32 = gdn_kh * gdn_kd; // 64
    const gdn_v: u32 = gdn_vh * gdn_vd; // 64
    const num_experts: u32 = 4;
    const top_k: u32 = 2;
    const moe_inter: u32 = 64;
    const sh_inter: u32 = 64;
    const ple_num_heads: u32 = 2;
    const ple_shard_dim: u32 = 32;
    const ple_in_dim: u32 = ple_num_heads * ple_shard_dim;
    const ple_rows: u64 = 64;
    const idx_n_heads: u32 = 2;
    const idx_head_dim: u32 = 16;

    const layer_attns = try allocator.alloc(AttentionKind, n_layers);
    layer_attns[0] = .gated_deltanet;
    layer_attns[1] = .gated_deltanet;
    layer_attns[2] = .gated_deltanet;
    layer_attns[3] = .qsa_sparse;

    const cfg: GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .moe_swiglu,
            .has_shared_expert = true,
            .residual_kind = .gated_4branch,
            .residual_branches = 4,
            .memory_lookup_kind = .ple_ngram,
            .loop_schedule = .{
                .mode = .single_pass,
                .start_layer = 0,
                .end_layer = n_layers,
                .max_loops = 1,
            },
        },
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .moe_intermediate_size = moe_inter,
        .shared_expert_intermediate_size = sh_inter,
        .num_experts = num_experts,
        .num_experts_per_tok = top_k,
        .norm_topk_prob = true,
        .linear_num_key_heads = gdn_kh,
        .linear_num_value_heads = gdn_vh,
        .linear_key_head_dim = gdn_kd,
        .linear_value_head_dim = gdn_vd,
        .linear_conv_kernel_dim = 4,
        .qsa_block_size = 4,
        .qsa_top_k_blocks = 4,
        .qsa_idx_compress_ratio = 4,
        .qsa_idx_budget = 16,
        .mrope_section = hybrid.MropeSection.text1d(head_dim),
        .hc_lowrank = hc_lr,
        .is_qwen4_exp = true,
        .rmsnorm_unit_offset = true,
        .gdn_output_gate_sigmoid = true,
        .ple_num_rows = ple_rows,
        .ple_embed_dim = ple_shard_dim,
        .ple_ngram_order = 3,
        .ple_num_shards = 1,
        .ple_number_of_conv_states = 1,
    };

    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            dt: amf.DType,
            layer: u16,
            expert_id: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
            data_bytes_override: u64,
            params_offset: u64,
            params_bytes: u64,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
                .data_bytes_override = data_bytes_override,
                .params_offset = params_offset,
                .params_bytes = params_bytes,
            });
        }
    }.call;

    const addLinear = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            layer: u16,
            expert_id: u16,
            n_out: u32,
            k_in: u32,
            seed: u64,
            amp: f32,
            q4_mode: bool,
        ) !void {
            if (q4_mode) {
                const q = try fillDeterministicQ4(alloc, seed, n_out, k_in, amp);
                try addBlob(alloc, list, names, nm, kind, .q4_affine, layer, expert_id, .{ n_out, k_in, 0, 0 }, 2, q.bytes, q.data_bytes, q.params_offset, q.params_bytes);
            } else {
                const raw = try fillDeterministicBf16(alloc, seed, @as(usize, n_out) * k_in, amp);
                try addBlob(alloc, list, names, nm, kind, .bf16, layer, expert_id, .{ n_out, k_in, 0, 0 }, 2, raw, 0, 0, 0);
            }
        }
    }.call;

    const packU64AsU32Pairs = struct {
        fn call(alloc: std.mem.Allocator, vals: []const u64) ![]u8 {
            const out = try alloc.alloc(u8, vals.len * 8);
            for (vals, 0..) |v, i| {
                std.mem.writeInt(u32, out[i * 8 + 0 ..][0..4], @truncate(v), .little);
                std.mem.writeInt(u32, out[i * 8 + 4 ..][0..4], @truncate(v >> 32), .little);
            }
            return out;
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, 91501, vocab * h, 0.25), 0, 0, 0);
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.hc_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 91502, 4 * h, 0.2), 0, 0, 0);
    try addLinear(allocator, &blobs, &owned_names, "hc_mixer.in_mix_dn", .dense, amf.NO_LAYER, amf.NO_EXPERT, hc_lr, 4 * h, 91503, 0.08, use_q4);
    try addLinear(allocator, &blobs, &owned_names, "hc_mixer.in_mix_up", .dense, amf.NO_LAYER, amf.NO_EXPERT, 4 * h, hc_lr, 91504, 0.08, use_q4);
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, 91505, vocab * h, 0.16), 0, 0, 0);

    var nbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 93000 + l * 200;
        for ([_][]const u8{ "attn_hc", "mlp_hc" }, 0..) |sub, si| {
            const s0 = sb + si * 10;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.hc_norm.weight", .{ l, sub }), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, s0 + 0, 4 * h, 0.2), 0, 0, 0);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_dn", .{ l, sub }), .dense, @intCast(l), amf.NO_EXPERT, hc_lr, 4 * h, s0 + 1, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_up", .{ l, sub }), .dense, @intCast(l), amf.NO_EXPERT, 4 * h, hc_lr, s0 + 2, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.blk_inj", .{ l, sub }), .dense, @intCast(l), amf.NO_EXPERT, 4, 4 * h, s0 + 3, 0.08, use_q4);
        }

        // Layer 1 PLE (`layers.1.ple.*`, matching live Qwen4 `ple_layer_ids = [2]`).
        if (l == 1) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.key_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, ple_in_dim, 0, 0 }, 2, try fillDeterministicBf16(allocator, sb + 20, 4 * h * ple_in_dim, 0.08), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.value_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, ple_in_dim, 0, 0 }, 2, try fillDeterministicBf16(allocator, sb + 21, h * ple_in_dim, 0.08), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_key.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, 4 * h, 1.0), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_query.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, 4 * h, 1.0), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_conv.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, 4 * h, 1.0), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.conv1d.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 3, 0, 0 }, 2, try fillDeterministicBf16(allocator, sb + 22, 4 * h * 3, 0.1), 0, 0, 0);
            const lmult = [_]u64{ 1315423911, 2654435761, 2246822519 };
            const noff = [_]u64{ 0, 32 };
            const nvoc = [_]u64{ 32, 32 };
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.layer_mult", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 3, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &lmult), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.ngram_offsets", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 2, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &noff), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.ngram_vocabs", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 2, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &nvoc), 0, 0, 0);
        }

        if (layer_attns[l] == .gated_deltanet) {
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.q_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, gdn_qk, h, sb + 30, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.k_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, gdn_qk, h, sb + 31, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.v_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, gdn_v, h, sb + 32, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.g_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, gdn_v, h, sb + 33, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.o_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, h, gdn_v, sb + 34, 0.08, use_q4);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.a_proj.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sb + 35, gdn_vh * h, 0.08), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.b_proj.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sb + 36, gdn_vh * h, 0.08), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.A_log", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sb + 37, gdn_vh, -1.0, 0.0), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.dt_bias", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sb + 38, gdn_vh, -0.2, 0.2), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.conv1d.weight", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ 2 * gdn_qk + gdn_v, 4, 0, 0 }, 2, try fillDeterministicF32(allocator, sb + 39, (2 * gdn_qk + gdn_v) * 4, -0.2, 0.2), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vd, 0, 0, 0 }, 1, try fillConstantBf16(allocator, gdn_vd, 1.0), 0, 0, 0);
        } else {
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, q_dim, h, sb + 40, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, kv_dim, h, sb + 41, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, kv_dim, h, sb + 42, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_gate_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, q_dim, h, sb + 43, 0.08, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, @intCast(l), amf.NO_EXPERT, h, q_dim, sb + 44, 0.08, use_q4);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, head_dim, 1.0), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, head_dim, 1.0), 0, 0, 0);
            // Real-HF QSA indexer (`layers.{l}.attn.idx.*`).
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.qk_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ (idx_n_heads + 1) * idx_head_dim, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sb + 45, (idx_n_heads + 1) * idx_head_dim * h, 0.08), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.q_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ idx_head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, idx_head_dim, 1.0), 0, 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.k_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ idx_head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, idx_head_dim, 1.0), 0, 0, 0);
        }

        // MoE router + shared expert + routed experts.
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}), .router, .bf16, @intCast(l), amf.NO_EXPERT, .{ num_experts, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sb + 60, num_experts * h, 0.16), 0, 0, 0);
        try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.gate_proj", .{l}), .shared_expert, @intCast(l), amf.NO_EXPERT, sh_inter, h, sb + 61, 0.06, use_q4);
        try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.up_proj", .{l}), .shared_expert, @intCast(l), amf.NO_EXPERT, sh_inter, h, sb + 62, 0.06, use_q4);
        try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.down_proj", .{l}), .shared_expert, @intCast(l), amf.NO_EXPERT, h, sh_inter, sb + 63, 0.06, use_q4);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert_gate.weight", .{l}), .shared_expert, .bf16, @intCast(l), amf.NO_EXPERT, .{ 1, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sb + 64, h, 0.1), 0, 0, 0);
        for (0..num_experts) |e| {
            const es = sb * 100 + e * 7;
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), .hot_expert, @intCast(l), @intCast(e), moe_inter, h, es + 1, 0.06, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), .hot_expert, @intCast(l), @intCast(e), moe_inter, h, es + 2, 0.06, use_q4);
            try addLinear(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, @intCast(l), @intCast(e), h, moe_inter, es + 3, 0.06, use_q4);
        }
    }

    const amf_bytes = try buildTestAmf(allocator, "test-m915-qwen4-fusion", blobs.items);
    defer allocator.free(amf_bytes);
    const amf_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}_model.amf", .{ tmp_dir, tag }, 0);
    errdefer allocator.free(amf_path);
    try writeBytesFile(amf_path, amf_bytes);

    var pblobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
    var pnames: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (pblobs.items) |b| allocator.free(b.bytes);
        pblobs.deinit(allocator);
        for (pnames.items) |n| allocator.free(n);
        pnames.deinit(allocator);
    }
    try addBlob(allocator, &pblobs, &pnames, "ple.layers.1.weight", .sparse_table, .bf16, 1, amf.NO_EXPERT, .{ @intCast(ple_rows), ple_shard_dim, 0, 0 }, 2, try fillDeterministicBf16(allocator, 99151, @intCast(ple_rows * ple_shard_dim), 0.14), 0, 0, 0);
    const pbytes = try buildTestAmf(allocator, "test-m915-ple-shard", pblobs.items);
    defer allocator.free(pbytes);
    const ple_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}_ple.amf", .{ tmp_dir, tag }, 0);
    errdefer allocator.free(ple_path);
    try writeBytesFile(ple_path, pbytes);

    return .{ .cfg = cfg, .amf_path = amf_path, .ple_path = ple_path };
}

fn runM915Qwen4ParitySuite(
    allocator: std.mem.Allocator,
    tmp_dir: []const u8,
    tag: []const u8,
    use_q4: bool,
    g18_qkv_gemm_min_m: u32,
) !void {
    var bundle = try buildSynthM915Qwen4Bundle(allocator, tmp_dir, tag, use_q4);
    defer bundle.deinit(allocator);

    const ple_paths = [_][:0]const u8{bundle.ple_path};
    const tap_layers = [_]u16{ 0, 1, 2, 3 };
    const h: usize = bundle.cfg.hidden_size;
    const vocab: usize = bundle.cfg.vocab_size;

    var m_fused = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .dflare_target_layers = &tap_layers,
        .dflare_ctx_hist_cap = 64,
        .enable_g18_fusion = true,
        .g18_qkv_gemm_min_m = g18_qkv_gemm_min_m,
        .startup_canary = false,
    });
    defer m_fused.deinit(allocator);

    var m_ref = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .dflare_target_layers = &tap_layers,
        .dflare_ctx_hist_cap = 64,
        .enable_g18_fusion = false,
        .g18_qkv_gemm_min_m = g18_qkv_gemm_min_m,
        .startup_canary = false,
    });
    defer m_ref.deinit(allocator);

    // Structural invariants: Qwen4 HC + Layer-1 PLE + QSA real indexer + q_gate_proj.
    try std.testing.expect(m_fused.has_qwen4_hc);
    try std.testing.expect(m_fused.has_qwen4_ple);
    try std.testing.expect(m_fused.has_qsa_real_idx);
    try std.testing.expect(m_fused.qwen4_hc_mixer != null);
    try std.testing.expect(m_fused.layers[1].qwen4_ple != null);
    try std.testing.expect(m_fused.layers[3].attn.qsa.q_gate_proj != null);

    var tap_f: [64]f32 = undefined;
    var tap_r: [64]f32 = undefined;

    // (a1) Wide prefill M = 16 (exercises `encodeQwen4HcPostNorm` in-place + quad GEMV batch / wide GEMM).
    const prompt16 = [_]u32{ 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46 };
    const t16_f = try m_fused.prefillChunk(&prompt16, 0, true);
    const t16_r = try m_ref.prefillChunk(&prompt16, 0, true);
    try std.testing.expectEqual(t16_r, t16_f);
    try std.testing.expect(!m_fused.wp_qwen4_hc_scratch.pending_post);
    try std.testing.expectEqual(@as(u1, 0), m_fused.wp_qwen4_hc_scratch.stream_parity);
    try std.testing.expectEqual(@as(u1, 0), m_fused.wp_qwen4_hc_scratch.inj_parity);
    const l16_f = m_fused.readLastLogitsF16()[0..vocab];
    const l16_r = m_ref.readLastLogitsF16()[0..vocab];
    try m94ExpectAllFiniteF16(l16_f);
    try m94ExpectAllFiniteF16(l16_r);
    try std.testing.expect(m915CosineSimF16(l16_f, l16_r) >= 0.999999);

    const hs4_16_f = m_fused.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    const hs4_16_r = m_ref.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    try std.testing.expect(m915CosineSimF32(hs4_16_f, hs4_16_r) >= 0.999999);

    for (0..prompt16.len) |p| {
        for (0..tap_layers.len) |slot| {
            try std.testing.expect(m_fused.readDFlareCtxTapF32(@intCast(p), slot, &tap_f));
            try std.testing.expect(m_ref.readDFlareCtxTapF32(@intCast(p), slot, &tap_r));
            try std.testing.expect(m915CosineSimF32(tap_f[0..h], tap_r[0..h]) >= 0.999999);
        }
    }

    // (a2) Small prefill M = 5 on positions [16..21) (exercises wide-path ping-pong `Stage1_batch + Stage2_batch`
    //      + Layer-1 PLE flush on `stream_alt_bind` + `activeStreamHost()`).
    const prompt5 = [_]u32{ 5, 11, 17, 23, 29 };
    const t5_f = try m_fused.prefillChunk(&prompt5, 16, true);
    const t5_r = try m_ref.prefillChunk(&prompt5, 16, true);
    try std.testing.expectEqual(t5_r, t5_f);
    try std.testing.expect(!m_fused.wp_qwen4_hc_scratch.pending_post);
    // 4 layers + L1 PLE flush + L3 tap_l==3 `hc_mixer` => odd number of ping-pong post flips -> `stream_parity == 1`.
    try std.testing.expectEqual(@as(u1, 1), m_fused.wp_qwen4_hc_scratch.stream_parity);
    try std.testing.expectEqual(@as(u1, 0), m_ref.wp_qwen4_hc_scratch.stream_parity);
    const l5_f = m_fused.readLastLogitsF16()[0..vocab];
    const l5_r = m_ref.readLastLogitsF16()[0..vocab];
    try m94ExpectAllFiniteF16(l5_f);
    try std.testing.expect(m915CosineSimF16(l5_f, l5_r) >= 0.999999);

    const hs4_5_f = m_fused.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    const hs4_5_r = m_ref.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    try std.testing.expect(m915CosineSimF32(hs4_5_f, hs4_5_r) >= 0.999999);

    for (16..21) |p| {
        for (0..tap_layers.len) |slot| {
            try std.testing.expect(m_fused.readDFlareCtxTapF32(@intCast(p), slot, &tap_f));
            try std.testing.expect(m_ref.readDFlareCtxTapF32(@intCast(p), slot, &tap_r));
            try std.testing.expect(m915CosineSimF32(tap_f[0..h], tap_r[0..h]) >= 0.999999);
        }
    }

    // (b) Multi-step `stepDecode` (M = 1): exercises `Stage1_gemv + Stage2_gemv`, `encodeFusedQuadGemv`,
    //     Layer-0 deferred post flush BEFORE `commitEarlyFrameBeforePle` at Layer 1, and PLE on `stream_alt_bind`.
    var next_tok: u32 = t5_r;
    const early_before = m_fused.decode_phase_timings.early_ple_frame_commits;
    for (0..3) |si| {
        const pos: u32 = 21 + @as(u32, @intCast(si));
        const df = try m_fused.stepDecode(next_tok, pos);
        const dr = try m_ref.stepDecode(next_tok, pos);
        try std.testing.expectEqual(dr, df);
        try std.testing.expect(!m_fused.qwen4_hc_scratch.pending_post);
        try std.testing.expectEqual(@as(u1, 1), m_fused.qwen4_hc_scratch.stream_parity);
        try std.testing.expectEqual(@as(u1, 0), m_ref.qwen4_hc_scratch.stream_parity);
        const lf = m_fused.readLogitsF16()[0..vocab];
        const lr = m_ref.readLogitsF16()[0..vocab];
        try m94ExpectAllFiniteF16(lf);
        try std.testing.expect(m915CosineSimF16(lf, lr) >= 0.999999);

        const hs4_df = m_fused.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
        const hs4_dr = m_ref.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
        try std.testing.expect(m915CosineSimF32(hs4_df, hs4_dr) >= 0.999999);

        for (0..tap_layers.len) |slot| {
            try std.testing.expect(m_fused.readDFlareCtxTapF32(pos, slot, &tap_f));
            try std.testing.expect(m_ref.readDFlareCtxTapF32(pos, slot, &tap_r));
            try std.testing.expect(m915CosineSimF32(tap_f[0..h], tap_r[0..h]) >= 0.999999);
            try std.testing.expect(m915CosineSimF32(m_fused.dflareTargetTaps()[slot][0..h], m_ref.dflareTargetTaps()[slot][0..h]) >= 0.999999);
        }
        next_tok = dr;
    }
    try std.testing.expect(m_fused.decode_phase_timings.early_ple_frame_commits >= early_before + 3);

    // (c) Branching `verifyTree(M = 8)` + `commitTreeKv` + subsequent `stepDecode(M = 1)`.
    const base_pos: u32 = 24;
    const v_u32: u32 = @intCast(vocab);
    const tree_toks = [_]u32{
        next_tok,
        (next_tok + 3) % v_u32,
        (next_tok + 7) % v_u32,
        (next_tok + 11) % v_u32,
        (next_tok + 17) % v_u32,
        (next_tok + 23) % v_u32,
        (next_tok + 29) % v_u32,
        (next_tok + 31) % v_u32,
    };
    const tree_pos = [_]u32{
        base_pos,
        base_pos + 1,
        base_pos + 2,
        base_pos + 3,
        base_pos + 4,
        base_pos + 1,
        base_pos + 2,
        base_pos + 2,
    };
    // Branch A: 0->1->2->3->4, Branch B: 0->5->6, Branch C: 0->1->7.
    const tree_masks = [_]u64{
        0b00000001,
        0b00000011,
        0b00000111,
        0b00001111,
        0b00011111,
        0b00100001,
        0b01100001,
        0b10000011,
    };
    const vr_f = try m_fused.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    const vr_r = try m_ref.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    try std.testing.expect(!m_fused.qwen4_hc_scratch.pending_post);
    try std.testing.expectEqual(@as(u1, 1), m_fused.qwen4_hc_scratch.stream_parity);
    for (0..8) |nid| {
        const nf = vr_f.logits_f16[nid * vocab ..][0..vocab];
        const nr = vr_r.logits_f16[nid * vocab ..][0..vocab];
        try m94ExpectAllFiniteF16(nf);
        try std.testing.expectEqual(vr_r.argmax_tokens[nid], vr_f.argmax_tokens[nid]);
        try std.testing.expect(m915CosineSimF16(nf, nr) >= 0.999999);
    }
    const hs4_vf = m_fused.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    const hs4_vr = m_ref.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    try std.testing.expect(m915CosineSimF32(hs4_vf, hs4_vr) >= 0.999999);

    try m_fused.commitTreeKv(base_pos, &.{ 0, 1, 2, 3 });
    try m_ref.commitTreeKv(base_pos, &.{ 0, 1, 2, 3 });
    try std.testing.expectEqual(base_pos + 4, m_fused.dflare_ctx_hist_len);
    try std.testing.expectEqual(base_pos + 4, m_ref.dflare_ctx_hist_len);
    for (0..4) |ci| {
        const pos = base_pos + @as(u32, @intCast(ci));
        for (0..tap_layers.len) |slot| {
            try std.testing.expect(m_fused.readDFlareCtxTapF32(pos, slot, &tap_f));
            try std.testing.expect(m_ref.readDFlareCtxTapF32(pos, slot, &tap_r));
            try std.testing.expect(m915CosineSimF32(tap_f[0..h], tap_r[0..h]) >= 0.999999);
        }
    }
    for (0..tap_layers.len) |slot| {
        try std.testing.expect(m915CosineSimF32(m_fused.dflareTargetTaps()[slot][0..h], m_ref.dflareTargetTaps()[slot][0..h]) >= 0.999999);
    }

    // Post-commit `stepDecode(M = 1)` verifies committed GDN/QSA/PLE state parity.
    const post_in = vr_r.argmax_tokens[3];
    const post_f = try m_fused.stepDecode(post_in, base_pos + 4);
    const post_r = try m_ref.stepDecode(post_in, base_pos + 4);
    try std.testing.expectEqual(post_r, post_f);
    try std.testing.expect(m915CosineSimF16(m_fused.readLogitsF16()[0..vocab], m_ref.readLogitsF16()[0..vocab]) >= 0.999999);
    const hs4_pf = m_fused.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    const hs4_pr = m_ref.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    try std.testing.expect(m915CosineSimF32(hs4_pf, hs4_pr) >= 0.999999);
}

test "M9.15 G31 G18: Qwen4 HC ping-pong + quad GDN/QSA fusion parity (Q4_AFFINE g=64, PLE L1, DFlash2 taps, prefill/decode/verifyTree/R=2)" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m915_q4");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }
    try runM915Qwen4ParitySuite(allocator, tmp_dir, "q4", true, 64);

    // Also verify looped `R = 2` (exercises 2-way GDN `(q_proj, g_proj)` in `loop_step >= 1`).
    var bundle_r2 = try buildSynthM915Qwen4Bundle(allocator, tmp_dir, "q4_r2", true);
    defer bundle_r2.deinit(allocator);
    const ple_paths = [_][:0]const u8{bundle_r2.ple_path};
    const vocab: usize = bundle_r2.cfg.vocab_size;

    var m_f = try GraphModel.loadFromFile(allocator, bundle_r2.amf_path, bundle_r2.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .max_loops_override = 2,
        .enable_g18_fusion = true,
        .startup_canary = false,
    });
    defer m_f.deinit(allocator);

    var m_r = try GraphModel.loadFromFile(allocator, bundle_r2.amf_path, bundle_r2.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .max_loops_override = 2,
        .enable_g18_fusion = false,
        .startup_canary = false,
    });
    defer m_r.deinit(allocator);

    const prompt = [_]u32{ 2, 8, 14, 20, 26 };
    const tp_f = try m_f.prefillChunk(&prompt, 0, true);
    const tp_r = try m_r.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(tp_r, tp_f);
    try std.testing.expect(m915CosineSimF16(m_f.readLastLogitsF16()[0..vocab], m_r.readLastLogitsF16()[0..vocab]) >= 0.999999);

    const td_f = try m_f.stepDecode(tp_r, @intCast(prompt.len));
    const td_r = try m_r.stepDecode(tp_r, @intCast(prompt.len));
    try std.testing.expectEqual(td_r, td_f);
    try std.testing.expect(m915CosineSimF16(m_f.readLogitsF16()[0..vocab], m_r.readLogitsF16()[0..vocab]) >= 0.999999);
}

test "M9.15 G31 G18: Qwen4 HC ping-pong + quad GDN/QSA fusion parity (BF16, wide quad GEMM M=16, PLE L1, DFlash2 taps)" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m915_bf16");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }
    // `g18_qkv_gemm_min_m = 16` exercises `encodeFusedQuadGemm` (`64x64` MMA) on `prefill(M = 16)` as well!
    try runM915Qwen4ParitySuite(allocator, tmp_dir, "bf16", false, 16);
}

test "M9.17: Qwen4 pre-hc_mixer 4-stream accepted_top_hc capture across wide prefill, verifyTree/commitFeatureTaps, and verifySingleAndCommit (G18 ON == OFF)" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m917_hc_tap");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }
    var bundle = try buildSynthM915Qwen4Bundle(allocator, tmp_dir, "q4_m917", true);
    defer bundle.deinit(allocator);

    const ple_paths = [_][:0]const u8{bundle.ple_path};
    const tap_layers = [_]u16{ 0, 1, 2, 3 };
    const h: usize = bundle.cfg.hidden_size;
    const hc_h: usize = 4 * h;
    const vocab: usize = bundle.cfg.vocab_size;

    var m_fused = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .dflare_target_layers = &tap_layers,
        .dflare_ctx_hist_cap = 64,
        .enable_feature_taps = true,
        .aux_layer_ids = .{ 1, 2, 2 },
        .enable_g18_fusion = true,
        .startup_canary = false,
    });
    defer m_fused.deinit(allocator);

    var m_ref = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .dflare_target_layers = &tap_layers,
        .dflare_ctx_hist_cap = 64,
        .enable_feature_taps = true,
        .aux_layer_ids = .{ 1, 2, 2 },
        .enable_g18_fusion = false,
        .startup_canary = false,
    });
    defer m_ref.deinit(allocator);

    try std.testing.expect(m_fused.has_qwen4_hc and m_ref.has_qwen4_hc);
    try std.testing.expect(m_fused.accepted_top_hc_host.len >= 16 * hc_h);
    try std.testing.expect(m_ref.accepted_top_hc_host.len >= 16 * hc_h);

    // 1. Wide prefill M = 16 (`ami_qwen4_hc_post_norm` in-place path when G18 ON).
    const prompt16 = [_]u32{ 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46 };
    const t16_f = try m_fused.prefillChunkWithOptions(&prompt16, 0, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    const t16_r = try m_ref.prefillChunkWithOptions(&prompt16, 0, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    try std.testing.expectEqual(t16_r, t16_f);
    try std.testing.expect(!m_fused.wp_qwen4_hc_scratch.pending_post);

    for (0..prompt16.len) |r| {
        const f_row = m_fused.accepted_top_hc_host[r * hc_h ..][0..hc_h];
        const r_row = m_ref.accepted_top_hc_host[r * hc_h ..][0..hc_h];
        try m94ExpectAllFiniteF16(f_row);
        try std.testing.expect(m915CosineSimF16(f_row, r_row) >= 0.999999);
        try std.testing.expect(m915CosineSimF16(
            m_fused.accepted_top_host[r * h ..][0..h],
            m_ref.accepted_top_host[r * h ..][0..h],
        ) >= 0.999999);
    }
    // Last prefill row must match `lastFourStreamHiddenF32()` AND preserve distinct streams.
    const hs4_16 = m_fused.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    var last16_f32: [4 * 64]f32 = undefined;
    for (0..hc_h) |d| last16_f32[d] = @floatCast(m_fused.accepted_top_hc_host[(prompt16.len - 1) * hc_h + d]);
    try std.testing.expect(m915CosineSimF32(last16_f32[0..hc_h], hs4_16[0..hc_h]) >= 0.999999);
    // Verify streams 0 and 1 are distinct (not collapsed post-hc_mixer copies).
    var stream_diff: f32 = 0.0;
    for (0..h) |d| stream_diff += @abs(last16_f32[d] - last16_f32[h + d]);
    try std.testing.expect(stream_diff > 1e-3);

    // 2. Wide prefill M = 5 (ping-pong `Stage1_batch + Stage2_batch`, `stream_parity == 1` on fused vs `0` on ref).
    const prompt5 = [_]u32{ 5, 11, 17, 23, 29 };
    const t5_f = try m_fused.prefillChunkWithOptions(&prompt5, 16, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    const t5_r = try m_ref.prefillChunkWithOptions(&prompt5, 16, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    try std.testing.expectEqual(t5_r, t5_f);
    try std.testing.expectEqual(@as(u1, 1), m_fused.wp_qwen4_hc_scratch.stream_parity);
    try std.testing.expectEqual(@as(u1, 0), m_ref.wp_qwen4_hc_scratch.stream_parity);
    for (0..prompt5.len) |r| {
        const f_row = m_fused.accepted_top_hc_host[r * hc_h ..][0..hc_h];
        const r_row = m_ref.accepted_top_hc_host[r * hc_h ..][0..hc_h];
        try std.testing.expect(m915CosineSimF16(f_row, r_row) >= 0.999999);
    }

    // 3. Branching `verifyTree(M = 8)` + `commitTreeKv` on non-contiguous branch `&.{ 0, 5, 6 }`.
    const base_pos: u32 = 21;
    const v_u32: u32 = @intCast(vocab);
    const tree_toks = [_]u32{
        t5_r,
        (t5_r + 3) % v_u32,
        (t5_r + 7) % v_u32,
        (t5_r + 11) % v_u32,
        (t5_r + 17) % v_u32,
        (t5_r + 23) % v_u32,
        (t5_r + 29) % v_u32,
        (t5_r + 31) % v_u32,
    };
    const tree_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2, base_pos + 3, base_pos + 4, base_pos + 1, base_pos + 2, base_pos + 2 };
    const tree_masks = [_]u64{ 0b00000001, 0b00000011, 0b00000111, 0b00001111, 0b00011111, 0b00100001, 0b01100001, 0b10000011 };
    const vr_f = try m_fused.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    const vr_r = try m_ref.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    try std.testing.expectEqual(@as(u1, 1), m_fused.qwen4_hc_scratch.stream_parity);
    try std.testing.expectEqual(@as(u1, 0), m_ref.qwen4_hc_scratch.stream_parity);

    // Snapshot pre-commit active streams for accepted nodes {0, 5, 6}.
    const acc_nodes = [_]u16{ 0, 5, 6 };
    var snap_ref: [3 * 4 * 64]f16 = undefined;
    for (acc_nodes, 0..) |nid, i| {
        @memcpy(
            snap_ref[i * hc_h ..][0..hc_h],
            m_ref.qwen4_hc_scratch.activeStreamHost()[@as(usize, nid) * hc_h ..][0..hc_h],
        );
    }

    try m_fused.commitTreeKv(base_pos, &acc_nodes);
    try m_ref.commitTreeKv(base_pos, &acc_nodes);
    for (0..acc_nodes.len) |i| {
        const f_row = m_fused.accepted_top_hc_host[i * hc_h ..][0..hc_h];
        const r_row = m_ref.accepted_top_hc_host[i * hc_h ..][0..hc_h];
        const exp_row = snap_ref[i * hc_h ..][0..hc_h];
        try std.testing.expect(m915CosineSimF16(f_row, r_row) >= 0.999999);
        try std.testing.expect(m915CosineSimF16(f_row, exp_row) >= 0.999999);
        try std.testing.expect(m915CosineSimF16(
            m_fused.accepted_top_host[i * h ..][0..h],
            m_ref.accepted_top_host[i * h ..][0..h],
        ) >= 0.999999);
    }

    // 4. Single-token `verifySingleAndCommit(tok, pos)` path.
    const next_tok = vr_r.argmax_tokens[6];
    try std.testing.expectEqual(next_tok, vr_f.argmax_tokens[6]);
    const sv_f = try m_fused.verifySingleAndCommit(next_tok, base_pos + 3);
    const sv_r = try m_ref.verifySingleAndCommit(next_tok, base_pos + 3);
    try std.testing.expectEqual(sv_r.argmax_tokens[0], sv_f.argmax_tokens[0]);
    try std.testing.expect(!m_fused.qwen4_hc_scratch.pending_post);
    const single_f = m_fused.accepted_top_hc_host[0..hc_h];
    const single_r = m_ref.accepted_top_hc_host[0..hc_h];
    try std.testing.expect(m915CosineSimF16(single_f, single_r) >= 0.999999);
    const hs4_sv = m_fused.lastFourStreamHiddenF32() orelse return error.TestUnexpectedResult;
    var sv_f32: [4 * 64]f32 = undefined;
    for (0..hc_h) |d| sv_f32[d] = @floatCast(single_f[d]);
    try std.testing.expect(m915CosineSimF32(sv_f32[0..hc_h], hs4_sv[0..hc_h]) >= 0.999999);
}

test "M9.20 DMTP: dual tap capture (accepted_top_hc + dflare_ctx_hist incl terminal nl-1) G18 ON == OFF parity and enable_aux_taps=false zero-aux-tap guarantee" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m920_dmtp_taps");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }
    var bundle = try buildSynthM915Qwen4Bundle(allocator, tmp_dir, "q4_m920", true);
    defer bundle.deinit(allocator);

    const ple_paths = [_][:0]const u8{bundle.ple_path};
    const tap_layers = [_]u16{ 0, 1, 2, 3 }; // includes terminal `layers.len - 1 == 3`
    const h: usize = bundle.cfg.hidden_size;
    const hc_h: usize = 4 * h;
    const vocab: usize = bundle.cfg.vocab_size;

    // Default `GraphLoadOptions.enable_aux_taps` must remain `true` so zero EAGLE-3 behavior changes.
    const default_opts: model_types_mod.GraphLoadOptions = .{};
    try std.testing.expect(default_opts.enable_aux_taps);

    // 1) DMTP config with G18 ON (`enable_feature_taps=true, enable_aux_taps=false, enable_dflare_taps=true`).
    var m_fused = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .enable_dflare_taps = true,
        .dflare_target_layers = &tap_layers,
        .dflare_ctx_hist_cap = 64,
        .enable_feature_taps = true,
        .enable_aux_taps = false,
        .aux_layer_ids = .{ 1, 2, 3 }, // includes terminal layer too — all must be skipped!
        .enable_g18_fusion = true,
        .startup_canary = false,
    });
    defer m_fused.deinit(allocator);

    // 2) DMTP config with G18 OFF (`--no-g18-fusion`).
    var m_ref = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .enable_dflare_taps = true,
        .dflare_target_layers = &tap_layers,
        .dflare_ctx_hist_cap = 64,
        .enable_feature_taps = true,
        .enable_aux_taps = false,
        .aux_layer_ids = .{ 1, 2, 3 },
        .enable_g18_fusion = false,
        .startup_canary = false,
    });
    defer m_ref.deinit(allocator);

    // 3) Control model with `enable_aux_taps = true` (G18 OFF) to prove aux taps ARE populated when enabled
    //    and that `enable_aux_taps = false` yields bit-identical `dflare_ctx_hist` & `accepted_top_hc` vs `true`.
    var m_aux_on = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .ple_paths = &ple_paths,
        .enable_dflare_taps = true,
        .dflare_target_layers = &tap_layers,
        .dflare_ctx_hist_cap = 64,
        .enable_feature_taps = true,
        .enable_aux_taps = true,
        .aux_layer_ids = .{ 1, 2, 2 },
        .enable_g18_fusion = false,
        .startup_canary = false,
    });
    defer m_aux_on.deinit(allocator);

    try std.testing.expect(m_fused.has_qwen4_hc and !m_fused.enable_aux_taps);
    try std.testing.expect(m_ref.has_qwen4_hc and !m_ref.enable_aux_taps);
    try std.testing.expect(m_aux_on.has_qwen4_hc and m_aux_on.enable_aux_taps);

    // Fill `accepted_aux_host` and `aux_tree` with a sentinel so ANY GPU aux tap write is detected immediately.
    const aux_sentinel: f16 = @floatCast(3.25);
    const aux_tree_elems: usize = @as(usize, m_fused.max_tree_nodes) * 3 * h;
    const fused_aux_tree: []f16 = @alignCast(std.mem.bytesAsSlice(f16, m_fused.scratch_arena.bytes()[@intCast(m_fused.aux_tree_base_off)..][0 .. aux_tree_elems * @sizeOf(f16)]));
    const ref_aux_tree: []f16 = @alignCast(std.mem.bytesAsSlice(f16, m_ref.scratch_arena.bytes()[@intCast(m_ref.aux_tree_base_off)..][0 .. aux_tree_elems * @sizeOf(f16)]));
    @memset(m_fused.accepted_aux_host, aux_sentinel);
    @memset(m_ref.accepted_aux_host, aux_sentinel);
    @memset(fused_aux_tree, aux_sentinel);
    @memset(ref_aux_tree, aux_sentinel);
    @memset(m_aux_on.accepted_aux_host, aux_sentinel);

    const expectAuxUntouched = struct {
        fn check(slice: []const f16, expected: f16) !void {
            const exp_bits: u16 = @bitCast(expected);
            for (slice) |v| {
                try std.testing.expectEqual(exp_bits, @as(u16, @bitCast(v)));
            }
        }
    }.check;

    const ringSlice = struct {
        fn get(m: *const GraphModel, pos: u32, slot: usize) []const f16 {
            const hh: usize = m.config.hidden_size;
            const taps_n: usize = m.dflare_tap_count;
            const total_elems: usize = @as(usize, m.dflare_ctx_hist_cap) * taps_n * hh;
            const ring_bytes = m.scratch_arena.bytes()[@intCast(m.dflare_ctx_hist_off)..][0 .. total_elems * @sizeOf(f16)];
            const ring_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, ring_bytes));
            const ring_pos: usize = @intCast(pos % m.dflare_ctx_hist_cap);
            return ring_f16[(ring_pos * taps_n + slot) * hh ..][0..hh];
        }
    }.get;

    // --- Stage A: Wide prefill M = 16 (`ami_qwen4_hc_post_norm` in-place G18 path) ---
    const prompt16 = [_]u32{ 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46 };
    const t16_f = try m_fused.prefillChunkWithOptions(&prompt16, 0, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    const t16_r = try m_ref.prefillChunkWithOptions(&prompt16, 0, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    const t16_a = try m_aux_on.prefillChunkWithOptions(&prompt16, 0, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    try std.testing.expectEqual(t16_r, t16_f);
    try std.testing.expectEqual(t16_r, t16_a);
    try std.testing.expect(!m_fused.wp_qwen4_hc_scratch.pending_post);
    try std.testing.expectEqual(@as(u32, prompt16.len), m_fused.dflare_ctx_hist_len);
    try std.testing.expectEqual(@as(u32, prompt16.len), m_ref.dflare_ctx_hist_len);

    // Zero EAGLE-3 aux writes when `enable_aux_taps == false`; non-sentinel writes when `true`.
    try expectAuxUntouched(m_fused.accepted_aux_host, aux_sentinel);
    try expectAuxUntouched(m_ref.accepted_aux_host, aux_sentinel);
    try expectAuxUntouched(fused_aux_tree, aux_sentinel);
    try expectAuxUntouched(ref_aux_tree, aux_sentinel);
    var aux_on_changed: usize = 0;
    for (m_aux_on.accepted_aux_host[0 .. prompt16.len * 3 * h]) |v| {
        if (@as(u16, @bitCast(v)) != @as(u16, @bitCast(aux_sentinel))) aux_on_changed += 1;
    }
    try std.testing.expect(aux_on_changed > 0);

    for (0..prompt16.len) |r| {
        const pos: u32 = @intCast(r);
        // `accepted_top_hc` G18 ON vs OFF parity + bit-identical `enable_aux_taps=false` vs `true` (G18 OFF).
        try std.testing.expect(m915CosineSimF16(m_fused.accepted_top_hc_host[r * hc_h ..][0..hc_h], m_ref.accepted_top_hc_host[r * hc_h ..][0..hc_h]) >= 0.999999);
        try std.testing.expectEqualSlices(f16, m_ref.accepted_top_hc_host[r * hc_h ..][0..hc_h], m_aux_on.accepted_top_hc_host[r * hc_h ..][0..hc_h]);
        // All 4 `dflare_ctx_hist` slots `{0, 1, 2, 3}` (incl. terminal `3 == layers.len - 1`).
        for (0..tap_layers.len) |slot| {
            const rf = ringSlice(&m_fused, pos, slot);
            const rr = ringSlice(&m_ref, pos, slot);
            const ra = ringSlice(&m_aux_on, pos, slot);
            try m94ExpectAllFiniteF16(rf);
            try std.testing.expect(m915CosineSimF16(rf, rr) >= 0.999999);
            try std.testing.expectEqualSlices(f16, rr, ra);
        }
        // Terminal tap `slot = 3` (`tap_l == layers.len - 1`) MUST be bit-identical to post-`hc_mixer` `accepted_top_host`!
        try std.testing.expectEqualSlices(f16, m_fused.accepted_top_host[r * h ..][0..h], ringSlice(&m_fused, pos, 3));
        try std.testing.expectEqualSlices(f16, m_ref.accepted_top_host[r * h ..][0..h], ringSlice(&m_ref, pos, 3));
    }

    // --- Stage B: Wide prefill M = 5 (ping-pong `Stage1_batch + Stage2_batch` G18 path) ---
    const prompt5 = [_]u32{ 5, 11, 17, 23, 29 };
    const t5_f = try m_fused.prefillChunkWithOptions(&prompt5, 16, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    const t5_r = try m_ref.prefillChunkWithOptions(&prompt5, 16, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    const t5_a = try m_aux_on.prefillChunkWithOptions(&prompt5, 16, .{ .compute_logits = true, .preserve_all_top_hidden = true });
    try std.testing.expectEqual(t5_r, t5_f);
    try std.testing.expectEqual(t5_r, t5_a);
    try std.testing.expect(!m_fused.wp_qwen4_hc_scratch.pending_post);
    try std.testing.expectEqual(@as(u1, 1), m_fused.wp_qwen4_hc_scratch.stream_parity);
    try std.testing.expectEqual(@as(u1, 0), m_ref.wp_qwen4_hc_scratch.stream_parity);

    for (0..prompt5.len) |r| {
        const pos: u32 = 16 + @as(u32, @intCast(r));
        try std.testing.expect(m915CosineSimF16(m_fused.accepted_top_hc_host[r * hc_h ..][0..hc_h], m_ref.accepted_top_hc_host[r * hc_h ..][0..hc_h]) >= 0.999999);
        try std.testing.expectEqualSlices(f16, m_ref.accepted_top_hc_host[r * hc_h ..][0..hc_h], m_aux_on.accepted_top_hc_host[r * hc_h ..][0..hc_h]);
        for (0..tap_layers.len) |slot| {
            const rf = ringSlice(&m_fused, pos, slot);
            const rr = ringSlice(&m_ref, pos, slot);
            const ra = ringSlice(&m_aux_on, pos, slot);
            try std.testing.expect(m915CosineSimF16(rf, rr) >= 0.999999);
            try std.testing.expectEqualSlices(f16, rr, ra);
        }
        try std.testing.expectEqualSlices(f16, m_fused.accepted_top_host[r * h ..][0..h], ringSlice(&m_fused, pos, 3));
    }

    // --- Stage C: Branching `verifyTree(M = 8)` + `commitTreeKv` on `{0, 5, 6}` ---
    const base_pos: u32 = 21;
    const v_u32: u32 = @intCast(vocab);
    const tree_toks = [_]u32{
        t5_r,
        (t5_r + 3) % v_u32,
        (t5_r + 7) % v_u32,
        (t5_r + 11) % v_u32,
        (t5_r + 17) % v_u32,
        (t5_r + 23) % v_u32,
        (t5_r + 29) % v_u32,
        (t5_r + 31) % v_u32,
    };
    const tree_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2, base_pos + 3, base_pos + 4, base_pos + 1, base_pos + 2, base_pos + 2 };
    const tree_masks = [_]u64{ 0b00000001, 0b00000011, 0b00000111, 0b00001111, 0b00011111, 0b00100001, 0b01100001, 0b10000011 };
    const vr_f = try m_fused.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    const vr_r = try m_ref.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    const vr_a = try m_aux_on.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    try std.testing.expectEqualSlices(u32, vr_r.argmax_tokens, vr_f.argmax_tokens);
    try std.testing.expectEqualSlices(u32, vr_r.argmax_tokens, vr_a.argmax_tokens);
    try std.testing.expect(!m_fused.qwen4_hc_scratch.pending_post);
    try std.testing.expectEqual(@as(u1, 1), m_fused.qwen4_hc_scratch.stream_parity);
    try std.testing.expectEqual(@as(u1, 0), m_ref.qwen4_hc_scratch.stream_parity);

    const acc_nodes = [_]u16{ 0, 5, 6 };
    try m_fused.commitTreeKv(base_pos, &acc_nodes);
    try m_ref.commitTreeKv(base_pos, &acc_nodes);
    try m_aux_on.commitTreeKv(base_pos, &acc_nodes);
    try std.testing.expectEqual(base_pos + 3, m_fused.dflare_ctx_hist_len);
    try std.testing.expectEqual(base_pos + 3, m_ref.dflare_ctx_hist_len);

    for (0..acc_nodes.len) |i| {
        const pos: u32 = base_pos + @as(u32, @intCast(i));
        try std.testing.expect(m915CosineSimF16(m_fused.accepted_top_hc_host[i * hc_h ..][0..hc_h], m_ref.accepted_top_hc_host[i * hc_h ..][0..hc_h]) >= 0.999999);
        try std.testing.expectEqualSlices(f16, m_ref.accepted_top_hc_host[i * hc_h ..][0..hc_h], m_aux_on.accepted_top_hc_host[i * hc_h ..][0..hc_h]);
        for (0..tap_layers.len) |slot| {
            const rf = ringSlice(&m_fused, pos, slot);
            const rr = ringSlice(&m_ref, pos, slot);
            const ra = ringSlice(&m_aux_on, pos, slot);
            try std.testing.expect(m915CosineSimF16(rf, rr) >= 0.999999);
            try std.testing.expectEqualSlices(f16, rr, ra);
        }
        try std.testing.expectEqualSlices(f16, m_fused.accepted_top_host[i * h ..][0..h], ringSlice(&m_fused, pos, 3));
        try std.testing.expectEqualSlices(f16, m_ref.accepted_top_host[i * h ..][0..h], ringSlice(&m_ref, pos, 3));
    }

    // --- Stage D: `verifySingleAndCommit` + `stepDecode` dual-tap parity & zero aux writes ---
    const next_tok = vr_r.argmax_tokens[6];
    const sv_f = try m_fused.verifySingleAndCommit(next_tok, base_pos + 3);
    const sv_r = try m_ref.verifySingleAndCommit(next_tok, base_pos + 3);
    const sv_a = try m_aux_on.verifySingleAndCommit(next_tok, base_pos + 3);
    try std.testing.expectEqual(sv_r.argmax_tokens[0], sv_f.argmax_tokens[0]);
    try std.testing.expectEqual(sv_r.argmax_tokens[0], sv_a.argmax_tokens[0]);
    try std.testing.expect(!m_fused.qwen4_hc_scratch.pending_post);
    try std.testing.expect(m915CosineSimF16(m_fused.accepted_top_hc_host[0..hc_h], m_ref.accepted_top_hc_host[0..hc_h]) >= 0.999999);
    try std.testing.expectEqualSlices(f16, m_ref.accepted_top_hc_host[0..hc_h], m_aux_on.accepted_top_hc_host[0..hc_h]);
    try std.testing.expectEqualSlices(f16, m_fused.accepted_top_host[0..h], ringSlice(&m_fused, base_pos + 3, 3));
    for (0..tap_layers.len) |slot| {
        try std.testing.expect(m915CosineSimF16(ringSlice(&m_fused, base_pos + 3, slot), ringSlice(&m_ref, base_pos + 3, slot)) >= 0.999999);
        try std.testing.expectEqualSlices(f16, ringSlice(&m_ref, base_pos + 3, slot), ringSlice(&m_aux_on, base_pos + 3, slot));
    }

    const dec_tok = sv_r.argmax_tokens[0];
    const df = try m_fused.stepDecode(dec_tok, base_pos + 4);
    const dr = try m_ref.stepDecode(dec_tok, base_pos + 4);
    const da = try m_aux_on.stepDecode(dec_tok, base_pos + 4);
    try std.testing.expectEqual(dr, df);
    try std.testing.expectEqual(dr, da);
    try std.testing.expect(!m_fused.qwen4_hc_scratch.pending_post);
    try std.testing.expect(m915CosineSimF16(m_fused.accepted_top_hc_host[0..hc_h], m_ref.accepted_top_hc_host[0..hc_h]) >= 0.999999);
    try std.testing.expectEqualSlices(f16, m_ref.accepted_top_hc_host[0..hc_h], m_aux_on.accepted_top_hc_host[0..hc_h]);
    try std.testing.expectEqualSlices(f16, m_fused.accepted_top_host[0..h], ringSlice(&m_fused, base_pos + 4, 3));
    for (0..tap_layers.len) |slot| {
        try std.testing.expect(m915CosineSimF16(ringSlice(&m_fused, base_pos + 4, slot), ringSlice(&m_ref, base_pos + 4, slot)) >= 0.999999);
        try std.testing.expectEqualSlices(f16, ringSlice(&m_ref, base_pos + 4, slot), ringSlice(&m_aux_on, base_pos + 4, slot));
    }

    // Confirm zero EAGLE-3 aux writes occurred across ALL stages (prefill M=16/M=5, verifyTree/commitTreeKv, verifySingleAndCommit, stepDecode).
    try expectAuxUntouched(m_fused.accepted_aux_host, aux_sentinel);
    try expectAuxUntouched(m_ref.accepted_aux_host, aux_sentinel);
    try expectAuxUntouched(fused_aux_tree, aux_sentinel);
    try expectAuxUntouched(ref_aux_tree, aux_sentinel);
}

test "M9.20 DMTP: buildSynthDmtpBundle produces valid target + qwen4_exp_mtp + DFlash2-HC (BF16, Q4-linear, Q4-all) AMF bundles and JSON configs" {
    const allocator = std.testing.allocator;
    const cases = [_]struct {
        use_q4_dmtp: bool,
        use_q4_cb: bool,
        tag: []const u8,
    }{
        .{ .use_q4_dmtp = false, .use_q4_cb = false, .tag = "m920_synth_bf16" },
        .{ .use_q4_dmtp = true, .use_q4_cb = false, .tag = "m920_synth_q4lin" },
        .{ .use_q4_dmtp = true, .use_q4_cb = true, .tag = "m920_synth_q4all" },
    };

    for (cases) |tc| {
        const tmp_dir = try makeTestTempDir(allocator, tc.tag);
        defer {
            removeTestDir(allocator, tmp_dir);
            allocator.free(tmp_dir);
        }

        var b = try buildSynthDmtpBundle(allocator, .{
            .use_q4_dmtp = tc.use_q4_dmtp,
            .use_q4_codebooks = tc.use_q4_cb,
            .tmp_dir = tmp_dir,
        });
        defer b.deinit(allocator);

        // Verify on-disk sibling files exist when `tmp_dir` is set.
        try std.testing.expect(b.target.amf_file_path != null);
        try std.testing.expect(b.mtp_amf_path != null);
        try std.testing.expect(b.mtp_config_path != null);
        try std.testing.expect(b.dmtp_amf_path != null);
        try std.testing.expect(b.dmtp_config_path != null);

        // Verify valid JSON configs.
        var mtp_json = try std.json.parseFromSlice(std.json.Value, allocator, b.mtp_config_json, .{});
        defer mtp_json.deinit();
        try std.testing.expectEqualStrings("qwen4_exp", mtp_json.value.object.get("mtp_arch").?.string);

        var dmtp_json = try std.json.parseFromSlice(std.json.Value, allocator, b.dmtp_config_json, .{});
        defer dmtp_json.deinit();
        try std.testing.expectEqualStrings("post_next_hc_mix", dmtp_json.value.object.get("target_hidden_source").?.string);
        try std.testing.expectEqualStrings("consecutive", dmtp_json.value.object.get("mask_mode").?.string);
        try std.testing.expect(dmtp_json.value.object.get("use_hc").?.bool);
        try std.testing.expect(dmtp_json.value.object.get("mtp_t1_residual").?.bool);
        try std.testing.expect(!dmtp_json.value.object.get("mtp_t1_residual_norm_zero_centered_gamma").?.bool);

        // Verify `mtp.amf` parses cleanly and contains required `qwen4_exp_mtp` tensors + `__meta.config_json`.
        var mtp_parsed = try amf.Parsed.parseBytes(allocator, b.mtp_amf_bytes);
        defer mtp_parsed.deinit(allocator);
        try std.testing.expect(mtp_parsed.find("pre_fc_norm_hidden.weight") != null);
        try std.testing.expect(mtp_parsed.find("layers.0.attn_hc.in_mix_dn.weight") != null);
        try std.testing.expect(mtp_parsed.find("layers.0.attn_hc.blk_inj.weight") != null);
        try std.testing.expect(mtp_parsed.find("layers.0.self_attn.q_gate_proj.weight") != null);
        try std.testing.expect(mtp_parsed.find("hc_mixer.in_mix_dn.weight") != null);
        try std.testing.expect(mtp_parsed.find(amf.META_CONFIG_JSON) != null);

        // Verify `dmtp.amf` parses cleanly and enforces exact `#927 §4` tensor names & `canFuseQwen4Hc` dtype parity.
        var dmtp_parsed = try amf.Parsed.parseBytes(allocator, b.dmtp_amf_bytes);
        defer dmtp_parsed.deinit(allocator);
        const expected_lin_dt: amf.DType = if (tc.use_q4_dmtp) .q4_affine else .bf16;
        const expected_cb_dt: amf.DType = if (tc.use_q4_cb) .q4_affine else .bf16;

        const fc_e = dmtp_parsed.find("fc.weight") orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(expected_lin_dt, try fc_e.dataType());
        try std.testing.expect(dmtp_parsed.find("hidden_norm.weight") != null);
        try std.testing.expect(dmtp_parsed.find("hc_mixer.hc_norm.weight") != null);
        try std.testing.expect(dmtp_parsed.find("hc_mixer.in_mix_dn.weight") != null);
        try std.testing.expect(dmtp_parsed.find("hc_mixer.in_mix_up.weight") != null);
        try std.testing.expect(dmtp_parsed.find("mtp_prefix_conditioner.norm.weight") != null);
        try std.testing.expect(dmtp_parsed.find("mtp_prefix_conditioner.down_proj.weight") != null);
        try std.testing.expect(dmtp_parsed.find("mtp_prefix_conditioner.proj.weight") != null);
        try std.testing.expect(dmtp_parsed.find("candidate_selector.hidden_projection.weight") != null);
        const pred_cb = dmtp_parsed.find("candidate_selector.predecessor_codebook") orelse return error.TestUnexpectedResult;
        const succ_cb = dmtp_parsed.find("candidate_selector.successor_codebook") orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(expected_cb_dt, try pred_cb.dataType());
        try std.testing.expectEqual(expected_cb_dt, try succ_cb.dataType());
        try std.testing.expect(dmtp_parsed.find("layers.0.attn_conv.base_kernel") != null);
        try std.testing.expect(dmtp_parsed.find("layers.0.attn_conv.kernel_projection.weight") != null);
        try std.testing.expect(dmtp_parsed.find("layers.0.mlp_conv.base_kernel") != null);
        try std.testing.expect(dmtp_parsed.find("layers.0.mlp_conv.kernel_projection.weight") != null);
        try std.testing.expect(dmtp_parsed.find("layers.0.self_attn.output_gate_proj.weight") != null);
        const dn_e = dmtp_parsed.find("layers.0.attn_hc.in_mix_dn.weight") orelse return error.TestUnexpectedResult;
        const inj_e = dmtp_parsed.find("layers.0.attn_hc.blk_inj.weight") orelse return error.TestUnexpectedResult;
        // Critical `canFuseQwen4Hc` guard: `blk_inj` dtype MUST equal `in_mix_dn` dtype!
        try std.testing.expectEqual(try dn_e.dataType(), try inj_e.dataType());
        try std.testing.expectEqual(expected_lin_dt, try inj_e.dataType());
        try std.testing.expect(dmtp_parsed.find(amf.META_CONFIG_JSON) != null);

        // Verify target loads cleanly in DMTP dual-tap mode (`enable_feature_taps=true, enable_aux_taps=false, enable_dflare_taps=true`).
        if (!tc.use_q4_dmtp) {
            var gm = try GraphModel.loadFromBytes(allocator, b.target.amf_bytes, b.target.cfg, .{
                .max_seq_len = 64,
                .max_tree_nodes = 16,
                .gpu_prefill_mode = .wide,
                .enable_feature_taps = true,
                .enable_aux_taps = false,
                .enable_dflare_taps = true,
                .dflare_target_layers = &b.target_layer_ids,
                .dflare_ctx_hist_cap = 64,
                .enable_g18_fusion = true,
                .startup_canary = false,
            });
            defer gm.deinit(allocator);
            const tok0 = try gm.prefillChunk(&.{ 1, 2, 3, 4 }, 0, true);
            try std.testing.expect(tok0 < b.target.cfg.vocab_size);
            try std.testing.expect(!gm.wp_qwen4_hc_scratch.pending_post);
            try std.testing.expectEqual(@as(u32, 4), gm.dflare_ctx_hist_len);
        }
    }
}
