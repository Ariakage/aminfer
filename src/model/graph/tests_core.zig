//! Core `GraphModel` & `GraphBatchRuntime` unit tests (W9/W10 Qwen4, LoopLM, Step-LoRA, M6.5-M7.8, M9.5 W30 LoRA/DoRA).

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const dequant = @import("../../gpu/dequant.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const chip_profile_mod = @import("../../platform/chip_profile.zig");
const lora = @import("../lora.zig");
const vision_mod = @import("../../gpu/vision.zig");
const batch_sched = @import("../../runtime/batch_scheduler.zig");
const vmstat = @import("../../platform/vmstat.zig");
const rng_mod = @import("../../runtime/rng.zig");
const expert_parallel = @import("../../cluster/expert_parallel.zig");

const batch_runtime_mod = @import("batch_runtime.zig");
const config_mod = @import("config.zig");
const model_types_mod = @import("model_types.zig");
const synth_fixtures_mod = @import("synth_fixtures.zig");

const BackboneKind = config_mod.BackboneKind;
const ResidualKind = config_mod.ResidualKind;
const MemoryLookupKind = config_mod.MemoryLookupKind;
const GraphConfig = config_mod.GraphConfig;
const GraphModel = model_types_mod.GraphModel;
const LoadedCpuMoeStore = model_types_mod.LoadedCpuMoeStore;
const GraphBatchRuntime = batch_runtime_mod.GraphBatchRuntime;
const buildSynthQwen4TestBundle = synth_fixtures_mod.buildSynthQwen4TestBundle;
const buildSynthLoopDenseBundle = synth_fixtures_mod.buildSynthLoopDenseBundle;
const buildSynthLoopDenseTestBundle = synth_fixtures_mod.buildSynthLoopDenseTestBundle;
const writeBytesFile = synth_fixtures_mod.writeBytesFile;
const makeTestTempDir = synth_fixtures_mod.makeTestTempDir;
const removeTestFile = synth_fixtures_mod.removeTestFile;
const removeTestDir = synth_fixtures_mod.removeTestDir;
const evalLoopDenseCpuRef = synth_fixtures_mod.evalLoopDenseCpuRef;
const buildSynthDeepSeek41Bundle = synth_fixtures_mod.buildSynthDeepSeek41Bundle;
const buildSynthVisionTowerAmfBytes = synth_fixtures_mod.buildSynthVisionTowerAmfBytes;
const buildSynthInkling2LoopAmf = synth_fixtures_mod.buildSynthInkling2LoopAmf;
const fillDeterministicF32Slice = synth_fixtures_mod.fillDeterministicF32Slice;
test "W9+W10: tiny-qwen4 (3:1 GDN:QSA, 4-branch GR, shared MoE, PLE) prefill, decode & tree parity" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "tiny_qwen4");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var b = try buildSynthQwen4TestBundle(allocator, 16, 4, 0, 1, 1, tmp_dir);
    defer {
        b.cfg.deinit(allocator);
        allocator.free(b.amf_bytes);
        if (b.amf_file_path) |p| {
            removeTestFile(p);
            allocator.free(p);
        }
        for (b.ple_paths) |p| {
            removeTestFile(p);
            allocator.free(p);
        }
        allocator.free(b.ple_paths);
    }

    var ple_const = try allocator.alloc([:0]const u8, b.ple_paths.len);
    defer allocator.free(ple_const);
    for (b.ple_paths, 0..) |p, i| ple_const[i] = p;

    var serial_model = try GraphModel.loadFromBytes(allocator, b.amf_bytes, b.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .ple_paths = ple_const,
    });
    defer serial_model.deinit(allocator);

    var tree_model = try GraphModel.loadFromBytes(allocator, b.amf_bytes, b.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .ple_paths = ple_const,
    });
    defer tree_model.deinit(allocator);

    // Prefill prompt tokens on both models.
    const prompt = [_]u32{ 3, 17, 42, 7 };
    const s_next = try serial_model.prefillChunk(&prompt, 0, true);
    const t_next = try tree_model.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(s_next, t_next);

    // Run 3 serial decode steps vs 1 batched verifyTree + commitTree on a 4-node branching tree!
    // Tree layout: 0 (root = s_next at pos 4) -> 1 (pos 5, child of 0) -> 2 (pos 6, child of 1);
    //              3 (pos 5, sibling child of 0)
    const d0 = try serial_model.stepDecode(s_next, 4);
    const d1 = try serial_model.stepDecode(d0, 5);
    const d2 = try serial_model.stepDecode(d1, 6);
    var serial_logits_last: [128]f16 = undefined;
    @memcpy(&serial_logits_last, serial_model.readLastLogitsF16());

    const tree_toks = [_]u32{ s_next, d0, d1, (d0 + 5) % 128 };
    const tree_pos = [_]u32{ 4, 5, 6, 5 };
    const tree_masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1001 };
    const vr = try tree_model.verifyTree(&tree_toks, &tree_pos, &tree_masks, 4);
    try std.testing.expectEqual(d0, vr.argmax_tokens[0]);
    try std.testing.expectEqual(d1, vr.argmax_tokens[1]);
    try std.testing.expectEqual(d2, vr.argmax_tokens[2]);

    // Check tight numerical parity on node 2's full logit vector vs serial decode!
    const v_row = vr.logits_f16[2 * 128 .. 3 * 128];
    var max_err: f32 = 0.0;
    for (0..128) |i| {
        const diff = @abs(@as(f32, @floatCast(v_row[i])) - @as(f32, @floatCast(serial_logits_last[i])));
        if (diff > max_err) max_err = diff;
    }
    try std.testing.expect(max_err < 1e-2);

    // Commit accepted path [0, 1, 2] and verify subsequent decode matches serial!
    try tree_model.commitTree(4, &.{ 0, 1, 2 });
    const s_after = try serial_model.stepDecode(d2, 7);
    const t_after = try tree_model.stepDecode(d2, 7);
    try std.testing.expectEqual(s_after, t_after);
}

test "qwen4 router-trace: per-layer capture at m == 1, absent when disabled" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "qwen4_rt_trace");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }
    var b = try buildSynthQwen4TestBundle(allocator, 16, 4, 0, 1, 1, tmp_dir);
    defer {
        b.cfg.deinit(allocator);
        allocator.free(b.amf_bytes);
        if (b.amf_file_path) |p| {
            removeTestFile(p);
            allocator.free(p);
        }
        for (b.ple_paths) |p| {
            removeTestFile(p);
            allocator.free(p);
        }
        allocator.free(b.ple_paths);
    }

    // 1. Disabled by default: the accessor must return null even after decode steps.
    var plain = try GraphModel.loadFromBytes(allocator, b.amf_bytes, b.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer plain.deinit(allocator);
    const one = [_]u32{1};
    _ = try plain.prefillChunk(&one, 0, true);
    _ = try plain.stepDecode(2, 1);
    try std.testing.expectEqual(@as(?[]const u32, null), plain.lastStepRouterTopKForStep(0));

    // 2. Enabled: every MoE layer yields exactly `top_k` in-range expert ids.
    var traced = try GraphModel.loadFromBytes(allocator, b.amf_bytes, b.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .enable_router_trace = true,
    });
    defer traced.deinit(allocator);
    try std.testing.expect(traced.router_trace_enabled);
    const one2 = [_]u32{1};
    _ = try traced.prefillChunk(&one2, 0, true);
    var tok: u32 = 2;
    tok = try traced.stepDecode(tok, 1);
    _ = try traced.stepDecode(tok, 2);
    var moe_layers_seen: usize = 0;
    for (0..traced.config.num_hidden_layers) |li| {
        if (traced.lastStepRouterTopKForStep(@intCast(li))) |ids| {
            try std.testing.expectEqual(@as(usize, 4), ids.len);
            for (ids) |eid| try std.testing.expect(eid < 16);
            moe_layers_seen += 1;
        }
    }
    try std.testing.expect(moe_layers_seen > 0);
}

test "W10+G7+C10+ADR-0019: scale-qwen4-512e (E=512, top-10 + shared, 4-shard PLE, cold experts, R=3) 4 loop isolations" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "scale_512e_iso");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // E=512, top_k=10, 64 cold experts/layer, R=3 recurrent loops, 4-shard PLE!
    var b = try buildSynthQwen4TestBundle(allocator, 512, 10, 64, 3, 4, tmp_dir);
    defer {
        b.cfg.deinit(allocator);
        allocator.free(b.amf_bytes);
        if (b.amf_file_path) |p| {
            removeTestFile(p);
            allocator.free(p);
        }
        for (b.ple_paths) |p| {
            removeTestFile(p);
            allocator.free(p);
        }
        allocator.free(b.ple_paths);
    }

    var ple_const = try allocator.alloc([:0]const u8, b.ple_paths.len);
    defer allocator.free(ple_const);
    for (b.ple_paths, 0..) |p, i| ple_const[i] = p;

    var model = try GraphModel.loadFromFile(allocator, b.amf_file_path.?, b.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .ple_paths = ple_const,
        .cold_slot_count = 32,
    });
    defer model.deinit(allocator);

    try std.testing.expect(model.hasColdExperts());
    const prompt = [_]u32{ 5, 11, 23, 37 };
    const t0 = try model.prefillChunk(&prompt, 0, true);

    // Snapshot committed GDN state `S_t` before tree verify!
    const ga = &(model.gdn_arena.?);
    const s_before = try allocator.dupe(f32, try ga.committedLayerSlice(1));
    defer allocator.free(s_before);

    model.resetLoopIsolationStats();
    // 1. Run `verifyTree` (`M = 4`, `R = 3`): committed GDN `S_t` MUST be byte-exact untouched!
    const toks = [_]u32{ t0, (t0 + 1) % 128, (t0 + 2) % 128, (t0 + 3) % 128 };
    const pos = [_]u32{ 4, 5, 6, 5 };
    const masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1001 };
    const vr = try model.verifyTree(&toks, &pos, &masks, 4);
    try std.testing.expectEqual(@as(u32, 4), vr.num_nodes);
    try std.testing.expect(vr.total_unique_experts > 0);

    const s_after_verify = try ga.committedLayerSlice(1);
    try std.testing.expectEqualSlices(f32, s_before, s_after_verify);

    // Check ALL FOUR ADR-0019 loop isolations on `R = 3`:
    const iso_verify = model.loopIsolationStats();
    // #1 GDN: scratch evals on r=0,1,2 (`0` commits during verifyTree)
    try std.testing.expect(iso_verify.gdn_scratch_evals >= 6);
    try std.testing.expectEqual(@as(u64, 0), iso_verify.gdn_final_commits);
    // #2 PLE: `r = 0` fills, `r >= 1` reuses with EXACTLY `0` extra NVMe reads!
    try std.testing.expect(iso_verify.ple_r0_fills > 0);
    try std.testing.expect(iso_verify.ple_r_ge1_reuses > 0);
    try std.testing.expectEqual(@as(u64, 0), iso_verify.ple_r_ge1_nvme_reads);
    // #3 QSA: `r = 0` computes indices once, `r >= 1` reuses indices (`reuse_block_indices = true`)!
    try std.testing.expectEqual(@as(u64, 1), iso_verify.qsa_index_computes);
    try std.testing.expectEqual(@as(u64, 2), iso_verify.qsa_index_reuses);
    // #4 MoE: `r >= 1` pinned-only routes with `0` cold NVMe stalls!
    try std.testing.expect(iso_verify.moe_r_ge1_pinned_routes > 0);
    try std.testing.expectEqual(@as(u64, 0), iso_verify.moe_r_ge1_cold_stalls);

    // 2. Run single-step `stepDecode` (`R = 3`): commits `S_tmp -> S_t` ONCE at `r = R - 1`!
    model.resetLoopIsolationStats();
    _ = try model.stepDecode(t0, 4);
    const iso_dec = model.loopIsolationStats();
    // 2 core GDN layers (L1, L2) x 2 intermediate steps (r=0,1) = 4 scratch evals,
    // plus L0 prelude (1) + L1,L2 final r=2 (2) = 3 final commits!
    try std.testing.expectEqual(@as(u64, 4), iso_dec.gdn_scratch_evals);
    try std.testing.expectEqual(@as(u64, 3), iso_dec.gdn_final_commits);
    try std.testing.expectEqual(@as(u64, 0), iso_dec.ple_r_ge1_nvme_reads);
    try std.testing.expectEqual(@as(u64, 1), iso_dec.qsa_index_computes);
    try std.testing.expectEqual(@as(u64, 2), iso_dec.qsa_index_reuses);
    try std.testing.expectEqual(@as(u64, 0), iso_dec.moe_r_ge1_cold_stalls);
}

test "W9+ADR-0019: native tiny-looplm (R=1..3, inject_x_init) CPU fp32 parity, tree parity & early-exit gate" {
    const allocator = std.testing.allocator;
    var b = try buildSynthLoopDenseTestBundle(allocator, .native_recurrent, 3, true, false);
    defer {
        b.cfg.deinit(allocator);
        allocator.free(b.amf_bytes);
    }

    const prompt = [_]u32{ 4, 19, 63 };
    for ([_]u32{ 1, 2, 3 }) |R| {
        const ref_logits = try evalLoopDenseCpuRef(allocator, b.amf_bytes, b.cfg, &prompt, R);
        defer allocator.free(ref_logits);

        var gpu_model = try GraphModel.loadFromBytes(allocator, b.amf_bytes, b.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
            .max_loops_override = R,
            .enable_loop_early_exit = false,
        });
        defer gpu_model.deinit(allocator);

        var last_tok: u32 = 0;
        for (prompt, 0..) |tid, i| {
            last_tok = try gpu_model.stepDecode(tid, @intCast(i));
        }
        const gpu_logits = gpu_model.readLastLogitsF16();
        var max_err: f32 = 0.0;
        var ref_argmax: u32 = 0;
        var ref_max: f32 = -std.math.inf(f32);
        for (0..b.cfg.vocab_size) |i| {
            if (ref_logits[i] > ref_max) {
                ref_max = ref_logits[i];
                ref_argmax = @intCast(i);
            }
            const diff = @abs(@as(f32, @floatCast(gpu_logits[i])) - ref_logits[i]);
            if (diff > max_err) max_err = diff;
        }
        try std.testing.expect(max_err < 2e-2);
        try std.testing.expectEqual(ref_argmax, last_tok);
    }

    // Verify opt-in `--loop-early-exit` (`sigmoid_linear`) triggers at threshold 0.0 (always >= 0.0).
    var ee_model = try GraphModel.loadFromBytes(allocator, b.amf_bytes, b.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .max_loops_override = 3,
        .enable_loop_early_exit = true,
        .early_exit_threshold = 0.0,
    });
    defer ee_model.deinit(allocator);
    _ = try ee_model.stepDecode(4, 0);
    const ee_stats = ee_model.loopIsolationStats();
    try std.testing.expectEqual(@as(u64, 1), ee_stats.total_loop_steps);
    try std.testing.expectEqual(@as(u64, 1), ee_stats.early_exit_tokens);
}

test "W16: tiny-steplora alpha_0 == 0 bit-exact identity at R=1 & active SME2 Step-LoRA at R=2..3" {
    const allocator = std.testing.allocator;
    var base_b = try buildSynthLoopDenseTestBundle(allocator, .single_pass, 1, false, false);
    defer {
        base_b.cfg.deinit(allocator);
        allocator.free(base_b.amf_bytes);
    }
    var lora_b = try buildSynthLoopDenseTestBundle(allocator, .gated_loop_adapter, 3, false, true);
    defer {
        lora_b.cfg.deinit(allocator);
        allocator.free(lora_b.amf_bytes);
    }

    var base_model = try GraphModel.loadFromBytes(allocator, base_b.amf_bytes, base_b.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .max_loops_override = 1,
    });
    defer base_model.deinit(allocator);

    var lora_r1 = try GraphModel.loadFromBytes(allocator, lora_b.amf_bytes, lora_b.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .max_loops_override = 1,
    });
    defer lora_r1.deinit(allocator);

    const prompt = [_]u32{ 9, 22, 51 };
    for (prompt, 0..) |tid, i| {
        const b_tok = try base_model.stepDecode(tid, @intCast(i));
        const l_tok = try lora_r1.stepDecode(tid, @intCast(i));
        try std.testing.expectEqual(b_tok, l_tok);
    }
    // Bit-exact `f16` logits identity at `R = 1` (`alpha_0 == 0.0`)!
    const base_logits = base_model.readLastLogitsF16();
    const lora_r1_logits = lora_r1.readLastLogitsF16();
    for (0..base_b.cfg.vocab_size) |i| {
        try std.testing.expectEqual(@as(u16, @bitCast(base_logits[i])), @as(u16, @bitCast(lora_r1_logits[i])));
    }
    const iso_r1 = lora_r1.loopIsolationStats();
    try std.testing.expect(iso_r1.steplora_zero_alpha_skips > 0);
    try std.testing.expectEqual(@as(u64, 0), iso_r1.steplora_active_evals);

    // At R = 3, SME2 Step-LoRA runs actively on r = 1, 2 and `verifyTree` matches `stepDecode`!
    var lora_r3_serial = try GraphModel.loadFromBytes(allocator, lora_b.amf_bytes, lora_b.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .max_loops_override = 3,
    });
    defer lora_r3_serial.deinit(allocator);

    var lora_r3_tree = try GraphModel.loadFromBytes(allocator, lora_b.amf_bytes, lora_b.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .max_loops_override = 3,
    });
    defer lora_r3_tree.deinit(allocator);

    const s0 = try lora_r3_serial.prefillChunk(&prompt, 0, true);
    const t0 = try lora_r3_tree.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(s0, t0);

    const iso_r3 = lora_r3_serial.loopIsolationStats();
    try std.testing.expect(iso_r3.steplora_zero_alpha_skips > 0);
    try std.testing.expect(iso_r3.steplora_active_evals > 0);

    const sd1 = try lora_r3_serial.stepDecode(s0, 3);
    const sd2 = try lora_r3_serial.stepDecode(sd1, 4);
    const vr = try lora_r3_tree.verifyTree(&.{ t0, sd1 }, &.{ 3, 4 }, &.{ 0b01, 0b11 }, 3);
    try std.testing.expectEqual(sd1, vr.argmax_tokens[0]);
    try std.testing.expectEqual(sd2, vr.argmax_tokens[1]);
}

test "M6.5 R5 GraphModel QSA tiered q8 retired KV recycles IOSurface tiles and matches fp16" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    // Full-context QSA (`qsa_window_size = 0`, `chunk_tokens = 512`) enables R5 retired q8 tier!
    bundle.cfg.qsa_window_size = 0;

    var fp16_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 1536,
        .max_tree_nodes = 32,
        .kv_retire_q8_after_chunks = 0,
    });
    defer fp16_m.deinit(allocator);

    var tiered_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 1536,
        .max_tree_nodes = 32,
        .kv_retire_q8_after_chunks = 1,
    });
    defer tiered_m.deinit(allocator);

    try std.testing.expect(tiered_m.kvRetireEnabled());
    try std.testing.expect(tiered_m.activeKvWiredBytes() < fp16_m.activeKvWiredBytes());
    try std.testing.expect(tiered_m.retiredKvWiredBytes() > 0);

    // Prefill 540 tokens (> 1 full 512-token chunk -> chunk 0 retires to group-64 q8!).
    var prompt: [540]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast((i * 13 + 7) % bundle.cfg.vocab_size);

    const fp16_first = try fp16_m.prefillChunk(&prompt, 0, true);
    const tiered_first = try tiered_m.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(@as(u32, 1), tiered_m.retiredKvChunks());
    try std.testing.expectEqual(@as(u64, 1), tiered_m.kvRetireEvents());
    try std.testing.expectEqual(fp16_first, tiered_first);

    var tf = fp16_first;
    var tt = tiered_first;
    for (0..4) |step| {
        const pos: u32 = @intCast(prompt.len + step);
        tf = try fp16_m.stepDecode(tf, pos);
        tt = try tiered_m.stepDecode(tt, pos);
        try std.testing.expectEqual(tf, tt);
    }
}

test "M6.5 G14 GraphModel prefillMultimodal with HW VideoToolbox HEVC -> zero-copy IOSurface -> 3D MRoPE" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    var model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
    });
    defer model.deinit(allocator);

    // Real M4 hardware VideoToolbox HEVC clip -> zero-copy IOSurface NV12 VisionFrames.
    const clip = try metal.VtClip.encodeTestClip(.hevc, 128, 128, 2, 30);
    defer clip.close();
    const dec = try metal.VtDecodeSession.init(model.device, clip, .nv12);
    defer dec.close();
    const f0 = try dec.decodeFrame(clip, 0);
    defer f0.close();
    const f1 = try dec.decodeFrame(clip, 1);
    defer f1.close();

    const prefix = [_]u32{ 1, 5, 9 };
    const suffix = [_]u32{ 11, 14 };
    const frames = [_]metal.VisionFrame{ f0, f1 };

    // M4: Without loaded vision tower weights, `prefillMultimodal` must fail closed by default.
    try std.testing.expectError(
        error.VisionWeightsMissing,
        model.prefillMultimodal(allocator, &prefix, &suffix, &frames, .{
            .patch_size = 16,
            .t_patch = 2,
            .spatial_merge = 2,
        }),
    );

    // Explicit test-only opt-in exercises the synthetic fallback ingress + MRoPE path.
    model.allow_synthetic_vision_for_test = true;
    const res = try model.prefillMultimodal(allocator, &prefix, &suffix, &frames, .{
        .patch_size = 16,
        .t_patch = 2,
        .spatial_merge = 2,
    });
    try std.testing.expect(model.mm_scratch.host_allocator != null);
    const host_allocs_1 = model.mm_scratch.host_alloc_count;
    const fb_allocs_1 = model.mm_scratch.fallback_alloc_count;
    // Steady-state repeat call must reuse `mm_scratch` with 0 additional host or WiredArena allocs.
    const res2 = try model.prefillMultimodal(allocator, &prefix, &suffix, &frames, .{
        .patch_size = 16,
        .t_patch = 2,
        .spatial_merge = 2,
    });
    try std.testing.expectEqual(host_allocs_1, model.mm_scratch.host_alloc_count);
    try std.testing.expectEqual(fb_allocs_1, model.mm_scratch.fallback_alloc_count);
    try std.testing.expectEqual(res.first_token, res2.first_token);
    try std.testing.expect(res.all_frames_zero_copy);
    try std.testing.expect(res.all_frames_page_aligned);
    // 128x128 with patch=16 -> 8x8 raw patches -> 2x2 merge -> 4x4 = 16 visual tokens, t_patch=2 -> grid_t=1.
    try std.testing.expectEqual(@as(u32, 16), res.vision_tokens);
    try std.testing.expectEqual(@as(u32, 21), res.total_prompt_tokens);
    // MRoPE next_text_pos: prefix(3) + max(grid_t=1, grid_h=4, grid_w=4) + suffix(2) = 9!
    try std.testing.expectEqual(@as(u32, 9), res.next_mrope_pos);
    try std.testing.expect(res.first_token < bundle.cfg.vocab_size);
    try std.testing.expect(res.vision_encode_us > 0.0);

    // Subsequent text decode must advance seamlessly with 3D-aligned MRoPE position!
    const next_tok = try model.stepDecode(res.first_token, res.total_prompt_tokens);
    try std.testing.expect(next_tok < bundle.cfg.vocab_size);
    try std.testing.expectEqual(@as(u32, 10), model.mrope_next_pos);
}

test "M6.5 C14+R8 GraphBatchRuntime hybrid GDN+QSA+MoE continuous batching + GdnSnapshotPool parity" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    var serial_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
    });
    defer serial_m.deinit(allocator);

    var batch_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
    });
    defer batch_m.deinit(allocator);

    var rt = try GraphBatchRuntime.init(allocator, &batch_m, .{
        .max_slots = 4,
        .prefix_cache_chunks = 8,
    });
    defer rt.deinit(allocator);

    const p_common = [_]u32{ 3, 17, 42, 9, 61, 88, 12, 5 };
    const p0 = p_common;
    const p1 = p_common ++ [_]u32{ 4, 5, 6 };
    const p2 = p_common ++ [_]u32{ 7, 8, 9 };
    const prompts = [_][]const u32{ &p0, &p1, &p2 };
    const gen_len: usize = 5;

    var ref_out: [3][gen_len]u32 = undefined;
    for (prompts, 0..) |pr, idx| {
        serial_m.resetKvCache();
        var tok = try serial_m.prefillChunk(pr, 0, true);
        ref_out[idx][0] = tok;
        for (1..gen_len) |step| {
            tok = try serial_m.stepDecode(tok, @intCast(pr.len + step - 1));
            ref_out[idx][step] = tok;
        }
    }

    var sched = try batch_sched.BatchScheduler.init(allocator, .{
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 32,
        .max_prompt_tokens = 256,
    });
    defer sched.deinit(allocator);

    const Collector = struct {
        tokens: [3][gen_len]u32 = @splat(@splat(0)),
        counts: [3]usize = @splat(0),
        hits: [3]u32 = @splat(0),
        fn onPrefillDone(ctx: *anyopaque, _: u16, tag: u64, _: u32, hit: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.hits[@intCast(tag)] = hit;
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
    };
    var col: Collector = .{};
    const obs: batch_sched.StepObserver = .{
        .ctx = &col,
        .onPrefillDoneFn = Collector.onPrefillDone,
        .onTokenFn = Collector.onToken,
    };
    const backend = rt.batchBackend();

    // Warm prefix checkpoint `p0` (`8` tokens with exact GDN state snapshot!).
    _ = try sched.enqueue(prompts[0], .{ .request_id = 1, .user_tag = 0, .max_tokens = gen_len, .ignore_eos = true });
    while (sched.activeSlotCount() > 0) {
        _ = sched.step(backend, obs);
    }
    try std.testing.expectEqualSlices(u32, &ref_out[0], &col.tokens[0]);

    // Now run `p1` and `p2` concurrently: both hit the `8`-token GDN+QSA checkpoint!
    _ = try sched.enqueue(prompts[1], .{ .request_id = 2, .user_tag = 1, .max_tokens = gen_len, .ignore_eos = true });
    _ = try sched.enqueue(prompts[2], .{ .request_id = 3, .user_tag = 2, .max_tokens = gen_len, .ignore_eos = true });
    while (sched.activeSlotCount() > 0) {
        _ = sched.step(backend, obs);
    }

    try std.testing.expectEqual(@as(u32, 8), col.hits[1]);
    try std.testing.expectEqual(@as(u32, 8), col.hits[2]);
    try std.testing.expect(sched.telemetry().max_observed_batch_size >= 2);
    try std.testing.expectEqualSlices(u32, &ref_out[1], &col.tokens[1]);
    try std.testing.expectEqualSlices(u32, &ref_out[2], &col.tokens[2]);
    const st = rt.stats();
    try std.testing.expect(st.gdn_snapshot_clones >= 3);
    try std.testing.expectEqual(@as(u32, 0), st.prefix_cache_pinned_entries);
}

test "M6.8 G15+G16+R9 GraphModel wide prefill + tail pruning + 128-tok SWA wrap + LoopLM R=2 + aliasing + canary + live-RAM" {
    const allocator = std.testing.allocator;

    // 1a. Full-context hybrid 3:1 GDN+QSA+GR+MoE (`qsa_window_size = 0`, 150 tokens across 128+22 chunks):
    // verifies `wide` + `P0-B1` pruning vs legacy `tree64` parity, `G16` canary, `P0-B2` scratch aliasing,
    // `verifyTree` transition over aliased pages, and `P1-B` live RAM guard.
    {
        var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
        defer bundle.deinit(allocator);
        bundle.cfg.qsa_window_size = 0;
        bundle.cfg.qsa_top_k_blocks = 8;

        var tree_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .tree64,
            .startup_canary = true,
        });
        defer tree_m.deinit(allocator);
        try std.testing.expect(!tree_m.usesWideGpuPrefill());

        var wide_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 128,
            .alias_prefill_tree_scratch = true,
            .enable_prompt_tail_pruning = true,
            .startup_canary = true,
        });
        defer wide_m.deinit(allocator);
        try std.testing.expect(wide_m.usesWideGpuPrefill());
        try std.testing.expect(wide_m.canary_result != null);
        try std.testing.expect(wide_m.canary_result.?.max_abs_err_f16 < 1.0e-2);
        try std.testing.expect(wide_m.aliased_scratch_saved_bytes > 0);

        var prompt: [150]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % bundle.cfg.vocab_size);

        const t0_tree = try tree_m.prefillChunk(&prompt, 0, true);
        const t0_wide = try wide_m.prefillChunk(&prompt, 0, true);
        const tl0 = tree_m.readLastLogitsF16();
        const wl0 = wide_m.readLastLogitsF16();
        var max_diff: f32 = 0.0;
        for (tl0, wl0) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 5.0e-2);
        try std.testing.expect(@abs(@as(f32, wl0[t0_wide]) - @as(f32, wl0[t0_tree])) <= max_diff * 2.0 + 1.0e-3);

        // Also prove `P0-B1` tail pruning vs unpruned `wide` is tight (`< 5e-3`), and
        // `P0-B2` aliased scratch (`alias_prefill_tree_scratch = true`) is bit-exact vs unaliased!
        var wide_unaliased = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 128,
            .alias_prefill_tree_scratch = false,
            .enable_prompt_tail_pruning = false,
            .startup_canary = false,
        });
        defer wide_unaliased.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 0), wide_unaliased.aliased_scratch_saved_bytes);
        _ = try wide_unaliased.prefillChunk(&prompt, 0, true);
        var prune_diff: f32 = 0.0;
        for (wide_unaliased.readLastLogitsF16(), wl0) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > prune_diff) prune_diff = d;
        }
        try std.testing.expect(prune_diff < 5.0e-3);

        // 3 decode steps fed identical tokens after wide prefill + `verifyTree` over `P0-B2` aliased scratch.
        var cur = t0_wide;
        for (0..3) |s| {
            const pos: u32 = @intCast(prompt.len + s);
            _ = try tree_m.stepDecode(cur, pos);
            _ = try wide_unaliased.stepDecode(cur, pos);
            cur = try wide_m.stepDecode(cur, pos);
            var step_diff: f32 = 0.0;
            for (tree_m.readLastLogitsF16(), wide_m.readLastLogitsF16()) |a, b| {
                const d = @abs(@as(f32, a) - @as(f32, b));
                if (d > step_diff) step_diff = d;
            }
            try std.testing.expect(step_diff < 5.0e-2);
        }
        const bp: u32 = @intCast(prompt.len + 3);
        const ctoks = [_]u32{ cur, 5, 9 };
        const cpos = [_]u32{ bp, bp + 1, bp + 2 };
        const cmasks = [_]u64{ 0b001, 0b011, 0b111 };
        const vru = try wide_unaliased.verifyTree(&ctoks, &cpos, &cmasks, bp);
        const vrw = try wide_m.verifyTree(&ctoks, &cpos, &cmasks, bp);
        var tree_diff: f32 = 0.0;
        for (vru.logits_f16, vrw.logits_f16) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > tree_diff) tree_diff = d;
        }
        try std.testing.expect(tree_diff < 5.0e-3);
        try std.testing.expectEqualSlices(u32, vru.argmax_tokens, vrw.argmax_tokens);

        // `P1-B` live RAM guard check.
        try std.testing.expectError(
            error.ExceedsLiveZeroSwapRam,
            GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
                .max_seq_len = 64,
                .strict_live_ram = true,
                .live_reclaimable_override = 16384,
            }),
        );
    }

    // 1b. Circular 128-tok SWA wrap (`150` tokens > `128` ring capacity):
    // proves 2-chunk (`128 + 22`) pruned wide prefill matches single-shot unpruned `150`-tok wide SWA
    // with zero ring overwrite and identical post-wrap decode continuation!
    {
        var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
        defer bundle.deinit(allocator);
        bundle.cfg.qsa_window_size = hybrid.QSA_SWA_WINDOW_TOKENS;

        var single_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 256,
            .enable_prompt_tail_pruning = false,
            .startup_canary = false,
        });
        defer single_m.deinit(allocator);

        var chunked_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 128,
            .enable_prompt_tail_pruning = true,
            .startup_canary = false,
        });
        defer chunked_m.deinit(allocator);

        var prompt: [150]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % bundle.cfg.vocab_size);
        const t0_single = try single_m.prefillChunk(&prompt, 0, true);
        const t0_chunked = try chunked_m.prefillChunk(&prompt, 0, true);
        var max_diff: f32 = 0.0;
        for (single_m.readLastLogitsF16(), chunked_m.readLastLogitsF16()) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 5.0e-2);
        try std.testing.expectEqual(t0_single, t0_chunked);

        var cur_s = t0_single;
        var cur_c = t0_chunked;
        for (0..3) |s| {
            const pos: u32 = @intCast(prompt.len + s);
            cur_s = try single_m.stepDecode(cur_s, pos);
            cur_c = try chunked_m.stepDecode(cur_c, pos);
            try std.testing.expectEqual(cur_s, cur_c);
        }
    }

    // 2. Hybrid `LoopSchedule R = 2` wide prefill parity (`r = 0` write, `r = 1` read-only + `P0-B1` final-pass pruning).
    {
        var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 2, 0, null);
        defer bundle.deinit(allocator);
        bundle.cfg.qsa_window_size = 0;

        var tree_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .tree64,
            .startup_canary = false,
        });
        defer tree_m.deinit(allocator);

        var wide_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 32,
            .enable_prompt_tail_pruning = true,
            .startup_canary = false,
        });
        defer wide_m.deinit(allocator);

        var prompt: [44]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 1) % bundle.cfg.vocab_size);
        const t0_tree = try tree_m.prefillChunk(&prompt, 0, true);
        const t0_wide = try wide_m.prefillChunk(&prompt, 0, true);
        const tl0 = tree_m.readLastLogitsF16();
        const wl0 = wide_m.readLastLogitsF16();
        var max_diff: f32 = 0.0;
        for (tl0, wl0) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 5.0e-2);
        try std.testing.expect(@abs(@as(f32, wl0[t0_wide]) - @as(f32, wl0[t0_tree])) <= max_diff * 2.0 + 1.0e-3);
        _ = try tree_m.stepDecode(t0_wide, @intCast(prompt.len));
        _ = try wide_m.stepDecode(t0_wide, @intCast(prompt.len));
        var d1: f32 = 0.0;
        for (tree_m.readLastLogitsF16(), wide_m.readLastLogitsF16()) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > d1) d1 = d;
        }
        try std.testing.expect(d1 < 5.0e-2);
    }
}

test "M6.8 C15 GraphBatchRuntime wide prefill + ChatML message-boundary PrefixCache checkpoint with GDN snapshot" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    var serial_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 128,
    });
    defer serial_m.deinit(allocator);

    var batch_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 128,
    });
    defer batch_m.deinit(allocator);

    var rt = try GraphBatchRuntime.init(allocator, &batch_m, .{
        .max_slots = 4,
        .prefix_cache_chunks = 8,
        .gpu_prefill_mode = .wide,
    });
    defer rt.deinit(allocator);

    // 18-token shared multi-turn prefix (strictly intra-tile `< 512`!), followed by edited final user turn.
    var p0: [26]u32 = undefined;
    var p1: [28]u32 = undefined;
    for (0..18) |i| {
        const tok: u32 = @intCast((i * 7 + 3) % bundle.cfg.vocab_size);
        p0[i] = tok;
        p1[i] = tok;
    }
    for (18..26) |i| p0[i] = @intCast((i * 3 + 11) % bundle.cfg.vocab_size);
    for (18..28) |i| p1[i] = @intCast((i * 5 + 23) % bundle.cfg.vocab_size);

    const gen_len: usize = 4;
    var ref_p1: [gen_len]u32 = undefined;
    serial_m.resetKvCache();
    var tok = try serial_m.prefillChunk(&p1, 0, true);
    ref_p1[0] = tok;
    for (1..gen_len) |s| {
        tok = try serial_m.stepDecode(tok, @intCast(p1.len + s - 1));
        ref_p1[s] = tok;
    }

    var sched = try batch_sched.BatchScheduler.init(allocator, .{
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 128,
        .max_prompt_tokens = 256,
        .message_boundary_cache = true,
    });
    defer sched.deinit(allocator);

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

    _ = try sched.enqueue(&p0, .{
        .request_id = 1,
        .user_tag = 0,
        .max_tokens = gen_len,
        .ignore_eos = true,
        .message_boundary_token = 18,
    });
    while (sched.activeSlotCount() > 0) _ = sched.step(backend, obs);
    try std.testing.expectEqual(@as(u32, 0), col.hits[0]);

    _ = try sched.enqueue(&p1, .{
        .request_id = 2,
        .user_tag = 1,
        .max_tokens = gen_len,
        .ignore_eos = true,
        .message_boundary_token = 18,
    });
    while (sched.activeSlotCount() > 0) _ = sched.step(backend, obs);

    try std.testing.expectEqual(@as(u32, 18), col.hits[1]);
    try std.testing.expectEqualSlices(u32, &ref_p1, &col.tokens[1]);
    const st = rt.stats();
    try std.testing.expect(st.boundary_hits >= 1);
    try std.testing.expect(st.gdn_snapshot_clones >= 2);
    try std.testing.expectEqual(@as(u32, 0), st.prefix_cache_pinned_entries);
}

test "M6.8 ADR-0019 Isolation #2 & #3: wide prefill R=3 QSA sparse tail_m1_last reuse and PLE zero-overwrite reuse" {
    const allocator = std.testing.allocator;

    // Part A: R = 3, qsa_window_size = 0, top_k_blocks = 2, m = 160 (> 128 so sparse top-k
    // block indexing is active on the final QSA layer `L = 3`), verifying `tail_m1_last`
    // reuses `r = 0`'s row `m - 1` selected blocks (`qsa_index_computes == 1`, `qsa_index_reuses == 2`).
    {
        var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 3, 0, null);
        defer bundle.deinit(allocator);
        bundle.cfg.qsa_window_size = 0;
        bundle.cfg.qsa_top_k_blocks = 2;

        var m_pruned = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 256,
            .enable_prompt_tail_pruning = true,
        });
        defer m_pruned.deinit(allocator);

        var m_unpruned = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 256,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 256,
            .enable_prompt_tail_pruning = false,
        });
        defer m_unpruned.deinit(allocator);

        var prompt: [160]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % bundle.cfg.vocab_size);

        m_pruned.resetLoopIsolationStats();
        m_unpruned.resetLoopIsolationStats();
        const tok_p = try m_pruned.prefillChunk(&prompt, 0, true);
        const tok_u = try m_unpruned.prefillChunk(&prompt, 0, true);

        const iso_p = m_pruned.loopIsolationStats();
        const iso_u = m_unpruned.loopIsolationStats();
        try std.testing.expectEqual(@as(u64, 1), iso_p.qsa_index_computes);
        try std.testing.expectEqual(@as(u64, 2), iso_p.qsa_index_reuses);
        try std.testing.expectEqual(@as(u64, 1), iso_u.qsa_index_computes);
        try std.testing.expectEqual(@as(u64, 2), iso_u.qsa_index_reuses);
        try std.testing.expectEqual(tok_u, tok_p);

        var max_diff: f32 = 0.0;
        for (m_pruned.readLastLogitsF16(), m_unpruned.readLastLogitsF16()) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 5.0e-3);
    }

    // Part B: R = 3 with NVMe PLE (`ple_num_shards = 1`): `preparePleLayerWide` populates
    // host-mapped `wp_ple_f16_host` only at `loop_step == 0` and reuses it on `r >= 1`
    // without overwriting before `frame.commit()` (`ple_r_ge1_reuses == 6`, `0` extra NVMe reads).
    {
        const tmp_dir = try makeTestTempDir(allocator, "m68_ple_r3_wide");
        defer {
            removeTestDir(allocator, tmp_dir);
            allocator.free(tmp_dir);
        }
        var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 3, 1, tmp_dir);
        defer bundle.deinit(allocator);
        bundle.cfg.qsa_window_size = 0;

        var m_wide = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
            .ple_paths = bundle.ple_paths,
            .gpu_prefill_mode = .wide,
            .wide_prefill_chunk_tokens = 64,
            .enable_prompt_tail_pruning = true,
        });
        defer m_wide.deinit(allocator);

        var m_tree = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 32,
            .ple_paths = bundle.ple_paths,
            .gpu_prefill_mode = .tree64,
        });
        defer m_tree.deinit(allocator);

        var prompt: [32]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 11 + 5) % bundle.cfg.vocab_size);

        m_wide.resetLoopIsolationStats();
        const tok_w = try m_wide.prefillChunk(&prompt, 0, true);
        const tok_t = try m_tree.prefillChunk(&prompt, 0, true);

        const iso_w = m_wide.loopIsolationStats();
        try std.testing.expectEqual(@as(u64, 4), iso_w.ple_r0_fills);
        try std.testing.expectEqual(@as(u64, 6), iso_w.ple_r_ge1_reuses);
        try std.testing.expectEqual(@as(u64, 0), iso_w.ple_r_ge1_nvme_reads);
        try std.testing.expectEqual(@as(u64, 1), iso_w.qsa_index_computes);
        try std.testing.expectEqual(@as(u64, 2), iso_w.qsa_index_reuses);
        try std.testing.expectEqual(tok_t, tok_w);

        var max_diff: f32 = 0.0;
        for (m_wide.readLastLogitsF16(), m_tree.readLastLogitsF16()) |a, b| {
            const d = @abs(@as(f32, a) - @as(f32, b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 5.0e-2);
    }
}

test "M6.9 C16+G17 GraphModel ChipProfile, NAX backend modes, strict-nax rejection, and bus override" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    const dev = try metal.Device.open();
    defer dev.close();
    const dev_info = try dev.info();

    // 1. `.auto` resolves host ChipProfile and runs startup canary.
    {
        var m_auto = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
            .prefill_backend_mode = .auto,
            .strict_nax = false,
            .startup_canary = true,
        });
        defer m_auto.deinit(allocator);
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
    }

    // 2. `.simdgroup` forces `simdgroup_apple9` + `--bus-bandwidth-gbs` override.
    {
        var m_sg = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
            .prefill_backend_mode = .simdgroup,
            .strict_nax = false,
            .bus_bandwidth_gbs_override = 800.0,
            .startup_canary = true,
        });
        defer m_sg.deinit(allocator);
        try std.testing.expectEqual(dequant.PrefillMatmulBackend.simdgroup_apple9, m_sg.dequant_pipes.activeBackend());
        try std.testing.expectEqual(dequant.NaxFallbackReason.forced_simdgroup, m_sg.dequant_pipes.naxFallbackReason());
        try std.testing.expectApproxEqAbs(@as(f64, 800.0), m_sg.chip_profile.spec_bus_gbs, 1e-6);
        try std.testing.expectEqual(chip_profile_mod.BandwidthSource.user_override, m_sg.chip_profile.bandwidth_source);
    }

    // 3. `.nax` with `strict_nax = false` falls back cleanly on M4 (`Apple9`).
    {
        var m_nax_soft = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
            .prefill_backend_mode = .nax,
            .strict_nax = false,
            .startup_canary = true,
        });
        defer m_nax_soft.deinit(allocator);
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
            GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
                .max_seq_len = 128,
                .max_tree_nodes = 16,
                .prefill_backend_mode = .nax,
                .strict_nax = true,
                .startup_canary = true,
            }),
        );
    } else {
        var m_nax_strict = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 16,
            .prefill_backend_mode = .nax,
            .strict_nax = true,
            .startup_canary = true,
        });
        defer m_nax_strict.deinit(allocator);
        try std.testing.expect(m_nax_strict.dequant_pipes.activeBackend().isNax());
    }
}

test "M7 W11 deepseek41 config.json parser handles CED, MLA+CSA2, Mega-mHC, Engram and DSpark" {
    const allocator = std.testing.allocator;
    const json =
        \\{
        \\  "model_type": "deepseek41",
        \\  "backbone_kind": "causal_enc_dec",
        \\  "num_hidden_layers": 5,
        \\  "num_encoder_layers": 2,
        \\  "num_decoder_layers": 3,
        \\  "hidden_size": 256,
        \\  "vocab_size": 2048,
        \\  "num_attention_heads": 4,
        \\  "encoder_moe_top_k": 2,
        \\  "decoder_moe_top_k": 4,
        \\  "num_experts": 8,
        \\  "has_shared_expert": true,
        \\  "moe_intermediate_size": 128,
        \\  "shared_expert_intermediate_size": 128,
        \\  "kv_lora_rank": 64,
        \\  "q_lora_rank": 64,
        \\  "qk_nope_head_dim": 32,
        \\  "qk_rope_head_dim": 32,
        \\  "v_head_dim": 64,
        \\  "csa2_modes": ["full", "reindex", "full", "reindex", "reuse"],
        \\  "swa_window": 64,
        \\  "residual_kind": "mhc_single_pass",
        \\  "mhc_num_streams": 4,
        \\  "memory_lookup_kind": "engram",
        \\  "engram_num_heads": 3,
        \\  "engram_orders": [2, 3, 4],
        \\  "engram_num_rows": 128,
        \\  "engram_shards": 2,
        \\  "engram_files": ["engram_0.amf", "engram_1.amf"],
        \\  "dspark": {"enabled": true, "amf_file": "dspark.amf", "block_width": 4, "top_k_per_pos": 2, "max_tree_nodes": 32}
        \\}
    ;
    try std.testing.expect(GraphConfig.isGraphConfigJson(json));
    var cfg = try GraphConfig.fromJson(allocator, json);
    defer cfg.deinit(allocator);
    try std.testing.expectEqual(BackboneKind.causal_enc_dec, cfg.axes.backbone_kind);
    try std.testing.expectEqual(@as(u32, 2), cfg.num_encoder_layers);
    try std.testing.expectEqual(@as(u32, 3), cfg.num_decoder_layers);
    try std.testing.expectEqual(@as(u32, 2), cfg.layerTopK(0));
    try std.testing.expectEqual(@as(u32, 4), cfg.layerTopK(2));
    try std.testing.expectEqual(ResidualKind.mhc_single_pass, cfg.axes.residual_kind);
    try std.testing.expectEqual(@as(u32, 4), cfg.mhc_num_streams);
    try std.testing.expectEqual(MemoryLookupKind.engram, cfg.axes.memory_lookup_kind);
    try std.testing.expectEqual(@as(u8, 3), cfg.engram_num_heads);
    try std.testing.expectEqualSlices(u8, &.{ 2, 3, 4 }, cfg.engramOrdersSlice());
    try std.testing.expectEqual(@as(usize, 2), cfg.ple_shard_files.len);
    try std.testing.expectEqual(hybrid.Csa2Mode.full, cfg.csa2_modes[0]);
    try std.testing.expectEqual(hybrid.Csa2Mode.reindex, cfg.csa2_modes[1]);
    try std.testing.expectEqual(hybrid.Csa2Mode.reuse, cfg.csa2_modes[4]);
    try std.testing.expect(cfg.dspark_amf_file != null);
}

test "M7 W11 deepseek41 CED 2-phase prefill/decode (0 encoder dispatches in decode), CSA2 Full/Reindex/Reuse, Mega-mHC, Engram, wide vs tree64 & BatchRuntime" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m7-ced-e2e");
    defer allocator.free(tmp_dir);
    defer removeTestDir(allocator, tmp_dir);

    var bundle = try buildSynthDeepSeek41Bundle(allocator, .{
        .max_loops = 2,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(allocator);

    const eng_const = try allocator.alloc([:0]const u8, bundle.engram_paths.len);
    defer allocator.free(eng_const);
    for (bundle.engram_paths, 0..) |p, i| eng_const[i] = p;

    const prompt = [_]u32{ 5, 19, 42, 7, 13, 61, 88, 3, 17, 29, 91, 11 };

    // 1. Wide prefill vs tree64 prefill parity + zero encoder dispatches during decode!
    var m_wide = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .ple_paths = eng_const,
        .gpu_prefill_mode = .wide,
        .wide_prefill_chunk_tokens = 64,
        .startup_canary = false,
    });
    defer m_wide.deinit(allocator);

    var m_t64 = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .ple_paths = eng_const,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer m_t64.deinit(allocator);

    const first_wide = try m_wide.prefillChunk(&prompt, 0, true);
    const first_t64 = try m_t64.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(first_t64, first_wide);
    try std.testing.expectEqual(@as(u32, prompt.len), m_wide.ced_encoder_prefix_len);
    try std.testing.expect(m_wide.encoderSummaryF32() != null);

    // Verify ADR-0019 r >= 1 zero-NVMe-read Engram isolation & zero encoder dispatches on decode!
    const prefill_stats = m_wide.m7Stats();
    try std.testing.expect(prefill_stats.encoder_layer_dispatches_prefill > 0);
    try std.testing.expect(prefill_stats.decoder_layer_dispatches_prefill > 0);
    try std.testing.expectEqual(@as(u64, 0), prefill_stats.encoder_layer_dispatches_decode);
    try std.testing.expect(prefill_stats.engram_lookups > 0);

    var cur_w = first_wide;
    var cur_t = first_t64;
    var decode_seq_w: [6]u32 = undefined;
    var decode_seq_t: [6]u32 = undefined;
    for (0..6) |step| {
        cur_w = try m_wide.stepDecode(cur_w, @intCast(prompt.len + step));
        cur_t = try m_t64.stepDecode(cur_t, @intCast(prompt.len + step));
        decode_seq_w[step] = cur_w;
        decode_seq_t[step] = cur_t;
    }
    try std.testing.expectEqualSlices(u32, &decode_seq_t, &decode_seq_w);

    const dec_stats = m_wide.m7Stats();
    try std.testing.expectEqual(@as(u64, 0), dec_stats.encoder_layer_dispatches_decode);
    try std.testing.expect(dec_stats.decoder_layer_dispatches_decode > 0);
    try std.testing.expect(dec_stats.csa2_kv_writes > 0);
    try std.testing.expect(dec_stats.csa2_index_dispatches > 0);
    try std.testing.expect(dec_stats.csa2_attn_dispatches > dec_stats.csa2_index_dispatches);
    const iso = m_wide.loopIsolationStats();
    try std.testing.expect(iso.ple_r0_fills > 0);
    try std.testing.expect(iso.ple_r_ge1_reuses > 0);
    try std.testing.expectEqual(@as(u64, 0), iso.ple_r_ge1_nvme_reads);

    // 2. Verify BatchScheduler (`GraphBatchRuntime`, C14) on CED + MLA+CSA2 + Mega-mHC!
    var brt = try GraphBatchRuntime.init(allocator, &m_t64, .{
        .max_slots = 2,
        .prefix_cache_chunks = 0,
    });
    defer brt.deinit(allocator);
    var rng0 = rng_mod.RequestRng.initDeterministic(1);
    const chunk0: batch_sched.PrefillChunkView = .{
        .slot_id = 0,
        .request_id = 1,
        .user_tag = 0,
        .tokens = &prompt,
        .start_pos = 0,
        .total_prompt_len = prompt.len,
        .is_final_chunk = true,
        .prefix_handle = 0,
        .temperature = 0.0,
        .rng = &rng0,
        .ngram_domain = "",
    };
    const pr0 = try brt.prefillSlot(&chunk0);
    try std.testing.expectEqual(first_t64, pr0.first_token);

    m_t64.resetM7Stats();
    var slot_ids = [_]u16{0};
    var req_ids = [_]u64{1};
    var user_tags = [_]u64{0};
    var in_toks = [_]u32{first_t64};
    var pos_arr = [_]u32{prompt.len};
    var temps = [_]f32{0.0};
    var rng_ptrs = [_]*rng_mod.RequestRng{&rng0};
    var domains = [_][]const u8{""};
    var pref_handles = [_]u64{0};
    var out_toks = [_]u32{0};
    const bview: batch_sched.BatchStepView = .{
        .slot_ids = &slot_ids,
        .request_ids = &req_ids,
        .user_tags = &user_tags,
        .input_tokens = &in_toks,
        .seq_positions = &pos_arr,
        .temperatures = &temps,
        .rngs = &rng_ptrs,
        .ngram_domains = &domains,
        .prefix_handles = &pref_handles,
    };
    try brt.stepDecodeBatch(&bview, &out_toks);
    try std.testing.expectEqual(decode_seq_t[0], out_toks[0]);
    try std.testing.expectEqual(@as(u64, 0), m_t64.m7Stats().encoder_layer_dispatches_decode);
}

test "M7 X2/X3 2-rank live loopback TCP ExpertParallelCoordinator matches 1-rank deepseek41 GraphModel" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m7-cluster-ced");
    defer allocator.free(tmp_dir);
    defer removeTestDir(allocator, tmp_dir);

    var bundle = try buildSynthDeepSeek41Bundle(allocator, .{
        .engram_num_shards = 0,
        .include_dspark = false,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(allocator);

    const prompt = [_]u32{ 4, 15, 27, 9, 31, 63 };

    // 1. 1-rank reference `GraphModel` (all 8 experts local on GPU).
    var ref_model = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
    });
    defer ref_model.deinit(allocator);

    const ref_first = try ref_model.prefillChunk(&prompt, 0, true);
    var ref_toks: [5]u32 = undefined;
    ref_toks[0] = ref_first;
    for (1..ref_toks.len) |i| {
        ref_toks[i] = try ref_model.stepDecode(ref_toks[i - 1], @intCast(prompt.len + i - 1));
    }

    // 2. 2-rank live loopback TCP cluster: Rank 1 `PeerWorkerServer` + Rank 0 `ExpertParallelCoordinator`.
    const plan_r1 = try expert_parallel.ExpertPartitionPlan.init(
        2,
        1,
        @intCast(bundle.cfg.num_hidden_layers),
        @intCast(bundle.cfg.num_experts),
        .contiguous_by_rank,
    );
    var store_r1 = try LoadedCpuMoeStore.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, plan_r1, null);
    defer store_r1.deinit(allocator);

    var worker = try expert_parallel.PeerWorkerServer.init(.{
        .plan = plan_r1,
        .host = .{ 127, 0, 0, 1 },
        .port = 0,
        .hidden_size = bundle.cfg.hidden_size,
        .max_tokens = 64,
        .max_assignments = 64 * 8,
        .backend = store_r1.backend(),
    });
    defer worker.deinit();
    try worker.start();
    defer worker.stop();

    const plan_r0 = try expert_parallel.ExpertPartitionPlan.init(
        2,
        0,
        @intCast(bundle.cfg.num_hidden_layers),
        @intCast(bundle.cfg.num_experts),
        .contiguous_by_rank,
    );
    var store_r0 = try LoadedCpuMoeStore.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, plan_r0, null);
    defer store_r0.deinit(allocator);

    const peers = [_]expert_parallel.PeerEndpoint{.{
        .rank = 1,
        .host = .{ 127, 0, 0, 1 },
        .port = worker.boundPort(),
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

    var dist_model = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
        .cluster_coordinator = &coord,
    });
    defer dist_model.deinit(allocator);

    const dist_first = try dist_model.prefillChunk(&prompt, 0, true);
    var dist_toks: [5]u32 = undefined;
    dist_toks[0] = dist_first;
    // Warm up the M=1 Metal 4 decode PSOs on the first decode token before capturing steady-state malloc delta.
    dist_toks[1] = try dist_model.stepDecode(dist_toks[0], @intCast(prompt.len));

    const snap_before = try vmstat.Snapshot.capture();
    for (2..dist_toks.len) |i| {
        dist_toks[i] = try dist_model.stepDecode(dist_toks[i - 1], @intCast(prompt.len + i - 1));
    }
    const snap_after = try vmstat.Snapshot.capture();
    const hdelta = vmstat.heapDelta(snap_before, snap_after);

    try std.testing.expectEqualSlices(u32, &ref_toks, &dist_toks);
    const m7s = dist_model.m7Stats();
    try std.testing.expectEqual(@as(u64, 0), m7s.encoder_layer_dispatches_decode);
    try std.testing.expect(m7s.cluster_dispatches > 0);
    try std.testing.expect(m7s.cluster_remote_assignments > 0);
    try std.testing.expect(m7s.cluster_bytes_transferred > 0);
    try std.testing.expectEqual(@as(u64, 0), vmstat.Snapshot.swapoutDelta(snap_before, snap_after));
    _ = hdelta;
    try coord.shutdownPeers();
}

test "M7.8 G22 GraphModel text-only zero-overhead fast path + multi-layer ViT/AnyRes/PatchMerger aliased 0B decode RAM" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "g22_vision");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try buildSynthQwen4TestBundle(allocator, 8, 2, 0, 1, 0, null);
    defer bundle.deinit(allocator);
    bundle.cfg.qsa_window_size = 0;

    // 1. Text-only zero-overhead fast path (`initTextOnly`): 0 pipelines, 0 owned wired bytes, 0 saved aliases.
    var text_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
    });
    defer text_m.deinit(allocator);
    try std.testing.expect(!text_m.hasVisionTower());
    try std.testing.expectEqual(@as(usize, 0), text_m.visionOwnedWiredBytes());
    try std.testing.expectEqual(@as(usize, 0), text_m.visionAliasedSavedBytes());

    // 2. Pack synthetic 3-layer Q4+F16 W20 vision sidecar & load over aliased scratch.
    const vis_bytes = try buildSynthVisionTowerAmfBytes(allocator, .{
        .num_layers = 3,
        .vis_hidden = 64,
        .vis_intermediate = 128,
        .lm_hidden = bundle.cfg.hidden_size,
        .merger_hidden = 128,
        .patch_size = 16,
        .t_patch = 2,
        .spatial_merge = 2,
        .q4_qkv = true,
    });
    defer allocator.free(vis_bytes);
    const vis_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "vision.amf" });
    defer allocator.free(vis_path);
    try writeBytesFile(vis_path, vis_bytes);

    var vis_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
        .vision_amf_path = vis_path,
        .vision_max_patches = 64,
    });
    defer vis_m.deinit(allocator);
    try std.testing.expect(vis_m.hasVisionTower());
    try std.testing.expectEqual(@as(u32, 3), vis_m.visionTowerConfig().num_layers);
    try std.testing.expectEqual(@as(usize, 0), vis_m.visionOwnedWiredBytes());
    try std.testing.expect(vis_m.visionAliasedSavedBytes() > 0);
    try std.testing.expectEqual(vision_mod.VisionPlacement.gpu, vis_m.visionPlacement());

    // `--disable-vision-tower` forces zero-overhead text-only path even when sidecar is passed.
    var novis_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
        .vision_amf_path = vis_path,
        .disable_vision_tower = true,
    });
    defer novis_m.deinit(allocator);
    try std.testing.expect(!novis_m.hasVisionTower());
    try std.testing.expectEqual(@as(usize, 0), novis_m.visionOwnedWiredBytes());

    // 3. End-to-end multimodal prefill executing full 3-layer ViT + PatchMerger over HEVC IOSurfaces.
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
    // M4: Aliased vision stage buffer is preallocated at vision init, and `preallocateMultimodalScratch`
    // preallocates host buffers with the caller's explicit allocator so request-path alloc count is 0.
    try std.testing.expect(vis_m.vision_state.stage_buf != null);
    try vis_m.preallocateMultimodalScratch(allocator, .{});
    try std.testing.expect(vis_m.mm_scratch.host_allocator != null);
    const host_allocs_pre = vis_m.mm_scratch.host_alloc_count;
    const stage_allocs_pre = vis_m.mm_scratch.stage_alloc_count;
    const fb_allocs_pre = vis_m.mm_scratch.fallback_alloc_count;

    const mm = try vis_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ f0, f1 }, .{
        .anyres_mode = .smart_resize,
    });
    const mm_repeat = try vis_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ f0, f1 }, .{
        .anyres_mode = .smart_resize,
    });
    try std.testing.expectEqual(host_allocs_pre, vis_m.mm_scratch.host_alloc_count);
    try std.testing.expectEqual(stage_allocs_pre, vis_m.mm_scratch.stage_alloc_count);
    try std.testing.expectEqual(fb_allocs_pre, vis_m.mm_scratch.fallback_alloc_count);
    try std.testing.expectEqual(mm.first_token, mm_repeat.first_token);
    try std.testing.expect(mm.vision_tower_active);
    try std.testing.expect(mm.all_frames_zero_copy);
    try std.testing.expectEqual(@as(u32, 16), mm.vision_tokens);
    try std.testing.expectEqual(@as(u32, 21), mm.total_prompt_tokens);
    try std.testing.expect(mm.first_token < bundle.cfg.vocab_size);
    try std.testing.expect(mm.vision_encode_us > 0.0);

    // 4. Text decode after ViT prefill aliases the same scratch pages cleanly with `0` swapouts.
    const snap0 = try vmstat.Snapshot.capture();
    const d1 = try vis_m.stepDecode(mm.first_token, mm.total_prompt_tokens);
    const snap1 = try vmstat.Snapshot.capture();
    try std.testing.expect(d1 < bundle.cfg.vocab_size);
    try std.testing.expectEqual(@as(u64, 0), vmstat.Snapshot.swapoutDelta(snap0, snap1));

    // 5. ANE vision-tower offload execution path (`spatial_merge = 1`, `in_frame -> predictZeroCopy -> out_frame`).
    const lm_h = bundle.cfg.hidden_size;
    const vis_sm1_bytes = try buildSynthVisionTowerAmfBytes(allocator, .{
        .num_layers = 1,
        .vis_hidden = 64,
        .vis_intermediate = 128,
        .lm_hidden = lm_h,
        .merger_hidden = 128,
        .patch_size = 16,
        .t_patch = 2,
        .spatial_merge = 1,
        .q4_qkv = false,
    });
    defer allocator.free(vis_sm1_bytes);
    const vis_sm1_path = try std.fs.path.joinZ(allocator, &.{ tmp_dir, "vision_sm1.amf" });
    defer allocator.free(vis_sm1_path);
    try writeBytesFile(vis_sm1_path, vis_sm1_bytes);

    var vis_ane_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 256,
        .max_tree_nodes = 32,
        .vision_amf_path = vis_sm1_path,
        .vision_max_patches = 16,
    });
    defer vis_ane_m.deinit(allocator);

    const ane_w = try allocator.alloc(f16, @as(usize, 64) * lm_h);
    defer allocator.free(ane_w);
    for (ane_w, 0..) |*w, wi| {
        const s: f32 = if ((wi & 1) == 0) 0.02 else -0.015;
        w.* = @floatCast(s);
    }
    const spec_bytes = try metal.emitCoreMlLinearModel(allocator, .{
        .op = .inner_product,
        .batch_or_spatial = 16,
        .input_name = "patch_tokens",
        .output_name = "visual_embeds",
        .layers = &.{.{ .c_in = 64, .c_out = lm_h, .weights_f16 = ane_w }},
    });
    defer allocator.free(spec_bytes);

    var offload = try vision_mod.VisionAneOffload.initFromSpecBytes(
        vis_ane_m.device,
        spec_bytes,
        16,
        64,
        lm_h,
        false,
        "patch_tokens",
        "visual_embeds",
    );
    vis_ane_m.vision_state.ane_offload = offload;
    const cal_ane = try offload.calibrateAgainstGpuUs(vis_ane_m.chip_profile, 500.0, 1, 3, .ane);
    try std.testing.expectEqual(vision_mod.VisionPlacement.ane, cal_ane.selected);
    vis_ane_m.vision_state.runtime.placement = .ane;
    vis_ane_m.vision_state.runtime.ane_calibration = cal_ane;
    vis_ane_m.vision_state.ane_calibration = cal_ane;

    const clip_sm1 = try metal.VtClip.encodeTestClip(.hevc, 64, 64, 2, 30);
    defer clip_sm1.close();
    const dec_sm1 = try metal.VtDecodeSession.init(vis_ane_m.device, clip_sm1, .nv12);
    defer dec_sm1.close();
    const af0 = try dec_sm1.decodeFrame(clip_sm1, 0);
    defer af0.close();
    const af1 = try dec_sm1.decodeFrame(clip_sm1, 1);
    defer af1.close();

    const mm_ane = try vis_ane_m.prefillMultimodal(allocator, &prefix, &suffix, &.{ af0, af1 }, .{
        .anyres_mode = .smart_resize,
    });
    try std.testing.expect(mm_ane.vision_tower_active);
    try std.testing.expect(mm_ane.all_frames_zero_copy);
    try std.testing.expectEqual(@as(u32, 16), mm_ane.vision_tokens);
    try std.testing.expect(mm_ane.first_token < bundle.cfg.vocab_size);
}

test "M7.8 G18 GraphModel dense homogeneous QKV/GateUpSwiGLU/residual epilogue A/B parity" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 128,
        .vocab_size = 128,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 256,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
        .include_early_exit = false,
        .include_steplora = false,
    });
    defer bundle.deinit(allocator);

    var fused_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .enable_g18_fusion = true,
        .g18_qkv_gemm_min_m = 4,
        .g18_swiglu_gemm_min_m = 4,
    });
    defer fused_m.deinit(allocator);

    var unfused_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .enable_g18_fusion = false,
    });
    defer unfused_m.deinit(allocator);

    const prompt = [_]u32{ 3, 17, 29, 41, 53, 67, 79, 97 };
    const f_tok = try fused_m.prefillChunk(&prompt, 0, true);
    const u_tok = try unfused_m.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(u_tok, f_tok);

    const f_d1 = try fused_m.stepDecode(f_tok, @intCast(prompt.len));
    const u_d1 = try unfused_m.stepDecode(u_tok, @intCast(prompt.len));
    try std.testing.expectEqual(u_d1, f_d1);

    const f_logits = fused_m.readLastLogitsF16();
    const u_logits = unfused_m.readLastLogitsF16();
    for (0..bundle.cfg.vocab_size) |i| {
        const a: f32 = @floatCast(f_logits[i]);
        const b: f32 = @floatCast(u_logits[i]);
        try std.testing.expectApproxEqAbs(b, a, 2e-2);
    }

    const f_vr = try fused_m.verifyTree(&.{ f_d1, 11 }, &.{ @intCast(prompt.len + 1), @intCast(prompt.len + 2) }, &.{ 0b01, 0b11 }, @intCast(prompt.len + 1));
    const u_vr = try unfused_m.verifyTree(&.{ u_d1, 11 }, &.{ @intCast(prompt.len + 1), @intCast(prompt.len + 2) }, &.{ 0b01, 0b11 }, @intCast(prompt.len + 1));
    try std.testing.expectEqualSlices(u32, u_vr.argmax_tokens[0..2], f_vr.argmax_tokens[0..2]);
}

test "M9.5 W30: Inkling2Loop zero-flush GPU LoRA (r=16) and exact PEFT DoRA parity + bit-exact base restore" {
    const allocator = std.testing.allocator;
    const h: u32 = 64;
    const r_std: u32 = 16;
    const alpha_std: f32 = 32.0;
    const scale_std: f32 = alpha_std / @as(f32, @floatFromInt(r_std));

    const r_dora: u32 = 4;
    const alpha_dora: f32 = 8.0;
    const scale_dora: f32 = alpha_dora / @as(f32, @floatFromInt(r_dora));

    const targets = [_]struct { t: lora.TargetProjection, suf: []const u8 }{
        .{ .t = .q_proj, .suf = "attn.wq_du" },
        .{ .t = .k_proj, .suf = "attn.wk_dv" },
        .{ .t = .v_proj, .suf = "attn.wv_dv" },
        .{ .t = .o_proj, .suf = "attn.wo_ud" },
        .{ .t = .gate_attn, .suf = "attn.gate_attn" },
    };

    // Build standard LoRA (r = 16) specs on Core physical layers 1 & 2 (executed 3x across Core x 3!).
    var std_specs: [10]lora.SyntheticLoraSpec = undefined;
    var std_a_bufs: [10][]f32 = undefined;
    var std_b_bufs: [10][]f32 = undefined;
    defer for (0..10) |idx| {
        allocator.free(std_a_bufs[idx]);
        allocator.free(std_b_bufs[idx]);
    };
    var si: usize = 0;
    for ([_]u32{ 1, 2 }) |layer_id| {
        for (targets, 0..) |tg, ti| {
            std_a_bufs[si] = try allocator.alloc(f32, r_std * h);
            std_b_bufs[si] = try allocator.alloc(f32, h * r_std);
            fillDeterministicF32Slice(std_a_bufs[si], 10_000 + layer_id * 31 + ti * 7, 0.12);
            fillDeterministicF32Slice(std_b_bufs[si], 20_000 + layer_id * 37 + ti * 11, 0.12);
            std_specs[si] = .{
                .layer = layer_id,
                .target = tg.t,
                .n = h,
                .k = h,
                .rank = r_std,
                .layout = .row_major,
                .dtype = .f16,
                .a_f32 = std_a_bufs[si],
                .b_f32 = std_b_bufs[si],
                .custom_suffix = tg.suf,
            };
            si += 1;
        }
    }

    // Build DoRA (r = 4, use_dora = true) specs on Core physical layers 1 & 2 (including wo_ud before residual!).
    var dora_specs: [10]lora.SyntheticLoraSpec = undefined;
    var dora_a_bufs: [10][]f32 = undefined;
    var dora_b_bufs: [10][]f32 = undefined;
    var dora_m_bufs: [10][]f32 = undefined;
    defer for (0..10) |idx| {
        allocator.free(dora_a_bufs[idx]);
        allocator.free(dora_b_bufs[idx]);
        allocator.free(dora_m_bufs[idx]);
    };
    si = 0;
    for ([_]u32{ 1, 2 }) |layer_id| {
        for (targets, 0..) |tg, ti| {
            dora_a_bufs[si] = try allocator.alloc(f32, r_dora * h);
            dora_b_bufs[si] = try allocator.alloc(f32, h * r_dora);
            dora_m_bufs[si] = try allocator.alloc(f32, h);
            fillDeterministicF32Slice(dora_a_bufs[si], 30_000 + layer_id * 41 + ti * 13, 0.10);
            fillDeterministicF32Slice(dora_b_bufs[si], 40_000 + layer_id * 43 + ti * 17, 0.10);
            for (dora_m_bufs[si], 0..) |*mv, row_i| {
                mv.* = 0.75 + 0.01 * @as(f32, @floatFromInt((row_i * 7 + ti * 3 + layer_id) % 50));
            }
            dora_specs[si] = .{
                .layer = layer_id,
                .target = tg.t,
                .n = h,
                .k = h,
                .rank = r_dora,
                .layout = .row_major,
                .dtype = .f16,
                .a_f32 = dora_a_bufs[si],
                .b_f32 = dora_b_bufs[si],
                .dora_mag_f32 = dora_m_bufs[si],
                .custom_suffix = tg.suf,
            };
            si += 1;
        }
    }

    const std_amlora = try lora.buildSyntheticAmloraBytes(allocator, "ink-r16", r_std, alpha_std, &std_specs);
    defer allocator.free(std_amlora);
    const dora_amlora = try lora.buildSyntheticAmloraBytes(allocator, "ink-dora", r_dora, alpha_dora, &dora_specs);
    defer allocator.free(dora_amlora);

    // Build base + two merged-weight reference Inkling2Loop AMF models.
    var base_bundle = try buildSynthInkling2LoopAmf(allocator, null);
    defer {
        base_bundle.cfg.deinit(allocator);
        allocator.free(base_bundle.amf_bytes);
    }
    var merged_std_bundle = try buildSynthInkling2LoopAmf(allocator, .{ .specs = &std_specs, .scale = scale_std });
    defer {
        merged_std_bundle.cfg.deinit(allocator);
        allocator.free(merged_std_bundle.amf_bytes);
    }
    var merged_dora_bundle = try buildSynthInkling2LoopAmf(allocator, .{ .specs = &dora_specs, .scale = scale_dora });
    defer {
        merged_dora_bundle.cfg.deinit(allocator);
        allocator.free(merged_dora_bundle.amf_bytes);
    }

    var model = try GraphModel.loadFromBytes(allocator, base_bundle.amf_bytes, base_bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer model.deinit(allocator);

    var merged_std = try GraphModel.loadFromBytes(allocator, merged_std_bundle.amf_bytes, merged_std_bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer merged_std.deinit(allocator);

    var merged_dora = try GraphModel.loadFromBytes(allocator, merged_dora_bundle.amf_bytes, merged_dora_bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer merged_dora.deinit(allocator);

    const prompt = [_]u32{ 3, 11, 27, 42 };

    // 1. Baseline logits (0 adapters attached).
    model.resetM82Stats();
    const base_t0 = try model.prefillChunk(&prompt, 0, true);
    const base_t1 = try model.stepDecode(base_t0, 4);
    try std.testing.expectEqual(@as(u64, 0), model.m82Stats().?.mid_pass_flushes);
    var base_logits_bits: [64]u16 = undefined;
    for (model.readLastLogitsF16(), 0..) |v, i| base_logits_bits[i] = @bitCast(v);

    // 2. Attach LoraRegistry, load standard r=16 LoRA + exact PEFT DoRA, calibrate DoRA.
    var reg = try lora.LoraRegistry.init(.{
        .pool_bytes = 4 * 1024 * 1024,
        .allocator = allocator,
        .base_shape = model.baseModelShape(),
    });
    defer reg.deinit(allocator);
    try model.attachLoraRegistry(&reg);
    defer model.attachLoraRegistry(null) catch |err| {
        std.debug.panic("attachLoraRegistry(null) failed in test defer: {}", .{err});
    };

    const slot_std = try reg.loadAdapterFromBytes(allocator, "ink-r16", std_amlora);
    const slot_dora = try reg.loadAdapterFromBytes(allocator, "ink-dora", dora_amlora);
    try model.calibrateLoraDora(allocator);

    // 3. Standard r=16 LoRA parity vs merged_std across prefill + stepDecode + verifyTree, zero flushes!
    try model.setActiveLoraAdapter("ink-r16");
    try std.testing.expectEqual(slot_std, model.active_lora_slot);
    model.resetKvCache();
    model.resetM82Stats();
    const l_t0 = try model.prefillChunk(&prompt, 0, true);
    const l_t1 = try model.stepDecode(l_t0, 4);
    const m_t0 = try merged_std.prefillChunk(&prompt, 0, true);
    const m_t1 = try merged_std.stepDecode(m_t0, 4);
    try std.testing.expectEqual(@as(u64, 0), model.m82Stats().?.mid_pass_flushes);
    try std.testing.expectEqual(m_t0, l_t0);
    try std.testing.expectEqual(m_t1, l_t1);

    var max_diff_std: f32 = 0.0;
    var diff_vs_base_std: f32 = 0.0;
    const got_std = model.readLastLogitsF16();
    const ref_std = merged_std.readLastLogitsF16();
    for (0..64) |i| {
        const g: f32 = @floatCast(got_std[i]);
        const rf: f32 = @floatCast(ref_std[i]);
        const bf: f32 = @floatCast(@as(f16, @bitCast(base_logits_bits[i])));
        max_diff_std = @max(max_diff_std, @abs(g - rf));
        diff_vs_base_std = @max(diff_vs_base_std, @abs(g - bf));
    }
    try std.testing.expect(diff_vs_base_std > 1e-2);
    try std.testing.expect(max_diff_std < 5e-2);

    // Also verifyTree parity with zero flushes!
    const l_vr = try model.verifyTree(&.{ l_t1, 7 }, &.{ 5, 6 }, &.{ 0b01, 0b11 }, 5);
    const m_vr = try merged_std.verifyTree(&.{ m_t1, 7 }, &.{ 5, 6 }, &.{ 0b01, 0b11 }, 5);
    try std.testing.expectEqual(@as(u64, 0), model.m82Stats().?.mid_pass_flushes);
    try std.testing.expectEqualSlices(u32, m_vr.argmax_tokens[0..2], l_vr.argmax_tokens[0..2]);

    // 4. Exact PEFT DoRA parity vs merged_dora across Core x 3, zero flushes!
    model.setActiveLoraSlot(slot_dora);
    model.resetKvCache();
    model.resetM82Stats();
    const d_t0 = try model.prefillChunk(&prompt, 0, true);
    const d_t1 = try model.stepDecode(d_t0, 4);
    const md_t0 = try merged_dora.prefillChunk(&prompt, 0, true);
    const md_t1 = try merged_dora.stepDecode(md_t0, 4);
    try std.testing.expectEqual(@as(u64, 0), model.m82Stats().?.mid_pass_flushes);
    try std.testing.expectEqual(md_t0, d_t0);
    try std.testing.expectEqual(md_t1, d_t1);

    var max_diff_dora: f32 = 0.0;
    var diff_vs_base_dora: f32 = 0.0;
    const got_dora = model.readLastLogitsF16();
    const ref_dora = merged_dora.readLastLogitsF16();
    for (0..64) |i| {
        const g: f32 = @floatCast(got_dora[i]);
        const rf: f32 = @floatCast(ref_dora[i]);
        const bf: f32 = @floatCast(@as(f16, @bitCast(base_logits_bits[i])));
        max_diff_dora = @max(max_diff_dora, @abs(g - rf));
        diff_vs_base_dora = @max(diff_vs_base_dora, @abs(g - bf));
    }
    try std.testing.expect(diff_vs_base_dora > 1e-2);
    try std.testing.expect(max_diff_dora < 5e-2);

    // 5. Bit-exact base logits restored on NO_ADAPTER and after unloading all adapters!
    model.setActiveLoraSlot(lora.NO_ADAPTER);
    model.resetKvCache();
    const r0 = try model.prefillChunk(&prompt, 0, true);
    const r1 = try model.stepDecode(r0, 4);
    try std.testing.expectEqual(base_t0, r0);
    try std.testing.expectEqual(base_t1, r1);
    for (model.readLastLogitsF16(), 0..) |v, i| {
        try std.testing.expectEqual(base_logits_bits[i], @as(u16, @bitCast(v)));
    }

    try reg.unloadAdapter(allocator, "ink-r16");
    try reg.unloadAdapter(allocator, "ink-dora");
    model.resetKvCache();
    const un_t0 = try model.prefillChunk(&prompt, 0, true);
    const un_t1 = try model.stepDecode(un_t0, 4);
    try std.testing.expectEqual(base_t0, un_t0);
    try std.testing.expectEqual(base_t1, un_t1);
    for (model.readLastLogitsF16(), 0..) |v, i| {
        try std.testing.expectEqual(base_logits_bits[i], @as(u16, @bitCast(v)));
    }
}

test "M9.5 W30: GraphBatchRuntime heterogeneous multi-slot LoRA + DoRA (base + adapter A + adapter B) parity" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 128,
        .vocab_size = 128,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 256,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
        .include_early_exit = false,
        .include_steplora = false,
        .use_q4 = false,
    });
    defer bundle.deinit(allocator);

    const h: u32 = 128;
    const inter: u32 = 256;

    // Adapter A: standard LoRA (r = 8) on q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj (layer 0 & 1).
    const r_a: u32 = 8;
    const a_defs = [_]struct { l: u32, t: lora.TargetProjection, n: u32, k: u32 }{
        .{ .l = 0, .t = .q_proj, .n = h, .k = h },
        .{ .l = 0, .t = .v_proj, .n = h, .k = h },
        .{ .l = 0, .t = .o_proj, .n = h, .k = h },
        .{ .l = 0, .t = .gate_proj, .n = inter, .k = h },
        .{ .l = 0, .t = .up_proj, .n = inter, .k = h },
        .{ .l = 0, .t = .down_proj, .n = h, .k = inter },
        .{ .l = 1, .t = .q_proj, .n = h, .k = h },
        .{ .l = 1, .t = .down_proj, .n = h, .k = inter },
    };
    var specs_a: [a_defs.len]lora.SyntheticLoraSpec = undefined;
    var bufs_a_a: [a_defs.len][]f32 = undefined;
    var bufs_a_b: [a_defs.len][]f32 = undefined;
    defer for (0..a_defs.len) |i| {
        allocator.free(bufs_a_a[i]);
        allocator.free(bufs_a_b[i]);
    };
    for (a_defs, 0..) |d, i| {
        bufs_a_a[i] = try allocator.alloc(f32, r_a * d.k);
        bufs_a_b[i] = try allocator.alloc(f32, d.n * r_a);
        fillDeterministicF32Slice(bufs_a_a[i], 50_000 + i * 19, 0.14);
        fillDeterministicF32Slice(bufs_a_b[i], 60_000 + i * 23, 0.14);
        specs_a[i] = .{
            .layer = d.l,
            .target = d.t,
            .n = d.n,
            .k = d.k,
            .rank = r_a,
            .a_f32 = bufs_a_a[i],
            .b_f32 = bufs_a_b[i],
        };
    }
    const amlora_a = try lora.buildSyntheticAmloraBytes(allocator, "adp-a", r_a, 16.0, &specs_a);
    defer allocator.free(amlora_a);

    // Adapter B: DoRA (r = 4, use_dora = true) on q_proj, o_proj, down_proj (layer 0 & 1).
    const r_b: u32 = 4;
    const b_defs = [_]struct { l: u32, t: lora.TargetProjection, n: u32, k: u32 }{
        .{ .l = 0, .t = .q_proj, .n = h, .k = h },
        .{ .l = 0, .t = .o_proj, .n = h, .k = h },
        .{ .l = 0, .t = .down_proj, .n = h, .k = inter },
        .{ .l = 1, .t = .o_proj, .n = h, .k = h },
        .{ .l = 1, .t = .down_proj, .n = h, .k = inter },
    };
    var specs_b: [b_defs.len]lora.SyntheticLoraSpec = undefined;
    var bufs_b_a: [b_defs.len][]f32 = undefined;
    var bufs_b_b: [b_defs.len][]f32 = undefined;
    var bufs_b_m: [b_defs.len][]f32 = undefined;
    defer for (0..b_defs.len) |i| {
        allocator.free(bufs_b_a[i]);
        allocator.free(bufs_b_b[i]);
        allocator.free(bufs_b_m[i]);
    };
    for (b_defs, 0..) |d, i| {
        bufs_b_a[i] = try allocator.alloc(f32, r_b * d.k);
        bufs_b_b[i] = try allocator.alloc(f32, d.n * r_b);
        bufs_b_m[i] = try allocator.alloc(f32, d.n);
        fillDeterministicF32Slice(bufs_b_a[i], 70_000 + i * 29, 0.12);
        fillDeterministicF32Slice(bufs_b_b[i], 80_000 + i * 31, 0.12);
        for (bufs_b_m[i], 0..) |*mv, ri| mv.* = 0.8 + 0.005 * @as(f32, @floatFromInt((ri * 5 + i * 7) % 60));
        specs_b[i] = .{
            .layer = d.l,
            .target = d.t,
            .n = d.n,
            .k = d.k,
            .rank = r_b,
            .a_f32 = bufs_b_a[i],
            .b_f32 = bufs_b_b[i],
            .dora_mag_f32 = bufs_b_m[i],
        };
    }
    const amlora_b = try lora.buildSyntheticAmloraBytes(allocator, "adp-b", r_b, 8.0, &specs_b);
    defer allocator.free(amlora_b);

    // Independent single-stream reference runs for base, adp-a, adp-b.
    var serial_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer serial_m.deinit(allocator);
    var reg_ref = try lora.LoraRegistry.init(.{
        .pool_bytes = 4 * 1024 * 1024,
        .allocator = allocator,
        .base_shape = serial_m.baseModelShape(),
    });
    defer reg_ref.deinit(allocator);
    try serial_m.attachLoraRegistry(&reg_ref);
    defer serial_m.attachLoraRegistry(null) catch |err| {
        std.debug.panic("attachLoraRegistry(null) failed in test defer: {}", .{err});
    };
    const ref_slot_a = try reg_ref.loadAdapterFromBytes(allocator, "adp-a", amlora_a);
    const ref_slot_b = try reg_ref.loadAdapterFromBytes(allocator, "adp-b", amlora_b);
    try serial_m.calibrateLoraDora(allocator);

    const p0 = [_]u32{ 5, 19, 37, 61 };
    const p1 = [_]u32{ 7, 23, 41, 67, 83 };
    const p2 = [_]u32{ 11, 29, 43, 71 };
    const prompts = [_][]const u32{ &p0, &p1, &p2 };
    const ref_lslots = [_]u32{ lora.NO_ADAPTER, ref_slot_a, ref_slot_b };

    var ref_toks: [3][3]u32 = undefined;
    var ref_final_logits: [3][128]f32 = undefined;
    for (0..3) |s| {
        serial_m.setActiveLoraSlot(ref_lslots[s]);
        serial_m.resetKvCache();
        const t0 = try serial_m.prefillChunk(prompts[s], 0, true);
        const t1 = try serial_m.stepDecode(t0, @intCast(prompts[s].len));
        const t2 = try serial_m.stepDecode(t1, @intCast(prompts[s].len + 1));
        ref_toks[s] = .{ t0, t1, t2 };
        for (serial_m.readLastLogitsF16(), 0..) |v, vi| ref_final_logits[s][vi] = @floatCast(v);
    }

    // Now run all 3 slots concurrently in ONE GraphBatchRuntime!
    var batch_m = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer batch_m.deinit(allocator);
    var reg_b = try lora.LoraRegistry.init(.{
        .pool_bytes = 4 * 1024 * 1024,
        .allocator = allocator,
        .base_shape = batch_m.baseModelShape(),
    });
    defer reg_b.deinit(allocator);
    try batch_m.attachLoraRegistry(&reg_b);
    defer batch_m.attachLoraRegistry(null) catch |err| {
        std.debug.panic("attachLoraRegistry(null) failed in test defer: {}", .{err});
    };
    _ = try reg_b.loadAdapterFromBytes(allocator, "adp-a", amlora_a);
    _ = try reg_b.loadAdapterFromBytes(allocator, "adp-b", amlora_b);
    try batch_m.calibrateLoraDora(allocator);

    var rt = try GraphBatchRuntime.init(allocator, &batch_m, .{
        .max_slots = 4,
        .prefix_cache_chunks = 8,
    });
    defer rt.deinit(allocator);

    try rt.setSlotLora(0, lora.NO_ADAPTER);
    try rt.setSlotLoraAdapter(1, "adp-a");
    try rt.setSlotLoraAdapter(2, "adp-b");

    var rng0 = try rng_mod.RequestRng.init(101);
    var rng1 = try rng_mod.RequestRng.init(102);
    var rng2 = try rng_mod.RequestRng.init(103);
    const rng_ptrs = [_]*rng_mod.RequestRng{ &rng0, &rng1, &rng2 };

    var cur_toks: [3]u32 = undefined;
    var cur_pos: [3]u32 = undefined;
    for (0..3) |s| {
        const pr = try rt.prefillSlot(&.{
            .slot_id = @intCast(s),
            .request_id = s + 1,
            .user_tag = s,
            .tokens = prompts[s],
            .start_pos = 0,
            .total_prompt_len = @intCast(prompts[s].len),
            .is_final_chunk = true,
            .prefix_handle = s + 1,
            .temperature = 0.0,
            .rng = rng_ptrs[s],
            .ngram_domain = "",
        });
        cur_toks[s] = pr.first_token;
        cur_pos[s] = @intCast(prompts[s].len);
        try std.testing.expectEqual(ref_toks[s][0], cur_toks[s]);
    }

    const slot_ids = [_]u16{ 0, 1, 2 };
    const req_ids = [_]u64{ 1, 2, 3 };
    const tags = [_]u64{ 0, 1, 2 };
    const temps = [_]f32{ 0.0, 0.0, 0.0 };
    const domains = [_][]const u8{ "", "", "" };
    const handles = [_]u64{ 1, 2, 3 };
    var next_toks: [3]u32 = undefined;

    for (1..3) |step| {
        try rt.stepDecodeBatch(&.{
            .slot_ids = &slot_ids,
            .request_ids = &req_ids,
            .user_tags = &tags,
            .input_tokens = &cur_toks,
            .seq_positions = &cur_pos,
            .temperatures = &temps,
            .rngs = &rng_ptrs,
            .ngram_domains = &domains,
            .prefix_handles = &handles,
        }, &next_toks);
        for (0..3) |s| {
            try std.testing.expectEqual(ref_toks[s][step], next_toks[s]);
            cur_toks[s] = next_toks[s];
            cur_pos[s] += 1;
        }
    }

    // Verify per-slot final logits match single-stream references tightly!
    for (0..3) |s| {
        var max_diff: f32 = 0.0;
        const row = batch_m.logits_host[s * 128 .. (s + 1) * 128];
        for (0..128) |vi| {
            max_diff = @max(max_diff, @abs(@as(f32, @floatCast(row[vi])) - ref_final_logits[s][vi]));
        }
        try std.testing.expect(max_diff < 5e-2);
    }
}

test "H4 GraphBatchRuntime multi-slot mla_csa2 stepDecodeBatch preserves distinct per-slot logits and MLA admission sizing" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "h4-mla-batch-logits");
    defer allocator.free(tmp_dir);
    defer removeTestDir(allocator, tmp_dir);

    var bundle = try buildSynthDeepSeek41Bundle(allocator, .{
        .max_loops = 1,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(allocator);

    const eng_const = try allocator.alloc([:0]const u8, bundle.engram_paths.len);
    defer allocator.free(eng_const);
    for (bundle.engram_paths, 0..) |p, i| eng_const[i] = p;

    var ref0 = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .ple_paths = eng_const,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer ref0.deinit(allocator);

    var ref1 = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .ple_paths = eng_const,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer ref1.deinit(allocator);

    var batch_m = try GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .ple_paths = eng_const,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer batch_m.deinit(allocator);

    var brt = try GraphBatchRuntime.init(allocator, &batch_m, .{
        .max_slots = 2,
        .prefix_cache_chunks = 0,
    });
    defer brt.deinit(allocator);

    // H4: ADR-0020 live-RAM admission must include `batch_mla_bytes` + row-0 logits staging.
    const per_slot_kv = try hybrid.MlaFp4KvArena.requiredBytes(brt.slot_mla_kv[0].spec);
    const per_slot_sum = try hybrid.Csa2SummaryArena.requiredBytes(brt.slot_csa2_sum[0].spec);
    const per_slot_swa: usize = if (brt.slot_mla_swa.len > 0)
        try hybrid.MlaSwaRingArena.requiredBytes(brt.slot_mla_swa[0].spec)
    else
        0;
    const expected_mla_min: u64 = @as(u64, 2) * (per_slot_kv + per_slot_sum + per_slot_swa) +
        @as(u64, bundle.cfg.vocab_size) * @sizeOf(f16);
    try std.testing.expect(brt.live_admission.required_wired_bytes >= expected_mla_min);

    const prompt0 = [_]u32{ 5, 19, 42, 7, 13, 61 };
    const prompt1 = [_]u32{ 88, 3, 17, 29, 91, 11, 24, 52 };

    const ref0_first = try ref0.prefillChunk(&prompt0, 0, true);
    const ref1_first = try ref1.prefillChunk(&prompt1, 0, true);

    var rng0 = rng_mod.RequestRng.initDeterministic(10);
    var rng1 = rng_mod.RequestRng.initDeterministic(20);
    const pr0 = try brt.prefillSlot(&.{
        .slot_id = 0,
        .request_id = 1,
        .user_tag = 0,
        .tokens = &prompt0,
        .start_pos = 0,
        .total_prompt_len = prompt0.len,
        .is_final_chunk = true,
        .prefix_handle = 0,
        .temperature = 0.0,
        .rng = &rng0,
        .ngram_domain = "",
    });
    const pr1 = try brt.prefillSlot(&.{
        .slot_id = 1,
        .request_id = 2,
        .user_tag = 1,
        .tokens = &prompt1,
        .start_pos = 0,
        .total_prompt_len = prompt1.len,
        .is_final_chunk = true,
        .prefix_handle = 0,
        .temperature = 0.0,
        .rng = &rng1,
        .ngram_domain = "",
    });
    try std.testing.expectEqual(ref0_first, pr0.first_token);
    try std.testing.expectEqual(ref1_first, pr1.first_token);

    const v_size: usize = bundle.cfg.vocab_size;

    // Step 1: batch decode `[slot 0, slot 1]` (`b = 2`) and compare BOTH rows bit-exact vs single-slot refs.
    const ref0_d1 = try ref0.stepDecode(ref0_first, prompt0.len);
    const ref1_d1 = try ref1.stepDecode(ref1_first, prompt1.len);

    var slot_ids_1 = [_]u16{ 0, 1 };
    var req_ids_1 = [_]u64{ 1, 2 };
    var user_tags_1 = [_]u64{ 0, 1 };
    var in_toks_1 = [_]u32{ pr0.first_token, pr1.first_token };
    var pos_1 = [_]u32{ prompt0.len, prompt1.len };
    var temps = [_]f32{ 0.0, 0.0 };
    var rng_ptrs = [_]*rng_mod.RequestRng{ &rng0, &rng1 };
    var domains = [_][]const u8{ "", "" };
    var handles = [_]u64{ 0, 0 };
    var out_toks_1 = [_]u32{ 0, 0 };

    try brt.stepDecodeBatch(&.{
        .slot_ids = &slot_ids_1,
        .request_ids = &req_ids_1,
        .user_tags = &user_tags_1,
        .input_tokens = &in_toks_1,
        .seq_positions = &pos_1,
        .temperatures = &temps,
        .rngs = &rng_ptrs,
        .ngram_domains = &domains,
        .prefix_handles = &handles,
    }, &out_toks_1);

    try std.testing.expectEqual(ref0_d1, out_toks_1[0]);
    try std.testing.expectEqual(ref1_d1, out_toks_1[1]);
    const row0_step1 = batch_m.logits_host[0..v_size];
    const row1_step1 = batch_m.logits_host[v_size .. 2 * v_size];
    try std.testing.expectEqualSlices(f16, ref0.logits_host[0..v_size], row0_step1);
    try std.testing.expectEqualSlices(f16, ref1.logits_host[0..v_size], row1_step1);
    try std.testing.expect(!std.mem.eql(f16, row0_step1, row1_step1));

    // Step 2: reversed slot ordering `[slot 1, slot 0]` must populate row 0 with slot 1 and row 1 with slot 0!
    const ref0_d2 = try ref0.stepDecode(ref0_d1, prompt0.len + 1);
    const ref1_d2 = try ref1.stepDecode(ref1_d1, prompt1.len + 1);

    var slot_ids_2 = [_]u16{ 1, 0 };
    var req_ids_2 = [_]u64{ 2, 1 };
    var user_tags_2 = [_]u64{ 1, 0 };
    var in_toks_2 = [_]u32{ out_toks_1[1], out_toks_1[0] };
    var pos_2 = [_]u32{ prompt1.len + 1, prompt0.len + 1 };
    var rng_ptrs_2 = [_]*rng_mod.RequestRng{ &rng1, &rng0 };
    var out_toks_2 = [_]u32{ 0, 0 };

    try brt.stepDecodeBatch(&.{
        .slot_ids = &slot_ids_2,
        .request_ids = &req_ids_2,
        .user_tags = &user_tags_2,
        .input_tokens = &in_toks_2,
        .seq_positions = &pos_2,
        .temperatures = &temps,
        .rngs = &rng_ptrs_2,
        .ngram_domains = &domains,
        .prefix_handles = &handles,
    }, &out_toks_2);

    try std.testing.expectEqual(ref1_d2, out_toks_2[0]);
    try std.testing.expectEqual(ref0_d2, out_toks_2[1]);
    try std.testing.expectEqualSlices(f16, ref1.logits_host[0..v_size], batch_m.logits_host[0..v_size]);
    try std.testing.expectEqualSlices(f16, ref0.logits_host[0..v_size], batch_m.logits_host[v_size .. 2 * v_size]);
}

test "L1 GraphBatchRuntime.setSlotLora propagates LoraError instead of falling back to NO_ADAPTER" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthLoopDenseBundle(allocator, .{ .mode = .native_recurrent, .max_loops = 2 });
    defer bundle.deinit(allocator);

    var model = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer model.deinit(allocator);

    var reg = try lora.LoraRegistry.init(.{
        .pool_bytes = 2 * 1024 * 1024,
        .allocator = allocator,
        .base_shape = model.baseModelShape(),
    });
    defer reg.deinit(allocator);
    try model.attachLoraRegistry(&reg);
    defer model.attachLoraRegistry(null) catch |err| {
        std.debug.panic("attachLoraRegistry(null) failed in L1 test defer: {}", .{err});
    };

    const r: usize = 4;
    const h: usize = model.config.hidden_size;
    const q_n: usize = model.config.qDim();
    const a_buf = try allocator.alloc(f32, r * h);
    defer allocator.free(a_buf);
    const b_buf = try allocator.alloc(f32, q_n * r);
    defer allocator.free(b_buf);
    @memset(a_buf, 0.05);
    @memset(b_buf, 0.02);
    const spec = [_]lora.SyntheticLoraSpec{.{
        .layer = 0,
        .target = .q_proj,
        .n = @intCast(q_n),
        .k = @intCast(h),
        .rank = @intCast(r),
        .a_f32 = a_buf,
        .b_f32 = b_buf,
    }};
    const amlora_bytes = try lora.buildSyntheticAmloraBytes(allocator, "adp-ok", r, 8.0, &spec);
    defer allocator.free(amlora_bytes);
    const loaded_slot = try reg.loadAdapterFromBytes(allocator, "adp-ok", amlora_bytes);

    var rt = try GraphBatchRuntime.init(allocator, &model, .{
        .max_slots = 2,
        .prefix_cache_chunks = 4,
    });
    defer rt.deinit(allocator);

    // 1. Valid adapter slot pins cleanly.
    try rt.setSlotLora(0, loaded_slot);
    try std.testing.expectEqual(@as(u32, 1), reg.slots[loaded_slot].pin_count);
    try std.testing.expectError(error.AdapterInUse, reg.unloadAdapter(allocator, "adp-ok"));

    // 2. Failing `pinSlot` (non-existent LoRA slot) returns error.AdapterNotFound and preserves slot 0's prior pin!
    try std.testing.expectError(error.AdapterNotFound, rt.setSlotLora(0, 7));
    try std.testing.expectEqual(loaded_slot, rt.slots[0].lora_slot);
    try std.testing.expectEqual(@as(u32, 1), reg.slots[loaded_slot].pin_count);

    // 3. Out-of-range batch slot returns error.InvalidConfig.
    try std.testing.expectError(error.InvalidConfig, rt.setSlotLora(99, lora.NO_ADAPTER));

    // 4. Explicit unbind via NO_ADAPTER drops pin_count back to 0 so unload succeeds.
    try rt.setSlotLora(0, lora.NO_ADAPTER);
    try std.testing.expectEqual(@as(u32, 0), reg.slots[loaded_slot].pin_count);
    try reg.unloadAdapter(allocator, "adp-ok");
}

fn buildSynthQwen4HcPleColdBundle(
    allocator: std.mem.Allocator,
    tmp_dir: []const u8,
    tag: []const u8,
    cold_experts_per_layer: u32,
    cold_layer_mask: u8,
    ple_layer_mask: u8,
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
    const amf = @import("../../format/amf.zig");
    const n_layers: u32 = 3;
    const h: u32 = 64;
    const vocab: u32 = 64;
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 32;
    const q_dim: u32 = n_heads * head_dim;
    const kv_dim: u32 = n_kv * head_dim;
    const num_experts: u32 = 8;
    const top_k: u32 = 2;
    const moe_inter: u32 = 64;
    const hc_lr: u32 = 16;
    const ple_num_heads: u32 = 2;
    const ple_shard_dim: u32 = 32;
    const ple_in_dim: u32 = ple_num_heads * ple_shard_dim;
    const ple_rows: u64 = 64;

    const layer_attns = try allocator.alloc(config_mod.AttentionKind, n_layers);
    @memset(layer_attns, .gqa_full);

    const cfg: GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .moe_swiglu,
            .has_shared_expert = false,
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
        .num_experts = num_experts,
        .num_experts_per_tok = top_k,
        .norm_topk_prob = true,
        .hc_lowrank = hc_lr,
        .is_qwen4_exp = true,
        .ple_num_rows = ple_rows,
        .ple_embed_dim = ple_shard_dim,
        .ple_ngram_order = 3,
        .ple_num_shards = 1,
        .ple_number_of_conv_states = 1,
    };

    var blobs: std.ArrayListUnmanaged(synth_fixtures_mod.TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(synth_fixtures_mod.TestTensorBlob),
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

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, 301, vocab * h, 0.18));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.hc_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_dn", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ hc_lr, 4 * h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, 302, hc_lr * 4 * h, 0.06));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_up", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, hc_lr, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, 303, 4 * h * hc_lr, 0.06));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, 304, vocab * h, 0.12));

    var nbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 5000 + l * 100;
        for ([_][]const u8{ "attn_hc", "mlp_hc" }, 0..) |sub, si| {
            const s0 = sb + si * 10;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.hc_norm.weight", .{ l, sub }), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_dn", .{ l, sub }), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ hc_lr, 4 * h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, s0 + 1, hc_lr * 4 * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_up", .{ l, sub }), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, hc_lr, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, s0 + 2, 4 * h * hc_lr, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.blk_inj", .{ l, sub }), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ 4, 4 * h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, s0 + 3, 4 * 4 * h, 0.08));
        }

        if ((ple_layer_mask & (@as(u8, 1) << @intCast(l))) != 0) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.key_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, ple_in_dim, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 20, 4 * h * ple_in_dim, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.value_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, ple_in_dim, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 21, h * ple_in_dim, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_key.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_query.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_conv.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.conv1d.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 3, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicBf16(allocator, sb + 22, 4 * h * 3, 0.1));
            const lmult = [_]u64{ 1315423911, 2654435761, 2246822519 };
            const noff = [_]u64{ 0, 32 };
            const nvoc = [_]u64{ 32, 32 };
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.layer_mult", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 3, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &lmult));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.ngram_offsets", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 2, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &noff));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.ngram_vocabs", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 2, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &nvoc));
        }

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 30, q_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 31, kv_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 32, kv_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, q_dim, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 33, h * q_dim, 0.08));

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}), .router, .bf16, @intCast(l), amf.NO_EXPERT, .{ num_experts, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicBf16(allocator, sb + 40, num_experts * h, 0.18));
        for (0..num_experts) |e| {
            const layer_has_cold = (cold_layer_mask & (@as(u8, 1) << @intCast(l))) != 0;
            const is_cold = (layer_has_cold and cold_experts_per_layer > 0 and e >= num_experts - cold_experts_per_layer);
            const ekind: amf.TensorKind = if (is_cold) .cold_expert else .hot_expert;
            const es = sb * 100 + e * 7;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, es + 1, moe_inter * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, es + 2, moe_inter * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ h, moe_inter, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, es + 3, h * moe_inter, 0.06));
        }
    }

    const amf_bytes = try synth_fixtures_mod.buildTestAmf(allocator, "test-m913-qwen4-ple", blobs.items);
    defer allocator.free(amf_bytes);
    const amf_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}_model.amf", .{ tmp_dir, tag }, 0);
    errdefer allocator.free(amf_path);
    try writeBytesFile(amf_path, amf_bytes);

    var pblobs: std.ArrayListUnmanaged(synth_fixtures_mod.TestTensorBlob) = .empty;
    var pnames: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (pblobs.items) |b| allocator.free(b.bytes);
        pblobs.deinit(allocator);
        for (pnames.items) |n| allocator.free(n);
        pnames.deinit(allocator);
    }
    for (0..n_layers) |l| {
        if ((ple_layer_mask & (@as(u8, 1) << @intCast(l))) == 0) continue;
        const pnm = try std.fmt.bufPrint(&nbuf, "ple.layers.{d}.weight", .{l});
        try addBlob(allocator, &pblobs, &pnames, pnm, .sparse_table, .bf16, @intCast(l), amf.NO_EXPERT, .{ @intCast(ple_rows), ple_shard_dim, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicBf16(allocator, 88000 + l * 31, @intCast(ple_rows * ple_shard_dim), 0.12));
    }
    const pbytes = try synth_fixtures_mod.buildTestAmf(allocator, "test-m913-ple-shard", pblobs.items);
    defer allocator.free(pbytes);
    const ple_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}_ple.amf", .{ tmp_dir, tag }, 0);
    errdefer allocator.free(ple_path);
    try writeBytesFile(ple_path, pbytes);

    return .{ .cfg = cfg, .amf_path = amf_path, .ple_path = ple_path };
}

test "M9.13 resetPleStats, DecodePhaseTimings, ane_admit_ranks, and early async Layer-1 PLE frame commit bit-exactness" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m913_core");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // Part A: 3-layer Qwen4 HC + cold MoE (6 cold/layer) + Layer-2 Qwen4 PLE.
    // Reproduces the exact Layer-1 open-frame (with pending_frame_pins=true) -> Layer-2 prepareQwen4PleLayer path.
    var bundle = try buildSynthQwen4HcPleColdBundle(allocator, tmp_dir, "cold_l2", 6, 0b111, 0b100);
    defer bundle.deinit(allocator);
    const ple_paths = [_][:0]const u8{bundle.ple_path};

    // 1. Validate ane_admit_ranks range rejection at load time (0 and 4 fail closed).
    try std.testing.expectError(error.InvalidConfig, GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 12,
        .ane_admit_ranks = 0,
        .startup_canary = false,
    }));
    try std.testing.expectError(error.InvalidConfig, GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 12,
        .ane_admit_ranks = 4,
        .startup_canary = false,
    }));

    // 2. Load baseline (early async commit disabled), default (early async commit enabled, ranks=2),
    //    and tight-pool + ranks=3 variant.
    var m_sync = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 12,
        .ane_admit_ranks = 2,
        .enable_ane_predictor = false,
        .startup_canary = false,
    });
    defer m_sync.deinit(allocator);
    m_sync.enable_early_ple_frame_commit = false;

    var m_async = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 12,
        .ane_admit_ranks = 2,
        .enable_ane_predictor = true,
        .startup_canary = false,
    });
    defer m_async.deinit(allocator);

    var m_tight = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 4,
        .ane_admit_ranks = 3,
        .enable_ane_predictor = true,
        .startup_canary = false,
    });
    defer m_tight.deinit(allocator);

    try std.testing.expect(m_async.has_qwen4_hc);
    try std.testing.expect(m_async.has_qwen4_ple);
    try std.testing.expectEqual(@as(u32, 2), m_async.aneAdmitRanks());
    try std.testing.expectEqual(@as(u32, 3), m_tight.aneAdmitRanks());

    // Warmup prefill (2 tokens), then reset PLE stats, cold telemetry, and decode phase timings.
    try m_sync.prefillToken(3, 0);
    try m_async.prefillToken(3, 0);
    try m_tight.prefillToken(3, 0);
    try m_sync.prefillToken(9, 1);
    try m_async.prefillToken(9, 1);
    try m_tight.prefillToken(9, 1);

    // Verify resetPleStats zeroes PLE stats after prefill activity.
    const ps_before = m_async.pleStats() orelse return error.TestUnexpectedResult;
    try std.testing.expect(ps_before.rows_decoded > 0);
    m_async.resetPleStats();
    const ps_after_reset = m_async.pleStats() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 0), ps_after_reset.rows_decoded);
    try std.testing.expectEqual(@as(u64, 0), ps_after_reset.nvme_reads);
    try std.testing.expectEqual(@as(u64, 0), ps_after_reset.cache_hits);
    try std.testing.expectEqual(@as(u64, 0), ps_after_reset.cache_misses);

    m_sync.resetDecodePhaseTimings();
    m_async.resetDecodePhaseTimings();
    m_tight.resetDecodePhaseTimings();
    m_async.resetColdTelemetry();
    m_tight.resetColdTelemetry();
    try std.testing.expectEqual(@as(u64, 0), m_async.decodePhaseTimings().flush_frame_count);
    try std.testing.expectEqual(@as(u64, 0), m_async.decodePhaseTimings().early_ple_frame_commits);

    // 3. Run 4 decode steps and assert bit-exact logits & zero pin hazards at every step!
    var cur: u32 = 15;
    for (0..4) |s| {
        const pos: u32 = @intCast(2 + s);
        const tok_sync = try m_sync.stepDecode(cur, pos);
        const tok_async = try m_async.stepDecode(cur, pos);
        const tok_tight = try m_tight.stepDecode(cur, pos);
        try std.testing.expectEqual(tok_sync, tok_async);
        try std.testing.expectEqual(tok_sync, tok_tight);

        const l_sync = m_sync.readLastLogitsF16();
        const l_async = m_async.readLastLogitsF16();
        const l_tight = m_tight.readLastLogitsF16();
        for (l_sync, l_async, l_tight) |a, b, c| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(c)));
        }

        // Zero pin hazards and zero dangling async frame state after every step.
        try std.testing.expect(!m_async.cold_rt.?.pending_frame_pins);
        try std.testing.expectEqual(@as(usize, 0), m_async.cold_rt.?.expert_cache.pinnedCount());
        try std.testing.expectEqual(@as(u64, 0), m_async.pending_async_frame_sig);
        try std.testing.expect(!m_async.frame_has_qwen4_ple_read);
        try std.testing.expect(!m_tight.cold_rt.?.pending_frame_pins);
        try std.testing.expectEqual(@as(usize, 0), m_tight.cold_rt.?.expert_cache.pinnedCount());
        try std.testing.expectEqual(@as(u64, 0), m_tight.pending_async_frame_sig);
        try std.testing.expect(!m_tight.frame_has_qwen4_ple_read);

        cur = tok_sync;
    }

    // 4. Verify DecodePhaseTimings and ColdExpertStats telemetry counters.
    const t_sync = m_sync.decodePhaseTimings();
    const t_async = m_async.decodePhaseTimings();
    const t_tight = m_tight.decodePhaseTimings();
    try std.testing.expectEqual(@as(u64, 0), t_sync.early_ple_frame_commits);
    try std.testing.expectEqual(@as(u64, 4), t_async.early_ple_frame_commits);
    try std.testing.expectEqual(@as(u64, 4), t_tight.early_ple_frame_commits);
    try std.testing.expectEqual(@as(u64, 4), t_async.prepare_ple_count);
    try std.testing.expect(t_async.prepare_ple_ns > 0 and t_async.preparePleUs() > 0.0);
    try std.testing.expect(t_async.flush_frame_count >= 12);
    try std.testing.expect(t_async.flush_frame_ns > 0 and t_async.flushFrameUs() > 0.0);
    try std.testing.expectEqual(@as(u64, 12), t_async.acquire_cold_count);
    try std.testing.expect(t_async.acquire_cold_ns > 0 and t_async.acquireColdUs() > 0.0);
    if (m_async.cold_rt.?.ane_predictor != null) {
        try std.testing.expectEqual(@as(u64, 8), t_async.drain_ane_count); // 2 layers (L0, L1) * 4 steps
        try std.testing.expect(t_async.drain_ane_ns > 0 and t_async.drainAneUs() > 0.0);
    }

    const cs_tight = m_tight.coldExpertStats() orelse return error.TestUnexpectedResult;
    try std.testing.expect(cs_tight.cache_telemetry.acquire_wall_ns > 0);
    try std.testing.expect(cs_tight.cache_telemetry.acquireWallUs() > 0.0);
    try std.testing.expectEqual(
        m_tight.cold_rt.?.expert_cache.countCurrentlyUnusedPrefetched(),
        cs_tight.cache_telemetry.unused_prefetched_resident,
    );

    m_async.resetDecodePhaseTimings();
    const t_cleared = m_async.decodePhaseTimings();
    try std.testing.expectEqual(@as(u64, 0), t_cleared.flush_frame_ns);
    try std.testing.expectEqual(@as(u64, 0), t_cleared.flush_frame_count);
    try std.testing.expectEqual(@as(u64, 0), t_cleared.prepare_ple_ns);
    try std.testing.expectEqual(@as(u64, 0), t_cleared.prepare_ple_count);
    try std.testing.expectEqual(@as(u64, 0), t_cleared.acquire_cold_ns);
    try std.testing.expectEqual(@as(u64, 0), t_cleared.acquire_cold_count);
    try std.testing.expectEqual(@as(u64, 0), t_cleared.drain_ane_ns);
    try std.testing.expectEqual(@as(u64, 0), t_cleared.drain_ane_count);
    try std.testing.expectEqual(@as(u64, 0), t_cleared.early_ple_frame_commits);

    // Part B: `verifyTree` (`m > 1`) + `commitTreeKv` bit-exact parity with early async PLE frame commit.
    {
        const vocab = bundle.cfg.vocab_size;
        const base_pos: u32 = 6;
        const tree_toks = [_]u32{ cur, (cur + 3) % vocab, (cur + 7) % vocab, (cur + 11) % vocab };
        const tree_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2, base_pos + 1 };
        const tree_masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1001 }; // branch A: 0->1->2, branch B: 0->3

        const vr_sync = try m_sync.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
        const vr_async = try m_async.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
        try std.testing.expectEqualSlices(u32, vr_sync.argmax_tokens, vr_async.argmax_tokens);
        for (vr_sync.logits_f16, vr_async.logits_f16) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        try std.testing.expectEqual(@as(u64, 1), m_async.decodePhaseTimings().early_ple_frame_commits);
        try std.testing.expect(!m_async.cold_rt.?.pending_frame_pins);
        try std.testing.expectEqual(@as(usize, 0), m_async.cold_rt.?.expert_cache.pinnedCount());
        try std.testing.expectEqual(@as(u64, 0), m_async.pending_async_frame_sig);
        try std.testing.expect(!m_async.frame_has_qwen4_ple_read);

        const accepted = [_]u16{ 0, 1, 2 };
        try m_sync.commitTreeKv(base_pos, &accepted);
        try m_async.commitTreeKv(base_pos, &accepted);
        const post_sync = try m_sync.stepDecode(vr_sync.argmax_tokens[2], base_pos + 3);
        const post_async = try m_async.stepDecode(vr_async.argmax_tokens[2], base_pos + 3);
        try std.testing.expectEqual(post_sync, post_async);
        for (m_sync.readLastLogitsF16(), m_async.readLastLogitsF16()) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
    }

    // Part C: Consecutive all-wired Qwen4 PLE layers (L1 & L2 with 0 cold experts -> no intermediate cold flush).
    // Verifies frame_has_qwen4_ple_read guard flushes before L2 overwrites emb_host and stays bit-exact.
    var bundle_consec = try buildSynthQwen4HcPleColdBundle(allocator, tmp_dir, "wired_l12", 0, 0b000, 0b110);
    defer bundle_consec.deinit(allocator);
    const ple_consec = [_][:0]const u8{bundle_consec.ple_path};

    var m_c_sync = try GraphModel.loadFromFile(allocator, bundle_consec.amf_path, bundle_consec.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_consec,
        .startup_canary = false,
    });
    defer m_c_sync.deinit(allocator);
    m_c_sync.enable_early_ple_frame_commit = false;

    var m_c_async = try GraphModel.loadFromFile(allocator, bundle_consec.amf_path, bundle_consec.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_consec,
        .startup_canary = false,
    });
    defer m_c_async.deinit(allocator);

    var tok_c: u32 = 5;
    for (0..3) |s| {
        const pos: u32 = @intCast(s);
        const ts = try m_c_sync.stepDecode(tok_c, pos);
        const ta = try m_c_async.stepDecode(tok_c, pos);
        try std.testing.expectEqual(ts, ta);
        for (m_c_sync.readLastLogitsF16(), m_c_async.readLastLogitsF16()) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        tok_c = ts;
    }
    // L1 commits Embed+L0 asynchronously (1 per step = 3); L2 sees frame_has_qwen4_ple_read=true and sync-flushes safely.
    try std.testing.expectEqual(@as(u64, 3), m_c_async.decodePhaseTimings().early_ple_frame_commits);
    try std.testing.expectEqual(@as(u64, 6), m_c_async.decodePhaseTimings().prepare_ple_count);
    try std.testing.expectEqual(@as(u64, 0), m_c_async.pending_async_frame_sig);
    try std.testing.expect(!m_c_async.frame_has_qwen4_ple_read);

    // Part D: Combined L0-cold + L1-wired-PLE + L2-wired-PLE (`cold_layer_mask = 0b001, ple_layer_mask = 0b110`).
    // Exercises simultaneous `pending_async_frame_sig != 0` (L0 cold pins held) + `frame_has_qwen4_ple_read == true` (L1 PLE open)
    // when L2 enters `commitEarlyFrameBeforePle`, proving L2 sync-flushes L1 (> L0), releases L0 pins, and stays bit-exact.
    var bundle_mix = try buildSynthQwen4HcPleColdBundle(allocator, tmp_dir, "mix_l0c_l12p", 6, 0b001, 0b110);
    defer bundle_mix.deinit(allocator);
    const ple_mix = [_][:0]const u8{bundle_mix.ple_path};

    var m_mix_sync = try GraphModel.loadFromFile(allocator, bundle_mix.amf_path, bundle_mix.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_mix,
        .cold_slot_count = 6,
        .enable_ane_predictor = false,
        .startup_canary = false,
    });
    defer m_mix_sync.deinit(allocator);
    m_mix_sync.enable_early_ple_frame_commit = false;

    var m_mix_async = try GraphModel.loadFromFile(allocator, bundle_mix.amf_path, bundle_mix.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_mix,
        .cold_slot_count = 6,
        .enable_ane_predictor = false,
        .startup_canary = false,
    });
    defer m_mix_async.deinit(allocator);

    var tok_m: u32 = 11;
    for (0..3) |s| {
        const pos: u32 = @intCast(s);
        const ts = try m_mix_sync.stepDecode(tok_m, pos);
        const ta = try m_mix_async.stepDecode(tok_m, pos);
        try std.testing.expectEqual(ts, ta);
        for (m_mix_sync.readLastLogitsF16(), m_mix_async.readLastLogitsF16()) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        try std.testing.expect(!m_mix_async.cold_rt.?.pending_frame_pins);
        try std.testing.expectEqual(@as(usize, 0), m_mix_async.cold_rt.?.expert_cache.pinnedCount());
        try std.testing.expectEqual(@as(u64, 0), m_mix_async.pending_async_frame_sig);
        try std.testing.expect(!m_mix_async.frame_has_qwen4_ple_read);
        tok_m = ts;
    }
    try std.testing.expectEqual(@as(u64, 3), m_mix_async.decodePhaseTimings().early_ple_frame_commits);
    try std.testing.expectEqual(@as(u64, 6), m_mix_async.decodePhaseTimings().prepare_ple_count);
}

test "M9.13.1 post-commit async ANE drain ordering, PLE boundary, and AnePolicy auto-bypass bit-exactness" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m9131_async_ane");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try buildSynthQwen4HcPleColdBundle(allocator, tmp_dir, "m9131_ple", 8, 0b111, 0b100);
    defer bundle.deinit(allocator);
    const ple_paths = [_][:0]const u8{bundle.ple_path};

    var m_always = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 16,
        .enable_ane_predictor = true,
        .ane_admit_ranks = 2,
        .ane_policy = .always,
        .startup_canary = false,
    });
    defer m_always.deinit(allocator);

    var m_auto = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 16,
        .enable_ane_predictor = true,
        .ane_admit_ranks = 2,
        .ane_policy = .auto,
        .startup_canary = false,
    });
    defer m_auto.deinit(allocator);

    var m_off = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 16,
        .enable_ane_predictor = true,
        .ane_policy = .off,
        .startup_canary = false,
    });
    defer m_off.deinit(allocator);

    try std.testing.expectEqual(.always, m_always.anePolicy());
    try std.testing.expectEqual(.auto, m_auto.anePolicy());
    try std.testing.expectEqual(.off, m_off.anePolicy());
    try std.testing.expect(m_off.cold_rt.?.ane_predictor == null);
    try std.testing.expect(m_off.aneAutoBypassed());

    // Configure short deterministic warmup/window on `m_auto` (fast_media=true) to exercise
    // live auto-bypass transition once all cold experts are warm in the 16-slot cache.
    m_auto.cold_rt.?.ane_gate.fast_media = true;
    m_auto.cold_rt.?.ane_gate.warmup_layers = 6;
    m_auto.cold_rt.?.ane_gate.window_layers = 3;

    // Hook `pre_commit_bench_hook` on `m_always` to verify `ane_inflight` can still be active
    // at `f.commit()` (i.e. drain was NOT called synchronously before GPU commit).
    const HookState = struct {
        model: *GraphModel,
        commits_seen: u64 = 0,
        inflight_at_commit: u64 = 0,
        fn onPreCommit(ctx: ?*anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            st.commits_seen += 1;
            if (st.model.cold_rt) |crt| {
                if (crt.ane_inflight) st.inflight_at_commit += 1;
            }
        }
    };
    var hook_st: HookState = .{ .model = &m_always };
    m_always.pre_commit_bench_hook = HookState.onPreCommit;
    m_always.pre_commit_bench_ctx = &hook_st;

    const prompt = [_]u32{ 5, 9 };
    for (prompt, 0..) |ptok, pi| {
        try m_always.prefillToken(ptok, @intCast(pi));
        try m_auto.prefillToken(ptok, @intCast(pi));
        try m_off.prefillToken(ptok, @intCast(pi));
    }
    m_always.resetColdTelemetry();
    m_always.resetDecodePhaseTimings();
    m_auto.resetColdTelemetry();
    m_auto.resetDecodePhaseTimings();
    m_off.resetColdTelemetry();
    m_off.resetDecodePhaseTimings();

    var cur: u32 = 7;
    const steps: usize = 6;
    for (0..steps) |s| {
        const pos: u32 = @intCast(prompt.len + s);
        const tok_always = try m_always.stepDecode(cur, pos);
        const tok_auto = try m_auto.stepDecode(cur, pos);
        const tok_off = try m_off.stepDecode(cur, pos);
        try std.testing.expectEqual(tok_off, tok_always);
        try std.testing.expectEqual(tok_off, tok_auto);
        for (m_off.readLastLogitsF16(), m_always.readLastLogitsF16(), m_auto.readLastLogitsF16()) |lo, la, lu| {
            try std.testing.expectEqual(@as(u16, @bitCast(lo)), @as(u16, @bitCast(la)));
            try std.testing.expectEqual(@as(u16, @bitCast(lo)), @as(u16, @bitCast(lu)));
        }
        try std.testing.expect(!m_always.cold_rt.?.ane_inflight);
        try std.testing.expect(!m_always.cold_rt.?.pending_frame_pins);
        try std.testing.expectEqual(@as(usize, 0), m_always.cold_rt.?.expert_cache.pinnedCount());
        try std.testing.expect(!m_auto.cold_rt.?.ane_inflight);
        try std.testing.expect(!m_auto.cold_rt.?.pending_frame_pins);
        cur = tok_off;
    }

    const pt_always = m_always.decodePhaseTimings();
    const pt_auto = m_auto.decodePhaseTimings();
    const pt_off = m_off.decodePhaseTimings();
    try std.testing.expectEqual(@as(u64, steps), pt_always.early_ple_frame_commits);
    try std.testing.expect(hook_st.commits_seen > 0);
    if (m_always.cold_rt.?.ane_predictor != null) {
        // Every submitted layer (L0, L1 * 6 steps = 12) was drained overlapped (either via
        // non-blocking `tryPollAsync` or post-`f.commit()` inside `flushFrame`).
        try std.testing.expectEqual(@as(u64, 2 * steps), pt_always.ane_active_layers);
        try std.testing.expectEqual(@as(u64, 0), pt_always.ane_bypass_layers);
        try std.testing.expectEqual(@as(u64, 2 * steps), pt_always.drain_ane_count);
        try std.testing.expectEqual(pt_always.drain_ane_count, pt_always.drain_ane_overlapped_count);
        // Every non-polled drain must still be in-flight at `pre_commit_bench_hook`
        // (proving ZERO synchronous pre-commit `waitAsync` stalls before `f.commit()`).
        try std.testing.expect(hook_st.inflight_at_commit + pt_always.drain_ane_poll_hits >= pt_always.drain_ane_count);
        // Auto-bypass must engage deterministically once warm in the 16-slot cache.
        try std.testing.expect(m_auto.aneAutoBypassed());
        try std.testing.expect(pt_auto.ane_bypass_transitions >= 1);
        try std.testing.expect(pt_auto.ane_bypass_layers > 0);
        try std.testing.expect(pt_auto.ane_active_layers < pt_always.ane_active_layers);
        try std.testing.expectEqual(pt_auto.ane_active_layers, pt_auto.drain_ane_count);
        try std.testing.expectEqual(pt_auto.drain_ane_count, pt_auto.drain_ane_overlapped_count);
    }
    try std.testing.expectEqual(@as(u64, 0), pt_off.drain_ane_count);
    try std.testing.expectEqual(@as(u64, 0), pt_off.ane_active_layers);
}

fn buildSynthQwen4M915OverlapBundle(
    allocator: std.mem.Allocator,
    tmp_dir: []const u8,
    tag: []const u8,
    cold_experts_per_layer: u32,
    cold_layer_mask: u8,
    ple_layer_mask: u8,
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
    const amf = @import("../../format/amf.zig");
    const n_layers: u32 = 3;
    const h: u32 = 64;
    const vocab: u32 = 64;
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 32;
    const q_dim: u32 = n_heads * head_dim;
    const kv_dim: u32 = n_kv * head_dim;
    // `num_experts = 8`, `top_k = 6`, `cold_experts_per_layer = 5` (3 hot + 5 cold):
    // by pigeonhole principle every layer selects >= 1 hot (`6 - 5 = 1`) AND >= 3 cold
    // (`6 - 3 = 3`). Across 3 layers (>= 9 distinct cold experts), a 5-slot cache can
    // hold any single layer (`5 >= 5`) while guaranteeing cross-layer misses on every step,
    // and a 16-slot cache holds all 15 cold experts after warmup (for `AneAutoGate`).
    const num_experts: u32 = 8;
    const top_k: u32 = 6;
    const moe_inter: u32 = 64;
    const shared_inter: u32 = 64;
    const hc_lr: u32 = 16;
    const ple_num_heads: u32 = 2;
    const ple_shard_dim: u32 = 32;
    const ple_in_dim: u32 = ple_num_heads * ple_shard_dim;
    const ple_rows: u64 = 64;

    const layer_attns = try allocator.alloc(config_mod.AttentionKind, n_layers);
    @memset(layer_attns, .gqa_full);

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
        .shared_expert_intermediate_size = shared_inter,
        .num_experts = num_experts,
        .num_experts_per_tok = top_k,
        .norm_topk_prob = true,
        .hc_lowrank = hc_lr,
        .is_qwen4_exp = true,
        .ple_num_rows = ple_rows,
        .ple_embed_dim = ple_shard_dim,
        .ple_ngram_order = 3,
        .ple_num_shards = 1,
        .ple_number_of_conv_states = 1,
    };

    var blobs: std.ArrayListUnmanaged(synth_fixtures_mod.TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(synth_fixtures_mod.TestTensorBlob),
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

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, 9151, vocab * h, 0.18));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.hc_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_dn", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ hc_lr, 4 * h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, 9152, hc_lr * 4 * h, 0.06));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_up", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, hc_lr, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, 9153, 4 * h * hc_lr, 0.06));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, 9154, vocab * h, 0.12));

    var nbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 15000 + l * 100;
        for ([_][]const u8{ "attn_hc", "mlp_hc" }, 0..) |sub, si| {
            const s0 = sb + si * 10;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.hc_norm.weight", .{ l, sub }), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_dn", .{ l, sub }), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ hc_lr, 4 * h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, s0 + 1, hc_lr * 4 * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_up", .{ l, sub }), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, hc_lr, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, s0 + 2, 4 * h * hc_lr, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.blk_inj", .{ l, sub }), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ 4, 4 * h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, s0 + 3, 4 * 4 * h, 0.08));
        }

        if ((ple_layer_mask & (@as(u8, 1) << @intCast(l))) != 0) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.key_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, ple_in_dim, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 20, 4 * h * ple_in_dim, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.value_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, ple_in_dim, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 21, h * ple_in_dim, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_key.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_query.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_conv.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures_mod.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.conv1d.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 3, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicBf16(allocator, sb + 22, 4 * h * 3, 0.1));
            const lmult = [_]u64{ 1315423911, 2654435761, 2246822519 };
            const noff = [_]u64{ 0, 32 };
            const nvoc = [_]u64{ 32, 32 };
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.layer_mult", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 3, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &lmult));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.ngram_offsets", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 2, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &noff));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.ngram_vocabs", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 2, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &nvoc));
        }

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 30, q_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 31, kv_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 32, kv_dim * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, q_dim, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 33, h * q_dim, 0.08));

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}), .router, .bf16, @intCast(l), amf.NO_EXPERT, .{ num_experts, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicBf16(allocator, sb + 40, num_experts * h, 0.18));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.gate_proj", .{l}), .shared_expert, .f16, @intCast(l), amf.NO_EXPERT, .{ shared_inter, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 45, shared_inter * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.up_proj", .{l}), .shared_expert, .f16, @intCast(l), amf.NO_EXPERT, .{ shared_inter, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 46, shared_inter * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.down_proj", .{l}), .shared_expert, .f16, @intCast(l), amf.NO_EXPERT, .{ h, shared_inter, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, sb + 47, h * shared_inter, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert_gate.weight", .{l}), .shared_expert, .bf16, @intCast(l), amf.NO_EXPERT, .{ 1, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicBf16(allocator, sb + 48, h, 0.10));

        for (0..num_experts) |e| {
            const layer_has_cold = (cold_layer_mask & (@as(u8, 1) << @intCast(l))) != 0;
            const is_cold = (layer_has_cold and cold_experts_per_layer > 0 and e >= num_experts - cold_experts_per_layer);
            const ekind: amf.TensorKind = if (is_cold) .cold_expert else .hot_expert;
            const es = sb * 100 + e * 7;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, es + 1, moe_inter * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, es + 2, moe_inter * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ h, moe_inter, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicF16(allocator, es + 3, h * moe_inter, 0.06));
        }
    }

    const amf_bytes = try synth_fixtures_mod.buildTestAmf(allocator, "test-m915-qwen4-overlap", blobs.items);
    defer allocator.free(amf_bytes);
    const amf_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}_model.amf", .{ tmp_dir, tag }, 0);
    errdefer allocator.free(amf_path);
    try writeBytesFile(amf_path, amf_bytes);

    var pblobs: std.ArrayListUnmanaged(synth_fixtures_mod.TestTensorBlob) = .empty;
    var pnames: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (pblobs.items) |b| allocator.free(b.bytes);
        pblobs.deinit(allocator);
        for (pnames.items) |n| allocator.free(n);
        pnames.deinit(allocator);
    }
    for (0..n_layers) |l| {
        if ((ple_layer_mask & (@as(u8, 1) << @intCast(l))) == 0) continue;
        const pnm = try std.fmt.bufPrint(&nbuf, "ple.layers.{d}.weight", .{l});
        try addBlob(allocator, &pblobs, &pnames, pnm, .sparse_table, .bf16, @intCast(l), amf.NO_EXPERT, .{ @intCast(ple_rows), ple_shard_dim, 0, 0 }, 2, try synth_fixtures_mod.fillDeterministicBf16(allocator, 91500 + l * 31, @intCast(ple_rows * ple_shard_dim), 0.12));
    }
    const pbytes = try synth_fixtures_mod.buildTestAmf(allocator, "test-m915-ple-shard", pblobs.items);
    defer allocator.free(pbytes);
    const ple_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}_ple.amf", .{ tmp_dir, tag }, 0);
    errdefer allocator.free(ple_path);
    try writeBytesFile(ple_path, pbytes);

    return .{ .cfg = cfg, .amf_path = amf_path, .ple_path = ple_path };
}

test "M9.15 Part 3: two-stage async MoE overlap 0-ULP A/B parity (m=1 decode, m=4 verifyTree) and Layer-1->2 PLE pin safety" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m915_overlap_parity");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // 3-layer Qwen4 HC + gated shared_expert + cold MoE (3 hot + 5 cold/layer, top_k=6 ->
    // pigeonhole guarantees >= 1 resident hot + >= 3 cold on every layer) + Layer-2 Qwen4 PLE.
    var bundle = try buildSynthQwen4M915OverlapBundle(allocator, tmp_dir, "overlap_l2ple", 5, 0b111, 0b100);
    defer bundle.deinit(allocator);
    const ple_paths = [_][:0]const u8{bundle.ple_path};

    // Tight 5-slot cold cache (< 3 * 4 = 12 cold experts) guarantees cold misses on every layer,
    // exercising Stage-1 async commit + Stage-2 overlap on L0, L1 (into L2 PLE early commit), and L2.
    var m_single = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 5,
        .enable_ane_predictor = false,
        .startup_canary = false,
    });
    defer m_single.deinit(allocator);
    m_single.enable_two_stage_moe_overlap = false;

    var m_overlap = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 4,
        .ple_paths = &ple_paths,
        .cold_slot_count = 5,
        .enable_ane_predictor = false,
        .startup_canary = false,
    });
    defer m_overlap.deinit(allocator);
    try std.testing.expect(m_overlap.enable_two_stage_moe_overlap);
    try std.testing.expect(m_overlap.has_qwen4_hc);
    try std.testing.expect(m_overlap.has_qwen4_ple);
    try std.testing.expect(m_overlap.layers[1].shared_expert != null);
    try std.testing.expect(m_overlap.layers[1].shared_gate_weight != null);

    // Hazard #3 live proof hook: observe `commitEarlyFrameBeforePle` at Layer 2 right AFTER
    // `waitWithTimeoutDrain(sig1)` and right BEFORE Stage-2 slot 1 commits (`f.commit()`).
    // If `open_frame_has_cold_pins` failed to guard `releasePendingColdPins()`, `pinnedCount()`
    // would drop to 0 prematurely before Layer-1 Stage 2 ever executed!
    const PinHookState = struct {
        model: *GraphModel,
        l1_stage1_committed: bool = false,
        l2_ple_commits_with_live_stage2_pins: u64 = 0,
        premature_unpins: u64 = 0,
        fn onPreCommit(ctx: ?*anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            const m = st.model;
            if (m.active_ane_drain_layer == 1 and m.open_frame_has_cold_pins and m.pending_async_frame_sig == 0) {
                st.l1_stage1_committed = true;
            } else if (m.active_ane_drain_layer == 2 and st.l1_stage1_committed and m.open_frame_has_cold_pins and m.pending_async_frame_sig == 0) {
                st.l1_stage1_committed = false;
                if (m.cold_rt) |crt| {
                    if (crt.pending_frame_pins and crt.expert_cache.pinnedCount() > 0) {
                        st.l2_ple_commits_with_live_stage2_pins += 1;
                    } else {
                        st.premature_unpins += 1;
                    }
                }
            }
        }
    };
    var pin_hook: PinHookState = .{ .model = &m_overlap };
    m_overlap.pre_commit_bench_hook = PinHookState.onPreCommit;
    m_overlap.pre_commit_bench_ctx = &pin_hook;

    try m_single.prefillToken(3, 0);
    try m_overlap.prefillToken(3, 0);
    try m_single.prefillToken(11, 1);
    try m_overlap.prefillToken(11, 1);

    m_single.resetDecodePhaseTimings();
    m_overlap.resetDecodePhaseTimings();
    pin_hook.l1_stage1_committed = false;
    pin_hook.l2_ple_commits_with_live_stage2_pins = 0;
    pin_hook.premature_unpins = 0;

    // 1. `m = 1` decode: 4 steps, 0-ULP bit-exact parity + Layer-1->2 PLE Hazard #3 pin safety.
    var cur: u32 = 17;
    for (0..4) |s| {
        const pos: u32 = @intCast(2 + s);
        const tok_s = try m_single.stepDecode(cur, pos);
        const tok_o = try m_overlap.stepDecode(cur, pos);
        try std.testing.expectEqual(tok_s, tok_o);
        for (m_single.readLastLogitsF16(), m_overlap.readLastLogitsF16()) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        try std.testing.expect(!m_overlap.cold_rt.?.pending_frame_pins);
        try std.testing.expectEqual(@as(usize, 0), m_overlap.cold_rt.?.expert_cache.pinnedCount());
        try std.testing.expectEqual(@as(u64, 0), m_overlap.pending_async_frame_sig);
        try std.testing.expect(!m_overlap.open_frame_has_cold_pins);
        try std.testing.expect(!m_overlap.frame_has_qwen4_ple_read);
        cur = tok_s;
    }

    const t_single = m_single.decodePhaseTimings();
    const t_overlap = m_overlap.decodePhaseTimings();
    try std.testing.expectEqual(@as(u64, 0), t_single.two_stage_moe_overlaps);
    try std.testing.expectEqual(@as(u64, 0), t_single.two_stage_moe_wait_ns);
    try std.testing.expect(t_overlap.two_stage_moe_overlaps >= 4);
    try std.testing.expect(t_overlap.two_stage_moe_wait_ns > 0);
    try std.testing.expect(t_overlap.twoStageMoeWaitUs() > 0.0);
    try std.testing.expectEqual(@as(u64, 4), t_overlap.early_ple_frame_commits);
    try std.testing.expect(pin_hook.l2_ple_commits_with_live_stage2_pins >= 1);
    try std.testing.expectEqual(@as(u64, 0), pin_hook.premature_unpins);

    // Verify `resetDecodePhaseTimings()` zeroes M9.15 overlap counters cleanly.
    m_overlap.resetDecodePhaseTimings();
    const t_reset = m_overlap.decodePhaseTimings();
    try std.testing.expectEqual(@as(u64, 0), t_reset.two_stage_moe_overlaps);
    try std.testing.expectEqual(@as(u64, 0), t_reset.two_stage_moe_wait_ns);
    try std.testing.expectEqual(@as(f64, 0.0), t_reset.twoStageMoeWaitUs());
    pin_hook.l1_stage1_committed = false;

    // 2. `m = 4` `verifyTree`: 0-ULP parity, untouched `layer_sched_hdr_raw[l]` telemetry
    //    (`total_unique_experts` & `actual_bytes_moved`), and active two-stage overlap.
    const vocab = bundle.cfg.vocab_size;
    const base_pos: u32 = 6;
    const tree_toks = [_]u32{ cur, (cur + 5) % vocab, (cur + 9) % vocab, (cur + 13) % vocab };
    const tree_pos = [_]u32{ base_pos, base_pos + 1, base_pos + 2, base_pos + 1 };
    const tree_masks = [_]u64{ 0b0001, 0b0011, 0b0111, 0b1001 };

    const vr_s = try m_single.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    const vr_o = try m_overlap.verifyTree(&tree_toks, &tree_pos, &tree_masks, base_pos);
    try std.testing.expectEqualSlices(u32, vr_s.argmax_tokens, vr_o.argmax_tokens);
    for (vr_s.logits_f16, vr_o.logits_f16) |a, b| {
        try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
    }
    try std.testing.expect(vr_s.total_unique_experts > 0);
    try std.testing.expectEqual(vr_s.total_unique_experts, vr_o.total_unique_experts);
    try std.testing.expectEqual(vr_s.actual_bytes_moved, vr_o.actual_bytes_moved);
    try std.testing.expect(m_overlap.decodePhaseTimings().two_stage_moe_overlaps > 0);
    try std.testing.expect(!m_overlap.cold_rt.?.pending_frame_pins);
    try std.testing.expectEqual(@as(usize, 0), m_overlap.cold_rt.?.expert_cache.pinnedCount());
    try std.testing.expectEqual(@as(u64, 0), m_overlap.pending_async_frame_sig);
    try std.testing.expect(!m_overlap.open_frame_has_cold_pins);

    const accepted = [_]u16{ 0, 1, 2 };
    try m_single.commitTreeKv(base_pos, &accepted);
    try m_overlap.commitTreeKv(base_pos, &accepted);
    const post_s = try m_single.stepDecode(vr_s.argmax_tokens[2], base_pos + 3);
    const post_o = try m_overlap.stepDecode(vr_o.argmax_tokens[2], base_pos + 3);
    try std.testing.expectEqual(post_s, post_o);
    for (m_single.readLastLogitsF16(), m_overlap.readLastLogitsF16()) |a, b| {
        try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
    }
}

test "M9.15 Part 3: two-stage overlap preserves A2 ANE (auto/always/off) determinism and error-rollback pin safety" {
    const allocator = std.testing.allocator;
    const tmp_dir = try makeTestTempDir(allocator, "m915_ane_rollback");
    defer {
        removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    // Part A: `A2` ANE (`auto` / `always` / `off`) non-regression under two-stage overlap.
    {
        var bundle = try buildSynthQwen4M915OverlapBundle(allocator, tmp_dir, "ane_overlap", 5, 0b111, 0b100);
        defer bundle.deinit(allocator);
        const ple_paths = [_][:0]const u8{bundle.ple_path};

        var m_single = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 4,
            .ple_paths = &ple_paths,
            .cold_slot_count = 16,
            .enable_ane_predictor = true,
            .ane_policy = .off,
            .startup_canary = false,
        });
        defer m_single.deinit(allocator);
        m_single.enable_two_stage_moe_overlap = false;

        var m_always = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 4,
            .ple_paths = &ple_paths,
            .cold_slot_count = 16,
            .enable_ane_predictor = true,
            .ane_admit_ranks = 2,
            .ane_policy = .always,
            .startup_canary = false,
        });
        defer m_always.deinit(allocator);

        var m_auto = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 4,
            .ple_paths = &ple_paths,
            .cold_slot_count = 16,
            .enable_ane_predictor = true,
            .ane_admit_ranks = 2,
            .ane_policy = .auto,
            .startup_canary = false,
        });
        defer m_auto.deinit(allocator);

        var m_off = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 4,
            .ple_paths = &ple_paths,
            .cold_slot_count = 16,
            .enable_ane_predictor = true,
            .ane_policy = .off,
            .startup_canary = false,
        });
        defer m_off.deinit(allocator);

        m_auto.cold_rt.?.ane_gate.fast_media = true;
        m_auto.cold_rt.?.ane_gate.warmup_layers = 6;
        m_auto.cold_rt.?.ane_gate.window_layers = 3;

        // Decode directly from cold start so early steps trigger two-stage overlap AND later
        // warm steps trigger deterministic `AneAutoGate` auto-bypass in the 16-slot cache.
        var cur: u32 = 5;
        const steps: usize = 8;
        for (0..steps) |s| {
            const pos: u32 = @intCast(s);
            const tok_ref = try m_single.stepDecode(cur, pos);
            const tok_off = try m_off.stepDecode(cur, pos);
            const tok_always = try m_always.stepDecode(cur, pos);
            const tok_auto = try m_auto.stepDecode(cur, pos);
            try std.testing.expectEqual(tok_ref, tok_off);
            try std.testing.expectEqual(tok_ref, tok_always);
            try std.testing.expectEqual(tok_ref, tok_auto);
            for (m_single.readLastLogitsF16(), m_off.readLastLogitsF16(), m_always.readLastLogitsF16(), m_auto.readLastLogitsF16()) |lr, lo, la, lu| {
                try std.testing.expectEqual(@as(u16, @bitCast(lr)), @as(u16, @bitCast(lo)));
                try std.testing.expectEqual(@as(u16, @bitCast(lr)), @as(u16, @bitCast(la)));
                try std.testing.expectEqual(@as(u16, @bitCast(lr)), @as(u16, @bitCast(lu)));
            }
            for ([_]*GraphModel{ &m_off, &m_always, &m_auto }) |gm| {
                try std.testing.expect(!gm.cold_rt.?.ane_inflight);
                try std.testing.expect(!gm.cold_rt.?.pending_frame_pins);
                try std.testing.expectEqual(@as(usize, 0), gm.cold_rt.?.expert_cache.pinnedCount());
                try std.testing.expectEqual(@as(u64, 0), gm.pending_async_frame_sig);
                try std.testing.expect(!gm.open_frame_has_cold_pins);
            }
            cur = tok_ref;
        }

        const pt_always = m_always.decodePhaseTimings();
        const pt_auto = m_auto.decodePhaseTimings();
        const pt_off = m_off.decodePhaseTimings();
        try std.testing.expect(pt_off.two_stage_moe_overlaps > 0);
        try std.testing.expect(pt_always.two_stage_moe_overlaps > 0);
        try std.testing.expect(pt_auto.two_stage_moe_overlaps > 0);
        try std.testing.expectEqual(@as(u64, 0), pt_off.ane_active_layers);
        try std.testing.expectEqual(@as(u64, 0), pt_off.drain_ane_count);
        if (m_always.cold_rt.?.ane_predictor != null) {
            try std.testing.expectEqual(@as(u64, 2 * steps), pt_always.ane_active_layers);
            try std.testing.expectEqual(@as(u64, 2 * steps), pt_always.drain_ane_count);
            try std.testing.expectEqual(pt_always.drain_ane_count, pt_always.drain_ane_overlapped_count);
            try std.testing.expect(m_auto.aneAutoBypassed());
            try std.testing.expect(pt_auto.ane_bypass_transitions >= 1);
            try std.testing.expect(pt_auto.ane_bypass_layers > 0);
            try std.testing.expectEqual(pt_auto.ane_active_layers, pt_auto.drain_ane_count);
            try std.testing.expectEqual(pt_auto.drain_ane_count, pt_auto.drain_ane_overlapped_count);
        }
    }

    // Part B: Error-rollback pin safety while Stage-1 GPU is in flight reading a live pinned
    // `.ready` cold slot and Stage-2 `finishAcquireLayerBatch` fails with `error.ShortRead`.
    {
        // `cold_experts_per_layer = 5` (3 hot: e=0..2, 5 cold: e=3..7) with `top_k = 6` ->
        // pigeonhole guarantees >= 1 hot and >= 3 cold experts selected at Layer 0 for EVERY token!
        var bundle = try buildSynthQwen4M915OverlapBundle(allocator, tmp_dir, "err_rollback", 5, 0b111, 0b100);
        defer bundle.deinit(allocator);
        const ple_paths = [_][:0]const u8{bundle.ple_path};

        var m_ref = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
            .max_seq_len = 32,
            .max_tree_nodes = 4,
            .ple_paths = &ple_paths,
            .cold_slot_count = 6,
            .enable_ane_predictor = false,
            .enable_router_trace = true,
            .startup_canary = false,
        });
        defer m_ref.deinit(allocator);
        m_ref.enable_two_stage_moe_overlap = false;

        const test_tok: u32 = 15;
        const ref_next = try m_ref.stepDecode(test_tok, 0);
        const l0_topk = m_ref.lastStepRouterTopKForStep(0) orelse return error.TestUnexpectedResult;
        var cold_selected: [6]u16 = undefined;
        var cold_selected_len: usize = 0;
        for (l0_topk) |eid| {
            if (eid >= 3) {
                cold_selected[cold_selected_len] = @intCast(eid);
                cold_selected_len += 1;
            }
        }
        try std.testing.expect(cold_selected_len >= 2);
        const c_ready: u16 = cold_selected[0];
        const c_fail: u16 = cold_selected[1];

        var m_err = try GraphModel.loadFromFile(allocator, bundle.amf_path, bundle.cfg, .{
            .max_seq_len = 32,
            .max_tree_nodes = 4,
            .ple_paths = &ple_paths,
            .cold_slot_count = 6,
            .enable_ane_predictor = true,
            .ane_policy = .always,
            .startup_canary = false,
        });
        defer m_err.deinit(allocator);

        const crt = m_err.cold_rt.?;
        // 1. Pre-load `c_ready` into cache (`.ready`, unpinned) so Stage-1 pins a LIVE cold slot.
        _ = try crt.expert_cache.acquirePinned(0, c_ready);
        crt.expert_cache.releasePins();
        try std.testing.expectEqual(@as(usize, 0), crt.expert_cache.pinnedCount());

        // 2. Corrupt `c_fail` to an out-of-EOF 16 KiB-aligned offset so Stage-2 `finishAcquireLayerBatch`
        //    fails with `error.ShortRead` while Stage-1 GPU is actively in flight!
        const rec_idx: usize = @as(usize, c_fail);
        const orig_cold = crt.expert_cache.records[rec_idx].placement.?.local_nvme_ssd;
        var bad_cold = orig_cold;
        const bad_base: u64 = 128 * 1024 * 1024;
        bad_cold.gate.offset = bad_base;
        bad_cold.up.offset = bad_base + bad_cold.gate.len;
        bad_cold.down.offset = bad_cold.up.offset + bad_cold.up.len;
        try crt.expert_cache.registerCold(0, c_fail, bad_cold);

        // Hook Stage-1 async commit to prove Stage-1 actually committed onto Metal 4 GPU
        // holding live cold pins (`c_ready` + `c_fail`) BEFORE `ShortRead` triggers rollback!
        const ErrHookState = struct {
            model: *GraphModel,
            stage1_commits: u64 = 0,
            max_pins_at_stage1_commit: usize = 0,
            fn onPreCommit(ctx: ?*anyopaque) void {
                const st: *@This() = @ptrCast(@alignCast(ctx.?));
                if (st.model.open_frame_has_cold_pins and st.model.pending_async_frame_sig == 0) {
                    st.stage1_commits += 1;
                    if (st.model.cold_rt) |c| {
                        st.max_pins_at_stage1_commit = @max(st.max_pins_at_stage1_commit, c.expert_cache.pinnedCount());
                    }
                }
            }
        };
        var err_hook: ErrHookState = .{ .model = &m_err };
        m_err.pre_commit_bench_hook = ErrHookState.onPreCommit;
        m_err.pre_commit_bench_ctx = &err_hook;

        try std.testing.expectError(error.ShortRead, m_err.stepDecode(test_tok, 0));

        // Prove Stage-1 was in flight with >= 2 pinned cold slots, AND errdefer ran
        // `waitIdleBestEffort()` before `releasePendingColdPins()` with 0 leaked / double-unpinned slots!
        try std.testing.expectEqual(@as(u64, 1), err_hook.stage1_commits);
        try std.testing.expect(err_hook.max_pins_at_stage1_commit >= 2);
        try std.testing.expectEqual(@as(usize, 0), crt.expert_cache.pinnedCount());
        try std.testing.expect(!crt.pending_frame_pins);
        try std.testing.expect(!crt.ane_inflight);
        try std.testing.expectEqual(@as(u64, 0), m_err.pending_async_frame_sig);
        try std.testing.expect(!m_err.open_frame_has_cold_pins);
        try std.testing.expect(!m_err.frame_has_qwen4_ple_read);
        try std.testing.expect(crt.expert_cache.telemetry().io_errors >= 1);

        // 3. Restore valid `c_fail` placement and verify clean 0-ULP recovery on retry!
        m_err.pre_commit_bench_hook = null;
        try crt.expert_cache.registerCold(0, c_fail, orig_cold);
        const recovered_next = try m_err.stepDecode(test_tok, 0);
        try std.testing.expectEqual(ref_next, recovered_next);
        for (m_ref.readLastLogitsF16(), m_err.readLastLogitsF16()) |a, b| {
            try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
        }
        try std.testing.expectEqual(@as(usize, 0), crt.expert_cache.pinnedCount());
        try std.testing.expect(!crt.pending_frame_pins);
        try std.testing.expectEqual(@as(u64, 0), m_err.pending_async_frame_sig);
        try std.testing.expect(!m_err.open_frame_has_cold_pins);
    }
}
