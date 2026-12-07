//! Synthetic `.amf` bundle builders (`Qwen4`, `LoopDense`, `DeepSeek41`, `VisionTower`, `Inkling2Loop`, `Glm5Vision`), CPU reference helpers, and test temp-dir utilities.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const expert = @import("../../expert/source.zig");
const page = @import("../../mem/page.zig");
const quant = @import("../../quant/spec.zig");
const quant_ref = @import("../../quant/formats.zig");
const amf = @import("../../format/amf.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const ple_mod = @import("../../storage/ple.zig");
const sme = @import("../../cpu/sme.zig");
const lora = @import("../lora.zig");

const config_mod = @import("config.zig");
const loader_mod = @import("loader.zig");

const AttentionKind = config_mod.AttentionKind;
const LoopMode = config_mod.LoopMode;
const GraphConfig = config_mod.GraphConfig;
const readFloatWeightAt = loader_mod.readFloatWeightAt;
// ===========================================================================
// Section 7: Unit Tests — CPU FP32 Parity, Qwen4/512E, LoopLM, Step-LoRA &
//            All Four ADR-0019 Hybrid-Sparse Loop Isolations
// ===========================================================================

pub const TestTensorBlob = struct {
    name: []const u8,
    kind: amf.TensorKind,
    dtype: amf.DType,
    layout: amf.TensorLayout = .row_major,
    layer: u16 = amf.NO_LAYER,
    expert: u16 = amf.NO_EXPERT,
    shape: [4]u32,
    ndim: u8,
    bytes: []u8,
    data_bytes_override: u64 = 0,
    params_offset: u64 = 0,
    params_bytes: u64 = 0,
};

pub fn buildTestAmf(allocator: std.mem.Allocator, model_id: []const u8, blobs: []const TestTensorBlob) ![]u8 {
    const dir_offset: u64 = page.APPLE_PAGE_SIZE;
    const raw_dir_bytes: usize = blobs.len * @sizeOf(amf.TensorEntry);
    const dir_bytes: u64 = try page.alignUp(@max(raw_dir_bytes, page.APPLE_PAGE_SIZE));
    var offset: u64 = dir_offset + dir_bytes;

    var entries = try allocator.alloc(amf.TensorEntry, blobs.len);
    defer allocator.free(entries);

    for (blobs, 0..) |b, i| {
        const data_len: u64 = if (b.data_bytes_override > 0) b.data_bytes_override else b.bytes.len;
        const blob_len: u64 = try page.alignUp(@max(b.bytes.len, 1));
        var e = amf.TensorEntry.zeroed(b.name, b.kind, b.dtype);
        e.setLayoutAndParamKind(b.layout, .affine_scale_bias);
        if (quant_ref.ggufBlockInfo(b.dtype)) |gi| {
            e.quant_bits = gi.quant_bits;
            e.group_size = gi.block_elems;
        } else {
            e.quant_bits = switch (b.dtype) {
                .q4_affine => 4,
                .q3_affine => 3,
                .q2_affine => 2,
                .q5_affine => 5,
                .q6_affine => 6,
                .q8_affine => 8,
                else => 0,
            };
            e.group_size = if (e.quant_bits > 0) 64 else 0;
        }
        e.layer = b.layer;
        e.expert = b.expert;
        e.rank = b.ndim;
        e.shape = b.shape;
        e.blob_offset = offset;
        e.blob_bytes = blob_len;
        e.data_bytes = data_len;
        e.params_offset = b.params_offset;
        e.params_bytes = b.params_bytes;
        entries[i] = e;
        offset += blob_len;
    }

    const total: usize = @intCast(offset);
    const out = try allocator.alloc(u8, total);
    @memset(out, 0);

    for (blobs, 0..) |b, i| {
        const bo: usize = @intCast(entries[i].blob_offset);
        const bl: usize = @intCast(entries[i].blob_bytes);
        @memcpy(out[bo .. bo + b.bytes.len], b.bytes);
        entries[i].blob_crc32 = std.hash.Crc32.hash(out[bo .. bo + bl]);
    }

    const dir_slice = std.mem.sliceAsBytes(entries);
    var hdr: amf.Header = std.mem.zeroes(amf.Header);
    hdr.magic = amf.MAGIC;
    hdr.version = amf.FORMAT_VERSION;
    hdr.flags = 0;
    hdr.page_size = page.APPLE_PAGE_SIZE;
    hdr.checksum_algo = amf.CHECKSUM_CRC32_IEEE;
    hdr.tensor_count = @intCast(blobs.len);
    hdr.directory_offset = dir_offset;
    hdr.directory_bytes = dir_bytes;
    hdr.directory_crc32 = std.hash.Crc32.hash(dir_slice);
    const id_len = @min(model_id.len, hdr.model_id.len - 1);
    @memcpy(hdr.model_id[0..id_len], model_id[0..id_len]);
    hdr.header_crc32 = amf.computeHeaderCrc32(&hdr);

    @memcpy(out[0..@sizeOf(amf.Header)], std.mem.asBytes(&hdr));
    @memcpy(out[@intCast(dir_offset)..][0..dir_slice.len], dir_slice);
    return out;
}

pub fn fillDeterministicF16(allocator: std.mem.Allocator, seed: u64, count: usize, amp: f32) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const out = try allocator.alloc(u8, count * 2);
    for (0..count) |i| {
        const v: f32 = (r.float(f32) * 2.0 - 1.0) * amp;
        const bits: u16 = @bitCast(@as(f16, @floatCast(v)));
        std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
    }
    return out;
}

pub fn fillDeterministicBf16(allocator: std.mem.Allocator, seed: u64, count: usize, amp: f32) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const out = try allocator.alloc(u8, count * 2);
    for (0..count) |i| {
        const v: f32 = (r.float(f32) * 2.0 - 1.0) * amp;
        const bits = quant.f32ToFloatBits(.bf16, v);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
    }
    return out;
}

pub fn fillConstantBf16(allocator: std.mem.Allocator, count: usize, val: f32) ![]u8 {
    const out = try allocator.alloc(u8, count * 2);
    const bits = quant.f32ToFloatBits(.bf16, val);
    for (0..count) |i| {
        std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
    }
    return out;
}

pub fn fillDeterministicF32(allocator: std.mem.Allocator, seed: u64, count: usize, lo: f32, hi: f32) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const out = try allocator.alloc(u8, count * 4);
    for (0..count) |i| {
        const v: f32 = lo + r.float(f32) * (hi - lo);
        std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
    }
    return out;
}

pub fn fillDeterministicStepLoraSme2F16(
    allocator: std.mem.Allocator,
    seed: u64,
    n_rows: usize,
    k_cols: usize,
    active_rows: usize,
    active_cols: usize,
    amp: f32,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const row_major = try allocator.alloc(u16, n_rows * k_cols);
    defer allocator.free(row_major);
    @memset(row_major, 0);
    for (0..active_rows) |row| {
        for (0..active_cols) |col| {
            const v: f32 = (r.float(f32) * 2.0 - 1.0) * amp;
            row_major[row * k_cols + col] = @bitCast(@as(f16, @floatCast(v)));
        }
    }
    const packed_len = try sme.packedBlobBytes(.f16, n_rows, k_cols);
    const packed_buf = try allocator.alloc(u8, packed_len);
    try sme.packDensePanel64(.f16, row_major, n_rows, k_cols, packed_buf);
    return packed_buf;
}

/// CPU FP32 reference helpers for exact step-by-step numerical parity checks.
pub fn cpuRmsNorm(x: []const f32, w_bytes: []const u8, w_dt: quant.FloatDType, eps: f32, out: []f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| {
        out[i] = x[i] * inv * readFloatWeightAt(w_bytes, w_dt, i);
    }
}

pub fn cpuLinearF16(x: []const f32, w_bytes: []const u8, w_dt: quant.FloatDType, n: usize, k: usize, out: []f32) void {
    for (0..n) |row| {
        var acc: f32 = 0.0;
        for (0..k) |col| {
            acc += x[col] * readFloatWeightAt(w_bytes, w_dt, row * k + col);
        }
        out[row] = acc;
    }
}

pub fn cpuSilu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

pub fn cpuSigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn fillDeterministicQ4(
    allocator: std.mem.Allocator,
    seed: u64,
    n: usize,
    k: usize,
    amp: f32,
) !struct { bytes: []u8, data_bytes: u64, params_offset: u64, params_bytes: u64 } {
    const groups_per_row = k / 64;
    const q_bytes = n * (k / 2);
    const p_off: usize = amf.align64(q_bytes);
    const p_bytes = n * groups_per_row * 4;
    const out = try allocator.alloc(u8, p_off + p_bytes);
    @memset(out, 0);
    // Fast deterministic SplitMix64 fill for nibbles so large `>= 50 MiB` bench tensors build in milliseconds.
    var s: u64 = seed ^ 0x9e3779b97f4a7c15;
    const words = std.mem.bytesAsSlice(u64, out[0 .. (q_bytes / 8) * 8]);
    for (words) |*w| {
        s +%= 0x9e3779b97f4a7c15;
        var z = s;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        w.* = z ^ (z >> 31);
    }
    const rem_start = words.len * 8;
    for (rem_start..q_bytes) |i| {
        s +%= 0x9e3779b97f4a7c15;
        out[i] = @truncate(s >> 24);
    }
    const scale_f16: u16 = @bitCast(@as(f16, @floatCast(amp / 7.5)));
    const bias_f16: u16 = @bitCast(@as(f16, @floatCast(-amp)));
    var pi: usize = p_off;
    for (0..n * groups_per_row) |_| {
        std.mem.writeInt(u16, out[pi..][0..2], scale_f16, .little);
        std.mem.writeInt(u16, out[pi + 2 ..][0..2], bias_f16, .little);
        pi += 4;
    }
    return .{
        .bytes = out,
        .data_bytes = @intCast(q_bytes),
        .params_offset = @intCast(p_off),
        .params_bytes = @intCast(p_bytes),
    };
}

pub fn fillDeterministicAffineG64(
    allocator: std.mem.Allocator,
    seed: u64,
    n: usize,
    k: usize,
    bits: u32,
    amp: f32,
) !struct { bytes: []u8, data_bytes: u64, params_offset: u64, params_bytes: u64 } {
    const groups_per_row = k / 64;
    const grp_code_bytes: usize = (64 * bits) / 8;
    const q_bytes = n * groups_per_row * grp_code_bytes;
    const p_off: usize = amf.align64(q_bytes);
    const p_bytes = n * groups_per_row * 4;
    const out = try allocator.alloc(u8, p_off + p_bytes);
    @memset(out, 0);
    var s: u64 = seed ^ 0x9e3779b97f4a7c15;
    const words = std.mem.bytesAsSlice(u64, out[0 .. (q_bytes / 8) * 8]);
    for (words) |*w| {
        s +%= 0x9e3779b97f4a7c15;
        var z = s;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        w.* = z ^ (z >> 31);
    }
    const rem_start = words.len * 8;
    for (rem_start..q_bytes) |i| {
        s +%= 0x9e3779b97f4a7c15;
        out[i] = @truncate(s >> 24);
    }
    const max_q: f32 = @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);
    const scale_f16: u16 = @bitCast(@as(f16, @floatCast(amp / (max_q * 0.5))));
    const bias_f16: u16 = @bitCast(@as(f16, @floatCast(-amp)));
    var pi: usize = p_off;
    for (0..n * groups_per_row) |_| {
        std.mem.writeInt(u16, out[pi..][0..2], scale_f16, .little);
        std.mem.writeInt(u16, out[pi + 2 ..][0..2], bias_f16, .little);
        pi += 4;
    }
    return .{
        .bytes = out,
        .data_bytes = @intCast(q_bytes),
        .params_offset = @intCast(p_off),
        .params_bytes = @intCast(p_bytes),
    };
}

pub const SynthQwen4BenchSpec = struct {
    hidden_size: u32 = 64,
    vocab_size: u32 = 128,
    num_attention_heads: u32 = 2,
    num_key_value_heads: u32 = 1,
    head_dim: u32 = 64,
    gdn_kh: u32 = 2,
    gdn_vh: u32 = 2,
    gdn_kd: u32 = 32,
    gdn_vd: u32 = 32,
    moe_inter: u32 = 64,
    shared_inter: u32 = 64,
    num_experts: u32 = 8,
    top_k: u32 = 2,
    cold_experts_per_layer: u32 = 0,
    max_loops: u32 = 1,
    ple_num_shards: u32 = 0,
    ple_rows: u64 = 64,
    use_q4_experts: bool = false,
    mixed_q3_q4_q6_experts: bool = false,
    use_qwen4_hc: bool = false,
    hc_lowrank: u32 = 16,
    include_steplora: bool = false,
    core_start_layer: ?u32 = null,
    tmp_dir: ?[]const u8 = null,
};

pub const SynthQwen4Bundle = struct {
    cfg: GraphConfig,
    amf_bytes: []u8,
    ple_paths: [][:0]u8,
    amf_file_path: ?[:0]u8,

    pub fn deinit(self: *SynthQwen4Bundle, allocator: std.mem.Allocator) void {
        self.cfg.deinit(allocator);
        allocator.free(self.amf_bytes);
        for (self.ple_paths) |p| allocator.free(p);
        allocator.free(self.ple_paths);
        if (self.amf_file_path) |p| allocator.free(p);
    }
};

pub fn buildSynthQwen4Bundle(
    allocator: std.mem.Allocator,
    spec: SynthQwen4BenchSpec,
) !SynthQwen4Bundle {
    const h: u32 = spec.hidden_size;
    const vocab: u32 = spec.vocab_size;
    const n_layers: u32 = 4; // 3:1 GDN:QSA (L0,L1,L2 = GDN, L3 = QSA)
    const n_heads: u32 = spec.num_attention_heads;
    const n_kv: u32 = spec.num_key_value_heads;
    const head_dim: u32 = spec.head_dim;
    const gdn_kh: u32 = spec.gdn_kh;
    const gdn_vh: u32 = spec.gdn_vh;
    const gdn_kd: u32 = spec.gdn_kd;
    const gdn_vd: u32 = spec.gdn_vd;
    const moe_inter: u32 = spec.moe_inter;
    const sh_inter: u32 = spec.shared_inter;
    const ple_rows: u64 = spec.ple_rows;
    const num_experts = spec.num_experts;
    const top_k = spec.top_k;
    const cold_experts_per_layer = spec.cold_experts_per_layer;
    const max_loops = spec.max_loops;
    const ple_num_shards = spec.ple_num_shards;
    const tmp_dir = spec.tmp_dir;

    const layer_attns = try allocator.alloc(AttentionKind, n_layers);
    layer_attns[0] = .gated_deltanet;
    layer_attns[1] = .gated_deltanet;
    layer_attns[2] = .gated_deltanet;
    layer_attns[3] = .qsa_sparse;

    const core_start: u32 = spec.core_start_layer orelse (if (max_loops > 1) @as(u32, 1) else 0);
    const cfg: GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .moe_swiglu,
            .has_shared_expert = true,
            .residual_kind = .gated_4branch,
            .residual_branches = 4,
            .memory_lookup_kind = if (ple_num_shards > 0) .ple_ngram else .none,
            .loop_schedule = .{
                .mode = if (spec.include_steplora) .gated_loop_adapter else if (max_loops > 1) .native_recurrent else .single_pass,
                .start_layer = core_start,
                .end_layer = n_layers,
                .max_loops = max_loops,
                .inject_x_init = (max_loops > 1 and !spec.include_steplora),
                .adapter_kind = if (spec.include_steplora) .sme2_step_lora else .none,
                .adapter_rank = if (spec.include_steplora) 16 else 0,
                .adapter_packed_rank = if (spec.include_steplora) 64 else 0,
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
        .qsa_block_size = 32,
        .qsa_top_k_blocks = 4,
        .qsa_window_size = 128,
        .yarn = .{ .factor = 2.0, .original_max_pos = 1024 },
        .mrope_section = hybrid.MropeSection.QWEN38_DEFAULT,
        .ple_num_rows = ple_rows,
        .ple_embed_dim = h,
        .ple_ngram_order = 2,
        .ple_num_shards = ple_num_shards,
        .hc_lowrank = if (spec.use_qwen4_hc) spec.hc_lowrank else 0,
        .is_qwen4_exp = spec.use_qwen4_hc,
        .rmsnorm_unit_offset = spec.use_qwen4_hc,
        .rope_theta = if (spec.use_qwen4_hc) 10_000_000.0 else 1_000_000.0,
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
            p_off: u64,
            p_bytes: u64,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            const q_bits: u64 = switch (dt) {
                .q2_affine => 2,
                .q3_affine => 3,
                .q4_affine => 4,
                .q5_affine => 5,
                .q6_affine => 6,
                .q8_affine => 8,
                else => 4,
            };
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
                .data_bytes_override = if (p_bytes > 0) @as(u64, shape[0]) * ((@as(u64, shape[1]) * q_bits) / 8) else 0,
                .params_offset = p_off,
                .params_bytes = p_bytes,
            });
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 101, vocab * h, 0.2), 0, 0);

    var nbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        const sbase: u64 = 1000 + l * 100;
        const ln_in = try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l});
        try addBlob(allocator, &blobs, &owned_names, ln_in, .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0);
        const ln_po = try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l});
        try addBlob(allocator, &blobs, &owned_names, ln_po, .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0);

        if (spec.use_qwen4_hc) {
            const hc_lr = spec.hc_lowrank;
            inline for (.{ "attn_hc", "mlp_hc" }, 0..) |sub, si| {
                const s0 = sbase + si * 4;
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.hc_norm.weight", .{ l, sub }), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, s0 + 0, 4 * h, 0.2), 0, 0);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_dn", .{ l, sub }), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ hc_lr, 4 * h, 0, 0 }, 2, try fillDeterministicBf16(allocator, s0 + 1, hc_lr * 4 * h, 0.08), 0, 0);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_up", .{ l, sub }), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, hc_lr, 0, 0 }, 2, try fillDeterministicBf16(allocator, s0 + 2, 4 * h * hc_lr, 0.08), 0, 0);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.blk_inj", .{ l, sub }), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4, 4 * h, 0, 0 }, 2, try fillDeterministicBf16(allocator, s0 + 3, 4 * 4 * h, 0.08), 0, 0);
            }
        } else {
            const gr_r = try std.fmt.bufPrint(&nbuf, "layers.{d}.gr.read_gate.weight", .{l});
            try addBlob(allocator, &blobs, &owned_names, gr_r, .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 1, 4 * h, 0.1), 0, 0);
            const gr_w = try std.fmt.bufPrint(&nbuf, "layers.{d}.gr.write_gate.weight", .{l});
            try addBlob(allocator, &blobs, &owned_names, gr_w, .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 2, 4 * h, 0.1), 0, 0);
            const gr_d = try std.fmt.bufPrint(&nbuf, "layers.{d}.gr.decay_gate.weight", .{l});
            try addBlob(allocator, &blobs, &owned_names, gr_d, .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 3, 4 * h, 0.1), 0, 0);
        }

        if (layer_attns[l] == .gated_deltanet) {
            const qk = gdn_kh * gdn_kd;
            const vd = gdn_vh * gdn_vd;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.q_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qk, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 10, qk * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.k_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qk, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 11, qk * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.v_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ vd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 12, vd * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.g_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ vd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 13, vd * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.o_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, vd, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 14, h * vd, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.a_proj.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 15, gdn_vh * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.b_proj.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 16, gdn_vh * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.A_log", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 17, gdn_vh, -1.0, 0.0), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.dt_bias", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, 0, 0, 0 }, 1, try fillDeterministicF32(allocator, sbase + 18, gdn_vh, -0.2, 0.2), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.conv1d.weight", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ 2 * qk + vd, 4, 0, 0 }, 2, try fillDeterministicF32(allocator, sbase + 19, (2 * qk + vd) * 4, -0.25, 0.25), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vd, 0, 0, 0 }, 1, try fillConstantBf16(allocator, gdn_vd, 1.0), 0, 0);
        } else {
            const qd = n_heads * head_dim;
            const kvd = n_kv * head_dim;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 20, qd * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kvd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 21, kvd * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kvd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 22, kvd * h, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, qd, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 23, h * qd, 0.08), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, head_dim, 1.0), 0, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, head_dim, 1.0), 0, 0);
        }

        // Router + Shared Expert + E Routed Experts
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}), .router, .bf16, @intCast(l), amf.NO_EXPERT, .{ num_experts, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 30, num_experts * h, 0.15), 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.gate_proj", .{l}), .shared_expert, .f16, @intCast(l), amf.NO_EXPERT, .{ sh_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 31, sh_inter * h, 0.06), 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.up_proj", .{l}), .shared_expert, .f16, @intCast(l), amf.NO_EXPERT, .{ sh_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 32, sh_inter * h, 0.06), 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.down_proj", .{l}), .shared_expert, .f16, @intCast(l), amf.NO_EXPERT, .{ h, sh_inter, 0, 0 }, 2, try fillDeterministicF16(allocator, sbase + 33, h * sh_inter, 0.06), 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert_gate.weight", .{l}), .shared_expert, .bf16, @intCast(l), amf.NO_EXPERT, .{ 1, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 34, h, 0.1), 0, 0);

        for (0..num_experts) |e| {
            const is_cold = (cold_experts_per_layer > 0 and e >= num_experts - cold_experts_per_layer);
            const ekind: amf.TensorKind = if (is_cold) .cold_expert else .hot_expert;
            const eseed = sbase * 1000 + e * 7;
            if (spec.mixed_q3_q4_q6_experts) {
                const mod_idx = e % 5;
                const e_dt: amf.DType = if (mod_idx < 2) .q3_affine else if (mod_idx < 4) .q4_affine else .q6_affine;
                const e_bits: u32 = switch (e_dt) {
                    .q3_affine => 3,
                    .q4_affine => 4,
                    .q6_affine => 6,
                    else => unreachable,
                };
                const gq = try fillDeterministicAffineG64(allocator, eseed + 1, moe_inter, h, e_bits, 0.05);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), ekind, e_dt, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, gq.bytes, gq.params_offset, gq.params_bytes);
                const uq = try fillDeterministicAffineG64(allocator, eseed + 2, moe_inter, h, e_bits, 0.05);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), ekind, e_dt, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, uq.bytes, uq.params_offset, uq.params_bytes);
                const dq = try fillDeterministicAffineG64(allocator, eseed + 3, h, moe_inter, e_bits, 0.05);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), ekind, e_dt, @intCast(l), @intCast(e), .{ h, moe_inter, 0, 0 }, 2, dq.bytes, dq.params_offset, dq.params_bytes);
            } else if (spec.use_q4_experts) {
                const gq = try fillDeterministicQ4(allocator, eseed + 1, moe_inter, h, 0.05);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), ekind, .q4_affine, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, gq.bytes, gq.params_offset, gq.params_bytes);
                const uq = try fillDeterministicQ4(allocator, eseed + 2, moe_inter, h, 0.05);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), ekind, .q4_affine, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, uq.bytes, uq.params_offset, uq.params_bytes);
                const dq = try fillDeterministicQ4(allocator, eseed + 3, h, moe_inter, 0.05);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), ekind, .q4_affine, @intCast(l), @intCast(e), .{ h, moe_inter, 0, 0 }, 2, dq.bytes, dq.params_offset, dq.params_bytes);
            } else {
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, eseed + 1, moe_inter * h, 0.05), 0, 0);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, eseed + 2, moe_inter * h, 0.05), 0, 0);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), ekind, .f16, @intCast(l), @intCast(e), .{ h, moe_inter, 0, 0 }, 2, try fillDeterministicF16(allocator, eseed + 3, h * moe_inter, 0.05), 0, 0);
            }
        }
    }

    if (spec.use_qwen4_hc) {
        const hc_lr = spec.hc_lowrank;
        try addBlob(allocator, &blobs, &owned_names, "hc_mixer.hc_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 991, 4 * h, 0.2), 0, 0);
        try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_dn", .dense, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ hc_lr, 4 * h, 0, 0 }, 2, try fillDeterministicBf16(allocator, 992, hc_lr * 4 * h, 0.08), 0, 0);
        try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_up", .dense, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, hc_lr, 0, 0 }, 2, try fillDeterministicBf16(allocator, 993, 4 * h * hc_lr, 0.08), 0, 0);
    } else {
        try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0);
    }
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 999, vocab * h, 0.12), 0, 0);

    if (spec.include_steplora and max_loops > 0) {
        const gdn_qk_dim = gdn_kh * gdn_kd;
        const gdn_v_dim = gdn_vh * gdn_vd;
        const qsa_q_dim = n_heads * head_dim;
        for (0..max_loops) |step| {
            const alpha_val: f32 = if (step == 0) 0.0 else 0.15 * @as(f32, @floatFromInt(step));
            for (core_start..n_layers) |l| {
                const is_gdn = (layer_attns[l] == .gated_deltanet);
                const q_out_d: u32 = if (is_gdn) gdn_qk_dim else qsa_q_dim;
                const o_in_d: u32 = if (is_gdn) gdn_v_dim else qsa_q_dim;
                const sd: u64 = 12000 + step * 300 + l * 30;

                const qa_nm = try allocator.dupe(u8, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.q_proj.lora_a", .{ step, l }));
                try owned_names.append(allocator, qa_nm);
                try blobs.append(allocator, .{ .name = qa_nm, .kind = .loop_adapter, .dtype = .f16, .layout = .sme2_panel64, .layer = @intCast(l), .expert = amf.NO_EXPERT, .shape = .{ 64, h, 0, 0 }, .ndim = 2, .bytes = try fillDeterministicStepLoraSme2F16(allocator, sd + 1, 64, h, 16, h, 0.08) });

                const qb_nm = try allocator.dupe(u8, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.q_proj.lora_b", .{ step, l }));
                try owned_names.append(allocator, qb_nm);
                try blobs.append(allocator, .{ .name = qb_nm, .kind = .loop_adapter, .dtype = .f16, .layout = .sme2_panel64, .layer = @intCast(l), .expert = amf.NO_EXPERT, .shape = .{ q_out_d, 64, 0, 0 }, .ndim = 2, .bytes = try fillDeterministicStepLoraSme2F16(allocator, sd + 2, q_out_d, 64, q_out_d, 16, 0.08) });

                const al_q = try allocator.alloc(u8, 4);
                std.mem.writeInt(u32, al_q[0..4], @bitCast(alpha_val), .little);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.q_proj.alpha", .{ step, l }), .loop_adapter, .f32, @intCast(l), amf.NO_EXPERT, .{ 1, 0, 0, 0 }, 1, al_q, 0, 0);

                const oa_nm = try allocator.dupe(u8, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.o_proj.lora_a", .{ step, l }));
                try owned_names.append(allocator, oa_nm);
                try blobs.append(allocator, .{ .name = oa_nm, .kind = .loop_adapter, .dtype = .f16, .layout = .sme2_panel64, .layer = @intCast(l), .expert = amf.NO_EXPERT, .shape = .{ 64, o_in_d, 0, 0 }, .ndim = 2, .bytes = try fillDeterministicStepLoraSme2F16(allocator, sd + 3, 64, o_in_d, 16, o_in_d, 0.08) });

                const ob_nm = try allocator.dupe(u8, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.o_proj.lora_b", .{ step, l }));
                try owned_names.append(allocator, ob_nm);
                try blobs.append(allocator, .{ .name = ob_nm, .kind = .loop_adapter, .dtype = .f16, .layout = .sme2_panel64, .layer = @intCast(l), .expert = amf.NO_EXPERT, .shape = .{ h, 64, 0, 0 }, .ndim = 2, .bytes = try fillDeterministicStepLoraSme2F16(allocator, sd + 4, h, 64, h, 16, 0.08) });

                const al_o = try allocator.alloc(u8, 4);
                std.mem.writeInt(u32, al_o[0..4], @bitCast(alpha_val), .little);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.o_proj.alpha", .{ step, l }), .loop_adapter, .f32, @intCast(l), amf.NO_EXPERT, .{ 1, 0, 0, 0 }, 1, al_o, 0, 0);
            }
        }
    }

    const amf_bytes = try buildTestAmf(allocator, "test-qwen4-exp", blobs.items);

    var amf_file_path: ?[:0]u8 = null;
    if (tmp_dir) |td| {
        const p = try std.fmt.allocPrintSentinel(allocator, "{s}/model.amf", .{td}, 0);
        try writeBytesFile(p, amf_bytes);
        amf_file_path = p;
    }

    var ple_paths = try allocator.alloc([:0]u8, ple_num_shards);
    if (ple_num_shards > 0) {
        const td = tmp_dir.?;
        const rows_per_shard = ple_rows / ple_num_shards;
        for (0..ple_num_shards) |s| {
            var pblobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
            var pnames: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (pblobs.items) |b| allocator.free(b.bytes);
                pblobs.deinit(allocator);
                for (pnames.items) |n| allocator.free(n);
                pnames.deinit(allocator);
            }
            for (0..n_layers) |l| {
                const pnm = if (ple_num_shards == 1)
                    try std.fmt.bufPrint(&nbuf, "ple.layers.{d}.weight", .{l})
                else
                    try std.fmt.bufPrint(&nbuf, "ple.layers.{d}.shard.{d}.weight", .{ l, s });
                try addBlob(allocator, &pblobs, &pnames, pnm, .sparse_table, .bf16, @intCast(l), amf.NO_EXPERT, .{ @intCast(rows_per_shard), h, 0, 0 }, 2, try fillDeterministicBf16(allocator, 77700 + l * 17 + s, @intCast(rows_per_shard * h), 0.08), 0, 0);
            }
            const pbytes = try buildTestAmf(allocator, "test-qwen4-ple", pblobs.items);
            defer allocator.free(pbytes);
            const pp = try std.fmt.allocPrintSentinel(allocator, "{s}/ple_{d}.amf", .{ td, s }, 0);
            try writeBytesFile(pp, pbytes);
            ple_paths[s] = pp;
        }
    }

    return .{ .cfg = cfg, .amf_bytes = amf_bytes, .ple_paths = ple_paths, .amf_file_path = amf_file_path };
}

pub fn buildSynthQwen4TestBundle(
    allocator: std.mem.Allocator,
    num_experts: u32,
    top_k: u32,
    cold_experts_per_layer: u32,
    max_loops: u32,
    ple_num_shards: u32,
    tmp_dir: ?[]const u8,
) !SynthQwen4Bundle {
    return buildSynthQwen4Bundle(allocator, .{
        .num_experts = num_experts,
        .top_k = top_k,
        .cold_experts_per_layer = cold_experts_per_layer,
        .max_loops = max_loops,
        .ple_num_shards = ple_num_shards,
        .tmp_dir = tmp_dir,
    });
}

pub const SynthLoopDenseBenchSpec = struct {
    hidden_size: u32 = 64,
    vocab_size: u32 = 128,
    num_layers: u32 = 4,
    num_attention_heads: u32 = 2,
    num_key_value_heads: u32 = 1,
    head_dim: u32 = 64,
    intermediate_size: u32 = 128,
    start_layer: u32 = 1,
    end_layer: u32 = 3,
    mode: LoopMode = .native_recurrent,
    max_loops: u32 = 3,
    use_q4: bool = false,
    include_early_exit: bool = false,
    include_steplora: bool = false,
};

pub const SynthLoopDenseBundle = struct {
    cfg: GraphConfig,
    amf_bytes: []u8,

    pub fn deinit(self: *SynthLoopDenseBundle, allocator: std.mem.Allocator) void {
        self.cfg.deinit(allocator);
        allocator.free(self.amf_bytes);
    }
};

pub fn buildSynthLoopDenseBundle(
    allocator: std.mem.Allocator,
    spec: SynthLoopDenseBenchSpec,
) !SynthLoopDenseBundle {
    const h: u32 = spec.hidden_size;
    const vocab: u32 = spec.vocab_size;
    const n_layers: u32 = spec.num_layers;
    const n_heads: u32 = spec.num_attention_heads;
    const n_kv: u32 = spec.num_key_value_heads;
    const head_dim: u32 = spec.head_dim;
    const inter: u32 = spec.intermediate_size;
    const start_l: u32 = spec.start_layer;
    const end_l: u32 = spec.end_layer;
    const mode = spec.mode;
    const max_loops = spec.max_loops;
    const include_early_exit = spec.include_early_exit;
    const include_steplora = spec.include_steplora;

    const layer_attns = try allocator.alloc(AttentionKind, n_layers);
    @memset(layer_attns, .gqa_full);

    const cfg: GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .dense_swiglu,
            .has_shared_expert = false,
            .residual_kind = .single_stream,
            .residual_branches = 1,
            .memory_lookup_kind = .none,
            .loop_schedule = .{
                .mode = mode,
                .start_layer = start_l,
                .end_layer = end_l,
                .max_loops = max_loops,
                .inject_x_init = (mode == .native_recurrent),
                .adapter_kind = if (include_steplora) .sme2_step_lora else .none,
                .adapter_rank = if (include_steplora) 16 else 0,
                .adapter_packed_rank = if (include_steplora) 64 else 0,
                .enforce_zero_alpha_r0 = true,
                .early_exit_gate = if (include_early_exit) .sigmoid_linear else .none,
                .early_exit_threshold = 0.5,
            },
        },
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .intermediate_size = inter,
        .rope_theta = 10_000.0,
    };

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
            layout: amf.TensorLayout,
            layer: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
            p_off: u64,
            p_bytes: u64,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layout = layout,
                .layer = layer,
                .expert = amf.NO_EXPERT,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
                .data_bytes_override = if (p_bytes > 0) @as(u64, shape[0]) * (@as(u64, shape[1]) / 2) else 0,
                .params_offset = p_off,
                .params_bytes = p_bytes,
            });
        }
    }.call;

    const addLin = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            layer: u16,
            n_out: u32,
            k_in: u32,
            seed: u64,
            amp: f32,
            use_q4: bool,
        ) !void {
            if (use_q4) {
                const q = try fillDeterministicQ4(alloc, seed, n_out, k_in, amp);
                try addB(alloc, list, names, nm, kind, .q4_affine, .row_major, layer, .{ n_out, k_in, 0, 0 }, 2, q.bytes, q.params_offset, q.params_bytes);
            } else {
                try addB(alloc, list, names, nm, kind, .f16, .row_major, layer, .{ n_out, k_in, 0, 0 }, 2, try fillDeterministicF16(alloc, seed, @as(usize, n_out) * k_in, amp), 0, 0);
            }
        }
    }.call;

    try addB(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, .row_major, amf.NO_LAYER, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 501, vocab * h, 0.25), 0, 0);

    var nbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 5000 + l * 50;
        const qd = n_heads * head_dim;
        const kvd = n_kv * head_dim;
        try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), .norm, .bf16, .row_major, @intCast(l), .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0);
        try addLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, @intCast(l), qd, h, sb + 1, 0.08, spec.use_q4);
        try addLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, @intCast(l), kvd, h, sb + 2, 0.08, spec.use_q4);
        try addLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, @intCast(l), kvd, h, sb + 3, 0.08, spec.use_q4);
        try addLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, @intCast(l), h, qd, sb + 4, 0.08, spec.use_q4);
        try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), .norm, .bf16, .row_major, @intCast(l), .{ head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, head_dim, 1.0), 0, 0);
        try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), .norm, .bf16, .row_major, @intCast(l), .{ head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, head_dim, 1.0), 0, 0);
        try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), .norm, .bf16, .row_major, @intCast(l), .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0);
        try addLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj", .{l}), .dense, @intCast(l), inter, h, sb + 5, 0.08, spec.use_q4);
        try addLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj", .{l}), .dense, @intCast(l), inter, h, sb + 6, 0.08, spec.use_q4);
        try addLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj", .{l}), .dense, @intCast(l), h, inter, sb + 7, 0.08, spec.use_q4);
    }

    try addB(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, .row_major, amf.NO_LAYER, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0);
    try addB(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, .row_major, amf.NO_LAYER, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 599, vocab * h, 0.15), 0, 0);

    if (include_early_exit) {
        try addB(allocator, &blobs, &owned_names, "loop.early_exit_gate.weight", .dense, .bf16, .row_major, amf.NO_LAYER, .{ 1, h, 0, 0 }, 2, try fillConstantBf16(allocator, h, 0.5), 0, 0);
    }

    if (include_steplora) {
        const qd = n_heads * head_dim;
        for (0..max_loops) |step| {
            const alpha_val: f32 = if (step == 0) 0.0 else 0.15 * @as(f32, @floatFromInt(step));
            for (start_l..end_l) |l| {
                const sd: u64 = 9000 + step * 300 + l * 30;
                try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.q_proj.lora_a", .{ step, l }), .loop_adapter, .f16, .sme2_panel64, @intCast(l), .{ 64, h, 0, 0 }, 2, try fillDeterministicStepLoraSme2F16(allocator, sd + 1, 64, h, 16, h, 0.08), 0, 0);
                try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.q_proj.lora_b", .{ step, l }), .loop_adapter, .f16, .sme2_panel64, @intCast(l), .{ qd, 64, 0, 0 }, 2, try fillDeterministicStepLoraSme2F16(allocator, sd + 2, qd, 64, qd, 16, 0.08), 0, 0);
                const al_q = try allocator.alloc(u8, 4);
                std.mem.writeInt(u32, al_q[0..4], @bitCast(alpha_val), .little);
                try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.q_proj.alpha", .{ step, l }), .loop_adapter, .f32, .row_major, @intCast(l), .{ 1, 0, 0, 0 }, 1, al_q, 0, 0);

                try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.o_proj.lora_a", .{ step, l }), .loop_adapter, .f16, .sme2_panel64, @intCast(l), .{ 64, qd, 0, 0 }, 2, try fillDeterministicStepLoraSme2F16(allocator, sd + 3, 64, qd, 16, qd, 0.08), 0, 0);
                try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.o_proj.lora_b", .{ step, l }), .loop_adapter, .f16, .sme2_panel64, @intCast(l), .{ h, 64, 0, 0 }, 2, try fillDeterministicStepLoraSme2F16(allocator, sd + 4, h, 64, h, 16, 0.08), 0, 0);
                const al_o = try allocator.alloc(u8, 4);
                std.mem.writeInt(u32, al_o[0..4], @bitCast(alpha_val), .little);
                try addB(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "loop.step.{d}.layers.{d}.o_proj.alpha", .{ step, l }), .loop_adapter, .f32, .row_major, @intCast(l), .{ 1, 0, 0, 0 }, 1, al_o, 0, 0);
            }
        }
    }

    const amf_bytes = try buildTestAmf(allocator, "test-loop-dense", blobs.items);
    return .{ .cfg = cfg, .amf_bytes = amf_bytes };
}

pub fn buildSynthLoopDenseTestBundle(
    allocator: std.mem.Allocator,
    mode: LoopMode,
    max_loops: u32,
    include_early_exit: bool,
    include_steplora: bool,
) !SynthLoopDenseBundle {
    return buildSynthLoopDenseBundle(allocator, .{
        .mode = mode,
        .max_loops = max_loops,
        .include_early_exit = include_early_exit,
        .include_steplora = include_steplora,
    });
}

pub fn writeBytesFile(path: [:0]const u8, data: []const u8) !void {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.IoFailed;
    defer _ = std.c.close(fd);
    var written: usize = 0;
    while (written < data.len) {
        const rc = std.c.write(fd, data.ptr + written, data.len - written);
        if (rc <= 0) return error.IoFailed;
        written += @intCast(rc);
    }
}

pub fn makeTestTempDir(allocator: std.mem.Allocator, tag: []const u8) ![]u8 {
    const base = std.c.getenv("TMPDIR");
    const root_slice: []const u8 = if (base) |p| std.mem.span(p) else "/tmp";
    const dir_path = try std.fmt.allocPrint(allocator, "{s}/graph_test_{s}_{d}", .{ root_slice, tag, std.c.getpid() });
    errdefer allocator.free(dir_path);
    const dir_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{dir_path}, 0);
    defer allocator.free(dir_z);
    _ = std.c.mkdir(dir_z.ptr, 0o755);
    return dir_path;
}

pub fn removeTestFile(path: [:0]const u8) void {
    _ = std.c.unlink(path.ptr);
}

pub fn removeTestDir(allocator: std.mem.Allocator, path: []const u8) void {
    const z = std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0) catch return;
    defer allocator.free(z);
    _ = std.c.rmdir(z.ptr);
}

/// CPU FP32 reference forward pass for dense `gqa_full` + `LoopLM` (`R = 1..3`)
/// verifying exact numerical agreement with `GraphModel`.
pub fn evalLoopDenseCpuRef(
    allocator: std.mem.Allocator,
    amf_bytes: []const u8,
    cfg: GraphConfig,
    tokens: []const u32,
    num_loops: u32,
) ![]f32 {
    var parsed = try amf.Parsed.parseBytes(allocator, amf_bytes);
    defer parsed.deinit(allocator);
    const blobOf = struct {
        fn call(p: *const amf.Parsed, raw: []const u8, name: []const u8) []const u8 {
            const e = p.find(name).?;
            return raw[@intCast(e.blob_offset)..][0..@intCast(e.blob_bytes)];
        }
    }.call;

    const h: usize = cfg.hidden_size;
    const qd: usize = cfg.qDim();
    const kvd: usize = cfg.kvDim();
    const inter: usize = cfg.intermediate_size;
    const vocab: usize = cfg.vocab_size;
    const n_layers: usize = cfg.num_hidden_layers;
    const max_t = tokens.len;

    const k_cache = try allocator.alloc(f32, n_layers * max_t * kvd);
    defer allocator.free(k_cache);
    const v_cache = try allocator.alloc(f32, n_layers * max_t * kvd);
    defer allocator.free(v_cache);
    @memset(k_cache, 0.0);
    @memset(v_cache, 0.0);

    const x = try allocator.alloc(f32, h);
    defer allocator.free(x);
    const x_init = try allocator.alloc(f32, h);
    defer allocator.free(x_init);
    const xn = try allocator.alloc(f32, h);
    defer allocator.free(xn);
    const q = try allocator.alloc(f32, qd);
    defer allocator.free(q);
    const k = try allocator.alloc(f32, kvd);
    defer allocator.free(k);
    const v = try allocator.alloc(f32, kvd);
    defer allocator.free(v);
    const attn_out = try allocator.alloc(f32, qd);
    defer allocator.free(attn_out);
    const proj = try allocator.alloc(f32, h);
    defer allocator.free(proj);
    const gbuf = try allocator.alloc(f32, inter);
    defer allocator.free(gbuf);
    const ubuf = try allocator.alloc(f32, inter);
    defer allocator.free(ubuf);
    const logits = try allocator.alloc(f32, vocab);

    const ls = cfg.axes.loop_schedule;
    const core_start: usize = if (num_loops > 1) ls.start_layer else 0;
    const core_end: usize = if (num_loops > 1) ls.end_layer else n_layers;

    const emb_raw = blobOf(&parsed, amf_bytes, "embed_tokens");
    var nbuf: [160]u8 = undefined;

    for (tokens, 0..) |tid, pos| {
        for (0..h) |d| x[d] = readFloatWeightAt(emb_raw, .f16, @as(usize, tid) * h + d);

        const runLayer = struct {
            fn call(
                p: *const amf.Parsed,
                raw: []const u8,
                c: GraphConfig,
                l: usize,
                pos_i: usize,
                commit_kv: bool,
                kc: []f32,
                vc: []f32,
                xv: []f32,
                xnv: []f32,
                qv: []f32,
                kv: []f32,
                vv: []f32,
                aov: []f32,
                pv: []f32,
                gv: []f32,
                uv: []f32,
                nb: *[160]u8,
            ) void {
                const hh: usize = c.hidden_size;
                const qdd: usize = c.qDim();
                const kvdd: usize = c.kvDim();
                const hdd: usize = c.head_dim;
                const nhh: usize = c.num_attention_heads;
                const nkvv: usize = c.num_key_value_heads;
                const ii: usize = c.intermediate_size;
                const mt: usize = kc.len / (c.num_hidden_layers * kvdd);

                cpuRmsNorm(xv, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable), .bf16, c.rms_norm_eps, xnv);
                cpuLinearF16(xnv, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.self_attn.q_proj", .{l}) catch unreachable), .f16, qdd, hh, qv);
                if (commit_kv) {
                    cpuLinearF16(xnv, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.self_attn.k_proj", .{l}) catch unreachable), .f16, kvdd, hh, kv);
                    cpuLinearF16(xnv, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.self_attn.v_proj", .{l}) catch unreachable), .f16, kvdd, hh, vv);
                }

                const qnw = blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable);
                const knw = blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable);
                const half_hd = hdd / 2;
                for (0..nhh) |hd_i| {
                    const seg = qv[hd_i * hdd ..][0..hdd];
                    var tmp: [256]f32 = undefined;
                    cpuRmsNorm(seg, qnw, .bf16, c.rms_norm_eps, tmp[0..hdd]);
                    for (0..half_hd) |j| {
                        const inv_f = std.math.pow(f32, c.rope_theta, -2.0 * @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(hdd)));
                        const ang = @as(f32, @floatFromInt(pos_i)) * inv_f;
                        const cs = @cos(ang);
                        const sn = @sin(ang);
                        const a = tmp[j];
                        const b = tmp[j + half_hd];
                        seg[j] = a * cs - b * sn;
                        seg[j + half_hd] = a * sn + b * cs;
                    }
                }
                if (commit_kv) {
                    for (0..nkvv) |hd_i| {
                        const seg = kv[hd_i * hdd ..][0..hdd];
                        var tmp: [256]f32 = undefined;
                        cpuRmsNorm(seg, knw, .bf16, c.rms_norm_eps, tmp[0..hdd]);
                        for (0..half_hd) |j| {
                            const inv_f = std.math.pow(f32, c.rope_theta, -2.0 * @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(hdd)));
                            const ang = @as(f32, @floatFromInt(pos_i)) * inv_f;
                            const cs = @cos(ang);
                            const sn = @sin(ang);
                            const a = tmp[j];
                            const b = tmp[j + half_hd];
                            seg[j] = a * cs - b * sn;
                            seg[j + half_hd] = a * sn + b * cs;
                        }
                    }
                    @memcpy(kc[(l * mt + pos_i) * kvdd ..][0..kvdd], kv);
                    @memcpy(vc[(l * mt + pos_i) * kvdd ..][0..kvdd], vv);
                }

                // Causal GQA attending over committed `0..=pos_i` (using r=0 shared KV at `pos_i`).
                const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hdd)));
                const group = nhh / nkvv;
                for (0..nhh) |qh| {
                    const kvh = qh / group;
                    var max_s: f32 = -std.math.inf(f32);
                    var scores: [64]f32 = undefined;
                    for (0..pos_i + 1) |t| {
                        const k_src = kc[(l * mt + t) * kvdd + kvh * hdd ..][0..hdd];
                        var dot: f32 = 0.0;
                        for (0..hdd) |d| dot += qv[qh * hdd + d] * k_src[d];
                        scores[t] = dot * scale;
                        if (scores[t] > max_s) max_s = scores[t];
                    }
                    var sum_e: f32 = 0.0;
                    for (0..pos_i + 1) |t| {
                        scores[t] = @exp(scores[t] - max_s);
                        sum_e += scores[t];
                    }
                    for (0..hdd) |d| {
                        var acc: f32 = 0.0;
                        for (0..pos_i + 1) |t| {
                            const v_src = vc[(l * mt + t) * kvdd + kvh * hdd ..][0..hdd];
                            acc += (scores[t] / sum_e) * v_src[d];
                        }
                        aov[qh * hdd + d] = acc;
                    }
                }

                cpuLinearF16(aov, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable), .f16, hh, qdd, pv);
                for (0..hh) |d| xv[d] += pv[d];

                cpuRmsNorm(xv, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable), .bf16, c.rms_norm_eps, xnv);
                cpuLinearF16(xnv, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.mlp.gate_proj", .{l}) catch unreachable), .f16, ii, hh, gv);
                cpuLinearF16(xnv, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.mlp.up_proj", .{l}) catch unreachable), .f16, ii, hh, uv);
                for (0..ii) |d| gv[d] = cpuSilu(gv[d]) * uv[d];
                cpuLinearF16(gv, blobOf(p, raw, std.fmt.bufPrint(nb, "layers.{d}.mlp.down_proj", .{l}) catch unreachable), .f16, hh, ii, pv);
                for (0..hh) |d| xv[d] += pv[d];
            }
        }.call;

        for (0..core_start) |l| runLayer(&parsed, amf_bytes, cfg, l, pos, true, k_cache, v_cache, x, xn, q, k, v, attn_out, proj, gbuf, ubuf, &nbuf);
        if (num_loops > 1 and ls.inject_x_init) @memcpy(x_init, x);
        for (0..num_loops) |r| {
            if (r >= 1 and ls.inject_x_init) {
                for (0..h) |d| x[d] = 0.5 * x[d] + 0.5 * x_init[d];
            }
            const is_r0 = (r == 0);
            for (core_start..core_end) |l| runLayer(&parsed, amf_bytes, cfg, l, pos, is_r0, k_cache, v_cache, x, xn, q, k, v, attn_out, proj, gbuf, ubuf, &nbuf);
        }
        for (core_end..n_layers) |l| runLayer(&parsed, amf_bytes, cfg, l, pos, true, k_cache, v_cache, x, xn, q, k, v, attn_out, proj, gbuf, ubuf, &nbuf);

        if (pos == tokens.len - 1) {
            cpuRmsNorm(x, blobOf(&parsed, amf_bytes, "norm.weight"), .bf16, cfg.rms_norm_eps, xn);
            cpuLinearF16(xn, blobOf(&parsed, amf_bytes, "lm_head"), .f16, vocab, h, logits);
        }
    }
    return logits;
}

// ===========================================================================
// Section 7: M7 `deepseek41` Synthetic Bundle Builder & End-to-End Tests
// ===========================================================================

pub const SynthDeepSeek41Spec = struct {
    num_encoder_layers: u32 = 2,
    num_decoder_layers: u32 = 3,
    hidden_size: u32 = 128,
    vocab_size: u32 = 256,
    num_attention_heads: u32 = 4,
    kv_lora_rank: u32 = 64,
    q_lora_rank: u32 = 64,
    qk_nope_head_dim: u32 = 32,
    qk_rope_head_dim: u32 = 32,
    v_head_dim: u32 = 32,
    swa_window: u32 = 16,
    mhc_num_streams: u32 = 4,
    num_experts: u32 = 8,
    encoder_moe_top_k: u32 = 2,
    decoder_moe_top_k: u32 = 4,
    moe_inter: u32 = 64,
    shared_inter: u32 = 64,
    max_loops: u32 = 1,
    engram_num_shards: u32 = 2,
    engram_rows: u64 = 64,
    engram_num_heads: u8 = 3,
    engram_orders: [ple_mod.ENGRAM_MAX_HEADS]u8 = .{ 2, 3, 4, 0, 0, 0, 0, 0 },
    dspark_block_width: u8 = 4,
    dspark_top_k_per_pos: u8 = 2,
    dspark_max_tree_nodes: u8 = 32,
    include_dspark: bool = true,
    tmp_dir: ?[]const u8 = null,
};

pub const SynthDeepSeek41Bundle = struct {
    cfg: GraphConfig,
    amf_bytes: []u8,
    amf_file_path: ?[:0]u8,
    engram_paths: [][:0]u8,
    dspark_amf_path: ?[:0]u8,

    pub fn deinit(self: *SynthDeepSeek41Bundle, allocator: std.mem.Allocator) void {
        self.cfg.deinit(allocator);
        allocator.free(self.amf_bytes);
        if (self.amf_file_path) |p| allocator.free(p);
        for (self.engram_paths) |p| allocator.free(p);
        allocator.free(self.engram_paths);
        if (self.dspark_amf_path) |p| allocator.free(p);
    }
};

pub fn buildSynthDeepSeek41Bundle(
    allocator: std.mem.Allocator,
    spec: SynthDeepSeek41Spec,
) !SynthDeepSeek41Bundle {
    const n_enc = spec.num_encoder_layers;
    const n_dec = spec.num_decoder_layers;
    const n_layers = n_enc + n_dec;
    const h = spec.hidden_size;
    const vocab = spec.vocab_size;
    const n_heads = spec.num_attention_heads;
    const kv_rank = spec.kv_lora_rank;
    const q_rank = spec.q_lora_rank;
    const d_nope = spec.qk_nope_head_dim;
    const d_rope = spec.qk_rope_head_dim;
    const d_v = spec.v_head_dim;
    const q_dim = n_heads * (d_nope + d_rope);
    const kv_a_dim = kv_rank + d_rope;
    const kv_b_dim = n_heads * (d_nope + d_v);
    const v_tot = n_heads * d_v;
    const streams = spec.mhc_num_streams;

    const layer_attns = try allocator.alloc(AttentionKind, n_layers);
    errdefer allocator.free(layer_attns);
    @memset(layer_attns, .mla_csa2);

    const csa2_modes = try allocator.alloc(hybrid.Csa2Mode, n_layers);
    errdefer allocator.free(csa2_modes);
    for (0..n_layers) |l| {
        const phase_local = if (l >= n_enc) (l - n_enc) else l;
        csa2_modes[l] = switch (phase_local % 3) {
            0 => .full,
            1 => .reindex,
            else => .reuse,
        };
    }

    const cfg: GraphConfig = .{
        .axes = .{
            .backbone_kind = .causal_enc_dec,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .moe_swiglu,
            .has_shared_expert = true,
            .residual_kind = .mhc_single_pass,
            .residual_branches = streams,
            .memory_lookup_kind = if (spec.engram_num_shards > 0) .engram else .none,
            .loop_schedule = .{
                .mode = if (spec.max_loops > 1) .native_recurrent else .single_pass,
                .start_layer = if (spec.max_loops > 1) n_enc else 0,
                .end_layer = n_layers,
                .max_loops = spec.max_loops,
                .inject_x_init = (spec.max_loops > 1),
            },
        },
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_heads,
        .head_dim = d_v,
        .moe_intermediate_size = spec.moe_inter,
        .shared_expert_intermediate_size = spec.shared_inter,
        .num_experts = spec.num_experts,
        .num_experts_per_tok = @max(spec.encoder_moe_top_k, spec.decoder_moe_top_k),
        .norm_topk_prob = true,
        .quant_bits = 4,
        .group_size = 64,
        .num_encoder_layers = n_enc,
        .num_decoder_layers = n_dec,
        .encoder_moe_top_k = spec.encoder_moe_top_k,
        .decoder_moe_top_k = spec.decoder_moe_top_k,
        .kv_lora_rank = kv_rank,
        .q_lora_rank = q_rank,
        .qk_nope_head_dim = d_nope,
        .qk_rope_head_dim = d_rope,
        .v_head_dim = d_v,
        .csa2_modes = csa2_modes,
        .csa2_block_tokens = 16,
        .csa2_top_k_blocks = 8,
        .fp4_kv = true,
        .fp4_rope_tail_format = .f16,
        .swa_window = spec.swa_window,
        .mhc_num_streams = streams,
        .ple_num_rows = spec.engram_rows,
        .ple_embed_dim = h,
        .ple_num_shards = spec.engram_num_shards,
        .engram_num_heads = if (spec.engram_num_shards > 0) spec.engram_num_heads else 0,
        .engram_orders = spec.engram_orders,
        .dspark_block_width = spec.dspark_block_width,
        .dspark_top_k_per_pos = spec.dspark_top_k_per_pos,
        .dspark_max_tree_nodes = spec.dspark_max_tree_nodes,
    };
    try cfg.validate();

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
            data_bytes_ov: u64,
            p_off: u64,
            p_bytes: u64,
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
                .data_bytes_override = data_bytes_ov,
                .params_offset = p_off,
                .params_bytes = p_bytes,
            });
        }
    }.call;

    const addQ4 = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            layer: u16,
            expert_id: u16,
            n_dim: u32,
            k_dim: u32,
            seed: u64,
            amp: f32,
        ) !void {
            if ((k_dim % 64) == 0) {
                const q = try fillDeterministicQ4(alloc, seed, n_dim, k_dim, amp);
                try addBlob(alloc, list, names, nm, kind, .q4_affine, layer, expert_id, .{ n_dim, k_dim, 0, 0 }, 2, q.bytes, q.data_bytes, q.params_offset, q.params_bytes);
            } else {
                const f = try fillDeterministicF16(alloc, seed, @as(usize, n_dim) * k_dim, amp);
                try addBlob(alloc, list, names, nm, kind, .f16, layer, expert_id, .{ n_dim, k_dim, 0, 0 }, 2, f, 0, 0, 0);
            }
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens.weight", .embedding, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, 7001, @as(usize, vocab) * h, 0.25), 0, 0, 0);

    var nbuf: [160]u8 = undefined;
    const inv_h: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(h)));
    const inv_q: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(q_rank)));
    const inv_kv: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(kv_rank)));
    const inv_v: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(v_tot)));
    const inv_moe: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(spec.moe_inter)));
    const inv_sh: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(spec.shared_inter)));

    for (0..n_layers) |l| {
        const l16: u16 = @intCast(l);
        const sbase: u64 = 7100 + @as(u64, l) * 1000;
        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mhc.pre_mix.weight", .{l}) catch unreachable, .dense, .bf16, l16, amf.NO_EXPERT, .{ streams, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 1, @as(usize, streams) * h, 0.2 * inv_h), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mhc.post_mix.weight", .{l}) catch unreachable, .dense, .bf16, l16, amf.NO_EXPERT, .{ streams, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 2, @as(usize, streams) * h, 0.2 * inv_h), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mhc.res_mix.weight", .{l}) catch unreachable, .dense, .bf16, l16, amf.NO_EXPERT, .{ streams, streams, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 3, @as(usize, streams) * streams, 0.25), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 4, h, 1.0), 0, 0, 0);

        try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_a_proj", .{l}) catch unreachable, .dense, l16, amf.NO_EXPERT, q_rank, h, sbase + 10, inv_h);
        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_a_layernorm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ q_rank, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 11, q_rank, 1.0), 0, 0, 0);
        try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_b_proj", .{l}) catch unreachable, .dense, l16, amf.NO_EXPERT, q_dim, q_rank, sbase + 12, inv_q);
        try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_a_proj_with_mqa", .{l}) catch unreachable, .dense, l16, amf.NO_EXPERT, kv_a_dim, h, sbase + 13, inv_h);
        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_a_layernorm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ kv_rank, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 14, kv_rank, 1.0), 0, 0, 0);
        try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.kv_b_proj", .{l}) catch unreachable, .dense, l16, amf.NO_EXPERT, kv_b_dim, kv_rank, sbase + 15, inv_kv);
        try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable, .dense, l16, amf.NO_EXPERT, h, v_tot, sbase + 16, inv_v);
        if (csa2_modes[l] != .reuse) {
            try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.csa2_idx_proj", .{l}) catch unreachable, .dense, l16, amf.NO_EXPERT, kv_rank, h, sbase + 17, 0.35 * inv_h);
        }

        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable, .norm, .bf16, l16, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, sbase + 20, h, 1.0), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}) catch unreachable, .router, .bf16, l16, amf.NO_EXPERT, .{ spec.num_experts, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 21, @as(usize, spec.num_experts) * h, inv_h), 0, 0, 0);

        try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.gate_proj", .{l}) catch unreachable, .shared_expert, l16, amf.NO_EXPERT, spec.shared_inter, h, sbase + 30, inv_h);
        try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.up_proj", .{l}) catch unreachable, .shared_expert, l16, amf.NO_EXPERT, spec.shared_inter, h, sbase + 31, inv_h);
        try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.down_proj", .{l}) catch unreachable, .shared_expert, l16, amf.NO_EXPERT, h, spec.shared_inter, sbase + 32, inv_sh);
        try addBlob(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert_gate.weight", .{l}) catch unreachable, .shared_expert, .bf16, l16, amf.NO_EXPERT, .{ 1, h, 0, 0 }, 2, try fillDeterministicBf16(allocator, sbase + 33, h, 0.25 * inv_h), 0, 0, 0);

        for (0..spec.num_experts) |e| {
            const e16: u16 = @intCast(e);
            const eseed = sbase + 100 + @as(u64, e) * 17;
            try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }) catch unreachable, .hot_expert, l16, e16, spec.moe_inter, h, eseed + 0, inv_h);
            try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }) catch unreachable, .hot_expert, l16, e16, spec.moe_inter, h, eseed + 1, inv_h);
            try addQ4(allocator, &blobs, &owned_names, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }) catch unreachable, .hot_expert, l16, e16, h, spec.moe_inter, eseed + 2, inv_moe);
        }
    }

    // CED Encoder -> Decoder global KV projector bridge.
    try addBlob(allocator, &blobs, &owned_names, "enc_dec.norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 79001, h, 1.0), 0, 0, 0);
    try addQ4(allocator, &blobs, &owned_names, "enc_dec.global_kv_a_proj", .dense, amf.NO_LAYER, amf.NO_EXPERT, kv_a_dim, h, 79002, inv_h);
    try addBlob(allocator, &blobs, &owned_names, "enc_dec.global_kv_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ kv_rank, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 79003, kv_rank, 1.0), 0, 0, 0);
    try addQ4(allocator, &blobs, &owned_names, "enc_dec.global_kv_b_proj", .dense, amf.NO_LAYER, amf.NO_EXPERT, kv_b_dim, kv_rank, 79004, inv_kv);

    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 79010, h, 1.0), 0, 0, 0);
    try addQ4(allocator, &blobs, &owned_names, "lm_head", .lm_head, amf.NO_LAYER, amf.NO_EXPERT, vocab, h, 79011, inv_h);

    const amf_bytes = try buildTestAmf(allocator, "deepseek41-synth", blobs.items);
    errdefer allocator.free(amf_bytes);

    var amf_file_path: ?[:0]u8 = null;
    errdefer if (amf_file_path) |p| allocator.free(p);
    var engram_paths = try allocator.alloc([:0]u8, if (spec.tmp_dir != null) spec.engram_num_shards else 0);
    var built_shards: usize = 0;
    errdefer {
        for (0..built_shards) |i| allocator.free(engram_paths[i]);
        allocator.free(engram_paths);
    }
    var dspark_amf_path: ?[:0]u8 = null;
    errdefer if (dspark_amf_path) |p| allocator.free(p);

    if (spec.tmp_dir) |dir| {
        amf_file_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.amf", .{dir}, 0);
        try writeBytesFile(amf_file_path.?, amf_bytes);

        if (spec.engram_num_shards > 0) {
            const rows_per_shard = spec.engram_rows / spec.engram_num_shards;
            for (0..spec.engram_num_shards) |s| {
                const cnt: u32 = @intCast(if (s + 1 == spec.engram_num_shards) (spec.engram_rows - rows_per_shard * s) else rows_per_shard);
                var s_blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
                var s_names: std.ArrayListUnmanaged([]u8) = .empty;
                defer {
                    for (s_blobs.items) |b| allocator.free(b.bytes);
                    s_blobs.deinit(allocator);
                    for (s_names.items) |n| allocator.free(n);
                    s_names.deinit(allocator);
                }
                for (0..n_layers) |l| {
                    const nm = if (spec.engram_num_shards > 1)
                        std.fmt.bufPrint(&nbuf, "engram.layers.{d}.shard.{d}", .{ l, s }) catch unreachable
                    else
                        std.fmt.bufPrint(&nbuf, "engram.layers.{d}", .{l}) catch unreachable;
                    const q = try fillDeterministicQ4(allocator, 88000 + @as(u64, l) * 31 + s, cnt, h * 2, 0.15);
                    try addBlob(allocator, &s_blobs, &s_names, nm, .sparse_table, .q4_affine, @intCast(l), amf.NO_EXPERT, .{ cnt, h * 2, 0, 0 }, 2, q.bytes, q.data_bytes, q.params_offset, q.params_bytes);
                }
                const shard_img = try buildTestAmf(allocator, "deepseek41-engram", s_blobs.items);
                defer allocator.free(shard_img);
                engram_paths[s] = try std.fmt.allocPrintSentinel(allocator, "{s}/engram_{d}.amf", .{ dir, s }, 0);
                try writeBytesFile(engram_paths[s], shard_img);
                built_shards += 1;
            }
        }

        if (spec.include_dspark) {
            var d_blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
            var d_names: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (d_blobs.items) |b| allocator.free(b.bytes);
                d_blobs.deinit(allocator);
                for (d_names.items) |n| allocator.free(n);
                d_names.deinit(allocator);
            }
            try addBlob(allocator, &d_blobs, &d_names, "dspark.enc_proj.weight", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 91001, @as(usize, h) * h, inv_h), 0, 0, 0);
            try addBlob(allocator, &d_blobs, &d_names, "dspark.dec_proj.weight", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 91002, @as(usize, h) * h, inv_h), 0, 0, 0);
            try addBlob(allocator, &d_blobs, &d_names, "dspark.norm.weight", .norm, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, 91003, h, 1.0), 0, 0, 0);
            for (0..spec.dspark_block_width) |slot| {
                try addBlob(allocator, &d_blobs, &d_names, std.fmt.bufPrint(&nbuf, "dspark.slot.{d}.proj.weight", .{slot}) catch unreachable, .dense, .f16, @intCast(slot), amf.NO_EXPERT, .{ h, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 91100 + @as(u64, slot) * 7, @as(usize, h) * h, inv_h), 0, 0, 0);
                try addBlob(allocator, &d_blobs, &d_names, std.fmt.bufPrint(&nbuf, "dspark.slot.{d}.embed.weight", .{slot}) catch unreachable, .embedding, .f16, @intCast(slot), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, 91200 + @as(u64, slot) * 7, h, 0.25), 0, 0, 0);
            }
            const ds_img = try buildTestAmf(allocator, "deepseek41-dspark", d_blobs.items);
            defer allocator.free(ds_img);
            dspark_amf_path = try std.fmt.allocPrintSentinel(allocator, "{s}/dspark.amf", .{dir}, 0);
            try writeBytesFile(dspark_amf_path.?, ds_img);
        }
    }

    return .{
        .cfg = cfg,
        .amf_bytes = amf_bytes,
        .amf_file_path = amf_file_path,
        .engram_paths = engram_paths,
        .dspark_amf_path = dspark_amf_path,
    };
}

pub const SynthVisionTowerSpec = struct {
    num_layers: u32 = 3,
    vis_hidden: u32 = 64,
    vis_intermediate: u32 = 128,
    lm_hidden: u32 = 64,
    merger_hidden: u32 = 128,
    patch_size: u32 = 16,
    t_patch: u32 = 2,
    spatial_merge: u32 = 2,
    q4_qkv: bool = true,
    swiglu: bool = false,
};

pub fn buildSynthVisionTowerAmfBytes(allocator: std.mem.Allocator, spec: SynthVisionTowerSpec) ![]u8 {
    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (blobs.items) |b| allocator.free(b.bytes);
        blobs.deinit(allocator);
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    const addVis = struct {
        fn dense(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            nms: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            layer: u16,
            dt: amf.DType,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try nms.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = if (ndim == 1) .norm else .dense,
                .dtype = dt,
                .layer = layer,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
            });
        }
    };

    const vh = spec.vis_hidden;
    const vi = spec.vis_intermediate;
    const mh = spec.merger_hidden;
    const sm_in = vh * spec.spatial_merge * spec.spatial_merge;
    const pe_in = 3 * spec.t_patch * spec.patch_size * spec.patch_size;
    const pfx = if (spec.swiglu) "vision." else "visual.";
    var nb: [96]u8 = undefined;

    try addVis.dense(
        allocator,
        &blobs,
        &names,
        std.fmt.bufPrint(&nb, "{s}patch_embed.proj.weight", .{pfx}) catch unreachable,
        amf.NO_LAYER,
        .f16,
        .{ vh, pe_in, 0, 0 },
        2,
        try fillDeterministicF16(allocator, 7101, vh * pe_in, 0.02),
    );
    try addVis.dense(
        allocator,
        &blobs,
        &names,
        std.fmt.bufPrint(&nb, "{s}patch_embed.proj.bias", .{pfx}) catch unreachable,
        amf.NO_LAYER,
        .f16,
        .{ vh, 0, 0, 0 },
        1,
        try fillDeterministicF16(allocator, 7102, vh, 0.005),
    );

    for (0..spec.num_layers) |l| {
        const s0: u64 = 8000 + l * 100;
        const l16: u16 = @intCast(l);
        try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.norm1.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, s0 + 1, vh, 1.0));
        try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.norm2.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, s0 + 2, vh, 1.0));
        if (!spec.swiglu) {
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.norm1.bias", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, s0 + 3, vh, 0.01));
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.norm2.bias", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, s0 + 4, vh, 0.01));
        }

        if (spec.q4_qkv and (vh % 64) == 0) {
            const q4 = try fillDeterministicQ4(allocator, s0 + 5, 3 * vh, vh, 0.03);
            const dup = try allocator.dupe(u8, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.qkv.weight", .{ pfx, l }) catch unreachable);
            try names.append(allocator, dup);
            try blobs.append(allocator, .{
                .name = dup,
                .kind = .dense,
                .dtype = .q4_affine,
                .layer = l16,
                .shape = .{ 3 * vh, vh, 0, 0 },
                .ndim = 2,
                .bytes = q4.bytes,
                .data_bytes_override = q4.data_bytes,
                .params_offset = q4.params_offset,
                .params_bytes = q4.params_bytes,
            });
        } else {
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.qkv.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ 3 * vh, vh, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 5, 3 * vh * vh, 0.03));
        }
        try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.qkv.bias", .{ pfx, l }) catch unreachable, l16, .f16, .{ 3 * vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, s0 + 6, 3 * vh, 0.005));
        try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.proj.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, vh, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 7, vh * vh, 0.03));
        try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.attn.proj.bias", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, s0 + 8, vh, 0.005));

        if (spec.swiglu) {
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.gate_proj.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ vi, vh, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 9, vi * vh, 0.02));
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.up_proj.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ vi, vh, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 10, vi * vh, 0.02));
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.down_proj.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, vi, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 11, vh * vi, 0.02));
        } else {
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.linear_fc1.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ vi, vh, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 9, vi * vh, 0.02));
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.linear_fc1.bias", .{ pfx, l }) catch unreachable, l16, .f16, .{ vi, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, s0 + 10, vi, 0.005));
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.linear_fc2.weight", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, vi, 0, 0 }, 2, try fillDeterministicF16(allocator, s0 + 11, vh * vi, 0.02));
            try addVis.dense(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "{s}blocks.{d}.mlp.linear_fc2.bias", .{ pfx, l }) catch unreachable, l16, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, s0 + 12, vh, 0.005));
        }
    }

    if (spec.swiglu) {
        try addVis.dense(allocator, &blobs, &names, "vision.norm.weight", amf.NO_LAYER, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, 9101, vh, 1.0));
        try addVis.dense(allocator, &blobs, &names, "aligner.w1.weight", amf.NO_LAYER, .f16, .{ mh, sm_in, 0, 0 }, 2, try fillDeterministicF16(allocator, 9102, mh * sm_in, 0.02));
        try addVis.dense(allocator, &blobs, &names, "aligner.w2.weight", amf.NO_LAYER, .f16, .{ spec.lm_hidden, mh, 0, 0 }, 2, try fillDeterministicF16(allocator, 9103, spec.lm_hidden * mh, 0.02));
    } else {
        try addVis.dense(allocator, &blobs, &names, "visual.merger.norm.weight", amf.NO_LAYER, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, 9101, vh, 1.0));
        try addVis.dense(allocator, &blobs, &names, "visual.merger.norm.bias", amf.NO_LAYER, .f16, .{ vh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, 9102, vh, 0.01));
        try addVis.dense(allocator, &blobs, &names, "visual.merger.linear_fc1.weight", amf.NO_LAYER, .f16, .{ mh, sm_in, 0, 0 }, 2, try fillDeterministicF16(allocator, 9103, mh * sm_in, 0.02));
        try addVis.dense(allocator, &blobs, &names, "visual.merger.linear_fc1.bias", amf.NO_LAYER, .f16, .{ mh, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, 9104, mh, 0.005));
        try addVis.dense(allocator, &blobs, &names, "visual.merger.linear_fc2.weight", amf.NO_LAYER, .f16, .{ spec.lm_hidden, mh, 0, 0 }, 2, try fillDeterministicF16(allocator, 9105, spec.lm_hidden * mh, 0.02));
        try addVis.dense(allocator, &blobs, &names, "visual.merger.linear_fc2.bias", amf.NO_LAYER, .f16, .{ spec.lm_hidden, 0, 0, 0 }, 1, try fillDeterministicF16(allocator, 9106, spec.lm_hidden, 0.005));
    }
    return buildTestAmf(allocator, "synth-vit-tower", blobs.items);
}

pub const SynthInkling2LoraOverlay = struct {
    specs: []const lora.SyntheticLoraSpec,
    scale: f32,
};

pub fn applyOverlayToF16Weight(
    allocator: std.mem.Allocator,
    base_bytes: []const u8,
    n: usize,
    k: usize,
    spec: *const lora.SyntheticLoraSpec,
    scale: f32,
) ![]u8 {
    const out = try allocator.alloc(u8, n * k * 2);
    const r: usize = spec.rank;
    const s64: f64 = @floatCast(scale);

    for (0..n) |i| {
        var b_row: [lora.MAX_LORA_RANK]f64 = undefined;
        for (0..r) |j| {
            const bf: f16 = @floatCast(spec.b_f32[i * r + j]);
            b_row[j] = @floatCast(bf);
        }
        var norm_sq: f64 = 0.0;
        var row_eff: [256]f64 = undefined;
        std.debug.assert(k <= row_eff.len);
        for (0..k) |t| {
            const w0_bits = std.mem.readInt(u16, base_bytes[(i * k + t) * 2 ..][0..2], .little);
            const w0_f16: f16 = @bitCast(w0_bits);
            var ba: f64 = 0.0;
            for (0..r) |j| {
                const af: f16 = @floatCast(spec.a_f32[j * k + t]);
                ba += b_row[j] * @as(f64, @floatCast(af));
            }
            const eff = @as(f64, @floatCast(w0_f16)) + s64 * ba;
            row_eff[t] = eff;
            norm_sq += eff * eff;
        }
        const gamma: f64 = if (spec.dora_mag_f32) |mag|
            @as(f64, mag[i]) / @sqrt(norm_sq + 1.0e-12)
        else
            1.0;
        for (0..k) |t| {
            const final_f16: f16 = @floatCast(gamma * row_eff[t]);
            std.mem.writeInt(u16, out[(i * k + t) * 2 ..][0..2], @bitCast(final_f16), .little);
        }
    }
    return out;
}

pub const SynthInkling2LoopBundle = struct {
    cfg: GraphConfig,
    amf_bytes: []u8,
};

pub fn buildSynthInkling2LoopBundle(
    allocator: std.mem.Allocator,
) !SynthInkling2LoopBundle {
    return buildSynthInkling2LoopAmf(allocator, null);
}

pub fn buildSynthInkling2LoopAmf(
    allocator: std.mem.Allocator,
    overlay: ?SynthInkling2LoraOverlay,
) !SynthInkling2LoopBundle {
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

    const layer_attns = try allocator.alloc(AttentionKind, n_layers);
    @memset(layer_attns, .gqa_full);

    const cfg: GraphConfig = .{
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
                .layout = .row_major,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
            });
        }
    }.call;

    const addOverlayLin = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            layer: u32,
            target: lora.TargetProjection,
            n_out: u32,
            k_in: u32,
            seed: u64,
            amp: f32,
            ov: ?SynthInkling2LoraOverlay,
        ) !void {
            const base = try fillDeterministicF16(alloc, seed, @as(usize, n_out) * k_in, amp);
            if (ov) |o| {
                for (o.specs) |*sp| {
                    if (sp.layer == layer and sp.target == target) {
                        defer alloc.free(base);
                        const merged = try applyOverlayToF16Weight(alloc, base, n_out, k_in, sp, o.scale);
                        try addBlob(alloc, list, names, nm, .dense, .f16, @intCast(layer), amf.NO_EXPERT, .{ n_out, k_in, 0, 0 }, 2, merged);
                        return;
                    }
                }
            }
            try addBlob(alloc, list, names, nm, .dense, .f16, @intCast(layer), amf.NO_EXPERT, .{ n_out, k_in, 0, 0 }, 2, base);
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 8101, vocab * h, 0.20));

    var nbuf: [128]u8 = undefined;
    for (0..n_layers) |l| {
        const l32: u32 = @intCast(l);
        const sb: u64 = 9000 + l * 100;
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));

        try addOverlayLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wq_du", .{l}), l32, .q_proj, qd, h, sb + 1, 0.08, overlay);
        try addOverlayLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wk_dv", .{l}), l32, .k_proj, kvd, h, sb + 2, 0.08, overlay);
        try addOverlayLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wv_dv", .{l}), l32, .v_proj, kvd, h, sb + 3, 0.08, overlay);
        try addOverlayLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wo_ud", .{l}), l32, .o_proj, h, qd, sb + 4, 0.08, overlay);
        try addOverlayLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wr_du", .{l}), l32, .wr_du, n_heads * d_rel, h, sb + 5, 0.06, overlay);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.rel_logits_proj.proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ rel_extent, d_rel, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 6, rel_extent * d_rel, 0.08));
        try addOverlayLin(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.gate_attn", .{l}), l32, .gate_attn, qd, h, sb + 7, 0.08, overlay);

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate", .{l}), .router, .f16, @intCast(l), amf.NO_EXPERT, .{ n_exp, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 8, n_exp * h, 0.12));
        for (0..n_exp) |e| {
            const es: u64 = sb + 20 + e * 4;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.w13", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ 2 * inter, h, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 1, 2 * inter * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .f16, @intCast(l), @intCast(e), .{ h, inter, 0, 0 }, 2, try fillDeterministicF16(allocator, es + 2, h * inter, 0.06));
        }
    }

    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 8999, vocab * h, 0.15));

    const amf_bytes = try buildTestAmf(allocator, "test-inkling2-loop-lora", blobs.items);
    return .{ .cfg = cfg, .amf_bytes = amf_bytes };
}

pub fn fillDeterministicF32Slice(dst: []f32, seed: u64, amp: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (dst) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * amp;
}

pub fn fillTestSolidBgra8Frame(frame: metal.VisionFrame, width: u32, height: u32, r: u8, g_ch: u8, b: u8) !void {
    var guard = try frame.lockPlane(0, false);
    errdefer guard.release();
    for (0..height) |y| {
        const row = guard.rowBytes(@intCast(y));
        for (0..width) |x| {
            row[x * 4 + 0] = b;
            row[x * 4 + 1] = g_ch;
            row[x * 4 + 2] = r;
            row[x * 4 + 3] = 255;
        }
    }
    try guard.unlock();
}

pub fn buildSynthGlm5VisionSidecarAmfBytes(
    allocator: std.mem.Allocator,
    num_layers: u32,
    vis_hidden: u32,
    head_dim: u32,
    vis_intermediate: u32,
    lm_hidden: u32,
    proj_intermediate: u32,
    patch_size: u32,
    t_patch: u32,
    spatial_merge: u32,
) ![]u8 {
    var blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (blobs.items) |b| allocator.free(b.bytes);
        blobs.deinit(allocator);
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    const addVis = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(TestTensorBlob),
            nms: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            layer: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try nms.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = if (ndim == 1) .norm else .dense,
                .dtype = .bf16,
                .layer = layer,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
            });
        }
    }.call;

    const pe_in = 3 * t_patch * patch_size * patch_size;
    var nb: [128]u8 = undefined;
    try addVis(allocator, &blobs, &names, "visual.patch_embed.proj.weight", amf.NO_LAYER, .{ vis_hidden, pe_in, 0, 0 }, 2, try fillDeterministicBf16(allocator, 31001, vis_hidden * pe_in, 0.04));
    try addVis(allocator, &blobs, &names, "visual.patch_embed.proj.bias", amf.NO_LAYER, .{ vis_hidden, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 31002, vis_hidden, 0.01));

    for (0..num_layers) |l| {
        const s0: u64 = 32000 + l * 200;
        const l16: u16 = @intCast(l);
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.norm1.weight", .{l}) catch unreachable, l16, .{ vis_hidden, 0, 0, 0 }, 1, try fillConstantBf16(allocator, vis_hidden, 1.0));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.norm2.weight", .{l}) catch unreachable, l16, .{ vis_hidden, 0, 0, 0 }, 1, try fillConstantBf16(allocator, vis_hidden, 1.0));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.q_norm.weight", .{l}) catch unreachable, l16, .{ head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, head_dim, 1.0));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.k_norm.weight", .{l}) catch unreachable, l16, .{ head_dim, 0, 0, 0 }, 1, try fillConstantBf16(allocator, head_dim, 1.0));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.qkv.weight", .{l}) catch unreachable, l16, .{ 3 * vis_hidden, vis_hidden, 0, 0 }, 2, try fillDeterministicBf16(allocator, s0 + 1, 3 * vis_hidden * vis_hidden, 0.05));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.qkv.bias", .{l}) catch unreachable, l16, .{ 3 * vis_hidden, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, s0 + 2, 3 * vis_hidden, 0.01));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.proj.weight", .{l}) catch unreachable, l16, .{ vis_hidden, vis_hidden, 0, 0 }, 2, try fillDeterministicBf16(allocator, s0 + 3, vis_hidden * vis_hidden, 0.05));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.proj.bias", .{l}) catch unreachable, l16, .{ vis_hidden, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, s0 + 4, vis_hidden, 0.01));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.gate_proj.weight", .{l}) catch unreachable, l16, .{ vis_intermediate, vis_hidden, 0, 0 }, 2, try fillDeterministicBf16(allocator, s0 + 5, vis_intermediate * vis_hidden, 0.05));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.gate_proj.bias", .{l}) catch unreachable, l16, .{ vis_intermediate, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, s0 + 6, vis_intermediate, 0.01));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.up_proj.weight", .{l}) catch unreachable, l16, .{ vis_intermediate, vis_hidden, 0, 0 }, 2, try fillDeterministicBf16(allocator, s0 + 7, vis_intermediate * vis_hidden, 0.05));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.up_proj.bias", .{l}) catch unreachable, l16, .{ vis_intermediate, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, s0 + 8, vis_intermediate, 0.01));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.down_proj.weight", .{l}) catch unreachable, l16, .{ vis_hidden, vis_intermediate, 0, 0 }, 2, try fillDeterministicBf16(allocator, s0 + 9, vis_hidden * vis_intermediate, 0.05));
        try addVis(allocator, &blobs, &names, std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.down_proj.bias", .{l}) catch unreachable, l16, .{ vis_hidden, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, s0 + 10, vis_hidden, 0.01));
    }

    try addVis(allocator, &blobs, &names, "visual.post_layernorm.weight", amf.NO_LAYER, .{ vis_hidden, 0, 0, 0 }, 1, try fillConstantBf16(allocator, vis_hidden, 1.0));
    // Exact 4D Conv2d `[out_H, vis_H, sm, sm]` layout matching `Glm5NextVisionModel.downsample`.
    try addVis(allocator, &blobs, &names, "visual.downsample.weight", amf.NO_LAYER, .{ lm_hidden, vis_hidden, spatial_merge, spatial_merge }, 4, try fillDeterministicBf16(allocator, 33001, lm_hidden * vis_hidden * spatial_merge * spatial_merge, 0.08));
    try addVis(allocator, &blobs, &names, "visual.downsample.bias", amf.NO_LAYER, .{ lm_hidden, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 33002, lm_hidden, 0.01));
    try addVis(allocator, &blobs, &names, "visual.merger.proj.weight", amf.NO_LAYER, .{ lm_hidden, lm_hidden, 0, 0 }, 2, try fillDeterministicBf16(allocator, 33003, lm_hidden * lm_hidden, 0.08));
    try addVis(allocator, &blobs, &names, "visual.merger.post_projection_norm.weight", amf.NO_LAYER, .{ lm_hidden, 0, 0, 0 }, 1, try fillConstantBf16(allocator, lm_hidden, 1.0));
    try addVis(allocator, &blobs, &names, "visual.merger.post_projection_norm.bias", amf.NO_LAYER, .{ lm_hidden, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, 33004, lm_hidden, 0.01));
    try addVis(allocator, &blobs, &names, "visual.merger.gate_proj.weight", amf.NO_LAYER, .{ proj_intermediate, lm_hidden, 0, 0 }, 2, try fillDeterministicBf16(allocator, 33005, proj_intermediate * lm_hidden, 0.08));
    try addVis(allocator, &blobs, &names, "visual.merger.up_proj.weight", amf.NO_LAYER, .{ proj_intermediate, lm_hidden, 0, 0 }, 2, try fillDeterministicBf16(allocator, 33006, proj_intermediate * lm_hidden, 0.08));
    try addVis(allocator, &blobs, &names, "visual.merger.down_proj.weight", amf.NO_LAYER, .{ lm_hidden, proj_intermediate, 0, 0 }, 2, try fillDeterministicBf16(allocator, 33007, lm_hidden * proj_intermediate, 0.08));
    return buildTestAmf(allocator, "synth-glm5-vision", blobs.items);
}

pub fn fillDeterministicQ3(
    allocator: std.mem.Allocator,
    seed: u64,
    n: usize,
    k: usize,
    amp: f32,
) !struct { bytes: []u8, data_bytes: u64, params_offset: u64, params_bytes: u64 } {
    const groups_per_row = k / 64;
    const q_bytes = n * groups_per_row * 24;
    const p_off: usize = amf.align64(q_bytes);
    const p_bytes = n * groups_per_row * 4;
    const out = try allocator.alloc(u8, p_off + p_bytes);
    @memset(out, 0);
    var s: u64 = seed ^ 0x517cc1b727220a95;
    for (0..q_bytes) |i| {
        s +%= 0x9e3779b97f4a7c15;
        var z = s;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        out[i] = @truncate(z >> 24);
    }
    const scale_f16: u16 = @bitCast(@as(f16, @floatCast(amp / 3.5)));
    const bias_f16: u16 = @bitCast(@as(f16, @floatCast(-amp)));
    var pi: usize = p_off;
    for (0..n * groups_per_row) |_| {
        std.mem.writeInt(u16, out[pi..][0..2], scale_f16, .little);
        std.mem.writeInt(u16, out[pi + 2 ..][0..2], bias_f16, .little);
        pi += 4;
    }
    return .{
        .bytes = out,
        .data_bytes = @intCast(q_bytes),
        .params_offset = @intCast(p_off),
        .params_bytes = @intCast(p_bytes),
    };
}

pub fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn cosSimF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        dot += @as(f64, av) * @as(f64, bv);
        na += @as(f64, av) * @as(f64, av);
        nb += @as(f64, bv) * @as(f64, bv);
    }
    return dot / @sqrt(na * nb);
}

pub fn cpuMatvecF16(w_bytes: []const u8, x: []const f32, out: []f32, n: usize, k: usize) void {
    const total_elems = n * k;
    std.debug.assert(w_bytes.len >= total_elems * 2);
    for (0..n) |r| {
        var acc: f32 = 0.0;
        const row_off = r * k * 2;
        for (0..k) |c| {
            const h: f16 = @bitCast(std.mem.readInt(u16, w_bytes[row_off + c * 2 ..][0..2], .little));
            acc += @as(f32, @floatCast(h)) * x[c];
        }
        out[r] = acc;
    }
}

pub fn cpuMatvecQ3(w_bytes: []const u8, params_off: usize, x: []const f32, out: []f32, n: usize, k: usize) void {
    const groups = k / 64;
    var dq: [64]f32 = undefined;
    for (0..n) |r| {
        var acc: f32 = 0.0;
        for (0..groups) |g| {
            const c_off = (r * groups + g) * 24;
            const p_off = params_off + (r * groups + g) * 4;
            const sb: quant.ScaleBias = .{
                .scale = @bitCast(std.mem.readInt(u16, w_bytes[p_off..][0..2], .little)),
                .bias = @bitCast(std.mem.readInt(u16, w_bytes[p_off + 2 ..][0..2], .little)),
            };
            quant.QuantOps(.{ .bits = .q3, .group_size = 64 }).dequantizeGroup(w_bytes[c_off..][0..24], sb, &dq);
            for (0..64) |i| acc += dq[i] * x[g * 64 + i];
        }
        out[r] = acc;
    }
}

pub fn cpuRmsNormBf16(x: []const f32, w_bytes: []const u8, out: []f32, eps: f32) void {
    var sq: f32 = 0.0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| {
        const wb = std.mem.readInt(u16, w_bytes[i * 2 ..][0..2], .little);
        out[i] = x[i] * inv * quant.bf16ToF32(wb);
    }
}

pub fn cpuRopeInterleaveInPlace(vec: []f32, n_heads: usize, d_rope: usize, pos: u32, theta: f32) void {
    const half_d = d_rope / 2;
    const pos_f: f32 = @floatFromInt(pos);
    for (0..n_heads) |hd| {
        const base = hd * d_rope;
        for (0..half_d) |i| {
            const exp_v = -(@as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(d_rope)));
            const ang = pos_f * std.math.pow(f32, theta, exp_v);
            const c = @cos(ang);
            const s = @sin(ang);
            const x0 = vec[base + 2 * i];
            const x1 = vec[base + 2 * i + 1];
            vec[base + 2 * i] = x0 * c - x1 * s;
            vec[base + 2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

pub fn m94ResolveModelsDir() ?[]const u8 {
    if (std.c.getenv("AMINFER_MODELS_DIR")) |env_c| {
        const s = std.mem.span(env_c);
        if (s.len > 0) return s;
    }
    return null;
}

pub fn m94ReadFileBytesPosix(allocator: std.mem.Allocator, path_z: [:0]const u8) ![]u8 {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    var list: std.ArrayListUnmanaged(u8) = .empty;
    errdefer list.deinit(allocator);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &chunk, chunk.len);
        if (n < 0) return error.IoReadFailed;
        if (n == 0) break;
        try list.appendSlice(allocator, chunk[0..@intCast(n)]);
    }
    return list.toOwnedSlice(allocator);
}

pub fn m94LoadBundleConfig(allocator: std.mem.Allocator, bundle_dir: []const u8, model_path_z: [:0]const u8) !?GraphConfig {
    var af = amf.AmfFile.open(allocator, model_path_z) catch return null;
    defer af.close(allocator);
    if (try af.readMetadataAlloc(allocator, amf.META_CONFIG_JSON)) |cfg_json| {
        defer allocator.free(cfg_json);
        return try GraphConfig.fromJson(allocator, cfg_json);
    }
    const cfg_path = try std.fs.path.joinZ(allocator, &.{ bundle_dir, "config.json" });
    defer allocator.free(cfg_path);
    const cfg_json = m94ReadFileBytesPosix(allocator, cfg_path) catch return null;
    defer allocator.free(cfg_json);
    return try GraphConfig.fromJson(allocator, cfg_json);
}

pub fn m94ArgmaxF16(logits: []const f16) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        const f: f32 = @floatCast(v);
        if (f > best_v) {
            best_v = f;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

pub fn m94CosineSimF16(a: []const f16, b: []const f16) f32 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = @floatCast(av);
        const bf: f64 = @floatCast(bv);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom == 0.0) return 0.0;
    return @floatCast(dot / denom);
}

pub fn m94ExpectAllFiniteF16(slice: []const f16) !void {
    for (slice) |v| {
        try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(v))));
    }
}

pub fn cosineSimilarityF16(a: []const f16, b: []const f16) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |va, vb| {
        const fa: f64 = @floatCast(va);
        const fb: f64 = @floatCast(vb);
        if (!std.math.isFinite(fa) or !std.math.isFinite(fb)) continue;
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom <= 0.0) return 0.0;
    return dot / denom;
}

pub fn buildSynthInkling2LoopG30Bundle(
    allocator: std.mem.Allocator,
    hetero_q4_q3: bool,
) !SynthInkling2LoopBundle {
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

    const layer_attns = try allocator.alloc(AttentionKind, n_layers);
    errdefer allocator.free(layer_attns);
    @memset(layer_attns, .gqa_full);

    // Layers 0, 2 are local SWA; layers 1, 3 are global full-attention (mirrors 40/48 SWA + 8/48 global).
    const local_flags = try allocator.alloc(bool, n_layers);
    errdefer allocator.free(local_flags);
    local_flags[0] = true;
    local_flags[1] = false;
    local_flags[2] = true;
    local_flags[3] = false;

    const cfg: GraphConfig = .{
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
            .local_layer_flags = local_flags,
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
            data_bytes_ov: u64,
            params_off: u64,
            params_len: u64,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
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
                .data_bytes_override = data_bytes_ov,
                .params_offset = params_off,
                .params_bytes = params_len,
            });
        }
    }.call;

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 8301, vocab * h, 0.20), 0, 0, 0);

    var nbuf: [128]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 9400 + l * 100;
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0, 0);

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wq_du", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 1, qd * h, 0.08), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wk_dv", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kvd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 2, kvd * h, 0.08), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wv_dv", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ kvd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 3, kvd * h, 0.08), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wo_ud", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ h, qd, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 4, h * qd, 0.08), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.wr_du", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ n_heads * d_rel, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 5, n_heads * d_rel * h, 0.06), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.rel_logits_proj.proj", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ rel_extent, d_rel, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 6, rel_extent * d_rel, 0.08), 0, 0, 0);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.gate_attn", .{l}), .dense, .f16, @intCast(l), amf.NO_EXPERT, .{ qd, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 7, qd * h, 0.08), 0, 0, 0);

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate", .{l}), .router, .f16, @intCast(l), amf.NO_EXPERT, .{ n_exp, h, 0, 0 }, 2, try fillDeterministicF16(allocator, sb + 8, n_exp * h, 0.12), 0, 0, 0);
        for (0..n_exp) |e| {
            const es: u64 = sb + 20 + e * 4;
            if (hetero_q4_q3 and (e % 2) == 1) {
                const w13 = try fillDeterministicQ3(allocator, es + 1, 2 * inter, h, 0.08);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.w13", .{ l, e }), .hot_expert, .q3_affine, @intCast(l), @intCast(e), .{ 2 * inter, h, 0, 0 }, 2, w13.bytes, w13.data_bytes, w13.params_offset, w13.params_bytes);
                const w2 = try fillDeterministicQ3(allocator, es + 2, h, inter, 0.08);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .q3_affine, @intCast(l), @intCast(e), .{ h, inter, 0, 0 }, 2, w2.bytes, w2.data_bytes, w2.params_offset, w2.params_bytes);
            } else {
                const w13 = try fillDeterministicQ4(allocator, es + 1, 2 * inter, h, 0.08);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.w13", .{ l, e }), .hot_expert, .q4_affine, @intCast(l), @intCast(e), .{ 2 * inter, h, 0, 0 }, 2, w13.bytes, w13.data_bytes, w13.params_offset, w13.params_bytes);
                const w2 = try fillDeterministicQ4(allocator, es + 2, h, inter, 0.08);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .q4_affine, @intCast(l), @intCast(e), .{ h, inter, 0, 0 }, 2, w2.bytes, w2.data_bytes, w2.params_offset, w2.params_bytes);
            }
        }
    }

    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillConstantBf16(allocator, h, 1.0), 0, 0, 0);
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try fillDeterministicF16(allocator, 8997, vocab * h, 0.15), 0, 0, 0);

    const amf_bytes = try buildTestAmf(allocator, "test-inkling2-loop-g30", blobs.items);
    return .{ .cfg = cfg, .amf_bytes = amf_bytes };
}

/// Specification for a synthetic 2-stage `DMTP` (`M9.20`) test bundle combining:
/// 1. A 4-layer `qwen4_exp` 4-stream HC target (`model.amf`, `target_layer_ids = [0, 1, 2, 3]`),
/// 2. A matching 1-layer `qwen4_exp_mtp` Stage 1 draft (`mtp.amf` + `mtp_config.json`), and
/// 3. A matching `DFlash2-HC` Stage 2 draft (`dmtp.amf` + `dmtp_config.json`, aligned with
///    `#927 §4` compacted tensor names `<= 43 B`, BF16 or `q4_affine g=64`, optional Q4 codebooks).
pub const SynthDmtpSpec = struct {
    hidden_size: u32 = 64,
    vocab_size: u32 = 128,
    num_attention_heads: u32 = 2,
    num_key_value_heads: u32 = 1,
    head_dim: u32 = 64,
    gdn_kh: u32 = 2,
    gdn_vh: u32 = 2,
    gdn_kd: u32 = 32,
    gdn_vd: u32 = 32,
    moe_inter: u32 = 64,
    shared_inter: u32 = 64,
    num_experts: u32 = 4,
    top_k: u32 = 2,
    hc_lowrank: u32 = 64,
    dmtp_num_layers: u32 = 2,
    dmtp_intermediate_size: u32 = 64,
    dmtp_num_attention_heads: u32 = 2,
    dmtp_num_key_value_heads: u32 = 1,
    dmtp_head_dim: u32 = 64,
    dmtp_block_size: u32 = 8,
    dmtp_mask_token_id: u32 = 120,
    dmtp_conv_kernel_size: u32 = 2,
    dmtp_conv_group_size: u32 = 16,
    dmtp_selector_rank: u32 = 64,
    dmtp_selector_top_k: u32 = 16,
    dmtp_t1_residual_rank: u32 = 64,
    dmtp_sliding_window: u32 = 2049,
    dmtp_clip_mlp_output: f32 = 1000.0,
    /// When `true`, quantize all `dmtp.amf` 2D linears + `blk_inj` to `q4_affine g=64`
    /// (preserving `canFuseQwen4Hc` guard `blk_inj_dtype == in_mix_dn_dtype`), keeping
    /// 1D norms and `base_kernel` in `bf16`.
    use_q4_dmtp: bool = false,
    /// When `true` (together with `use_q4_dmtp = true`), also quantize
    /// `candidate_selector.{predecessor,successor}_codebook` to `q4_affine g=64`.
    use_q4_codebooks: bool = false,
    use_q4_target_experts: bool = false,
    seed: u64 = 0x9200_0001,
    tmp_dir: ?[]const u8 = null,
};

pub const SynthDmtpBundle = struct {
    target: SynthQwen4Bundle,
    mtp_amf_bytes: []u8,
    mtp_config_json: []u8,
    dmtp_amf_bytes: []u8,
    dmtp_config_json: []u8,
    mtp_amf_path: ?[:0]u8,
    mtp_config_path: ?[:0]u8,
    dmtp_amf_path: ?[:0]u8,
    dmtp_config_path: ?[:0]u8,
    target_layer_ids: [4]u16,

    pub fn deinit(self: *SynthDmtpBundle, allocator: std.mem.Allocator) void {
        self.target.deinit(allocator);
        allocator.free(self.mtp_amf_bytes);
        allocator.free(self.mtp_config_json);
        allocator.free(self.dmtp_amf_bytes);
        allocator.free(self.dmtp_config_json);
        if (self.mtp_amf_path) |p| allocator.free(p);
        if (self.mtp_config_path) |p| allocator.free(p);
        if (self.dmtp_amf_path) |p| allocator.free(p);
        if (self.dmtp_config_path) |p| allocator.free(p);
    }
};

fn fillDeterministicOffsetBf16(
    allocator: std.mem.Allocator,
    seed: u64,
    count: usize,
    center: f32,
    amp: f32,
) ![]u8 {
    const out = try allocator.alloc(u8, count * 2);
    var s = seed ^ 0x9e3779b97f4a7c15;
    for (0..count) |i| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f32, @floatFromInt((s >> 33) & 0x7FFF)) / 32767.0;
        const val = center + (u * 2.0 - 1.0) * amp;
        const bits: u16 = @truncate(@as(u32, @bitCast(val)) >> 16);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
    }
    return out;
}

fn fillDeterministicConvBaseKernelBf16(
    allocator: std.mem.Allocator,
    seed: u64,
    conv_k: u32,
    h: u32,
) ![]u8 {
    const count: usize = 2 * @as(usize, conv_k) * @as(usize, h);
    const out = try allocator.alloc(u8, count * 2);
    var s = seed ^ 0x517C_C1B7_2722_0A95;
    var idx: usize = 0;
    for (0..2) |_| {
        for (0..conv_k) |tap| {
            const center: f32 = if (tap == 0) 1.0 else 0.0;
            const amp: f32 = if (tap == 0) 0.02 else 0.05;
            for (0..h) |_| {
                s = s *% 6364136223846793005 +% 1442695040888963407;
                const u = @as(f32, @floatFromInt((s >> 33) & 0x7FFF)) / 32767.0;
                const val = center + (u * 2.0 - 1.0) * amp;
                const bits: u16 = @truncate(@as(u32, @bitCast(val)) >> 16);
                std.mem.writeInt(u16, out[idx * 2 ..][0..2], bits, .little);
                idx += 1;
            }
        }
    }
    return out;
}

pub fn buildSynthDmtpBundle(
    allocator: std.mem.Allocator,
    spec: SynthDmtpSpec,
) !SynthDmtpBundle {
    const h: u32 = spec.hidden_size;
    const vocab: u32 = spec.vocab_size;
    const hc: u32 = 4;
    const hc_h: u32 = hc * h;
    const hc_lr: u32 = spec.hc_lowrank;
    const taps: u32 = 4;
    const target_layer_ids = [4]u16{ 0, 1, 2, 3 };

    if (spec.dmtp_num_layers == 0 or spec.dmtp_block_size < 4) return error.InvalidConfig;
    if (spec.dmtp_conv_kernel_size == 0 or spec.dmtp_conv_group_size == 0 or (h % spec.dmtp_conv_group_size) != 0) {
        return error.InvalidConfig;
    }
    if (spec.dmtp_mask_token_id + spec.dmtp_block_size > vocab) return error.InvalidConfig;
    if (spec.use_q4_dmtp) {
        const dmtp_q_dim: u32 = spec.dmtp_num_attention_heads * spec.dmtp_head_dim;
        if ((h % 64) != 0 or (hc_h % 64) != 0 or (hc_lr % 64) != 0 or
            (dmtp_q_dim % 64) != 0 or (spec.dmtp_intermediate_size % 64) != 0 or
            (spec.dmtp_t1_residual_rank % 64) != 0)
        {
            return error.InvalidConfig;
        }
        if (spec.use_q4_codebooks and (spec.dmtp_selector_rank % 64) != 0) {
            return error.InvalidConfig;
        }
    }

    // 1. Target `qwen4_exp` 4L HC model (`L0..L2` GDN + `L3` QSA).
    var target = try buildSynthQwen4Bundle(allocator, .{
        .hidden_size = h,
        .vocab_size = vocab,
        .num_attention_heads = spec.num_attention_heads,
        .num_key_value_heads = spec.num_key_value_heads,
        .head_dim = spec.head_dim,
        .gdn_kh = spec.gdn_kh,
        .gdn_vh = spec.gdn_vh,
        .gdn_kd = spec.gdn_kd,
        .gdn_vd = spec.gdn_vd,
        .moe_inter = spec.moe_inter,
        .shared_inter = spec.shared_inter,
        .num_experts = spec.num_experts,
        .top_k = spec.top_k,
        .use_q4_experts = spec.use_q4_target_experts,
        .use_qwen4_hc = true,
        .hc_lowrank = hc_lr,
        .tmp_dir = spec.tmp_dir,
    });
    errdefer target.deinit(allocator);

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
            data_bytes_ov: u64,
            params_off: u64,
            params_len: u64,
        ) !void {
            std.debug.assert(nm.len <= 47);
            try names.ensureUnusedCapacity(alloc, 1);
            try list.ensureUnusedCapacity(alloc, 1);
            const dup = try alloc.dupe(u8, nm);
            names.appendAssumeCapacity(dup);
            list.appendAssumeCapacity(.{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layout = .row_major,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
                .data_bytes_override = data_bytes_ov,
                .params_offset = params_off,
                .params_bytes = params_len,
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
            n: u32,
            k: u32,
            use_q4: bool,
            amp: f32,
            seed_val: u64,
        ) !void {
            if (use_q4) {
                const q = try fillDeterministicQ4(alloc, seed_val, n, k, amp);
                errdefer alloc.free(q.bytes);
                try addBlob(alloc, list, names, nm, kind, .q4_affine, layer, expert_id, .{ n, k, 0, 0 }, 2, q.bytes, q.data_bytes, q.params_offset, q.params_bytes);
            } else {
                const b = try fillDeterministicBf16(alloc, seed_val, @as(usize, n) * k, amp);
                errdefer alloc.free(b);
                try addBlob(alloc, list, names, nm, kind, .bf16, layer, expert_id, .{ n, k, 0, 0 }, 2, b, 0, 0, 0);
            }
        }
    }.call;

    // 2. Stage 1 `qwen4_exp_mtp` (1L native MTP, shared `embed_tokens` + `lm_head`).
    const mtp_rope_dim: u32 = @max(@as(u32, 2), (spec.head_dim / 4) & ~@as(u32, 1));
    const idx_nh: u32 = 2;
    const idx_kvh: u32 = 1;
    const idx_hd: u32 = 32;
    const mtp_config_json = try std.fmt.allocPrint(
        allocator,
        \\{{"draft_kind":"qwen4_exp_mtp","mtp_arch":"qwen4_exp","model_type":"qwen4_exp_mtp","vocab_size":{d},"draft_vocab_size":{d},"hidden_size":{d},"target_hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"v_head_dim":{d},"partial_rotary_factor":0.25,"rope_dim":{d},"hc_count":4,"hc_lowrank":{d},"output_gate_type":"sigmoid","indexer_n_heads":{d},"indexer_kv_heads":{d},"indexer_head_dim":{d},"num_experts":{d},"num_experts_per_tok":{d},"moe_intermediate_size":{d},"shared_expert_intermediate_size":{d},"intermediate_size":{d},"rms_norm_eps":1e-6,"rope_theta":10000000.0,"share_embed_tokens":true,"share_lm_head":true}}
    ,
        .{
            vocab,
            vocab,
            h,
            h,
            spec.num_attention_heads,
            spec.num_key_value_heads,
            spec.head_dim,
            spec.head_dim,
            mtp_rope_dim,
            hc_lr,
            idx_nh,
            idx_kvh,
            idx_hd,
            spec.num_experts,
            spec.top_k,
            spec.moe_inter,
            spec.shared_inter,
            spec.moe_inter,
        },
    );
    errdefer allocator.free(mtp_config_json);

    var mtp_blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
    var mtp_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (mtp_blobs.items) |b| allocator.free(b.bytes);
        mtp_blobs.deinit(allocator);
        for (mtp_names.items) |n| allocator.free(n);
        mtp_names.deinit(allocator);
    }

    var mtp_seed: u64 = spec.seed +% 0x1000;
    const mtp_q_dim: u32 = spec.num_attention_heads * spec.head_dim;
    const mtp_kv_dim: u32 = spec.num_key_value_heads * spec.head_dim;
    const inv_h: f32 = 0.4 / @sqrt(@as(f32, @floatFromInt(h)));
    const inv_hc_h: f32 = 0.4 / @sqrt(@as(f32, @floatFromInt(hc_h)));
    const inv_lr: f32 = 0.4 / @sqrt(@as(f32, @floatFromInt(hc_lr)));

    try addBlob(allocator, &mtp_blobs, &mtp_names, "pre_fc_norm_embedding.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, mtp_seed, h, 0.12), 0, 0, 0);
    mtp_seed += 1;
    try addBlob(allocator, &mtp_blobs, &mtp_names, "pre_fc_norm_hidden.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, mtp_seed, hc_h, 0.12), 0, 0, 0);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "fc_embedding.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, h, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "fc_hidden.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, h, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addBlob(allocator, &mtp_blobs, &mtp_names, "hc_mixer.hc_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, mtp_seed, hc_h, 0.10), 0, 0, 0);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "hc_mixer.in_mix_dn.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, hc_lr, hc_h, false, inv_hc_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "hc_mixer.in_mix_up.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, hc_h, hc_lr, false, inv_lr, mtp_seed);
    mtp_seed += 1;

    var nbuf: [96]u8 = undefined;
    inline for (.{ "attn_hc", "mlp_hc" }) |tag| {
        try addBlob(allocator, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.{s}.hc_norm.weight", .{tag}), .norm, .bf16, 0, amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, mtp_seed, hc_h, 0.10), 0, 0, 0);
        mtp_seed += 1;
        try addLinear(allocator, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.{s}.in_mix_dn.weight", .{tag}), .dense, 0, amf.NO_EXPERT, hc_lr, hc_h, false, inv_hc_h, mtp_seed);
        mtp_seed += 1;
        try addLinear(allocator, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.{s}.in_mix_up.weight", .{tag}), .dense, 0, amf.NO_EXPERT, hc_h, hc_lr, false, inv_lr, mtp_seed);
        mtp_seed += 1;
        try addLinear(allocator, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.{s}.blk_inj.weight", .{tag}), .dense, 0, amf.NO_EXPERT, hc, hc_h, false, inv_hc_h, mtp_seed);
        mtp_seed += 1;
    }
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.attn.idx.qk_proj.weight", .dense, 0, amf.NO_EXPERT, (idx_nh + idx_kvh) * idx_hd, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addBlob(allocator, &mtp_blobs, &mtp_names, "layers.0.attn.idx.q_norm.weight", .norm, .bf16, 0, amf.NO_EXPERT, .{ idx_hd, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, mtp_seed, idx_hd, 0.10), 0, 0, 0);
    mtp_seed += 1;
    try addBlob(allocator, &mtp_blobs, &mtp_names, "layers.0.attn.idx.k_norm.weight", .norm, .bf16, 0, amf.NO_EXPERT, .{ idx_hd, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, mtp_seed, idx_hd, 0.10), 0, 0, 0);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.self_attn.q_proj.weight", .dense, 0, amf.NO_EXPERT, mtp_q_dim, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.self_attn.q_gate_proj.weight", .dense, 0, amf.NO_EXPERT, mtp_q_dim, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.self_attn.k_proj.weight", .dense, 0, amf.NO_EXPERT, mtp_kv_dim, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.self_attn.v_proj.weight", .dense, 0, amf.NO_EXPERT, mtp_kv_dim, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.self_attn.o_proj.weight", .dense, 0, amf.NO_EXPERT, h, mtp_q_dim, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addBlob(allocator, &mtp_blobs, &mtp_names, "layers.0.self_attn.q_norm.weight", .norm, .bf16, 0, amf.NO_EXPERT, .{ spec.head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, mtp_seed, spec.head_dim, 0.10), 0, 0, 0);
    mtp_seed += 1;
    try addBlob(allocator, &mtp_blobs, &mtp_names, "layers.0.self_attn.k_norm.weight", .norm, .bf16, 0, amf.NO_EXPERT, .{ spec.head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, mtp_seed, spec.head_dim, 0.10), 0, 0, 0);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.mlp.gate.weight", .router, 0, amf.NO_EXPERT, spec.num_experts, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    for (0..spec.num_experts) |e_idx| {
        try addLinear(allocator, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.mlp.experts.{d}.gate_proj.weight", .{e_idx}), .hot_expert, 0, @intCast(e_idx), spec.moe_inter, h, false, inv_h, mtp_seed);
        mtp_seed += 1;
        try addLinear(allocator, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.mlp.experts.{d}.up_proj.weight", .{e_idx}), .hot_expert, 0, @intCast(e_idx), spec.moe_inter, h, false, inv_h, mtp_seed);
        mtp_seed += 1;
        try addLinear(allocator, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.mlp.experts.{d}.down_proj.weight", .{e_idx}), .hot_expert, 0, @intCast(e_idx), h, spec.moe_inter, false, inv_h, mtp_seed);
        mtp_seed += 1;
    }
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.mlp.shared_expert.gate_proj.weight", .shared_expert, 0, amf.NO_EXPERT, spec.shared_inter, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.mlp.shared_expert.up_proj.weight", .shared_expert, 0, amf.NO_EXPERT, spec.shared_inter, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.mlp.shared_expert.down_proj.weight", .shared_expert, 0, amf.NO_EXPERT, h, spec.shared_inter, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addLinear(allocator, &mtp_blobs, &mtp_names, "layers.0.mlp.shared_expert_gate.weight", .shared_expert, 0, amf.NO_EXPERT, 1, h, false, inv_h, mtp_seed);
    mtp_seed += 1;
    try addBlob(allocator, &mtp_blobs, &mtp_names, amf.META_CONFIG_JSON, .metadata, .u32, amf.NO_LAYER, amf.NO_EXPERT, .{ @intCast(mtp_config_json.len), 0, 0, 0 }, 1, try allocator.dupe(u8, mtp_config_json), 0, 0, 0);

    const mtp_amf_bytes = try buildTestAmf(allocator, "test-qwen4-exp-mtp", mtp_blobs.items);
    errdefer allocator.free(mtp_amf_bytes);

    // 3. Stage 2 `DFlash2-HC` (`dmtp.amf` + `dmtp_config.json`, `#927 §4` schema & tensor names).
    const dmtp_rope_dim: u32 = @max(@as(u32, 2), (spec.dmtp_head_dim / 4) & ~@as(u32, 1));
    const half_rope: u32 = dmtp_rope_dim / 2;
    const ms0: u32 = (half_rope + 2) / 3;
    const ms1: u32 = (half_rope + 1) / 3;
    const ms2: u32 = half_rope - ms0 - ms1;

    var layer_types_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer layer_types_buf.deinit(allocator);
    try layer_types_buf.append(allocator, '[');
    for (0..spec.dmtp_num_layers) |l| {
        if (l > 0) try layer_types_buf.append(allocator, ',');
        if (l + 1 < spec.dmtp_num_layers) {
            try layer_types_buf.appendSlice(allocator, "\"sliding_attention\"");
        } else {
            try layer_types_buf.appendSlice(allocator, "\"full_attention\"");
        }
    }
    try layer_types_buf.append(allocator, ']');

    const dflash_prop_count: u32 = spec.dmtp_block_size - 2;
    var scored_slots_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer scored_slots_buf.deinit(allocator);
    try scored_slots_buf.append(allocator, '[');
    for (0..dflash_prop_count) |si| {
        if (si > 0) try scored_slots_buf.append(allocator, ',');
        var sb: [16]u8 = undefined;
        try scored_slots_buf.appendSlice(allocator, try std.fmt.bufPrint(&sb, "{d}", .{si + 1}));
    }
    try scored_slots_buf.append(allocator, ']');

    const dmtp_config_json = try std.fmt.allocPrint(
        allocator,
        \\{{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","draft_kind":"dflash2","dflare_format":"dflash2","dflash_version":2,"hidden_size":{d},"intermediate_size":{d},"num_hidden_layers":{d},"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"v_head_dim":{d},"vocab_size":{d},"block_size":{d},"mask_token_id":{d},"mask_mode":"consecutive","target_layer_ids":[0,1,2,3],"target_hidden_source":"post_next_hc_mix","layer_types":{s},"sliding_window":{d},"swa_window_size":{d},"is_causal":false,"attention_causal":false,"rope_theta":10000000.0,"partial_rotary_factor":0.25,"rope_dim":{d},"mrope_section":[{d},{d},{d}],"mrope_interleaved":true,"rms_norm_eps":1e-6,"use_gemma_norm":true,"rmsnorm_unit_offset":true,"use_hc":true,"hc_count":4,"hc_lowrank":{d},"hc_per_branch_norm":true,"use_final_hc_mixer":true,"has_final_layernorm":false,"use_attn_output_gate":true,"clip_mlp_output":{d:.1},"conv_kernel_size":{d},"conv_group_size":{d},"conv_layout":"attn_conv","conv_base_kernel_identity_folded":true,"selector_rank":{d},"selector_top_k":{d},"output_multiplier":1.0,"has_embed_tokens":false,"mtp":true,"mtp_prefix":true,"mtp_t1_residual":true,"mtp_t1_residual_type":"frozen_t1_lowrank_rmsnorm","mtp_t1_residual_rank":{d},"mtp_t1_residual_eps":1e-6,"mtp_t1_residual_norm_zero_centered_gamma":false,"mtp_t1_input_slot":1,"scored_query_slots":{s},"mtp_proposal_token_count":1,"dflash_proposal_token_count":{d},"total_proposal_token_count":{d}}}
    ,
        .{
            h,
            spec.dmtp_intermediate_size,
            spec.dmtp_num_layers,
            spec.dmtp_num_attention_heads,
            spec.dmtp_num_key_value_heads,
            spec.dmtp_head_dim,
            spec.dmtp_head_dim,
            vocab,
            spec.dmtp_block_size,
            spec.dmtp_mask_token_id,
            layer_types_buf.items,
            spec.dmtp_sliding_window,
            spec.dmtp_sliding_window -| 1,
            dmtp_rope_dim,
            ms0,
            ms1,
            ms2,
            hc_lr,
            spec.dmtp_clip_mlp_output,
            spec.dmtp_conv_kernel_size,
            spec.dmtp_conv_group_size,
            spec.dmtp_selector_rank,
            spec.dmtp_selector_top_k,
            spec.dmtp_t1_residual_rank,
            scored_slots_buf.items,
            dflash_prop_count,
            spec.dmtp_block_size,
        },
    );
    errdefer allocator.free(dmtp_config_json);

    var dmtp_blobs: std.ArrayListUnmanaged(TestTensorBlob) = .empty;
    var dmtp_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (dmtp_blobs.items) |b| allocator.free(b.bytes);
        dmtp_blobs.deinit(allocator);
        for (dmtp_names.items) |n| allocator.free(n);
        dmtp_names.deinit(allocator);
    }

    var dmtp_seed: u64 = spec.seed +% 0x5000;
    const use_q4 = spec.use_q4_dmtp;
    const use_q4_cb = spec.use_q4_dmtp and spec.use_q4_codebooks;
    const dmtp_q_dim: u32 = spec.dmtp_num_attention_heads * spec.dmtp_head_dim;
    const dmtp_kv_dim: u32 = spec.dmtp_num_key_value_heads * spec.dmtp_head_dim;
    const dmtp_inter: u32 = spec.dmtp_intermediate_size;
    const conv_k: u32 = spec.dmtp_conv_kernel_size;
    const conv_groups: u32 = h / spec.dmtp_conv_group_size;
    const conv_proj_rows: u32 = 2 * conv_k * conv_groups;

    // Context projector (`fc.weight` + GemmaRMSNorm `hidden_norm.weight`).
    try addLinear(allocator, &dmtp_blobs, &dmtp_names, "fc.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, h, taps * h, use_q4, 0.08, dmtp_seed);
    dmtp_seed += 1;
    try addBlob(allocator, &dmtp_blobs, &dmtp_names, "hidden_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, dmtp_seed, h, 0.10), 0, 0, 0);
    dmtp_seed += 1;

    // Terminal `hc_mixer`.
    try addBlob(allocator, &dmtp_blobs, &dmtp_names, "hc_mixer.hc_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, dmtp_seed, hc_h, 0.10), 0, 0, 0);
    dmtp_seed += 1;
    try addLinear(allocator, &dmtp_blobs, &dmtp_names, "hc_mixer.in_mix_dn.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, hc_lr, hc_h, use_q4, 0.08, dmtp_seed);
    dmtp_seed += 1;
    try addLinear(allocator, &dmtp_blobs, &dmtp_names, "hc_mixer.in_mix_up.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, hc_h, hc_lr, use_q4, 0.08, dmtp_seed);
    dmtp_seed += 1;

    // `mtp_prefix_conditioner` (standard RMSNorm `w` ~ 1.0, linear `down_proj` + `proj`, NO SiLU).
    try addBlob(allocator, &dmtp_blobs, &dmtp_names, "mtp_prefix_conditioner.norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillDeterministicOffsetBf16(allocator, dmtp_seed, h, 1.0, 0.08), 0, 0, 0);
    dmtp_seed += 1;
    try addLinear(allocator, &dmtp_blobs, &dmtp_names, "mtp_prefix_conditioner.down_proj.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, spec.dmtp_t1_residual_rank, h, use_q4, 0.08, dmtp_seed);
    dmtp_seed += 1;
    try addLinear(allocator, &dmtp_blobs, &dmtp_names, "mtp_prefix_conditioner.proj.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, h, spec.dmtp_t1_residual_rank, use_q4, 0.08, dmtp_seed);
    dmtp_seed += 1;

    // `candidate_selector` (`hidden_projection.weight`, `predecessor_codebook`, `successor_codebook`).
    try addLinear(allocator, &dmtp_blobs, &dmtp_names, "candidate_selector.hidden_projection.weight", .dense, amf.NO_LAYER, amf.NO_EXPERT, spec.dmtp_selector_rank, h, use_q4, 0.08, dmtp_seed);
    dmtp_seed += 1;
    try addLinear(allocator, &dmtp_blobs, &dmtp_names, "candidate_selector.predecessor_codebook", .dense, amf.NO_LAYER, amf.NO_EXPERT, vocab, spec.dmtp_selector_rank, use_q4_cb, 0.08, dmtp_seed);
    dmtp_seed += 1;
    try addLinear(allocator, &dmtp_blobs, &dmtp_names, "candidate_selector.successor_codebook", .dense, amf.NO_LAYER, amf.NO_EXPERT, vocab, spec.dmtp_selector_rank, use_q4_cb, 0.08, dmtp_seed);
    dmtp_seed += 1;

    // Per-layer `DFlash2-HC` backbone (`22` tensors/layer, exact `#927 §4` names).
    for (0..spec.dmtp_num_layers) |l| {
        const lu16: u16 = @intCast(l);
        inline for (.{ "attn_hc", "mlp_hc" }) |tag| {
            try addBlob(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.hc_norm.weight", .{ l, tag }), .norm, .bf16, lu16, amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, dmtp_seed, hc_h, 0.10), 0, 0, 0);
            dmtp_seed += 1;
            try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_dn.weight", .{ l, tag }), .dense, lu16, amf.NO_EXPERT, hc_lr, hc_h, use_q4, 0.08, dmtp_seed);
            dmtp_seed += 1;
            try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_up.weight", .{ l, tag }), .dense, lu16, amf.NO_EXPERT, hc_h, hc_lr, use_q4, 0.08, dmtp_seed);
            dmtp_seed += 1;
            // Match `in_mix_dn` dtype so fused `Qwen4HcStage1` (`canFuseQwen4Hc`) triggers!
            try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.blk_inj.weight", .{ l, tag }), .dense, lu16, amf.NO_EXPERT, hc, hc_h, use_q4, 0.08, dmtp_seed);
            dmtp_seed += 1;
        }
        try addBlob(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn_conv.base_kernel", .{l}), .dense, .bf16, lu16, amf.NO_EXPERT, .{ 2, conv_k, h, 0 }, 3, try fillDeterministicConvBaseKernelBf16(allocator, dmtp_seed, conv_k, h), 0, 0, 0);
        dmtp_seed += 1;
        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn_conv.kernel_projection.weight", .{l}), .dense, lu16, amf.NO_EXPERT, conv_proj_rows, h, use_q4, 0.06, dmtp_seed);
        dmtp_seed += 1;
        try addBlob(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.base_kernel", .{l}), .dense, .bf16, lu16, amf.NO_EXPERT, .{ 2, conv_k, h, 0 }, 3, try fillDeterministicConvBaseKernelBf16(allocator, dmtp_seed, conv_k, h), 0, 0, 0);
        dmtp_seed += 1;
        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}), .dense, lu16, amf.NO_EXPERT, conv_proj_rows, h, use_q4, 0.06, dmtp_seed);
        dmtp_seed += 1;

        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj.weight", .{l}), .dense, lu16, amf.NO_EXPERT, dmtp_q_dim, h, use_q4, 0.08, dmtp_seed);
        dmtp_seed += 1;
        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj.weight", .{l}), .dense, lu16, amf.NO_EXPERT, dmtp_kv_dim, h, use_q4, 0.08, dmtp_seed);
        dmtp_seed += 1;
        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj.weight", .{l}), .dense, lu16, amf.NO_EXPERT, dmtp_kv_dim, h, use_q4, 0.08, dmtp_seed);
        dmtp_seed += 1;
        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj.weight", .{l}), .dense, lu16, amf.NO_EXPERT, h, dmtp_q_dim, use_q4, 0.08, dmtp_seed);
        dmtp_seed += 1;
        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.output_gate_proj.weight", .{l}), .dense, lu16, amf.NO_EXPERT, dmtp_q_dim, h, use_q4, 0.08, dmtp_seed);
        dmtp_seed += 1;
        try addBlob(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), .norm, .bf16, lu16, amf.NO_EXPERT, .{ spec.dmtp_head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, dmtp_seed, spec.dmtp_head_dim, 0.10), 0, 0, 0);
        dmtp_seed += 1;
        try addBlob(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), .norm, .bf16, lu16, amf.NO_EXPERT, .{ spec.dmtp_head_dim, 0, 0, 0 }, 1, try fillDeterministicBf16(allocator, dmtp_seed, spec.dmtp_head_dim, 0.10), 0, 0, 0);
        dmtp_seed += 1;

        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj.weight", .{l}), .dense, lu16, amf.NO_EXPERT, dmtp_inter, h, use_q4, 0.08, dmtp_seed);
        dmtp_seed += 1;
        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj.weight", .{l}), .dense, lu16, amf.NO_EXPERT, dmtp_inter, h, use_q4, 0.08, dmtp_seed);
        dmtp_seed += 1;
        try addLinear(allocator, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj.weight", .{l}), .dense, lu16, amf.NO_EXPERT, h, dmtp_inter, use_q4, 0.08, dmtp_seed);
        dmtp_seed += 1;
    }

    try addBlob(allocator, &dmtp_blobs, &dmtp_names, amf.META_CONFIG_JSON, .metadata, .u32, amf.NO_LAYER, amf.NO_EXPERT, .{ @intCast(dmtp_config_json.len), 0, 0, 0 }, 1, try allocator.dupe(u8, dmtp_config_json), 0, 0, 0);

    const dmtp_amf_bytes = try buildTestAmf(allocator, "test-qwen4-exp-dmtp", dmtp_blobs.items);
    errdefer allocator.free(dmtp_amf_bytes);

    var mtp_amf_path: ?[:0]u8 = null;
    errdefer if (mtp_amf_path) |p| allocator.free(p);
    var mtp_config_path: ?[:0]u8 = null;
    errdefer if (mtp_config_path) |p| allocator.free(p);
    var dmtp_amf_path: ?[:0]u8 = null;
    errdefer if (dmtp_amf_path) |p| allocator.free(p);
    var dmtp_config_path: ?[:0]u8 = null;
    errdefer if (dmtp_config_path) |p| allocator.free(p);

    if (spec.tmp_dir) |td| {
        const mp = try std.fmt.allocPrintSentinel(allocator, "{s}/mtp.amf", .{td}, 0);
        mtp_amf_path = mp;
        try writeBytesFile(mp, mtp_amf_bytes);

        const mc = try std.fmt.allocPrintSentinel(allocator, "{s}/mtp_config.json", .{td}, 0);
        mtp_config_path = mc;
        try writeBytesFile(mc, mtp_config_json);

        const dp = try std.fmt.allocPrintSentinel(allocator, "{s}/dmtp.amf", .{td}, 0);
        dmtp_amf_path = dp;
        try writeBytesFile(dp, dmtp_amf_bytes);

        const dc = try std.fmt.allocPrintSentinel(allocator, "{s}/dmtp_config.json", .{td}, 0);
        dmtp_config_path = dc;
        try writeBytesFile(dc, dmtp_config_json);
    }

    return .{
        .target = target,
        .mtp_amf_bytes = mtp_amf_bytes,
        .mtp_config_json = mtp_config_json,
        .dmtp_amf_bytes = dmtp_amf_bytes,
        .dmtp_config_json = dmtp_config_json,
        .mtp_amf_path = mtp_amf_path,
        .mtp_config_path = mtp_config_path,
        .dmtp_amf_path = dmtp_amf_path,
        .dmtp_config_path = dmtp_config_path,
        .target_layer_ids = target_layer_ids,
    };
}
