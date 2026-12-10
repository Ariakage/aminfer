//! M9.25 Stage 2A serial disk-prefix target-state codec.
//!
//! `DiskPrefixCache` stores the fp16 KV delta in its v2 `kv_bytes` section and
//! this module's CRC-protected envelope in `state_bytes`. Artifacts are chained
//! at exact 512-token boundaries; restoring a boundary requires the preceding
//! boundary to be live so every delta is applied in order.

const std = @import("std");
const amf = @import("../../format/amf.zig");
const metal = @import("../../bridge/metal.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const ink_gpu = @import("../../gpu/inkling2_hy4.zig");
const quant = @import("../../quant/spec.zig");
const prefix_cache = @import("../../mem/prefix_cache.zig");
const envelope = @import("../../mem/serial_disk_envelope.zig");
const runtime_disk = @import("../../runtime/serial_disk_cache.zig");
const m82_rt = @import("../m82_runtime.zig");
const model_types = @import("model_types.zig");

const GraphModel = model_types.GraphModel;

pub const BOUNDARY_TOKENS: u32 = 512;
pub const TARGET_MAGIC: [8]u8 = .{ 'A', 'M', 'S', 'D', 'T', 'G', 'T', '0' };
pub const TARGET_VERSION: u32 = 1;
pub const TARGET_HEADER_BYTES: usize = 168;
pub const TARGET_SECTION_ALIGN: usize = 64;
pub const TARGET_FLAG_CUSTOM_MROPE: u32 = 1 << 0;

pub const TargetKind = enum(u32) {
    graph = 1,
    m82_inkling2 = 2,
};

pub const Error = error{
    InvalidBoundary,
    UnsupportedState,
    SchemaMismatch,
    GeometryMismatch,
    InvalidState,
    OutOfMemory,
} || envelope.EnvelopeError || metal.Error || hybrid.ArenaError || model_types.GraphStepError;

pub const Expected = envelope.Expected;
pub const EncodedSizes = runtime_disk.EncodedSizes;
pub const Codec = runtime_disk.TargetCodec;

pub const TargetLayout = struct {
    kind: TargetKind,
    num_kv_layers: u32,
    kv_bytes_per_layer: u32,
    kv_bytes: usize,
    state_bytes: usize,
    envelope_bytes: usize,
    geometry_hash: u64,
};

pub const DecodedGraphBoundary = struct {
    header: TargetHeader,
    sections: TargetSections,
    layout: TargetLayout,
    expected: Expected,
};

pub const TargetHeader = extern struct {
    magic: [8]u8,
    version: u32,
    header_bytes: u32,
    total_bytes: u32,
    kind: u32,
    flags: u32,
    boundary_seq_len: u32,
    chunk_tokens: u32,
    mrope_next_pos: u32,
    num_kv_layers: u32,
    kv_record_bytes: u32,
    kv_bytes: u32,
    reserved0: u32 = 0,
    geometry_hash: u64,
    media_digest: u64,
    adapter_identity: u64,
    token_hash: u64,
    gdn_state_bytes: u32,
    gdn_conv_bytes: u32,
    kda_state_bytes: u32,
    kda_conv_bytes: u32,
    qsa_raw_bytes: u32,
    qsa_index_bytes: u32,
    qsa_wp_index_bytes: u32,
    ple_state_bytes: u32,
    m82_sconv_h_bytes: u32,
    m82_sconv_kv_bytes: u32,
    dflare_bytes: u32,
    dflare_ctx_hist_len: u32,
    dflare_ctx_hist_epoch: u64,
    payload_bytes: u32,
    payload_crc32: u32,
    kv_crc32: u32,
    header_crc32: u32,
    reserved: [8]u8 = @splat(0),

    pub fn computeCrc32(self: *const TargetHeader) u32 {
        var copy = self.*;
        copy.header_crc32 = 0;
        return amf.crc32(std.mem.asBytes(&copy));
    }
};

comptime {
    if (@sizeOf(TargetHeader) != TARGET_HEADER_BYTES) {
        @compileError("M9.25 TargetHeader must be 168 bytes");
    }
    var sum: usize = 0;
    for (@typeInfo(TargetHeader).@"struct".field_types) |T| {
        sum += @sizeOf(T);
    }
    if (sum != @sizeOf(TargetHeader)) {
        @compileError("M9.25 TargetHeader must have zero implicit padding");
    }
}

const TargetSections = struct {
    gdn_state: []const u8,
    gdn_conv: []const u8,
    kda_state: []const u8,
    kda_conv: []const u8,
    qsa_raw: []const u8,
    qsa_index: []const u8,
    qsa_wp_index: []const u8,
    ple_state: []const u8,
    m82_sconv_h: []const u8,
    m82_sconv_kv: []const u8,
    dflare: []const u8,
};

const SectionLengths = struct {
    gdn_state: usize,
    gdn_conv: usize,
    kda_state: usize,
    kda_conv: usize,
    qsa_raw: usize,
    qsa_index: usize,
    qsa_wp_index: usize,
    ple_state: usize,
    m82_sconv_h: usize,
    m82_sconv_kv: usize,
    dflare: usize,
};

fn alignUp(value: usize) Error!usize {
    const sum = std.math.add(usize, value, TARGET_SECTION_ALIGN - 1) catch return error.Overflow;
    return sum - (sum % TARGET_SECTION_ALIGN);
}

pub fn validateTargetFamily(family: m82_rt.M82Family) Error!void {
    switch (family) {
        .none, .inkling2, .inkling2_loop => {},
        .hy4, .hy4_flash => return error.UnsupportedState,
    }
}

fn mul(usize_value: usize, factor: usize) Error!usize {
    return std.math.mul(usize, usize_value, factor) catch error.Overflow;
}

fn add(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch error.Overflow;
}

fn checkedRange(base_len: usize, offset: usize, len: usize) Error!void {
    const end = try add(offset, len);
    if (offset > base_len or end > base_len) return error.BufferTooSmall;
}

const FnvHash = struct {
    value: u64 = 0xcbf29ce484222325,

    fn update(self: *FnvHash, bytes: []const u8) void {
        for (bytes) |byte| {
            self.value ^= byte;
            self.value *%= 0x100000001b3;
        }
    }

    fn updateValue(self: *FnvHash, value: anytype) void {
        self.update(std.mem.asBytes(&value));
    }
};

fn hashTokens(tokens: []const u32) u64 {
    var hash: FnvHash = .{};
    hash.update(std.mem.sliceAsBytes(tokens));
    return hash.value;
}

fn validateTarget(model: *const GraphModel) Error!TargetKind {
    try validateTargetFamily(model.config.m82_family);
    if (model.config.isCausalEncDec()) return error.UnsupportedState;
    if (model.retired_kv_pool != null or model.num_retired_chunks != 0) return error.UnsupportedState;
    if (model.loop_cd.enabled) return error.UnsupportedState;
    if (model.enable_loop_early_exit and model.effective_max_loops > 1) return error.UnsupportedState;

    if (model.m82) |rt| {
        if (!model.config.m82_family.isInkling2() or !rt.family.isInkling2()) return error.UnsupportedState;
        if (rt.use_sme2_controllers or rt.loop_cd.enabled) return error.UnsupportedState;
        if (rt.sconv_h_ring == null or rt.sconv_kv_ring == null) return error.UnsupportedState;
        return .m82_inkling2;
    }

    if (model.config.m82_family != .none) return error.UnsupportedState;
    if (model.is_ds_v41_attn or model.mla_kv_arena != null or model.mla_swa_arena != null or
        model.csa2_summary_arena != null or model.g27_mla_kv_arena != null or
        model.g27_dsa_idx_kv_arena != null or model.has_ds_engram or model.ced_bridge != null)
    {
        return error.UnsupportedState;
    }
    if (model.config.axes.residual_kind.usesMhcStreams()) return error.UnsupportedState;
    if (model.config.axes.memory_lookup_kind == .engram) return error.UnsupportedState;
    for (model.layers) |layer| {
        switch (layer.attn) {
            .mla_csa2, .mla_dsa, .ds_v41_mla => return error.UnsupportedState,
            else => {},
        }
    }
    return .graph;
}

const KvSource = union(enum) {
    gqa: struct { tiles: []const metal.KvTile, tile_start: usize },
    ring: *const hybrid.HybridKvRing,
};

const KvRecord = struct {
    source: KvSource,
    num_kv_heads: u32,
    k_head_dim: u32,
    v_head_dim: u32,
    chunk_tokens: u32,
    ring_capacity: u32,
    window_size: u32,
    tile_count: usize,

    fn byteLen(self: KvRecord) Error!usize {
        const row = try add(try mul(self.k_head_dim, @sizeOf(f16)), try mul(self.v_head_dim, @sizeOf(f16)));
        return mul(BOUNDARY_TOKENS, try mul(self.num_kv_heads, row));
    }
};

fn kvRecordCount(model: *const GraphModel) Error!u32 {
    if (model.m82) |rt| {
        if (rt.ink_steps.len == 0 or rt.ink_steps.len > std.math.maxInt(u32)) return error.UnsupportedState;
        return @intCast(rt.ink_steps.len);
    }
    var count: u32 = 0;
    for (model.layers) |layer| {
        switch (layer.attn) {
            .gqa, .qsa, .swa => count +|= 1,
            else => {},
        }
    }
    return count;
}

fn kvRecordAt(model: *const GraphModel, index: u32) Error!KvRecord {
    if (model.m82) |rt| {
        if (index >= rt.ink_steps.len) return error.InvalidBoundary;
        const ring = &rt.ink_steps[index].kv_ring;
        if (ring.num_kv_heads == 0 or ring.head_dim == 0 or ring.v_head_dim == 0 or ring.chunk_tokens == 0 or ring.k_tiles.len == 0 or ring.k_tiles.len != ring.v_tiles.len) {
            return error.UnsupportedState;
        }
        return .{
            .source = .{ .ring = ring },
            .num_kv_heads = ring.num_kv_heads,
            .k_head_dim = ring.head_dim,
            .v_head_dim = ring.v_head_dim,
            .chunk_tokens = ring.chunk_tokens,
            .ring_capacity = ring.ring_capacity,
            .window_size = ring.window_size,
            .tile_count = ring.k_tiles.len,
        };
    }

    var current: u32 = 0;
    for (model.layers, 0..) |layer, layer_idx| {
        switch (layer.attn) {
            .gqa => |gqa| {
                if (current != index) {
                    current += 1;
                    continue;
                }
                if (model.chunk_tokens == 0 or gqa.kv_tiles_host.len == 0 or gqa.kv_tile_start > model.gqa_kv_tiles.len or
                    (model.gqa_kv_tiles.len - gqa.kv_tile_start) / 2 < gqa.kv_tiles_host.len)
                {
                    return error.UnsupportedState;
                }
                return .{
                    .source = .{ .gqa = .{ .tiles = model.gqa_kv_tiles, .tile_start = gqa.kv_tile_start } },
                    .num_kv_heads = model.config.num_key_value_heads,
                    .k_head_dim = gqa.k_head_dim,
                    .v_head_dim = gqa.v_head_dim,
                    .chunk_tokens = model.chunk_tokens,
                    .ring_capacity = 0,
                    .window_size = 0,
                    .tile_count = gqa.kv_tiles_host.len,
                };
            },
            .qsa => {
                if (current != index) {
                    current += 1;
                    continue;
                }
                const ring = &model.layers[layer_idx].attn.qsa.kv_ring;
                if (ring.chunk_tokens == 0 or ring.k_tiles.len == 0 or ring.k_tiles.len != ring.v_tiles.len) return error.UnsupportedState;
                return .{
                    .source = .{ .ring = ring },
                    .num_kv_heads = ring.num_kv_heads,
                    .k_head_dim = ring.head_dim,
                    .v_head_dim = ring.v_head_dim,
                    .chunk_tokens = ring.chunk_tokens,
                    .ring_capacity = ring.ring_capacity,
                    .window_size = ring.window_size,
                    .tile_count = ring.k_tiles.len,
                };
            },
            .swa => {
                if (current != index) {
                    current += 1;
                    continue;
                }
                const ring = &model.layers[layer_idx].attn.swa.kv_ring;
                if (ring.chunk_tokens == 0 or ring.k_tiles.len == 0 or ring.k_tiles.len != ring.v_tiles.len) return error.UnsupportedState;
                return .{
                    .source = .{ .ring = ring },
                    .num_kv_heads = ring.num_kv_heads,
                    .k_head_dim = ring.head_dim,
                    .v_head_dim = ring.v_head_dim,
                    .chunk_tokens = ring.chunk_tokens,
                    .ring_capacity = ring.ring_capacity,
                    .window_size = ring.window_size,
                    .tile_count = ring.k_tiles.len,
                };
            },
            else => {},
        }
    }
    return error.InvalidBoundary;
}

fn tilePairAt(record: KvRecord, pos: u32) Error!struct { k: metal.KvTile, v: metal.KvTile, slot: u32 } {
    const physical = if (record.ring_capacity > 0) pos % record.ring_capacity else pos;
    const tile_idx: usize = physical / record.chunk_tokens;
    const slot = physical % record.chunk_tokens;
    if (tile_idx >= record.tile_count) return error.BufferTooSmall;
    return switch (record.source) {
        .gqa => |gqa| .{
            .k = gqa.tiles[gqa.tile_start + tile_idx * 2],
            .v = gqa.tiles[gqa.tile_start + tile_idx * 2 + 1],
            .slot = slot,
        },
        .ring => |ring| .{
            .k = ring.k_tiles[tile_idx],
            .v = ring.v_tiles[tile_idx],
            .slot = slot,
        },
    };
}

fn gdnConvBytes(model: *const GraphModel, gdn: model_types.GdnLayerWeights) Error!usize {
    if (gdn.conv_k <= 1) return 0;
    const dim = try add(try mul(2, model.config.gdnQkDim()), model.config.gdnVDim());
    return mul(try mul(gdn.conv_k - 1, dim), @sizeOf(f16));
}

fn kdaConvBytes(model: *const GraphModel, kda: model_types.KdaLayerWeights) Error!usize {
    if (kda.conv_k <= 1) return 0;
    return mul(try mul(kda.conv_k - 1, try mul(3, model.config.kdaQkvDim())), @sizeOf(f16));
}

fn qsaIndexBytes(buf: hybrid.QsaIndexBuffer) Error!usize {
    return add(
        try mul(buf.selected_blocks.len, @sizeOf(u32)),
        try mul(buf.selected_counts.len, @sizeOf(u32)),
    );
}

fn sectionLengths(model: *const GraphModel) Error!SectionLengths {
    // Stage 2B (`src/spec/serial_disk.zig`) is the single owner of `dflare_ctx_hist`;
    // the target codec always keeps `lengths.dflare = 0` so non-spec checkpoints
    // never duplicate `dflare_ctx_hist` (~16-40 MiB/chunk on Qwen4).
    var lengths: SectionLengths = .{
        .gdn_state = 0,
        .gdn_conv = 0,
        .kda_state = 0,
        .kda_conv = 0,
        .qsa_raw = 0,
        .qsa_index = 0,
        .qsa_wp_index = 0,
        .ple_state = 0,
        .m82_sconv_h = 0,
        .m82_sconv_kv = 0,
        .dflare = 0,
    };
    if (model.m82) |rt| {
        lengths.m82_sconv_h = rt.sconv_h_ring.?.bytes().len;
        lengths.m82_sconv_kv = rt.sconv_kv_ring.?.bytes().len;
        return lengths;
    }

    if (model.gdn_arena) |ga| {
        lengths.gdn_state = try mul(ga.layer_state_elems, try mul(ga.spec.num_gdn_layers, @sizeOf(f32)));
    }
    if (model.kda_arena) |ka| {
        lengths.kda_state = try mul(ka.layer_state_elems, try mul(ka.spec.num_gdn_layers, @sizeOf(f32)));
    }
    for (model.layers) |layer| {
        switch (layer.attn) {
            .gdn => |gdn| {
                lengths.gdn_conv = try add(lengths.gdn_conv, try gdnConvBytes(model, gdn));
                if (gdn.conv_k > 1) {
                    const base = model.scratch_arena.bytes();
                    try checkedRange(base.len, @intCast(gdn.conv_state_off), try gdnConvBytes(model, gdn));
                }
            },
            .kda => |kda| {
                lengths.kda_conv = try add(lengths.kda_conv, try kdaConvBytes(model, kda));
                if (kda.conv_k > 1) {
                    const base = model.scratch_arena.bytes();
                    try checkedRange(base.len, @intCast(kda.conv_state_off), try kdaConvBytes(model, kda));
                }
            },
            .qsa => |qsa| {
                lengths.qsa_index = try add(lengths.qsa_index, try qsaIndexBytes(qsa.index_buf));
                if (qsa.wp_index_buf) |wb| {
                    lengths.qsa_wp_index = try add(lengths.qsa_wp_index, try qsaIndexBytes(wb));
                }
                if (qsa.real_idx_qk_proj != null) {
                    if (qsa.idx_head_dim == 0 or qsa.idx_compress_ratio == 0) return error.UnsupportedState;
                    const row_bytes = try mul(qsa.idx_head_dim, @sizeOf(f16));
                    const cache_bytes = try mul(model.max_seq_len, row_bytes);
                    try checkedRange(model.scratch_arena.bytes().len, @intCast(qsa.idx_raw_k_cache_off), cache_bytes);
                    lengths.qsa_raw = try add(lengths.qsa_raw, try mul(BOUNDARY_TOKENS, row_bytes));
                }
            },
            else => {},
        }
        if (layer.qwen4_ple) |ple| {
            const bytes = try mul(ple.state_len, try mul(4, try mul(model.config.hidden_size, @sizeOf(f16))));
            try checkedRange(model.scratch_arena.bytes().len, @intCast(ple.conv_state_off), bytes);
            lengths.ple_state = try add(lengths.ple_state, bytes);
        }
    }
    return lengths;
}

fn lengthArray(lengths: SectionLengths) [11]usize {
    return .{
        lengths.gdn_state,
        lengths.gdn_conv,
        lengths.kda_state,
        lengths.kda_conv,
        lengths.qsa_raw,
        lengths.qsa_index,
        lengths.qsa_wp_index,
        lengths.ple_state,
        lengths.m82_sconv_h,
        lengths.m82_sconv_kv,
        lengths.dflare,
    };
}

fn payloadBytes(lengths: SectionLengths) Error!usize {
    var total: usize = 0;
    for (lengthArray(lengths)) |len| total = try add(total, try alignUp(len));
    return total;
}

fn encodedTargetLen(lengths: SectionLengths) Error!usize {
    return add(TARGET_HEADER_BYTES, try payloadBytes(lengths));
}

fn hashRing(hash: *FnvHash, ring: *const hybrid.HybridKvRing) void {
    hash.updateValue(@backingInt(ring.mode));
    hash.updateValue(ring.num_kv_heads);
    hash.updateValue(ring.head_dim);
    hash.updateValue(ring.v_head_dim);
    hash.updateValue(ring.chunk_tokens);
    hash.updateValue(ring.window_size);
    hash.updateValue(ring.ring_capacity);
    hash.updateValue(ring.k_tiles.len);
}

fn geometryHash(model: *const GraphModel, kind: TargetKind, num_kv_layers: u32) Error!u64 {
    var hash: FnvHash = .{ .value = 0x6a09e667f3bcc909 };
    hash.updateValue(@backingInt(kind));
    hash.updateValue(model.amf_header_crc32);
    hash.updateValue(model.amf_dir_crc32);
    hash.updateValue(model.max_seq_len);
    hash.updateValue(model.chunk_tokens);
    hash.updateValue(model.effective_max_loops);
    hash.updateValue(model.config.vocab_size);
    hash.updateValue(model.config.hidden_size);
    hash.updateValue(model.config.num_hidden_layers);
    hash.updateValue(model.config.num_attention_heads);
    hash.updateValue(model.config.num_key_value_heads);
    hash.updateValue(model.config.head_dim);
    hash.updateValue(model.config.globalVHeadDim());
    hash.updateValue(model.config.intermediate_size);
    hash.updateValue(model.config.moe_intermediate_size);
    hash.updateValue(model.config.linear_num_key_heads);
    hash.updateValue(model.config.linear_num_value_heads);
    hash.updateValue(model.config.linear_key_head_dim);
    hash.updateValue(model.config.linear_value_head_dim);
    hash.updateValue(model.config.linear_conv_kernel_dim);
    hash.updateValue(model.config.kda_num_heads);
    hash.updateValue(model.config.kda_head_dim);
    hash.updateValue(model.config.kda_lora_rank);
    hash.updateValue(model.config.qsa_block_size);
    hash.updateValue(model.config.qsa_top_k_blocks);
    hash.updateValue(model.config.qsa_window_size);
    hash.updateValue(model.config.qsa_index_dim);
    hash.updateValue(model.config.qsa_idx_n_heads);
    hash.updateValue(model.config.qsa_idx_head_dim);
    hash.updateValue(model.config.qsa_idx_compress_ratio);
    hash.updateValue(model.config.swaKvHeads());
    hash.updateValue(model.config.swaKHeadDim());
    hash.updateValue(model.config.swaVHeadDim());
    hash.updateValue(model.config.sliding_window);
    hash.updateValue(model.config.yarn.factor);
    hash.updateValue(model.config.yarn.beta_fast);
    hash.updateValue(model.config.yarn.beta_slow);
    hash.updateValue(model.config.rope_theta);
    hash.updateValue(model.config.rms_norm_eps);
    hash.updateValue(model.config.rmsnorm_unit_offset);
    hash.updateValue(model.config.gdn_output_gate_sigmoid);
    hash.updateValue(model.config.mrope_section.section);
    hash.updateValue(model.config.mrope_interleaved);
    hash.updateValue(@backingInt(model.config.axes.backbone_kind));
    hash.updateValue(@backingInt(model.config.axes.residual_kind));
    hash.updateValue(@backingInt(model.config.axes.memory_lookup_kind));
    hash.updateValue(@backingInt(model.config.axes.loop_schedule.mode));
    hash.updateValue(model.config.axes.loop_schedule.start_layer);
    hash.updateValue(model.config.axes.loop_schedule.end_layer);
    hash.updateValue(model.config.axes.loop_schedule.max_loops);
    hash.updateValue(model.config.axes.loop_schedule.inject_x_init);
    hash.updateValue(num_kv_layers);

    if (model.gdn_arena) |ga| {
        hash.updateValue(ga.spec.num_gdn_layers);
        hash.updateValue(ga.spec.num_v_heads);
        hash.updateValue(ga.spec.head_k_dim);
        hash.updateValue(ga.spec.head_v_dim);
        hash.updateValue(ga.layer_state_elems);
        hash.updateValue(ga.layer_stride_bytes);
    }
    if (model.kda_arena) |ka| {
        hash.updateValue(ka.spec.num_gdn_layers);
        hash.updateValue(ka.spec.num_v_heads);
        hash.updateValue(ka.spec.head_k_dim);
        hash.updateValue(ka.spec.head_v_dim);
        hash.updateValue(ka.layer_state_elems);
        hash.updateValue(ka.layer_stride_bytes);
    }

    for (model.layers) |layer| {
        hash.updateValue(@backingInt(std.meta.activeTag(layer.attn)));
        switch (layer.attn) {
            .gqa => |gqa| {
                hash.updateValue(gqa.gqa_idx);
                hash.updateValue(gqa.k_head_dim);
                hash.updateValue(gqa.v_head_dim);
                hash.updateValue(gqa.kv_tiles_host.len);
            },
            .qsa => |qsa| {
                hash.updateValue(qsa.qsa_idx);
                hash.updateValue(qsa.real_idx_qk_proj != null);
                hash.updateValue(qsa.idx_n_heads);
                hash.updateValue(qsa.idx_head_dim);
                hash.updateValue(qsa.idx_compress_ratio);
                hash.updateValue(qsa.idx_block_topk);
                hash.updateValue(qsa.max_blocks);
                hash.updateValue(qsa.index_buf.spec.max_nodes);
                hash.updateValue(qsa.index_buf.spec.num_kv_heads);
                hash.updateValue(qsa.index_buf.spec.top_k_blocks);
                if (qsa.wp_index_buf) |wb| {
                    hash.updateValue(wb.spec.max_nodes);
                    hash.updateValue(wb.spec.num_kv_heads);
                    hash.updateValue(wb.spec.top_k_blocks);
                }
                hashRing(&hash, &qsa.kv_ring);
            },
            .swa => |swa| {
                hash.updateValue(swa.swa_idx);
                hash.updateValue(swa.num_kv_heads);
                hash.updateValue(swa.k_head_dim);
                hash.updateValue(swa.v_head_dim);
                hashRing(&hash, &swa.kv_ring);
            },
            .gdn => |gdn| {
                hash.updateValue(gdn.gdn_idx);
                hash.updateValue(gdn.conv_k);
            },
            .kda => |kda| {
                hash.updateValue(kda.kda_idx);
                hash.updateValue(kda.conv_k);
                hash.updateValue(kda.no_kda_lora);
            },
            else => {},
        }
        if (layer.qwen4_ple) |ple| {
            hash.updateValue(ple.state_len);
            hash.updateValue(ple.conv_k);
            hash.updateValue(ple.dilation);
            hash.updateValue(ple.ple_in_dim);
            hash.updateValue(ple.num_heads);
        }
    }

    if (model.m82) |rt| {
        const cfg = &model.config.m82_cfg;
        hash.updateValue(cfg.d_rel);
        hash.updateValue(cfg.rel_extent);
        hash.updateValue(cfg.sconv_kernel_size);
        hash.updateValue(cfg.sliding_window_size);
        hash.updateValue(cfg.n_layers_per_attn_res_block);
        hash.updateValue(cfg.qk_l2_clip_threshold);
        hash.updateValue(cfg.rel_l2_clip_threshold);
        hash.updateValue(cfg.log_scaling_n_floor);
        hash.updateValue(cfg.log_scaling_alpha);
        hash.updateValue(cfg.final_logit_softcapping);
        hash.updateValue(cfg.route_scale);
        hash.updateValue(rt.effective_steps);
        hash.updateValue(rt.sconv_h_ring.?.spec.num_layers);
        hash.updateValue(rt.sconv_h_ring.?.spec.hidden_dim);
        hash.updateValue(rt.sconv_kv_ring.?.spec.num_layers);
        hash.updateValue(rt.sconv_kv_ring.?.spec.hidden_dim);
        for (cfg.local_layer_flags) |flag| hash.updateValue(flag);
        for (rt.ink_steps) |step| hashRing(&hash, &step.kv_ring);
    }
    return hash.value;
}

pub fn graphTargetLayout(model: *const GraphModel) Error!TargetLayout {
    const kind = try validateTarget(model);
    const num_kv_layers = try kvRecordCount(model);
    var kv_bytes_per_layer: u32 = 0;
    for (0..num_kv_layers) |i| {
        const len = try (try kvRecordAt(model, @intCast(i))).byteLen();
        if (len > std.math.maxInt(u32)) return error.Overflow;
        kv_bytes_per_layer = @max(kv_bytes_per_layer, @as(u32, @intCast(len)));
    }
    const kv_bytes = try mul(num_kv_layers, kv_bytes_per_layer);
    if (kv_bytes > std.math.maxInt(u32)) return error.Overflow;
    const lengths = try sectionLengths(model);
    const state_bytes = try encodedTargetLen(lengths);
    if (state_bytes > std.math.maxInt(u32)) return error.Overflow;
    const envelope_bytes = try envelope.encodedLen(state_bytes, 0);
    return .{
        .kind = kind,
        .num_kv_layers = num_kv_layers,
        .kv_bytes_per_layer = kv_bytes_per_layer,
        .kv_bytes = kv_bytes,
        .state_bytes = state_bytes,
        .envelope_bytes = envelope_bytes,
        .geometry_hash = try geometryHash(model, kind, num_kv_layers),
    };
}

fn validateBoundary(model: *const GraphModel, boundary: u32) Error!void {
    if (boundary == 0 or boundary % BOUNDARY_TOKENS != 0 or boundary > model.max_seq_len or boundary > model.token_history.len) {
        return error.InvalidBoundary;
    }
}

fn packKvRecord(record: KvRecord, start_pos: u32, dst: []u8) Error!void {
    const need = try record.byteLen();
    if (dst.len < need) return error.BufferTooSmall;
    const k_row_bytes = try mul(record.k_head_dim, @sizeOf(f16));
    const v_row_bytes = try mul(record.v_head_dim, @sizeOf(f16));
    const v_base = @as(usize, BOUNDARY_TOKENS) * @as(usize, record.num_kv_heads) * k_row_bytes;
    const max_rows = try mul(record.num_kv_heads, record.chunk_tokens);

    var token_idx: usize = 0;
    while (token_idx < BOUNDARY_TOKENS) {
        const pos = start_pos + @as(u32, @intCast(token_idx));
        const located = try tilePairAt(record, pos);
        const rem_in_tile: usize = record.chunk_tokens - located.slot;
        const rem_in_ring: usize = if (record.ring_capacity > 0)
            record.ring_capacity - (pos % record.ring_capacity)
        else
            @as(usize, BOUNDARY_TOKENS) - token_idx;
        const span: usize = @min(@as(usize, BOUNDARY_TOKENS) - token_idx, @min(rem_in_tile, rem_in_ring));
        {
            var k_guard = try located.k.lock(true);
            defer k_guard.release();
            if (k_guard.bytes_per_row < k_row_bytes) return error.InvalidArgument;
            if (max_rows == 0 or try add(try mul(max_rows - 1, k_guard.bytes_per_row), k_row_bytes) > k_guard.bytes.len) {
                return error.BufferTooSmall;
            }
            for (0..span) |s| {
                const scalar_idx = (token_idx + s) * @as(usize, record.num_kv_heads);
                const k_off_base = scalar_idx * k_row_bytes;
                const slot = @as(usize, located.slot) + s;
                for (0..record.num_kv_heads) |head| {
                    const row = slot + head * record.chunk_tokens;
                    const k_src = k_guard.bytes[row * k_guard.bytes_per_row ..][0..k_row_bytes];
                    const k_off = k_off_base + head * k_row_bytes;
                    @memcpy(dst[k_off..][0..k_row_bytes], k_src);
                }
            }
        }
        {
            var v_guard = try located.v.lock(true);
            defer v_guard.release();
            if (v_guard.bytes_per_row < v_row_bytes) return error.InvalidArgument;
            if (max_rows == 0 or try add(try mul(max_rows - 1, v_guard.bytes_per_row), v_row_bytes) > v_guard.bytes.len) {
                return error.BufferTooSmall;
            }
            for (0..span) |s| {
                const scalar_idx = (token_idx + s) * @as(usize, record.num_kv_heads);
                const v_off_base = scalar_idx * v_row_bytes;
                const slot = @as(usize, located.slot) + s;
                for (0..record.num_kv_heads) |head| {
                    const row = slot + head * record.chunk_tokens;
                    const v_src = v_guard.bytes[row * v_guard.bytes_per_row ..][0..v_row_bytes];
                    const v_off = v_off_base + head * v_row_bytes;
                    @memcpy(dst[v_base + v_off ..][0..v_row_bytes], v_src);
                }
            }
        }
        token_idx += span;
    }
}

fn unpackKvRecord(record: KvRecord, start_pos: u32, src: []const u8) Error!void {
    const need = try record.byteLen();
    if (src.len < need) return error.BufferTooSmall;
    const k_row_bytes = try mul(record.k_head_dim, @sizeOf(f16));
    const v_row_bytes = try mul(record.v_head_dim, @sizeOf(f16));
    const v_base = @as(usize, BOUNDARY_TOKENS) * @as(usize, record.num_kv_heads) * k_row_bytes;
    const max_rows = try mul(record.num_kv_heads, record.chunk_tokens);

    var token_idx: usize = 0;
    while (token_idx < BOUNDARY_TOKENS) {
        const pos = start_pos + @as(u32, @intCast(token_idx));
        const located = try tilePairAt(record, pos);
        const rem_in_tile: usize = record.chunk_tokens - located.slot;
        const rem_in_ring: usize = if (record.ring_capacity > 0)
            record.ring_capacity - (pos % record.ring_capacity)
        else
            @as(usize, BOUNDARY_TOKENS) - token_idx;
        const span: usize = @min(@as(usize, BOUNDARY_TOKENS) - token_idx, @min(rem_in_tile, rem_in_ring));
        {
            var k_guard = try located.k.lock(false);
            defer k_guard.release();
            if (k_guard.bytes_per_row < k_row_bytes) return error.InvalidArgument;
            if (max_rows == 0 or try add(try mul(max_rows - 1, k_guard.bytes_per_row), k_row_bytes) > k_guard.bytes.len) {
                return error.BufferTooSmall;
            }
            for (0..span) |s| {
                const scalar_idx = (token_idx + s) * @as(usize, record.num_kv_heads);
                const k_off_base = scalar_idx * k_row_bytes;
                const slot = @as(usize, located.slot) + s;
                for (0..record.num_kv_heads) |head| {
                    const row = slot + head * record.chunk_tokens;
                    const k_dst = k_guard.bytes[row * k_guard.bytes_per_row ..][0..k_row_bytes];
                    const k_off = k_off_base + head * k_row_bytes;
                    @memcpy(k_dst, src[k_off..][0..k_row_bytes]);
                }
            }
        }
        {
            var v_guard = try located.v.lock(false);
            defer v_guard.release();
            if (v_guard.bytes_per_row < v_row_bytes) return error.InvalidArgument;
            if (max_rows == 0 or try add(try mul(max_rows - 1, v_guard.bytes_per_row), v_row_bytes) > v_guard.bytes.len) {
                return error.BufferTooSmall;
            }
            for (0..span) |s| {
                const scalar_idx = (token_idx + s) * @as(usize, record.num_kv_heads);
                const v_off_base = scalar_idx * v_row_bytes;
                const slot = @as(usize, located.slot) + s;
                for (0..record.num_kv_heads) |head| {
                    const row = slot + head * record.chunk_tokens;
                    const v_dst = v_guard.bytes[row * v_guard.bytes_per_row ..][0..v_row_bytes];
                    const v_off = v_off_base + head * v_row_bytes;
                    @memcpy(v_dst, src[v_base + v_off ..][0..v_row_bytes]);
                }
            }
        }
        token_idx += span;
    }
}

fn takeSection(buf: []u8, len: usize, cursor: *usize) Error![]const u8 {
    const end = try add(cursor.*, len);
    if (end > buf.len) return error.BufferTooSmall;
    const result = buf[cursor.*..end];
    cursor.* = try add(cursor.*, try alignUp(len));
    return result;
}

fn sectionViews(out: []u8, lengths: SectionLengths) Error!TargetSections {
    if (out.len < TARGET_HEADER_BYTES) return error.BufferTooSmall;
    var offset: usize = TARGET_HEADER_BYTES;
    return .{
        .gdn_state = try takeSection(out, lengths.gdn_state, &offset),
        .gdn_conv = try takeSection(out, lengths.gdn_conv, &offset),
        .kda_state = try takeSection(out, lengths.kda_state, &offset),
        .kda_conv = try takeSection(out, lengths.kda_conv, &offset),
        .qsa_raw = try takeSection(out, lengths.qsa_raw, &offset),
        .qsa_index = try takeSection(out, lengths.qsa_index, &offset),
        .qsa_wp_index = try takeSection(out, lengths.qsa_wp_index, &offset),
        .ple_state = try takeSection(out, lengths.ple_state, &offset),
        .m82_sconv_h = try takeSection(out, lengths.m82_sconv_h, &offset),
        .m82_sconv_kv = try takeSection(out, lengths.m82_sconv_kv, &offset),
        .dflare = try takeSection(out, lengths.dflare, &offset),
    };
}

fn rawPayloadBytes(lengths: SectionLengths) Error!usize {
    var total: usize = 0;
    for (lengthArray(lengths)) |len| total = try add(total, len);
    return total;
}

fn u32Len(len: usize) u32 {
    return @intCast(len);
}

fn copyGdnCommitted(arena_opt: ?hybrid.GdnStateArena, dst: []u8) Error!void {
    const arena = arena_opt orelse {
        if (dst.len != 0) return error.InvalidState;
        return;
    };
    var cursor: usize = 0;
    for (0..arena.spec.num_gdn_layers) |layer_idx| {
        const layer = try arena.committedLayerSlice(@intCast(layer_idx));
        const bytes = std.mem.sliceAsBytes(layer);
        if (cursor + bytes.len > dst.len) return error.BufferTooSmall;
        @memcpy(dst[cursor..][0..bytes.len], bytes);
        cursor += bytes.len;
    }
    if (cursor != dst.len) return error.SchemaMismatch;
}

fn copyKdaState(arena_opt: ?hybrid.GdnStateArena, dst: []u8) Error!void {
    return copyGdnCommitted(arena_opt, dst);
}

fn copyGdnConvFromModel(model: *const GraphModel, dst: []u8) Error!void {
    var cursor: usize = 0;
    const base = model.scratch_arena.bytes();
    for (model.layers) |layer| {
        const gdn = switch (layer.attn) {
            .gdn => |value| value,
            else => continue,
        };
        const len = try gdnConvBytes(model, gdn);
        if (len == 0) continue;
        if (cursor + len > dst.len) return error.BufferTooSmall;
        const offset: usize = @intCast(gdn.conv_state_off);
        try checkedRange(base.len, offset, len);
        @memcpy(dst[cursor..][0..len], base[offset..][0..len]);
        cursor += len;
    }
    if (cursor != dst.len) return error.SchemaMismatch;
}

fn copyKdaConvFromModel(model: *const GraphModel, dst: []u8) Error!void {
    var cursor: usize = 0;
    const base = model.scratch_arena.bytes();
    for (model.layers) |layer| {
        const kda = switch (layer.attn) {
            .kda => |value| value,
            else => continue,
        };
        const len = try kdaConvBytes(model, kda);
        if (len == 0) continue;
        if (cursor + len > dst.len) return error.BufferTooSmall;
        const offset: usize = @intCast(kda.conv_state_off);
        try checkedRange(base.len, offset, len);
        @memcpy(dst[cursor..][0..len], base[offset..][0..len]);
        cursor += len;
    }
    if (cursor != dst.len) return error.SchemaMismatch;
}

fn copyQsaRawFromModel(model: *const GraphModel, start_pos: u32, dst: []u8) Error!void {
    var cursor: usize = 0;
    const base = model.scratch_arena.bytes();
    for (model.layers) |layer| {
        const qsa = switch (layer.attn) {
            .qsa => |value| value,
            else => continue,
        };
        if (qsa.real_idx_qk_proj == null) continue;
        const row_bytes = try mul(qsa.idx_head_dim, @sizeOf(f16));
        const len = try mul(BOUNDARY_TOKENS, row_bytes);
        const offset = try add(@as(usize, @intCast(qsa.idx_raw_k_cache_off)), try mul(start_pos, row_bytes));
        try checkedRange(base.len, offset, len);
        if (cursor + len > dst.len) return error.BufferTooSmall;
        @memcpy(dst[cursor..][0..len], base[offset..][0..len]);
        cursor += len;
    }
    if (cursor != dst.len) return error.SchemaMismatch;
}

fn copyQsaIndexBuffer(dst: []u8, buf: hybrid.QsaIndexBuffer) Error!void {
    const blocks = std.mem.sliceAsBytes(buf.selected_blocks);
    const counts = std.mem.sliceAsBytes(buf.selected_counts);
    if (blocks.len + counts.len > dst.len) return error.BufferTooSmall;
    @memcpy(dst[0..blocks.len], blocks);
    @memcpy(dst[blocks.len..][0..counts.len], counts);
}

fn copyQsaIndexFromModel(model: *const GraphModel, dst: []u8) Error!void {
    var cursor: usize = 0;
    for (model.layers) |layer| {
        const qsa = switch (layer.attn) {
            .qsa => |value| value,
            else => continue,
        };
        const narrow_len = try qsaIndexBytes(qsa.index_buf);
        try copyQsaIndexBuffer(dst[cursor..][0..narrow_len], qsa.index_buf);
        cursor += narrow_len;
    }
    if (cursor != dst.len) return error.SchemaMismatch;
}

fn copyQsaIndexFromModelWide(model: *const GraphModel, dst: []u8) Error!void {
    var cursor: usize = 0;
    for (model.layers) |layer| {
        const qsa = switch (layer.attn) {
            .qsa => |value| value,
            else => continue,
        };
        const wb = qsa.wp_index_buf orelse continue;
        const wide_len = try qsaIndexBytes(wb);
        try copyQsaIndexBuffer(dst[cursor..][0..wide_len], wb);
        cursor += wide_len;
    }
    if (cursor != dst.len) return error.SchemaMismatch;
}

fn restoreQsaIndexBuffer(buf: hybrid.QsaIndexBuffer, src: []const u8) Error!void {
    const blocks = std.mem.sliceAsBytes(buf.selected_blocks);
    const counts = std.mem.sliceAsBytes(buf.selected_counts);
    if (blocks.len + counts.len > src.len) return error.BufferTooSmall;
    @memcpy(blocks, src[0..blocks.len]);
    @memcpy(counts, src[blocks.len..][0..counts.len]);
}

fn restoreQsaIndex(model: *GraphModel, src: []const u8) Error!void {
    var cursor: usize = 0;
    for (model.layers) |layer| {
        const qsa = switch (layer.attn) {
            .qsa => |value| value,
            else => continue,
        };
        const narrow_len = try qsaIndexBytes(qsa.index_buf);
        try restoreQsaIndexBuffer(qsa.index_buf, src[cursor..][0..narrow_len]);
        cursor += narrow_len;
    }
    if (cursor != src.len) return error.SchemaMismatch;
}

fn restoreQsaIndexWide(model: *GraphModel, src: []const u8) Error!void {
    var cursor: usize = 0;
    for (model.layers) |layer| {
        const qsa = switch (layer.attn) {
            .qsa => |value| value,
            else => continue,
        };
        const wb = qsa.wp_index_buf orelse continue;
        const wide_len = try qsaIndexBytes(wb);
        try restoreQsaIndexBuffer(wb, src[cursor..][0..wide_len]);
        cursor += wide_len;
    }
    if (cursor != src.len) return error.SchemaMismatch;
}

fn copyPleFromModel(model: *const GraphModel, dst: []u8) Error!void {
    var cursor: usize = 0;
    const base = model.scratch_arena.bytes();
    for (model.layers) |layer| {
        const ple = layer.qwen4_ple orelse continue;
        const len = try mul(ple.state_len, try mul(4, try mul(model.config.hidden_size, @sizeOf(f16))));
        const offset: usize = @intCast(ple.conv_state_off);
        try checkedRange(base.len, offset, len);
        if (cursor + len > dst.len) return error.BufferTooSmall;
        @memcpy(dst[cursor..][0..len], base[offset..][0..len]);
        cursor += len;
    }
    if (cursor != dst.len) return error.SchemaMismatch;
}

pub fn encodeTargetState(
    ctx: *anyopaque,
    boundary: u32,
    mrope_next_pos: u32,
    kv_out: []u8,
    state_out: []u8,
) anyerror!EncodedSizes {
    const model: *GraphModel = @ptrCast(@alignCast(ctx));
    try validateBoundary(model, boundary);
    if (model.seq_len != boundary) return error.InvalidBoundary;
    if (mrope_next_pos == 0 or mrope_next_pos == envelope.MROPE_NEXT_POS_ANY) return error.InvalidBoundary;
    if (model.serial_prefix_lora_dirty) return error.UnsupportedState;
    if (model.m82) |rt| {
        if (rt.sconv_pos != boundary) return error.InvalidState;
    }
    const adapter_identity = model.serialPrefixAdapterIdentity();
    if (adapter_identity == std.math.maxInt(u64)) return error.UnsupportedState;

    const layout = try graphTargetLayout(model);
    if (kv_out.len < layout.kv_bytes or state_out.len < layout.state_bytes) return error.BufferTooSmall;
    var drain_frame: ?metal.Compute.Frame = null;
    try model.flushFrame(&drain_frame);
    try model.compute.waitIdle(model.timeout_ms);

    @memset(kv_out[0..layout.kv_bytes], 0);
    for (0..layout.num_kv_layers) |i| {
        const record = try kvRecordAt(model, @intCast(i));
        const actual = try record.byteLen();
        const offset = @as(usize, i) * layout.kv_bytes_per_layer;
        try packKvRecord(record, boundary - BOUNDARY_TOKENS, kv_out[offset..][0..actual]);
    }

    const lengths = try sectionLengths(model);
    @memset(state_out[0..layout.state_bytes], 0);
    const sections = try sectionViews(state_out[0..layout.state_bytes], lengths);
    try copyGdnCommitted(model.gdn_arena, @constCast(sections.gdn_state));
    try copyGdnConvFromModel(model, @constCast(sections.gdn_conv));
    try copyKdaState(model.kda_arena, @constCast(sections.kda_state));
    try copyKdaConvFromModel(model, @constCast(sections.kda_conv));
    try copyQsaRawFromModel(model, boundary - BOUNDARY_TOKENS, @constCast(sections.qsa_raw));
    try copyQsaIndexFromModel(model, @constCast(sections.qsa_index));
    try copyQsaIndexFromModelWide(model, @constCast(sections.qsa_wp_index));
    try copyPleFromModel(model, @constCast(sections.ple_state));
    if (model.m82) |rt| {
        @memcpy(@constCast(sections.m82_sconv_h), rt.sconv_h_ring.?.bytes());
        @memcpy(@constCast(sections.m82_sconv_kv), rt.sconv_kv_ring.?.bytes());
    }

    var header: TargetHeader = .{
        .magic = TARGET_MAGIC,
        .version = TARGET_VERSION,
        .header_bytes = TARGET_HEADER_BYTES,
        .total_bytes = @intCast(layout.state_bytes),
        .kind = @backingInt(layout.kind),
        .flags = if (mrope_next_pos == boundary) 0 else TARGET_FLAG_CUSTOM_MROPE,
        .boundary_seq_len = boundary,
        .chunk_tokens = BOUNDARY_TOKENS,
        .mrope_next_pos = mrope_next_pos,
        .num_kv_layers = layout.num_kv_layers,
        .kv_record_bytes = layout.kv_bytes_per_layer,
        .kv_bytes = @intCast(layout.kv_bytes),
        .geometry_hash = layout.geometry_hash,
        .media_digest = model.serial_prefix_media_digest,
        .adapter_identity = adapter_identity,
        .token_hash = hashTokens(model.token_history[0..boundary]),
        .gdn_state_bytes = u32Len(lengths.gdn_state),
        .gdn_conv_bytes = u32Len(lengths.gdn_conv),
        .kda_state_bytes = u32Len(lengths.kda_state),
        .kda_conv_bytes = u32Len(lengths.kda_conv),
        .qsa_raw_bytes = u32Len(lengths.qsa_raw),
        .qsa_index_bytes = u32Len(lengths.qsa_index),
        .qsa_wp_index_bytes = u32Len(lengths.qsa_wp_index),
        .ple_state_bytes = u32Len(lengths.ple_state),
        .m82_sconv_h_bytes = u32Len(lengths.m82_sconv_h),
        .m82_sconv_kv_bytes = u32Len(lengths.m82_sconv_kv),
        .dflare_bytes = 0,
        .dflare_ctx_hist_len = 0,
        .dflare_ctx_hist_epoch = 0,
        .payload_bytes = u32Len(try rawPayloadBytes(lengths)),
        .payload_crc32 = amf.crc32(state_out[TARGET_HEADER_BYTES..layout.state_bytes]),
        .kv_crc32 = amf.crc32(kv_out[0..layout.kv_bytes]),
        .header_crc32 = 0,
    };
    header.header_crc32 = header.computeCrc32();
    @memcpy(state_out[0..TARGET_HEADER_BYTES], std.mem.asBytes(&header));
    return .{ .kv_bytes = layout.kv_bytes, .state_bytes = layout.state_bytes };
}

pub fn decodeTargetState(
    model: *const GraphModel,
    kv_bytes: []const u8,
    state_bytes: []const u8,
    expected: Expected,
) Error!DecodedGraphBoundary {
    try validateBoundary(model, expected.boundary_seq_len);
    const layout = try graphTargetLayout(model);
    if (kv_bytes.len != layout.kv_bytes or state_bytes.len != layout.state_bytes) return error.SchemaMismatch;
    if (state_bytes.len < TARGET_HEADER_BYTES) return error.InvalidHeader;
    var header: TargetHeader = undefined;
    @memcpy(std.mem.asBytes(&header), state_bytes[0..TARGET_HEADER_BYTES]);
    if (!std.mem.eql(u8, &header.magic, &TARGET_MAGIC) or header.version != TARGET_VERSION or
        header.header_bytes != TARGET_HEADER_BYTES or header.total_bytes != state_bytes.len)
    {
        return error.InvalidHeader;
    }
    if (header.computeCrc32() != header.header_crc32) return error.ChecksumMismatch;
    if (header.mrope_next_pos == 0 or header.mrope_next_pos == envelope.MROPE_NEXT_POS_ANY) {
        return error.GeometryMismatch;
    }
    const mrope_matches = (expected.mrope_next_pos == envelope.MROPE_NEXT_POS_ANY or
        header.mrope_next_pos == expected.mrope_next_pos);
    if (header.kind != @backingInt(layout.kind) or header.boundary_seq_len != expected.boundary_seq_len or
        header.chunk_tokens != BOUNDARY_TOKENS or !mrope_matches or
        header.num_kv_layers != layout.num_kv_layers or header.kv_record_bytes != layout.kv_bytes_per_layer or
        header.kv_bytes != layout.kv_bytes or header.geometry_hash != layout.geometry_hash)
    {
        return error.GeometryMismatch;
    }
    if (header.media_digest != expected.media_digest or header.adapter_identity != expected.adapter_identity) {
        return error.IdentityMismatch;
    }
    if ((header.flags & ~TARGET_FLAG_CUSTOM_MROPE) != 0 or
        ((header.flags & TARGET_FLAG_CUSTOM_MROPE) != 0) != (header.mrope_next_pos != header.boundary_seq_len))
    {
        return error.SchemaMismatch;
    }
    if (header.token_hash != hashTokens(model.token_history[0..expected.boundary_seq_len])) return error.BoundaryMismatch;
    const lengths = try sectionLengths(model);
    if (header.gdn_state_bytes != u32Len(lengths.gdn_state) or header.gdn_conv_bytes != u32Len(lengths.gdn_conv) or
        header.kda_state_bytes != u32Len(lengths.kda_state) or header.kda_conv_bytes != u32Len(lengths.kda_conv) or
        header.qsa_raw_bytes != u32Len(lengths.qsa_raw) or header.qsa_index_bytes != u32Len(lengths.qsa_index) or
        header.qsa_wp_index_bytes != u32Len(lengths.qsa_wp_index) or header.ple_state_bytes != u32Len(lengths.ple_state) or
        header.m82_sconv_h_bytes != u32Len(lengths.m82_sconv_h) or header.m82_sconv_kv_bytes != u32Len(lengths.m82_sconv_kv) or
        header.dflare_bytes != 0 or header.payload_bytes != u32Len(try rawPayloadBytes(lengths)))
    {
        return error.SchemaMismatch;
    }
    if (header.dflare_ctx_hist_len != 0 or header.dflare_ctx_hist_epoch != 0) {
        return error.InvalidState;
    }
    if (header.payload_crc32 != amf.crc32(state_bytes[TARGET_HEADER_BYTES..])) return error.ChecksumMismatch;
    if (header.kv_crc32 != amf.crc32(kv_bytes)) return error.ChecksumMismatch;
    return .{
        .header = header,
        .sections = try sectionViews(@constCast(state_bytes), lengths),
        .layout = layout,
        .expected = expected,
    };
}

fn restoreGdnCommitted(arena_opt: ?hybrid.GdnStateArena, src: []const u8) Error!void {
    const arena = arena_opt orelse {
        if (src.len != 0) return error.InvalidState;
        return;
    };
    var cursor: usize = 0;
    for (0..arena.spec.num_gdn_layers) |layer_idx| {
        const layer = try arena.committedLayerSlice(@intCast(layer_idx));
        const len = std.mem.sliceAsBytes(layer).len;
        if (cursor + len > src.len) return error.BufferTooSmall;
        @memcpy(std.mem.sliceAsBytes(layer), src[cursor..][0..len]);
        cursor += len;
    }
    if (cursor != src.len) return error.SchemaMismatch;
}

fn restoreConv(model: *GraphModel, src: []const u8, comptime is_kda: bool) Error!void {
    var cursor: usize = 0;
    const base = model.scratch_arena.bytes();
    for (model.layers) |layer| {
        const len = if (is_kda) blk: {
            const kda = switch (layer.attn) {
                .kda => |value| value,
                else => break :blk @as(usize, 0),
            };
            break :blk try kdaConvBytes(model, kda);
        } else blk: {
            const gdn = switch (layer.attn) {
                .gdn => |value| value,
                else => break :blk @as(usize, 0),
            };
            break :blk try gdnConvBytes(model, gdn);
        };
        if (len == 0) continue;
        const offset: usize = if (is_kda) @intCast(layer.attn.kda.conv_state_off) else @intCast(layer.attn.gdn.conv_state_off);
        try checkedRange(base.len, offset, len);
        if (cursor + len > src.len) return error.BufferTooSmall;
        @memcpy(base[offset..][0..len], src[cursor..][0..len]);
        cursor += len;
    }
    if (cursor != src.len) return error.SchemaMismatch;
}

fn restoreQsaRaw(model: *GraphModel, start_pos: u32, src: []const u8) Error!void {
    var cursor: usize = 0;
    const base = model.scratch_arena.bytes();
    for (model.layers) |layer| {
        const qsa = switch (layer.attn) {
            .qsa => |value| value,
            else => continue,
        };
        if (qsa.real_idx_qk_proj == null) continue;
        const row_bytes = try mul(qsa.idx_head_dim, @sizeOf(f16));
        const len = try mul(BOUNDARY_TOKENS, row_bytes);
        const offset = try add(@as(usize, @intCast(qsa.idx_raw_k_cache_off)), try mul(start_pos, row_bytes));
        try checkedRange(base.len, offset, len);
        if (cursor + len > src.len) return error.BufferTooSmall;
        @memcpy(base[offset..][0..len], src[cursor..][0..len]);
        cursor += len;
    }
    if (cursor != src.len) return error.SchemaMismatch;
}

fn restorePle(model: *GraphModel, src: []const u8) Error!void {
    var cursor: usize = 0;
    const base = model.scratch_arena.bytes();
    for (model.layers) |layer| {
        const ple = layer.qwen4_ple orelse continue;
        const len = try mul(ple.state_len, try mul(4, try mul(model.config.hidden_size, @sizeOf(f16))));
        const offset: usize = @intCast(ple.conv_state_off);
        try checkedRange(base.len, offset, len);
        if (cursor + len > src.len) return error.BufferTooSmall;
        @memcpy(base[offset..][0..len], src[cursor..][0..len]);
        cursor += len;
    }
    if (cursor != src.len) return error.SchemaMismatch;
}

fn scalarDType(dtype: quant.FloatDType) hybrid.ScalarDType {
    return switch (dtype) {
        .f16 => .f16,
        .bf16 => .bf16,
    };
}

fn rebuildQsaDerivedState(model: *GraphModel, start_pos: u32) Error!void {
    var frame_opt: ?metal.Compute.Frame = null;
    errdefer if (frame_opt) |*frame| frame.abort();
    var has_prior_dispatch = false;
    for (model.layers) |layer| {
        const qsa = switch (layer.attn) {
            .qsa => |value| value,
            else => continue,
        };
        if (qsa.real_idx_qk_proj != null) {
            const k_norm = qsa.real_idx_k_norm orelse return error.UnsupportedState;
            const ratio = @max(@as(u32, 1), qsa.idx_compress_ratio);
            const start_block = start_pos / ratio;
            const end_block = model.seq_len / ratio;
            if (end_block <= start_block) continue;
            const mr = model.qsaIdxMrope(qsa.idx_head_dim);
            const frame = try model.ensureFrame(&frame_opt);
            // Matches `hybrid_families.zig` `execQsaRealIdxPrepAndSelect` & `commitQsaRealIdxAccepted`
            // bit-for-bit (`unit_offset = true` for Qwen3.8/Qwen4 real QSA `idx.k_norm`).
            try model.hybrid_pipes.encodeQsaRealIdxPoolCommit(frame, .{
                .raw_k_cache = .{ .buffer = model.scratch_buf, .offset = qsa.idx_raw_k_cache_off },
                .k_norm = k_norm.binding,
                .pooled_k_cache = .{ .buffer = model.scratch_buf, .offset = qsa.idx_pooled_k_cache_off },
                .start_block = start_block,
                .num_blocks = end_block - start_block,
                .compress_ratio = ratio,
                .idx_head_dim = qsa.idx_head_dim,
                .rotary_dim = mr.rot,
                .mrope = mr.sec,
                .yarn = model.config.yarn,
                .norm_dtype = scalarDType(k_norm.dtype),
                .unit_offset = true,
                .rms_eps = model.config.rms_norm_eps,
                .rope_theta = model.config.rope_theta,
            }, has_prior_dispatch);
            has_prior_dispatch = true;
            continue;
        }

        const block_tokens = @max(@as(u32, 1), model.config.qsa_block_size);
        const window_start = if (qsa.kv_ring.window_size > 0 and model.seq_len > qsa.kv_ring.window_size)
            model.seq_len - qsa.kv_ring.window_size
        else
            0;
        const start_block = window_start / block_tokens;
        const end_block: u32 = @intCast((@as(u64, model.seq_len) + block_tokens - 1) / block_tokens);
        if (end_block <= start_block) continue;
        const raw_blocks = end_block - start_block;
        const ring_blocks: u32 = if (qsa.kv_ring.ring_capacity > 0) @max(@as(u32, 1), qsa.kv_ring.ring_capacity / block_tokens) else raw_blocks;
        const frame = try model.ensureFrame(&frame_opt);
        try model.hybrid_pipes.encodeQsaUpdateBlockSummary(frame, .{
            .kv_tiles = qsa.kv_ring.tileTableBinding(model.scratch_buf),
            .block_keys = .{ .buffer = model.scratch_buf, .offset = qsa.block_keys_off },
            .num_kv_heads = qsa.kv_ring.num_kv_heads,
            .head_dim = qsa.kv_ring.head_dim,
            .kv_len = model.seq_len,
            .window_size = qsa.kv_ring.window_size,
            .ring_capacity = qsa.kv_ring.ring_capacity,
            .chunk_tokens = qsa.kv_ring.chunk_tokens,
            .block_tokens = block_tokens,
            .start_block = start_block,
            .num_blocks = @min(raw_blocks, ring_blocks),
        }, has_prior_dispatch);
        has_prior_dispatch = true;
    }
    if (frame_opt != null) try model.flushFrame(&frame_opt);
}

pub fn restoreTargetState(
    ctx: *anyopaque,
    kv_bytes: []const u8,
    state_bytes: []const u8,
    expected: Expected,
) anyerror!void {
    const model: *GraphModel = @ptrCast(@alignCast(ctx));
    errdefer {
        model.resetKvCache();
        model.serial_prefix_stats.disk_restore_failures += 1;
    }
    const decoded = try decodeTargetState(model, kv_bytes, state_bytes, expected);
    const boundary = expected.boundary_seq_len;
    const start_pos = boundary - BOUNDARY_TOKENS;
    if (model.seq_len != start_pos) return error.InvalidBoundary;

    for (0..decoded.layout.num_kv_layers) |i| {
        const record = try kvRecordAt(model, @intCast(i));
        for (0..BOUNDARY_TOKENS) |token_idx| {
            _ = try tilePairAt(record, start_pos + @as(u32, @intCast(token_idx)));
        }
    }

    var drain_frame: ?metal.Compute.Frame = null;
    try model.flushFrame(&drain_frame);
    try model.compute.waitIdle(model.timeout_ms);

    for (0..decoded.layout.num_kv_layers) |i| {
        const record = try kvRecordAt(model, @intCast(i));
        const actual = try record.byteLen();
        const offset = @as(usize, i) * decoded.layout.kv_bytes_per_layer;
        try unpackKvRecord(record, start_pos, kv_bytes[offset..][0..actual]);
    }

    try restoreGdnCommitted(model.gdn_arena, decoded.sections.gdn_state);
    try restoreConv(model, decoded.sections.gdn_conv, false);
    try restoreGdnCommitted(model.kda_arena, decoded.sections.kda_state);
    try restoreConv(model, decoded.sections.kda_conv, true);
    try restoreQsaRaw(model, start_pos, decoded.sections.qsa_raw);
    try restoreQsaIndex(model, decoded.sections.qsa_index);
    try restoreQsaIndexWide(model, decoded.sections.qsa_wp_index);
    try restorePle(model, decoded.sections.ple_state);

    if (model.m82) |rt| {
        @memcpy(rt.sconv_h_ring.?.bytes(), decoded.sections.m82_sconv_h);
        @memcpy(rt.sconv_kv_ring.?.bytes(), decoded.sections.m82_sconv_kv);
        rt.sconv_pos = boundary;
        rt.last_verified_nodes = 0;
        rt.active_batch_slot_count = 0;
        rt.sconv_rollback_snap_valid = false;
        rt.sconv_rollback_recorded_steps = 0;
        rt.loop_cd_think.reset();
        rt.loop_cd_row_mask_override = null;
        rt.loop_cd_allowed_mask_cb = null;
        rt.loop_cd_row_configs_override = null;
        for (&rt.batch_slots) |*slot| slot.* = .{};
    }

    model.seq_len = boundary;
    model.mrope_next_pos = decoded.header.mrope_next_pos;
    model.serial_prefix_media_digest = expected.media_digest;
    model.serial_prefix_lora_slot = model.active_lora_slot;
    model.serial_prefix_lora_dirty = false;
    model.serial_prefix_max_written_seq_len = boundary;
    model.num_retired_chunks = 0;
    model.kv_retire_events = 0;
    model.last_logits_row = 0;
    model.last_verified_nodes = 0;
    model.last_dsa_valid = false;
    model.last_dsa_num_rows = 0;
    model.last_dsa_selected_row = 0;
    model.last_dsa_is_wide = false;
    model.loop_cd_think.reset();
    if (model.ple_rt) |prt| prt.scratch.resetStep();
    try rebuildQsaDerivedState(model, start_pos);
    model.invalidateSerialPrefixSnapshotsFrom(boundary);
    model.serial_prefix_stats.disk_restores += 1;
}

fn encodeAdapter(
    ctx: *anyopaque,
    boundary: u32,
    mrope_next_pos: u32,
    kv_out: []u8,
    state_out: []u8,
) anyerror!EncodedSizes {
    return encodeTargetState(ctx, boundary, mrope_next_pos, kv_out, state_out);
}

fn restoreAdapter(
    ctx: *anyopaque,
    kv_bytes: []const u8,
    state_bytes: []const u8,
    expected: Expected,
) anyerror!void {
    return restoreTargetState(ctx, kv_bytes, state_bytes, expected);
}

/// Function-pointer adapter consumed by `runtime.serial_disk_cache.TargetCodec`.
/// The central layer owns the disk cache, chained hashes, SARIA and envelope.
pub fn targetCodec(model: *GraphModel) Codec {
    return .{ .ctx = model, .encode = encodeAdapter, .restore = restoreAdapter };
}

pub fn targetStateBytes(model: *const GraphModel) Error!usize {
    return (try graphTargetLayout(model)).state_bytes;
}

pub fn targetEnvelopeBytes(model: *const GraphModel) Error!usize {
    return (try graphTargetLayout(model)).envelope_bytes;
}

/// Non-owning hook. The caller must detach before destroying the central cache.
pub fn attachSerialDiskCache(model: *GraphModel, cache: *runtime_disk.SerialDiskCache) void {
    model.serial_disk_cache = cache;
    model.serial_disk_last_error = null;
}

pub fn detachSerialDiskCache(model: *GraphModel) void {
    model.serial_disk_cache = null;
    model.serial_disk_last_error = null;
}

pub fn flushSerialDiskCache(model: *const GraphModel) void {
    if (model.serial_disk_cache) |cache| cache.flush();
}

pub fn serialDiskCacheStats(model: *const GraphModel) ?prefix_cache.DiskPrefixStats {
    if (model.serial_disk_cache) |cache| return cache.stats();
    return null;
}

/// Best-effort prefill hook. Disk failures never corrupt or abort inference;
/// unsupported targets are rejected by `graphTargetLayout` before wiring.
pub fn maybeSpillSerialDiskBoundary(model: *GraphModel, lookahead_token: u32) void {
    const cache = model.serial_disk_cache orelse return;
    const boundary = model.seq_len;
    if (boundary == 0 or boundary % BOUNDARY_TOKENS != 0 or boundary > model.token_history.len) return;
    const adapter_identity = model.serialPrefixAdapterIdentity();
    if (adapter_identity == std.math.maxInt(u64)) {
        model.serial_disk_last_error = error.UnsupportedState;
        return;
    }
    const eff_mrope: u32 = if (model.mrope_next_pos > 0 and model.mrope_next_pos != envelope.MROPE_NEXT_POS_ANY)
        model.mrope_next_pos
    else
        boundary;
    const admitted = cache.spillBoundary(
        model.token_history[0..boundary],
        boundary,
        lookahead_token,
        eff_mrope,
        model.serial_prefix_media_digest,
        adapter_identity,
        0,
        false,
    ) catch |err| {
        model.serial_disk_last_error = err;
        return;
    };
    _ = admitted;
}

/// Restores through the central orchestrator. The prompt is staged into
/// `token_history` first so the target codec can verify the exact token hash at
/// every sequential 512-token boundary.
pub fn restoreSerialDiskPrefix(model: *GraphModel, tokens: []const u32, media_digest: u64) ?u32 {
    const cache = model.serial_disk_cache orelse return null;
    if (tokens.len <= BOUNDARY_TOKENS or model.token_history.len < BOUNDARY_TOKENS or model.max_seq_len < BOUNDARY_TOKENS) {
        return null;
    }
    model.resetKvCache();
    const copy_len = @min(tokens.len, model.token_history.len);
    @memcpy(model.token_history[0..copy_len], tokens[0..copy_len]);
    const adapter_identity = model.serialPrefixAdapterIdentity();
    if (adapter_identity == std.math.maxInt(u64)) {
        model.serial_disk_last_error = error.UnsupportedState;
        return null;
    }
    const before_fail = model.serial_prefix_stats.disk_restore_failures;
    const before_corrupt = cache.stats().reloads_rejected_corrupt;
    const result = cache.restorePrefix(
        tokens,
        media_digest,
        adapter_identity,
    ) catch |err| {
        model.serial_disk_last_error = err;
        if (model.serial_prefix_stats.disk_restore_failures == before_fail) {
            model.serial_prefix_stats.disk_restore_failures += 1;
        }
        model.resetKvCache();
        return null;
    };
    if (cache.stats().reloads_rejected_corrupt > before_corrupt and
        model.serial_prefix_stats.disk_restore_failures == before_fail)
    {
        model.serial_prefix_stats.disk_restore_failures += 1;
    }
    model.serial_disk_last_error = null;
    if (result.restored_tokens == 0) return null;
    return result.restored_tokens;
}

// ===========================================================================
// Unit Tests (`M9.25` Stage 2A)
// ===========================================================================

const page = @import("../../mem/page.zig");
const config_mod = @import("config.zig");
const synth_fixtures = @import("synth_fixtures.zig");

fn makeDeterministicTokens(out: []u32, vocab_size: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const usable = @max(@as(u32, 2), vocab_size -| 1);
    for (out) |*tok| {
        tok.* = 1 + rng.uintLessThan(u32, usable - 1);
    }
}

fn openTestSerialDiskCache(
    allocator: std.mem.Allocator,
    model: *GraphModel,
    cache_dir: []const u8,
    saria: prefix_cache.SariaAdmissionConfig,
) !runtime_disk.SerialDiskCache {
    const layout = try graphTargetLayout(model);
    try std.testing.expect(layout.kv_bytes > 0);
    try std.testing.expect(layout.state_bytes >= TARGET_HEADER_BYTES);
    try std.testing.expect(layout.envelope_bytes >= layout.state_bytes);
    return runtime_disk.SerialDiskCache.init(allocator, .{
        .cache_dir = cache_dir,
        .amf_header_crc32 = model.amf_header_crc32,
        .amf_dir_crc32 = model.amf_dir_crc32,
        .namespace_seed = layout.geometry_hash,
        .kv_format = .fp16_tile,
        .max_kv_bytes = layout.kv_bytes,
        .max_target_state_bytes = layout.state_bytes,
        .max_envelope_bytes = layout.envelope_bytes,
        .enable_async_worker = false,
        .saria = saria,
    }, targetCodec(model), null);
}

fn expectColdRestartParity(
    allocator: std.mem.Allocator,
    m_ref: *GraphModel,
    m_writer: *GraphModel,
    m_reloaded: *GraphModel,
    cache_dir: []const u8,
    seed: u64,
) !void {
    const vocab: usize = m_ref.config.vocab_size;

    var prompt_1040: [1040]u32 = undefined;
    makeDeterministicTokens(&prompt_1040, m_ref.config.vocab_size, seed);
    var prompt_520: [520]u32 = undefined;
    @memcpy(prompt_520[0..512], prompt_1040[0..512]);
    makeDeterministicTokens(prompt_520[512..520], m_ref.config.vocab_size, seed ^ 0x55aa_1234);

    // Confirm Stage 2A target codec never duplicates dflare_ctx_hist (`dflare == 0`).
    try std.testing.expectEqual(@as(usize, 0), (try sectionLengths(m_writer)).dflare);

    // 1. Writer session prefills 1040 tokens, spilling both 512 and 1024 boundaries to SSD.
    var cache_writer = try openTestSerialDiskCache(allocator, m_writer, cache_dir, .{ .enabled = false });
    defer cache_writer.deinit();
    attachSerialDiskCache(m_writer, &cache_writer);
    defer detachSerialDiskCache(m_writer);

    const prep_w = try m_writer.prepareSerialPrefix(&prompt_1040, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.full_reset, prep_w.mode);
    try std.testing.expectEqual(@as(u32, 0), prep_w.start_pos);
    _ = try m_writer.prefillWithSerialDiskBoundaries(&prompt_1040, prep_w.start_pos, true, null, null);
    flushSerialDiskCache(m_writer);
    try std.testing.expectEqual(@as(?anyerror, null), m_writer.serial_disk_last_error);
    try std.testing.expectEqual(@as(u64, 2), cache_writer.stats().spills_completed);

    // 2. Verify bit-exact parity for BOTH 512-token (1-chunk) and 1024-token (2-chunk) cold reloads.
    const prompts = [_]struct { toks: []const u32, want_boundary: u32, want_reloads: u64 }{
        .{ .toks = &prompt_520, .want_boundary = 512, .want_reloads = 1 },
        .{ .toks = &prompt_1040, .want_boundary = 1024, .want_reloads = 2 },
    };

    const ref_prefill_logits = try allocator.alloc(u8, vocab * @sizeOf(f16));
    defer allocator.free(ref_prefill_logits);
    const ref_decode_logits = try allocator.alloc(u8, vocab * @sizeOf(f16));
    defer allocator.free(ref_decode_logits);

    for (prompts) |case| {
        // Cold reference full prefill + 3 decode steps.
        m_ref.resetKvCache();
        const ref_tok0 = try m_ref.prefillChunk(case.toks, 0, true);
        @memcpy(ref_prefill_logits, std.mem.sliceAsBytes(m_ref.readLastLogitsF16()[0..vocab]));
        var ref_dec: [3]u32 = undefined;
        var cur_ref = ref_tok0;
        for (0..ref_dec.len) |s| {
            cur_ref = try m_ref.stepDecode(cur_ref, @intCast(case.toks.len + s));
            ref_dec[s] = cur_ref;
        }
        @memcpy(ref_decode_logits, std.mem.sliceAsBytes(m_ref.readLastLogitsF16()[0..vocab]));

        // Cold restart model + fresh SerialDiskCache on the same directory.
        m_reloaded.resetKvCache();
        m_reloaded.resetSerialPrefixStats();
        var cache_reader = try openTestSerialDiskCache(allocator, m_reloaded, cache_dir, .{ .enabled = false });
        defer cache_reader.deinit();
        attachSerialDiskCache(m_reloaded, &cache_reader);
        defer detachSerialDiskCache(m_reloaded);

        const prep_r = try m_reloaded.prepareSerialPrefix(case.toks, 0);
        try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.disk_restore, prep_r.mode);
        try std.testing.expectEqual(case.want_boundary, prep_r.start_pos);
        try std.testing.expectEqual(case.want_boundary, m_reloaded.seq_len);
        try std.testing.expectEqual(case.want_boundary, m_reloaded.mrope_next_pos);
        try std.testing.expectEqual(case.want_reloads, cache_reader.stats().reloads_hit);
        try std.testing.expectEqual(case.want_reloads, m_reloaded.serialPrefixStats().disk_restores);
        try std.testing.expectEqual(@as(u64, 0), m_reloaded.serialPrefixStats().disk_restore_failures);

        const rel_tok0 = try m_reloaded.prefillWithSerialDiskBoundaries(case.toks, prep_r.start_pos, true, null, null);
        try std.testing.expectEqual(ref_tok0, rel_tok0);
        try std.testing.expectEqualSlices(u8, ref_prefill_logits, std.mem.sliceAsBytes(m_reloaded.readLastLogitsF16()[0..vocab]));

        var cur_rel = rel_tok0;
        for (0..ref_dec.len) |s| {
            cur_rel = try m_reloaded.stepDecode(cur_rel, @intCast(case.toks.len + s));
            try std.testing.expectEqual(ref_dec[s], cur_rel);
        }
        try std.testing.expectEqualSlices(u8, ref_decode_logits, std.mem.sliceAsBytes(m_reloaded.readLastLogitsF16()[0..vocab]));
    }
}

const SynthQwen4RealIdxBundle = struct {
    cfg: config_mod.GraphConfig,
    amf_bytes: []u8,
    ple_path: [:0]u8,

    fn deinit(self: *SynthQwen4RealIdxBundle, allocator: std.mem.Allocator) void {
        self.cfg.deinit(allocator);
        allocator.free(self.amf_bytes);
        allocator.free(self.ple_path);
    }
};

fn buildSynthQwen4RealIdxPleBundle(
    allocator: std.mem.Allocator,
    tmp_dir: []const u8,
) !SynthQwen4RealIdxBundle {
    const h: u32 = 64;
    const vocab: u32 = 64;
    const n_layers: u32 = 4; // L0..L2 GDN (L1 PLE conv_state), L3 QSA (real_idx_qk_proj)
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 64;
    const q_dim: u32 = n_heads * head_dim;
    const kv_dim: u32 = n_kv * head_dim;
    const hc_lr: u32 = 16;
    const gdn_kh: u32 = 2;
    const gdn_vh: u32 = 2;
    const gdn_kd: u32 = 32;
    const gdn_vd: u32 = 32;
    const gdn_qk: u32 = gdn_kh * gdn_kd;
    const gdn_v: u32 = gdn_vh * gdn_vd;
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

    const layer_attns = try allocator.alloc(config_mod.AttentionKind, n_layers);
    layer_attns[0] = .gated_deltanet;
    layer_attns[1] = .gated_deltanet;
    layer_attns[2] = .gated_deltanet;
    layer_attns[3] = .qsa_sparse;

    const cfg: config_mod.GraphConfig = .{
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

    var blobs: std.ArrayListUnmanaged(synth_fixtures.TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(synth_fixtures.TestTensorBlob),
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
            try names.ensureUnusedCapacity(alloc, 1);
            try list.ensureUnusedCapacity(alloc, 1);
            const dup = try alloc.dupe(u8, nm);
            names.appendAssumeCapacity(dup);
            list.appendAssumeCapacity(.{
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

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, 81001, vocab * h, 0.25));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.hc_norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures.fillDeterministicBf16(allocator, 81002, 4 * h, 0.2));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_dn", .dense, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ hc_lr, 4 * h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, 81003, hc_lr * 4 * h, 0.08));
    try addBlob(allocator, &blobs, &owned_names, "hc_mixer.in_mix_up", .dense, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ 4 * h, hc_lr, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, 81004, 4 * h * hc_lr, 0.08));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ vocab, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, 81005, vocab * h, 0.16));

    var nbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 82000 + l * 200;
        for ([_][]const u8{ "attn_hc", "mlp_hc" }, 0..) |sub, si| {
            const s0 = sb + si * 10;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.hc_norm.weight", .{ l, sub }), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures.fillDeterministicBf16(allocator, s0 + 0, 4 * h, 0.2));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_dn", .{ l, sub }), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ hc_lr, 4 * h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, s0 + 1, hc_lr * 4 * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_up", .{ l, sub }), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, hc_lr, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, s0 + 2, 4 * h * hc_lr, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.blk_inj", .{ l, sub }), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4, 4 * h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, s0 + 3, 4 * 4 * h, 0.08));
        }

        if (l == 1) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.key_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, ple_in_dim, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 20, 4 * h * ple_in_dim, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.value_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, ple_in_dim, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 21, h * ple_in_dim, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_key.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_query.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.norm_conv.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, 4 * h, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.conv1d.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ 4 * h, 3, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 22, 4 * h * 3, 0.1));
            const lmult = [_]u64{ 1315423911, 2654435761, 2246822519 };
            const noff = [_]u64{ 0, 32 };
            const nvoc = [_]u64{ 32, 32 };
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.layer_mult", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 3, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &lmult));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.ngram_offsets", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 2, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &noff));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.ple.ngram_vocabs", .{l}), .dense, .u32, @intCast(l), amf.NO_EXPERT, .{ 2, 2, 0, 0 }, 2, try packU64AsU32Pairs(allocator, &nvoc));
        }

        if (layer_attns[l] == .gated_deltanet) {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.q_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_qk, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 30, gdn_qk * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.k_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_qk, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 31, gdn_qk * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.v_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_v, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 32, gdn_v * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.g_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_v, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 33, gdn_v * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.o_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, gdn_v, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 34, h * gdn_v, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.a_proj.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 35, gdn_vh * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.b_proj.weight", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 36, gdn_vh * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.A_log", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, 0, 0, 0 }, 1, try synth_fixtures.fillDeterministicF32(allocator, sb + 37, gdn_vh, -1.0, 0.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.dt_bias", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ gdn_vh, 0, 0, 0 }, 1, try synth_fixtures.fillDeterministicF32(allocator, sb + 38, gdn_vh, -0.2, 0.2));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.conv1d.weight", .{l}), .dense, .f32, @intCast(l), amf.NO_EXPERT, .{ 2 * gdn_qk + gdn_v, 4, 0, 0 }, 2, try synth_fixtures.fillDeterministicF32(allocator, sb + 39, (2 * gdn_qk + gdn_v) * 4, -0.2, 0.2));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.linear_attn.norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ gdn_vd, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, gdn_vd, 1.0));
        } else {
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 40, q_dim * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 41, kv_dim * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 42, kv_dim * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_gate_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 43, q_dim * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, q_dim, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 44, h * q_dim, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, head_dim, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, head_dim, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.qk_proj", .{l}), .dense, .bf16, @intCast(l), amf.NO_EXPERT, .{ (idx_n_heads + 1) * idx_head_dim, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 45, (idx_n_heads + 1) * idx_head_dim * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.q_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ idx_head_dim, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, idx_head_dim, 1.0));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn.idx.k_norm.weight", .{l}), .norm, .bf16, @intCast(l), amf.NO_EXPERT, .{ idx_head_dim, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, idx_head_dim, 1.0));
        }

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}), .router, .bf16, @intCast(l), amf.NO_EXPERT, .{ num_experts, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 60, num_experts * h, 0.16));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.gate_proj", .{l}), .shared_expert, .bf16, @intCast(l), amf.NO_EXPERT, .{ sh_inter, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 61, sh_inter * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.up_proj", .{l}), .shared_expert, .bf16, @intCast(l), amf.NO_EXPERT, .{ sh_inter, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 62, sh_inter * h, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert.down_proj", .{l}), .shared_expert, .bf16, @intCast(l), amf.NO_EXPERT, .{ h, sh_inter, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 63, h * sh_inter, 0.06));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.shared_expert_gate.weight", .{l}), .shared_expert, .bf16, @intCast(l), amf.NO_EXPERT, .{ 1, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, sb + 64, h, 0.1));
        for (0..num_experts) |e| {
            const es = sb * 100 + e * 7;
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }), .hot_expert, .bf16, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, es + 1, moe_inter * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }), .hot_expert, .bf16, @intCast(l), @intCast(e), .{ moe_inter, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, es + 2, moe_inter * h, 0.06));
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }), .hot_expert, .bf16, @intCast(l), @intCast(e), .{ h, moe_inter, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, es + 3, h * moe_inter, 0.06));
        }
    }

    const amf_bytes = try synth_fixtures.buildTestAmf(allocator, "test-m925-qwen4-disk", blobs.items);
    errdefer allocator.free(amf_bytes);

    var pblobs: std.ArrayListUnmanaged(synth_fixtures.TestTensorBlob) = .empty;
    var pnames: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (pblobs.items) |b| allocator.free(b.bytes);
        pblobs.deinit(allocator);
        for (pnames.items) |n| allocator.free(n);
        pnames.deinit(allocator);
    }
    try addBlob(allocator, &pblobs, &pnames, "ple.layers.1.weight", .sparse_table, .bf16, 1, amf.NO_EXPERT, .{ @intCast(ple_rows), ple_shard_dim, 0, 0 }, 2, try synth_fixtures.fillDeterministicBf16(allocator, 89151, @intCast(ple_rows * ple_shard_dim), 0.14));
    const pbytes = try synth_fixtures.buildTestAmf(allocator, "test-m925-qwen4-ple", pblobs.items);
    defer allocator.free(pbytes);
    const ple_path = try std.fmt.allocPrintSentinel(allocator, "{s}/qwen4_ple.amf", .{tmp_dir}, 0);
    errdefer allocator.free(ple_path);
    try synth_fixtures.writeBytesFile(ple_path, pbytes);

    return .{ .cfg = cfg, .amf_bytes = amf_bytes, .ple_path = ple_path };
}

const SynthKdaGqaBundle = struct {
    cfg: config_mod.GraphConfig,
    amf_bytes: []u8,

    fn deinit(self: *SynthKdaGqaBundle, allocator: std.mem.Allocator) void {
        self.cfg.deinit(allocator);
        allocator.free(self.amf_bytes);
    }
};

fn buildSynthKdaGqaBundle(allocator: std.mem.Allocator) !SynthKdaGqaBundle {
    const h: u32 = 64;
    const vocab: u32 = 64;
    const n_layers: u32 = 2; // L0 KDA (conv_k = 4), L1 GQA
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 64;
    const inter: u32 = 64;
    const kda_heads: u32 = 2;
    const kda_hd: u32 = 32;
    const kda_qkv: u32 = kda_heads * kda_hd; // 64
    const kda_lr: u32 = 16;

    const layer_attns = try allocator.alloc(config_mod.AttentionKind, n_layers);
    layer_attns[0] = .kda_linear;
    layer_attns[1] = .gqa_full;

    const cfg: config_mod.GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .dense_swiglu,
            .has_shared_expert = false,
            .residual_kind = .single_stream,
            .residual_branches = 1,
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
        .intermediate_size = inter,
        .kda_num_heads = kda_heads,
        .kda_head_dim = kda_hd,
        .kda_lora_rank = kda_lr,
        .linear_conv_kernel_dim = 4,
        .rope_theta = 10_000.0,
    };

    var blobs: std.ArrayListUnmanaged(synth_fixtures.TestTensorBlob) = .empty;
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
            list: *std.ArrayListUnmanaged(synth_fixtures.TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            dt: amf.DType,
            layer: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
        ) !void {
            errdefer alloc.free(data);
            try names.ensureUnusedCapacity(alloc, 1);
            try list.ensureUnusedCapacity(alloc, 1);
            const dup = try alloc.dupe(u8, nm);
            names.appendAssumeCapacity(dup);
            list.appendAssumeCapacity(.{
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

    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, .{ vocab, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, 71001, vocab * h, 0.25));
    var nbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        const sb: u64 = 72000 + l * 100;
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), .{ h, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, h, 1.0));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), .norm, .bf16, @intCast(l), .{ h, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, h, 1.0));

        if (l == 0) {
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.q_proj", .dense, .f16, 0, .{ kda_qkv, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 10, kda_qkv * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.k_proj", .dense, .f16, 0, .{ kda_qkv, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 11, kda_qkv * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.v_proj", .dense, .f16, 0, .{ kda_qkv, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 12, kda_qkv * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.b_proj", .dense, .f16, 0, .{ kda_heads, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 13, kda_heads * h, 0.09));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.f_a_proj", .dense, .f16, 0, .{ kda_lr, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 14, kda_lr * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.g_a_proj", .dense, .f16, 0, .{ kda_lr, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 15, kda_lr * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.f_b_proj", .dense, .f16, 0, .{ kda_qkv, kda_lr, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 16, kda_qkv * kda_lr, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.g_b_proj", .dense, .f16, 0, .{ kda_qkv, kda_lr, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 17, kda_qkv * kda_lr, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.o_proj", .dense, .f16, 0, .{ h, kda_qkv, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 18, h * kda_qkv, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.q_conv1d.weight", .dense, .f32, 0, .{ kda_qkv, 4, 0, 0 }, 2, try synth_fixtures.fillDeterministicF32(allocator, sb + 19, kda_qkv * 4, -0.25, 0.25));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.k_conv1d.weight", .dense, .f32, 0, .{ kda_qkv, 4, 0, 0 }, 2, try synth_fixtures.fillDeterministicF32(allocator, sb + 20, kda_qkv * 4, -0.25, 0.25));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.v_conv1d.weight", .dense, .f32, 0, .{ kda_qkv, 4, 0, 0 }, 2, try synth_fixtures.fillDeterministicF32(allocator, sb + 21, kda_qkv * 4, -0.25, 0.25));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.A_log", .dense, .f32, 0, .{ kda_heads, 0, 0, 0 }, 1, try synth_fixtures.fillDeterministicF32(allocator, sb + 22, kda_heads, -1.0, 0.5));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.dt_bias", .dense, .f32, 0, .{ kda_qkv, 0, 0, 0 }, 1, try synth_fixtures.fillDeterministicF32(allocator, sb + 23, kda_qkv, -0.2, 0.2));
            try addBlob(allocator, &blobs, &owned_names, "layers.0.linear_attn.o_norm.weight", .norm, .bf16, 0, .{ kda_hd, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, kda_hd, 1.0));
        } else {
            const qd = n_heads * head_dim;
            const kvd = n_kv * head_dim;
            try addBlob(allocator, &blobs, &owned_names, "layers.1.self_attn.q_proj", .dense, .f16, 1, .{ qd, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 30, qd * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.1.self_attn.k_proj", .dense, .f16, 1, .{ kvd, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 31, kvd * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.1.self_attn.v_proj", .dense, .f16, 1, .{ kvd, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 32, kvd * h, 0.08));
            try addBlob(allocator, &blobs, &owned_names, "layers.1.self_attn.o_proj", .dense, .f16, 1, .{ h, qd, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 33, h * qd, 0.08));
        }

        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj", .{l}), .dense, .f16, @intCast(l), .{ inter, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 40, inter * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj", .{l}), .dense, .f16, @intCast(l), .{ inter, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 41, inter * h, 0.08));
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj", .{l}), .dense, .f16, @intCast(l), .{ h, inter, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, sb + 42, h * inter, 0.08));
    }
    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, .{ h, 0, 0, 0 }, 1, try synth_fixtures.fillConstantBf16(allocator, h, 1.0));
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .lm_head, .f16, amf.NO_LAYER, .{ vocab, h, 0, 0 }, 2, try synth_fixtures.fillDeterministicF16(allocator, 79999, vocab * h, 0.14));

    const amf_bytes = try synth_fixtures.buildTestAmf(allocator, "test-m925-kda-gqa", blobs.items);
    return .{ .cfg = cfg, .amf_bytes = amf_bytes };
}

fn direntNameTest(ent: *const std.c.dirent) []const u8 {
    if (comptime @hasField(std.c.dirent, "namlen")) {
        return ent.name[0..ent.namlen];
    } else {
        return std.mem.sliceTo(&ent.name, 0);
    }
}

fn corruptFirstAmkvcInDir(dir_path: []const u8, byte_offset: u64) !bool {
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (dir_path.len == 0 or dir_path.len >= dir_buf.len) return error.InvalidArgument;
    @memcpy(dir_buf[0..dir_path.len], dir_path);
    dir_buf[dir_path.len] = 0;
    const dp = std.c.opendir(dir_buf[0..dir_path.len :0].ptr) orelse return error.IoFailed;
    defer _ = std.c.closedir(dp);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    while (std.c.readdir(dp)) |ent| {
        const name = direntNameTest(ent);
        if (!std.mem.endsWith(u8, name, ".amkvc")) continue;
        const raw = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/{s}", .{ dir_path, name });
        path_buf[raw.len] = 0;
        const path_z: [:0]const u8 = path_buf[0..raw.len :0];
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.IoFailed;
        defer _ = std.c.close(fd);
        var byte: [1]u8 = .{0};
        if (std.c.pread(fd, &byte, 1, @intCast(byte_offset)) != 1) return error.IoFailed;
        byte[0] ^= 0xff;
        if (std.c.pwrite(fd, &byte, 1, @intCast(byte_offset)) != 1) return error.IoFailed;
        return true;
    }
    return false;
}

test "M9.25 disk_prefix alignUp enforces exact 64-byte alignment and overflow checks" {
    try std.testing.expectEqual(@as(usize, 0), try alignUp(0));
    try std.testing.expectEqual(@as(usize, 64), try alignUp(1));
    try std.testing.expectEqual(@as(usize, 64), try alignUp(63));
    try std.testing.expectEqual(@as(usize, 64), try alignUp(64));
    try std.testing.expectEqual(@as(usize, 128), try alignUp(65));
    try std.testing.expectEqual(@as(usize, 128), try alignUp(128));
    try std.testing.expectEqual(@as(usize, 192), try alignUp(129));
    try std.testing.expectError(error.Overflow, alignUp(std.math.maxInt(usize)));
    try std.testing.expectError(error.Overflow, alignUp(std.math.maxInt(usize) - (TARGET_SECTION_ALIGN - 2)));
}

test "M9.25 disk_prefix asymmetric k_head_dim=192 v_head_dim=128 KV pack/unpack round-trip" {
    const allocator = std.testing.allocator;
    const device = try metal.Device.open();
    defer device.close();

    const num_kv_heads: u32 = 2;
    const k_head_dim: u32 = 192;
    const v_head_dim: u32 = 128;
    const chunk_tokens: u32 = 256; // 2 tiles cover 512 tokens
    const rows = num_kv_heads * chunk_tokens;

    var src_tiles: [4]metal.KvTile = undefined;
    var dst_tiles: [4]metal.KvTile = undefined;
    var built_src: usize = 0;
    var built_dst: usize = 0;
    errdefer {
        for (src_tiles[0..built_src]) |t| t.close();
        for (dst_tiles[0..built_dst]) |t| t.close();
    }
    for (0..2) |ti| {
        src_tiles[ti * 2] = try metal.KvTile.init(device, k_head_dim, rows, .{});
        built_src += 1;
        src_tiles[ti * 2 + 1] = try metal.KvTile.init(device, v_head_dim, rows, .{});
        built_src += 1;
        dst_tiles[ti * 2] = try metal.KvTile.init(device, k_head_dim, rows, .{});
        built_dst += 1;
        dst_tiles[ti * 2 + 1] = try metal.KvTile.init(device, v_head_dim, rows, .{});
        built_dst += 1;
    }
    defer {
        for (src_tiles) |t| t.close();
        for (dst_tiles) |t| t.close();
    }

    const k_row_bytes: usize = k_head_dim * @sizeOf(f16);
    const v_row_bytes: usize = v_head_dim * @sizeOf(f16);
    for (0..2) |ti| {
        var kg = try src_tiles[ti * 2].lock(false);
        defer kg.release();
        var vg = try src_tiles[ti * 2 + 1].lock(false);
        defer vg.release();
        for (0..chunk_tokens) |slot| {
            const tok = ti * chunk_tokens + slot;
            for (0..num_kv_heads) |head| {
                const row = slot + head * chunk_tokens;
                const k_dst = kg.bytes[row * kg.bytes_per_row ..][0..k_row_bytes];
                for (0..k_head_dim) |c| {
                    const pat: u16 = @truncate((tok * 131 + head * 17 + c * 3 + 1) & 0x7fff);
                    std.mem.writeInt(u16, k_dst[c * 2 ..][0..2], pat, .little);
                }
                const v_dst = vg.bytes[row * vg.bytes_per_row ..][0..v_row_bytes];
                for (0..v_head_dim) |c| {
                    const pat: u16 = @truncate(((tok * 257 + head * 29 + c * 5 + 7) & 0x7fff) | 0x8000);
                    std.mem.writeInt(u16, v_dst[c * 2 ..][0..2], pat, .little);
                }
            }
        }
    }

    const src_rec: KvRecord = .{
        .source = .{ .gqa = .{ .tiles = &src_tiles, .tile_start = 0 } },
        .num_kv_heads = num_kv_heads,
        .k_head_dim = k_head_dim,
        .v_head_dim = v_head_dim,
        .chunk_tokens = chunk_tokens,
        .ring_capacity = 0,
        .window_size = 0,
        .tile_count = 2,
    };
    const dst_rec: KvRecord = .{
        .source = .{ .gqa = .{ .tiles = &dst_tiles, .tile_start = 0 } },
        .num_kv_heads = num_kv_heads,
        .k_head_dim = k_head_dim,
        .v_head_dim = v_head_dim,
        .chunk_tokens = chunk_tokens,
        .ring_capacity = 0,
        .window_size = 0,
        .tile_count = 2,
    };

    const need = try src_rec.byteLen();
    try std.testing.expectEqual(@as(usize, BOUNDARY_TOKENS) * num_kv_heads * (k_row_bytes + v_row_bytes), need);

    const guard_len: usize = 64;
    const packed_buf = try allocator.alloc(u8, need + guard_len);
    defer allocator.free(packed_buf);
    @memset(packed_buf, 0xa5);

    try std.testing.expectError(error.BufferTooSmall, packKvRecord(src_rec, 0, packed_buf[0 .. need - 1]));
    try packKvRecord(src_rec, 0, packed_buf[0..need]);

    // Trailing guard bytes must be untouched (proves zero overflow with k_head_dim != v_head_dim).
    for (packed_buf[need..]) |b| {
        try std.testing.expectEqual(@as(u8, 0xa5), b);
    }

    // Spot-check exact K and V byte layout across the entire 512-token packed buffer.
    const v_base = @as(usize, BOUNDARY_TOKENS) * num_kv_heads * k_row_bytes;
    for ([_]usize{ 0, 1, 255, 256, 511 }) |tok| {
        for (0..num_kv_heads) |head| {
            const scalar = tok * num_kv_heads + head;
            const k_off = scalar * k_row_bytes;
            const v_off = v_base + scalar * v_row_bytes;
            const want_k0: u16 = @truncate((tok * 131 + head * 17 + 1) & 0x7fff);
            const want_k_last: u16 = @truncate((tok * 131 + head * 17 + (k_head_dim - 1) * 3 + 1) & 0x7fff);
            const want_v0: u16 = @truncate(((tok * 257 + head * 29 + 7) & 0x7fff) | 0x8000);
            const want_v_last: u16 = @truncate(((tok * 257 + head * 29 + (v_head_dim - 1) * 5 + 7) & 0x7fff) | 0x8000);
            try std.testing.expectEqual(want_k0, std.mem.readInt(u16, packed_buf[k_off..][0..2], .little));
            try std.testing.expectEqual(want_k_last, std.mem.readInt(u16, packed_buf[k_off + (k_head_dim - 1) * 2 ..][0..2], .little));
            try std.testing.expectEqual(want_v0, std.mem.readInt(u16, packed_buf[v_off..][0..2], .little));
            try std.testing.expectEqual(want_v_last, std.mem.readInt(u16, packed_buf[v_off + (v_head_dim - 1) * 2 ..][0..2], .little));
        }
    }

    try std.testing.expectError(error.BufferTooSmall, unpackKvRecord(dst_rec, 0, packed_buf[0 .. need - 1]));
    try unpackKvRecord(dst_rec, 0, packed_buf[0..need]);

    for (0..2) |ti| {
        var sk = try src_tiles[ti * 2].lock(true);
        defer sk.release();
        var dk = try dst_tiles[ti * 2].lock(true);
        defer dk.release();
        var sv = try src_tiles[ti * 2 + 1].lock(true);
        defer sv.release();
        var dv = try dst_tiles[ti * 2 + 1].lock(true);
        defer dv.release();
        for (0..rows) |row| {
            try std.testing.expectEqualSlices(u8, sk.bytes[row * sk.bytes_per_row ..][0..k_row_bytes], dk.bytes[row * dk.bytes_per_row ..][0..k_row_bytes]);
            try std.testing.expectEqualSlices(u8, sv.bytes[row * sv.bytes_per_row ..][0..v_row_bytes], dv.bytes[row * dv.bytes_per_row ..][0..v_row_bytes]);
        }
    }
}

test "M9.25 disk_prefix cold-restart bit-exact parity across 512 and 1024 tokens (GQA)" {
    const allocator = std.testing.allocator;
    var bundle = try synth_fixtures.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 64,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/gqa_pc", .{tmp.sub_path});

    const opts: model_types.GraphLoadOptions = .{
        .max_seq_len = 1100,
        .max_tree_nodes = 16,
        .wide_prefill_chunk_tokens = 512,
        .startup_canary = false,
    };
    var m_ref = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_ref.deinit(allocator);
    var m_writer = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_writer.deinit(allocator);
    var m_reloaded = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_reloaded.deinit(allocator);

    try expectColdRestartParity(allocator, &m_ref, &m_writer, &m_reloaded, cache_dir, 0x9250_0001);
}

test "M9.25 disk_prefix cold-restart bit-exact parity across 512 and 1024 tokens (GDN + QSA real_idx + PLE conv_state)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var base_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_root = try std.fmt.bufPrint(&base_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, "{s}/qwen4_pc", .{tmp_root});

    var bundle = try buildSynthQwen4RealIdxPleBundle(allocator, tmp_root);
    defer bundle.deinit(allocator);

    const ple_paths = [_][:0]const u8{bundle.ple_path};
    const opts: model_types.GraphLoadOptions = .{
        .max_seq_len = 1100,
        .max_tree_nodes = 16,
        .wide_prefill_chunk_tokens = 512,
        .ple_paths = &ple_paths,
        .startup_canary = false,
    };
    var m_ref = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_ref.deinit(allocator);
    try std.testing.expect(m_ref.has_qwen4_hc);
    try std.testing.expect(m_ref.has_qwen4_ple);
    try std.testing.expect(m_ref.has_qsa_real_idx);

    var m_writer = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_writer.deinit(allocator);
    var m_reloaded = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_reloaded.deinit(allocator);

    const lengths = try sectionLengths(&m_writer);
    try std.testing.expect(lengths.gdn_state > 0);
    try std.testing.expect(lengths.gdn_conv > 0);
    try std.testing.expect(lengths.qsa_raw > 0);
    try std.testing.expect(lengths.ple_state > 0);
    try std.testing.expectEqual(@as(usize, 0), lengths.dflare);

    try expectColdRestartParity(allocator, &m_ref, &m_writer, &m_reloaded, cache_dir, 0x9250_0002);
}

test "M9.25 disk_prefix cold-restart bit-exact parity across 512 and 1024 tokens (KDA + GQA)" {
    const allocator = std.testing.allocator;
    var bundle = try buildSynthKdaGqaBundle(allocator);
    defer bundle.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/kda_pc", .{tmp.sub_path});

    const opts: model_types.GraphLoadOptions = .{
        .max_seq_len = 1100,
        .max_tree_nodes = 16,
        .wide_prefill_chunk_tokens = 512,
        .startup_canary = false,
    };
    var m_ref = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_ref.deinit(allocator);
    var m_writer = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_writer.deinit(allocator);
    var m_reloaded = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_reloaded.deinit(allocator);

    const lengths = try sectionLengths(&m_writer);
    try std.testing.expect(lengths.kda_state > 0);
    try std.testing.expect(lengths.kda_conv > 0);

    try expectColdRestartParity(allocator, &m_ref, &m_writer, &m_reloaded, cache_dir, 0x9250_0003);
}

test "M9.25 disk_prefix cold-restart bit-exact parity across 512 and 1024 tokens (M82Runtime inkling2_loop sconv + SWA)" {
    const allocator = std.testing.allocator;
    var bundle = try synth_fixtures.buildSynthInkling2LoopBundle(allocator);
    defer {
        bundle.cfg.deinit(allocator);
        allocator.free(bundle.amf_bytes);
    }
    bundle.cfg.m82_cfg.local_layer_flags = try allocator.dupe(bool, &.{ true, true, false, true });
    bundle.cfg.m82_cfg.sliding_window_size = 192;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/ink2_pc", .{tmp.sub_path});

    const opts: model_types.GraphLoadOptions = .{
        .max_seq_len = 1100,
        .max_tree_nodes = 64,
        .startup_canary = false,
    };
    var m_ref = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_ref.deinit(allocator);
    var m_writer = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_writer.deinit(allocator);
    var m_reloaded = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_reloaded.deinit(allocator);

    const lengths = try sectionLengths(&m_writer);
    try std.testing.expect(lengths.m82_sconv_h > 0);
    try std.testing.expect(lengths.m82_sconv_kv > 0);
    try std.testing.expectEqual(@as(usize, 0), lengths.dflare);

    try expectColdRestartParity(allocator, &m_ref, &m_writer, &m_reloaded, cache_dir, 0x9250_0004);
}

test "M9.25 disk_prefix media_digest collision isolation (text 0 vs Image A vs Image B) and custom MRoPE cursor" {
    const allocator = std.testing.allocator;
    var bundle = try synth_fixtures.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 64,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/media_iso", .{tmp.sub_path});

    const opts: model_types.GraphLoadOptions = .{
        .max_seq_len = 640,
        .max_tree_nodes = 16,
        .wide_prefill_chunk_tokens = 512,
        .startup_canary = false,
    };
    var m_writer = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_writer.deinit(allocator);
    var m_reader = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_reader.deinit(allocator);

    var tokens: [520]u32 = undefined;
    makeDeterministicTokens(&tokens, bundle.cfg.vocab_size, 0x9250_abcd);

    const img_a: u64 = 0xdead_beef;
    const img_b: u64 = 0xcafe_babe;
    const img_c: u64 = 0xfeed_face;

    var cache_w = try openTestSerialDiskCache(allocator, &m_writer, cache_dir, .{ .enabled = false });
    defer cache_w.deinit();
    attachSerialDiskCache(&m_writer, &cache_w);
    defer detachSerialDiskCache(&m_writer);

    // Spill identical token sequence under 3 distinct media_digests with distinct MRoPE cursors.
    {
        m_writer.resetKvCache();
        m_writer.setSerialPrefixMediaDigest(0);
        _ = try m_writer.prefillChunk(tokens[0..512], 0, false);
        m_writer.mrope_next_pos = 512;
        maybeSpillSerialDiskBoundary(&m_writer, tokens[512]);

        m_writer.setSerialPrefixMediaDigest(img_a);
        m_writer.mrope_next_pos = 320;
        maybeSpillSerialDiskBoundary(&m_writer, tokens[512]);

        m_writer.setSerialPrefixMediaDigest(img_b);
        m_writer.mrope_next_pos = 400;
        maybeSpillSerialDiskBoundary(&m_writer, tokens[512]);

        flushSerialDiskCache(&m_writer);
        try std.testing.expectEqual(@as(u64, 3), cache_w.stats().spills_completed);
    }

    var cache_r = try openTestSerialDiskCache(allocator, &m_reader, cache_dir, .{ .enabled = false });
    defer cache_r.deinit();
    attachSerialDiskCache(&m_reader, &cache_r);
    defer detachSerialDiskCache(&m_reader);

    // Text (0) restores with mrope_next_pos = 512.
    m_reader.resetKvCache();
    const prep_text = try m_reader.prepareSerialPrefix(&tokens, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.disk_restore, prep_text.mode);
    try std.testing.expectEqual(@as(u32, 512), prep_text.start_pos);
    try std.testing.expectEqual(@as(u32, 512), m_reader.mrope_next_pos);
    try std.testing.expectEqual(@as(u64, 0), m_reader.serialPrefixMediaDigest());

    // Image A (0xdeadbeef) restores cleanly with mrope_next_pos = 320 (isolated from text 0).
    m_reader.resetKvCache();
    const prep_a = try m_reader.prepareSerialPrefix(&tokens, img_a);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.disk_restore, prep_a.mode);
    try std.testing.expectEqual(@as(u32, 512), prep_a.start_pos);
    try std.testing.expectEqual(@as(u32, 320), m_reader.mrope_next_pos);
    try std.testing.expectEqual(img_a, m_reader.serialPrefixMediaDigest());

    // Image B (0xcafebabe) restores cleanly with mrope_next_pos = 400 (isolated from Image A).
    m_reader.resetKvCache();
    const prep_b = try m_reader.prepareSerialPrefix(&tokens, img_b);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.disk_restore, prep_b.mode);
    try std.testing.expectEqual(@as(u32, 512), prep_b.start_pos);
    try std.testing.expectEqual(@as(u32, 400), m_reader.mrope_next_pos);
    try std.testing.expectEqual(img_b, m_reader.serialPrefixMediaDigest());

    // Unseen Image C (0xfeedface) MUST miss cleanly without aliasing text or Image A/B.
    m_reader.resetKvCache();
    const prep_c = try m_reader.prepareSerialPrefix(&tokens, img_c);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.full_reset, prep_c.mode);
    try std.testing.expectEqual(@as(u32, 0), prep_c.start_pos);
    try std.testing.expectEqual(img_c, m_reader.serialPrefixMediaDigest());
}

test "M9.25 disk_prefix E1 SARIA single-shot rejection vs Turn 2 RAM reuse confirmation and restart hit" {
    const allocator = std.testing.allocator;
    var bundle = try synth_fixtures.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 64,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/saria_pc", .{tmp.sub_path});

    const opts: model_types.GraphLoadOptions = .{
        .max_seq_len = 640,
        .max_tree_nodes = 16,
        .wide_prefill_chunk_tokens = 512,
        .startup_canary = false,
    };
    var m_live = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_live.deinit(allocator);
    var m_restart = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_restart.deinit(allocator);
    var m_ref = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_ref.deinit(allocator);

    var prompt_t1: [520]u32 = undefined;
    makeDeterministicTokens(&prompt_t1, bundle.cfg.vocab_size, 0x9250_e101);
    var prompt_t2: [540]u32 = undefined;
    @memcpy(prompt_t2[0..520], &prompt_t1);
    makeDeterministicTokens(prompt_t2[520..540], bundle.cfg.vocab_size, 0x9250_e102);
    var prompt_t3: [520]u32 = undefined;
    @memcpy(prompt_t3[0..512], prompt_t1[0..512]);
    makeDeterministicTokens(prompt_t3[512..520], bundle.cfg.vocab_size, 0x9250_e103);

    const saria_cfg: prefix_cache.SariaAdmissionConfig = .{
        .enabled = true,
        .min_hit_count = 1,
        .min_prefix_tokens = BOUNDARY_TOKENS,
    };
    var cache_live = try openTestSerialDiskCache(allocator, &m_live, cache_dir, saria_cfg);
    defer cache_live.deinit();
    attachSerialDiskCache(&m_live, &cache_live);
    defer detachSerialDiskCache(&m_live);

    // Turn 1 (single-shot): SARIA MUST reject spilling cold prefix (`spills_completed == 0`).
    const p1 = try m_live.prepareSerialPrefix(&prompt_t1, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.full_reset, p1.mode);
    _ = try m_live.prefillWithSerialDiskBoundaries(&prompt_t1, p1.start_pos, true, null, null);
    flushSerialDiskCache(&m_live);
    try std.testing.expectEqual(@as(u64, 0), cache_live.stats().spills_completed);
    try std.testing.expect(cache_live.stats().spills_rejected_low_hits >= 1);

    // Turn 2: Tier 1 RAM LCP hit calls `cache.noteRamReuse` confirming reuse of block `0..512`,
    // immediately promoting and spilling the deferred boundary to SSD (`spills_completed >= 1`).
    const p2 = try m_live.prepareSerialPrefix(&prompt_t2, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.lcp_continuation, p2.mode);
    try std.testing.expectEqual(@as(u32, 520), p2.start_pos);
    _ = try m_live.prefillWithSerialDiskBoundaries(&prompt_t2, p2.start_pos, true, null, null);
    flushSerialDiskCache(&m_live);
    try std.testing.expect(cache_live.stats().spills_completed >= 1);

    // Turn 3: Divergent query sharing the confirmed 512-token system prefix misses RAM Tier 1/2
    // and immediately restores the SARIA-promoted `0..512` artifact from SSD (`.disk_restore`).
    const p3 = try m_live.prepareSerialPrefix(&prompt_t3, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.disk_restore, p3.mode);
    try std.testing.expectEqual(@as(u32, 512), p3.start_pos);
    _ = try m_live.prefillWithSerialDiskBoundaries(&prompt_t3, p3.start_pos, true, null, null);
    flushSerialDiskCache(&m_live);
    try std.testing.expect(cache_live.stats().reloads_hit >= 1);

    // Cold restart hits the SARIA-admitted artifact with 100% bit-exact logits & greedy token.
    var cache_restart = try openTestSerialDiskCache(allocator, &m_restart, cache_dir, saria_cfg);
    defer cache_restart.deinit();
    attachSerialDiskCache(&m_restart, &cache_restart);
    defer detachSerialDiskCache(&m_restart);

    const p_rst = try m_restart.prepareSerialPrefix(&prompt_t3, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.disk_restore, p_rst.mode);
    try std.testing.expectEqual(@as(u32, 512), p_rst.start_pos);
    try std.testing.expect(cache_restart.stats().reloads_hit >= 1);

    const tok_rst = try m_restart.prefillWithSerialDiskBoundaries(&prompt_t3, p_rst.start_pos, true, null, null);
    const tok_ref = try m_ref.prefillChunk(&prompt_t3, 0, true);
    try std.testing.expectEqual(tok_ref, tok_rst);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(m_ref.readLastLogitsF16()[0..bundle.cfg.vocab_size]),
        std.mem.sliceAsBytes(m_restart.readLastLogitsF16()[0..bundle.cfg.vocab_size]),
    );
}

test "M9.25 disk_prefix corrupt artifact and truncated state fail closed with clean reset" {
    const allocator = std.testing.allocator;
    var bundle = try synth_fixtures.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 64,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/corrupt_pc", .{tmp.sub_path});

    const opts: model_types.GraphLoadOptions = .{
        .max_seq_len = 640,
        .max_tree_nodes = 16,
        .wide_prefill_chunk_tokens = 512,
        .startup_canary = false,
    };
    var m_writer = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_writer.deinit(allocator);
    var m_reader = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_reader.deinit(allocator);
    var m_ref = try GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, opts);
    defer m_ref.deinit(allocator);

    var tokens: [520]u32 = undefined;
    makeDeterministicTokens(&tokens, bundle.cfg.vocab_size, 0x9250_bad1);

    // 1. Direct codec fail-closed checks: truncated target state, corrupt header/payload CRC, corrupt KV CRC.
    _ = try m_writer.prefillChunk(tokens[0..512], 0, false);
    const layout = try graphTargetLayout(&m_writer);
    const kv_buf = try allocator.alloc(u8, layout.kv_bytes);
    defer allocator.free(kv_buf);
    const state_buf = try allocator.alloc(u8, layout.state_bytes);
    defer allocator.free(state_buf);
    const sizes = try encodeTargetState(&m_writer, 512, 512, kv_buf, state_buf);
    try std.testing.expectEqual(layout.kv_bytes, sizes.kv_bytes);
    try std.testing.expectEqual(layout.state_bytes, sizes.state_bytes);

    const expected: Expected = .{
        .boundary_seq_len = 512,
        .mrope_next_pos = envelope.MROPE_NEXT_POS_ANY,
        .media_digest = 0,
        .adapter_identity = 0,
    };

    // Truncated envelope fails closed via `envelope.decode`.
    const env_buf = try allocator.alloc(u8, layout.envelope_bytes);
    defer allocator.free(env_buf);
    const env_slice = try envelope.encode(env_buf, state_buf, &.{}, .{
        .boundary_seq_len = 512,
        .mrope_next_pos = 512,
        .media_digest = 0,
        .adapter_identity = 0,
    });
    const env_views = try envelope.decode(env_slice, expected);
    try std.testing.expectEqual(@as(u32, 512), env_views.mrope_next_pos);
    try std.testing.expectEqualSlices(u8, state_buf, env_views.target);
    try std.testing.expectError(error.InvalidHeader, envelope.decode(env_slice[0 .. env_slice.len - 1], expected));

    // Truncated state fails closed and increments disk_restore_failures + resets seq_len.
    m_reader.resetKvCache();
    @memcpy(m_reader.token_history[0..512], tokens[0..512]);
    try std.testing.expectError(error.SchemaMismatch, restoreTargetState(&m_reader, kv_buf, state_buf[0 .. state_buf.len - 1], expected));
    try std.testing.expectEqual(@as(u32, 0), m_reader.seq_len);
    try std.testing.expectEqual(@as(u64, 1), m_reader.serialPrefixStats().disk_restore_failures);

    // Bit-flipped KV fails CRC check and resets cleanly.
    kv_buf[0] ^= 0xff;
    @memcpy(m_reader.token_history[0..512], tokens[0..512]);
    try std.testing.expectError(error.ChecksumMismatch, restoreTargetState(&m_reader, kv_buf, state_buf, expected));
    kv_buf[0] ^= 0xff;
    try std.testing.expectEqual(@as(u32, 0), m_reader.seq_len);
    try std.testing.expectEqual(@as(u64, 2), m_reader.serialPrefixStats().disk_restore_failures);

    // Bit-flipped header version fails structural check (`InvalidHeader`) and resets cleanly.
    state_buf[8] ^= 0xff;
    @memcpy(m_reader.token_history[0..512], tokens[0..512]);
    try std.testing.expectError(error.InvalidHeader, restoreTargetState(&m_reader, kv_buf, state_buf, expected));
    state_buf[8] ^= 0xff;
    try std.testing.expectEqual(@as(u32, 0), m_reader.seq_len);
    try std.testing.expectEqual(@as(u64, 3), m_reader.serialPrefixStats().disk_restore_failures);

    // Bit-flipped post-version header field (`boundary_seq_len` at offset 28) fails CRC check (`ChecksumMismatch`).
    state_buf[28] ^= 0xff;
    @memcpy(m_reader.token_history[0..512], tokens[0..512]);
    try std.testing.expectError(error.ChecksumMismatch, restoreTargetState(&m_reader, kv_buf, state_buf, expected));
    state_buf[28] ^= 0xff;
    try std.testing.expectEqual(@as(u32, 0), m_reader.seq_len);
    try std.testing.expectEqual(@as(u64, 4), m_reader.serialPrefixStats().disk_restore_failures);

    // 2. End-to-end on-disk `.amkvc` corruption fails closed to `.full_reset` and prefills bit-exact.
    var cache_w = try openTestSerialDiskCache(allocator, &m_writer, cache_dir, .{ .enabled = false });
    defer cache_w.deinit();
    attachSerialDiskCache(&m_writer, &cache_w);
    defer detachSerialDiskCache(&m_writer);
    m_writer.resetKvCache();
    const pw = try m_writer.prepareSerialPrefix(&tokens, 0);
    _ = try m_writer.prefillWithSerialDiskBoundaries(&tokens, pw.start_pos, true, null, null);
    flushSerialDiskCache(&m_writer);
    try std.testing.expectEqual(@as(u64, 1), cache_w.stats().spills_completed);

    try std.testing.expect(try corruptFirstAmkvcInDir(cache_dir, page.APPLE_PAGE_SIZE + 64));

    m_reader.resetKvCache();
    m_reader.resetSerialPrefixStats();
    var cache_r = try openTestSerialDiskCache(allocator, &m_reader, cache_dir, .{ .enabled = false });
    defer cache_r.deinit();
    attachSerialDiskCache(&m_reader, &cache_r);
    defer detachSerialDiskCache(&m_reader);

    const pr = try m_reader.prepareSerialPrefix(&tokens, 0);
    try std.testing.expectEqual(GraphModel.SerialPrefixPrepareMode.full_reset, pr.mode);
    try std.testing.expectEqual(@as(u32, 0), pr.start_pos);
    try std.testing.expectEqual(@as(u32, 0), m_reader.seq_len);
    try std.testing.expect(cache_r.stats().reloads_rejected_corrupt >= 1);
    try std.testing.expect(m_reader.serialPrefixStats().disk_restore_failures >= 1);

    const tok_rec = try m_reader.prefillWithSerialDiskBoundaries(&tokens, pr.start_pos, true, null, null);
    const tok_ref = try m_ref.prefillChunk(&tokens, 0, true);
    try std.testing.expectEqual(tok_ref, tok_rec);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(m_ref.readLastLogitsF16()[0..bundle.cfg.vocab_size]),
        std.mem.sliceAsBytes(m_reader.readLastLogitsF16()[0..bundle.cfg.vocab_size]),
    );
}
