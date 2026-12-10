//! M9.25 Stage 2B speculative serial-disk state codec.
//!
//! `runtime.serial_disk_cache.SerialDiskCache` owns the disk worker and the
//! CRC-protected target/spec envelope. This module owns only the opaque spec
//! section: DraftHead KV/hidden/root state, the DFlare context-history ring, and
//! the lookahead/geometry fingerprints needed for a fail-closed cold restore.
//!
//! All encode/validate/apply entry points use caller-provided storage and perform
//! zero dynamic heap allocation. `attach` only flips the engine's boundary-cap
//! policy; it never creates a cache worker.

const std = @import("std");
const amf = @import("../format/amf.zig");
const metal = @import("../bridge/metal.zig");
const engine_mod = @import("engine.zig");
const draft_mod = @import("draft.zig");
const runtime_disk = @import("../runtime/serial_disk_cache.zig");

pub const BLOCK_TOKENS: u32 = runtime_disk.BLOCK_TOKENS;
pub const Codec = runtime_disk.SpecCodec;
pub const Expected = runtime_disk.SpecExpected;

const MAGIC: [8]u8 = .{ 'A', 'M', 'S', 'D', 'S', 'P', 'E', 'C' };
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 256;
const SECTION_ALIGN: usize = 16;
const CANDIDATE_BYTES: usize = 12;

const FLAG_HAS_DRAFT: u32 = 1 << 0;
const FLAG_CUSTOM_RING: u32 = 1 << 1;
const FLAG_HAS_IDX_RING: u32 = 1 << 2;
const FLAG_HAS_DFLARE_RING: u32 = 1 << 3;
const FLAG_HAS_QWEN4_HC_HIDDEN: u32 = 1 << 4;
const KNOWN_FLAGS: u32 = FLAG_HAS_DRAFT | FLAG_CUSTOM_RING | FLAG_HAS_IDX_RING | FLAG_HAS_DFLARE_RING | FLAG_HAS_QWEN4_HC_HIDDEN;

const OFF_VERSION: usize = 8;
const OFF_HEADER_BYTES: usize = 12;
const OFF_TOTAL_BYTES: usize = 16;
const OFF_PAYLOAD_BYTES: usize = 20;
const OFF_HEADER_CRC: usize = 24;
const OFF_PAYLOAD_CRC: usize = 28;
const OFF_FLAGS: usize = 32;
const OFF_MODE: usize = 36;
const OFF_BOUNDARY: usize = 40;
const OFF_NEXT_POS: usize = 44;
const OFF_MROPE: usize = 48;
const OFF_LOOKAHEAD: usize = 52;
const OFF_TARGET_FP: usize = 56;
const OFF_DRAFT_FP: usize = 64;
const OFF_TARGET_VOCAB: usize = 72;
const OFF_TARGET_HIDDEN: usize = 76;
const OFF_TARGET_LAYERS: usize = 80;
const OFF_DRAFT_LAYERS: usize = 84;
const OFF_KV_RING_CAP: usize = 88;
const OFF_CHUNK_TOKENS: usize = 92;
const OFF_NUM_CHUNKS: usize = 96;
const OFF_KV_HEADS: usize = 100;
const OFF_QK_HEAD_DIM: usize = 104;
const OFF_V_HEAD_DIM: usize = 108;
const OFF_MAX_TREE_SLOTS: usize = 112;
const OFF_MAX_SEQ_LEN: usize = 116;
const OFF_IDX_RING_CAP: usize = 120;
const OFF_IDX_HEAD_DIM: usize = 124;
const OFF_DRAFT_SEQ_LEN: usize = 128;
const OFF_VALID_PREFIX_LEN: usize = 132;
const OFF_MAX_WRITTEN_LEN: usize = 136;
const OFF_LAST_SHIFTED_TOKEN: usize = 140;
const OFF_ROOT_COUNT: usize = 144;
const OFF_HIDDEN_BYTES: usize = 148;
const OFF_KV_BYTES: usize = 152;
const OFF_IDX_BYTES: usize = 156;
const OFF_DFLARE_CAP: usize = 160;
const OFF_DFLARE_TAPS: usize = 164;
const OFF_DFLARE_HIDDEN: usize = 168;
const OFF_DFLARE_LEN: usize = 172;
const OFF_DFLARE_CURSOR: usize = 176;
const OFF_DFLARE_EPOCH: usize = 180;
const OFF_DFLARE_BYTES: usize = 188;
const OFF_HC_HIDDEN_BYTES: usize = 192;

pub const Error = error{
    BufferTooSmall,
    InvalidHeader,
    InvalidState,
    UnsupportedMode,
    BoundaryMismatch,
    LookaheadMismatch,
    GeometryMismatch,
    FingerprintMismatch,
    ChecksumMismatch,
    Overflow,
} || metal.Error;

pub const DFlareRing = struct {
    cap: u32,
    taps: u32,
    hidden: u32,
    len: u32,
    cursor: u32,
    epoch: u64,
    offset: usize,
    row_bytes: usize,
    total_bytes: usize,
    is_m82: bool,
};

const Layout = struct {
    total_bytes: usize,
    payload_bytes: usize,
    flags: u32,
    hidden_off: usize,
    hidden_bytes: usize,
    candidates_off: usize,
    candidates_bytes: usize,
    kv_off: usize,
    kv_bytes: usize,
    idx_off: usize,
    idx_bytes: usize,
    hc_hidden_off: usize,
    hc_hidden_bytes: usize,
    dflare_off: usize,
    dflare_bytes: usize,
    ring: ?DFlareRing,
};

const Header = struct {
    total_bytes: u32,
    payload_bytes: u32,
    flags: u32,
    mode: draft_mod.DraftMode,
    boundary: u32,
    next_pos: u32,
    mrope_next_pos: u32,
    lookahead: u32,
    target_fp: u64,
    draft_fp: u64,
    target_vocab: u32,
    target_hidden: u32,
    target_layers: u32,
    draft_layers: u32,
    kv_ring_cap: u32,
    chunk_tokens: u32,
    num_chunks: u32,
    kv_heads: u32,
    qk_head_dim: u32,
    v_head_dim: u32,
    max_tree_slots: u32,
    max_seq_len: u32,
    idx_ring_cap: u32,
    idx_head_dim: u32,
    draft_seq_len: u32,
    valid_prefix_len: u32,
    max_written_len: u32,
    last_shifted_token: u32,
    root_count: u32,
    hidden_bytes: u32,
    kv_bytes: u32,
    idx_bytes: u32,
    hc_hidden_bytes: u32,
    dflare_cap: u32,
    dflare_taps: u32,
    dflare_hidden: u32,
    dflare_len: u32,
    dflare_cursor: u32,
    dflare_epoch: u64,
    dflare_bytes: u32,
};

fn hasQwen4HcHidden(dh: *const draft_mod.DraftHead) bool {
    return dh.config.isQwen4ExpMtp() and dh.config.hc_count > 0 and dh.qwen4_hidden_pool_hc_host.len > 0;
}

fn hasQwen4IdxRing(dh: *const draft_mod.DraftHead) bool {
    return dh.config.isQwen4ExpMtp() and dh.config.indexer_head_dim > 0 and dh.qwen4_idx_k_ring_host.len > 0;
}

/// Marks serial-disk boundary capping active. The integration layer retains
/// ownership of the cache and its worker thread.
pub fn attach(engine: *engine_mod.SpecEngine) Error!void {
    if (engine.target != .graph) return error.UnsupportedMode;
    switch (engine.config.mode) {
        .l1_only, .mtp, .eagle2, .eagle3, .dflare, .dfly2, .dmtp => {},
        else => return error.UnsupportedMode,
    }
    if ((engine.config.mode == .mtp or engine.config.mode == .eagle2 or engine.config.mode == .eagle3 or engine.config.mode == .dmtp) and engine.draft_head == null) {
        return error.InvalidState;
    }
    if (engine.draft_head) |dh| {
        // Chained multi-stage MTP (`stage_h_prev_bind` cross-chunk hidden feedback)
        // is not persisted in v1 spec codec; fail closed onto `DiskPrefixCacheNotWired`.
        if (dh.isChainedMtp()) return error.UnsupportedMode;
    }
    if ((engine.config.mode == .dflare or engine.config.mode == .dmtp) and dflareRing(engine) == null) {
        return error.InvalidState;
    }
    engine.serial_disk_active = true;
}

pub fn detach(engine: *engine_mod.SpecEngine) void {
    engine.serial_disk_active = false;
}

/// Returns a deterministic namespace tag isolating distinct speculative modes
/// and draft models inside a shared `-D` cache directory.
pub fn namespaceTag(engine: *const engine_mod.SpecEngine) u64 {
    var h = std.hash.Wyhash.init(0x5350_4543_4e53_3932);
    var buf: [16]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], @backingInt(engine.config.mode), .little);
    std.mem.writeInt(u64, buf[8..16], draftFingerprint(engine), .little);
    h.update(&buf);
    const out = h.final();
    return if (out == 0) 1 else out;
}

/// Returns the function-pointer adapter consumed by `SerialDiskCache`.
pub fn codec(engine: *engine_mod.SpecEngine) Codec {
    return .{
        .ctx = engine,
        .encode = encodeAdapter,
        .validate = validateAdapter,
        .apply = applyAdapter,
    };
}

fn encodeAdapter(ctx: *anyopaque, boundary: u32, lookahead: u32, out: []u8) anyerror![]const u8 {
    const engine: *engine_mod.SpecEngine = @ptrCast(@alignCast(ctx));
    return encode(engine, boundary, lookahead, out);
}

fn validateAdapter(ctx: *anyopaque, bytes: []const u8, expected: Expected) anyerror!void {
    const engine: *engine_mod.SpecEngine = @ptrCast(@alignCast(ctx));
    try validate(engine, bytes, expected);
}

fn applyAdapter(ctx: *anyopaque, bytes: []const u8) anyerror!void {
    const engine: *engine_mod.SpecEngine = @ptrCast(@alignCast(ctx));
    try apply(engine, bytes);
}

/// Exact encoded size for `boundary`, including the codec header and padding.
pub fn encodedLen(engine: *const engine_mod.SpecEngine, boundary: u32) Error!usize {
    const root_count: u32 = if (engine.draft_head) |dh| dh.root_top_k_count else 0;
    return (try computeLayout(engine, boundary, root_count)).total_bytes;
}

/// Conservative upper bound for integration-owned scratch sizing.
pub fn maxEncodedLen(engine: *const engine_mod.SpecEngine, boundary: u32) Error!usize {
    const root_count: u32 = if (engine.draft_head != null) draft_mod.MAX_DRAFT_TOP_K else 0;
    return (try computeLayout(engine, boundary, root_count)).total_bytes;
}

/// Encodes one exact 512-token boundary. `lookahead` must equal the engine's
/// current `last_token`; the disk integration supplies `tokens[boundary]`.
///
/// Sequencing: call immediately after `prefillIncrementalWithOptions` returns at
/// `boundary`, or after `stepRound` returns with `next_pos == boundary`. No extra
/// token advance is required: incremental prefill uses `tokens[boundary]` as the
/// shifted final DraftHead input, and decode commits the bonus token before
/// returning. The target must still have `seq_len == boundary`.
pub fn encode(engine: *engine_mod.SpecEngine, boundary: u32, lookahead: u32, out: []u8) Error![]const u8 {
    try engine.target.gpuCompute().waitIdle(engine.target.timeoutMs());
    const root_count: u32 = if (engine.draft_head) |dh| dh.root_top_k_count else 0;
    const layout = try computeLayout(engine, boundary, root_count);
    try validateEncodeState(engine, boundary, lookahead);
    if (out.len < layout.total_bytes) return error.BufferTooSmall;

    @memset(out[0..layout.total_bytes], 0);
    @memcpy(out[0..MAGIC.len], &MAGIC);
    writeU32(out, OFF_VERSION, VERSION);
    writeU32(out, OFF_HEADER_BYTES, @intCast(HEADER_BYTES));
    writeU32(out, OFF_TOTAL_BYTES, @intCast(layout.total_bytes));
    writeU32(out, OFF_PAYLOAD_BYTES, @intCast(layout.payload_bytes));
    writeU32(out, OFF_FLAGS, layout.flags);
    out[OFF_MODE] = @backingInt(engine.config.mode);
    writeU32(out, OFF_BOUNDARY, boundary);
    writeU32(out, OFF_NEXT_POS, engine.next_pos);
    writeU32(out, OFF_MROPE, mropeNextPos(engine));
    writeU32(out, OFF_LOOKAHEAD, lookahead);
    writeU64(out, OFF_TARGET_FP, targetFingerprint(engine));
    writeU64(out, OFF_DRAFT_FP, draftFingerprint(engine));
    writeTargetGeometry(engine, out);
    writeDraftGeometry(engine, layout, out);
    writeRingGeometry(layout, out);

    if (layout.hidden_bytes > 0) {
        const dh = engine.draft_head.?;
        const src = std.mem.sliceAsBytes(dh.hiddenPoolRowHost(0));
        @memcpy(out[layout.hidden_off .. layout.hidden_off + src.len], src);
        writeRootCandidates(engine, out[layout.candidates_off .. layout.candidates_off + layout.candidates_bytes]);
    }
    if (layout.kv_bytes > 0) try encodeDraftKv(engine, boundary, out[layout.kv_off .. layout.kv_off + layout.kv_bytes]);
    if (layout.idx_bytes > 0) {
        const dh = engine.draft_head.?;
        const delta_rows = @min(@as(usize, BLOCK_TOKENS), @as(usize, dh.kv_ring_cap));
        try encodeRingRows(
            std.mem.sliceAsBytes(dh.qwen4_idx_k_ring_host),
            out[layout.idx_off .. layout.idx_off + layout.idx_bytes],
            boundary,
            delta_rows,
            dh.kv_ring_cap,
            @as(usize, dh.config.indexer_head_dim) * @sizeOf(f16),
        );
    }
    if (layout.hc_hidden_bytes > 0) {
        const dh = engine.draft_head.?;
        const hc_elems = @as(usize, dh.config.hc_count) * @as(usize, dh.config.hidden_size);
        const src = std.mem.sliceAsBytes(dh.qwen4_hidden_pool_hc_host[0..hc_elems]);
        @memcpy(out[layout.hc_hidden_off .. layout.hc_hidden_off + src.len], src);
    }
    if (layout.dflare_bytes > 0) {
        const ring = layout.ring.?;
        const arena = ringArena(engine) orelse return error.GeometryMismatch;
        const src = arena[ring.offset .. ring.offset + ring.total_bytes];
        const delta_rows = @min(@as(usize, BLOCK_TOKENS), @as(usize, ring.cap));
        try encodeRingRows(src, out[layout.dflare_off .. layout.dflare_off + layout.dflare_bytes], boundary, delta_rows, ring.cap, ring.row_bytes);
    }

    writeU32(out, OFF_PAYLOAD_CRC, amf.crc32(out[HEADER_BYTES..layout.total_bytes]));
    writeU32(out, OFF_HEADER_CRC, 0);
    writeU32(out, OFF_HEADER_CRC, headerCrc(out[0..HEADER_BYTES]));
    return out[0..layout.total_bytes];
}

/// Validates identity, geometry, lookahead, lengths, fingerprints, and CRCs
/// without mutating the engine. Envelope media/adapter identity is validated by
/// `serial_disk_envelope.decode` before this function is called.
pub fn validate(engine: *engine_mod.SpecEngine, bytes: []const u8, expected: Expected) Error!void {
    const header = try parseHeader(bytes);
    try validateExpected(header, expected);
    try validateParsed(engine, bytes, header);
}

fn validateExpected(header: Header, expected: Expected) Error!void {
    if (header.boundary != expected.boundary_seq_len) return error.BoundaryMismatch;
    if (header.lookahead != expected.lookahead_token) return error.LookaheadMismatch;
}

/// Applies a previously validated state. Re-parses and re-validates all checks
/// so direct callers cannot bypass fail-closed geometry/CRC checks.
pub fn apply(engine: *engine_mod.SpecEngine, bytes: []const u8) Error!void {
    const header = try parseHeader(bytes);
    try validateParsed(engine, bytes, header);
    // Delta boundary `B > 512` requires prior boundary `B - 512` to be live so
    // chained 512-token KV/ring deltas assemble contiguously without gaps.
    if (header.boundary > BLOCK_TOKENS and engine.next_pos != header.boundary - BLOCK_TOKENS) {
        return error.BoundaryMismatch;
    }
    const layout = try computeLayout(engine, header.boundary, header.root_count);
    try engine.target.gpuCompute().waitIdle(engine.target.timeoutMs());

    if (layout.hidden_bytes > 0) {
        const dh = engine.draft_head.?;
        const hidden = dh.hidden_pool_host[0..dh.config.hidden_size];
        const dst = std.mem.sliceAsBytes(hidden);
        @memcpy(dst, bytes[layout.hidden_off .. layout.hidden_off + layout.hidden_bytes]);
        dh.root_top_k_count = header.root_count;
        restoreRootCandidates(engine, bytes[layout.candidates_off .. layout.candidates_off + layout.candidates_bytes]);
        dh.stage_tree_slots_mask = @splat(0);
        dh.clearSharedSparseIndices();
    }
    if (layout.kv_bytes > 0) try decodeDraftKv(engine, header.boundary, bytes[layout.kv_off .. layout.kv_off + layout.kv_bytes]);
    if (layout.idx_bytes > 0) {
        const dh = engine.draft_head.?;
        const delta_rows = @min(@as(usize, BLOCK_TOKENS), @as(usize, dh.kv_ring_cap));
        try decodeRingRows(
            bytes[layout.idx_off .. layout.idx_off + layout.idx_bytes],
            std.mem.sliceAsBytes(dh.qwen4_idx_k_ring_host),
            header.boundary,
            delta_rows,
            dh.kv_ring_cap,
            @as(usize, dh.config.indexer_head_dim) * @sizeOf(f16),
        );
    }
    if (layout.hc_hidden_bytes > 0) {
        const dh = engine.draft_head.?;
        const hc_elems = @as(usize, dh.config.hc_count) * @as(usize, dh.config.hidden_size);
        const dst = std.mem.sliceAsBytes(dh.qwen4_hidden_pool_hc_host[0..hc_elems]);
        @memcpy(dst, bytes[layout.hc_hidden_off .. layout.hc_hidden_off + layout.hc_hidden_bytes]);
    }
    if (layout.dflare_bytes > 0) {
        const ring = layout.ring.?;
        const arena = ringArena(engine) orelse return error.GeometryMismatch;
        const dst = arena[ring.offset .. ring.offset + ring.total_bytes];
        const delta_rows = @min(@as(usize, BLOCK_TOKENS), @as(usize, ring.cap));
        try decodeRingRows(bytes[layout.dflare_off .. layout.dflare_off + layout.dflare_bytes], dst, header.boundary, delta_rows, ring.cap, ring.row_bytes);
        const restored_epoch: u64 = if (header.dflare_epoch == 0) 1 else header.dflare_epoch;
        if (ring.is_m82) {
            if (engine.target.graph.m82) |rt| {
                rt.dflare_ctx_hist_len = header.dflare_len;
                rt.dflare_ctx_hist_epoch = restored_epoch;
            }
        } else {
            engine.target.graph.dflare_ctx_hist_len = header.dflare_len;
            engine.target.graph.dflare_ctx_hist_epoch = restored_epoch;
        }
        syncDFlareTapsFromRing(engine, header.boundary);
    }

    if (engine.draft_head) |dh| {
        dh.seq_len = header.boundary;
        engine.dh_valid_prefix_len = header.boundary;
        // Reflect actual written positions in this restored instance rather than a
        // prior session's high-water mark so SWA DraftHead reuse checks stay exact.
        engine.dh_max_written_seq_len = header.boundary;
        engine.dh_last_shifted_token = header.last_shifted_token;
    }
    if (engine.dflare_proposer) |dfp| {
        dfp.resetDerivedCaches();
    }

    engine.next_pos = header.boundary;
    engine.last_token = header.lookahead;
    engine.last_reused_prefix_tokens = header.boundary;
    engine.has_prefilled = true;
    engine.has_pearl_ready_tree = false;
    engine.pearl_pending_sync_len = 0;
    engine.spec_gate_dh_count = 0;
    engine.spec_gate_dh_start_pos = 0;
    engine.draft_tree.reset(header.lookahead);
    engine.eval_tree.reset(header.lookahead);
}

/// Convenience API for integration/tests that want validate+apply in one call.
pub fn decode(engine: *engine_mod.SpecEngine, bytes: []const u8, expected: Expected) Error!void {
    try validate(engine, bytes, expected);
    try apply(engine, bytes);
}

fn computeLayout(engine: *const engine_mod.SpecEngine, boundary: u32, root_count: u32) Error!Layout {
    if (boundary == 0 or boundary % BLOCK_TOKENS != 0) return error.BoundaryMismatch;
    if (boundary > engine.target.maxSeqLen()) return error.BoundaryMismatch;
    if (root_count > draft_mod.MAX_DRAFT_TOP_K) return error.GeometryMismatch;

    var flags: u32 = 0;
    var hidden_bytes: usize = 0;
    var candidates_bytes: usize = 0;
    var kv_bytes: usize = 0;
    var idx_bytes: usize = 0;
    var hc_hidden_bytes: usize = 0;

    if (engine.draft_head) |dh| {
        flags |= FLAG_HAS_DRAFT;
        if (dh.config.num_hidden_layers == 0 or boundary > dh.max_seq_len) return error.GeometryMismatch;
        hidden_bytes = try mulUsize(@as(usize, dh.config.hidden_size), @sizeOf(f16));
        candidates_bytes = try mulUsize(@as(usize, root_count), CANDIDATE_BYTES);

        if (dh.use_custom_attn) {
            flags |= FLAG_CUSTOM_RING;
            if (dh.kv_ring_cap == 0 or dh.config.effectiveQkHeadDim() == 0 or dh.config.effectiveVHeadDim() == 0) return error.GeometryMismatch;
            const live = @min(@as(usize, BLOCK_TOKENS), @as(usize, dh.kv_ring_cap));
            const row_bytes = try addUsize(
                try mulUsize(@as(usize, dh.config.kvDim()), @sizeOf(f16)),
                try mulUsize(@as(usize, dh.config.vDim()), @sizeOf(f16)),
            );
            kv_bytes = try mulUsize(try mulUsize(@as(usize, dh.config.num_hidden_layers), live), row_bytes);
        } else {
            if (dh.chunk_tokens == 0 or dh.num_chunks == 0 or dh.config.num_key_value_heads == 0 or dh.config.head_dim == 0) return error.GeometryMismatch;
            const end_chunks = (boundary - 1) / dh.chunk_tokens + 1;
            if (end_chunks > dh.num_chunks) return error.GeometryMismatch;
            const rows = try mulUsize(@as(usize, BLOCK_TOKENS), @as(usize, dh.config.num_key_value_heads));
            const per_layer = try mulUsize(try mulUsize(rows, @as(usize, dh.config.head_dim)), 2 * @sizeOf(f16));
            kv_bytes = try mulUsize(per_layer, @as(usize, dh.config.num_hidden_layers));
        }

        if (hasQwen4IdxRing(dh)) {
            flags |= FLAG_HAS_IDX_RING;
            if (dh.kv_ring_cap == 0 or dh.config.indexer_head_dim == 0) return error.GeometryMismatch;
            const expected = try mulUsize(@as(usize, dh.kv_ring_cap), @as(usize, dh.config.indexer_head_dim));
            if (dh.qwen4_idx_k_ring_host.len < expected) return error.GeometryMismatch;
            const live = @min(@as(usize, BLOCK_TOKENS), @as(usize, dh.kv_ring_cap));
            idx_bytes = try mulUsize(live, try mulUsize(@as(usize, dh.config.indexer_head_dim), @sizeOf(f16)));
        }

        if (hasQwen4HcHidden(dh)) {
            flags |= FLAG_HAS_QWEN4_HC_HIDDEN;
            const hc_elems = try mulUsize(@as(usize, dh.config.hc_count), @as(usize, dh.config.hidden_size));
            if (hc_elems == 0 or dh.qwen4_hidden_pool_hc_host.len < hc_elems) return error.GeometryMismatch;
            hc_hidden_bytes = try mulUsize(hc_elems, @sizeOf(f16));
        }
    } else if (root_count != 0) {
        return error.GeometryMismatch;
    }

    const ring = dflareRing(engine);
    var dflare_bytes: usize = 0;
    if (ring) |r| {
        flags |= FLAG_HAS_DFLARE_RING;
        const live = @min(@as(usize, BLOCK_TOKENS), @as(usize, r.cap));
        dflare_bytes = try mulUsize(live, r.row_bytes);
    }

    const hidden_off = HEADER_BYTES;
    const candidates_off = try alignUpUsize(try addUsize(hidden_off, hidden_bytes), SECTION_ALIGN);
    const kv_off = try alignUpUsize(try addUsize(candidates_off, candidates_bytes), SECTION_ALIGN);
    const idx_off = try alignUpUsize(try addUsize(kv_off, kv_bytes), SECTION_ALIGN);
    const hc_hidden_off = try alignUpUsize(try addUsize(idx_off, idx_bytes), SECTION_ALIGN);
    const dflare_off = try alignUpUsize(try addUsize(hc_hidden_off, hc_hidden_bytes), SECTION_ALIGN);
    const end = try addUsize(dflare_off, dflare_bytes);
    const total = try alignUpUsize(end, SECTION_ALIGN);
    if (total > std.math.maxInt(u32)) return error.Overflow;

    return .{
        .total_bytes = total,
        .payload_bytes = try subUsize(total, HEADER_BYTES),
        .flags = flags,
        .hidden_off = hidden_off,
        .hidden_bytes = hidden_bytes,
        .candidates_off = candidates_off,
        .candidates_bytes = candidates_bytes,
        .kv_off = kv_off,
        .kv_bytes = kv_bytes,
        .idx_off = idx_off,
        .idx_bytes = idx_bytes,
        .hc_hidden_off = hc_hidden_off,
        .hc_hidden_bytes = hc_hidden_bytes,
        .dflare_off = dflare_off,
        .dflare_bytes = dflare_bytes,
        .ring = ring,
    };
}

fn validateEncodeState(engine: *const engine_mod.SpecEngine, boundary: u32, lookahead: u32) Error!void {
    if (engine.next_pos != boundary) return error.InvalidState;
    if (engine.target == .graph and engine.target.graph.seq_len != boundary) return error.InvalidState;
    if (lookahead >= engine.target.vocabSize()) return error.LookaheadMismatch;
    if (engine.last_token != lookahead) return error.LookaheadMismatch;
    if (engine.draft_head) |dh| {
        if (dh.seq_len != boundary) return error.InvalidState;
        if (engine.dh_valid_prefix_len != boundary or engine.dh_max_written_seq_len < engine.dh_valid_prefix_len) return error.InvalidState;
        if (engine.dh_last_shifted_token != lookahead) return error.LookaheadMismatch;
    }
    if (dflareRing(engine)) |ring| {
        if (ring.len != boundary) return error.InvalidState;
    }
}

fn writeTargetGeometry(engine: *const engine_mod.SpecEngine, out: []u8) void {
    writeU32(out, OFF_TARGET_VOCAB, engine.target.vocabSize());
    writeU32(out, OFF_TARGET_HIDDEN, engine.target.hiddenSize());
    writeU32(out, OFF_TARGET_LAYERS, engine.target.numHiddenLayers());
}

fn writeDraftGeometry(engine: *const engine_mod.SpecEngine, layout: Layout, out: []u8) void {
    var layers: u32 = 0;
    var ring_cap: u32 = 0;
    var chunk_tokens: u32 = 0;
    var num_chunks: u32 = 0;
    var kv_heads: u32 = 0;
    var qk_head_dim: u32 = 0;
    var v_head_dim: u32 = 0;
    var max_tree_slots: u32 = 0;
    var max_seq_len: u32 = 0;
    var idx_ring_cap: u32 = 0;
    var idx_head_dim: u32 = 0;
    var seq_len: u32 = 0;
    var valid_len: u32 = 0;
    var max_written: u32 = 0;
    var last_shifted: u32 = 0;
    var root_count: u32 = 0;

    if (engine.draft_head) |dh| {
        layers = dh.config.num_hidden_layers;
        max_tree_slots = dh.max_tree_slots;
        max_seq_len = dh.max_seq_len;
        seq_len = dh.seq_len;
        valid_len = engine.dh_valid_prefix_len;
        max_written = engine.dh_max_written_seq_len;
        last_shifted = engine.dh_last_shifted_token;
        root_count = dh.root_top_k_count;
        if (dh.use_custom_attn) {
            ring_cap = dh.kv_ring_cap;
            kv_heads = dh.config.effectiveKvHeads();
            qk_head_dim = dh.config.effectiveQkHeadDim();
            v_head_dim = dh.config.effectiveVHeadDim();
        } else {
            chunk_tokens = dh.chunk_tokens;
            num_chunks = dh.num_chunks;
            kv_heads = dh.config.num_key_value_heads;
            qk_head_dim = dh.config.head_dim;
            v_head_dim = dh.config.head_dim;
        }
        if (hasQwen4IdxRing(dh)) {
            idx_ring_cap = dh.kv_ring_cap;
            idx_head_dim = dh.config.indexer_head_dim;
        }
    }

    writeU32(out, OFF_DRAFT_LAYERS, layers);
    writeU32(out, OFF_KV_RING_CAP, ring_cap);
    writeU32(out, OFF_CHUNK_TOKENS, chunk_tokens);
    writeU32(out, OFF_NUM_CHUNKS, num_chunks);
    writeU32(out, OFF_KV_HEADS, kv_heads);
    writeU32(out, OFF_QK_HEAD_DIM, qk_head_dim);
    writeU32(out, OFF_V_HEAD_DIM, v_head_dim);
    writeU32(out, OFF_MAX_TREE_SLOTS, max_tree_slots);
    writeU32(out, OFF_MAX_SEQ_LEN, max_seq_len);
    writeU32(out, OFF_IDX_RING_CAP, idx_ring_cap);
    writeU32(out, OFF_IDX_HEAD_DIM, idx_head_dim);
    writeU32(out, OFF_DRAFT_SEQ_LEN, seq_len);
    writeU32(out, OFF_VALID_PREFIX_LEN, valid_len);
    writeU32(out, OFF_MAX_WRITTEN_LEN, max_written);
    writeU32(out, OFF_LAST_SHIFTED_TOKEN, last_shifted);
    writeU32(out, OFF_ROOT_COUNT, root_count);
    writeU32(out, OFF_HIDDEN_BYTES, @intCast(layout.hidden_bytes));
    writeU32(out, OFF_KV_BYTES, @intCast(layout.kv_bytes));
    writeU32(out, OFF_IDX_BYTES, @intCast(layout.idx_bytes));
    writeU32(out, OFF_HC_HIDDEN_BYTES, @intCast(layout.hc_hidden_bytes));
}

fn writeRingGeometry(layout: Layout, out: []u8) void {
    if (layout.ring) |r| {
        writeU32(out, OFF_DFLARE_CAP, r.cap);
        writeU32(out, OFF_DFLARE_TAPS, r.taps);
        writeU32(out, OFF_DFLARE_HIDDEN, r.hidden);
        writeU32(out, OFF_DFLARE_LEN, r.len);
        writeU32(out, OFF_DFLARE_CURSOR, r.cursor);
        writeU64(out, OFF_DFLARE_EPOCH, r.epoch);
        writeU32(out, OFF_DFLARE_BYTES, @intCast(layout.dflare_bytes));
    }
}

fn parseHeader(bytes: []const u8) Error!Header {
    if (bytes.len < HEADER_BYTES) return error.InvalidHeader;
    if (!std.mem.eql(u8, bytes[0..MAGIC.len], &MAGIC)) return error.InvalidHeader;
    if (readU32(bytes, OFF_VERSION) != VERSION or readU32(bytes, OFF_HEADER_BYTES) != HEADER_BYTES) return error.InvalidHeader;
    var header_copy: [HEADER_BYTES]u8 = undefined;
    @memcpy(&header_copy, bytes[0..HEADER_BYTES]);
    writeU32(&header_copy, OFF_HEADER_CRC, 0);
    if (headerCrc(&header_copy) != readU32(bytes, OFF_HEADER_CRC)) return error.ChecksumMismatch;

    const total = readU32(bytes, OFF_TOTAL_BYTES);
    const payload = readU32(bytes, OFF_PAYLOAD_BYTES);
    if (total != bytes.len or payload != bytes.len - HEADER_BYTES) return error.InvalidHeader;
    if (amf.crc32(bytes[HEADER_BYTES..]) != readU32(bytes, OFF_PAYLOAD_CRC)) return error.ChecksumMismatch;
    const flags = readU32(bytes, OFF_FLAGS);
    if (flags & ~KNOWN_FLAGS != 0) return error.InvalidHeader;
    const mode = std.enums.fromInt(draft_mod.DraftMode, bytes[OFF_MODE]) orelse return error.InvalidHeader;

    return .{
        .total_bytes = total,
        .payload_bytes = payload,
        .flags = flags,
        .mode = mode,
        .boundary = readU32(bytes, OFF_BOUNDARY),
        .next_pos = readU32(bytes, OFF_NEXT_POS),
        .mrope_next_pos = readU32(bytes, OFF_MROPE),
        .lookahead = readU32(bytes, OFF_LOOKAHEAD),
        .target_fp = readU64(bytes, OFF_TARGET_FP),
        .draft_fp = readU64(bytes, OFF_DRAFT_FP),
        .target_vocab = readU32(bytes, OFF_TARGET_VOCAB),
        .target_hidden = readU32(bytes, OFF_TARGET_HIDDEN),
        .target_layers = readU32(bytes, OFF_TARGET_LAYERS),
        .draft_layers = readU32(bytes, OFF_DRAFT_LAYERS),
        .kv_ring_cap = readU32(bytes, OFF_KV_RING_CAP),
        .chunk_tokens = readU32(bytes, OFF_CHUNK_TOKENS),
        .num_chunks = readU32(bytes, OFF_NUM_CHUNKS),
        .kv_heads = readU32(bytes, OFF_KV_HEADS),
        .qk_head_dim = readU32(bytes, OFF_QK_HEAD_DIM),
        .v_head_dim = readU32(bytes, OFF_V_HEAD_DIM),
        .max_tree_slots = readU32(bytes, OFF_MAX_TREE_SLOTS),
        .max_seq_len = readU32(bytes, OFF_MAX_SEQ_LEN),
        .idx_ring_cap = readU32(bytes, OFF_IDX_RING_CAP),
        .idx_head_dim = readU32(bytes, OFF_IDX_HEAD_DIM),
        .draft_seq_len = readU32(bytes, OFF_DRAFT_SEQ_LEN),
        .valid_prefix_len = readU32(bytes, OFF_VALID_PREFIX_LEN),
        .max_written_len = readU32(bytes, OFF_MAX_WRITTEN_LEN),
        .last_shifted_token = readU32(bytes, OFF_LAST_SHIFTED_TOKEN),
        .root_count = readU32(bytes, OFF_ROOT_COUNT),
        .hidden_bytes = readU32(bytes, OFF_HIDDEN_BYTES),
        .kv_bytes = readU32(bytes, OFF_KV_BYTES),
        .idx_bytes = readU32(bytes, OFF_IDX_BYTES),
        .hc_hidden_bytes = readU32(bytes, OFF_HC_HIDDEN_BYTES),
        .dflare_cap = readU32(bytes, OFF_DFLARE_CAP),
        .dflare_taps = readU32(bytes, OFF_DFLARE_TAPS),
        .dflare_hidden = readU32(bytes, OFF_DFLARE_HIDDEN),
        .dflare_len = readU32(bytes, OFF_DFLARE_LEN),
        .dflare_cursor = readU32(bytes, OFF_DFLARE_CURSOR),
        .dflare_epoch = readU64(bytes, OFF_DFLARE_EPOCH),
        .dflare_bytes = readU32(bytes, OFF_DFLARE_BYTES),
    };
}

fn validateParsed(engine: *engine_mod.SpecEngine, bytes: []const u8, header: Header) Error!void {
    if (header.boundary == 0 or header.boundary % BLOCK_TOKENS != 0) return error.BoundaryMismatch;
    if (header.next_pos != header.boundary) return error.GeometryMismatch;
    if (header.lookahead >= engine.target.vocabSize()) return error.LookaheadMismatch;
    if (header.mode != engine.config.mode) return error.GeometryMismatch;
    if (header.target_fp != targetFingerprint(engine) or header.draft_fp != draftFingerprint(engine)) return error.FingerprintMismatch;
    if (header.target_vocab != engine.target.vocabSize() or
        header.target_hidden != engine.target.hiddenSize() or
        header.target_layers != engine.target.numHiddenLayers())
    {
        return error.GeometryMismatch;
    }

    const layout = try computeLayout(engine, header.boundary, header.root_count);
    if (header.total_bytes != layout.total_bytes or header.payload_bytes != layout.payload_bytes or header.flags != layout.flags) return error.GeometryMismatch;
    if (header.hidden_bytes != layout.hidden_bytes or
        header.kv_bytes != layout.kv_bytes or
        header.idx_bytes != layout.idx_bytes or
        header.hc_hidden_bytes != layout.hc_hidden_bytes or
        header.dflare_bytes != layout.dflare_bytes)
    {
        return error.GeometryMismatch;
    }
    try validateDraftHeader(engine, header);
    try validateRingHeader(header, layout.ring);

    if (layout.hidden_bytes > 0) {
        if (header.root_count > draft_mod.MAX_DRAFT_TOP_K) return error.GeometryMismatch;
        const candidates = bytes[layout.candidates_off .. layout.candidates_off + layout.candidates_bytes];
        for (0..header.root_count) |i| {
            const off = i * CANDIDATE_BYTES;
            if (readU32(candidates, off) >= engine.target.vocabSize()) return error.GeometryMismatch;
            if (!std.math.isFinite(@as(f32, @bitCast(readU32(candidates, off + 4))))) return error.GeometryMismatch;
            if (!std.math.isFinite(@as(f32, @bitCast(readU32(candidates, off + 8))))) return error.GeometryMismatch;
        }
    } else if (header.root_count != 0) {
        return error.GeometryMismatch;
    }
}

fn validateDraftHeader(engine: *engine_mod.SpecEngine, header: Header) Error!void {
    const dh = engine.draft_head orelse {
        const draft_flags = FLAG_HAS_DRAFT | FLAG_CUSTOM_RING | FLAG_HAS_IDX_RING | FLAG_HAS_QWEN4_HC_HIDDEN;
        if (header.flags & draft_flags != 0) return error.GeometryMismatch;
        if (header.draft_layers != 0 or header.draft_seq_len != 0 or header.hidden_bytes != 0 or header.kv_bytes != 0 or header.idx_bytes != 0 or header.hc_hidden_bytes != 0) return error.GeometryMismatch;
        return;
    };
    if (header.flags & FLAG_HAS_DRAFT == 0) return error.GeometryMismatch;
    if (header.draft_layers != dh.config.num_hidden_layers or
        header.max_tree_slots != dh.max_tree_slots or
        header.max_seq_len != dh.max_seq_len or
        header.draft_seq_len != header.boundary or
        header.valid_prefix_len != header.boundary or
        header.max_written_len < header.valid_prefix_len or
        header.max_written_len > dh.max_seq_len)
    {
        return error.GeometryMismatch;
    }
    const want_idx = hasQwen4IdxRing(dh);
    const want_hc = hasQwen4HcHidden(dh);
    if ((header.flags & FLAG_CUSTOM_RING != 0) != dh.use_custom_attn) return error.GeometryMismatch;
    if ((header.flags & FLAG_HAS_IDX_RING != 0) != want_idx) return error.GeometryMismatch;
    if ((header.flags & FLAG_HAS_QWEN4_HC_HIDDEN != 0) != want_hc) return error.GeometryMismatch;
    if (header.last_shifted_token != header.lookahead or header.last_shifted_token >= engine.target.vocabSize()) return error.LookaheadMismatch;
    if (dh.use_custom_attn) {
        if (header.kv_ring_cap != dh.kv_ring_cap or
            header.kv_heads != dh.config.effectiveKvHeads() or
            header.qk_head_dim != dh.config.effectiveQkHeadDim() or
            header.v_head_dim != dh.config.effectiveVHeadDim())
        {
            return error.GeometryMismatch;
        }
    } else if (header.chunk_tokens != dh.chunk_tokens or
        header.num_chunks != dh.num_chunks or
        header.kv_heads != dh.config.num_key_value_heads or
        header.qk_head_dim != dh.config.head_dim or
        header.v_head_dim != dh.config.head_dim)
    {
        return error.GeometryMismatch;
    }
    if (want_idx) {
        if (header.idx_ring_cap != dh.kv_ring_cap or header.idx_head_dim != dh.config.indexer_head_dim) return error.GeometryMismatch;
    } else if (header.idx_ring_cap != 0 or header.idx_head_dim != 0 or header.idx_bytes != 0) {
        return error.GeometryMismatch;
    }
    if (want_hc) {
        const hc_elems = try mulUsize(@as(usize, dh.config.hc_count), @as(usize, dh.config.hidden_size));
        const want_hc_bytes = try mulUsize(hc_elems, @sizeOf(f16));
        if (header.hc_hidden_bytes != want_hc_bytes) return error.GeometryMismatch;
    } else if (header.hc_hidden_bytes != 0) {
        return error.GeometryMismatch;
    }
}

fn validateRingHeader(header: Header, ring: ?DFlareRing) Error!void {
    if (ring) |r| {
        if (header.flags & FLAG_HAS_DFLARE_RING == 0) return error.GeometryMismatch;
        if (header.dflare_cap != r.cap or
            header.dflare_taps != r.taps or
            header.dflare_hidden != r.hidden)
        {
            return error.GeometryMismatch;
        }
        if (header.dflare_len != header.boundary or header.dflare_cursor != header.dflare_len % header.dflare_cap) return error.GeometryMismatch;
    } else if (header.flags & FLAG_HAS_DFLARE_RING != 0 or
        header.dflare_cap != 0 or
        header.dflare_taps != 0 or
        header.dflare_hidden != 0 or
        header.dflare_len != 0 or
        header.dflare_cursor != 0 or
        header.dflare_epoch != 0 or
        header.dflare_bytes != 0)
    {
        return error.GeometryMismatch;
    }
}

fn dflareRing(engine: *const engine_mod.SpecEngine) ?DFlareRing {
    if (engine.dflare_proposer == null) return null;
    const g = switch (engine.target) {
        .qwen3 => return null,
        .graph => |model| model,
    };
    if (g.m82) |rt| {
        if (!rt.hasDFlareCtxHistory()) return null;
        const offset = std.math.cast(usize, rt.dflare_ctx_hist_off) orelse return null;
        const row_bytes = mulUsize(mulUsize(@as(usize, rt.dflare_ctx_hist_taps), @as(usize, rt.dflare_ctx_hist_hidden)) catch return null, @sizeOf(f16)) catch return null;
        const total_bytes = mulUsize(@as(usize, rt.dflare_ctx_hist_cap), row_bytes) catch return null;
        const end = addUsize(offset, total_bytes) catch return null;
        if (offset == 0 or row_bytes == 0 or total_bytes == 0 or end > rt.arena.bytes().len) return null;
        return .{
            .cap = rt.dflare_ctx_hist_cap,
            .taps = rt.dflare_ctx_hist_taps,
            .hidden = rt.dflare_ctx_hist_hidden,
            .len = rt.dflare_ctx_hist_len,
            .cursor = rt.dflare_ctx_hist_len % rt.dflare_ctx_hist_cap,
            .epoch = rt.dflare_ctx_hist_epoch,
            .offset = offset,
            .row_bytes = row_bytes,
            .total_bytes = total_bytes,
            .is_m82 = true,
        };
    }
    if (!g.hasDFlareCtxHistory()) return null;
    const offset = std.math.cast(usize, g.dflare_ctx_hist_off) orelse return null;
    const row_bytes = mulUsize(mulUsize(@as(usize, g.dflare_tap_count), @as(usize, g.config.hidden_size)) catch return null, @sizeOf(f16)) catch return null;
    const total_bytes = mulUsize(@as(usize, g.dflare_ctx_hist_cap), row_bytes) catch return null;
    const end = addUsize(offset, total_bytes) catch return null;
    if (offset == 0 or row_bytes == 0 or total_bytes == 0 or end > g.scratch_arena.bytes().len) return null;
    return .{
        .cap = g.dflare_ctx_hist_cap,
        .taps = @intCast(g.dflare_tap_count),
        .hidden = g.config.hidden_size,
        .len = g.dflare_ctx_hist_len,
        .cursor = g.dflare_ctx_hist_len % g.dflare_ctx_hist_cap,
        .epoch = g.dflare_ctx_hist_epoch,
        .offset = offset,
        .row_bytes = row_bytes,
        .total_bytes = total_bytes,
        .is_m82 = false,
    };
}

fn ringArena(engine: *engine_mod.SpecEngine) ?[]u8 {
    return switch (engine.target) {
        .qwen3 => null,
        .graph => |g| if (g.m82) |rt| rt.arena.bytes() else g.scratch_arena.bytes(),
    };
}

fn mropeNextPos(engine: *const engine_mod.SpecEngine) u32 {
    return switch (engine.target) {
        .qwen3 => engine.next_pos,
        .graph => |g| g.mrope_next_pos,
    };
}

fn targetFingerprint(engine: *const engine_mod.SpecEngine) u64 {
    var h = std.hash.Wyhash.init(0x414D_5344_5452_47);
    hashU32(&h, engine.target.vocabSize());
    hashU32(&h, engine.target.hiddenSize());
    hashU32(&h, engine.target.numHiddenLayers());
    hashU32(&h, engine.target.maxSeqLen());
    hashU32(&h, engine.target.maxTreeNodes());
    hashU32(&h, @intFromBool(engine.target == .graph));
    if (engine.target == .graph) {
        hashU32(&h, @intFromBool(engine.target.graph.m82 != null));
        if (dflareRing(engine)) |ring| {
            hashU32(&h, ring.cap);
            hashU32(&h, ring.taps);
            hashU32(&h, ring.hidden);
        }
    }
    return h.final();
}

fn draftFingerprint(engine: *const engine_mod.SpecEngine) u64 {
    var h = std.hash.Wyhash.init(0x414D_5344_4452_46);
    hashU32(&h, @backingInt(engine.config.mode));
    hashU32(&h, engine.config.top_k_per_node);
    hashU32(&h, engine.config.max_draft_depth);
    if (engine.draft_head) |dh| {
        const cfg = dh.config;
        hashU32(&h, @backingInt(cfg.format));
        hashU32(&h, @backingInt(cfg.mtp_arch));
        hashU32(&h, cfg.vocab_size);
        hashU32(&h, cfg.draft_vocab_size);
        hashU32(&h, cfg.hidden_size);
        hashU32(&h, cfg.target_hidden_size);
        hashU32(&h, cfg.num_hidden_layers);
        hashU32(&h, cfg.num_attention_heads);
        hashU32(&h, cfg.num_key_value_heads);
        hashU32(&h, cfg.head_dim);
        hashU32(&h, cfg.v_head_dim);
        hashU32(&h, cfg.rope_dim);
        hashU32(&h, cfg.q_lora_rank);
        hashU32(&h, cfg.kv_lora_rank);
        hashU32(&h, cfg.qk_nope_head_dim);
        hashU32(&h, cfg.qk_rope_head_dim);
        hashU32(&h, cfg.sliding_window);
        hashU32(&h, cfg.indexer_head_dim);
        hashU32(&h, cfg.indexer_compress_ratio);
        hashU32(&h, cfg.indexer_budget);
        hashU32(&h, cfg.hc_count);
        hashU32(&h, cfg.hc_lowrank);
        hashU32(&h, @intFromBool(cfg.mtp_chained));
        hashU32(&h, @intFromBool(cfg.index_share_for_mtp_iteration));
        hashU32(&h, @intFromBool(dh.use_custom_attn));
        hashU32(&h, dh.kv_ring_cap);
        hashU32(&h, dh.chunk_tokens);
        hashU32(&h, dh.num_chunks);
        hashU32(&h, dh.max_tree_slots);
        hashU32(&h, dh.max_seq_len);
    }
    if (engine.dflare_proposer) |dfp| {
        const cfg = dfp.config;
        hashU32(&h, @backingInt(cfg.variant));
        hashU32(&h, cfg.num_layers);
        hashU32(&h, cfg.block_size);
        hashU32(&h, cfg.top_k_per_pos);
        hashU32(&h, cfg.max_tree_nodes);
        hashU32(&h, cfg.hidden_size);
        hashU32(&h, cfg.intermediate_size);
        hashU32(&h, cfg.num_attention_heads);
        hashU32(&h, cfg.num_key_value_heads);
        hashU32(&h, cfg.head_dim);
        hashU32(&h, cfg.vocab_size);
        hashU32(&h, cfg.markov_rank);
        hashU32(&h, cfg.num_target_taps);
        h.update(std.mem.sliceAsBytes(cfg.target_layer_ids[0..cfg.num_target_taps]));
        hashU32(&h, cfg.rope_dim);
        hashU32(&h, cfg.sliding_window);
        hashU32(&h, cfg.dflash_version);
        hashU32(&h, cfg.conv_kernel_size);
        hashU32(&h, cfg.conv_group_size);
        hashU32(&h, @intFromBool(cfg.use_hc));
        hashU32(&h, cfg.hc_count);
        hashU32(&h, cfg.hc_lowrank);
        hashU32(&h, @intFromBool(cfg.is_dmtp));
        hashU32(&h, @intFromBool(cfg.mtp_t1_residual));
        hashU32(&h, cfg.mtp_t1_residual_rank);
        hashU32(&h, cfg.scored_query_start);
        hashU32(&h, cfg.scored_query_count);
        hashU32(&h, cfg.selector_rank);
        hashU32(&h, cfg.selector_top_k);
        hashU32(&h, @bitCast(cfg.rms_eps));
        hashU32(&h, @bitCast(cfg.attention_value_scale));
        hashU32(&h, @bitCast(cfg.final_logit_softcapping));
        hashU32(&h, @bitCast(cfg.output_multiplier));
    }
    if (engine.dfly2_proposer) |df2| {
        const cfg = df2.config;
        hashU32(&h, cfg.num_layers);
        hashU32(&h, cfg.block_size);
        hashU32(&h, cfg.top_k_per_pos);
        hashU32(&h, cfg.max_tree_nodes);
        hashU32(&h, cfg.hidden_size);
        hashU32(&h, cfg.intermediate_size);
        hashU32(&h, cfg.num_attention_heads);
        hashU32(&h, cfg.num_key_value_heads);
        hashU32(&h, cfg.head_dim);
        hashU32(&h, cfg.vocab_size);
        hashU32(&h, cfg.num_target_kv_layers);
        hashU32(&h, cfg.max_target_kv_len);
        hashU32(&h, @bitCast(cfg.confidence_threshold));
        hashU32(&h, cfg.min_draft_steps);
    }
    return h.final();
}

fn hashU32(h: *std.hash.Wyhash, value: u32) void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, value, .little);
    h.update(&buf);
}

fn encodeStridedKvTileRows(
    src_bytes: []const u8,
    bytes_per_row: usize,
    num_kv_heads: u32,
    chunk_tokens: u32,
    start_tok_in_chunk: usize,
    live_tokens: usize,
    row_bytes: usize,
    dst: []u8,
) Error!usize {
    if (bytes_per_row < row_bytes) return error.GeometryMismatch;
    if (start_tok_in_chunk + live_tokens > chunk_tokens) return error.GeometryMismatch;
    const needed = try mulUsize(try mulUsize(@as(usize, num_kv_heads), live_tokens), row_bytes);
    if (dst.len < needed) return error.BufferTooSmall;
    var dst_off: usize = 0;
    for (0..num_kv_heads) |head| {
        for (start_tok_in_chunk..start_tok_in_chunk + live_tokens) |tok_in_chunk| {
            const row = head * @as(usize, chunk_tokens) + tok_in_chunk;
            const src_off = try mulUsize(row, bytes_per_row);
            const src_end = try addUsize(src_off, row_bytes);
            if (src_end > src_bytes.len) return error.BufferTooSmall;
            @memcpy(dst[dst_off .. dst_off + row_bytes], src_bytes[src_off..src_end]);
            dst_off += row_bytes;
        }
    }
    return dst_off;
}

fn decodeStridedKvTileRows(
    src: []const u8,
    dst_bytes: []u8,
    bytes_per_row: usize,
    num_kv_heads: u32,
    chunk_tokens: u32,
    start_tok_in_chunk: usize,
    live_tokens: usize,
    row_bytes: usize,
) Error!usize {
    if (bytes_per_row < row_bytes) return error.GeometryMismatch;
    if (start_tok_in_chunk + live_tokens > chunk_tokens) return error.GeometryMismatch;
    const needed = try mulUsize(try mulUsize(@as(usize, num_kv_heads), live_tokens), row_bytes);
    if (src.len < needed) return error.BufferTooSmall;
    var src_off: usize = 0;
    for (0..num_kv_heads) |head| {
        for (start_tok_in_chunk..start_tok_in_chunk + live_tokens) |tok_in_chunk| {
            const row = head * @as(usize, chunk_tokens) + tok_in_chunk;
            const dst_off = try mulUsize(row, bytes_per_row);
            const dst_end = try addUsize(dst_off, row_bytes);
            if (dst_end > dst_bytes.len) return error.BufferTooSmall;
            @memcpy(dst_bytes[dst_off..dst_end], src[src_off .. src_off + row_bytes]);
            src_off += row_bytes;
        }
    }
    return src_off;
}

fn encodeDraftKv(engine: *engine_mod.SpecEngine, boundary: u32, out: []u8) Error!void {
    const dh = engine.draft_head.?;
    if (dh.use_custom_attn) {
        const arena = dh.scratch_arena.bytes();
        const k_off = try checkedOffset(dh.kv_ring_k_bind.offset, arena.len);
        const v_off = try checkedOffset(dh.kv_ring_v_bind.offset, arena.len);
        const k_row = try mulUsize(@as(usize, dh.config.kvDim()), @sizeOf(f16));
        const v_row = try mulUsize(@as(usize, dh.config.vDim()), @sizeOf(f16));
        const layer_k_bytes = try mulUsize(@as(usize, dh.kv_ring_cap), k_row);
        const layer_v_bytes = try mulUsize(@as(usize, dh.kv_ring_cap), v_row);
        const live = @min(@as(usize, BLOCK_TOKENS), @as(usize, dh.kv_ring_cap));
        const k_live_bytes = try mulUsize(live, k_row);
        const v_live_bytes = try mulUsize(live, v_row);
        var dst_off: usize = 0;
        for (0..dh.config.num_hidden_layers) |layer| {
            const k_base = try addUsize(k_off, try mulUsize(layer, layer_k_bytes));
            const v_base = try addUsize(v_off, try mulUsize(layer, layer_v_bytes));
            if (try addUsize(k_base, layer_k_bytes) > arena.len or try addUsize(v_base, layer_v_bytes) > arena.len) return error.BufferTooSmall;
            try encodeRingRows(arena[k_base .. k_base + layer_k_bytes], out[dst_off .. dst_off + k_live_bytes], boundary, live, dh.kv_ring_cap, k_row);
            dst_off += k_live_bytes;
            try encodeRingRows(arena[v_base .. v_base + layer_v_bytes], out[dst_off .. dst_off + v_live_bytes], boundary, live, dh.kv_ring_cap, v_row);
            dst_off += v_live_bytes;
        }
        if (dst_off != out.len) return error.GeometryMismatch;
        return;
    }

    var dst_off: usize = 0;
    const b_start: usize = @as(usize, boundary) - @as(usize, BLOCK_TOKENS);
    const b_end: usize = @as(usize, boundary);
    const start_chunk = b_start / dh.chunk_tokens;
    const end_chunk = (b_end - 1) / dh.chunk_tokens + 1;
    for (0..dh.config.num_hidden_layers) |layer| {
        for (start_chunk..end_chunk) |chunk| {
            const chunk_start = chunk * @as(usize, dh.chunk_tokens);
            const chunk_end = chunk_start + @as(usize, dh.chunk_tokens);
            const tok_lo = @max(b_start, chunk_start) - chunk_start;
            const tok_hi = @min(b_end, chunk_end) - chunk_start;
            const live_tokens = tok_hi - tok_lo;
            const tile_base = (layer * @as(usize, dh.num_chunks) + chunk) * 2;
            const k_info = try dh.kv_tiles[tile_base].info();
            const v_info = try dh.kv_tiles[tile_base + 1].info();
            if (k_info.rowF16() != dh.config.head_dim or v_info.rowF16() != dh.config.head_dim or
                k_info.rows() != dh.config.num_key_value_heads * dh.chunk_tokens or
                v_info.rows() != dh.config.num_key_value_heads * dh.chunk_tokens)
            {
                return error.GeometryMismatch;
            }
            const row_bytes = @as(usize, k_info.rowF16()) * @sizeOf(f16);
            var k_guard = try dh.kv_tiles[tile_base].lock(true);
            defer k_guard.release();
            var v_guard = try dh.kv_tiles[tile_base + 1].lock(true);
            defer v_guard.release();
            if (k_guard.bytes_per_row < row_bytes or v_guard.bytes_per_row < row_bytes) return error.GeometryMismatch;
            dst_off += try encodeStridedKvTileRows(
                k_guard.bytes,
                k_guard.bytes_per_row,
                dh.config.num_key_value_heads,
                dh.chunk_tokens,
                tok_lo,
                live_tokens,
                row_bytes,
                out[dst_off..],
            );
            dst_off += try encodeStridedKvTileRows(
                v_guard.bytes,
                v_guard.bytes_per_row,
                dh.config.num_key_value_heads,
                dh.chunk_tokens,
                tok_lo,
                live_tokens,
                row_bytes,
                out[dst_off..],
            );
        }
    }
    if (dst_off != out.len) return error.GeometryMismatch;
}

fn decodeDraftKv(engine: *engine_mod.SpecEngine, boundary: u32, bytes: []const u8) Error!void {
    const dh = engine.draft_head.?;
    if (dh.use_custom_attn) {
        const arena = dh.scratch_arena.bytes();
        const k_off = try checkedOffset(dh.kv_ring_k_bind.offset, arena.len);
        const v_off = try checkedOffset(dh.kv_ring_v_bind.offset, arena.len);
        const k_row = try mulUsize(@as(usize, dh.config.kvDim()), @sizeOf(f16));
        const v_row = try mulUsize(@as(usize, dh.config.vDim()), @sizeOf(f16));
        const layer_k_bytes = try mulUsize(@as(usize, dh.kv_ring_cap), k_row);
        const layer_v_bytes = try mulUsize(@as(usize, dh.kv_ring_cap), v_row);
        const live = @min(@as(usize, BLOCK_TOKENS), @as(usize, dh.kv_ring_cap));
        const k_live_bytes = try mulUsize(live, k_row);
        const v_live_bytes = try mulUsize(live, v_row);
        var src_off: usize = 0;
        for (0..dh.config.num_hidden_layers) |layer| {
            const k_base = try addUsize(k_off, try mulUsize(layer, layer_k_bytes));
            const v_base = try addUsize(v_off, try mulUsize(layer, layer_v_bytes));
            if (try addUsize(k_base, layer_k_bytes) > arena.len or try addUsize(v_base, layer_v_bytes) > arena.len) return error.BufferTooSmall;
            try decodeRingRows(bytes[src_off .. src_off + k_live_bytes], arena[k_base .. k_base + layer_k_bytes], boundary, live, dh.kv_ring_cap, k_row);
            src_off += k_live_bytes;
            try decodeRingRows(bytes[src_off .. src_off + v_live_bytes], arena[v_base .. v_base + layer_v_bytes], boundary, live, dh.kv_ring_cap, v_row);
            src_off += v_live_bytes;
        }
        if (src_off != bytes.len) return error.GeometryMismatch;
        return;
    }

    var src_off: usize = 0;
    const b_start: usize = @as(usize, boundary) - @as(usize, BLOCK_TOKENS);
    const b_end: usize = @as(usize, boundary);
    const start_chunk = b_start / dh.chunk_tokens;
    const end_chunk = (b_end - 1) / dh.chunk_tokens + 1;
    for (0..dh.config.num_hidden_layers) |layer| {
        for (start_chunk..end_chunk) |chunk| {
            const chunk_start = chunk * @as(usize, dh.chunk_tokens);
            const chunk_end = chunk_start + @as(usize, dh.chunk_tokens);
            const tok_lo = @max(b_start, chunk_start) - chunk_start;
            const tok_hi = @min(b_end, chunk_end) - chunk_start;
            const live_tokens = tok_hi - tok_lo;
            const tile_base = (layer * @as(usize, dh.num_chunks) + chunk) * 2;
            const k_info = try dh.kv_tiles[tile_base].info();
            const v_info = try dh.kv_tiles[tile_base + 1].info();
            if (k_info.rowF16() != dh.config.head_dim or v_info.rowF16() != dh.config.head_dim or
                k_info.rows() != dh.config.num_key_value_heads * dh.chunk_tokens or
                v_info.rows() != dh.config.num_key_value_heads * dh.chunk_tokens)
            {
                return error.GeometryMismatch;
            }
            const row_bytes = @as(usize, k_info.rowF16()) * @sizeOf(f16);
            var k_guard = try dh.kv_tiles[tile_base].lock(false);
            defer k_guard.release();
            var v_guard = try dh.kv_tiles[tile_base + 1].lock(false);
            defer v_guard.release();
            if (k_guard.bytes_per_row < row_bytes or v_guard.bytes_per_row < row_bytes) return error.GeometryMismatch;
            src_off += try decodeStridedKvTileRows(
                bytes[src_off..],
                k_guard.bytes,
                k_guard.bytes_per_row,
                dh.config.num_key_value_heads,
                dh.chunk_tokens,
                tok_lo,
                live_tokens,
                row_bytes,
            );
            src_off += try decodeStridedKvTileRows(
                bytes[src_off..],
                v_guard.bytes,
                v_guard.bytes_per_row,
                dh.config.num_key_value_heads,
                dh.chunk_tokens,
                tok_lo,
                live_tokens,
                row_bytes,
            );
        }
    }
    if (src_off != bytes.len) return error.GeometryMismatch;
}

fn encodeRingRows(src: []const u8, dst: []u8, seq_len: u32, count: usize, cap: u32, row_bytes: usize) Error!void {
    if (cap == 0 or row_bytes == 0) return error.GeometryMismatch;
    const total = try mulUsize(@as(usize, cap), row_bytes);
    if (src.len < total) return error.BufferTooSmall;
    const live = @min(@as(usize, seq_len), @min(count, @as(usize, cap)));
    const needed = try mulUsize(live, row_bytes);
    if (dst.len < needed) return error.BufferTooSmall;
    const start = @as(usize, seq_len) - live;
    for (0..live) |i| {
        const slot = (start + i) % @as(usize, cap);
        const src_off = try mulUsize(slot, row_bytes);
        const dst_off = try mulUsize(i, row_bytes);
        @memcpy(dst[dst_off .. dst_off + row_bytes], src[src_off .. src_off + row_bytes]);
    }
}

fn decodeRingRows(src: []const u8, dst: []u8, seq_len: u32, count: usize, cap: u32, row_bytes: usize) Error!void {
    if (cap == 0 or row_bytes == 0) return error.GeometryMismatch;
    const total = try mulUsize(@as(usize, cap), row_bytes);
    if (dst.len < total) return error.BufferTooSmall;
    const live = @min(@as(usize, seq_len), @min(count, @as(usize, cap)));
    const needed = try mulUsize(live, row_bytes);
    if (src.len < needed) return error.BufferTooSmall;
    const start = @as(usize, seq_len) - live;
    for (0..live) |i| {
        const slot = (start + i) % @as(usize, cap);
        const src_off = try mulUsize(i, row_bytes);
        const dst_off = try mulUsize(slot, row_bytes);
        @memcpy(dst[dst_off .. dst_off + row_bytes], src[src_off .. src_off + row_bytes]);
    }
}

fn writeRootCandidates(engine: *const engine_mod.SpecEngine, out: []u8) void {
    const dh = engine.draft_head.?;
    for (dh.root_candidates[0..dh.root_top_k_count], 0..) |candidate, i| {
        const off = i * CANDIDATE_BYTES;
        writeU32(out, off, candidate.token_id);
        writeU32(out, off + 4, @bitCast(candidate.prob));
        writeU32(out, off + 8, @bitCast(candidate.log_prob));
    }
}

fn restoreRootCandidates(engine: *engine_mod.SpecEngine, bytes: []const u8) void {
    const dh = engine.draft_head.?;
    for (0..dh.root_top_k_count) |i| {
        const off = i * CANDIDATE_BYTES;
        dh.root_candidates[i] = .{
            .token_id = readU32(bytes, off),
            .prob = @bitCast(readU32(bytes, off + 4)),
            .log_prob = @bitCast(readU32(bytes, off + 8)),
            ._pad = 0,
        };
    }
}

fn syncDFlareTapsFromRing(engine: *engine_mod.SpecEngine, boundary: u32) void {
    if (boundary == 0) return;
    const g = engine.target.graph;
    if (g.m82) |rt| {
        if (rt.dflare_tap_count == 0 or rt.dflare_taps_gpu_off == 0 or !rt.hasDFlareCtxHistory()) return;
        const h: usize = rt.dflare_ctx_hist_hidden;
        const taps: usize = @min(@as(usize, rt.dflare_tap_count), @as(usize, rt.dflare_ctx_hist_taps));
        const stride: usize = @as(usize, rt.max_tree_nodes) * h;
        const arena = rt.arena.bytes();
        const ring_off = std.math.cast(usize, rt.dflare_ctx_hist_off) orelse return;
        const taps_off = std.math.cast(usize, rt.dflare_taps_gpu_off) orelse return;
        const slot: usize = @as(usize, (boundary - 1) % rt.dflare_ctx_hist_cap);
        for (0..taps) |ti| {
            const src_off = ring_off + (slot * @as(usize, rt.dflare_ctx_hist_taps) + ti) * h * @sizeOf(f16);
            const dst_off = taps_off + ti * stride * @sizeOf(f16);
            if (src_off + h * @sizeOf(f16) > arena.len or dst_off + h * @sizeOf(f16) > arena.len) return;
            @memcpy(arena[dst_off .. dst_off + h * @sizeOf(f16)], arena[src_off .. src_off + h * @sizeOf(f16)]);
            rt.dflare_tap_gpu_binds[ti] = .{ .buffer = rt.buf, .offset = @intCast(dst_off) };
            if (rt.dflare_tap_storage.len >= (ti + 1) * stride) {
                const src_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, arena[src_off .. src_off + h * @sizeOf(f16)]));
                const dst_f32 = rt.dflare_tap_storage[ti * stride ..][0..h];
                for (src_f16, dst_f32) |value, *out| out.* = @floatCast(value);
                rt.dflare_tap_slices[ti] = dst_f32;
            }
        }
        return;
    }
    g.syncDFlareTapsFromRingPos(boundary - 1);
}

fn headerCrc(header: []const u8) u32 {
    return amf.crc32(header);
}

fn writeU32(out: []u8, offset: usize, value: u32) void {
    std.mem.writeInt(u32, out[offset..][0..4], value, .little);
}

fn readU32(bytes: []const u8, offset: usize) u32 {
    return std.mem.readInt(u32, bytes[offset..][0..4], .little);
}

fn writeU64(out: []u8, offset: usize, value: u64) void {
    std.mem.writeInt(u64, out[offset..][0..8], value, .little);
}

fn readU64(bytes: []const u8, offset: usize) u64 {
    return std.mem.readInt(u64, bytes[offset..][0..8], .little);
}

fn checkedOffset(offset: u64, len: usize) Error!usize {
    const value = std.math.cast(usize, offset) orelse return error.Overflow;
    if (value > len) return error.BufferTooSmall;
    return value;
}

fn addUsize(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch error.Overflow;
}

fn subUsize(a: usize, b: usize) Error!usize {
    return std.math.sub(usize, a, b) catch error.Overflow;
}

fn mulUsize(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

fn alignUpUsize(value: usize, alignment: usize) Error!usize {
    const padded = addUsize(value, alignment - 1) catch return error.Overflow;
    return padded - padded % alignment;
}

test "M9.25 spec serial disk custom ring wrap round-trips live logical rows" {
    const cap: u32 = 4;
    const row_bytes: usize = 8;
    const src_len: usize = @as(usize, cap) * row_bytes;
    var src: [src_len]u8 = undefined;
    for (&src, 0..) |*byte, i| byte.* = @intCast(i);
    var linear: [src_len]u8 = undefined;
    var dst: [src_len]u8 = @splat(0);

    try encodeRingRows(&src, &linear, 10, cap, cap, row_bytes);
    for (0..cap) |i| {
        const logical_pos = 6 + i;
        const physical_slot = logical_pos % cap;
        try std.testing.expectEqualSlices(u8, src[physical_slot * row_bytes ..][0..row_bytes], linear[i * row_bytes ..][0..row_bytes]);
    }

    try decodeRingRows(&linear, &dst, 10, cap, cap, row_bytes);
    for (6..10) |logical_pos| {
        const physical_slot = logical_pos % cap;
        try std.testing.expectEqualSlices(u8, src[physical_slot * row_bytes ..][0..row_bytes], dst[physical_slot * row_bytes ..][0..row_bytes]);
    }

    // Chained 512-token delta round-trip across two contiguous boundaries into a larger ring.
    const big_cap: u32 = 16;
    var big_src: [big_cap * row_bytes]u8 = undefined;
    for (&big_src, 0..) |*byte, i| byte.* = @intCast((i * 7 + 3) & 0xFF);
    var delta0: [4 * row_bytes]u8 = undefined;
    var delta1: [4 * row_bytes]u8 = undefined;
    var big_dst: [big_cap * row_bytes]u8 = @splat(0);
    try encodeRingRows(&big_src, &delta0, 4, 4, big_cap, row_bytes);
    try encodeRingRows(&big_src, &delta1, 8, 4, big_cap, row_bytes);
    try decodeRingRows(&delta0, &big_dst, 4, 4, big_cap, row_bytes);
    try decodeRingRows(&delta1, &big_dst, 8, 4, big_cap, row_bytes);
    try std.testing.expectEqualSlices(u8, big_src[0 .. 8 * row_bytes], big_dst[0 .. 8 * row_bytes]);
}

test "M9.25 spec serial disk validates boundary and lookahead before apply" {
    var header: Header = std.mem.zeroes(Header);
    header.boundary = 512;
    header.lookahead = 17;
    try std.testing.expectError(error.LookaheadMismatch, validateExpected(header, .{
        .boundary_seq_len = 512,
        .lookahead_token = 18,
        .media_digest = 1,
        .adapter_identity = 2,
    }));
    try std.testing.expectError(error.BoundaryMismatch, validateExpected(header, .{
        .boundary_seq_len = 1024,
        .lookahead_token = 17,
        .media_digest = 1,
        .adapter_identity = 2,
    }));
}

test "M9.25 spec serial disk rejects corrupt header and payload state" {
    var bytes: [HEADER_BYTES + 16]u8 = @splat(0);
    @memcpy(bytes[0..MAGIC.len], &MAGIC);
    writeU32(&bytes, OFF_VERSION, VERSION);
    writeU32(&bytes, OFF_HEADER_BYTES, @intCast(HEADER_BYTES));
    writeU32(&bytes, OFF_TOTAL_BYTES, @intCast(bytes.len));
    writeU32(&bytes, OFF_PAYLOAD_BYTES, 16);
    writeU32(&bytes, OFF_FLAGS, 0);
    bytes[OFF_MODE] = @backingInt(draft_mod.DraftMode.mtp);
    writeU32(&bytes, OFF_BOUNDARY, BLOCK_TOKENS);
    writeU32(&bytes, OFF_NEXT_POS, BLOCK_TOKENS);
    writeU32(&bytes, OFF_LOOKAHEAD, 9);
    writeU32(&bytes, OFF_PAYLOAD_CRC, amf.crc32(bytes[HEADER_BYTES..]));
    writeU32(&bytes, OFF_HEADER_CRC, 0);
    writeU32(&bytes, OFF_HEADER_CRC, headerCrc(bytes[0..HEADER_BYTES]));
    _ = try parseHeader(&bytes);

    bytes[HEADER_BYTES] ^= 0x80;
    try std.testing.expectError(error.ChecksumMismatch, parseHeader(&bytes));
    bytes[HEADER_BYTES] ^= 0x80;
    bytes[OFF_VERSION] ^= 0x01;
    try std.testing.expectError(error.InvalidHeader, parseHeader(&bytes));
    bytes[OFF_VERSION] ^= 0x01;
    bytes[OFF_HEADER_CRC] ^= 0x01;
    try std.testing.expectError(error.ChecksumMismatch, parseHeader(&bytes));
}

test "M9.25 spec serial disk strided head-major KvTile row layout round-trips with padding and partial chunk" {
    const num_kv_heads: u32 = 3;
    const chunk_tokens: u32 = 8;
    const live_tokens: usize = 5;
    const head_dim: usize = 16;
    const row_bytes: usize = head_dim * @sizeOf(f16); // 32 B
    const bytes_per_row: usize = 64; // IOSurface 64-byte row stride > 32 B row_bytes
    const total_rows: usize = @as(usize, num_kv_heads) * @as(usize, chunk_tokens);

    var src_surface: [total_rows * bytes_per_row]u8 = @splat(0xA5);
    for (0..num_kv_heads) |head| {
        for (0..live_tokens) |tok| {
            const row = head * @as(usize, chunk_tokens) + tok;
            const off = row * bytes_per_row;
            for (0..row_bytes) |b| {
                src_surface[off + b] = @intCast(((head + 1) * 37 + tok * 13 + b) & 0x7F);
            }
        }
    }

    var packed_buf: [@as(usize, num_kv_heads) * live_tokens * row_bytes]u8 = @splat(0xEE);
    const written = try encodeStridedKvTileRows(
        &src_surface,
        bytes_per_row,
        num_kv_heads,
        chunk_tokens,
        0,
        live_tokens,
        row_bytes,
        &packed_buf,
    );
    try std.testing.expectEqual(packed_buf.len, written);
    for (packed_buf) |byte| {
        // Every packed byte comes from live rows (`0..0x7F`); sentinel `0xA5` must never leak.
        try std.testing.expect(byte != 0xA5);
    }

    var dst_surface: [total_rows * bytes_per_row]u8 = @splat(0xCC);
    const consumed = try decodeStridedKvTileRows(
        &packed_buf,
        &dst_surface,
        bytes_per_row,
        num_kv_heads,
        chunk_tokens,
        0,
        live_tokens,
        row_bytes,
    );
    try std.testing.expectEqual(packed_buf.len, consumed);

    for (0..num_kv_heads) |head| {
        for (0..chunk_tokens) |tok| {
            const row = head * @as(usize, chunk_tokens) + tok;
            const off = row * bytes_per_row;
            if (tok < live_tokens) {
                try std.testing.expectEqualSlices(u8, src_surface[off .. off + row_bytes], dst_surface[off .. off + row_bytes]);
                for (dst_surface[off + row_bytes .. off + bytes_per_row]) |pad| {
                    try std.testing.expectEqual(@as(u8, 0xCC), pad);
                }
            } else {
                for (dst_surface[off .. off + bytes_per_row]) |unused_b| {
                    try std.testing.expectEqual(@as(u8, 0xCC), unused_b);
                }
            }
        }
    }

    try std.testing.expectError(
        error.GeometryMismatch,
        encodeStridedKvTileRows(&src_surface, row_bytes - 1, num_kv_heads, chunk_tokens, 0, live_tokens, row_bytes, &packed_buf),
    );
    try std.testing.expectError(
        error.GeometryMismatch,
        decodeStridedKvTileRows(&packed_buf, &dst_surface, bytes_per_row, num_kv_heads, chunk_tokens, 0, chunk_tokens + 1, row_bytes),
    );
    try std.testing.expectError(
        error.BufferTooSmall,
        encodeStridedKvTileRows(&src_surface, bytes_per_row, num_kv_heads, chunk_tokens, 0, live_tokens, row_bytes, packed_buf[0 .. packed_buf.len - 1]),
    );

    // Verify non-zero `start_tok_in_chunk` delta range round-trip without clobbering prior tokens.
    {
        const delta_start: usize = 3;
        const delta_len: usize = 2;
        var delta_packed: [@as(usize, num_kv_heads) * delta_len * row_bytes]u8 = undefined;
        const dn_enc = try encodeStridedKvTileRows(
            &src_surface,
            bytes_per_row,
            num_kv_heads,
            chunk_tokens,
            delta_start,
            delta_len,
            row_bytes,
            &delta_packed,
        );
        try std.testing.expectEqual(delta_packed.len, dn_enc);
        var delta_dst: [total_rows * bytes_per_row]u8 = @splat(0xDD);
        const dn_dec = try decodeStridedKvTileRows(
            &delta_packed,
            &delta_dst,
            bytes_per_row,
            num_kv_heads,
            chunk_tokens,
            delta_start,
            delta_len,
            row_bytes,
        );
        try std.testing.expectEqual(delta_packed.len, dn_dec);
        for (0..num_kv_heads) |head| {
            for (0..chunk_tokens) |tok| {
                const row = head * @as(usize, chunk_tokens) + tok;
                const off = row * bytes_per_row;
                if (tok >= delta_start and tok < delta_start + delta_len) {
                    try std.testing.expectEqualSlices(u8, src_surface[off .. off + row_bytes], delta_dst[off .. off + row_bytes]);
                } else {
                    for (delta_dst[off .. off + bytes_per_row]) |b| {
                        try std.testing.expectEqual(@as(u8, 0xDD), b);
                    }
                }
            }
        }
    }

    // Exercise real IOSurface-backed `metal.KvTile` head-major strided round-trip.
    const dev = try metal.Device.open();
    defer dev.close();
    const tile_heads: u32 = 2;
    const tile_chunk: u32 = 8;
    const tile_live: usize = 5;
    const tile_hd: u32 = metal.KV_TILE_ROW_ALIGN_F16;
    const tile_row_bytes: usize = @as(usize, tile_hd) * @sizeOf(f16);
    var src_tile = try metal.KvTile.init(dev, tile_hd, tile_heads * tile_chunk, .{});
    defer src_tile.close();
    var dst_tile = try metal.KvTile.init(dev, tile_hd, tile_heads * tile_chunk, .{});
    defer dst_tile.close();

    {
        var g = try src_tile.lock(false);
        defer g.release();
        @memset(g.bytes, 0x5A);
        for (0..tile_heads) |head| {
            for (0..tile_live) |tok| {
                const row = head * @as(usize, tile_chunk) + tok;
                const off = row * g.bytes_per_row;
                for (0..tile_row_bytes) |b| {
                    g.bytes[off + b] = @intCast((head * 53 + tok * 19 + b + 1) & 0xFF);
                }
            }
        }
    }

    var tile_packed: [@as(usize, tile_heads) * tile_live * tile_row_bytes]u8 = undefined;
    {
        var g = try src_tile.lock(true);
        defer g.release();
        const n = try encodeStridedKvTileRows(g.bytes, g.bytes_per_row, tile_heads, tile_chunk, 0, tile_live, tile_row_bytes, &tile_packed);
        try std.testing.expectEqual(tile_packed.len, n);
    }
    {
        var g = try dst_tile.lock(false);
        defer g.release();
        @memset(g.bytes, 0);
        const n = try decodeStridedKvTileRows(&tile_packed, g.bytes, g.bytes_per_row, tile_heads, tile_chunk, 0, tile_live, tile_row_bytes);
        try std.testing.expectEqual(tile_packed.len, n);
    }
    {
        var sg = try src_tile.lock(true);
        defer sg.release();
        var dg = try dst_tile.lock(true);
        defer dg.release();
        for (0..tile_heads) |head| {
            for (0..tile_live) |tok| {
                const row = head * @as(usize, tile_chunk) + tok;
                const s_off = row * sg.bytes_per_row;
                const d_off = row * dg.bytes_per_row;
                try std.testing.expectEqualSlices(u8, sg.bytes[s_off .. s_off + tile_row_bytes], dg.bytes[d_off .. d_off + tile_row_bytes]);
            }
        }
    }
}

test "M9.25 spec serial disk parses FLAG_HAS_QWEN4_HC_HIDDEN header and rejects unknown flags" {
    const hc_bytes: u32 = 4 * 64 * @sizeOf(f16);
    var bytes: [HEADER_BYTES + 16]u8 = @splat(0);
    @memcpy(bytes[0..MAGIC.len], &MAGIC);
    writeU32(&bytes, OFF_VERSION, VERSION);
    writeU32(&bytes, OFF_HEADER_BYTES, @intCast(HEADER_BYTES));
    writeU32(&bytes, OFF_TOTAL_BYTES, @intCast(bytes.len));
    writeU32(&bytes, OFF_PAYLOAD_BYTES, 16);
    writeU32(&bytes, OFF_FLAGS, FLAG_HAS_DRAFT | FLAG_CUSTOM_RING | FLAG_HAS_QWEN4_HC_HIDDEN);
    bytes[OFF_MODE] = @backingInt(draft_mod.DraftMode.mtp);
    writeU32(&bytes, OFF_BOUNDARY, BLOCK_TOKENS);
    writeU32(&bytes, OFF_NEXT_POS, BLOCK_TOKENS);
    writeU32(&bytes, OFF_LOOKAHEAD, 7);
    writeU32(&bytes, OFF_HC_HIDDEN_BYTES, hc_bytes);
    writeU32(&bytes, OFF_PAYLOAD_CRC, amf.crc32(bytes[HEADER_BYTES..]));
    writeU32(&bytes, OFF_HEADER_CRC, 0);
    writeU32(&bytes, OFF_HEADER_CRC, headerCrc(bytes[0..HEADER_BYTES]));

    const parsed = try parseHeader(&bytes);
    try std.testing.expect((parsed.flags & FLAG_HAS_QWEN4_HC_HIDDEN) != 0);
    try std.testing.expectEqual(hc_bytes, parsed.hc_hidden_bytes);

    // Unknown flag bit must be rejected fail-closed even with valid CRCs.
    writeU32(&bytes, OFF_FLAGS, FLAG_HAS_QWEN4_HC_HIDDEN | (@as(u32, 1) << 5));
    writeU32(&bytes, OFF_HEADER_CRC, 0);
    writeU32(&bytes, OFF_HEADER_CRC, headerCrc(bytes[0..HEADER_BYTES]));
    try std.testing.expectError(error.InvalidHeader, parseHeader(&bytes));
}

test "M9.25 spec serial disk supports l1_only attach, encode, validate, and apply with empty payload" {
    const graph = @import("../model/graph.zig");
    const gpa = std.testing.allocator;

    var bundle = try graph.buildSynthLoopDenseBundle(gpa, .{
        .hidden_size = 64,
        .vocab_size = 64,
        .num_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 32,
        .intermediate_size = 128,
        .start_layer = 0,
        .end_layer = 1,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(gpa);

    var target = try graph.GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 576,
        .max_tree_nodes = 8,
        .startup_canary = false,
    });
    defer target.deinit(gpa);

    var eng = try engine_mod.SpecEngine.initWithGraph(gpa, &target, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 8,
        .temperature = 0.0,
    });
    defer eng.deinit(gpa);

    try std.testing.expect(!eng.serial_disk_active);
    try attach(&eng);
    defer detach(&eng);
    try std.testing.expect(eng.serial_disk_active);
    try std.testing.expectEqual(HEADER_BYTES, try maxEncodedLen(&eng, BLOCK_TOKENS));
    try std.testing.expectEqual(HEADER_BYTES, try encodedLen(&eng, BLOCK_TOKENS));

    var prompt: [BLOCK_TOKENS + 1]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 5 + 1) % 64);

    const chunk_cap: usize = @intCast(target.prefillChunkCap());
    var pos: usize = 0;
    while (pos < BLOCK_TOKENS) {
        const take = @min(chunk_cap, BLOCK_TOKENS - pos);
        _ = try target.prefillChunk(prompt[pos .. pos + take], @intCast(pos), false);
        pos += take;
    }
    eng.next_pos = BLOCK_TOKENS;
    eng.last_token = prompt[BLOCK_TOKENS];

    var out_buf: [HEADER_BYTES]u8 = undefined;
    const encoded = try encode(&eng, BLOCK_TOKENS, prompt[BLOCK_TOKENS], &out_buf);
    try std.testing.expectEqual(HEADER_BYTES, encoded.len);

    const hdr = try parseHeader(encoded);
    try std.testing.expectEqual(@as(u32, 0), hdr.flags);
    try std.testing.expectEqual(@as(u32, 0), hdr.payload_bytes);
    try std.testing.expectEqual(@as(u32, 0), hdr.hc_hidden_bytes);
    try std.testing.expectEqual(draft_mod.DraftMode.l1_only, hdr.mode);

    // Non-draft engine must reject headers claiming `FLAG_HAS_QWEN4_HC_HIDDEN` or non-zero `hc_hidden_bytes`.
    var bad_hdr = hdr;
    bad_hdr.flags = FLAG_HAS_QWEN4_HC_HIDDEN;
    try std.testing.expectError(error.GeometryMismatch, validateDraftHeader(&eng, bad_hdr));
    bad_hdr.flags = 0;
    bad_hdr.hc_hidden_bytes = 256;
    try std.testing.expectError(error.GeometryMismatch, validateDraftHeader(&eng, bad_hdr));

    try validate(&eng, encoded, .{
        .boundary_seq_len = BLOCK_TOKENS,
        .lookahead_token = prompt[BLOCK_TOKENS],
        .media_digest = 0,
        .adapter_identity = 0,
    });
    try std.testing.expectError(error.LookaheadMismatch, validate(&eng, encoded, .{
        .boundary_seq_len = BLOCK_TOKENS,
        .lookahead_token = (prompt[BLOCK_TOKENS] + 1) % 64,
        .media_digest = 0,
        .adapter_identity = 0,
    }));

    eng.next_pos = 0;
    eng.last_token = 0;
    eng.last_reused_prefix_tokens = 0;
    try apply(&eng, encoded);
    try std.testing.expectEqual(BLOCK_TOKENS, eng.next_pos);
    try std.testing.expectEqual(prompt[BLOCK_TOKENS], eng.last_token);
    try std.testing.expectEqual(BLOCK_TOKENS, eng.last_reused_prefix_tokens);
    try std.testing.expect(eng.has_prefilled);
}
