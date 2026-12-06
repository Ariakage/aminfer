//! Learned cross-layer expert predictor artifact (`.xlp`) runtime — the
//! trained iteration of the `A2` cross-layer expert predictor (ADR-0030
//! pending item 2 continuation).
//!
//! Where the raw-linear ANE router bank scores future routing by reusing the
//! target layer's own router weights on the current hidden state, the `.xlp`
//! artifact carries small per-layer-pair bottleneck-SiLU MLPs trained offline
//! on multi-prompt `bench-a2-graph` hidden/topk captures. Offline validation
//! (90-prompt calibration corpus, prompt-held-out):
//!
//!   - mean cold-expert recall@8 0.769 vs 0.45-class raw-linear baseline,
//!     median cold rank ~5–7 vs 12–80;
//!   - cache-replay simulation (128 slots, full corpus): delta-1 rank-2
//!     admission cuts sync misses ~51% (vs oracle ~53%) at 0.93
//!     miss-saved-per-admitted-expert efficiency — within noise of the oracle,
//!     so recall is no longer the binding constraint.
//!
//! Artifact format v2 (little-endian):
//!
//! ```text
//! bytes 0..7    magic "amfxlp\x01\x00"
//! bytes 8..39   8 × u32: version(=2), num_layers, hidden_in, bottleneck,
//!               num_experts, delta(=1), flags, reserved
//! per layer l in 0 .. num_layers-2 (delta-1 pairs only, dense):
//!   f16 W1[bottleneck × hidden_in]  row-major, [out,in] orientation
//!   f32 b1[bottleneck]
//!   f16 W2[num_experts × bottleneck] row-major, [out,in] orientation
//!   f32 b2[num_experts]
//!   f32 mu[hidden_in], f32 sd[hidden_in]   input standardization
//! ```
//!
//! Inference (fp32 math, fp16 weights converted per multiply):
//!   `xn = (x − mu) / sd`; `a = W1·xn + b1`; `h = a·sigmoid(a)` (SiLU);
//!   `logits = W2·h + b2`.
//!
//! Execution is synchronous CPU at the post-RouteTopK rendezvous: the entire
//! input (`x_norm` row 0) is host-valid exactly there, so computing inline
//! gives the admitted prefetches the full remainder of the current layer —
//! strictly more NVMe lead time than the async-ANE raw bank's end-of-layer
//! drain. Cost per layer: ~2 × bottleneck × hidden_in fused multiply-adds
//! (~0.5 MFLOP at bottleneck 128) plus ~1 MiB fp16 weight streaming, in the
//! tens of microseconds — negligible against the ~2.8 ms layer budget.
//!
//! Hot-path allocation: none — scratch buffers are allocated once at load.

const std = @import("std");

pub const XlpError = error{
    BadMagic,
    UnsupportedVersion,
    UnsupportedDelta,
    UnsupportedFlags,
    DimensionMismatch,
    InvalidData,
    Truncated,
    OutOfMemory,
    FileOpenFailed,
    FileReadFailed,
};

pub const MAGIC: [8]u8 = .{ 'a', 'm', 'f', 'x', 'l', 'p', 0x01, 0x00 };
pub const VERSION: u32 = 2;

const VLEN = 8;
const VF = @Vector(VLEN, f32);
const VH = @Vector(VLEN, f16);

/// One trained delta-1 layer-pair model. All slices alias the single backing
/// allocation owned by `XlpPredictor` — never freed individually.
pub const XlpLayerPair = struct {
    /// `[bottleneck × hidden_in]` fp16 row-major ([out,in]).
    w1: []const f16,
    b1: []const f32,
    /// `[num_experts × bottleneck]` fp16 row-major ([out,in]).
    w2: []const f16,
    b2: []const f32,
    mu: []const f32,
    /// `1 / sd` precomputed at load (elementwise multiply instead of divide).
    inv_sd: []f32,
};

const ParsedHeader = struct {
    num_layers: u32,
    hidden_in: u32,
    bottleneck: u32,
    num_experts: u32,
    n_pairs: usize,
    h_in: usize,
    bn: usize,
    ne: usize,
    w1_bytes: usize,
    b1_bytes: usize,
    w2_bytes: usize,
    b2_bytes: usize,
    mu_bytes: usize,
    sd_bytes: usize,
    need: usize,
};

fn parseHeader(hdr: *const [40]u8) XlpError!ParsedHeader {
    if (!std.mem.eql(u8, hdr[0..8], &MAGIC)) return error.BadMagic;
    const version = std.mem.readInt(u32, hdr[8..12], .little);
    const num_layers = std.mem.readInt(u32, hdr[12..16], .little);
    const hidden_in = std.mem.readInt(u32, hdr[16..20], .little);
    const bottleneck = std.mem.readInt(u32, hdr[20..24], .little);
    const num_experts = std.mem.readInt(u32, hdr[24..28], .little);
    const delta = std.mem.readInt(u32, hdr[28..32], .little);
    const flags = std.mem.readInt(u32, hdr[32..36], .little);
    if (version != VERSION) return error.UnsupportedVersion;
    if (delta != 1) return error.UnsupportedDelta;
    if (flags != 0) return error.UnsupportedFlags;
    if (num_layers < 2 or hidden_in == 0 or bottleneck == 0 or num_experts == 0) return error.DimensionMismatch;

    const n_layers: usize = @intCast(num_layers);
    const n_pairs: usize = n_layers - 1;
    const h_in: usize = @intCast(hidden_in);
    const bn: usize = @intCast(bottleneck);
    const ne: usize = @intCast(num_experts);

    const w1_elems = std.math.mul(usize, bn, h_in) catch return error.Truncated;
    const w1_bytes = std.math.mul(usize, w1_elems, 2) catch return error.Truncated;
    const b1_bytes = std.math.mul(usize, bn, 4) catch return error.Truncated;
    const w2_elems = std.math.mul(usize, ne, bn) catch return error.Truncated;
    const w2_bytes = std.math.mul(usize, w2_elems, 2) catch return error.Truncated;
    const b2_bytes = std.math.mul(usize, ne, 4) catch return error.Truncated;
    const mu_bytes = std.math.mul(usize, h_in, 4) catch return error.Truncated;
    const sd_bytes = mu_bytes;

    var pair_bytes = std.math.add(usize, w1_bytes, b1_bytes) catch return error.Truncated;
    pair_bytes = std.math.add(usize, pair_bytes, w2_bytes) catch return error.Truncated;
    pair_bytes = std.math.add(usize, pair_bytes, b2_bytes) catch return error.Truncated;
    pair_bytes = std.math.add(usize, pair_bytes, mu_bytes) catch return error.Truncated;
    pair_bytes = std.math.add(usize, pair_bytes, sd_bytes) catch return error.Truncated;

    const tail_bytes = std.math.mul(usize, pair_bytes, n_pairs) catch return error.Truncated;
    const need = std.math.add(usize, 40, tail_bytes) catch return error.Truncated;

    return .{
        .num_layers = num_layers,
        .hidden_in = hidden_in,
        .bottleneck = bottleneck,
        .num_experts = num_experts,
        .n_pairs = n_pairs,
        .h_in = h_in,
        .bn = bn,
        .ne = ne,
        .w1_bytes = w1_bytes,
        .b1_bytes = b1_bytes,
        .w2_bytes = w2_bytes,
        .b2_bytes = b2_bytes,
        .mu_bytes = mu_bytes,
        .sd_bytes = sd_bytes,
        .need = need,
    };
}

fn readExactFd(fd: std.c.fd_t, dst: []u8) XlpError!void {
    const MAX_READ_CHUNK: usize = 1 << 30;
    var read_total: usize = 0;
    while (read_total < dst.len) {
        const chunk = @min(dst.len - read_total, MAX_READ_CHUNK);
        const n = std.c.read(fd, dst.ptr + read_total, chunk);
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.FileReadFailed;
        }
        if (n == 0) return error.Truncated;
        read_total += @intCast(n);
    }
}

pub const XlpPredictor = struct {
    num_layers: u32,
    hidden_in: u32,
    bottleneck: u32,
    num_experts: u32,
    pairs: []XlpLayerPair,

    // Backing storage: one contiguous read of the artifact tail plus a small
    // fp32 conversion arena for `inv_sd`. Owned; freed in `deinit`.
    backing: []align(64) u8,
    inv_sd_backing: []f32,

    // Preallocated inference scratch (hot path must not allocate).
    xn_scratch: []f32,
    hidden_scratch: []f32,
    logits_scratch: []f32,

    /// Parses the artifact from an already-read byte buffer. `bytes` must be
    /// the complete file; the predictor copies it into its own aligned
    /// backing allocation (the caller may free theirs).
    pub fn initFromBytes(allocator: std.mem.Allocator, bytes: []const u8) XlpError!*XlpPredictor {
        if (bytes.len < 40) return error.Truncated;
        const hdr = try parseHeader(bytes[0..40]);
        if (bytes.len < hdr.need) return error.Truncated;

        const n_pairs = hdr.n_pairs;
        const h_in = hdr.h_in;
        const bn = hdr.bn;
        const ne = hdr.ne;
        const w1_bytes = hdr.w1_bytes;
        const b1_bytes = hdr.b1_bytes;
        const w2_bytes = hdr.w2_bytes;
        const b2_bytes = hdr.b2_bytes;
        const mu_bytes = hdr.mu_bytes;
        const sd_bytes = hdr.sd_bytes;

        const self = try allocator.create(XlpPredictor);
        errdefer allocator.destroy(self);

        // 64-byte aligned backing so vector loads never split cache lines
        // badly; pad fp16 slabs to 4-byte alignment so subsequent f32 slices
        // are always 4-byte aligned even when `bottleneck * hidden_in` or
        // `num_experts * bottleneck` is odd. `sd` is inverted directly into
        // `inv_sd_backing` and not duplicated in `backing`, so
        // `aligned_pair_bytes <= pair_bytes` always holds (`sd_bytes >= 4`).
        const w1_stride = std.mem.alignForward(usize, w1_bytes, 4);
        const w2_stride = std.mem.alignForward(usize, w2_bytes, 4);
        const aligned_pair_bytes = w1_stride + b1_bytes + w2_stride + b2_bytes + mu_bytes;
        const backing_len = aligned_pair_bytes * n_pairs;
        const backing = try allocator.alignedAlloc(u8, .fromByteUnits(64), backing_len);
        errdefer allocator.free(backing);
        @memset(backing, 0);

        const inv_sd_backing = try allocator.alloc(f32, h_in * n_pairs);
        errdefer allocator.free(inv_sd_backing);

        const pairs = try allocator.alloc(XlpLayerPair, n_pairs);
        errdefer allocator.free(pairs);

        var src_off: usize = 40;
        var dst_off: usize = 0;
        for (0..n_pairs) |li| {
            @memcpy(backing[dst_off .. dst_off + w1_bytes], bytes[src_off .. src_off + w1_bytes]);
            const w1: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, backing[dst_off .. dst_off + w1_bytes]));
            src_off += w1_bytes;
            dst_off += w1_stride;

            @memcpy(backing[dst_off .. dst_off + b1_bytes], bytes[src_off .. src_off + b1_bytes]);
            const b1: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, backing[dst_off .. dst_off + b1_bytes]));
            src_off += b1_bytes;
            dst_off += b1_bytes;

            @memcpy(backing[dst_off .. dst_off + w2_bytes], bytes[src_off .. src_off + w2_bytes]);
            const w2: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, backing[dst_off .. dst_off + w2_bytes]));
            src_off += w2_bytes;
            dst_off += w2_stride;

            @memcpy(backing[dst_off .. dst_off + b2_bytes], bytes[src_off .. src_off + b2_bytes]);
            const b2: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, backing[dst_off .. dst_off + b2_bytes]));
            src_off += b2_bytes;
            dst_off += b2_bytes;

            @memcpy(backing[dst_off .. dst_off + mu_bytes], bytes[src_off .. src_off + mu_bytes]);
            const mu: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, backing[dst_off .. dst_off + mu_bytes]));
            src_off += mu_bytes;
            dst_off += mu_bytes;

            const inv_sd = inv_sd_backing[li * h_in ..][0..h_in];
            for (inv_sd, 0..) |*d, i| {
                const sd_bits = std.mem.readInt(u32, bytes[src_off + i * 4 ..][0..4], .little);
                const sd_val: f32 = @bitCast(sd_bits);
                if (!std.math.isFinite(sd_val) or sd_val == 0.0) return error.InvalidData;
                const inv = 1.0 / sd_val;
                if (!std.math.isFinite(inv)) return error.InvalidData;
                d.* = inv;
            }
            src_off += sd_bytes;

            pairs[li] = .{
                .w1 = w1,
                .b1 = b1,
                .w2 = w2,
                .b2 = b2,
                .mu = mu,
                .inv_sd = inv_sd,
            };
        }

        const xn_scratch = try allocator.alloc(f32, h_in);
        errdefer allocator.free(xn_scratch);
        const hidden_scratch = try allocator.alloc(f32, bn);
        errdefer allocator.free(hidden_scratch);
        const logits_scratch = try allocator.alloc(f32, ne);
        errdefer allocator.free(logits_scratch);

        self.* = .{
            .num_layers = hdr.num_layers,
            .hidden_in = hdr.hidden_in,
            .bottleneck = hdr.bottleneck,
            .num_experts = hdr.num_experts,
            .pairs = pairs,
            .backing = backing,
            .inv_sd_backing = inv_sd_backing,
            .xn_scratch = xn_scratch,
            .hidden_scratch = hidden_scratch,
            .logits_scratch = logits_scratch,
        };
        return self;
    }

    /// Reads the artifact file and parses it. Validates the 40-byte header
    /// before allocating payload storage so huge non-`.xlp` files fail fast.
    pub fn initFromFile(allocator: std.mem.Allocator, path: [:0]const u8) XlpError!*XlpPredictor {
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileOpenFailed;
        defer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileReadFailed;
        if (st.size < 0) return error.FileReadFailed;
        const size: usize = @intCast(st.size);
        if (size < 40) return error.Truncated;

        var hdr_bytes: [40]u8 = undefined;
        try readExactFd(fd, &hdr_bytes);
        const hdr = try parseHeader(&hdr_bytes);
        if (size < hdr.need) return error.Truncated;

        const bytes = allocator.alloc(u8, hdr.need) catch return error.OutOfMemory;
        defer allocator.free(bytes);
        @memcpy(bytes[0..40], &hdr_bytes);
        try readExactFd(fd, bytes[40..hdr.need]);
        return initFromBytes(allocator, bytes);
    }

    pub fn deinit(self: *XlpPredictor, allocator: std.mem.Allocator) void {
        allocator.free(self.logits_scratch);
        allocator.free(self.hidden_scratch);
        allocator.free(self.xn_scratch);
        allocator.free(self.pairs);
        allocator.free(self.inv_sd_backing);
        allocator.free(self.backing);
        allocator.destroy(self);
    }

    /// Validates the artifact dimensions against a live model configuration.
    pub fn matchesConfig(self: *const XlpPredictor, num_layers: u32, hidden_size: u32, num_experts: u32) bool {
        return self.num_layers == num_layers and
            self.hidden_in == hidden_size and
            self.num_experts == num_experts;
    }

    /// `xn[i] = (x[i] − mu[i]) · inv_sd[i]`, vectorized 8-wide.
    inline fn standardize(xn: []f32, x: []const f16, mu: []const f32, inv_sd: []const f32) void {
        var i: usize = 0;
        while (i + VLEN <= x.len) : (i += VLEN) {
            const xv: VF = @floatCast(@as(VH, x[i..][0..VLEN].*));
            const muv: VF = mu[i..][0..VLEN].*;
            const isv: VF = inv_sd[i..][0..VLEN].*;
            xn[i..][0..VLEN].* = (xv - muv) * isv;
        }
        while (i < x.len) : (i += 1) {
            xn[i] = (@as(f32, @floatCast(x[i])) - mu[i]) * inv_sd[i];
        }
    }

    /// Dot product of one fp16 row with an fp32 vector, 8-wide FMA.
    inline fn dotRowF16F32(w: []const f16, x: []const f32) f32 {
        var accv: VF = @splat(0);
        var i: usize = 0;
        while (i + VLEN <= w.len) : (i += VLEN) {
            const wv: VF = @floatCast(@as(VH, w[i..][0..VLEN].*));
            const xv: VF = x[i..][0..VLEN].*;
            accv = @mulAdd(VF, wv, xv, accv);
        }
        var acc: f32 = @reduce(.Add, accv);
        while (i < w.len) : (i += 1) {
            acc += @as(f32, @floatCast(w[i])) * x[i];
        }
        return acc;
    }

    /// Runs the layer-`l` pair model on the fp16 input vector (host-valid
    /// `x_norm` row 0) and writes `num_experts` fp32 logits for layer `l + 1`
    /// into `logits_out` (or the internal scratch when null). Not thread-safe
    /// when sharing scratch — the cold-path rendezvous is single-threaded.
    pub fn inferDelta1(self: *XlpPredictor, l: u32, x: []const f16, logits_out: ?[]f32) []const f32 {
        const pair = self.pairs[l];
        const h_in: usize = @intCast(self.hidden_in);
        const bn: usize = @intCast(self.bottleneck);
        const ne: usize = @intCast(self.num_experts);
        std.debug.assert(x.len >= h_in);

        standardize(self.xn_scratch, x[0..h_in], pair.mu, pair.inv_sd);
        for (0..bn) |o| {
            const a = pair.b1[o] + dotRowF16F32(pair.w1[o * h_in ..][0..h_in], self.xn_scratch);
            // SiLU: a · sigmoid(a) = a / (1 + exp(−a))
            self.hidden_scratch[o] = a / (1.0 + @exp(-a));
        }
        const out = logits_out orelse self.logits_scratch;
        for (0..ne) |o| {
            out[o] = pair.b2[o] + dotRowF16F32(pair.w2[o * bn ..][0..bn], self.hidden_scratch);
        }
        return out[0..ne];
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn buildTestArtifact(allocator: std.mem.Allocator, num_layers: u32, hidden_in: u32, bottleneck: u32, num_experts: u32) ![]u8 {
    // Deterministic tiny artifact: W1 identity-ish, b1 zeros, W2 selects
    // hidden channels, b2 zeros, mu zero, sd one — inference is then
    // analytically checkable. Uses unaligned little-endian writes so arbitrary
    // dimensions (including odd `bottleneck * hidden_in`) work safely.
    const h_in: usize = @intCast(hidden_in);
    const bn: usize = @intCast(bottleneck);
    const ne: usize = @intCast(num_experts);
    const n_pairs: usize = @intCast(num_layers - 1);
    const pair_bytes: usize = bn * h_in * 2 + bn * 4 + ne * bn * 2 + ne * 4 + h_in * 4 * 2;
    const total: usize = 40 + pair_bytes * n_pairs;
    const buf = try allocator.alloc(u8, total);
    @memset(buf, 0);
    @memcpy(buf[0..8], &MAGIC);
    const header_words = [8]u32{ VERSION, num_layers, hidden_in, bottleneck, num_experts, 1, 0, 0 };
    for (header_words, 0..) |w, idx| {
        std.mem.writeInt(u32, buf[8 + idx * 4 ..][0..4], w, .little);
    }

    const one_f16_bits: u16 = @bitCast(@as(f16, 1.0));
    const one_f32_bits: u32 = @bitCast(@as(f32, 1.0));
    var off: usize = 40;
    for (0..n_pairs) |_| {
        // W1[o][i] = 1.0 when i == o % hidden_in, else 0 → hidden activation
        // is SiLU of input channel o % hidden_in.
        for (0..bn) |o| {
            const elem_idx = o * h_in + (o % h_in);
            std.mem.writeInt(u16, buf[off + elem_idx * 2 ..][0..2], one_f16_bits, .little);
        }
        off += bn * h_in * 2;
        // b1 = 0 (already zeroed)
        off += bn * 4;
        // W2[e][j] = 1.0 when j == e % bottleneck → logit e = hidden[e % bn].
        for (0..ne) |e| {
            const elem_idx = e * bn + (e % bn);
            std.mem.writeInt(u16, buf[off + elem_idx * 2 ..][0..2], one_f16_bits, .little);
        }
        off += ne * bn * 2;
        // b2 = 0
        off += ne * 4;
        // mu = 0, sd = 1 → inv_sd = 1.
        off += h_in * 4; // mu stays zero
        for (0..h_in) |i| {
            std.mem.writeInt(u32, buf[off + i * 4 ..][0..4], one_f32_bits, .little);
        }
        off += h_in * 4;
    }
    return buf;
}

test "xlp parse + inference matches analytic reference" {
    const allocator = std.testing.allocator;
    const num_layers: u32 = 4;
    const hidden_in: u32 = 16;
    const bottleneck: u32 = 8;
    const num_experts: u32 = 8;

    const bytes = try buildTestArtifact(allocator, num_layers, hidden_in, bottleneck, num_experts);
    defer allocator.free(bytes);

    const pred = try XlpPredictor.initFromBytes(allocator, bytes);
    defer pred.deinit(allocator);

    try std.testing.expectEqual(num_layers, pred.num_layers);
    try std.testing.expectEqual(hidden_in, pred.hidden_in);
    try std.testing.expectEqual(bottleneck, pred.bottleneck);
    try std.testing.expectEqual(num_experts, pred.num_experts);
    try std.testing.expect(pred.matchesConfig(4, 16, 8));
    try std.testing.expect(!pred.matchesConfig(4, 16, 9));

    // Input: x[i] = i / 10 in fp16. mu=0, sd=1 → xn = x.
    var x: [hidden_in]f16 = undefined;
    for (0..hidden_in) |i| x[i] = @floatCast(@as(f32, @floatFromInt(i)) / 10.0);
    const logits = pred.inferDelta1(0, &x, null);
    try std.testing.expectEqual(num_experts, logits.len);
    // logit e = SiLU(xn[e % bn]) = a/(1+exp(-a)) with a = x[e % bn].
    for (0..num_experts) |e| {
        const a: f32 = @as(f32, @floatFromInt(e % bottleneck)) / 10.0;
        const want = a / (1.0 + @exp(-a));
        try std.testing.expectApproxEqAbs(want, logits[e], 2e-3);
    }
}

test "xlp input standardization applied" {
    const allocator = std.testing.allocator;
    // Same artifact but edit mu/sd of pair 0: mu[i]=0.05, sd[i]=2.
    const num_layers: u32 = 2;
    const hidden_in: u32 = 16;
    const bottleneck: u32 = 8;
    const num_experts: u32 = 8;
    const bytes = try buildTestArtifact(allocator, num_layers, hidden_in, bottleneck, num_experts);
    defer allocator.free(bytes);

    // Locate mu/sd of pair 0 inside the file layout.
    const pair_w1b1 = bottleneck * hidden_in * 2 + bottleneck * 4;
    const pair_w2b2 = num_experts * bottleneck * 2 + num_experts * 4;
    const mu_off: usize = 40 + pair_w1b1 + pair_w2b2;
    const sd_off: usize = mu_off + hidden_in * 4;
    const mu_bits: u32 = @bitCast(@as(f32, 0.05));
    const sd_bits: u32 = @bitCast(@as(f32, 2.0));
    for (0..hidden_in) |i| {
        std.mem.writeInt(u32, bytes[mu_off + i * 4 ..][0..4], mu_bits, .little);
        std.mem.writeInt(u32, bytes[sd_off + i * 4 ..][0..4], sd_bits, .little);
    }

    const pred = try XlpPredictor.initFromBytes(allocator, bytes);
    defer pred.deinit(allocator);

    var x: [hidden_in]f16 = undefined;
    for (0..hidden_in) |i| x[i] = @floatCast(@as(f32, @floatFromInt(i)) / 10.0);
    const logits = pred.inferDelta1(0, &x, null);
    // logit e = SiLU((x[e%bn] − 0.05) / 2)
    for (0..num_experts) |e| {
        const raw: f32 = @as(f32, @floatFromInt(e % bottleneck)) / 10.0;
        const a: f32 = (raw - 0.05) / 2.0;
        const want = a / (1.0 + @exp(-a));
        try std.testing.expectApproxEqAbs(want, logits[e], 2e-3);
    }
}

test "xlp rejects malformed inputs fail-closed" {
    const allocator = std.testing.allocator;
    const bytes = try buildTestArtifact(allocator, 2, 16, 8, 8);
    defer allocator.free(bytes);

    // Truncated.
    try std.testing.expectError(error.Truncated, XlpPredictor.initFromBytes(allocator, bytes[0..20]));
    // Bad magic.
    var bad = try allocator.dupe(u8, bytes);
    defer allocator.free(bad);
    bad[0] = 'X';
    try std.testing.expectError(error.BadMagic, XlpPredictor.initFromBytes(allocator, bad));
    // Bad version.
    var badver = try allocator.dupe(u8, bytes);
    defer allocator.free(badver);
    std.mem.writeInt(u32, badver[8..12], 99, .little);
    try std.testing.expectError(error.UnsupportedVersion, XlpPredictor.initFromBytes(allocator, badver));
    // Truncated tail.
    try std.testing.expectError(error.Truncated, XlpPredictor.initFromBytes(allocator, bytes[0 .. bytes.len - 1]));
}

test "xlp parses unaligned byte slice and odd dimensions without alignment panic" {
    const allocator = std.testing.allocator;
    // Odd dimensions force w1_bytes = 3*3*2 = 18 and w2_bytes = 5*3*2 = 30
    // (both 2 mod 4), exercising both unaligned input bytes and aligned backing layout.
    const num_layers: u32 = 3;
    const hidden_in: u32 = 3;
    const bottleneck: u32 = 3;
    const num_experts: u32 = 5;

    const aligned = try buildTestArtifact(allocator, num_layers, hidden_in, bottleneck, num_experts);
    defer allocator.free(aligned);

    // Copy into an explicitly 1-byte-misaligned slice (`raw[1..]`).
    const raw = try allocator.alloc(u8, aligned.len + 1);
    defer allocator.free(raw);
    raw[0] = 0xAA;
    @memcpy(raw[1..], aligned);
    const unaligned: []const u8 = raw[1..];
    try std.testing.expect((@intFromPtr(unaligned.ptr) % 4) != 0);

    const pred = try XlpPredictor.initFromBytes(allocator, unaligned);
    defer pred.deinit(allocator);

    var x: [hidden_in]f16 = undefined;
    for (0..hidden_in) |i| x[i] = @floatCast(@as(f32, @floatFromInt(i + 1)) / 4.0);
    for (0..num_layers - 1) |li| {
        const logits = pred.inferDelta1(@intCast(li), &x, null);
        try std.testing.expectEqual(@as(usize, num_experts), logits.len);
        for (0..num_experts) |e| {
            const a: f32 = @as(f32, @floatFromInt((e % bottleneck) + 1)) / 4.0;
            const want = a / (1.0 + @exp(-a));
            try std.testing.expectApproxEqAbs(want, logits[e], 2e-3);
        }
    }
}

test "xlp rejects overflowing header dimensions fail-closed" {
    const allocator = std.testing.allocator;
    const cases = [_][4]u32{
        // u32 product wraps to 0: 65536 * 65536 == 2^32
        .{ 2, 65536, 65536, 1 },
        .{ 2, 1, 65536, 65536 },
        // usize multiplication overflow
        .{ std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32) },
        .{ std.math.maxInt(u32), 1 << 20, 1 << 20, 1 << 20 },
    };
    var raw: [41]u8 = undefined;
    raw[0] = 0x55;
    for (cases) |dims| {
        const hdr = raw[1..41];
        @memset(hdr, 0);
        @memcpy(hdr[0..8], &MAGIC);
        const words = [8]u32{ VERSION, dims[0], dims[1], dims[2], dims[3], 1, 0, 0 };
        for (words, 0..) |w, idx| {
            std.mem.writeInt(u32, hdr[8 + idx * 4 ..][0..4], w, .little);
        }
        try std.testing.expectError(error.Truncated, XlpPredictor.initFromBytes(allocator, hdr));
    }
}

test "xlp rejects zero, non-finite, and subnormal-overflowing sd values fail-closed" {
    const allocator = std.testing.allocator;
    const num_layers: u32 = 2;
    const hidden_in: u32 = 4;
    const bottleneck: u32 = 4;
    const num_experts: u32 = 4;
    const bytes = try buildTestArtifact(allocator, num_layers, hidden_in, bottleneck, num_experts);
    defer allocator.free(bytes);

    const sd_off: usize = 40 + bottleneck * hidden_in * 2 + bottleneck * 4 + num_experts * bottleneck * 2 + num_experts * 4 + hidden_in * 4;
    const bad_sds = [_]f32{
        0.0,
        -0.0,
        std.math.nan(f32),
        std.math.inf(f32),
        -std.math.inf(f32),
        @bitCast(@as(u32, 1)), // smallest positive subnormal: 1.0 / sd overflows to +inf
    };
    for (bad_sds) |bad_sd| {
        const copy = try allocator.dupe(u8, bytes);
        defer allocator.free(copy);
        std.mem.writeInt(u32, copy[sd_off..][0..4], @bitCast(bad_sd), .little);
        try std.testing.expectError(error.InvalidData, XlpPredictor.initFromBytes(allocator, copy));
    }
}

test "xlp initFromFile round-trip and header-first fail-closed validation" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const good = try buildTestArtifact(allocator, 3, 5, 3, 5);
    defer allocator.free(good);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "good.xlp", .data = good });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "short.xlp", .data = good[0..20] });
    var bad_magic = try allocator.dupe(u8, good);
    defer allocator.free(bad_magic);
    bad_magic[0] = 'Z';
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "badmagic.xlp", .data = bad_magic });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const good_len = try tmp.dir.realPathFile(std.testing.io, "good.xlp", &path_buf);
    path_buf[good_len] = 0;
    const pred = try XlpPredictor.initFromFile(allocator, path_buf[0..good_len :0]);
    defer pred.deinit(allocator);
    try std.testing.expect(pred.matchesConfig(3, 5, 5));

    const short_len = try tmp.dir.realPathFile(std.testing.io, "short.xlp", &path_buf);
    path_buf[short_len] = 0;
    try std.testing.expectError(error.Truncated, XlpPredictor.initFromFile(allocator, path_buf[0..short_len :0]));

    const bad_len = try tmp.dir.realPathFile(std.testing.io, "badmagic.xlp", &path_buf);
    path_buf[bad_len] = 0;
    try std.testing.expectError(error.BadMagic, XlpPredictor.initFromFile(allocator, path_buf[0..bad_len :0]));

    try std.testing.expectError(error.FileOpenFailed, XlpPredictor.initFromFile(allocator, "/nonexistent/aminfer_missing.xlp"));
}
