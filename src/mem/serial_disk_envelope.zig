//! Shared opaque state envelope for M9.25 serial disk-prefix artifacts.
//!
//! `DiskPrefixCache` v2 stores this envelope in its page-aligned `state` section.
//! The target (GraphModel/M82Runtime) and speculative (SpecEngine/DraftHead)
//! subsystems own their respective payload codecs; this module only provides a
//! bounded, CRC-protected container with exact identity/boundary validation.

const std = @import("std");
const amf = @import("../format/amf.zig");

pub const SERIAL_DISK_ENVELOPE_MAGIC: [8]u8 = .{ 'A', 'M', 'S', 'D', 'I', 'S', 'K', '0' };
pub const SERIAL_DISK_ENVELOPE_VERSION: u32 = 1;
pub const SERIAL_DISK_ENVELOPE_HEADER_BYTES: usize = 80;
pub const SERIAL_DISK_SECTION_ALIGN: usize = 64;
/// Wildcard `Expected.mrope_next_pos` for multimodal prefixes whose exact mRoPE
/// cursor depends on image/video grid dimensions (any non-zero `mrope_next_pos`
/// stored in the CRC-verified envelope header is accepted and returned in `Views`).
pub const MROPE_NEXT_POS_ANY: u32 = std.math.maxInt(u32);

pub const EncodeOptions = struct {
    boundary_seq_len: u32,
    mrope_next_pos: u32,
    media_digest: u64,
    adapter_identity: u64,
    flags: u32 = 0,
};

pub const Expected = struct {
    boundary_seq_len: u32,
    mrope_next_pos: u32,
    media_digest: u64,
    adapter_identity: u64,
    flags: u32 = 0,
};

pub const Views = struct {
    target: []const u8,
    spec: []const u8,
    mrope_next_pos: u32,
};

pub const EnvelopeHeader = extern struct {
    magic: [8]u8,
    version: u32,
    header_bytes: u32,
    total_bytes: u32,
    boundary_seq_len: u32,
    mrope_next_pos: u32,
    flags: u32,
    reserved: u32,
    reserved_pad: u32 = 0,
    media_digest: u64,
    adapter_identity: u64,
    target_bytes: u32,
    spec_bytes: u32,
    target_crc32: u32,
    spec_crc32: u32,
    header_crc32: u32,
    reserved2: [4]u8,

    pub fn computeCrc32(self: *const EnvelopeHeader) u32 {
        var copy = self.*;
        copy.header_crc32 = 0;
        return amf.crc32(std.mem.asBytes(&copy));
    }
};

comptime {
    if (@sizeOf(EnvelopeHeader) != SERIAL_DISK_ENVELOPE_HEADER_BYTES) {
        @compileError("SerialDiskEnvelopeHeader must be 80 bytes");
    }
    var sum: usize = 0;
    for (@typeInfo(EnvelopeHeader).@"struct".field_types) |T| {
        sum += @sizeOf(T);
    }
    if (sum != @sizeOf(EnvelopeHeader)) {
        @compileError("EnvelopeHeader must have zero implicit padding");
    }
}

pub const EnvelopeError = error{
    BufferTooSmall,
    InvalidHeader,
    ChecksumMismatch,
    IdentityMismatch,
    BoundaryMismatch,
    Overflow,
};

fn alignUp(value: usize, alignment: usize) EnvelopeError!usize {
    if (alignment == 0) return error.InvalidHeader;
    const sum = std.math.add(usize, value, alignment - 1) catch return error.Overflow;
    return alignDown(sum, alignment);
}

fn alignDown(value: usize, alignment: usize) usize {
    return value - (value % alignment);
}

pub fn encodedLen(target_bytes: usize, spec_bytes: usize) EnvelopeError!usize {
    const target_offset = SERIAL_DISK_ENVELOPE_HEADER_BYTES;
    const target_end = std.math.add(usize, target_offset, target_bytes) catch return error.Overflow;
    const spec_offset = alignUp(target_end, SERIAL_DISK_SECTION_ALIGN) catch return error.Overflow;
    const spec_end = std.math.add(usize, spec_offset, spec_bytes) catch return error.Overflow;
    return alignUp(spec_end, SERIAL_DISK_SECTION_ALIGN) catch return error.Overflow;
}

pub fn encode(
    out: []u8,
    target: []const u8,
    spec: []const u8,
    opts: EncodeOptions,
) EnvelopeError![]const u8 {
    if (target.len > std.math.maxInt(u32) or spec.len > std.math.maxInt(u32)) return error.Overflow;
    const total = try encodedLen(target.len, spec.len);
    if (total > std.math.maxInt(u32)) return error.Overflow;
    if (out.len < total) return error.BufferTooSmall;

    const target_offset = SERIAL_DISK_ENVELOPE_HEADER_BYTES;
    const target_end = target_offset + target.len;
    const spec_offset = try alignUp(target_end, SERIAL_DISK_SECTION_ALIGN);
    const spec_end = spec_offset + spec.len;

    @memset(out[0..total], 0);
    @memcpy(out[target_offset..target_end], target);
    if (spec.len > 0) @memcpy(out[spec_offset..spec_end], spec);

    var hdr: EnvelopeHeader = .{
        .magic = SERIAL_DISK_ENVELOPE_MAGIC,
        .version = SERIAL_DISK_ENVELOPE_VERSION,
        .header_bytes = SERIAL_DISK_ENVELOPE_HEADER_BYTES,
        .total_bytes = @intCast(total),
        .boundary_seq_len = opts.boundary_seq_len,
        .mrope_next_pos = opts.mrope_next_pos,
        .flags = opts.flags,
        .reserved = 0,
        .media_digest = opts.media_digest,
        .adapter_identity = opts.adapter_identity,
        .target_bytes = @intCast(target.len),
        .spec_bytes = @intCast(spec.len),
        .target_crc32 = amf.crc32(target),
        .spec_crc32 = if (spec.len > 0) amf.crc32(spec) else 0,
        .header_crc32 = 0,
        .reserved2 = @splat(0),
    };
    hdr.header_crc32 = hdr.computeCrc32();
    @memcpy(out[0..SERIAL_DISK_ENVELOPE_HEADER_BYTES], std.mem.asBytes(&hdr));
    return out[0..total];
}

pub fn decode(bytes: []const u8, expected: Expected) EnvelopeError!Views {
    if (bytes.len < SERIAL_DISK_ENVELOPE_HEADER_BYTES) return error.InvalidHeader;
    var hdr: EnvelopeHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..SERIAL_DISK_ENVELOPE_HEADER_BYTES]);

    if (!std.mem.eql(u8, &hdr.magic, &SERIAL_DISK_ENVELOPE_MAGIC) or
        hdr.version != SERIAL_DISK_ENVELOPE_VERSION or
        hdr.header_bytes != SERIAL_DISK_ENVELOPE_HEADER_BYTES)
    {
        return error.InvalidHeader;
    }
    if (hdr.computeCrc32() != hdr.header_crc32) return error.ChecksumMismatch;
    if (hdr.total_bytes != bytes.len) return error.InvalidHeader;
    if (hdr.boundary_seq_len != expected.boundary_seq_len) {
        return error.BoundaryMismatch;
    }
    if (expected.mrope_next_pos != MROPE_NEXT_POS_ANY) {
        if (hdr.mrope_next_pos != expected.mrope_next_pos) return error.BoundaryMismatch;
    } else if (hdr.mrope_next_pos == 0) {
        return error.BoundaryMismatch;
    }
    if (hdr.media_digest != expected.media_digest or
        hdr.adapter_identity != expected.adapter_identity or
        hdr.flags != expected.flags)
    {
        return error.IdentityMismatch;
    }

    const target_offset = SERIAL_DISK_ENVELOPE_HEADER_BYTES;
    const target_end = std.math.add(usize, target_offset, hdr.target_bytes) catch return error.InvalidHeader;
    const spec_offset = alignUp(target_end, SERIAL_DISK_SECTION_ALIGN) catch return error.InvalidHeader;
    const spec_end = std.math.add(usize, spec_offset, hdr.spec_bytes) catch return error.InvalidHeader;
    const expected_total = alignUp(spec_end, SERIAL_DISK_SECTION_ALIGN) catch return error.InvalidHeader;
    if (expected_total != bytes.len or target_end > bytes.len or spec_end > bytes.len) return error.InvalidHeader;
    if (hdr.spec_bytes == 0 and hdr.spec_crc32 != 0) return error.InvalidHeader;

    const target = bytes[target_offset..target_end];
    const spec = if (hdr.spec_bytes > 0) bytes[spec_offset..spec_end] else &.{};
    if (amf.crc32(target) != hdr.target_crc32) return error.ChecksumMismatch;
    if (hdr.spec_bytes > 0 and amf.crc32(spec) != hdr.spec_crc32) return error.ChecksumMismatch;
    return .{
        .target = target,
        .spec = spec,
        .mrope_next_pos = hdr.mrope_next_pos,
    };
}

test "M9.25 serial disk envelope round-trip, 64-byte alignment, and identity validation" {
    var buf: [512]u8 = undefined;
    const target = "target-state";
    const spec = "spec-state";
    const opts: EncodeOptions = .{
        .boundary_seq_len = 512,
        .mrope_next_pos = 512,
        .media_digest = 0x1122_3344_5566_7788,
        .adapter_identity = 0x8877_6655_4433_2211,
    };
    const bytes = try encode(&buf, target, spec, opts);
    try std.testing.expectEqual(try encodedLen(target.len, spec.len), bytes.len);
    // 80 + 12 = 92 -> alignUp(92, 64) = 128; 128 + 10 = 138 -> alignUp(138, 64) = 192.
    try std.testing.expectEqual(@as(usize, 192), bytes.len);
    try std.testing.expectEqual(@as(usize, 0), bytes.len % SERIAL_DISK_SECTION_ALIGN);

    const views = try decode(bytes, .{
        .boundary_seq_len = opts.boundary_seq_len,
        .mrope_next_pos = opts.mrope_next_pos,
        .media_digest = opts.media_digest,
        .adapter_identity = opts.adapter_identity,
    });
    const spec_off = @intFromPtr(views.spec.ptr) - @intFromPtr(bytes.ptr);
    try std.testing.expectEqual(@as(usize, 128), spec_off);
    try std.testing.expectEqual(@as(usize, 0), spec_off % SERIAL_DISK_SECTION_ALIGN);
    try std.testing.expectEqual(@as(u32, 512), views.mrope_next_pos);
    try std.testing.expectEqualStrings(target, views.target);
    try std.testing.expectEqualStrings(spec, views.spec);
    try std.testing.expectError(error.IdentityMismatch, decode(bytes, .{
        .boundary_seq_len = opts.boundary_seq_len,
        .mrope_next_pos = opts.mrope_next_pos,
        .media_digest = opts.media_digest + 1,
        .adapter_identity = opts.adapter_identity,
    }));

    // Verify 64-byte alignment holds across exact-boundary and non-aligned lengths (including empty spec).
    const cases = [_]struct { t: usize, s: usize, want_spec_off: usize, want_total: usize }{
        .{ .t = 48, .s = 0, .want_spec_off = 128, .want_total = 128 }, // 80 + 48 = 128 exact
        .{ .t = 49, .s = 64, .want_spec_off = 192, .want_total = 256 },
        .{ .t = 1, .s = 1, .want_spec_off = 128, .want_total = 192 },
    };
    const payload_buf: [128]u8 = @splat(0x5A);
    for (cases) |c| {
        const enc = try encode(&buf, payload_buf[0..c.t], payload_buf[0..c.s], opts);
        try std.testing.expectEqual(c.want_total, enc.len);
        try std.testing.expectEqual(@as(usize, 0), enc.len % SERIAL_DISK_SECTION_ALIGN);
        const dec = try decode(enc, .{
            .boundary_seq_len = opts.boundary_seq_len,
            .mrope_next_pos = opts.mrope_next_pos,
            .media_digest = opts.media_digest,
            .adapter_identity = opts.adapter_identity,
        });
        if (c.s > 0) {
            const soff = @intFromPtr(dec.spec.ptr) - @intFromPtr(enc.ptr);
            try std.testing.expectEqual(c.want_spec_off, soff);
            try std.testing.expectEqual(@as(usize, 0), soff % SERIAL_DISK_SECTION_ALIGN);
        } else {
            try std.testing.expectEqual(@as(usize, 0), dec.spec.len);
        }
    }
}

test "M9.25 serial disk envelope MROPE_NEXT_POS_ANY accepts custom multimodal mRoPE and rejects zero" {
    var buf: [256]u8 = undefined;
    const mm_opts: EncodeOptions = .{
        .boundary_seq_len = 512,
        .mrope_next_pos = 340,
        .media_digest = 0xCAFE_BABE,
        .adapter_identity = 42,
    };
    const mm_bytes = try encode(&buf, "vision-target", "vision-spec", mm_opts);

    // Wildcard lookup succeeds and surfaces exact stored mrope_next_pos (340).
    const views = try decode(mm_bytes, .{
        .boundary_seq_len = 512,
        .mrope_next_pos = MROPE_NEXT_POS_ANY,
        .media_digest = mm_opts.media_digest,
        .adapter_identity = mm_opts.adapter_identity,
    });
    try std.testing.expectEqual(@as(u32, 340), views.mrope_next_pos);
    try std.testing.expectEqualStrings("vision-target", views.target);
    try std.testing.expectEqualStrings("vision-spec", views.spec);

    // Explicit mismatch (512 != 340) fails closed with BoundaryMismatch.
    try std.testing.expectError(error.BoundaryMismatch, decode(mm_bytes, .{
        .boundary_seq_len = 512,
        .mrope_next_pos = 512,
        .media_digest = mm_opts.media_digest,
        .adapter_identity = mm_opts.adapter_identity,
    }));

    // Stored mrope_next_pos == 0 is rejected even under MROPE_NEXT_POS_ANY.
    var zero_buf: [256]u8 = undefined;
    const zero_bytes = try encode(&zero_buf, "t", "", .{
        .boundary_seq_len = 512,
        .mrope_next_pos = 0,
        .media_digest = mm_opts.media_digest,
        .adapter_identity = mm_opts.adapter_identity,
    });
    try std.testing.expectError(error.BoundaryMismatch, decode(zero_bytes, .{
        .boundary_seq_len = 512,
        .mrope_next_pos = MROPE_NEXT_POS_ANY,
        .media_digest = mm_opts.media_digest,
        .adapter_identity = mm_opts.adapter_identity,
    }));
}

test "M9.25 serial disk envelope rejects truncated and corrupt payloads" {
    var buf: [256]u8 = undefined;
    const opts: EncodeOptions = .{
        .boundary_seq_len = 512,
        .mrope_next_pos = 512,
        .media_digest = 7,
        .adapter_identity = 9,
    };
    const bytes = try encode(&buf, "abc", "def", opts);
    try std.testing.expectError(error.InvalidHeader, decode(bytes[0 .. bytes.len - 1], .{
        .boundary_seq_len = 512,
        .mrope_next_pos = 512,
        .media_digest = 7,
        .adapter_identity = 9,
    }));
    var corrupt: [256]u8 = undefined;
    @memcpy(corrupt[0..bytes.len], bytes);
    corrupt[SERIAL_DISK_ENVELOPE_HEADER_BYTES] ^= 0xff;
    try std.testing.expectError(error.ChecksumMismatch, decode(corrupt[0..bytes.len], .{
        .boundary_seq_len = 512,
        .mrope_next_pos = 512,
        .media_digest = 7,
        .adapter_identity = 9,
    }));
}
