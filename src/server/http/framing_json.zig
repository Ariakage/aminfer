//! HTTP/1.1 header/chunked framing, host/auth guards, ARM64 NEON JSON/string scanners,
//! `FixedWriter`, UTF-8/tool-call stream assemblers, `JsonReader`, and kqueue fd helpers.

const std = @import("std");
const chat_template = @import("../../model/chat_template.zig");
const HmacSha256 = std.crypto.auth.hmac.sha2.HmacSha256;
const types = @import("types.zig");

const Error = types.Error;
const MAX_JSON_DEPTH = types.MAX_JSON_DEPTH;
const MAX_TOOL_CALL_ID_BYTES = types.MAX_TOOL_CALL_ID_BYTES;
const MAX_TOOL_NAME_BYTES = types.MAX_TOOL_NAME_BYTES;
const ParseError = types.ParseError;

pub fn constantTimeEql(a: []const u8, b: []const u8) bool {
    const max_len = @max(a.len, b.len);
    var diff: usize = a.len ^ b.len;
    var i: usize = 0;
    while (i < max_len) : (i += 1) {
        const ba: u8 = if (i < a.len) a[i] else 0;
        const bb: u8 = if (i < b.len) b[i] else 0;
        diff |= @as(usize, ba ^ bb);
    }
    return diff == 0;
}

fn isSentenceTerm(b: u8) bool {
    return b == '.' or b == '!' or b == '?' or b == '\n';
}

/// Zero-alloc O(head + tail) CPU sentence extractor for `reasoning.summary = "concise"`.
pub fn extractConciseReasoningSummary(raw: []const u8, out: []u8) []const u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0 or out.len == 0) return "";
    if (trimmed.len <= 160 and trimmed.len <= out.len) {
        @memcpy(out[0..trimmed.len], trimmed);
        return out[0..trimmed.len];
    }

    // Head: up to end of first sentence, capped at 128 bytes.
    const head_limit = @min(trimmed.len, 128);
    var head_end: usize = head_limit;
    for (0..head_limit) |idx| {
        if (isSentenceTerm(trimmed[idx])) {
            if (idx > 0) {
                head_end = idx + 1;
                while (head_end < head_limit and isSentenceTerm(trimmed[head_end])) : (head_end += 1) {}
                break;
            }
        }
    }
    const head = std.mem.trimEnd(u8, trimmed[0..head_end], " \t\r\n");

    // Tail: up to last sentence, capped at 128 bytes.
    const tail_floor = if (trimmed.len > 128) trimmed.len - 128 else 0;
    var scan = trimmed.len;
    while (scan > tail_floor and isSentenceTerm(trimmed[scan - 1])) : (scan -= 1) {}
    var tail_start: usize = tail_floor;
    var j = scan;
    while (j > tail_floor) {
        j -= 1;
        if (isSentenceTerm(trimmed[j])) {
            tail_start = j + 1;
            break;
        }
    }
    const tail = std.mem.trim(u8, trimmed[tail_start..], " \t\r\n");

    if (head_end >= tail_start or tail.len == 0) {
        const take = @min(trimmed.len, out.len);
        @memcpy(out[0..take], trimmed[0..take]);
        return out[0..take];
    }

    var w = FixedWriter.init(out);
    w.writeAll(head) catch {
        const take = @min(head.len, out.len);
        @memcpy(out[0..take], head[0..take]);
        return out[0..take];
    };
    w.writeAll(" ... ") catch return w.written();
    w.writeAll(tail) catch {
        const rem = w.remaining();
        if (rem > 0) {
            const take = @min(tail.len, rem);
            @memcpy(out[w.pos .. w.pos + take], tail[0..take]);
            w.pos += take;
        }
        return w.written();
    };
    return w.written();
}

/// Initializes an HMAC-SHA256 state bound to `model_id` (`u32` LE length prefix
/// + `model_id` bytes) so Anthropic thinking signatures cannot replay across
/// models sharing `--api-key` (`ADR-0024` L69).
pub fn initThinkingHmac(key: *const [32]u8, model_id: []const u8) HmacSha256 {
    var mac = HmacSha256.init(key);
    var len_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_le, @intCast(model_id.len), .little);
    mac.update(&len_le);
    mac.update(model_id);
    return mac;
}

pub fn computeThinkingSignature(
    key: *const [32]u8,
    model_id: []const u8,
    thinking: []const u8,
    out_hex: *[64]u8,
) []const u8 {
    var mac = initThinkingHmac(key, model_id);
    mac.update(thinking);
    var tag: [32]u8 = undefined;
    mac.final(&tag);
    out_hex.* = std.fmt.bytesToHex(tag, .lower);
    return out_hex[0..];
}

pub fn verifyThinkingSignature(
    key: *const [32]u8,
    model_id: []const u8,
    thinking: []const u8,
    sig_hex: []const u8,
) bool {
    if (sig_hex.len != 64) return false;
    var provided: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&provided, sig_hex) catch return false;
    var mac = initThinkingHmac(key, model_id);
    mac.update(thinking);
    var expected: [32]u8 = undefined;
    mac.final(&expected);
    return std.crypto.timing_safe.eql([32]u8, expected, provided);
}

pub fn formatRfc3339Utc(unix_sec: i64, out: *[32]u8) []const u8 {
    const clamped: i64 = if (unix_sec < 0) 0 else unix_sec;
    const days: i64 = @divFloor(clamped, 86400);
    const rem_sec: u64 = @intCast(@mod(clamped, 86400));
    const hour: u64 = rem_sec / 3600;
    const minute: u64 = (rem_sec % 3600) / 60;
    const second: u64 = rem_sec % 60;

    const z: i64 = days + 719468;
    const era: i64 = @divFloor(z, 146097);
    const doe: u64 = @intCast(z - era * 146097);
    const yoe: u64 = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const y: i64 = @as(i64, @intCast(yoe)) + era * 400;
    const doy: u64 = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const mp: u64 = (5 * doy + 2) / 153;
    const day: u64 = doy - (153 * mp + 2) / 5 + 1;
    const month: u64 = if (mp < 10) mp + 3 else mp - 9;
    const year_i: i64 = y + @as(i64, if (month <= 2) 1 else 0);
    const year: u64 = @intCast(@max(@as(i64, 0), @min(year_i, 9999)));

    return std.fmt.bufPrint(out, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        year,
        month,
        day,
        hour,
        minute,
        second,
    }) catch "1970-01-01T00:00:00Z";
}

pub fn hexNibble(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

/// Decodes `%XX` URL percent-encoded bytes into `out` without heap allocation.
/// Literal `'+'` stays `'+'`; `%00`, truncated `%`, and non-hex escapes return
/// `error.InvalidPercentEncoding`.
pub fn percentDecodeUrlPath(
    raw: []const u8,
    out: []u8,
) error{ InvalidPercentEncoding, BufferTooSmall }![]const u8 {
    var out_len: usize = 0;
    var overflow = false;
    var i: usize = 0;
    while (i < raw.len) {
        const ch = raw[i];
        const decoded: u8 = if (ch == '%') blk: {
            if (i + 2 >= raw.len) return error.InvalidPercentEncoding;
            const hi = hexNibble(raw[i + 1]) orelse return error.InvalidPercentEncoding;
            const lo = hexNibble(raw[i + 2]) orelse return error.InvalidPercentEncoding;
            const val: u8 = (hi << 4) | lo;
            if (val == 0) return error.InvalidPercentEncoding;
            i += 3;
            break :blk val;
        } else blk: {
            if (ch == 0) return error.InvalidPercentEncoding;
            i += 1;
            break :blk ch;
        };

        if (out_len < out.len) {
            out[out_len] = decoded;
            out_len += 1;
        } else {
            overflow = true;
        }
    }
    if (overflow) return error.BufferTooSmall;
    return out[0..out_len];
}

const NeonVec16 = @Vector(16, u8);
const NeonVec8u16 = @Vector(8, u16);
const NeonVec8u8 = @Vector(8, u8);
const NeonShift4: @Vector(8, u4) = @splat(4);

inline fn neonBoolToMask(cond: @Vector(16, bool)) NeonVec16 {
    return @select(u8, cond, @as(NeonVec16, @splat(0xFF)), @as(NeonVec16, @splat(0)));
}

/// Compresses a 16-byte `0x00`/`0xFF` lane mask into a 64-bit nibble bitmask
/// (`4` bits per lane, lowering to ARM64 NEON `shrn v.8b, v.8h, #4`).
/// Compatible with `-Dcpu=apple_m1` through `apple_m5` without SVE.
inline fn neonMaskToU64(mask: NeonVec16) u64 {
    const pairs: NeonVec8u16 = @bitCast(mask);
    const nibbles: NeonVec8u8 = @truncate(pairs >> NeonShift4);
    return @bitCast(nibbles);
}

inline fn neonJsonSpecialMask(v: NeonVec16) NeonVec16 {
    return neonBoolToMask(v == @as(NeonVec16, @splat('"'))) |
        neonBoolToMask(v == @as(NeonVec16, @splat('\\'))) |
        neonBoolToMask(v < @as(NeonVec16, @splat(0x20)));
}

inline fn neonQuoteOrBackslashMask(v: NeonVec16) NeonVec16 {
    return neonBoolToMask(v == @as(NeonVec16, @splat('"'))) |
        neonBoolToMask(v == @as(NeonVec16, @splat('\\')));
}

inline fn neonJsonNonWsMask(v: NeonVec16) NeonVec16 {
    const is_ws = neonBoolToMask(v == @as(NeonVec16, @splat(' '))) |
        neonBoolToMask(v == @as(NeonVec16, @splat('\t'))) |
        neonBoolToMask(v == @as(NeonVec16, @splat('\r'))) |
        neonBoolToMask(v == @as(NeonVec16, @splat('\n')));
    return ~is_ws;
}

inline fn isJsonWsByte(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\r' or b == '\n';
}

/// Returns the byte offset of the first JSON string boundary or escape/control
/// byte (`"`, `\`, or `< 0x20`) in `bytes`, or `bytes.len` if none exists.
/// Uses 64-byte and 16-byte unrolled ARM64 NEON vectors with `< 16 B` scalar tail.
pub fn neonFindJsonStringSpecial(bytes: []const u8) usize {
    var pos: usize = 0;
    const len = bytes.len;

    while (pos + 64 <= len) : (pos += 64) {
        const m0 = neonJsonSpecialMask(bytes[pos..][0..16].*);
        const m1 = neonJsonSpecialMask(bytes[pos + 16 ..][0..16].*);
        const m2 = neonJsonSpecialMask(bytes[pos + 32 ..][0..16].*);
        const m3 = neonJsonSpecialMask(bytes[pos + 48 ..][0..16].*);
        const any = (m0 | m1) | (m2 | m3);
        if (@reduce(.Max, any) != 0) {
            const b0 = neonMaskToU64(m0);
            if (b0 != 0) return pos + (@as(usize, @ctz(b0)) >> 2);
            const b1 = neonMaskToU64(m1);
            if (b1 != 0) return pos + 16 + (@as(usize, @ctz(b1)) >> 2);
            const b2 = neonMaskToU64(m2);
            if (b2 != 0) return pos + 32 + (@as(usize, @ctz(b2)) >> 2);
            const b3 = neonMaskToU64(m3);
            return pos + 48 + (@as(usize, @ctz(b3)) >> 2);
        }
    }

    while (pos + 16 <= len) : (pos += 16) {
        const m = neonJsonSpecialMask(bytes[pos..][0..16].*);
        const u = neonMaskToU64(m);
        if (u != 0) return pos + (@as(usize, @ctz(u)) >> 2);
    }

    while (pos < len) : (pos += 1) {
        const b = bytes[pos];
        if (b == '"' or b == '\\' or b < 0x20) return pos;
    }
    return len;
}

/// Returns the byte offset of the first `"` or `\` in `bytes`, or `bytes.len`.
pub fn neonFindQuoteOrBackslash(bytes: []const u8) usize {
    var pos: usize = 0;
    const len = bytes.len;

    while (pos + 64 <= len) : (pos += 64) {
        const m0 = neonQuoteOrBackslashMask(bytes[pos..][0..16].*);
        const m1 = neonQuoteOrBackslashMask(bytes[pos + 16 ..][0..16].*);
        const m2 = neonQuoteOrBackslashMask(bytes[pos + 32 ..][0..16].*);
        const m3 = neonQuoteOrBackslashMask(bytes[pos + 48 ..][0..16].*);
        const any = (m0 | m1) | (m2 | m3);
        if (@reduce(.Max, any) != 0) {
            const b0 = neonMaskToU64(m0);
            if (b0 != 0) return pos + (@as(usize, @ctz(b0)) >> 2);
            const b1 = neonMaskToU64(m1);
            if (b1 != 0) return pos + 16 + (@as(usize, @ctz(b1)) >> 2);
            const b2 = neonMaskToU64(m2);
            if (b2 != 0) return pos + 32 + (@as(usize, @ctz(b2)) >> 2);
            const b3 = neonMaskToU64(m3);
            return pos + 48 + (@as(usize, @ctz(b3)) >> 2);
        }
    }

    while (pos + 16 <= len) : (pos += 16) {
        const m = neonQuoteOrBackslashMask(bytes[pos..][0..16].*);
        const u = neonMaskToU64(m);
        if (u != 0) return pos + (@as(usize, @ctz(u)) >> 2);
    }

    while (pos < len) : (pos += 1) {
        const b = bytes[pos];
        if (b == '"' or b == '\\') return pos;
    }
    return len;
}

/// Returns the byte offset of the first occurrence of `needle` in `bytes`, or `bytes.len`.
pub fn neonFindByte(bytes: []const u8, needle: u8) usize {
    var pos: usize = 0;
    const len = bytes.len;
    const target: NeonVec16 = @splat(needle);

    while (pos + 64 <= len) : (pos += 64) {
        const m0 = neonBoolToMask(@as(NeonVec16, bytes[pos..][0..16].*) == target);
        const m1 = neonBoolToMask(@as(NeonVec16, bytes[pos + 16 ..][0..16].*) == target);
        const m2 = neonBoolToMask(@as(NeonVec16, bytes[pos + 32 ..][0..16].*) == target);
        const m3 = neonBoolToMask(@as(NeonVec16, bytes[pos + 48 ..][0..16].*) == target);
        const any = (m0 | m1) | (m2 | m3);
        if (@reduce(.Max, any) != 0) {
            const b0 = neonMaskToU64(m0);
            if (b0 != 0) return pos + (@as(usize, @ctz(b0)) >> 2);
            const b1 = neonMaskToU64(m1);
            if (b1 != 0) return pos + 16 + (@as(usize, @ctz(b1)) >> 2);
            const b2 = neonMaskToU64(m2);
            if (b2 != 0) return pos + 32 + (@as(usize, @ctz(b2)) >> 2);
            const b3 = neonMaskToU64(m3);
            return pos + 48 + (@as(usize, @ctz(b3)) >> 2);
        }
    }

    while (pos + 16 <= len) : (pos += 16) {
        const m = neonBoolToMask(@as(NeonVec16, bytes[pos..][0..16].*) == target);
        const u = neonMaskToU64(m);
        if (u != 0) return pos + (@as(usize, @ctz(u)) >> 2);
    }

    while (pos < len) : (pos += 1) {
        if (bytes[pos] == needle) return pos;
    }
    return len;
}

/// Returns the byte offset of the first non-RFC-8259 whitespace byte
/// (not `' '`, `'\t'`, `'\r'`, or `'\n'`) in `bytes`, or `bytes.len`.
pub fn neonSkipJsonWhitespace(bytes: []const u8) usize {
    const len = bytes.len;
    if (len == 0 or !isJsonWsByte(bytes[0])) return 0;

    var pos: usize = 0;
    while (pos + 64 <= len) : (pos += 64) {
        const nw0 = neonJsonNonWsMask(bytes[pos..][0..16].*);
        const nw1 = neonJsonNonWsMask(bytes[pos + 16 ..][0..16].*);
        const nw2 = neonJsonNonWsMask(bytes[pos + 32 ..][0..16].*);
        const nw3 = neonJsonNonWsMask(bytes[pos + 48 ..][0..16].*);
        const any = (nw0 | nw1) | (nw2 | nw3);
        if (@reduce(.Max, any) != 0) {
            const b0 = neonMaskToU64(nw0);
            if (b0 != 0) return pos + (@as(usize, @ctz(b0)) >> 2);
            const b1 = neonMaskToU64(nw1);
            if (b1 != 0) return pos + 16 + (@as(usize, @ctz(b1)) >> 2);
            const b2 = neonMaskToU64(nw2);
            if (b2 != 0) return pos + 32 + (@as(usize, @ctz(b2)) >> 2);
            const b3 = neonMaskToU64(nw3);
            return pos + 48 + (@as(usize, @ctz(b3)) >> 2);
        }
    }

    while (pos + 16 <= len) : (pos += 16) {
        const nw = neonJsonNonWsMask(bytes[pos..][0..16].*);
        const u = neonMaskToU64(nw);
        if (u != 0) return pos + (@as(usize, @ctz(u)) >> 2);
    }

    while (pos < len and isJsonWsByte(bytes[pos])) : (pos += 1) {}
    return pos;
}

/// NEON-accelerated HTTP `\r\n` boundary scanner.
pub fn neonFindCrlf(bytes: []const u8) ?usize {
    if (bytes.len < 2) return null;
    var pos: usize = 0;
    const limit = bytes.len - 1;
    while (pos < limit) {
        const rel = neonFindByte(bytes[pos..limit], '\r');
        const idx = pos + rel;
        if (idx >= limit) return null;
        if (bytes[idx + 1] == '\n') return idx;
        pos = idx + 1;
    }
    return null;
}

/// NEON-accelerated HTTP header terminator (`\r\n\r\n`) scanner.
pub fn neonFindCrlfCrlf(bytes: []const u8) ?usize {
    if (bytes.len < 4) return null;
    var pos: usize = 0;
    const limit = bytes.len - 3;
    while (pos < limit) {
        const rel = neonFindByte(bytes[pos..limit], '\r');
        const idx = pos + rel;
        if (idx >= limit) return null;
        if (bytes[idx + 1] == '\n' and bytes[idx + 2] == '\r' and bytes[idx + 3] == '\n') {
            return idx;
        }
        pos = idx + 1;
    }
    return null;
}

// ---------------------------------------------------------------------------
// Zero-allocation fixed-slice writer & JSON escaping
// ---------------------------------------------------------------------------

pub const FixedWriter = struct {
    buf: []u8,
    pos: usize = 0,

    pub fn init(buf: []u8) FixedWriter {
        return .{ .buf = buf, .pos = 0 };
    }

    pub fn remaining(self: *const FixedWriter) usize {
        return self.buf.len - self.pos;
    }

    pub fn written(self: *const FixedWriter) []const u8 {
        return self.buf[0..self.pos];
    }

    pub fn writeByte(self: *FixedWriter, b: u8) error{BufferTooSmall}!void {
        if (self.pos >= self.buf.len) return error.BufferTooSmall;
        self.buf[self.pos] = b;
        self.pos += 1;
    }

    pub fn writeAll(self: *FixedWriter, bytes: []const u8) error{BufferTooSmall}!void {
        if (bytes.len > self.buf.len - self.pos) return error.BufferTooSmall;
        @memcpy(self.buf[self.pos .. self.pos + bytes.len], bytes);
        self.pos += bytes.len;
    }

    pub fn print(self: *FixedWriter, comptime fmt: []const u8, args: anytype) error{BufferTooSmall}!void {
        const s = std.fmt.bufPrint(self.buf[self.pos..], fmt, args) catch return error.BufferTooSmall;
        self.pos += s.len;
    }

    fn writeSanitizedUtf8(self: *FixedWriter, chunk: []const u8) error{BufferTooSmall}!void {
        if (std.unicode.utf8ValidateSlice(chunk)) {
            try self.writeAll(chunk);
            return;
        }
        var pos: usize = 0;
        while (pos < chunk.len) {
            if (chunk[pos] < 0x80) {
                const ascii_start = pos;
                while (pos < chunk.len and chunk[pos] < 0x80) : (pos += 1) {}
                try self.writeAll(chunk[ascii_start..pos]);
                continue;
            }
            const seq_len = Utf8StreamAssembler.utf8ExpectedLen(chunk[pos]);
            if (seq_len > 0 and pos + seq_len <= chunk.len and Utf8StreamAssembler.isValidUtf8Sequence(chunk[pos .. pos + seq_len])) {
                try self.writeAll(chunk[pos .. pos + seq_len]);
                pos += seq_len;
            } else {
                try self.writeAll("\xEF\xBF\xBD");
                pos += 1;
            }
        }
    }

    /// Writes `bytes` escaped for inside a JSON string literal (without outer quotes).
    /// Vectorized with 16-byte / 64-byte ARM64 NEON scanning (`C23`, ADR-0023),
    /// replacing any malformed UTF-8 sequences with U+FFFD (`L8`).
    pub fn writeJsonEscaped(self: *FixedWriter, bytes: []const u8) error{BufferTooSmall}!void {
        const hex = "0123456789abcdef";
        var run_start: usize = 0;
        while (run_start < bytes.len) {
            const span = neonFindJsonStringSpecial(bytes[run_start..]);
            if (span > 0) {
                try self.writeSanitizedUtf8(bytes[run_start .. run_start + span]);
            }
            const i = run_start + span;
            if (i >= bytes.len) break;
            const b = bytes[i];
            switch (b) {
                '"' => try self.writeAll("\\\""),
                '\\' => try self.writeAll("\\\\"),
                0x08 => try self.writeAll("\\b"),
                0x0c => try self.writeAll("\\f"),
                '\n' => try self.writeAll("\\n"),
                '\r' => try self.writeAll("\\r"),
                '\t' => try self.writeAll("\\t"),
                else => {
                    const esc = [6]u8{ '\\', 'u', '0', '0', hex[b >> 4], hex[b & 0x0f] };
                    try self.writeAll(&esc);
                },
            }
            run_start = i + 1;
        }
    }
};

// ---------------------------------------------------------------------------
// Zero-allocation incremental UTF-8 stream assembler (byte-level BPE safe)
// ---------------------------------------------------------------------------

/// Assembles arbitrary byte slices from byte-level BPE tokens into valid UTF-8
/// chunks without heap allocation. Buffers incomplete 1..3-byte trailing UTF-8
/// sequences until completion and replaces malformed bytes with U+FFFD.
pub const Utf8StreamAssembler = struct {
    carry: [4]u8 = undefined,
    carry_len: u8 = 0,

    pub fn reset(self: *Utf8StreamAssembler) void {
        self.carry_len = 0;
    }

    /// Consumes `input` bytes and invokes `emit_fn(ctx, valid_utf8_slice)` with
    /// one or more valid UTF-8 slices. Returns `false` immediately if `emit_fn`
    /// returns `false` (e.g. cancelled stream).
    pub fn push(
        self: *Utf8StreamAssembler,
        input: []const u8,
        ctx: anytype,
        comptime emit_fn: fn (@TypeOf(ctx), []const u8) bool,
    ) bool {
        var pos: usize = 0;

        // First resolve any carried incomplete leading sequence from previous calls.
        if (self.carry_len > 0) {
            const expected_len = utf8ExpectedLen(self.carry[0]);
            while (self.carry_len < expected_len and pos < input.len) {
                const b = input[pos];
                if ((b & 0xC0) != 0x80) {
                    // Truncated sequence interrupted by a non-continuation byte.
                    self.carry_len = 0;
                    if (!emit_fn(ctx, "\xEF\xBF\xBD")) return false;
                    break;
                }
                self.carry[self.carry_len] = b;
                self.carry_len += 1;
                pos += 1;
            }
            if (self.carry_len == expected_len and expected_len > 0) {
                const seq = self.carry[0..expected_len];
                self.carry_len = 0;
                if (isValidUtf8Sequence(seq)) {
                    if (!emit_fn(ctx, seq)) return false;
                } else {
                    if (!emit_fn(ctx, "\xEF\xBF\xBD")) return false;
                }
            }
            if (pos >= input.len) return true;
        }

        // Fast-path scan of the remaining bytes in `input[pos..]`.
        var valid_start: usize = pos;
        while (pos < input.len) {
            const b = input[pos];
            if (b < 0x80) {
                pos += 1;
                continue;
            }
            const seq_len = utf8ExpectedLen(b);
            if (seq_len == 0) {
                // Invalid leading byte.
                if (pos > valid_start) {
                    if (!emit_fn(ctx, input[valid_start..pos])) return false;
                }
                if (!emit_fn(ctx, "\xEF\xBF\xBD")) return false;
                pos += 1;
                valid_start = pos;
                continue;
            }
            if (pos + seq_len > input.len) {
                // Potential incomplete sequence at tail: verify all available trailing bytes
                // are continuation bytes; if so, carry them over.
                const rem = input[pos..];
                var all_cont = true;
                for (rem[1..]) |cb| {
                    if ((cb & 0xC0) != 0x80) {
                        all_cont = false;
                        break;
                    }
                }
                if (pos > valid_start) {
                    if (!emit_fn(ctx, input[valid_start..pos])) return false;
                }
                if (all_cont) {
                    @memcpy(self.carry[0..rem.len], rem);
                    self.carry_len = @intCast(rem.len);
                    return true;
                }
                if (!emit_fn(ctx, "\xEF\xBF\xBD")) return false;
                pos += 1;
                valid_start = pos;
                continue;
            }
            if (isValidUtf8Sequence(input[pos .. pos + seq_len])) {
                pos += seq_len;
            } else {
                if (pos > valid_start) {
                    if (!emit_fn(ctx, input[valid_start..pos])) return false;
                }
                if (!emit_fn(ctx, "\xEF\xBF\xBD")) return false;
                pos += 1;
                valid_start = pos;
            }
        }

        if (pos > valid_start) {
            if (!emit_fn(ctx, input[valid_start..pos])) return false;
        }
        return true;
    }

    /// Flushes any trailing incomplete sequence as U+FFFD at end-of-stream.
    pub fn flush(
        self: *Utf8StreamAssembler,
        ctx: anytype,
        comptime emit_fn: fn (@TypeOf(ctx), []const u8) bool,
    ) bool {
        if (self.carry_len == 0) return true;
        self.carry_len = 0;
        return emit_fn(ctx, "\xEF\xBF\xBD");
    }

    fn utf8ExpectedLen(first: u8) u8 {
        if (first < 0x80) return 1;
        if (first >= 0xC2 and first <= 0xDF) return 2;
        if (first >= 0xE0 and first <= 0xEF) return 3;
        if (first >= 0xF0 and first <= 0xF4) return 4;
        return 0;
    }

    fn isValidUtf8Sequence(seq: []const u8) bool {
        _ = std.unicode.utf8Decode(seq) catch return false;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Zero-allocation streaming `<think>...</think>` state machine
// ---------------------------------------------------------------------------

pub const StreamChannel = chat_template.StreamChannel;
pub const ThinkSplitter = chat_template.ThinkSplitter;

// ---------------------------------------------------------------------------
// Zero-allocation streaming `<tool_call>` parser (`C18`)
// ---------------------------------------------------------------------------

pub const ToolCallStreamEvent = union(enum) {
    text: []const u8,
    tool_start: struct {
        index: u16,
        id: []const u8,
        name: []const u8,
    },
    tool_args_delta: struct {
        index: u16,
        id: []const u8,
        delta: []const u8,
    },
    tool_end: struct {
        index: u16,
        id: []const u8,
        name: []const u8,
    },
};

/// Zero-allocation streaming `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`
/// parser that handles arbitrary token/byte fragmentation across `<tool_call>` tags,
/// extracts tool `name` and streams `arguments` JSON fragments incrementally as
/// `tool_start`, `tool_args_delta`, and `tool_end` events.
pub const ToolCallParser = struct {
    const OPEN_TAG = "<tool_call>";
    const CLOSE_TAG = "</tool_call>";
    const OPEN_INKLING = "<|content_invoke_tool_json|>";
    const CLOSE_INKLING = "<|end_message|>";
    const OPEN_HY4 = "<tool_call:opensource>";
    const CLOSE_HY4 = "</tool_call:opensource>";
    const WRAP_HY4_OPEN = "<tool_calls:opensource>";
    const WRAP_HY4_CLOSE = "</tool_calls:opensource>";
    const OPEN_DEEPSEEK = "<\xef\xbd\x9ctool\xe2\x96\x81call\xe2\x96\x81begin\xef\xbd\x9c>";
    const CLOSE_DEEPSEEK = "<\xef\xbd\x9ctool\xe2\x96\x81call\xe2\x96\x81end\xef\xbd\x9c>";
    const WRAP_DEEPSEEK_OPEN = "<\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81begin\xef\xbd\x9c>";
    const WRAP_DEEPSEEK_CLOSE = "<\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81end\xef\xbd\x9c>";
    const DEEPSEEK_SEP = "<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>";
    const INKLING_MODEL_TAG = "<|message_model|>";
    const INKLING_TEXT_TAG = "<|content_text|>";
    const INKLING_EOS_TAG = "<|content_model_end_sampling|>";
    const MAX_TAG_LEN: usize = 32;

    const ActiveFormat = enum(u8) {
        qwen = 0,
        inkling2 = 1,
        hy4 = 2,
        deepseek = 3,
    };

    const Mode = enum(u8) {
        outside = 0,
        inside_preamble = 1,
        streaming_args = 2,
        inside_tail = 3,
        inside_hy4_xml = 4,
        inkling_header = 5,
    };

    dialect: chat_template.Dialect = .chatml,
    active_format: ActiveFormat = .qwen,
    mode: Mode = .outside,
    pending: [MAX_TAG_LEN]u8 = undefined,
    pending_len: u8 = 0,
    header_buf: [MAX_TOOL_NAME_BYTES]u8 = undefined,
    header_len: u8 = 0,
    has_header_name: bool = false,
    preamble_buf: [512]u8 = undefined,
    preamble_len: u16 = 0,
    hy4_buf: [2048]u8 = undefined,
    hy4_len: u16 = 0,
    name_buf: [MAX_TOOL_NAME_BYTES]u8 = undefined,
    name_len: u8 = 0,
    id_buf: [MAX_TOOL_CALL_ID_BYTES]u8 = undefined,
    id_len: u8 = 0,
    request_id: u64 = 0,
    call_count: u16 = 0,
    active_index: u16 = 0,
    args_is_string: bool = false,
    args_brace_depth: i32 = 0,
    args_in_string: bool = false,
    args_escape: bool = false,
    args_started: bool = false,
    emitted_any_args: bool = false,

    pub fn reset(self: *ToolCallParser, request_id: u64) void {
        self.resetForDialect(request_id, .chatml);
    }

    pub fn resetForDialect(self: *ToolCallParser, request_id: u64, dialect: chat_template.Dialect) void {
        self.dialect = dialect;
        self.active_format = .qwen;
        self.mode = .outside;
        self.pending_len = 0;
        self.header_len = 0;
        self.has_header_name = false;
        self.preamble_len = 0;
        self.hy4_len = 0;
        self.name_len = 0;
        self.id_len = 0;
        self.request_id = request_id;
        self.call_count = 0;
        self.active_index = 0;
        self.args_is_string = false;
        self.args_brace_depth = 0;
        self.args_in_string = false;
        self.args_escape = false;
        self.args_started = false;
        self.emitted_any_args = false;
    }

    pub fn hasToolCalls(self: *const ToolCallParser) bool {
        return self.call_count > 0;
    }

    fn formatCallId(self: *ToolCallParser, idx: u16) []const u8 {
        var w = FixedWriter.init(&self.id_buf);
        w.print("call_{d}_{d}", .{ self.request_id, idx }) catch {
            self.id_len = 0;
            return "";
        };
        self.id_len = @intCast(w.pos);
        return self.id_buf[0..self.id_len];
    }

    pub fn idSlice(self: *const ToolCallParser) []const u8 {
        return self.id_buf[0..self.id_len];
    }

    pub fn nameSlice(self: *const ToolCallParser) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    inline fn activeCloseTag(self: *const ToolCallParser) []const u8 {
        return switch (self.active_format) {
            .qwen => CLOSE_TAG,
            .inkling2 => CLOSE_INKLING,
            .hy4 => CLOSE_HY4,
            .deepseek => CLOSE_DEEPSEEK,
        };
    }

    fn matchOutsideTag(self: *const ToolCallParser, cand: []const u8) enum {
        none,
        prefix,
        open_qwen,
        open_inkling,
        open_hy4,
        open_deepseek,
        inkling_model,
        strip_tag,
    } {
        if (std.mem.eql(u8, cand, OPEN_TAG)) return .open_qwen;
        if (std.mem.eql(u8, cand, OPEN_INKLING)) return .open_inkling;
        if (std.mem.eql(u8, cand, OPEN_HY4)) return .open_hy4;
        if (std.mem.eql(u8, cand, OPEN_DEEPSEEK)) return .open_deepseek;

        const strip_hy4 = (self.dialect == .hy4);
        const strip_ink = (self.dialect == .inkling2);
        if (std.mem.eql(u8, cand, WRAP_DEEPSEEK_OPEN) or std.mem.eql(u8, cand, WRAP_DEEPSEEK_CLOSE)) return .strip_tag;
        if (strip_hy4 and (std.mem.eql(u8, cand, WRAP_HY4_OPEN) or std.mem.eql(u8, cand, WRAP_HY4_CLOSE))) return .strip_tag;
        if (strip_ink and std.mem.eql(u8, cand, INKLING_MODEL_TAG)) return .inkling_model;
        if (strip_ink and (std.mem.eql(u8, cand, INKLING_TEXT_TAG) or std.mem.eql(u8, cand, INKLING_EOS_TAG) or std.mem.eql(u8, cand, CLOSE_INKLING))) return .strip_tag;

        if ((cand.len < OPEN_TAG.len and std.mem.startsWith(u8, OPEN_TAG, cand)) or
            (cand.len < OPEN_INKLING.len and std.mem.startsWith(u8, OPEN_INKLING, cand)) or
            (cand.len < OPEN_HY4.len and std.mem.startsWith(u8, OPEN_HY4, cand)) or
            (cand.len < OPEN_DEEPSEEK.len and std.mem.startsWith(u8, OPEN_DEEPSEEK, cand)) or
            (cand.len < WRAP_DEEPSEEK_OPEN.len and std.mem.startsWith(u8, WRAP_DEEPSEEK_OPEN, cand)) or
            (cand.len < WRAP_DEEPSEEK_CLOSE.len and std.mem.startsWith(u8, WRAP_DEEPSEEK_CLOSE, cand)) or
            (strip_hy4 and ((cand.len < WRAP_HY4_OPEN.len and std.mem.startsWith(u8, WRAP_HY4_OPEN, cand)) or
                (cand.len < WRAP_HY4_CLOSE.len and std.mem.startsWith(u8, WRAP_HY4_CLOSE, cand)))) or
            (strip_ink and ((cand.len < INKLING_MODEL_TAG.len and std.mem.startsWith(u8, INKLING_MODEL_TAG, cand)) or
                (cand.len < INKLING_TEXT_TAG.len and std.mem.startsWith(u8, INKLING_TEXT_TAG, cand)) or
                (cand.len < INKLING_EOS_TAG.len and std.mem.startsWith(u8, INKLING_EOS_TAG, cand)) or
                (cand.len < CLOSE_INKLING.len and std.mem.startsWith(u8, CLOSE_INKLING, cand)))))
        {
            return .prefix;
        }
        return .none;
    }

    fn beginOpenToolCall(self: *ToolCallParser, fmt: ActiveFormat) void {
        self.pending_len = 0;
        self.active_format = fmt;
        self.mode = if (fmt == .hy4) .inside_hy4_xml else .inside_preamble;
        self.preamble_len = 0;
        self.hy4_len = 0;
        if (fmt == .inkling2 and self.header_len > 0) {
            const trimmed = std.mem.trim(u8, self.header_buf[0..self.header_len], " \t\r\n");
            if (trimmed.len > 0) {
                const nlen = @min(trimmed.len, self.name_buf.len);
                @memcpy(self.name_buf[0..nlen], trimmed[0..nlen]);
                self.name_len = @intCast(nlen);
                self.has_header_name = true;
            } else {
                self.name_len = 0;
                self.has_header_name = false;
            }
        } else {
            self.name_len = 0;
            self.has_header_name = false;
        }
        self.header_len = 0;
        self.args_is_string = false;
        self.args_brace_depth = 0;
        self.args_in_string = false;
        self.args_escape = false;
        self.args_started = false;
        self.emitted_any_args = false;
    }

    pub fn feed(
        self: *ToolCallParser,
        chunk: []const u8,
        ctx: anytype,
        comptime emit_fn: anytype,
    ) !void {
        var i: usize = 0;
        while (i < chunk.len) {
            if (self.mode == .inkling_header and self.pending_len == 0) {
                if (std.mem.indexOfScalarPos(u8, chunk, i, '<')) |lt| {
                    const seg = chunk[i..lt];
                    if (self.header_len + seg.len <= self.header_buf.len) {
                        @memcpy(self.header_buf[self.header_len..][0..seg.len], seg);
                        self.header_len += @intCast(seg.len);
                        self.pending[0] = '<';
                        self.pending_len = 1;
                        i = lt + 1;
                    } else {
                        const prev_h = self.header_buf[0..self.header_len];
                        self.header_len = 0;
                        self.mode = .outside;
                        if (prev_h.len > 0) try emit_fn(ctx, ToolCallStreamEvent{ .text = prev_h });
                        if (seg.len > 0) try emit_fn(ctx, ToolCallStreamEvent{ .text = seg });
                        self.pending[0] = '<';
                        self.pending_len = 1;
                        i = lt + 1;
                    }
                } else {
                    const seg = chunk[i..];
                    if (self.header_len + seg.len <= self.header_buf.len) {
                        @memcpy(self.header_buf[self.header_len..][0..seg.len], seg);
                        self.header_len += @intCast(seg.len);
                        return;
                    }
                    const prev_h = self.header_buf[0..self.header_len];
                    self.header_len = 0;
                    self.mode = .outside;
                    if (prev_h.len > 0) try emit_fn(ctx, ToolCallStreamEvent{ .text = prev_h });
                    if (seg.len > 0) try emit_fn(ctx, ToolCallStreamEvent{ .text = seg });
                    return;
                }
                continue;
            }
            if (self.mode == .outside or self.mode == .inkling_header) {
                if (self.pending_len == 0) {
                    if (std.mem.indexOfScalarPos(u8, chunk, i, '<')) |lt| {
                        if (lt > i) {
                            try emit_fn(ctx, ToolCallStreamEvent{ .text = chunk[i..lt] });
                        }
                        self.pending[0] = '<';
                        self.pending_len = 1;
                        i = lt + 1;
                    } else {
                        try emit_fn(ctx, ToolCallStreamEvent{ .text = chunk[i..] });
                        return;
                    }
                } else {
                    const b = chunk[i];
                    if (self.pending_len < MAX_TAG_LEN) {
                        self.pending[self.pending_len] = b;
                        const cand = self.pending[0 .. self.pending_len + 1];
                        switch (self.matchOutsideTag(cand)) {
                            .prefix => {
                                self.pending_len += 1;
                                i += 1;
                            },
                            .open_qwen => {
                                i += 1;
                                self.beginOpenToolCall(.qwen);
                            },
                            .open_inkling => {
                                i += 1;
                                self.beginOpenToolCall(.inkling2);
                            },
                            .open_hy4 => {
                                i += 1;
                                self.beginOpenToolCall(.hy4);
                            },
                            .open_deepseek => {
                                i += 1;
                                self.beginOpenToolCall(.deepseek);
                            },
                            .inkling_model => {
                                self.pending_len = 0;
                                self.header_len = 0;
                                self.mode = .inkling_header;
                                i += 1;
                            },
                            .strip_tag => {
                                self.pending_len = 0;
                                self.header_len = 0;
                                self.mode = .outside;
                                i += 1;
                            },
                            .none => {
                                if (self.mode == .inkling_header) {
                                    const prev_h = self.header_buf[0..self.header_len];
                                    self.header_len = 0;
                                    self.mode = .outside;
                                    if (prev_h.len > 0) try emit_fn(ctx, ToolCallStreamEvent{ .text = prev_h });
                                }
                                const flushed = self.pending[0..self.pending_len];
                                self.pending_len = 0;
                                try emit_fn(ctx, ToolCallStreamEvent{ .text = flushed });
                            },
                        }
                    } else {
                        if (self.mode == .inkling_header) {
                            const prev_h = self.header_buf[0..self.header_len];
                            self.header_len = 0;
                            self.mode = .outside;
                            if (prev_h.len > 0) try emit_fn(ctx, ToolCallStreamEvent{ .text = prev_h });
                        }
                        const flushed = self.pending[0..self.pending_len];
                        self.pending_len = 0;
                        try emit_fn(ctx, ToolCallStreamEvent{ .text = flushed });
                    }
                }
                continue;
            }

            // Inside active tool call: scan for `activeCloseTag()` across chunks.
            const b = chunk[i];
            i += 1;
            const ctag = self.activeCloseTag();
            if (self.pending_len == 0) {
                if (b == '<' and !self.args_in_string) {
                    self.pending[0] = '<';
                    self.pending_len = 1;
                } else {
                    try self.consumeInsideByte(b, ctx, emit_fn);
                }
            } else {
                if (self.pending_len < ctag.len and b == ctag[self.pending_len]) {
                    self.pending[self.pending_len] = b;
                    self.pending_len += 1;
                    if (self.pending_len == ctag.len) {
                        self.pending_len = 0;
                        try self.finishActiveCall(ctx, emit_fn);
                        self.mode = .outside;
                    }
                } else {
                    // Flush false prefix bytes into current inside mode, then re-handle `b`!
                    var tmp: [MAX_TAG_LEN]u8 = undefined;
                    const n = self.pending_len;
                    @memcpy(tmp[0..n], self.pending[0..n]);
                    self.pending_len = 0;
                    for (tmp[0..n]) |pb| {
                        try self.consumeInsideByte(pb, ctx, emit_fn);
                    }
                    if (b == '<' and !self.args_in_string) {
                        self.pending[0] = '<';
                        self.pending_len = 1;
                    } else {
                        try self.consumeInsideByte(b, ctx, emit_fn);
                    }
                }
            }
        }
    }

    fn consumeInsideByte(
        self: *ToolCallParser,
        b: u8,
        ctx: anytype,
        comptime emit_fn: anytype,
    ) !void {
        switch (self.mode) {
            .outside, .inkling_header => unreachable,
            .inside_tail => {},
            .inside_hy4_xml => {
                if (self.hy4_len < self.hy4_buf.len) {
                    self.hy4_buf[self.hy4_len] = b;
                    self.hy4_len += 1;
                }
            },
            .inside_preamble => {
                if (self.preamble_len < self.preamble_buf.len) {
                    self.preamble_buf[self.preamble_len] = b;
                    self.preamble_len += 1;
                }
                try self.tryStartStreamingArgs(ctx, emit_fn);
            },
            .streaming_args => {
                try self.consumeArgByte(b, ctx, emit_fn);
            },
        }
    }

    fn tryStartStreamingArgs(
        self: *ToolCallParser,
        ctx: anytype,
        comptime emit_fn: anytype,
    ) !void {
        const buf = self.preamble_buf[0..self.preamble_len];
        // Locate `"name"` value first (if not yet captured).
        if (self.name_len == 0) {
            if (self.active_format == .deepseek) {
                if (std.mem.indexOf(u8, buf, DEEPSEEK_SEP)) |sep_pos| {
                    const after_sep = buf[sep_pos + DEEPSEEK_SEP.len ..];
                    if (std.mem.indexOfAny(u8, after_sep, "\n{`")) |end_pos| {
                        const ds_name = std.mem.trim(u8, after_sep[0..end_pos], " \t\r");
                        if (ds_name.len > 0) {
                            const nlen = @min(ds_name.len, self.name_buf.len);
                            @memcpy(self.name_buf[0..nlen], ds_name[0..nlen]);
                            self.name_len = @intCast(nlen);
                            self.has_header_name = true;
                        }
                    }
                }
            } else if (findJsonStringField(buf, "name", &self.name_buf)) |n_slice| {
                self.name_len = @intCast(n_slice.len);
            }
        }
        if (self.name_len == 0) return;

        // Locate `"arguments"`, `"args"` (Inkling 2), or `"input"` key followed by `:` and first value byte!
        var val_pos_opt: ?usize = null;
        if (self.active_format == .deepseek and self.has_header_name) {
            if (std.mem.indexOf(u8, buf, DEEPSEEK_SEP)) |sep_pos| {
                const after_sep = buf[sep_pos + DEEPSEEK_SEP.len ..];
                if (std.mem.indexOfScalar(u8, after_sep, '{')) |rel_brace| {
                    val_pos_opt = sep_pos + DEEPSEEK_SEP.len + rel_brace;
                }
            }
        } else {
            val_pos_opt = findJsonFieldValueStart(buf, "arguments") orelse
                findJsonFieldValueStart(buf, "args") orelse
                findJsonFieldValueStart(buf, "input");
        }
        if (val_pos_opt == null and self.active_format == .inkling2 and self.has_header_name) {
            // Inkling 2 recipient-header form: `<|message_model|>{tool_name}<|content_invoke_tool_json|>{"city":"Tokyo"}<|end_message|>`
            const trimmed_start = std.mem.indexOfScalar(u8, buf, '{');
            if (trimmed_start) |brace_pos| {
                const rest = buf[brace_pos + 1 ..];
                if (std.mem.indexOfScalar(u8, rest, ':') != null or std.mem.indexOfScalar(u8, rest, '}') != null) {
                    const has_args_wrapper_key = (std.mem.indexOf(u8, rest, "\"args\"") != null) or
                        (std.mem.indexOf(u8, rest, "\"arguments\"") != null) or
                        (std.mem.indexOf(u8, rest, "\"input\"") != null);
                    if (!has_args_wrapper_key) {
                        if (findJsonFieldValueStart(buf, "name") != null) {
                            var parsed_name_buf: [MAX_TOOL_NAME_BYTES]u8 = undefined;
                            if (findJsonStringField(buf, "name", &parsed_name_buf)) |pn| {
                                if (!std.mem.eql(u8, pn, self.nameSlice()) or std.mem.indexOfScalar(u8, rest, '}') != null) {
                                    val_pos_opt = brace_pos;
                                }
                            }
                        } else {
                            val_pos_opt = brace_pos;
                        }
                    }
                }
            }
        }
        const val_pos = val_pos_opt orelse return;
        if (val_pos >= buf.len) return;

        const first_b = buf[val_pos];
        if (first_b == ' ' or first_b == '\t' or first_b == '\r' or first_b == '\n') return;

        self.active_index = self.call_count;
        self.call_count += 1;
        const call_id = self.formatCallId(self.active_index);

        try emit_fn(ctx, ToolCallStreamEvent{ .tool_start = .{
            .index = self.active_index,
            .id = call_id,
            .name = self.nameSlice(),
        } });

        self.mode = .streaming_args;
        self.args_started = true;
        self.args_is_string = (first_b == '"');
        self.args_brace_depth = 0;
        self.args_in_string = false;
        self.args_escape = false;

        // Replay bytes from `val_pos` onward (`val_pos .. buf.len`) through `consumeArgByte`!
        var replay_copy: [512]u8 = undefined;
        const replay_len = buf.len - val_pos;
        @memcpy(replay_copy[0..replay_len], buf[val_pos..]);
        self.preamble_len = 0;
        for (replay_copy[0..replay_len]) |rb| {
            if (self.mode != .streaming_args) break;
            try self.consumeArgByte(rb, ctx, emit_fn);
        }
    }

    fn consumeArgByte(
        self: *ToolCallParser,
        b: u8,
        ctx: anytype,
        comptime emit_fn: anytype,
    ) !void {
        if (self.args_is_string) {
            // Arguments provided as an escaped JSON string: `"{\"a\":1}"` -> emit unescaped inner bytes.
            if (!self.args_in_string) {
                if (b == '"') self.args_in_string = true;
                return;
            }
            if (self.args_escape) {
                self.args_escape = false;
                const unesc: u8 = switch (b) {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '"' => '"',
                    '\\' => '\\',
                    '/' => '/',
                    else => b,
                };
                const one = [1]u8{unesc};
                self.emitted_any_args = true;
                try emit_fn(ctx, ToolCallStreamEvent{ .tool_args_delta = .{
                    .index = self.active_index,
                    .id = self.idSlice(),
                    .delta = &one,
                } });
                return;
            }
            if (b == '\\') {
                self.args_escape = true;
                return;
            }
            if (b == '"') {
                self.args_in_string = false;
                self.mode = .inside_tail;
                return;
            }
            const one = [1]u8{b};
            self.emitted_any_args = true;
            try emit_fn(ctx, ToolCallStreamEvent{ .tool_args_delta = .{
                .index = self.active_index,
                .id = self.idSlice(),
                .delta = &one,
            } });
            return;
        }

        // Standard JSON object/array/primitive arguments: track nested `{}`/`[]` depth and strings.
        if (self.args_in_string) {
            if (self.args_escape) {
                self.args_escape = false;
            } else if (b == '\\') {
                self.args_escape = true;
            } else if (b == '"') {
                self.args_in_string = false;
            }
        } else {
            if (b == '"') {
                self.args_in_string = true;
            } else if (b == '{' or b == '[') {
                self.args_brace_depth += 1;
            } else if (b == '}' or b == ']') {
                self.args_brace_depth -= 1;
            }
        }

        const one = [1]u8{b};
        self.emitted_any_args = true;
        try emit_fn(ctx, ToolCallStreamEvent{ .tool_args_delta = .{
            .index = self.active_index,
            .id = self.idSlice(),
            .delta = &one,
        } });

        if (!self.args_in_string and self.args_brace_depth == 0) {
            self.mode = .inside_tail;
        }
    }

    fn emitHy4XmlToolCall(
        self: *ToolCallParser,
        ctx: anytype,
        comptime emit_fn: anytype,
    ) !void {
        const xml = self.hy4_buf[0..self.hy4_len];
        const first_key_pos = std.mem.indexOf(u8, xml, "<arg_key:opensource>") orelse xml.len;
        const fn_name = std.mem.trim(u8, xml[0..first_key_pos], " \t\r\n");
        if (fn_name.len == 0) {
            self.hy4_len = 0;
            return;
        }
        const nlen = @min(fn_name.len, self.name_buf.len);
        @memcpy(self.name_buf[0..nlen], fn_name[0..nlen]);
        self.name_len = @intCast(nlen);

        self.active_index = self.call_count;
        self.call_count += 1;
        const call_id = self.formatCallId(self.active_index);

        try emit_fn(ctx, ToolCallStreamEvent{ .tool_start = .{
            .index = self.active_index,
            .id = call_id,
            .name = self.nameSlice(),
        } });

        var jbuf: [2048]u8 = undefined;
        const args_json = formatHy4ArgsJson(xml, first_key_pos, &jbuf) catch |err| switch (err) {
            error.BufferTooSmall => "{}",
        };

        try emit_fn(ctx, ToolCallStreamEvent{ .tool_args_delta = .{
            .index = self.active_index,
            .id = call_id,
            .delta = args_json,
        } });
        try emit_fn(ctx, ToolCallStreamEvent{ .tool_end = .{
            .index = self.active_index,
            .id = call_id,
            .name = self.nameSlice(),
        } });
        self.hy4_len = 0;
    }

    fn formatHy4ArgsJson(xml: []const u8, first_key_pos: usize, out: []u8) error{BufferTooSmall}![]const u8 {
        const KEY_OPEN = "<arg_key:opensource>";
        const KEY_CLOSE = "</arg_key:opensource>";
        const VAL_OPEN = "<arg_value:opensource>";
        const VAL_CLOSE = "</arg_value:opensource>";

        var jw = FixedWriter.init(out);
        try jw.writeByte('{');
        var pos: usize = first_key_pos;
        var first_arg = true;
        while (pos < xml.len) {
            const ko = std.mem.indexOfPos(u8, xml, pos, KEY_OPEN) orelse break;
            const k_start = ko + KEY_OPEN.len;
            const kc = std.mem.indexOfPos(u8, xml, k_start, KEY_CLOSE) orelse break;
            const k_raw = std.mem.trim(u8, xml[k_start..kc], " \t\r\n");
            const vo = std.mem.indexOfPos(u8, xml, kc + KEY_CLOSE.len, VAL_OPEN) orelse break;
            const v_start = vo + VAL_OPEN.len;
            const vc = std.mem.indexOfPos(u8, xml, v_start, VAL_CLOSE) orelse break;
            const v_raw = xml[v_start..vc];
            const v_trim = std.mem.trim(u8, v_raw, " \t\r\n");
            pos = vc + VAL_CLOSE.len;

            if (!first_arg) try jw.writeByte(',');
            first_arg = false;
            try jw.writeByte('"');
            try jw.writeJsonEscaped(k_raw);
            try jw.writeAll("\":");
            if (isRawJsonLiteral(v_trim)) {
                try jw.writeAll(v_trim);
            } else {
                try jw.writeByte('"');
                try jw.writeJsonEscaped(v_raw);
                try jw.writeByte('"');
            }
        }
        try jw.writeByte('}');
        return jw.written();
    }

    fn isRawJsonLiteral(s: []const u8) bool {
        if (s.len == 0) return false;
        if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "null")) return true;
        if ((s[0] == '{' and s[s.len - 1] == '}') or (s[0] == '[' and s[s.len - 1] == ']')) return true;
        if (s[0] == '-' or (s[0] >= '0' and s[0] <= '9')) {
            _ = std.fmt.parseFloat(f64, s) catch return false;
            return true;
        }
        return false;
    }

    fn finishActiveCall(
        self: *ToolCallParser,
        ctx: anytype,
        comptime emit_fn: anytype,
    ) !void {
        if (self.mode == .inside_hy4_xml) {
            try self.emitHy4XmlToolCall(ctx, emit_fn);
            return;
        }
        if (self.mode == .inside_preamble) {
            const raw_pre = std.mem.trim(u8, self.preamble_buf[0..self.preamble_len], " \t\r\n");
            // Arguments omitted (`{"name": "ping"}`) or raw Inkling 2 header-named args (`{"city":"Tokyo"}`):
            if (self.name_len == 0) {
                if (findJsonStringField(raw_pre, "name", &self.name_buf)) |ns| {
                    self.name_len = @intCast(ns.len);
                }
            }
            if (self.name_len > 0) {
                self.active_index = self.call_count;
                self.call_count += 1;
                const call_id = self.formatCallId(self.active_index);
                try emit_fn(ctx, ToolCallStreamEvent{ .tool_start = .{
                    .index = self.active_index,
                    .id = call_id,
                    .name = self.nameSlice(),
                } });
                const raw_args: []const u8 = if (self.active_format == .inkling2 and self.has_header_name and raw_pre.len > 0 and raw_pre[0] == '{')
                    raw_pre
                else
                    "{}";
                try emit_fn(ctx, ToolCallStreamEvent{ .tool_args_delta = .{
                    .index = self.active_index,
                    .id = call_id,
                    .delta = raw_args,
                } });
                try emit_fn(ctx, ToolCallStreamEvent{ .tool_end = .{
                    .index = self.active_index,
                    .id = call_id,
                    .name = self.nameSlice(),
                } });
            }
            self.preamble_len = 0;
            self.has_header_name = false;
            return;
        }

        if (self.args_started) {
            if (!self.emitted_any_args) {
                try emit_fn(ctx, ToolCallStreamEvent{ .tool_args_delta = .{
                    .index = self.active_index,
                    .id = self.idSlice(),
                    .delta = "{}",
                } });
            }
            try emit_fn(ctx, ToolCallStreamEvent{ .tool_end = .{
                .index = self.active_index,
                .id = self.idSlice(),
                .name = self.nameSlice(),
            } });
        }
        self.args_started = false;
        self.has_header_name = false;
        self.preamble_len = 0;
    }

    pub fn flush(
        self: *ToolCallParser,
        ctx: anytype,
        comptime emit_fn: anytype,
    ) !void {
        if (self.mode == .inkling_header) {
            if (self.header_len > 0) {
                const fl_h = self.header_buf[0..self.header_len];
                self.header_len = 0;
                try emit_fn(ctx, ToolCallStreamEvent{ .text = fl_h });
            }
            if (self.pending_len > 0) {
                const fl = self.pending[0..self.pending_len];
                self.pending_len = 0;
                try emit_fn(ctx, ToolCallStreamEvent{ .text = fl });
            }
            self.mode = .outside;
            return;
        }
        if (self.mode == .outside) {
            if (self.pending_len > 0) {
                const fl = self.pending[0..self.pending_len];
                self.pending_len = 0;
                try emit_fn(ctx, ToolCallStreamEvent{ .text = fl });
            }
            return;
        }
        // Unclosed `<tool_call>` at EOF: close gracefully if active.
        self.pending_len = 0;
        try self.finishActiveCall(ctx, emit_fn);
        self.mode = .outside;
    }
};

pub fn findJsonFieldValueStart(buf: []const u8, field_name: []const u8) ?usize {
    var i: usize = 0;
    while (i < buf.len) {
        const rel_quote = neonFindByte(buf[i..], '"');
        i += rel_quote;
        if (i >= buf.len) return null;
        const key_start = i + 1;
        i += 1;
        while (i < buf.len) {
            i += neonFindQuoteOrBackslash(buf[i..]);
            if (i >= buf.len) break;
            if (buf[i] == '\\') {
                i += 2;
                continue;
            }
            // buf[i] == '"'
            break;
        }
        if (i >= buf.len) return null;
        const key_slice = buf[key_start..i];
        i += 1; // skip closing '"'
        var j = i + neonSkipJsonWhitespace(buf[i..]);
        if (j < buf.len and buf[j] == ':') {
            j += 1;
            j += neonSkipJsonWhitespace(buf[j..]);
            if (std.mem.eql(u8, key_slice, field_name)) {
                return if (j < buf.len) j else null;
            }
        }
    }
    return null;
}

pub fn findJsonStringField(buf: []const u8, field_name: []const u8, dst: []u8) ?[]const u8 {
    const start = findJsonFieldValueStart(buf, field_name) orelse return null;
    if (start >= buf.len or buf[start] != '"') return null;
    var r = JsonReader{ .src = buf[start..] };
    return r.readSmallString(dst) catch null;
}

/// Depth-1 top-level JSON object string field pre-scan (`F24`).
/// Unescapes object keys, skips keys `> 64 B`, and skips nested values without
/// descending into `input`/`messages`/`tools`/`metadata` objects or string literals.
pub fn findTopLevelJsonStringField(buf: []const u8, field_name: []const u8, dst: []u8) ?[]const u8 {
    var r = JsonReader{ .src = buf };
    r.expectByte('{') catch return null;
    if (r.peek() == '}') return null;
    while (true) {
        var key_buf: [64]u8 = undefined;
        const maybe_key = r.readKeyOrSkip(&key_buf) catch return null;
        r.expectByte(':') catch return null;
        if (maybe_key) |k| {
            if (std.mem.eql(u8, k, field_name)) {
                if (r.consumeKeyword("null")) return null;
                if (r.peek() != '"') return null;
                return r.readSmallString(dst) catch null;
            }
        }
        r.skipValue(1) catch return null;
        const sep = r.peek() orelse return null;
        if (sep == ',') {
            r.pos += 1;
        } else {
            return null;
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-allocation RFC 8259 JSON parser & ChatML request decoder
// ---------------------------------------------------------------------------

pub const JsonReader = struct {
    src: []const u8,
    pos: usize = 0,

    pub fn skipWs(self: *JsonReader) void {
        self.pos += neonSkipJsonWhitespace(self.src[self.pos..]);
    }

    pub fn peek(self: *JsonReader) ?u8 {
        self.skipWs();
        if (self.pos >= self.src.len) return null;
        return self.src[self.pos];
    }

    pub fn expectByte(self: *JsonReader, expected: u8) ParseError!void {
        self.skipWs();
        if (self.pos >= self.src.len or self.src[self.pos] != expected) {
            return error.InvalidJson;
        }
        self.pos += 1;
    }

    pub fn consumeKeyword(self: *JsonReader, kw: []const u8) bool {
        self.skipWs();
        if (self.src.len - self.pos < kw.len) return false;
        if (!std.mem.eql(u8, self.src[self.pos .. self.pos + kw.len], kw)) return false;
        self.pos += kw.len;
        return true;
    }

    pub fn readHex4(self: *JsonReader) ParseError!u16 {
        if (self.src.len - self.pos < 4) return error.InvalidJson;
        var val: u16 = 0;
        for (self.src[self.pos .. self.pos + 4]) |ch| {
            const digit: u16 = switch (ch) {
                '0'...'9' => ch - '0',
                'a'...'f' => ch - 'a' + 10,
                'A'...'F' => ch - 'A' + 10,
                else => return error.InvalidJson,
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        return val;
    }

    pub fn readUnicodeEscape(self: *JsonReader) ParseError!u21 {
        const hi = try self.readHex4();
        if (hi >= 0xD800 and hi <= 0xDBFF) {
            if (self.src.len - self.pos < 6 or self.src[self.pos] != '\\' or self.src[self.pos + 1] != 'u') {
                return error.InvalidJson;
            }
            self.pos += 2;
            const lo = try self.readHex4();
            if (lo < 0xDC00 or lo > 0xDFFF) return error.InvalidJson;
            return 0x10000 + (@as(u21, hi - 0xD800) << 10) + @as(u21, lo - 0xDC00);
        } else if (hi >= 0xDC00 and hi <= 0xDFFF) {
            return error.InvalidJson;
        }
        return hi;
    }

    /// Reads a JSON string and writes its unescaped UTF-8 bytes into `writer`.
    /// Vectorized with 16-byte / 64-byte ARM64 NEON string-boundary scanning (`C23`).
    pub fn readStringInto(self: *JsonReader, writer: *FixedWriter) ParseError!void {
        try self.expectByte('"');
        while (self.pos < self.src.len) {
            const span = neonFindJsonStringSpecial(self.src[self.pos..]);
            if (span > 0) {
                try writer.writeAll(self.src[self.pos .. self.pos + span]);
                self.pos += span;
            }
            if (self.pos >= self.src.len) return error.InvalidJson;
            const b = self.src[self.pos];
            if (b == '"') {
                self.pos += 1;
                return;
            }
            if (b < 0x20) return error.InvalidJson;
            // b == '\\'
            self.pos += 1;
            if (self.pos >= self.src.len) return error.InvalidJson;
            const esc = self.src[self.pos];
            self.pos += 1;
            switch (esc) {
                '"' => try writer.writeByte('"'),
                '\\' => try writer.writeByte('\\'),
                '/' => try writer.writeByte('/'),
                'b' => try writer.writeByte(0x08),
                'f' => try writer.writeByte(0x0c),
                'n' => try writer.writeByte('\n'),
                'r' => try writer.writeByte('\r'),
                't' => try writer.writeByte('\t'),
                'u' => {
                    const cp = try self.readUnicodeEscape();
                    var utf8_tmp: [4]u8 = undefined;
                    const n = std.unicode.utf8Encode(cp, &utf8_tmp) catch return error.InvalidJson;
                    try writer.writeAll(utf8_tmp[0..n]);
                },
                else => return error.InvalidJson,
            }
        }
        return error.InvalidJson;
    }

    pub fn readSmallString(self: *JsonReader, dst: []u8) ParseError![]const u8 {
        var w = FixedWriter.init(dst);
        try self.readStringInto(&w);
        return w.written();
    }

    /// Reads a JSON object key into `dst`; if the key is longer than `dst.len`,
    /// finishes validating/skipping the string and returns `null` (unknown key).
    pub fn readKeyOrSkip(self: *JsonReader, dst: []u8) ParseError!?[]const u8 {
        const saved = self.pos;
        var w = FixedWriter.init(dst);
        self.readStringInto(&w) catch |err| switch (err) {
            error.BufferTooSmall => {
                self.pos = saved;
                try self.skipString();
                return null;
            },
            else => return err,
        };
        return w.written();
    }

    pub fn skipString(self: *JsonReader) ParseError!void {
        try self.expectByte('"');
        while (self.pos < self.src.len) {
            self.pos += neonFindJsonStringSpecial(self.src[self.pos..]);
            if (self.pos >= self.src.len) return error.InvalidJson;
            const b = self.src[self.pos];
            if (b == '"') {
                self.pos += 1;
                return;
            }
            if (b < 0x20) return error.InvalidJson;
            // b == '\\'
            self.pos += 1;
            if (self.pos >= self.src.len) return error.InvalidJson;
            const esc = self.src[self.pos];
            self.pos += 1;
            switch (esc) {
                '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {},
                'u' => {
                    _ = try self.readUnicodeEscape();
                },
                else => return error.InvalidJson,
            }
        }
        return error.InvalidJson;
    }

    pub fn readNumberSlice(self: *JsonReader) ParseError![]const u8 {
        self.skipWs();
        const start = self.pos;
        if (self.pos >= self.src.len) return error.InvalidJson;
        if (self.src[self.pos] == '-') self.pos += 1;
        if (self.pos >= self.src.len) return error.InvalidJson;
        if (self.src[self.pos] == '0') {
            self.pos += 1;
        } else if (self.src[self.pos] >= '1' and self.src[self.pos] <= '9') {
            while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
                self.pos += 1;
            }
        } else {
            return error.InvalidJson;
        }
        if (self.pos < self.src.len and self.src[self.pos] == '.') {
            self.pos += 1;
            const frac_start = self.pos;
            while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
                self.pos += 1;
            }
            if (self.pos == frac_start) return error.InvalidJson;
        }
        if (self.pos < self.src.len and (self.src[self.pos] == 'e' or self.src[self.pos] == 'E')) {
            self.pos += 1;
            if (self.pos < self.src.len and (self.src[self.pos] == '+' or self.src[self.pos] == '-')) {
                self.pos += 1;
            }
            const exp_start = self.pos;
            while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
                self.pos += 1;
            }
            if (self.pos == exp_start) return error.InvalidJson;
        }
        return self.src[start..self.pos];
    }

    pub fn readBool(self: *JsonReader) ParseError!bool {
        if (self.consumeKeyword("true")) return true;
        if (self.consumeKeyword("false")) return false;
        return error.InvalidFieldValue;
    }

    pub fn readU32(self: *JsonReader) ParseError!u32 {
        const s = try self.readNumberSlice();
        return std.fmt.parseInt(u32, s, 10) catch return error.InvalidFieldValue;
    }

    pub fn readOptionalU64(self: *JsonReader) ParseError!?u64 {
        if (self.consumeKeyword("null")) return null;
        const s = try self.readNumberSlice();
        return std.fmt.parseInt(u64, s, 10) catch return error.InvalidFieldValue;
    }

    pub fn readF32(self: *JsonReader) ParseError!f32 {
        const s = try self.readNumberSlice();
        const v = std.fmt.parseFloat(f32, s) catch return error.InvalidFieldValue;
        if (!std.math.isFinite(v) or v < 0.0) return error.InvalidFieldValue;
        return v;
    }

    pub fn readSignedF32(self: *JsonReader) ParseError!f32 {
        const s = try self.readNumberSlice();
        const v = std.fmt.parseFloat(f32, s) catch return error.InvalidFieldValue;
        if (!std.math.isFinite(v)) return error.InvalidFieldValue;
        return v;
    }

    /// Skips any valid RFC 8259 JSON value and returns its exact source slice.
    pub fn captureValueSlice(self: *JsonReader, depth: usize) ParseError![]const u8 {
        self.skipWs();
        const start = self.pos;
        try self.skipValue(depth);
        return self.src[start..self.pos];
    }

    pub fn skipValue(self: *JsonReader, depth: usize) ParseError!void {
        if (depth >= MAX_JSON_DEPTH) return error.DepthExceeded;
        const ch = self.peek() orelse return error.InvalidJson;
        switch (ch) {
            '"' => try self.skipString(),
            '{' => {
                self.pos += 1;
                if (self.peek() == '}') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipString();
                    try self.expectByte(':');
                    try self.skipValue(depth + 1);
                    const next_ch = self.peek() orelse return error.InvalidJson;
                    if (next_ch == ',') {
                        self.pos += 1;
                    } else if (next_ch == '}') {
                        self.pos += 1;
                        return;
                    } else {
                        return error.InvalidJson;
                    }
                }
            },
            '[' => {
                self.pos += 1;
                if (self.peek() == ']') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipValue(depth + 1);
                    const next_ch = self.peek() orelse return error.InvalidJson;
                    if (next_ch == ',') {
                        self.pos += 1;
                    } else if (next_ch == ']') {
                        self.pos += 1;
                        return;
                    } else {
                        return error.InvalidJson;
                    }
                }
            },
            't' => if (!self.consumeKeyword("true")) return error.InvalidJson,
            'f' => if (!self.consumeKeyword("false")) return error.InvalidJson,
            'n' => if (!self.consumeKeyword("null")) return error.InvalidJson,
            '-', '0'...'9' => _ = try self.readNumberSlice(),
            else => return error.InvalidJson,
        }
    }
};

/// Fuzz/property-test entrypoint exercising `JsonReader` over untrusted JSON bytes.
pub fn fuzzJsonReader(src: []const u8) ParseError!void {
    var r = JsonReader{ .src = src };
    try r.skipValue(0);
}

/// Appends either a JSON string, `null`, or an array of content blocks
/// (OpenAI `text`/`input_text`/`output_text`, Anthropic `text`, `tool_use`,
/// `tool_result` with `is_error`, and `cache_control` detection) into `dst`.
pub const HttpMethod = enum(u8) {
    get,
    post,
    delete,
    options,
    other,
};

pub const HttpHeadersResult = struct {
    method: HttpMethod,
    path: []const u8,
    query: []const u8 = "",
    header_end: usize,
    content_length: ?usize,
    chunked: bool,
    expect_continue: bool,
    host: ?[]const u8 = null,
    authorization_bearer: ?[]const u8 = null,
    x_api_key: ?[]const u8 = null,
    anthropic_version: ?[]const u8 = null,
    connection_close: bool = false,
};

pub const HttpParseError = error{
    Incomplete,
    BadRequest,
    PayloadTooLarge,
    ExpectationFailed,
};

pub const StrictParseError = error{
    InvalidSyntax,
    Overflow,
};

/// Parses strictly `1*DIGIT` decimal integers (rejects `+`, `-`, `_`, whitespace, empty; `L4`).
pub fn parseStrictDecimalUsize(s: []const u8) StrictParseError!usize {
    if (s.len == 0) return error.InvalidSyntax;
    var val: usize = 0;
    for (s) |c| {
        if (c < '0' or c > '9') return error.InvalidSyntax;
        val = std.math.mul(usize, val, 10) catch return error.Overflow;
        val = std.math.add(usize, val, c - '0') catch return error.Overflow;
    }
    return val;
}

/// Parses strictly `1*HEXDIG` hexadecimal integers (rejects `+`, `-`, `_`, `0x`, empty; `L4`).
pub fn parseStrictHexUsize(s: []const u8) StrictParseError!usize {
    if (s.len == 0) return error.InvalidSyntax;
    var val: usize = 0;
    for (s) |c| {
        const digit: usize = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return error.InvalidSyntax,
        };
        val = std.math.mul(usize, val, 16) catch return error.Overflow;
        val = std.math.add(usize, val, digit) catch return error.Overflow;
    }
    return val;
}

pub fn isLoopbackIpv4(host: [4]u8) bool {
    return host[0] == 127;
}

pub const HostValidation = enum { ok, bad_request, forbidden };

pub fn validateHostHeader(raw_host: []const u8, bound_host: [4]u8) HostValidation {
    if (raw_host.len == 0) return .bad_request;
    for (raw_host) |c| {
        if (c <= ' ' or c == 0x7F or c == '@' or c == '/' or c == '?' or c == '#') {
            return .bad_request;
        }
    }
    var host_part: []const u8 = raw_host;
    var port_part: ?[]const u8 = null;
    if (raw_host[0] == '[') {
        const close_idx = std.mem.indexOfScalar(u8, raw_host, ']') orelse return .bad_request;
        host_part = raw_host[0 .. close_idx + 1];
        const rest = raw_host[close_idx + 1 ..];
        if (rest.len > 0) {
            if (rest[0] != ':') return .bad_request;
            port_part = rest[1..];
        }
    } else if (std.mem.indexOfScalar(u8, raw_host, ':')) |colon| {
        host_part = raw_host[0..colon];
        port_part = raw_host[colon + 1 ..];
        if (std.mem.indexOfScalar(u8, port_part.?, ':') != null) return .bad_request;
    }
    if (host_part.len == 0) return .bad_request;
    if (port_part) |p| {
        const port_num = parseStrictDecimalUsize(p) catch return .bad_request;
        if (port_num == 0 or port_num > 65535) return .bad_request;
    }
    if (std.ascii.eqlIgnoreCase(host_part, "localhost")) return .ok;
    if (std.mem.eql(u8, host_part, "127.0.0.1")) return .ok;
    if (std.mem.eql(u8, host_part, "[::1]")) return .ok;
    if (std.mem.eql(u8, host_part, "0.0.0.0")) return .ok;
    var bound_buf: [16]u8 = undefined;
    const bound_str = std.fmt.bufPrint(&bound_buf, "{d}.{d}.{d}.{d}", .{
        bound_host[0],
        bound_host[1],
        bound_host[2],
        bound_host[3],
    }) catch return .forbidden;
    if (std.mem.eql(u8, host_part, bound_str)) return .ok;
    return .forbidden;
}

pub fn parseHttpHeaders(buf: []const u8) HttpParseError!HttpHeadersResult {
    const sep_idx = neonFindCrlfCrlf(buf) orelse return error.Incomplete;
    const header_end = sep_idx + 4;
    const header_block = buf[0..sep_idx];

    var lines = std.mem.splitSequence(u8, header_block, "\r\n");
    const req_line = lines.next() orelse return error.BadRequest;

    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_str = parts.next() orelse return error.BadRequest;
    const target_str = parts.next() orelse return error.BadRequest;
    const version_str = parts.next() orelse return error.BadRequest;
    if (parts.next() != null) return error.BadRequest;
    if (!std.mem.startsWith(u8, version_str, "HTTP/1.")) return error.BadRequest;
    const default_close = std.mem.eql(u8, version_str, "HTTP/1.0");
    if (target_str.len == 0 or target_str[0] != '/') return error.BadRequest;

    const method: HttpMethod = if (std.mem.eql(u8, method_str, "GET"))
        .get
    else if (std.mem.eql(u8, method_str, "POST"))
        .post
    else if (std.mem.eql(u8, method_str, "DELETE"))
        .delete
    else if (std.mem.eql(u8, method_str, "OPTIONS"))
        .options
    else
        .other;

    const q_idx = std.mem.indexOfScalar(u8, target_str, '?');
    const path = if (q_idx) |q| target_str[0..q] else target_str;
    const query = if (q_idx) |q| target_str[q + 1 ..] else "";

    var content_length: ?usize = null;
    var chunked = false;
    var transfer_encoding_seen = false;
    var expect_continue = false;
    var host: ?[]const u8 = null;
    var authorization_bearer: ?[]const u8 = null;
    var x_api_key: ?[]const u8 = null;
    var anthropic_version: ?[]const u8 = null;
    var connection_close: bool = default_close;

    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.BadRequest;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");

        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            const parsed = parseStrictDecimalUsize(val) catch |err| switch (err) {
                error.InvalidSyntax => return error.BadRequest,
                error.Overflow => return error.PayloadTooLarge,
            };
            if (content_length) |prev| {
                if (prev != parsed) return error.BadRequest;
            }
            content_length = parsed;
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            if (transfer_encoding_seen) return error.BadRequest;
            transfer_encoding_seen = true;
            if (std.ascii.eqlIgnoreCase(val, "chunked")) {
                chunked = true;
            } else {
                return error.BadRequest;
            }
        } else if (std.ascii.eqlIgnoreCase(name, "host")) {
            if (host != null) return error.BadRequest;
            host = val;
        } else if (std.ascii.eqlIgnoreCase(name, "connection")) {
            if (asciiContainsIgnoreCase(val, "close")) {
                connection_close = true;
            } else if (asciiContainsIgnoreCase(val, "keep-alive")) {
                connection_close = false;
            }
        } else if (std.ascii.eqlIgnoreCase(name, "expect")) {
            if (val.len > 0) {
                if (std.ascii.eqlIgnoreCase(val, "100-continue")) {
                    expect_continue = true;
                } else {
                    return error.ExpectationFailed;
                }
            }
        } else if (std.ascii.eqlIgnoreCase(name, "authorization")) {
            if (val.len >= 7 and std.ascii.eqlIgnoreCase(val[0..7], "bearer ")) {
                authorization_bearer = std.mem.trim(u8, val[7..], " \t");
            }
        } else if (std.ascii.eqlIgnoreCase(name, "x-api-key")) {
            x_api_key = val;
        } else if (std.ascii.eqlIgnoreCase(name, "anthropic-version")) {
            anthropic_version = val;
        }
    }

    // RFC 9112: reject requests carrying both Content-Length and Transfer-Encoding.
    if (chunked and content_length != null) return error.BadRequest;

    return .{
        .method = method,
        .path = path,
        .query = query,
        .header_end = header_end,
        .content_length = content_length,
        .chunked = chunked,
        .expect_continue = expect_continue,
        .host = host,
        .authorization_bearer = authorization_bearer,
        .x_api_key = x_api_key,
        .anthropic_version = anthropic_version,
        .connection_close = connection_close,
    };
}

pub fn asciiContainsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub const ChunkedDecodeStatus = union(enum) {
    incomplete,
    complete: struct {
        decoded_len: usize,
        consumed_len: usize,
    },
};

/// Validates and decodes an HTTP/1.1 `Transfer-Encoding: chunked` body in place
/// once the terminating `0\r\n...\r\n` chunk has fully arrived.
/// Strictly overflow-free and immediately rejects any chunk or cumulative decoded
/// size exceeding `max_body_bytes` with `error.PayloadTooLarge` (`F1`, `L4`).
pub fn decodeChunkedInPlace(body_buf: []u8, max_body_bytes: usize) error{ BadRequest, PayloadTooLarge }!ChunkedDecodeStatus {
    // First verify the entire chunked payload has arrived before mutating in place.
    var scan: usize = 0;
    var decoded_total: usize = 0;
    var consumed_len: usize = 0;
    while (true) {
        const line_rel = neonFindCrlf(body_buf[scan..]) orelse return .incomplete;
        const size_line_full = body_buf[scan .. scan + line_rel];
        const size_line = if (std.mem.indexOfScalar(u8, size_line_full, ';')) |semi|
            std.mem.trim(u8, size_line_full[0..semi], " \t")
        else
            std.mem.trim(u8, size_line_full, " \t");
        if (size_line.len == 0) return error.BadRequest;
        const chunk_len = parseStrictHexUsize(size_line) catch |err| switch (err) {
            error.InvalidSyntax => return error.BadRequest,
            error.Overflow => return error.PayloadTooLarge,
        };
        scan += line_rel + 2;
        if (chunk_len == 0) {
            if (body_buf.len - scan < 2) return .incomplete;
            if (body_buf[scan] == '\r' and body_buf[scan + 1] == '\n') {
                consumed_len = scan + 2;
                break;
            }
            const trailer_end = neonFindCrlfCrlf(body_buf[scan..]) orelse return .incomplete;
            consumed_len = scan + trailer_end + 4;
            break;
        }
        const next_total = std.math.add(usize, decoded_total, chunk_len) catch return error.PayloadTooLarge;
        if (chunk_len > max_body_bytes or next_total > max_body_bytes) {
            return error.PayloadTooLarge;
        }
        decoded_total = next_total;

        const remaining = body_buf.len - scan;
        if (chunk_len > remaining or remaining - chunk_len < 2) return .incomplete;
        if (body_buf[scan + chunk_len] != '\r' or body_buf[scan + chunk_len + 1] != '\n') {
            return error.BadRequest;
        }
        scan += chunk_len + 2;
    }

    // Complete payload verified: compact decoded bytes in place (`out_pos <= read_pos` always).
    var read_pos: usize = 0;
    var out_pos: usize = 0;
    while (true) {
        const line_rel = neonFindCrlf(body_buf[read_pos..]) orelse unreachable;
        const size_line_full = body_buf[read_pos .. read_pos + line_rel];
        const size_line = if (std.mem.indexOfScalar(u8, size_line_full, ';')) |semi|
            std.mem.trim(u8, size_line_full[0..semi], " \t")
        else
            std.mem.trim(u8, size_line_full, " \t");
        const chunk_len = parseStrictHexUsize(size_line) catch unreachable;
        read_pos += line_rel + 2;
        if (chunk_len == 0) break;
        std.mem.copyForwards(u8, body_buf[out_pos .. out_pos + chunk_len], body_buf[read_pos .. read_pos + chunk_len]);
        out_pos += chunk_len;
        read_pos += chunk_len + 2;
    }
    return .{ .complete = .{ .decoded_len = out_pos, .consumed_len = consumed_len } };
}

/// Fuzz/property-test entrypoint exercising HTTP request-line & header parsing.
pub fn fuzzParseHttpHeaders(buf: []const u8) HttpParseError!void {
    _ = try parseHttpHeaders(buf);
}

/// Fuzz/property-test entrypoint exercising `decodeChunkedInPlace` framing.
pub fn fuzzDecodeChunkedInPlace(body_buf: []u8, max_body_bytes: usize) error{ BadRequest, PayloadTooLarge }!void {
    _ = try decodeChunkedInPlace(body_buf, max_body_bytes);
}

// ---------------------------------------------------------------------------
// Darwin time, socket & kqueue helpers
// ---------------------------------------------------------------------------

pub fn monotonicNowNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(std.c.CLOCK.UPTIME_RAW, &ts) != 0) return 0;
    if (ts.sec < 0 or ts.nsec < 0) return 0;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn unixTimestampSec() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts) != 0) return 0;
    if (ts.sec < 0) return 0;
    return @intCast(ts.sec);
}

pub fn nsToTimespec(timeout_ns: u64) std.c.timespec {
    const secs = timeout_ns / std.time.ns_per_s;
    const rem_ns = timeout_ns % std.time.ns_per_s;
    const max_sec: u64 = @intCast(std.math.maxInt(isize));
    return .{
        .sec = @intCast(@min(secs, max_sec)),
        .nsec = @intCast(rem_ns),
    };
}

pub fn sleepNs(ns: u64) void {
    const req = nsToTimespec(ns);
    _ = std.c.nanosleep(&req, null);
}

pub fn setCloexec(fd: std.c.fd_t) Error!void {
    if (std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC)) != 0) {
        return error.FcntlFailed;
    }
}

pub fn setNonBlocking(fd: std.c.fd_t) Error!void {
    const raw = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (raw < 0) return error.FcntlFailed;
    var flags: std.c.O = @bitCast(@as(u32, @intCast(raw)));
    flags.NONBLOCK = true;
    const updated: c_int = @intCast(@as(u32, @bitCast(flags)));
    if (std.c.fcntl(fd, std.c.F.SETFL, updated) != 0) {
        return error.FcntlFailed;
    }
}

pub fn setSockOptInt(fd: std.c.fd_t, level: i32, optname: u32, value: c_int) Error!void {
    var v = value;
    if (std.c.setsockopt(fd, level, optname, &v, @sizeOf(c_int)) != 0) {
        return error.SetSockOptFailed;
    }
}

pub fn registerUserWakeup(kq_fd: std.c.fd_t, ident: u64, udata: u64) Error!void {
    const change = [1]std.c.kevent64_s{.{
        .ident = ident,
        .filter = std.c.EVFILT.USER,
        .flags = std.c.EV.ADD | std.c.EV.CLEAR,
        .fflags = 0,
        .data = 0,
        .udata = udata,
        .ext = .{ 0, 0 },
    }};
    var empty: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};
    const rc = std.c.kevent64(kq_fd, &change, 1, &empty, 0, std.c.KEVENT.FLAG.NONE, null);
    if (rc < 0) return error.KeventFailed;
}

pub fn triggerUserWakeup(kq_fd: std.c.fd_t, ident: u64, udata: u64) void {
    const change = [1]std.c.kevent64_s{.{
        .ident = ident,
        .filter = std.c.EVFILT.USER,
        .flags = 0,
        .fflags = std.c.NOTE.TRIGGER,
        .data = 0,
        .udata = udata,
        .ext = .{ 0, 0 },
    }};
    var empty: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};
    while (true) {
        const rc = std.c.kevent64(kq_fd, &change, 1, &empty, 0, std.c.KEVENT.FLAG.NONE, null);
        if (rc < 0 and std.c.errno(rc) == .INTR) continue;
        return;
    }
}

// ---------------------------------------------------------------------------
