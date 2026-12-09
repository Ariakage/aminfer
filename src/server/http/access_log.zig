//! Zero-allocation structured stderr/sink access & diagnostic logging for the
//! bare-metal `kqueue` HTTP/1.1 + SSE server.
//!
//! Invariants:
//! - Zero dynamic heap allocation on the hot path (all lines formatted into a
//!   fixed stack buffer and written via a single non-allocating POSIX `write`
//!   or injected test sink).
//! - Zero secret leakage: never logs `Authorization` / `x-api-key` headers,
//!   query strings, or raw user prompt/response text.
//! - Control characters (`< 0x20`, `0x7F`) in untrusted paths and error messages
//!   are sanitized to prevent CRLF / ANSI log injection.

const std = @import("std");
const framing = @import("framing_json.zig");
const types = @import("types.zig");

pub const MAX_LOG_PATH_BYTES: usize = 128;
const MAX_LOG_ERR_BYTES: usize = 160;
const STDERR_FD: std.c.fd_t = 2;

pub const LogLevel = enum(u8) {
    off = 0,
    err = 1,
    info = 2,
    debug = 3,

    pub fn parse(text: []const u8) error{InvalidFlagValue}!LogLevel {
        if (std.mem.eql(u8, text, "off") or std.mem.eql(u8, text, "none")) return .off;
        if (std.mem.eql(u8, text, "error") or std.mem.eql(u8, text, "err") or std.mem.eql(u8, text, "warn")) return .err;
        if (std.mem.eql(u8, text, "info")) return .info;
        if (std.mem.eql(u8, text, "debug")) return .debug;
        return error.InvalidFlagValue;
    }

    pub fn label(self: LogLevel) []const u8 {
        return switch (self) {
            .off => "off",
            .err => "error",
            .info => "info",
            .debug => "debug",
        };
    }

    pub inline fn allows(self: LogLevel, min_level: LogLevel) bool {
        return @backingInt(self) >= @backingInt(min_level);
    }
};

pub const LogSink = struct {
    ctx: *anyopaque,
    writeFn: *const fn (ctx: *anyopaque, line: []const u8) void,
};

pub const GenTimings = struct {
    ttft_ms: f64,
    tok_per_s: f64,
};

fn writeAllFd(fd: std.c.fd_t, bytes: []const u8) void {
    var off: usize = 0;
    while (off < bytes.len) {
        const rc = std.c.write(fd, bytes.ptr + off, bytes.len - off);
        if (rc > 0) {
            off += @intCast(rc);
            continue;
        }
        if (rc < 0 and std.c.errno(rc) == .INTR) continue;
        return;
    }
}

fn emitLine(cfg: *const types.ServerConfig, buf: *[512]u8, raw_pos: usize) void {
    const pos = @min(raw_pos, buf.len - 1);
    buf[pos] = '\n';
    const line = buf[0 .. pos + 1];
    if (cfg.log_sink) |sink| {
        sink.writeFn(sink.ctx, line);
    } else {
        writeAllFd(STDERR_FD, line);
    }
}

fn emitRawLine(sink_opt: ?LogSink, buf: *[512]u8, raw_pos: usize) void {
    const pos = @min(raw_pos, buf.len - 1);
    buf[pos] = '\n';
    const line = buf[0 .. pos + 1];
    if (sink_opt) |sink| {
        sink.writeFn(sink.ctx, line);
    } else {
        writeAllFd(STDERR_FD, line);
    }
}

fn appendSlice(buf: []u8, pos: *usize, text: []const u8) void {
    const avail = buf.len -| pos.*;
    if (avail == 0 or text.len == 0) return;
    const n = @min(avail, text.len);
    @memcpy(buf[pos.* .. pos.* + n], text[0..n]);
    pos.* += n;
}

fn appendSanitized(buf: []u8, pos: *usize, text: []const u8, max_bytes: usize, escape_quotes: bool) void {
    const lim = @min(text.len, max_bytes);
    for (text[0..lim]) |b| {
        if (pos.* >= buf.len) return;
        const clean: u8 = if (b < 0x20 or b == 0x7f) ' ' else b;
        if (escape_quotes and (clean == '"' or clean == '\\')) {
            if (pos.* + 2 > buf.len) return;
            buf[pos.*] = '\\';
            buf[pos.* + 1] = clean;
            pos.* += 2;
        } else {
            buf[pos.*] = clean;
            pos.* += 1;
        }
    }
}

fn appendFmt(buf: []u8, pos: *usize, comptime fmt: []const u8, args: anytype) void {
    const avail = buf[pos.*..];
    if (avail.len == 0) return;
    if (std.fmt.bufPrint(avail, fmt, args)) |written| {
        pos.* += written.len;
    } else |err| switch (err) {
        error.NoSpaceLeft => pos.* = buf.len,
    }
}

fn appendTimestampAndTag(buf: []u8, pos: *usize, tag: []const u8) void {
    var ts_buf: [32]u8 = undefined;
    const unix_sec: i64 = @intCast(@min(framing.unixTimestampSec(), @as(u64, std.math.maxInt(i64))));
    const ts = framing.formatRfc3339Utc(unix_sec, &ts_buf);
    appendSlice(buf, pos, ts);
    appendSlice(buf, pos, " ");
    appendSlice(buf, pos, tag);
    appendSlice(buf, pos, " ");
}

fn methodName(m: framing.HttpMethod) []const u8 {
    return switch (m) {
        .get => "GET",
        .post => "POST",
        .delete => "DELETE",
        .options => "OPTIONS",
        .other => "OTHER",
    };
}

fn appendPeer(buf: []u8, pos: *usize, peer_ipv4: ?[4]u8, is_tcp: bool) void {
    if (peer_ipv4) |p| {
        appendFmt(buf, pos, "{d}.{d}.{d}.{d}", .{ p[0], p[1], p[2], p[3] });
    } else if (!is_tcp) {
        appendSlice(buf, pos, "unix");
    } else {
        appendSlice(buf, pos, "-");
    }
}

fn elapsedMs(start_ns: u64, end_ns: u64) f64 {
    if (start_ns == 0 or end_ns <= start_ns) return 0.0;
    return @as(f64, @floatFromInt(end_ns - start_ns)) / 1_000_000.0;
}

/// Emits a server lifecycle message (e.g. listening / stopped) at `.info`.
pub fn logLifecycle(level: LogLevel, sink_opt: ?LogSink, comptime fmt: []const u8, args: anytype) void {
    if (!level.allows(.info)) return;
    var buf: [512]u8 = undefined;
    var pos: usize = 0;
    appendTimestampAndTag(buf[0 .. buf.len - 1], &pos, "INFO ");
    appendFmt(buf[0 .. buf.len - 1], &pos, fmt, args);
    emitRawLine(sink_opt, &buf, pos);
}

/// Emits an `INFO` log immediately when an inference generation job is admitted.
pub fn logGenerationStart(
    cfg: *const types.ServerConfig,
    slot: *const types.ConnectionSlot,
    prompt_bytes: usize,
    media_count: u8,
) void {
    if (!cfg.log_level.allows(.info)) return;
    var buf: [512]u8 = undefined;
    const body = buf[0 .. buf.len - 1];
    var pos: usize = 0;
    appendTimestampAndTag(body, &pos, "INFO ");
    appendFmt(body, &pos, "req=#{d} ", .{slot.request_id});
    appendPeer(body, &pos, slot.peer_ipv4, slot.is_network_tcp);
    appendSlice(body, &pos, " ");
    appendSlice(body, &pos, methodName(slot.log_method));
    appendSlice(body, &pos, " ");
    const path = slot.logPathSlice();
    appendSanitized(body, &pos, if (path.len > 0) path else "-", MAX_LOG_PATH_BYTES, false);
    appendFmt(body, &pos, " start stream={s} model=", .{if (slot.stream) "true" else "false"});
    appendSanitized(body, &pos, slot.modelSlice(), 64, false);
    appendFmt(body, &pos, " prompt_bytes={d} grammar={s}", .{
        prompt_bytes,
        if (slot.has_grammar) "true" else "false",
    });
    if (media_count > 0) {
        appendFmt(body, &pos, " media={d}", .{media_count});
    }
    emitLine(cfg, &buf, pos);
}

/// Emits a `DEBUG` log when prefill completes for an in-flight generation request.
pub fn logPrefillDone(
    cfg: *const types.ServerConfig,
    slot: *const types.ConnectionSlot,
    prefill_done_ns: u64,
) void {
    if (!cfg.log_level.allows(.debug)) return;
    var buf: [512]u8 = undefined;
    const body = buf[0 .. buf.len - 1];
    var pos: usize = 0;
    appendTimestampAndTag(body, &pos, "DEBUG");
    appendFmt(body, &pos, "req=#{d} ", .{slot.request_id});
    appendPeer(body, &pos, slot.peer_ipv4, slot.is_network_tcp);
    appendSlice(body, &pos, " ");
    appendSlice(body, &pos, methodName(slot.log_method));
    appendSlice(body, &pos, " ");
    const path = slot.logPathSlice();
    appendSanitized(body, &pos, if (path.len > 0) path else "-", MAX_LOG_PATH_BYTES, false);
    appendFmt(body, &pos, " prefill_done prompt={d} cached={d} prefill_ms={d:.1}", .{
        slot.prompt_tokens,
        slot.cached_tokens,
        elapsedMs(slot.admit_ns, prefill_done_ns),
    });
    emitLine(cfg, &buf, pos);
}

/// Emits an `INFO` log when a generation request completes cleanly.
pub fn logGenerationDone(
    cfg: *const types.ServerConfig,
    slot: *const types.ConnectionSlot,
    reason: types.FinishReason,
    timings: GenTimings,
    end_ns: u64,
) void {
    if (!cfg.log_level.allows(.info)) return;
    var buf: [512]u8 = undefined;
    const body = buf[0 .. buf.len - 1];
    var pos: usize = 0;
    appendTimestampAndTag(body, &pos, "INFO ");
    appendFmt(body, &pos, "req=#{d} ", .{slot.request_id});
    appendPeer(body, &pos, slot.peer_ipv4, slot.is_network_tcp);
    appendSlice(body, &pos, " ");
    appendSlice(body, &pos, methodName(slot.log_method));
    appendSlice(body, &pos, " ");
    const path = slot.logPathSlice();
    appendSanitized(body, &pos, if (path.len > 0) path else "-", MAX_LOG_PATH_BYTES, false);
    const start_anchor = if (slot.admit_ns > 0) slot.admit_ns else slot.log_start_ns;
    appendFmt(
        body,
        &pos,
        " 200 finish={s} prompt={d} cached={d} gen={d} reasoning={d} ttft_ms={d:.1} tok_s={d:.2} total_ms={d:.1}",
        .{
            @tagName(reason),
            slot.prompt_tokens,
            slot.cached_tokens,
            slot.completion_tokens,
            slot.reasoning_tokens,
            timings.ttft_ms,
            timings.tok_per_s,
            elapsedMs(start_anchor, end_ns),
        },
    );
    emitLine(cfg, &buf, pos);
}

/// Emits a `WARN` (`4xx`) or `ERROR` (`5xx` / mid-stream `200`) log when an admitted generation request fails in the worker.
pub fn logGenerationFailed(
    cfg: *const types.ServerConfig,
    slot: *const types.ConnectionSlot,
    status_code: u16,
    message: []const u8,
    end_ns: u64,
) void {
    if (!cfg.log_level.allows(.err)) return;
    var buf: [512]u8 = undefined;
    const body = buf[0 .. buf.len - 1];
    var pos: usize = 0;
    const tag: []const u8 = if (status_code >= 400 and status_code < 500) "WARN " else "ERROR";
    appendTimestampAndTag(body, &pos, tag);
    appendFmt(body, &pos, "req=#{d} ", .{slot.request_id});
    appendPeer(body, &pos, slot.peer_ipv4, slot.is_network_tcp);
    appendSlice(body, &pos, " ");
    appendSlice(body, &pos, methodName(slot.log_method));
    appendSlice(body, &pos, " ");
    const path = slot.logPathSlice();
    appendSanitized(body, &pos, if (path.len > 0) path else "-", MAX_LOG_PATH_BYTES, false);
    const start_anchor = if (slot.admit_ns > 0) slot.admit_ns else slot.log_start_ns;
    appendFmt(body, &pos, " {d} stream={s} err=\"", .{
        status_code,
        if (slot.stream) "true" else "false",
    });
    appendSanitized(body, &pos, message, MAX_LOG_ERR_BYTES, true);
    appendFmt(body, &pos, "\" total_ms={d:.1}", .{elapsedMs(start_anchor, end_ns)});
    emitLine(cfg, &buf, pos);
}

/// Emits a `WARN` (`4xx`) or `ERROR` (`5xx`) log for HTTP error responses.
pub fn logHttpError(
    cfg: *const types.ServerConfig,
    slot: *const types.ConnectionSlot,
    status_code: u16,
    err_code: []const u8,
    message: []const u8,
    end_ns: u64,
) void {
    if (!cfg.log_level.allows(.err)) return;
    var buf: [512]u8 = undefined;
    const body = buf[0 .. buf.len - 1];
    var pos: usize = 0;
    appendTimestampAndTag(body, &pos, if (status_code >= 500) "ERROR" else "WARN ");
    appendPeer(body, &pos, slot.peer_ipv4, slot.is_network_tcp);
    appendSlice(body, &pos, " ");
    const path = slot.logPathSlice();
    if (path.len > 0) {
        appendSlice(body, &pos, methodName(slot.log_method));
        appendSlice(body, &pos, " ");
        appendSanitized(body, &pos, path, MAX_LOG_PATH_BYTES, false);
    } else {
        appendSlice(body, &pos, "- -");
    }
    const start_anchor = if (slot.log_start_ns > 0) slot.log_start_ns else slot.read_start_ns;
    appendFmt(body, &pos, " {d} code=", .{status_code});
    appendSanitized(body, &pos, err_code, 48, false);
    appendSlice(body, &pos, " err=\"");
    appendSanitized(body, &pos, message, MAX_LOG_ERR_BYTES, true);
    appendFmt(body, &pos, "\" total_ms={d:.1}", .{elapsedMs(start_anchor, end_ns)});
    emitLine(cfg, &buf, pos);
}

/// Emits an `INFO` log (or `DEBUG` for `200 GET /health`) for non-generation HTTP exchanges.
pub fn logHttpAccess(
    cfg: *const types.ServerConfig,
    slot: *const types.ConnectionSlot,
    status_code: u16,
    end_ns: u64,
) void {
    const path = slot.logPathSlice();
    const is_ok_health = (status_code == 200 and slot.log_method == .get and std.mem.eql(u8, path, "/health"));
    const min_level: LogLevel = if (status_code >= 400) .err else if (is_ok_health) .debug else .info;
    if (!cfg.log_level.allows(min_level)) return;

    var buf: [512]u8 = undefined;
    const body = buf[0 .. buf.len - 1];
    var pos: usize = 0;
    const tag: []const u8 = if (status_code >= 500)
        "ERROR"
    else if (status_code >= 400)
        "WARN "
    else if (is_ok_health)
        "DEBUG"
    else
        "INFO ";
    appendTimestampAndTag(body, &pos, tag);
    appendPeer(body, &pos, slot.peer_ipv4, slot.is_network_tcp);
    appendSlice(body, &pos, " ");
    if (path.len > 0) {
        appendSlice(body, &pos, methodName(slot.log_method));
        appendSlice(body, &pos, " ");
        appendSanitized(body, &pos, path, MAX_LOG_PATH_BYTES, false);
    } else {
        appendSlice(body, &pos, "- -");
    }
    const start_anchor = if (slot.log_start_ns > 0) slot.log_start_ns else slot.read_start_ns;
    appendFmt(body, &pos, " {d} total_ms={d:.1}", .{ status_code, elapsedMs(start_anchor, end_ns) });
    emitLine(cfg, &buf, pos);
}

/// Emits a `WARN` log when a client disconnects mid-generation.
pub fn logClientAbort(
    cfg: *const types.ServerConfig,
    slot: *const types.ConnectionSlot,
    end_ns: u64,
) void {
    if (!cfg.log_level.allows(.err)) return;
    var buf: [512]u8 = undefined;
    const body = buf[0 .. buf.len - 1];
    var pos: usize = 0;
    appendTimestampAndTag(body, &pos, "WARN ");
    appendFmt(body, &pos, "req=#{d} ", .{slot.request_id});
    appendPeer(body, &pos, slot.peer_ipv4, slot.is_network_tcp);
    appendSlice(body, &pos, " ");
    appendSlice(body, &pos, methodName(slot.log_method));
    appendSlice(body, &pos, " ");
    const path = slot.logPathSlice();
    appendSanitized(body, &pos, if (path.len > 0) path else "-", MAX_LOG_PATH_BYTES, false);
    const start_anchor = if (slot.admit_ns > 0) slot.admit_ns else slot.log_start_ns;
    appendFmt(body, &pos, " aborted gen={d} total_ms={d:.1}", .{
        slot.completion_tokens,
        elapsedMs(start_anchor, end_ns),
    });
    emitLine(cfg, &buf, pos);
}

/// Emits a `WARN` log when an incoming connection is rejected before slot admission (`503`).
pub fn logRejected503(
    cfg: *const types.ServerConfig,
    peer_ipv4: ?[4]u8,
    is_tcp: bool,
    reason: []const u8,
) void {
    if (!cfg.log_level.allows(.err)) return;
    var buf: [512]u8 = undefined;
    const body = buf[0 .. buf.len - 1];
    var pos: usize = 0;
    appendTimestampAndTag(body, &pos, "WARN ");
    appendPeer(body, &pos, peer_ipv4, is_tcp);
    appendSlice(body, &pos, " - - 503 rejected reason=");
    appendSanitized(body, &pos, reason, 48, false);
    emitLine(cfg, &buf, pos);
}

test "LogLevel parsing and log sanitization" {
    try std.testing.expectEqual(LogLevel.off, try LogLevel.parse("off"));
    try std.testing.expectEqual(LogLevel.off, try LogLevel.parse("none"));
    try std.testing.expectEqual(LogLevel.err, try LogLevel.parse("error"));
    try std.testing.expectEqual(LogLevel.err, try LogLevel.parse("err"));
    try std.testing.expectEqual(LogLevel.info, try LogLevel.parse("info"));
    try std.testing.expectEqual(LogLevel.debug, try LogLevel.parse("debug"));
    try std.testing.expectError(error.InvalidFlagValue, LogLevel.parse("trace"));

    try std.testing.expect(!LogLevel.off.allows(.err));
    try std.testing.expect(LogLevel.err.allows(.err));
    try std.testing.expect(!LogLevel.err.allows(.info));
    try std.testing.expect(LogLevel.info.allows(.info));
    try std.testing.expect(!LogLevel.info.allows(.debug));
    try std.testing.expect(LogLevel.debug.allows(.debug));

    var out: [64]u8 = undefined;
    var pos: usize = 0;
    appendSanitized(&out, &pos, "/v1/messages\r\nFAKE\x1b[31m\"bad", 64, true);
    try std.testing.expectEqualStrings("/v1/messages  FAKE [31m\\\"bad", out[0..pos]);
}
