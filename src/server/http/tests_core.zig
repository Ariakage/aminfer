//! Core HTTP/1.1 + SSE unit, concurrency, zero-malloc, NEON scanner, and tool-calling tests.

const std = @import("std");
const rng_mod = @import("../../runtime/rng.zig");
const batch_sched = @import("../../runtime/batch_scheduler.zig");
const ngram_nvme = @import("../../spec/ngram_nvme.zig");
const paths = @import("../../platform/paths.zig");
const tokenizer_mod = @import("../../model/tokenizer.zig");
const qos = @import("../../platform/qos.zig");
const chat_template = @import("../../model/chat_template.zig");
const types = @import("types.zig");
const framing = @import("framing_json.zig");
const request_parser = @import("request_parser.zig");
const kqueue_server = @import("kqueue_server.zig");

const BatchEngineHandler = types.BatchEngineHandler;
const EmbedRequest = types.EmbedRequest;
const EmbedResult = types.EmbedResult;
const EngineHandler = types.EngineHandler;
const Error = types.Error;
const InferenceJob = types.InferenceJob;
const MAX_MODEL_ID_BYTES = types.MAX_MODEL_ID_BYTES;
const MAX_UNIX_SOCKET_PATH_BYTES = types.MAX_UNIX_SOCKET_PATH_BYTES;
const RerankItem = types.RerankItem;
const RerankRequest = types.RerankRequest;
const RerankResult = types.RerankResult;
const TokenStream = types.TokenStream;
const TokenizeResult = types.TokenizeResult;
const parseIpv4 = types.parseIpv4;
const FixedWriter = framing.FixedWriter;
const JsonReader = framing.JsonReader;
const StreamChannel = framing.StreamChannel;
const ThinkSplitter = framing.ThinkSplitter;
const Utf8StreamAssembler = framing.Utf8StreamAssembler;
const findJsonFieldValueStart = framing.findJsonFieldValueStart;
const monotonicNowNs = framing.monotonicNowNs;
const neonFindByte = framing.neonFindByte;
const neonFindCrlf = framing.neonFindCrlf;
const neonFindCrlfCrlf = framing.neonFindCrlfCrlf;
const neonFindJsonStringSpecial = framing.neonFindJsonStringSpecial;
const neonFindQuoteOrBackslash = framing.neonFindQuoteOrBackslash;
const neonSkipJsonWhitespace = framing.neonSkipJsonWhitespace;
const setNonBlocking = framing.setNonBlocking;
const sleepNs = framing.sleepNs;
const parseInferenceRequest = request_parser.parseInferenceRequest;
const parseInferenceRequestWithTemplate = request_parser.parseInferenceRequestWithTemplate;
const Server = kqueue_server.Server;

pub const MallocStatistics = extern struct {
    blocks_in_use: c_uint,
    size_in_use: usize,
    max_size_in_use: usize,
    size_allocated: usize,
};

pub extern "c" fn malloc_zone_statistics(zone: ?*anyopaque, stats: *MallocStatistics) void;

pub const TestClientError = error{
    SocketFailed,
    ConnectFailed,
    SendFailed,
    RecvFailed,
    BufferTooSmall,
};

/// Zero-heap-allocation blocking loopback TCP helper for unit/load tests.
pub fn testConnectLoopback(port: u16) TestClientError!std.c.fd_t {
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = std.c.close(fd);

    var one: c_int = 1;
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.NOSIGPIPE, &one, @sizeOf(c_int));

    var addr = std.c.sockaddr.in{
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) {
        return error.ConnectFailed;
    }
    return fd;
}

pub fn testSendAll(fd: std.c.fd_t, data: []const u8) TestClientError!void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = std.c.send(fd, data.ptr + sent, data.len - sent, 0);
        if (n > 0) {
            sent += @intCast(n);
        } else if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.SendFailed;
        } else {
            return error.SendFailed;
        }
    }
}

pub fn testRecvAll(fd: std.c.fd_t, out_buf: []u8) TestClientError![]const u8 {
    var total: usize = 0;
    while (true) {
        if (total >= out_buf.len) return error.BufferTooSmall;
        const n = std.c.recv(fd, out_buf.ptr + total, out_buf.len - total, 0);
        if (n > 0) {
            total += @intCast(n);
        } else if (n == 0) {
            return out_buf[0..total];
        } else {
            if (std.c.errno(n) == .INTR) continue;
            return error.RecvFailed;
        }
    }
}

pub fn testRecvOneHttpResponse(fd: std.c.fd_t, out_buf: []u8) TestClientError![]const u8 {
    var total: usize = 0;
    var expected_end: ?usize = null;
    while (true) {
        if (expected_end) |ee| {
            if (total >= ee) return out_buf[0..ee];
        }
        if (total >= out_buf.len) return error.BufferTooSmall;
        const n = std.c.recv(fd, out_buf.ptr + total, out_buf.len - total, 0);
        if (n > 0) {
            total += @intCast(n);
            if (expected_end == null) {
                if (std.mem.indexOf(u8, out_buf[0..total], "\r\n\r\n")) |sep| {
                    const hdr_end = sep + 4;
                    if (extractHeaderValue(out_buf[0..hdr_end], "Content-Length")) |cl_str| {
                        const cl = std.fmt.parseInt(usize, cl_str, 10) catch return error.RecvFailed;
                        expected_end = hdr_end + cl;
                        if (expected_end.? > out_buf.len) return error.BufferTooSmall;
                    }
                }
            }
        } else if (n == 0) {
            return out_buf[0..total];
        } else {
            if (std.c.errno(n) == .INTR) continue;
            return error.RecvFailed;
        }
    }
}

pub fn testHttpExchange(port: u16, raw_request: []const u8, resp_buf: []u8) TestClientError![]const u8 {
    const fd = try testConnectLoopback(port);
    defer _ = std.c.close(fd);
    try testSendAll(fd, raw_request);
    return testRecvOneHttpResponse(fd, resp_buf);
}

pub fn testHttpPostJson(port: u16, path: []const u8, json_body: []const u8, req_buf: []u8, resp_buf: []u8) TestClientError![]const u8 {
    var w = FixedWriter.init(req_buf);
    w.print(
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ path, json_body.len, json_body },
    ) catch return error.BufferTooSmall;
    return testHttpExchange(port, w.written(), resp_buf);
}

pub fn testHttpPostJsonWithHeaders(
    port: u16,
    path: []const u8,
    extra_headers: []const u8,
    json_body: []const u8,
    req_buf: []u8,
    resp_buf: []u8,
) TestClientError![]const u8 {
    var w = FixedWriter.init(req_buf);
    w.print(
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ path, extra_headers, json_body.len, json_body },
    ) catch return error.BufferTooSmall;
    return testHttpExchange(port, w.written(), resp_buf);
}

pub fn extractHeaderValue(resp: []const u8, header_name: []const u8) ?[]const u8 {
    const sep = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return null;
    var lines = std.mem.splitSequence(u8, resp[0..sep], "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, header_name)) {
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
        }
    }
    return null;
}

pub fn extractHttpBody(resp: []const u8) ?[]const u8 {
    const sep = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return null;
    return resp[sep + 4 ..];
}

pub fn expectValidJson(body: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value == .object);
}

pub fn expectValidSseJsonFrames(sse: []const u8) !usize {
    var count: usize = 0;
    var lines = std.mem.splitScalar(u8, sse, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const payload = line["data: ".len..];
        if (std.mem.eql(u8, payload, "[DONE]")) continue;
        try expectValidJson(payload);
        count += 1;
    }
    try std.testing.expect(count > 0);
    return count;
}

test "ThinkSplitter separates fragmented <think>...</think> tags and handles false prefixes" {
    const Accum = struct {
        reasoning: [256]u8 = undefined,
        r_len: usize = 0,
        content: [256]u8 = undefined,
        c_len: usize = 0,

        fn emit(self: *@This(), ch: StreamChannel, s: []const u8) error{BufferTooSmall}!void {
            switch (ch) {
                .reasoning => {
                    if (self.r_len + s.len > self.reasoning.len) return error.BufferTooSmall;
                    @memcpy(self.reasoning[self.r_len .. self.r_len + s.len], s);
                    self.r_len += s.len;
                },
                .content => {
                    if (self.c_len + s.len > self.content.len) return error.BufferTooSmall;
                    @memcpy(self.content[self.c_len .. self.c_len + s.len], s);
                    self.c_len += s.len;
                },
            }
        }
    };

    // Case 1: Tags split across arbitrary 1..3 byte chunks, plus false prefixes & `<<think>`.
    {
        var splitter = ThinkSplitter{};
        var acc = Accum{};
        const chunks = [_][]const u8{
            "<thi",  "ng ",     "<",    "<t", "hin", "k>",
            "a < b", " and ",   "</th", "x ", "<",   "</th",
            "ink>",  "Answer:", " <th",
        };
        for (chunks) |c| {
            try splitter.feed(c, &acc, Accum.emit);
        }
        try splitter.flush(&acc, Accum.emit);

        try std.testing.expectEqualStrings("a < b and </thx <", acc.reasoning[0..acc.r_len]);
        try std.testing.expectEqualStrings("<thing <Answer: <th", acc.content[0..acc.c_len]);
    }

    // Case 2: Byte-by-byte feeding produces identical output.
    {
        const full = "<think>step 1\nstep 2</think>Final 42!";
        var splitter = ThinkSplitter{};
        var acc = Accum{};
        for (full) |b| {
            const single = [1]u8{b};
            try splitter.feed(&single, &acc, Accum.emit);
        }
        try splitter.flush(&acc, Accum.emit);
        try std.testing.expectEqualStrings("step 1\nstep 2", acc.reasoning[0..acc.r_len]);
        try std.testing.expectEqualStrings("Final 42!", acc.content[0..acc.c_len]);
    }
}

test "Utf8StreamAssembler reassembles split multi-byte CJK and emoji bytes losslessly" {
    const Sink = struct {
        buf: [128]u8 = undefined,
        len: usize = 0,
        calls: usize = 0,

        fn onChunk(self: *@This(), s: []const u8) bool {
            // Every emitted chunk must be valid UTF-8 on its own.
            if (!std.unicode.utf8ValidateSlice(s)) return false;
            @memcpy(self.buf[self.len .. self.len + s.len], s);
            self.len += s.len;
            self.calls += 1;
            return true;
        }
    };

    // "你好🚀!" = E4 BD A0 | E5 A5 BD | F0 9F 9A 80 | 21
    const src = "你好🚀!";
    var asm_u8 = Utf8StreamAssembler{};
    var sink = Sink{};

    // Feed 1 byte at a time so every multi-byte codepoint is split across calls.
    for (src) |b| {
        const one = [1]u8{b};
        try std.testing.expect(asm_u8.push(&one, &sink, Sink.onChunk));
    }
    try std.testing.expect(asm_u8.flush(&sink, Sink.onChunk));
    try std.testing.expectEqualStrings(src, sink.buf[0..sink.len]);

    // Truncated trailing UTF-8 sequence flushes cleanly as U+FFFD.
    var sink2 = Sink{};
    asm_u8.reset();
    try std.testing.expect(asm_u8.push(&[_]u8{ 'A', 0xE4, 0xBD }, &sink2, Sink.onChunk));
    try std.testing.expectEqualStrings("A", sink2.buf[0..sink2.len]);
    try std.testing.expect(asm_u8.flush(&sink2, Sink.onChunk));
    try std.testing.expectEqualStrings("A\xEF\xBF\xBD", sink2.buf[0..sink2.len]);
}

test "parseInferenceRequest formats ChatML across chat/completions, responses, and messages" {
    var prompt_buf: [4096]u8 = undefined;
    var model_buf: [MAX_MODEL_ID_BYTES]u8 = undefined;

    // 1. /v1/chat/completions with enable_thinking: false & array content & explicit seed.
    {
        const body =
            \\{"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"Hi "},{"type":"text","text":"\u4f60\u597d"}]}],"enable_thinking":false,"max_completion_tokens":64,"temperature":0.6,"seed":42,"stream":true}
        ;
        const req = try parseInferenceRequest(.chat_completions, body, "qwen3-0.6b", &prompt_buf, &model_buf);
        try std.testing.expectEqualStrings("qwen3-0.6b", model_buf[0..req.model_len]);
        try std.testing.expectEqual(@as(u32, 64), req.max_tokens);
        try std.testing.expectEqual(@as(?u64, 42), req.seed);
        try std.testing.expect(req.stream);
        try std.testing.expect(!req.enable_thinking);
        try std.testing.expectEqualStrings(
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi 你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            prompt_buf[0..req.prompt_len],
        );
    }

    // 2. /v1/responses with instructions appearing AFTER string input.
    {
        const body =
            \\{"model":"qwen3-14b","input":"What is 2+2?","instructions":"Think step by step.","max_output_tokens":32,"stream":true}
        ;
        const req = try parseInferenceRequest(.responses, body, "default", &prompt_buf, &model_buf);
        try std.testing.expectEqualStrings("qwen3-14b", model_buf[0..req.model_len]);
        try std.testing.expectEqual(@as(u32, 32), req.max_tokens);
        try std.testing.expectEqualStrings(
            "<|im_start|>system\nThink step by step.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
            prompt_buf[0..req.prompt_len],
        );
    }

    // 3. /v1/messages with system blocks AFTER messages & thinking.type = "disabled".
    {
        const body =
            \\{"messages":[{"role":"user","content":"Hello"}],"system":[{"type":"text","text":"Sys prompt"}],"thinking":{"type":"disabled"},"max_tokens":16}
        ;
        const req = try parseInferenceRequest(.messages, body, "qwen3-30b", &prompt_buf, &model_buf);
        try std.testing.expect(!req.enable_thinking);
        try std.testing.expectEqualStrings(
            "<|im_start|>system\nSys prompt<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            prompt_buf[0..req.prompt_len],
        );
    }

    // 4. Parse stateful previous_response_id and reject malformed/invalid values.
    {
        const stateful_req = try parseInferenceRequest(.responses, "{\"input\":\"hi\",\"previous_response_id\":\"resp_1\"}", "m", &prompt_buf, &model_buf);
        try std.testing.expectEqualStrings("resp_1", stateful_req.previousResponseIdSlice());
    }
    try std.testing.expectError(
        error.MissingRequiredField,
        parseInferenceRequest(.chat_completions, "{\"messages\":[]}", "m", &prompt_buf, &model_buf),
    );
    try std.testing.expectError(
        error.InvalidFieldValue,
        parseInferenceRequest(.chat_completions, "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"temperature\":-0.5}", "m", &prompt_buf, &model_buf),
    );
    try std.testing.expectError(
        error.InvalidJson,
        parseInferenceRequest(.chat_completions, "{not json", "m", &prompt_buf, &model_buf),
    );
}

test "loopback GET /health, GET /v1/models, error statuses (400/404/405), and chunked POST" {
    const Mock = struct {
        fn generate(_: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(5);
            _ = stream.emitTokenBytes("ok");
            _ = job;
            stream.finish(.stop, 5);
        }
    };
    var dummy_ctx: u8 = 0;

    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-test-0.6b",
        .wired_mib = 1234,
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy_ctx, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    try std.testing.expect(port > 0);
    var resp_buf: [8192]u8 = undefined;

    // GET /health (includes extended C18 monitor metrics)
    {
        const resp = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"status\":\"ok\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"model\":\"qwen3-test-0.6b\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"wired_mib\":1234") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"active_prefill_slots\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"active_decode_slots\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"tok_per_s\":") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"decode_share\":0.50") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"prefix_cache_hits\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"retired_q8_chunks\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"ang_pack\":null") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"tb_peers\":0") != null);
    }

    // Dynamic wired_mib update reflected live in GET /health
    srv.setWiredMib(2048);
    {
        const resp = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"wired_mib\":2048") != null);
    }

    // GET /v1/models
    {
        const resp = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"object\":\"list\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"id\":\"qwen3-test-0.6b\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"owned_by\":\"aminfer\"") != null);
    }

    // 404 Not Found
    {
        const resp = try testHttpExchange(port, "GET /v1/does-not-exist HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 404 Not Found\r\n"));
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(body);
    }

    // 405 Method Not Allowed
    {
        const resp = try testHttpExchange(port, "POST /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try std.testing.expectEqualStrings("GET", extractHeaderValue(resp, "Allow") orelse "");
        try expectValidJson(extractHttpBody(resp) orelse return error.TestUnexpectedResult);

        const resp2 = try testHttpExchange(port, "GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp2, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try std.testing.expectEqualStrings("POST", extractHeaderValue(resp2, "Allow") orelse "");
        try expectValidJson(extractHttpBody(resp2) orelse return error.TestUnexpectedResult);
    }

    // 400 Bad Request
    {
        var req_buf: [1024]u8 = undefined;
        const resp = try testHttpPostJson(port, "/v1/chat/completions", "{bad json", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request\r\n"));
        try expectValidJson(extractHttpBody(resp) orelse return error.TestUnexpectedResult);
    }

    // Transfer-Encoding: chunked POST support
    {
        const chunked_req =
            "POST /v1/chat/completions HTTP/1.1\r\n" ++
            "Host: localhost\r\n" ++
            "Transfer-Encoding: chunked\r\n" ++
            "\r\n" ++
            "1c\r\n{\"messages\":[{\"role\":\"user\",\r\n" ++
            "16\r\n\"content\":\"chunked\"}]}\r\n" ++
            "0\r\n\r\n";
        const resp = try testHttpExchange(port, chunked_req, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"content\":\"ok\"") != null);
    }
}

test "POST /v1/chat/completions streaming & non-streaming <think> split and D11 TRNG seed_used + replay" {
    const MockEngine = struct {
        last_prompt: [512]u8 = undefined,
        last_prompt_len: std.atomic.Value(usize) = .init(0),

        fn generate(ctx_raw: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_raw));
            const copy_len = @min(job.prompt.len, self.last_prompt.len);
            @memcpy(self.last_prompt[0..copy_len], job.prompt[0..copy_len]);
            self.last_prompt_len.store(copy_len, .release);

            _ = stream.setPromptTokens(12);

            if (job.temperature > 0.0) {
                // Deterministic function of the slot's D11 Xoshiro256 PRNG stream so
                // explicit `seed` replays bit-exact tokens while unseeded TRNG varies.
                const vocab = [_][]const u8{ "alpha", "beta", "gamma", "delta", "omega", "zeta", "sigma", "kappa" };
                _ = stream.emitTokenBytes("<thi");
                _ = stream.emitTokenBytes("nk>roll ");
                var i: u32 = 0;
                while (i < 4) : (i += 1) {
                    const pick = job.rng.nextU64() % vocab.len;
                    if (!stream.emitTokenBytes(vocab[pick])) return;
                    if (i < 3) {
                        if (!stream.emitBytes(" ", 0)) return;
                    }
                }
                _ = stream.emitTokenBytes("</th");
                _ = stream.emitTokenBytes("ink>pick=");
                var num_buf: [32]u8 = undefined;
                const draw = job.rng.nextU64() % 1_000_000;
                const s = std.fmt.bufPrint(&num_buf, "{d}", .{draw}) catch unreachable;
                _ = stream.emitTokenBytes(s);
                stream.finish(.stop, 12);
                return;
            }

            // Greedy mode: split `<think>`, `</think>`, quotes, newlines, and multi-byte UTF-8.
            const pieces = [_][]const u8{
                "<t",
                "hink>",
                "step \"1\"\n",
                "step 2",
                "</t",
                "hink>",
                "Ans: ",
                "\xE4\xBD", // First 2 bytes of '你'
                "\xA0\xE5\xA5\xBD", // Last byte of '你' + '好'
            };
            for (pieces) |p| {
                if (!stream.emitTokenBytes(p)) return;
            }
            stream.finish(.stop, 12);
        }
    };

    var mock = MockEngine{};
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-0.6b",
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &mock, .generateFn = MockEngine.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    // 1. Greedy stream: true verifying ChatML prompt, fragmented <think> split, UTF-8, and timings.
    {
        const body =
            \\{"messages":[{"role":"system","content":"You are aminfer."},{"role":"user","content":"Hi"}],"stream":true,"temperature":0.0}
        ;
        const resp = try testHttpPostJson(port, "/v1/chat/completions", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("text/event-stream", extractHeaderValue(resp, "Content-Type") orelse "");
        try std.testing.expectEqualStrings("0", extractHeaderValue(resp, "X-Aminfer-Seed-Used") orelse "");
        try std.testing.expectEqualStrings("greedy", extractHeaderValue(resp, "X-Aminfer-Seed-Source") orelse "");

        const plen = mock.last_prompt_len.load(.acquire);
        try std.testing.expectEqualStrings(
            "<|im_start|>system\nYou are aminfer.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
            mock.last_prompt[0..plen],
        );

        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"seed_used\":0,\"seed_source\":\"greedy\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"reasoning_content\":\"step \\\"1\\\"\\n\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"reasoning_content\":\"step 2\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"content\":\"Ans: \"") != null);
        // Split 3-byte UTF-8 `'你'` completed on the next token, followed by `'好'`,
        // each emitted as valid UTF-8 with zero broken surrogate/byte sequences.
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"content\":\"你\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"content\":\"好\"") != null);
        try std.testing.expect(std.unicode.utf8ValidateSlice(sse));
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"prompt_tokens\":12,\"completion_tokens\":9,\"total_tokens\":21") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"aminfer_timings\":{\"ttft_ms\":") != null);
        try std.testing.expect(std.mem.endsWith(u8, sse, "data: [DONE]\n\n"));
    }

    // 2. Greedy stream: false verifying message.reasoning_content & message.content.
    {
        const body =
            \\{"messages":[{"role":"user","content":"Hi"}],"stream":false,"temperature":0.0}
        ;
        const resp = try testHttpPostJson(port, "/v1/chat/completions", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const json = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"object\":\"chat.completion\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"content\":\"Ans: 你好\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"reasoning_content\":\"step \\\"1\\\"\\nstep 2\"") != null);
    }

    // 3. D11 unseeded hardware TRNG diversity across 4 requests + bit-exact explicit replay!
    var hw_seeds: [4]u64 = undefined;
    var first_hw_content: [256]u8 = undefined;
    var first_hw_content_len: usize = 0;

    for (0..4) |i| {
        const body =
            \\{"messages":[{"role":"user","content":"roll"}],"stream":false,"temperature":0.8}
        ;
        const resp = try testHttpPostJson(port, "/v1/chat/completions", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("hardware_trng", extractHeaderValue(resp, "X-Aminfer-Seed-Source") orelse "");
        const seed_hdr = extractHeaderValue(resp, "X-Aminfer-Seed-Used") orelse return error.TestUnexpectedResult;
        const seed_val = try std.fmt.parseInt(u64, seed_hdr, 10);
        hw_seeds[i] = seed_val;
        for (hw_seeds[0..i]) |prev| {
            try std.testing.expect(prev != seed_val);
        }

        const json = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        var expected_seed_json: [96]u8 = undefined;
        const needle = try std.fmt.bufPrint(&expected_seed_json, "\"seed_used\":{d},\"seed_source\":\"hardware_trng\"", .{seed_val});
        try std.testing.expect(std.mem.indexOf(u8, json, needle) != null);

        if (i == 0) {
            const marker = "\"message\":";
            const start = std.mem.indexOf(u8, json, marker) orelse return error.TestUnexpectedResult;
            const end = std.mem.indexOfPos(u8, json, start, "},\"finish_reason\"") orelse return error.TestUnexpectedResult;
            const msg_slice = json[start..end];
            @memcpy(first_hw_content[0..msg_slice.len], msg_slice);
            first_hw_content_len = msg_slice.len;
        }
    }

    // Replay hw_seeds[0] explicitly and assert bit-exact identical reasoning_content + content!
    {
        var replay_body_buf: [256]u8 = undefined;
        const replay_body = try std.fmt.bufPrint(
            &replay_body_buf,
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"roll\"}}],\"stream\":false,\"temperature\":0.8,\"seed\":{d}}}",
            .{hw_seeds[0]},
        );
        const resp = try testHttpPostJson(port, "/v1/chat/completions", replay_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("explicit", extractHeaderValue(resp, "X-Aminfer-Seed-Source") orelse "");
        const json = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        try std.testing.expect(std.mem.indexOf(u8, json, first_hw_content[0..first_hw_content_len]) != null);
        var exp_buf: [96]u8 = undefined;
        const exp_seed = try std.fmt.bufPrint(&exp_buf, "\"seed_used\":{d},\"seed_source\":\"explicit\"", .{hw_seeds[0]});
        try std.testing.expect(std.mem.indexOf(u8, json, exp_seed) != null);
    }
}

test "POST /v1/responses and POST /v1/messages stateless streaming & non-streaming adapters" {
    const Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(7);
            const parts = [_][]const u8{ "<think>", "reason A", "</think>", "Final B" };
            for (parts) |p| {
                if (!stream.emitTokenBytes(p)) return;
            }
            stream.finish(.stop, 7);
        }
    };
    var dummy_ctx: u8 = 0;

    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-adapter",
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy_ctx, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    // 1. /v1/responses stream: true
    {
        const body =
            \\{"input":"Solve X","instructions":"Be concise","stream":true,"seed":77,"temperature":0.5}
        ;
        const resp = try testHttpPostJson(port, "/v1/responses", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("77", extractHeaderValue(resp, "X-Aminfer-Seed-Used") orelse "");
        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.created\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.reasoning_summary_text.delta\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"delta\":\"reason A\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.output_text.delta\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"delta\":\"Final B\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.completed\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"seed_used\":77,\"seed_source\":\"explicit\"") != null);
    }

    // 2. /v1/responses stream: false
    {
        const body =
            \\{"input":[{"role":"user","content":"Solve X"}],"stream":false}
        ;
        const resp = try testHttpPostJson(port, "/v1/responses", body, &req_buf, &resp_buf);
        const json = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"object\":\"response\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"type\":\"reasoning\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"text\":\"reason A\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"output_text\":\"Final B\"") != null);
    }

    // 3. /v1/messages stream: true
    {
        const body =
            \\{"system":"You are helpful","messages":[{"role":"user","content":"Hi"}],"max_tokens":32,"stream":true,"seed":99,"temperature":0.7}
        ;
        const resp = try testHttpPostJson(port, "/v1/messages", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("99", extractHeaderValue(resp, "X-Aminfer-Seed-Used") orelse "");
        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: message_start\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"input_tokens\":7") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"type\":\"thinking_delta\",\"thinking\":\"reason A\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"type\":\"text_delta\",\"text\":\"Final B\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: message_delta\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"stop_reason\":\"end_turn\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: message_stop\n") != null);
    }

    // 4. /v1/messages stream: false
    {
        const body =
            \\{"messages":[{"role":"user","content":"Hi"}],"max_tokens":32,"stream":false}
        ;
        const resp = try testHttpPostJson(port, "/v1/messages", body, &req_buf, &resp_buf);
        const json = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"type\":\"message\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "{\"type\":\"thinking\",\"thinking\":\"reason A\",\"signature\":\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "{\"type\":\"text\",\"text\":\"Final B\"}") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"stop_reason\":\"end_turn\"") != null);
    }
}

test "16 simultaneous concurrent loopback streaming clients complete losslessly" {
    const Mock = struct {
        fn generate(_: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(4);
            _ = stream.emitTokenBytes("<think>t</think>");
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "seed={d}", .{job.seed_used}) catch unreachable;
            _ = stream.emitTokenBytes(s);
            stream.finish(.stop, 4);
        }
    };
    var dummy_ctx: u8 = 0;

    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-load",
        .max_conns = 32,
        .max_active_requests = 24,
        .job_ring_cap = 64,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy_ctx, .generateFn = Mock.generate });
    defer srv.stop();

    const num_clients: usize = 16;
    const ClientOutcome = struct {
        ok: bool = false,
    };

    const ClientTask = struct {
        fn run(port: u16, id: usize, start_gate: *std.atomic.Value(bool), out: *ClientOutcome) void {
            while (!start_gate.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
            const seed: u64 = 1000 + id;
            var body_buf: [256]u8 = undefined;
            var req_buf: [1024]u8 = undefined;
            var resp_buf: [8192]u8 = undefined;

            const endpoint_mod = id % 3;
            const path: []const u8 = switch (endpoint_mod) {
                0 => "/v1/chat/completions",
                1 => "/v1/responses",
                else => "/v1/messages",
            };
            const body = switch (endpoint_mod) {
                1 => std.fmt.bufPrint(
                    &body_buf,
                    "{{\"input\":\"c{d}\",\"stream\":true,\"temperature\":0.7,\"seed\":{d}}}",
                    .{ id, seed },
                ) catch return,
                else => std.fmt.bufPrint(
                    &body_buf,
                    "{{\"messages\":[{{\"role\":\"user\",\"content\":\"c{d}\"}}],\"stream\":true,\"temperature\":0.7,\"seed\":{d}}}",
                    .{ id, seed },
                ) catch return,
            };

            const resp = testHttpPostJson(port, path, body, &req_buf, &resp_buf) catch return;
            if (!std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n")) return;
            var expected_buf: [32]u8 = undefined;
            const expected_tok = std.fmt.bufPrint(&expected_buf, "seed={d}", .{seed}) catch return;
            if (std.mem.indexOf(u8, resp, expected_tok) == null) return;
            out.ok = true;
        }
    };

    var start_gate = std.atomic.Value(bool).init(false);
    var outcomes: [num_clients]ClientOutcome = @splat(.{});
    var threads: [num_clients]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |t| t.join();

    for (0..num_clients) |i| {
        threads[i] = try std.Thread.spawn(.{}, ClientTask.run, .{ srv.boundPort(), i, &start_gate, &outcomes[i] });
        spawned += 1;
    }
    start_gate.store(true, .release);

    for (threads[0..spawned]) |t| t.join();
    spawned = 0;

    for (outcomes) |o| {
        try std.testing.expect(o.ok);
    }
    try std.testing.expectEqual(@as(u64, num_clients), srv.stats().total_requests);
}

test "mid-stream client disconnect cancels worker immediately without SIGPIPE and recycles slot" {
    const SlowMock = struct {
        tokens_emitted: std.atomic.Value(u32) = .init(0),
        saw_cancel: std.atomic.Value(bool) = .init(false),
        started: std.atomic.Value(bool) = .init(false),

        fn generate(ctx_raw: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_raw));
            if (job.max_tokens == 2) {
                // Fast post-cancel health check request.
                _ = stream.setPromptTokens(2);
                _ = stream.emitTokenBytes("recovered");
                stream.finish(.stop, 2);
                return;
            }
            self.started.store(true, .release);
            _ = stream.setPromptTokens(5);
            var i: u32 = 0;
            while (i < 10_000) : (i += 1) {
                if (stream.isCancelled()) {
                    self.saw_cancel.store(true, .release);
                    return;
                }
                if (!stream.emitTokenBytes("tok ")) {
                    self.saw_cancel.store(true, .release);
                    return;
                }
                _ = self.tokens_emitted.fetchAdd(1, .release);
                sleepNs(2 * std.time.ns_per_ms);
            }
            stream.finish(.length, 5);
        }
    };

    var mock = SlowMock{};
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-cancel",
        .max_conns = 4,
        .max_active_requests = 1,
        .job_ring_cap = 4,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &mock, .generateFn = SlowMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    // Connect, start streaming, read initial bytes, then abruptly close socket!
    {
        const fd = try testConnectLoopback(port);
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"stream forever\"}],\"stream\":true,\"max_tokens\":10000}";
        var req_buf: [512]u8 = undefined;
        var w = FixedWriter.init(&req_buf);
        try w.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ body.len, body },
        );
        try testSendAll(fd, w.written());

        var first_buf: [512]u8 = undefined;
        const n = std.c.recv(fd, &first_buf, first_buf.len, 0);
        try std.testing.expect(n > 0);
        // Abrupt disconnect mid-stream!
        _ = std.c.close(fd);
    }

    // Wait up to 1 second for the worker to observe cancellation and slot to recycle.
    const deadline = monotonicNowNs() + 1 * std.time.ns_per_s;
    while (monotonicNowNs() < deadline) {
        if (mock.saw_cancel.load(.acquire) and srv.stats().active_requests == 0) break;
        sleepNs(2 * std.time.ns_per_ms);
    }

    try std.testing.expect(mock.saw_cancel.load(.acquire));
    try std.testing.expect(mock.tokens_emitted.load(.acquire) < 500);
    try std.testing.expectEqual(@as(usize, 0), srv.stats().active_requests);

    // Verify the single slot recycled cleanly and serves a new request normally.
    var req_buf: [512]u8 = undefined;
    var resp_buf: [4096]u8 = undefined;
    const resp = try testHttpPostJson(
        port,
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"stream\":false,\"max_tokens\":2}",
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, resp, "\"content\":\"recovered\"") != null);
}

test "503 Service Unavailable backpressure when all preallocated active request slots are full" {
    const GateMock = struct {
        in_flight: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),

        fn generate(ctx_raw: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_raw));
            self.in_flight.store(true, .release);
            while (!self.release.load(.acquire) and !stream.isCancelled()) {
                sleepNs(1 * std.time.ns_per_ms);
            }
            _ = stream.setPromptTokens(3);
            _ = stream.emitTokenBytes("done");
            stream.finish(.stop, 3);
        }
    };

    var mock = GateMock{};
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-503",
        .max_conns = 6,
        .max_active_requests = 1,
        .job_ring_cap = 4,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &mock, .generateFn = GateMock.generate });
    defer srv.stop();

    const port = srv.boundPort();

    // Occupy the single active inference slot in a background client thread.
    const Holder = struct {
        ok: bool = false,
        fn run(p: u16, out: *@This()) void {
            var req_buf: [512]u8 = undefined;
            var resp_buf: [4096]u8 = undefined;
            const resp = testHttpPostJson(
                p,
                "/v1/chat/completions",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hold\"}],\"stream\":true}",
                &req_buf,
                &resp_buf,
            ) catch return;
            out.ok = std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n") and
                std.mem.indexOf(u8, resp, "\"content\":\"done\"") != null;
        }
    };
    var holder = Holder{};
    var holder_thread: ?std.Thread = try std.Thread.spawn(.{}, Holder.run, .{ port, &holder });
    defer {
        mock.release.store(true, .release);
        if (holder_thread) |t| t.join();
    }

    const deadline = monotonicNowNs() + 1 * std.time.ns_per_s;
    while (!mock.in_flight.load(.acquire) and monotonicNowNs() < deadline) {
        sleepNs(1 * std.time.ns_per_ms);
    }
    try std.testing.expect(mock.in_flight.load(.acquire));

    // Second concurrent inference request must receive 503 Service Unavailable immediately.
    var req_buf: [512]u8 = undefined;
    var resp_buf: [4096]u8 = undefined;
    {
        const resp = try testHttpPostJson(
            port,
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"overflow\"}],\"stream\":true}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 503 Service Unavailable\r\n"));
        try expectValidJson(extractHttpBody(resp) orelse return error.TestUnexpectedResult);
        try std.testing.expect(std.mem.indexOf(u8, resp, "server_overloaded") != null);
        try std.testing.expectEqual(@as(u64, 1), srv.stats().rejected_503_count);
    }

    // Meanwhile GET /health still succeeds with active_requests == 1!
    {
        const resp = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"active_requests\":1") != null);
    }

    // Release the holder and confirm it completes cleanly.
    mock.release.store(true, .release);
    if (holder_thread) |t| {
        t.join();
        holder_thread = null;
    }
    try std.testing.expect(holder.ok);
}

test "steady-state HTTP/SSE serving performs zero dynamic heap allocations (malloc_zone_statistics)" {
    const Mock = struct {
        fn generate(_: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(6);
            _ = stream.emitTokenBytes("<think>ok</think>");
            _ = job.rng.nextU64();
            _ = stream.emitTokenBytes("zero-alloc!");
            stream.finish(.stop, 6);
        }
    };
    var dummy_ctx: u8 = 0;

    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-zero-alloc",
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy_ctx, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [1024]u8 = undefined;
    var resp_buf: [8192]u8 = undefined;

    // Warm up every endpoint, syscall, and dyld lazy symbol once before snapshotting.
    _ = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
    _ = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
    _ = try testHttpPostJson(port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"w\"}],\"stream\":true,\"temperature\":0.7}", &req_buf, &resp_buf);
    _ = try testHttpPostJson(port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"w\"}],\"stream\":false,\"seed\":1}", &req_buf, &resp_buf);
    _ = try testHttpPostJson(port, "/v1/responses", "{\"input\":\"w\",\"stream\":true}", &req_buf, &resp_buf);
    _ = try testHttpPostJson(port, "/v1/messages", "{\"messages\":[{\"role\":\"user\",\"content\":\"w\"}],\"stream\":true}", &req_buf, &resp_buf);

    // Wait until all warmup connections have fully closed on the server thread.
    while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
        sleepNs(500_000);
    }

    var m_warm: MallocStatistics = std.mem.zeroes(MallocStatistics);
    malloc_zone_statistics(null, &m_warm);

    var m_before: MallocStatistics = std.mem.zeroes(MallocStatistics);
    malloc_zone_statistics(null, &m_before);

    // Steady-state loop across all 5 endpoints (24 full TCP HTTP/SSE exchanges).
    for (0..4) |_| {
        const r1 = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));

        const r2 = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 200 OK\r\n"));

        const r3 = try testHttpPostJson(
            port,
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":true,\"temperature\":0.7}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.indexOf(u8, r3, "data: [DONE]\n\n") != null);

        const r4 = try testHttpPostJson(
            port,
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":false,\"temperature\":0.7,\"seed\":12345}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.indexOf(u8, r4, "\"content\":\"zero-alloc!\"") != null);

        const r5 = try testHttpPostJson(
            port,
            "/v1/responses",
            "{\"input\":\"hello\",\"stream\":true}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.indexOf(u8, r5, "event: response.completed\n") != null);

        const r6 = try testHttpPostJson(
            port,
            "/v1/messages",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":true}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.indexOf(u8, r6, "event: message_stop\n") != null);
    }

    while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
        sleepNs(500_000);
    }

    var m_after: MallocStatistics = std.mem.zeroes(MallocStatistics);
    malloc_zone_statistics(null, &m_after);

    try std.testing.expect(m_after.blocks_in_use <= m_before.blocks_in_use);
    try std.testing.expect(m_after.size_in_use <= m_before.size_in_use);
}

test "parseIpv4, QoS USER_INITIATED startup, finish_reason length, and connection-table 503 overflow" {
    try std.testing.expectEqual([4]u8{ 127, 0, 0, 1 }, try parseIpv4("127.0.0.1"));
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, try parseIpv4("0.0.0.0"));
    try std.testing.expectError(error.InvalidIpv4, parseIpv4("127.0.0"));
    try std.testing.expectError(error.InvalidIpv4, parseIpv4("127.0.0.256"));
    try std.testing.expectError(error.InvalidIpv4, parseIpv4("localhost"));

    const LengthMock = struct {
        fn generate(_: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(3);
            var i: u32 = 0;
            while (i < job.max_tokens) : (i += 1) {
                if (!stream.emitTokenBytes("x")) return;
            }
            stream.finish(.length, 3);
        }
    };
    var dummy_ctx: u8 = 0;

    // Exercise `apply_qos = true` (QOS_CLASS_USER_INITIATED) and `max_conns = 2` overflow 503.
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-qos",
        .max_conns = 2,
        .max_active_requests = 2,
        .job_ring_cap = 4,
        .apply_qos = true,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy_ctx, .generateFn = LengthMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [512]u8 = undefined;
    var resp_buf: [4096]u8 = undefined;

    // Verify finish_reason: "length" on /v1/chat/completions and stop_reason: "max_tokens" on /v1/messages.
    {
        const r1 = try testHttpPostJson(
            port,
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":3,\"enable_thinking\":false,\"stream\":true}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.indexOf(u8, r1, "\"finish_reason\":\"length\"") != null);

        const r2 = try testHttpPostJson(
            port,
            "/v1/messages",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,\"stream\":true}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.indexOf(u8, r2, "\"stop_reason\":\"max_tokens\"") != null);
    }

    // Hold both connection slots open simultaneously, then verify a 3rd TCP connection
    // immediately receives the static zero-alloc 503 response.
    const idle1 = try testConnectLoopback(port);
    defer _ = std.c.close(idle1);
    const idle2 = try testConnectLoopback(port);
    defer _ = std.c.close(idle2);

    const deadline = monotonicNowNs() + 1 * std.time.ns_per_s;
    while (srv.stats().active_conns < 2 and monotonicNowNs() < deadline) {
        sleepNs(1 * std.time.ns_per_ms);
    }
    try std.testing.expectEqual(@as(usize, 2), srv.stats().active_conns);

    const overflow_fd = try testConnectLoopback(port);
    defer _ = std.c.close(overflow_fd);
    const overflow_resp = try testRecvAll(overflow_fd, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, overflow_resp, "HTTP/1.1 503 Service Unavailable\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, overflow_resp, "server_overloaded") != null);
    try std.testing.expect(srv.stats().rejected_503_count >= 1);
}

fn testTmpAngPathServer(buf: *[256]u8, name: []const u8) ![:0]const u8 {
    return paths.tmpPathZ(buf, name);
}

/// Extracts concatenated `delta.content` strings from an OpenAI SSE response into `out`.
fn extractOpenAiSseContent(sse: []const u8, out: []u8) []const u8 {
    var pos: usize = 0;
    var lines = std.mem.splitScalar(u8, sse, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const payload = line[6..];
        if (std.mem.eql(u8, payload, "[DONE]")) continue;
        const needle = "\"content\":\"";
        const idx = std.mem.indexOf(u8, payload, needle) orelse continue;
        const start = idx + needle.len;
        const end = std.mem.indexOfScalarPos(u8, payload, start, '"') orelse continue;
        const chunk = payload[start..end];
        if (pos + chunk.len <= out.len) {
            @memcpy(out[pos .. pos + chunk.len], chunk);
            pos += chunk.len;
        }
    }
    return out[0..pos];
}

test "C14 8 concurrent batched SSE clients: M>=4..8, interleaved delivery, p50/p99 TTFT << serial, D11 seed parity, disconnect cleanup, and zero steady-state malloc" {
    const gpa = std.testing.allocator;

    const BatchMock = struct {
        step_delay_ns: u64 = 2 * std.time.ns_per_ms,
        prefix_hit_len: u32 = 8,
        released_count: std.atomic.Value(u32) = .init(0),
        unpinned_count: std.atomic.Value(u32) = .init(0),
        pinned_handles: [batch_sched.MAX_BATCH_SLOTS]u64 = @splat(0),
        next_handle: u64 = 1,

        fn tokenize(_: *anyopaque, job: *const InferenceJob, out_tokens: []u32) batch_sched.BackendError!usize {
            const n = @min(@max(job.prompt.len / 4, 12), out_tokens.len);
            for (0..n) |i| {
                out_tokens[i] = if (i == 0 and std.mem.indexOf(u8, job.prompt, "SHARED_SYS") != null)
                    7777
                else
                    @intCast((job.prompt[i % job.prompt.len]) + 1);
            }
            return n;
        }

        fn detokenize(_: *anyopaque, tok: u32, out_bytes: []u8) []const u8 {
            const alphabet = "abcdefghijklmnopqrstuvwxyz0123456789";
            const c = alphabet[tok % alphabet.len];
            out_bytes[0] = c;
            return out_bytes[0..1];
        }

        fn lookupPrefix(ctx_ptr: *anyopaque, slot_id: u16, prompt_tokens: []const u32) batch_sched.PrefixLookupResult {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (prompt_tokens.len > self.prefix_hit_len and prompt_tokens[0] == 7777) {
                const h = self.next_handle;
                self.next_handle += 1;
                self.pinned_handles[slot_id] = h;
                return .{ .matched_tokens = self.prefix_hit_len, .prefix_handle = h };
            }
            return .{};
        }

        fn sampleToken(rng_ptr: *rng_mod.RequestRng, temp: f32, pos: u32, prev: u32) u32 {
            if (temp > 0.0) {
                return @intCast((rng_ptr.nextU64() ^ (@as(u64, pos) *% 131) ^ prev) % 36);
            }
            return (pos * 7 + prev) % 36;
        }

        fn prefillSlot(ctx_ptr: *anyopaque, chunk: *const batch_sched.PrefillChunkView) batch_sched.BackendError!batch_sched.PrefillResult {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (!chunk.is_final_chunk) return .{};
            if (self.step_delay_ns > 0) sleepNs(self.step_delay_ns / 4);
            const tok = sampleToken(chunk.rng, chunk.temperature, chunk.total_prompt_len, chunk.tokens[chunk.tokens.len - 1]);
            return .{ .first_token = tok };
        }

        fn stepDecodeBatch(ctx_ptr: *anyopaque, view: *const batch_sched.BatchStepView, out: []u32) batch_sched.BackendError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (self.step_delay_ns > 0) sleepNs(self.step_delay_ns);
            for (0..view.batchSize()) |b| {
                out[b] = sampleToken(view.rngs[b], view.temperatures[b], view.seq_positions[b], view.input_tokens[b]);
            }
        }

        fn releaseSlot(ctx_ptr: *anyopaque, slot_id: u16, prefix_handle: u64) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            _ = self.released_count.fetchAdd(1, .acq_rel);
            if (prefix_handle != 0) {
                std.debug.assert(self.pinned_handles[slot_id] == prefix_handle);
                self.pinned_handles[slot_id] = 0;
                _ = self.unpinned_count.fetchAdd(1, .acq_rel);
            }
        }

        fn batchHandler(self: *@This()) BatchEngineHandler {
            return .{
                .ctx = self,
                .tokenizeFn = tokenize,
                .detokenizeFn = detokenize,
                .backend = .{
                    .ctx = self,
                    .lookupPrefixFn = lookupPrefix,
                    .prefillSlotFn = prefillSlot,
                    .stepDecodeBatchFn = stepDecodeBatch,
                    .releaseSlotFn = releaseSlot,
                },
            };
        }

        // Matching single-slot serial generator with identical per-token delay for TTFT comparison.
        fn serialGenerate(ctx_ptr: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            _ = stream.setPromptTokens(12);
            if (self.step_delay_ns > 0) sleepNs(self.step_delay_ns / 4);
            for (0..job.max_tokens) |step_i| {
                if (stream.isCancelled()) return;
                if (step_i > 0 and self.step_delay_ns > 0) sleepNs(self.step_delay_ns);
                var b: [1]u8 = .{'a'};
                if (!stream.emitTokenBytes(&b)) return;
            }
            stream.finish(.length, 12);
        }
    };

    const ClientJob = struct {
        port: u16,
        path: []const u8,
        body: []const u8,
        resp_buf: [16384]u8 = undefined,
        resp_len: usize = 0,
        ttft_ns: u64 = 0,
        ok: bool = false,

        fn run(c: *@This()) void {
            var req_buf: [1024]u8 = undefined;
            const req = std.fmt.bufPrint(
                &req_buf,
                "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ c.path, c.body.len, c.body },
            ) catch return;
            const t0 = monotonicNowNs();
            const fd = testConnectLoopback(c.port) catch return;
            defer _ = std.c.close(fd);
            testSendAll(fd, req) catch return;

            var total: usize = 0;
            var saw_data = false;
            while (total < c.resp_buf.len) {
                const n = std.c.recv(fd, &c.resp_buf[total], c.resp_buf.len - total, 0);
                if (n > 0) {
                    total += @intCast(n);
                    if (!saw_data and std.mem.indexOf(u8, c.resp_buf[0..total], "data: ") != null) {
                        c.ttft_ns = monotonicNowNs() -| t0;
                        saw_data = true;
                    }
                } else if (n == 0) {
                    break;
                } else {
                    if (std.c.errno(n) == .INTR) continue;
                    return;
                }
            }
            c.resp_len = total;
            c.ok = saw_data and total > 0;
        }
    };

    // 1. Measure 8-client serial queueing TTFT baseline (`start(EngineHandler)`).
    var serial_mock = BatchMock{ .step_delay_ns = 2 * std.time.ns_per_ms };
    const serial_srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "c14-serial",
        .max_conns = 16,
        .max_active_requests = 16,
        .apply_qos = false,
    });
    defer serial_srv.deinit(gpa);
    try serial_srv.start(.{ .ctx = &serial_mock, .generateFn = BatchMock.serialGenerate });
    defer serial_srv.stop();

    var serial_clients: [8]ClientJob = undefined;
    var serial_threads: [8]std.Thread = undefined;
    const serial_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":true,\"max_tokens\":12,\"temperature\":0.0}";
    for (&serial_clients, 0..) |*c, i| {
        c.* = .{ .port = serial_srv.boundPort(), .path = "/v1/chat/completions", .body = serial_body };
        serial_threads[i] = try std.Thread.spawn(.{}, ClientJob.run, .{c});
    }
    for (&serial_threads) |t| t.join();
    var serial_ttfts: [8]u64 = undefined;
    for (serial_clients, 0..) |c, i| {
        try std.testing.expect(c.ok);
        serial_ttfts[i] = c.ttft_ns;
    }
    std.mem.sort(u64, &serial_ttfts, {}, std.sort.asc(u64));
    const serial_p50 = serial_ttfts[4];
    const serial_p99 = serial_ttfts[7];

    // 2. Now run the continuous-batching server (`startBatched`)!
    var batch_mock = BatchMock{ .step_delay_ns = 2 * std.time.ns_per_ms };
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "c14-batched",
        .max_conns = 16,
        .max_active_requests = 16,
        .max_batch_size = 8,
        .max_prefill_chunk_tokens = 512,
        .max_prompt_tokens = 256,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.startBatched(batch_mock.batchHandler());
    defer srv.stop();

    const port = srv.boundPort();

    // 2a. Solo reference run with explicit D11 seed (`B = 1`).
    var solo_req_buf: [1024]u8 = undefined;
    var solo_resp_buf: [16384]u8 = undefined;
    const seeded_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"SHARED_SYS deterministic replay\"}],\"stream\":true,\"max_tokens\":12,\"temperature\":0.8,\"seed\":123456789012345}";
    const solo_resp = try testHttpPostJson(port, "/v1/chat/completions", seeded_body, &solo_req_buf, &solo_resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, solo_resp, "HTTP/1.1 200 OK\r\n"));
    _ = try expectValidSseJsonFrames(extractHttpBody(solo_resp) orelse return error.TestUnexpectedResult);
    var solo_text_buf: [128]u8 = undefined;
    const solo_text = extractOpenAiSseContent(extractHttpBody(solo_resp).?, &solo_text_buf);
    try std.testing.expectEqual(@as(usize, 12), solo_text.len);

    // 2b. Launch 8 simultaneous SSE clients (including /v1/chat/completions, /v1/responses,
    //     /v1/messages, shared prefix hits, and two identical explicit-seed requests!).
    const body_trng = "{\"messages\":[{\"role\":\"user\",\"content\":\"SHARED_SYS concurrent batch\"}],\"stream\":true,\"max_tokens\":12,\"temperature\":0.8}";
    const body_resp_ep = "{\"input\":\"SHARED_SYS responses stream\",\"stream\":true,\"max_tokens\":12,\"temperature\":0.7}";
    const body_msg_ep = "{\"messages\":[{\"role\":\"user\",\"content\":\"SHARED_SYS messages stream\"}],\"stream\":true,\"max_tokens\":12,\"temperature\":0.7}";

    var clients: [8]ClientJob = undefined;
    var threads: [8]std.Thread = undefined;
    for (&clients, 0..) |*c, i| {
        if (i == 0 or i == 4) {
            c.* = .{ .port = port, .path = "/v1/chat/completions", .body = seeded_body };
        } else if (i == 5) {
            c.* = .{ .port = port, .path = "/v1/responses", .body = body_resp_ep };
        } else if (i == 6) {
            c.* = .{ .port = port, .path = "/v1/messages", .body = body_msg_ep };
        } else {
            c.* = .{ .port = port, .path = "/v1/chat/completions", .body = body_trng };
        }
        threads[i] = try std.Thread.spawn(.{}, ClientJob.run, .{c});
    }
    for (&threads) |t| t.join();

    var batched_ttfts: [8]u64 = undefined;
    for (&clients, 0..) |*c, i| {
        try std.testing.expect(c.ok);
        const resp = c.resp_buf[0..c.resp_len];
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        const frames = try expectValidSseJsonFrames(body);
        try std.testing.expect(frames >= 12);
        batched_ttfts[i] = c.ttft_ns;
    }

    // Verify D11 explicit seed bit-exactness under concurrent B=8 batching!
    var c0_buf: [128]u8 = undefined;
    var c4_buf: [128]u8 = undefined;
    const c0_text = extractOpenAiSseContent(extractHttpBody(clients[0].resp_buf[0..clients[0].resp_len]).?, &c0_buf);
    const c4_text = extractOpenAiSseContent(extractHttpBody(clients[4].resp_buf[0..clients[4].resp_len]).?, &c4_buf);
    try std.testing.expectEqualStrings(solo_text, c0_text);
    try std.testing.expectEqualStrings(solo_text, c4_text);

    // Verify continuous batching actually batched M >= 4..8 and beat serial p50/p99 TTFT!
    std.mem.sort(u64, &batched_ttfts, {}, std.sort.asc(u64));
    const batched_p50 = batched_ttfts[4];
    const batched_p99 = batched_ttfts[7];
    try std.testing.expect(batched_p50 * 2 < serial_p50);
    try std.testing.expect(batched_p99 * 3 < serial_p99);

    const st_after_8 = srv.stats();
    try std.testing.expect(st_after_8.max_observed_batch_size >= 4);
    try std.testing.expect(st_after_8.mean_batch_size > 2.0);
    try std.testing.expect(st_after_8.prefix_hit_tokens >= 8 * 8);
    try std.testing.expect(st_after_8.prefix_hit_requests >= 8);

    // Verify GET /health reflects batch telemetry and parses as valid JSON!
    {
        var h_buf: [2048]u8 = undefined;
        const h_resp = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &h_buf);
        try std.testing.expect(std.mem.startsWith(u8, h_resp, "HTTP/1.1 200 OK\r\n"));
        const h_body = extractHttpBody(h_resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(h_body);
        try std.testing.expect(std.mem.indexOf(u8, h_body, "\"active_batch_size\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, h_body, "\"mean_batch_size\":") != null);
        try std.testing.expect(std.mem.indexOf(u8, h_body, "\"prefix_hit_tokens\":") != null);
    }

    // 2c. Also test non-streaming (`stream: false`) across all 3 endpoints under `startBatched`!
    {
        const r_chat = try testHttpPostJson(port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"SHARED_SYS ns\"}],\"stream\":false,\"max_tokens\":6}", &solo_req_buf, &solo_resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_chat, "HTTP/1.1 200 OK\r\n"));
        try expectValidJson(extractHttpBody(r_chat) orelse return error.TestUnexpectedResult);

        const r_resp = try testHttpPostJson(port, "/v1/responses", "{\"input\":\"SHARED_SYS ns\",\"stream\":false,\"max_tokens\":6}", &solo_req_buf, &solo_resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_resp, "HTTP/1.1 200 OK\r\n"));
        try expectValidJson(extractHttpBody(r_resp) orelse return error.TestUnexpectedResult);

        const r_msg = try testHttpPostJson(port, "/v1/messages", "{\"messages\":[{\"role\":\"user\",\"content\":\"SHARED_SYS ns\"}],\"stream\":false,\"max_tokens\":6}", &solo_req_buf, &solo_resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_msg, "HTTP/1.1 200 OK\r\n"));
        try expectValidJson(extractHttpBody(r_msg) orelse return error.TestUnexpectedResult);
    }

    // 2d. Mid-stream client disconnect during concurrent batching:
    //     open 4 clients, abort client 0 after its first SSE bytes; verify immediate
    //     releaseSlot + prefix unpin while clients 1..3 complete losslessly.
    {
        const before_unpins = batch_mock.unpinned_count.load(.acquire);
        const before_cancels = srv.stats().cancelled_count;
        const long_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"SHARED_SYS mid-cancel\"}],\"stream\":true,\"max_tokens\":24,\"temperature\":0.7}";
        var req_str_buf: [1024]u8 = undefined;
        const req_str = try std.fmt.bufPrint(
            &req_str_buf,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ long_body.len, long_body },
        );

        var fds: [4]std.c.fd_t = .{ -1, -1, -1, -1 };
        defer for (&fds) |*fd| {
            if (fd.* >= 0) {
                _ = std.c.close(fd.*);
                fd.* = -1;
            }
        };
        for (&fds) |*fd| {
            fd.* = try testConnectLoopback(port);
            try testSendAll(fd.*, req_str);
        }

        // Read first bytes on client 0, then abort it immediately mid-stream!
        var first_buf: [512]u8 = undefined;
        const first_n = std.c.recv(fds[0], &first_buf, first_buf.len, 0);
        try std.testing.expect(first_n > 0);
        _ = std.c.close(fds[0]);
        fds[0] = -1;

        // Remaining 3 concurrent clients MUST complete losslessly!
        for (fds[1..4]) |fd| {
            const resp = try testRecvAll(fd, &solo_resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
            try std.testing.expect(std.mem.indexOf(u8, resp, "data: [DONE]\n\n") != null);
        }

        const deadline = monotonicNowNs() + 2 * std.time.ns_per_s;
        while ((srv.stats().active_requests > 0 or srv.stats().active_conns > 0) and monotonicNowNs() < deadline) {
            sleepNs(1 * std.time.ns_per_ms);
        }
        try std.testing.expectEqual(@as(usize, 0), srv.stats().active_requests);
        try std.testing.expectEqual(@as(usize, 0), srv.stats().active_conns);
        try std.testing.expect(srv.stats().cancelled_count >= before_cancels + 1);
        try std.testing.expect(batch_mock.unpinned_count.load(.acquire) >= before_unpins + 4);
    }

    // 2e. Zero steady-state `malloc_zone_statistics` delta under 8-client simultaneous batched SSE load!
    //     Drive 8 non-blocking loopback sockets simultaneously from this thread (0 pthread spawns).
    {
        batch_mock.step_delay_ns = 1 * std.time.ns_per_ms;
        var req_bytes_buf: [1024]u8 = undefined;
        const req_bytes = try std.fmt.bufPrint(
            &req_bytes_buf,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body_trng.len, body_trng },
        );

        // Wait until all prior slots are completely idle.
        while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
            sleepNs(500_000);
        }

        var m_warm: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_warm);
        var m_before: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_before);

        var sock_fds: [8]std.c.fd_t = .{ -1, -1, -1, -1, -1, -1, -1, -1 };
        var done_flags: [8]bool = @splat(false);
        var recv_totals: [8]usize = @splat(0);
        var scratch: [2048]u8 = undefined;

        for (&sock_fds) |*fd| {
            fd.* = try testConnectLoopback(port);
            try testSendAll(fd.*, req_bytes);
            try setNonBlocking(fd.*);
        }

        var remaining: usize = 8;
        const deadline = monotonicNowNs() + 5 * std.time.ns_per_s;
        while (remaining > 0 and monotonicNowNs() < deadline) {
            var progressed = false;
            for (&sock_fds, 0..) |*fd, i| {
                if (done_flags[i]) continue;
                while (true) {
                    const n = std.c.recv(fd.*, &scratch, scratch.len, 0);
                    if (n > 0) {
                        recv_totals[i] += @intCast(n);
                        progressed = true;
                    } else if (n == 0) {
                        _ = std.c.close(fd.*);
                        fd.* = -1;
                        done_flags[i] = true;
                        remaining -= 1;
                        progressed = true;
                        break;
                    } else {
                        const err = std.c.errno(n);
                        if (err == .INTR) continue;
                        if (err == .AGAIN) break;
                        return error.TestUnexpectedResult;
                    }
                }
            }
            if (!progressed) sleepNs(200_000);
        }
        try std.testing.expectEqual(@as(usize, 0), remaining);
        for (recv_totals) |n| try std.testing.expect(n > 100);

        while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
            sleepNs(500_000);
        }

        var m_after: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_after);
        try std.testing.expect(m_after.blocks_in_use <= m_before.blocks_in_use);
        try std.testing.expect(m_after.size_in_use <= m_before.size_in_use);
    }
}

test "C14 DomainNgramRegistry HTTP endpoints (GET /v1/ngram-packs, POST /v1/ngram-packs/select), per-request ngram_domain routing, and live hot-swap" {
    const gpa = std.testing.allocator;

    var p_repo1_buf: [256]u8 = undefined;
    var p_repo2_buf: [256]u8 = undefined;
    var p_docs_buf: [256]u8 = undefined;
    const p_repo1 = try testTmpAngPathServer(&p_repo1_buf, "aminfer-test-http-repo-v1.ang");
    const p_repo2 = try testTmpAngPathServer(&p_repo2_buf, "aminfer-test-http-repo-v2.ang");
    const p_docs = try testTmpAngPathServer(&p_docs_buf, "aminfer-test-http-docs.ang");
    defer _ = std.c.unlink(p_repo1.ptr);
    defer _ = std.c.unlink(p_repo2.ptr);
    defer _ = std.c.unlink(p_docs.ptr);

    const ctx_4 = [_]u32{ 10, 20, 30, 40 };
    try ngram_nvme.writeTableFile(gpa, p_repo1, &[_]ngram_nvme.BuildEntry{
        .{ .ctx = &ctx_4, .cont = &[_]u32{ 'R', '1' }, .hit_count = 50, .step_prob = 0.92 },
    }, .{ .num_buckets = 4, .corpus_id = "repo-v1", .include_table_crc = true });
    try ngram_nvme.writeTableFile(gpa, p_repo2, &[_]ngram_nvme.BuildEntry{
        .{ .ctx = &ctx_4, .cont = &[_]u32{ 'R', '2' }, .hit_count = 99, .step_prob = 0.96 },
    }, .{ .num_buckets = 4, .corpus_id = "repo-v2", .include_table_crc = true });
    try ngram_nvme.writeTableFile(gpa, p_docs, &[_]ngram_nvme.BuildEntry{
        .{ .ctx = &ctx_4, .cont = &[_]u32{ 'D', '1' }, .hit_count = 40, .step_prob = 0.88 },
    }, .{ .num_buckets = 4, .corpus_id = "docs-v1", .include_table_crc = true });

    var reg = try ngram_nvme.DomainNgramRegistry.init(gpa, .{
        .cache_pages = 8,
        .max_inflight = 2,
        .io_backend = .kqueue_aio,
        .verify_table_crc = true,
    });
    defer reg.deinit(gpa);
    _ = try reg.registerPack("repo", p_repo1, true);
    _ = try reg.registerPack("docs", p_docs, true);

    const NgramBatchBackend = struct {
        reg: *ngram_nvme.DomainNgramRegistry,

        fn tokenize(_: *anyopaque, _: *const InferenceJob, out: []u32) batch_sched.BackendError!usize {
            out[0] = 10;
            out[1] = 20;
            out[2] = 30;
            out[3] = 40;
            return 4;
        }

        fn detokenize(_: *anyopaque, tok: u32, out: []u8) []const u8 {
            out[0] = @intCast(tok & 0x7F);
            return out[0..1];
        }

        fn prefill(ctx_ptr: *anyopaque, chunk: *const batch_sched.PrefillChunkView) batch_sched.BackendError!batch_sched.PrefillResult {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            var cont: [8]u32 = undefined;
            const dom: ?[]const u8 = if (chunk.ngram_domain.len > 0) chunk.ngram_domain else null;
            const res = self.reg.queryDomain(dom, chunk.tokens, &cont) catch return error.PrefillFailed;
            return .{ .first_token = if (res.draft_len >= 1) cont[0] else '?' };
        }

        fn decode(ctx_ptr: *anyopaque, view: *const batch_sched.BatchStepView, out: []u32) batch_sched.BackendError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const fixed_ctx = [_]u32{ 10, 20, 30, 40 };
            for (0..view.batchSize()) |b| {
                var cont: [8]u32 = undefined;
                const dom: ?[]const u8 = if (view.ngram_domains[b].len > 0) view.ngram_domains[b] else null;
                const res = self.reg.queryDomain(dom, &fixed_ctx, &cont) catch return error.DecodeFailed;
                out[b] = if (res.draft_len >= 2) cont[1] else '!';
            }
        }

        fn release(_: *anyopaque, _: u16, _: u64) void {}
    };

    var nb = NgramBatchBackend{ .reg = &reg };
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "c14-ngram-srv",
        .max_conns = 8,
        .max_active_requests = 8,
        .max_batch_size = 8,
        .ngram_registry = &reg,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.startBatched(.{
        .ctx = &nb,
        .tokenizeFn = NgramBatchBackend.tokenize,
        .detokenizeFn = NgramBatchBackend.detokenize,
        .backend = .{
            .ctx = &nb,
            .prefillSlotFn = NgramBatchBackend.prefill,
            .stepDecodeBatchFn = NgramBatchBackend.decode,
            .releaseSlotFn = NgramBatchBackend.release,
        },
    });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [1024]u8 = undefined;
    var resp_buf: [8192]u8 = undefined;

    // 1. GET /v1/ngram-packs lists both loaded packs with active default "repo".
    {
        const resp = try testHttpExchange(port, "GET /v1/ngram-packs HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"default_domain\":\"repo\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"pack_count\":2") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"domain\":\"repo\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"domain\":\"docs\"") != null);
    }

    // 2. Per-request `"ngram_domain"` routing: default -> "R1", explicit "docs" -> "D1", unknown -> 400 JSON.
    {
        const r_def = try testHttpPostJson(port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"stream\":false,\"max_tokens\":2}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_def, "HTTP/1.1 200 OK\r\n"));
        const b_def = extractHttpBody(r_def) orelse return error.TestUnexpectedResult;
        try expectValidJson(b_def);
        try std.testing.expect(std.mem.indexOf(u8, b_def, "\"content\":\"R1\"") != null);

        const r_docs = try testHttpPostJson(port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"stream\":false,\"max_tokens\":2,\"ngram_domain\":\"docs\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_docs, "HTTP/1.1 200 OK\r\n"));
        const b_docs = extractHttpBody(r_docs) orelse return error.TestUnexpectedResult;
        try expectValidJson(b_docs);
        try std.testing.expect(std.mem.indexOf(u8, b_docs, "\"content\":\"D1\"") != null);

        const r_bad = try testHttpPostJson(port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"stream\":false,\"max_tokens\":2,\"ngram_domain\":\"nope\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_bad, "HTTP/1.1 400 Bad Request\r\n"));
        try expectValidJson(extractHttpBody(r_bad) orelse return error.TestUnexpectedResult);
    }

    // 3. POST /v1/ngram-packs/select switches active default live to "docs" (+ validates error paths).
    {
        const r_sel = try testHttpPostJson(port, "/v1/ngram-packs/select", "{\"domain\":\"docs\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_sel, "HTTP/1.1 200 OK\r\n"));
        const b_sel = extractHttpBody(r_sel) orelse return error.TestUnexpectedResult;
        try expectValidJson(b_sel);
        try std.testing.expect(std.mem.indexOf(u8, b_sel, "\"default_domain\":\"docs\"") != null);

        // Request omitting `"ngram_domain"` now resolves to "docs" -> "D1"!
        const r_now_docs = try testHttpPostJson(port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"stream\":false,\"max_tokens\":2}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_now_docs, "HTTP/1.1 200 OK\r\n"));
        const b_now_docs = extractHttpBody(r_now_docs) orelse return error.TestUnexpectedResult;
        try expectValidJson(b_now_docs);
        try std.testing.expect(std.mem.indexOf(u8, b_now_docs, "\"content\":\"D1\"") != null);

        // Error paths all return valid JSON!
        const r_405a = try testHttpPostJson(port, "/v1/ngram-packs", "{}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_405a, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try expectValidJson(extractHttpBody(r_405a) orelse return error.TestUnexpectedResult);

        const r_405b = try testHttpExchange(port, "GET /v1/ngram-packs/select HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_405b, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try expectValidJson(extractHttpBody(r_405b) orelse return error.TestUnexpectedResult);

        const r_404 = try testHttpPostJson(port, "/v1/ngram-packs/select", "{\"domain\":\"unknown\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_404, "HTTP/1.1 404 Not Found\r\n"));
        try expectValidJson(extractHttpBody(r_404) orelse return error.TestUnexpectedResult);

        const r_400 = try testHttpPostJson(port, "/v1/ngram-packs/select", "{\"wrong\":1}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_400, "HTTP/1.1 400 Bad Request\r\n"));
        try expectValidJson(extractHttpBody(r_400) orelse return error.TestUnexpectedResult);
    }

    // 4. Live hot-swap `swapDomainPack("repo", p_repo2)` reflected immediately on explicit "repo" & GET /v1/ngram-packs!
    {
        _ = try reg.swapDomainPack("repo", p_repo2, true);
        const r_v2 = try testHttpPostJson(port, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"stream\":false,\"max_tokens\":2,\"ngram_domain\":\"repo\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_v2, "HTTP/1.1 200 OK\r\n"));
        const b_v2 = extractHttpBody(r_v2) orelse return error.TestUnexpectedResult;
        try expectValidJson(b_v2);
        try std.testing.expect(std.mem.indexOf(u8, b_v2, "\"content\":\"R2\"") != null);

        const r_list = try testHttpExchange(port, "GET /v1/ngram-packs HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        const b_list = extractHttpBody(r_list) orelse return error.TestUnexpectedResult;
        try expectValidJson(b_list);
        try std.testing.expect(std.mem.indexOf(u8, b_list, "\"corpus_id\":\"repo-v2\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, b_list, "\"swaps\":1") != null);
        try std.testing.expect(std.mem.indexOf(u8, b_list, "\"default_domain\":\"docs\"") != null);
    }

    // 5. Verify zero steady-state malloc allocations on GET /v1/ngram-packs and POST /v1/ngram-packs/select!
    {
        while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
            sleepNs(500_000);
        }
        var m_warm: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_warm);
        var m_before: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_before);

        for (0..4) |k| {
            const sel_json = if ((k & 1) == 0) "{\"domain\":\"repo\"}" else "{\"domain\":\"docs\"}";
            const rs = try testHttpPostJson(port, "/v1/ngram-packs/select", sel_json, &req_buf, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rs, "HTTP/1.1 200 OK\r\n"));
            const rl = try testHttpExchange(port, "GET /v1/ngram-packs HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rl, "HTTP/1.1 200 OK\r\n"));
        }

        while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
            sleepNs(500_000);
        }
        var m_after: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_after);
        try std.testing.expect(m_after.blocks_in_use <= m_before.blocks_in_use);
        try std.testing.expect(m_after.size_in_use <= m_before.size_in_use);
    }
}

test "C15 parseInferenceRequest extracts exact last_user_msg_byte_offset across chat/completions, responses, and messages" {
    var prompt_buf: [2048]u8 = undefined;
    var model_buf: [64]u8 = undefined;

    // 1. /v1/chat/completions: 4-turn conversation ending in `user` -> offset right before final `<|im_start|>user\n`.
    {
        const body =
            \\{"messages":[
            \\  {"role":"system","content":"You are helpful."},
            \\  {"role":"user","content":"First question"},
            \\  {"role":"assistant","content":"First answer"},
            \\  {"role":"user","content":"Edited second question"}
            \\]}
        ;
        const p = try parseInferenceRequest(.chat_completions, body, "m", &prompt_buf, &model_buf);
        const prompt = prompt_buf[0..p.prompt_len];
        const off = p.last_user_msg_byte_offset orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings(
            "<|im_start|>user\nEdited second question<|im_end|>\n<|im_start|>assistant\n",
            prompt[off..],
        );
        try std.testing.expectEqualStrings(
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nFirst question<|im_end|>\n<|im_start|>assistant\nFirst answer<|im_end|>\n",
            prompt[0..off],
        );
    }

    // 2. /v1/chat/completions: single user turn (< 2 messages) -> null.
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Only turn\"}]}";
        const p = try parseInferenceRequest(.chat_completions, body, "m", &prompt_buf, &model_buf);
        try std.testing.expectEqual(@as(?usize, null), p.last_user_msg_byte_offset);
    }

    // 3. /v1/chat/completions: final turn is `assistant` (not `user`) -> null.
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Hello\"}]}";
        const p = try parseInferenceRequest(.chat_completions, body, "m", &prompt_buf, &model_buf);
        try std.testing.expectEqual(@as(?usize, null), p.last_user_msg_byte_offset);
    }

    // 4. /v1/responses: top-level `instructions` + string `input` (>= 2 turns ending in user).
    {
        const body = "{\"instructions\":\"Be concise.\",\"input\":\"Compute 2+2\"}";
        const p = try parseInferenceRequest(.responses, body, "m", &prompt_buf, &model_buf);
        const prompt = prompt_buf[0..p.prompt_len];
        const off = p.last_user_msg_byte_offset orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("<|im_start|>system\nBe concise.<|im_end|>\n", prompt[0..off]);
        try std.testing.expect(std.mem.startsWith(u8, prompt[off..], "<|im_start|>user\nCompute 2+2<|im_end|>\n"));
    }

    // 5. /v1/responses: multi-turn `input` array without instructions.
    {
        const body = "{\"input\":[{\"role\":\"user\",\"content\":\"Turn 1\"},{\"role\":\"assistant\",\"content\":\"Ack\"},{\"role\":\"user\",\"content\":\"Turn 2\"}]}";
        const p = try parseInferenceRequest(.responses, body, "m", &prompt_buf, &model_buf);
        const prompt = prompt_buf[0..p.prompt_len];
        const off = p.last_user_msg_byte_offset orelse return error.TestUnexpectedResult;
        try std.testing.expect(std.mem.startsWith(u8, prompt[off..], "<|im_start|>user\nTurn 2<|im_end|>\n"));
    }

    // 6. /v1/responses: bare single string `input` without `instructions` -> null.
    {
        const body = "{\"input\":\"Single turn\"}";
        const p = try parseInferenceRequest(.responses, body, "m", &prompt_buf, &model_buf);
        try std.testing.expectEqual(@as(?usize, null), p.last_user_msg_byte_offset);
    }

    // 7. /v1/messages: top-level `system` + `messages` ending in user, plus multi-turn messages.
    {
        const body = "{\"system\":\"System policy\",\"messages\":[{\"role\":\"user\",\"content\":\"Question A\"}]}";
        const p = try parseInferenceRequest(.messages, body, "m", &prompt_buf, &model_buf);
        const prompt = prompt_buf[0..p.prompt_len];
        const off = p.last_user_msg_byte_offset orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("<|im_start|>system\nSystem policy<|im_end|>\n", prompt[0..off]);
        try std.testing.expect(std.mem.startsWith(u8, prompt[off..], "<|im_start|>user\nQuestion A<|im_end|>\n"));
    }
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Q1\"},{\"role\":\"assistant\",\"content\":\"A1\"},{\"role\":\"user\",\"content\":\"Q2\"}]}";
        const p = try parseInferenceRequest(.messages, body, "m", &prompt_buf, &model_buf);
        const prompt = prompt_buf[0..p.prompt_len];
        const off = p.last_user_msg_byte_offset orelse return error.TestUnexpectedResult;
        try std.testing.expect(std.mem.startsWith(u8, prompt[off..], "<|im_start|>user\nQ2<|im_end|>\n"));
    }
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Only user\"}]}";
        const p = try parseInferenceRequest(.messages, body, "m", &prompt_buf, &model_buf);
        try std.testing.expectEqual(@as(?usize, null), p.last_user_msg_byte_offset);
    }
}

test "C15 Server forwards last_user_msg_byte_offset through BatchEngineHandler to BatchScheduler checkpoint split" {
    const gpa = std.testing.allocator;

    const BoundaryServerMock = struct {
        saw_byte_offset: std.atomic.Value(usize) = .init(0),
        saw_boundary_checkpoint: std.atomic.Value(u32) = .init(0),
        checkpoint_end_pos: std.atomic.Value(u32) = .init(0),

        fn tokenize(_: *anyopaque, job: *const InferenceJob, out_tokens: []u32) batch_sched.BackendError!usize {
            const n = @min(job.prompt.len, out_tokens.len);
            for (0..n) |i| out_tokens[i] = @as(u32, job.prompt[i]) + 1;
            return n;
        }

        // Byte-level 1:1 tokenizer mapping `job.last_user_msg_byte_offset` directly to exact token index.
        fn tokenizeWithBoundary(
            ctx_raw: *anyopaque,
            job: *const InferenceJob,
            out_tokens: []u32,
        ) batch_sched.BackendError!TokenizeResult {
            const self: *@This() = @ptrCast(@alignCast(ctx_raw));
            const n = @min(job.prompt.len, out_tokens.len);
            for (0..n) |i| out_tokens[i] = @as(u32, job.prompt[i]) + 1;
            var boundary: ?u32 = null;
            if (job.last_user_msg_byte_offset) |off| {
                self.saw_byte_offset.store(off, .release);
                if (off > 0 and off < n) boundary = @intCast(off);
            }
            return .{
                .prompt_len = n,
                .message_boundary_token = boundary,
            };
        }

        fn detokenize(_: *anyopaque, _: u32, out_bytes: []u8) []const u8 {
            out_bytes[0] = 'X';
            return out_bytes[0..1];
        }

        fn prefill(ctx_raw: *anyopaque, chunk: *const batch_sched.PrefillChunkView) batch_sched.BackendError!batch_sched.PrefillResult {
            const self: *@This() = @ptrCast(@alignCast(ctx_raw));
            if (chunk.is_message_boundary_checkpoint) {
                _ = self.saw_boundary_checkpoint.fetchAdd(1, .acq_rel);
                self.checkpoint_end_pos.store(chunk.start_pos + @as(u32, @intCast(chunk.tokens.len)), .release);
            }
            return .{ .first_token = if (chunk.is_final_chunk) 10 else 0 };
        }

        fn decode(_: *anyopaque, view: *const batch_sched.BatchStepView, out: []u32) batch_sched.BackendError!void {
            for (0..view.batchSize()) |b| out[b] = 11;
        }
        fn release(_: *anyopaque, _: u16, _: u64) void {}

        fn handler(self: *@This()) BatchEngineHandler {
            return .{
                .ctx = self,
                .tokenizeFn = tokenize,
                .tokenizeWithBoundaryFn = tokenizeWithBoundary,
                .detokenizeFn = detokenize,
                .backend = .{
                    .ctx = self,
                    .prefillSlotFn = prefill,
                    .stepDecodeBatchFn = decode,
                    .releaseSlotFn = release,
                },
            };
        }
    };

    var mock = BoundaryServerMock{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "c15-boundary",
        .max_conns = 4,
        .max_active_requests = 4,
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 512,
        .max_prompt_tokens = 1024,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.startBatched(mock.handler());
    defer srv.stop();

    var req_buf: [1024]u8 = undefined;
    var resp_buf: [4096]u8 = undefined;
    const body = "{\"messages\":[{\"role\":\"system\",\"content\":\"System rules\"},{\"role\":\"user\",\"content\":\"Hello C15\"}],\"stream\":false,\"max_tokens\":2}";
    const resp = try testHttpPostJson(srv.boundPort(), "/v1/chat/completions", body, &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));

    const expected_off: usize = "<|im_start|>system\nSystem rules<|im_end|>\n".len;
    try std.testing.expectEqual(expected_off, mock.saw_byte_offset.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), mock.saw_boundary_checkpoint.load(.acquire));
    try std.testing.expectEqual(@as(u32, @intCast(expected_off)), mock.checkpoint_end_pos.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), srv.stats().message_boundary_checkpoints);

    // Turning `message_boundary_cache = false` must suppress boundary splitting.
    var mock_off = BoundaryServerMock{};
    const srv_off = try Server.init(gpa, .{
        .port = 0,
        .model_id = "c15-boundary-off",
        .max_conns = 4,
        .max_active_requests = 4,
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 512,
        .max_prompt_tokens = 1024,
        .message_boundary_cache = false,
        .apply_qos = false,
    });
    defer srv_off.deinit(gpa);
    try srv_off.startBatched(mock_off.handler());
    defer srv_off.stop();

    const resp_off = try testHttpPostJson(srv_off.boundPort(), "/v1/chat/completions", body, &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, resp_off, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expectEqual(@as(u32, 0), mock_off.saw_boundary_checkpoint.load(.acquire));
    try std.testing.expectEqual(@as(u64, 0), srv_off.stats().message_boundary_checkpoints);

    // Invalid `decode_share` must fail `Server.init`.
    try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{ .port = 0, .decode_share = -0.25 }));
    try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{ .port = 0, .decode_share = 1.50 }));
}

pub fn testConnectUnix(path: []const u8) TestClientError!std.c.fd_t {
    if (path.len == 0 or path.len > MAX_UNIX_SOCKET_PATH_BYTES) return error.ConnectFailed;
    const fd = std.c.socket(std.c.AF.UNIX, std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = std.c.close(fd);
    var addr = std.c.sockaddr.un{
        .path = @splat(0),
    };
    @memcpy(addr.path[0..path.len], path);
    if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.un)) != 0) {
        return error.ConnectFailed;
    }
    return fd;
}

pub fn testUnixExchange(path: []const u8, raw_request: []const u8, resp_buf: []u8) TestClientError![]const u8 {
    const fd = try testConnectUnix(path);
    defer _ = std.c.close(fd);
    try testSendAll(fd, raw_request);
    return testRecvOneHttpResponse(fd, resp_buf);
}

test "C18 end-to-end tool calling SSE & non-streaming across /v1/chat/completions, /v1/responses, and /v1/messages + multi-turn history" {
    const ToolMock = struct {
        saw_grammar: std.atomic.Value(u32) = .init(0),
        saw_lora_match: std.atomic.Value(u32) = .init(0),
        saw_tool_history: std.atomic.Value(u32) = .init(0),
        saw_cache_pin: std.atomic.Value(u32) = .init(0),

        fn generate(ctx_ptr: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (job.grammar_program != null) {
                _ = self.saw_grammar.fetchAdd(1, .acq_rel);
            }
            if (job.lora_adapter) |ad| {
                if (std.mem.eql(u8, job.model_base, "qwen3-8b") and std.mem.eql(u8, ad, "coder")) {
                    _ = self.saw_lora_match.fetchAdd(1, .acq_rel);
                }
            }
            if (std.mem.indexOf(u8, job.prompt, "<tool_response>") != null) {
                _ = self.saw_tool_history.fetchAdd(1, .acq_rel);
            }
            if (job.cache_control_pin) {
                _ = self.saw_cache_pin.fetchAdd(1, .acq_rel);
            }

            _ = stream.setPromptTokensWithCached(20, 12);
            // Fragment `<think>` and `<tool_call>` arbitrarily across tiny byte chunks!
            const chunks = [_][]const u8{
                "<thi",      "nk>Plan ",     "weather</th",   "ink>",
                "<tool_",    "call>\n{\"na", "me\":\"get_",   "weather\",\"arg",
                "uments\":", "{\"city\":",   "\"Kyoto\"}}\n", "</tool_call>",
            };
            for (chunks) |ch| {
                if (!stream.emitTokenBytes(ch)) return;
            }
            stream.finish(.stop, 20);
        }
    };

    var mock = ToolMock{};
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-8b",
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &mock, .generateFn = ToolMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [4096]u8 = undefined;
    var resp_buf: [24 * 1024]u8 = undefined;

    // 1. OpenAI `/v1/chat/completions` streaming tool calls + W19 `"qwen3-8b:coder"` + `stream_options.include_usage` + `role:"tool"` history!
    {
        const body =
            \\{"model":"qwen3-8b:coder","tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false},"strict":true}}],"tool_choice":{"type":"function","function":{"name":"get_weather"}},"parallel_tool_calls":false,"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":null,"tool_calls":[{"id":"c0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Osaka\"}"}}]},{"role":"tool","tool_call_id":"c0","content":"22C"},{"role":"user","content":"Now Kyoto"}]}
        ;
        const resp = try testHttpPostJson(port, "/v1/chat/completions", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"tool_calls\":[{\"index\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"name\":\"get_weather\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"finish_reason\":\"tool_calls\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"choices\":[],\"usage\":{") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"cached_tokens\":12") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"reasoning_tokens\":") != null);
    }

    // 2. OpenAI `/v1/responses` full SSE lifecycle (`response.created` .. `response.function_call_arguments.delta` .. `response.completed`) + `function_call_output`!
    {
        const body =
            \\{"model":"qwen3-8b","tools":[{"type":"function","name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],"tool_choice":"required","reasoning":{"effort":"high"},"input":[{"role":"user","content":"Hi"},{"type":"function_call_output","call_id":"c1","output":"Sunny"}],"stream":true}
        ;
        const resp = try testHttpPostJson(port, "/v1/responses", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.created\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.in_progress\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.output_item.added\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.function_call_arguments.delta\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.function_call_arguments.done\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.output_item.done\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.completed\n") != null);
    }

    // 3. Anthropic `/v1/messages` streaming `signature_delta`, `tool_use`, `input_json_delta`, `stop_reason: "tool_use"`, `cache_control`, `cache_read_input_tokens`, and `tool_result` + `is_error`!
    {
        const body =
            \\{"system":[{"type":"text","text":"Be helpful","cache_control":{"type":"ephemeral"}}],"tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],"tool_choice":{"type":"any"},"thinking":{"type":"enabled","budget_tokens":1024},"max_tokens":64,"stream":true,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":"timeout"}]}]}
        ;
        var raw_req_w = FixedWriter.init(&req_buf);
        try raw_req_w.print(
            "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        );
        const resp = try testHttpExchange(port, raw_req_w.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"cache_read_input_tokens\":12") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"type\":\"signature_delta\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"type\":\"tool_use\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"type\":\"input_json_delta\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"stop_reason\":\"tool_use\"") != null);
    }

    try std.testing.expectEqual(@as(u32, 3), mock.saw_grammar.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), mock.saw_lora_match.load(.acquire));
    try std.testing.expectEqual(@as(u32, 3), mock.saw_tool_history.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), mock.saw_cache_pin.load(.acquire));
}

test "C18 stateful /v1/responses chaining, GET, DELETE, POST /cancel, and bounded evict_first LRU" {
    const StatefulMock = struct {
        saw_chained_prompt: std.atomic.Value(u32) = .init(0),
        hold_open: std.atomic.Value(bool) = .init(false),
        entered_hold: std.atomic.Value(bool) = .init(false),

        fn generate(ctx_ptr: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (std.mem.indexOf(u8, job.prompt, "Turn1Reply") != null) {
                _ = self.saw_chained_prompt.fetchAdd(1, .acq_rel);
            }
            _ = stream.setPromptTokens(8);
            if (self.hold_open.load(.acquire)) {
                self.entered_hold.store(true, .release);
                while (!stream.isCancelled()) {
                    sleepNs(1_000_000);
                }
                return;
            }
            if (std.mem.indexOf(u8, job.prompt, "Turn1") != null and std.mem.indexOf(u8, job.prompt, "Turn2") == null) {
                _ = stream.emitTokenBytes("Turn1Reply");
            } else {
                _ = stream.emitTokenBytes("NextReply");
            }
            stream.finish(.stop, 8);
        }
    };

    var mock = StatefulMock{};
    // Fixed table of 2 slots to verify bounded `evict_first` LRU without heap growth!
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-stateful",
        .max_conns = 8,
        .max_active_requests = 4,
        .stateful_response_slots = 2,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &mock, .generateFn = StatefulMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    // 1. Create `resp_1`
    const r1 = try testHttpPostJson(port, "/v1/responses", "{\"input\":\"Turn1\",\"stream\":false}", &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, r1, "\"id\":\"resp_1\"") != null);

    // 2. GET `/v1/responses/resp_1`
    {
        const g1 = try testHttpExchange(port, "GET /v1/responses/resp_1 HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, g1, "HTTP/1.1 200 OK\r\n"));
        const body = extractHttpBody(g1) orelse return error.TestUnexpectedResult;
        try expectValidJson(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"output_text\":\"Turn1Reply\"") != null);
    }

    // 3. Chain `resp_2` referencing `previous_response_id: "resp_1"` -> verify prior transcript injected!
    {
        const r2 = try testHttpPostJson(port, "/v1/responses", "{\"input\":\"Turn2\",\"previous_response_id\":\"resp_1\",\"stream\":false}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r2, "\"previous_response_id\":\"resp_1\"") != null);
        try std.testing.expectEqual(@as(u32, 1), mock.saw_chained_prompt.load(.acquire));
    }

    // 4. Create `resp_3` -> evicts oldest LRU (`resp_1`), keeping `resp_2` & `resp_3`!
    {
        const r3 = try testHttpPostJson(port, "/v1/responses", "{\"input\":\"Turn3\",\"stream\":false}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r3, "HTTP/1.1 200 OK\r\n"));
        const g1_gone = try testHttpExchange(port, "GET /v1/responses/resp_1 HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, g1_gone, "HTTP/1.1 404 Not Found\r\n"));
        const g2_alive = try testHttpExchange(port, "GET /v1/responses/resp_2 HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, g2_alive, "HTTP/1.1 200 OK\r\n"));
    }

    // 5. DELETE `/v1/responses/resp_2` -> returns `deleted: true`, subsequent GET returns 404.
    {
        const d2 = try testHttpExchange(port, "DELETE /v1/responses/resp_2 HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, d2, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, d2, "\"deleted\":true") != null);
        const g2_gone = try testHttpExchange(port, "GET /v1/responses/resp_2 HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, g2_gone, "HTTP/1.1 404 Not Found\r\n"));
    }

    // 6. Live `POST /v1/responses/resp_4/cancel` cancels an in-flight streaming response!
    mock.hold_open.store(true, .release);
    const holder_fd = try testConnectLoopback(port);
    defer _ = std.c.close(holder_fd);
    const slow_body = "{\"input\":\"SlowTurn\",\"stream\":true}";
    var sw = FixedWriter.init(&req_buf);
    try sw.print(
        "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ slow_body.len, slow_body },
    );
    try testSendAll(holder_fd, sw.written());
    var waited: usize = 0;
    while (!mock.entered_hold.load(.acquire) and waited < 200) : (waited += 1) {
        sleepNs(2_000_000);
    }
    try std.testing.expect(mock.entered_hold.load(.acquire));

    const c4 = try testHttpExchange(port, "POST /v1/responses/resp_4/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, c4, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, c4, "\"status\":\"cancelled\"") != null);
}

test "C18 /v1/messages/count_tokens (native W5 Tokenizer), C21 /v1/embeddings & /v1/rerank, StopHoldback SSE, --api-key auth, and AF_UNIX --unix-socket" {
    // 1. Minimal valid Hugging Face tokenizer JSON (`W5`) for native zero-Python count_tokens!
    const mini_tok_json =
        \\{"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"a":2,"b":3,"c":4,"d":5,"e":6,"f":7,"g":8,"h":9,"i":10,"j":11,"k":12,"l":13,"m":14,"n":15,"o":16,"p":17,"q":18,"r":19,"s":20,"t":21,"u":22,"v":23,"w":24,"x":25,"y":26,"z":27," ":28,"\n":29,"Ġ":30,"Ċ":31,"he":32,"ll":33,"lo":34,"hell":35,"hello":36},"merges":["h e","l l","l o","he ll","hell o"]},"added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true}]}
    ;
    var tok = try tokenizer_mod.Tokenizer.fromHuggingFaceJson(std.testing.allocator, mini_tok_json);
    defer tok.deinit(std.testing.allocator);

    const Handlers = struct {
        fn generate(_: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(4);
            // Emit text containing stop sequence `STOP_HERE` split across chunks + trailing text that must NEVER leak!
            const parts = [_][]const u8{ "alpha ", "beta ", "STO", "P_HE", "RE_LEAK_FORBIDDEN" };
            for (parts) |p| {
                if (!stream.emitTokenBytes(p)) return;
            }
            _ = job;
            stream.finish(.stop, 4);
        }

        fn embed(_: *anyopaque, req: *const EmbedRequest, out_vectors: []f32) anyerror!EmbedResult {
            const dim: usize = if (req.dimensions) |d| @intCast(d) else 4;
            for (0..req.input_count) |i| {
                for (0..dim) |j| {
                    out_vectors[i * dim + j] = @as(f32, @floatFromInt(i + 1)) * 0.25 + @as(f32, @floatFromInt(j)) * 0.1;
                }
            }
            return .{ .dim = dim, .prompt_tokens = @intCast(req.input_count * 3) };
        }

        fn rerank(_: *anyopaque, req: *const RerankRequest, out_items: []RerankItem) anyerror!RerankResult {
            // Rank documents in reverse index order for deterministic check
            for (0..req.document_count) |i| {
                const doc_idx: u32 = @intCast(req.document_count - 1 - i);
                out_items[i] = .{
                    .index = doc_idx,
                    .relevance_score = 1.0 - @as(f32, @floatFromInt(i)) * 0.25,
                };
            }
            return .{ .count = req.document_count, .prompt_tokens = 11 };
        }
    };

    var uds_path_buf: [128]u8 = undefined;
    var uw = FixedWriter.init(&uds_path_buf);
    try uw.print("/tmp/aminfer_m75_test_{d}.sock", .{std.c.getpid()});
    const uds_path = uw.written();

    var dummy: u8 = 0;
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-full",
        .api_key = "sk-aminfer-secret-42",
        .unix_socket_path = uds_path,
        .tokenizer = &tok,
        .embedding_handler = .{ .ctx = &dummy, .embedFn = Handlers.embed },
        .rerank_handler = .{ .ctx = &dummy, .rerankFn = Handlers.rerank },
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy, .generateFn = Handlers.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    // 1. `/health` works unauthenticated, while `/v1/models` rejects missing/wrong key with 401!
    {
        const h = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, h, "HTTP/1.1 200 OK\r\n"));

        const unauth = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, unauth, "HTTP/1.1 401 Unauthorized\r\n"));

        const wrong = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-wrong\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, wrong, "HTTP/1.1 401 Unauthorized\r\n"));

        const ok_bearer = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-aminfer-secret-42\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, ok_bearer, "HTTP/1.1 200 OK\r\n"));

        const ok_xkey = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-aminfer-secret-42\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, ok_xkey, "HTTP/1.1 200 OK\r\n"));
    }

    // 2. Live `AF_UNIX` (`--unix-socket`) IPC request on the same kqueue loop!
    {
        const u_resp = try testUnixExchange(uds_path, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-aminfer-secret-42\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, u_resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, u_resp, "\"id\":\"qwen3-full\"") != null);
    }

    // 3. `POST /v1/messages/count_tokens` backed directly by native Zig `Tokenizer` (`W5`)!
    {
        const cbody = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
        var rw = FixedWriter.init(&req_buf);
        try rw.print(
            "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-aminfer-secret-42\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ cbody.len, cbody },
        );
        const resp = try testHttpExchange(port, rw.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"input_tokens\":") != null);
        // Must count > 0 tokens natively!
        try std.testing.expect(std.mem.indexOf(u8, body, "\"input_tokens\":0") == null);
    }

    // 4. Streaming `stop` sequence holdback (`STOP_HERE`) never leaks matched sequence or trailing bytes!
    {
        const sbody = "{\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"stop\":[\"STOP_HERE\"],\"stream\":true}";
        var rw = FixedWriter.init(&req_buf);
        try rw.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-aminfer-secret-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ sbody.len, sbody },
        );
        const resp = try testHttpExchange(port, rw.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        var joined_buf: [256]u8 = undefined;
        const joined = extractOpenAiSseContent(sse, &joined_buf);
        try std.testing.expectEqualStrings("alpha beta ", joined);
        try std.testing.expect(std.mem.indexOf(u8, sse, "STOP_HERE") == null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "LEAK_FORBIDDEN") == null);
    }

    // 5. `POST /v1/embeddings` (`float` & `base64`, `dimensions`, W19 model tag) + `POST /v1/rerank` (`top_n`, `return_documents`)!
    {
        const ebody = "{\"model\":\"qwen3-embed:lora1\",\"input\":[\"doc a\",\"doc b\"],\"dimensions\":2,\"encoding_format\":\"float\"}";
        var rw = FixedWriter.init(&req_buf);
        try rw.print(
            "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-aminfer-secret-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ ebody.len, ebody },
        );
        const eresp = try testHttpExchange(port, rw.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, eresp, "HTTP/1.1 200 OK\r\n"));
        const ej = extractHttpBody(eresp) orelse return error.TestUnexpectedResult;
        try expectValidJson(ej);
        try std.testing.expect(std.mem.indexOf(u8, ej, "\"object\":\"embedding\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, ej, "\"model\":\"qwen3-embed:lora1\"") != null);

        // Base64 encoding format check
        const ebody_b64 = "{\"input\":\"vec\",\"dimensions\":2,\"encoding_format\":\"base64\"}";
        var rw2 = FixedWriter.init(&req_buf);
        try rw2.print(
            "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-aminfer-secret-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ ebody_b64.len, ebody_b64 },
        );
        const eresp_b64 = try testUnixExchange(uds_path, rw2.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, eresp_b64, "HTTP/1.1 200 OK\r\n"));
        const ej_b64 = extractHttpBody(eresp_b64) orelse return error.TestUnexpectedResult;
        try expectValidJson(ej_b64);
        try std.testing.expect(std.mem.indexOf(u8, ej_b64, "\"embedding\":\"") != null);

        // Rerank check
        const rbody = "{\"model\":\"qwen3-rerank\",\"query\":\"apple silicon\",\"documents\":[\"d0\",\"d1\",\"d2\"],\"top_n\":2,\"return_documents\":true}";
        var rw3 = FixedWriter.init(&req_buf);
        try rw3.print(
            "POST /v1/rerank HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-aminfer-secret-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ rbody.len, rbody },
        );
        const rresp = try testHttpExchange(port, rw3.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, rresp, "HTTP/1.1 200 OK\r\n"));
        const rj = extractHttpBody(rresp) orelse return error.TestUnexpectedResult;
        try expectValidJson(rj);
        try std.testing.expect(std.mem.indexOf(u8, rj, "\"index\":2,\"relevance_score\":1.000000,\"document\":{\"text\":\"d2\"}") != null);
        try std.testing.expect(std.mem.indexOf(u8, rj, "\"index\":0") == null); // trimmed by top_n=2!
    }
}

fn scalarFindJsonStringSpecialRef(bytes: []const u8) usize {
    for (bytes, 0..) |b, i| {
        if (b == '"' or b == '\\' or b < 0x20) return i;
    }
    return bytes.len;
}

fn scalarFindQuoteOrBackslashRef(bytes: []const u8) usize {
    for (bytes, 0..) |b, i| {
        if (b == '"' or b == '\\') return i;
    }
    return bytes.len;
}

fn scalarSkipJsonWhitespaceRef(bytes: []const u8) usize {
    for (bytes, 0..) |b, i| {
        if (b != ' ' and b != '\t' and b != '\r' and b != '\n') return i;
    }
    return bytes.len;
}

fn scalarWriteJsonEscapedRef(writer: *FixedWriter, bytes: []const u8) error{BufferTooSmall}!void {
    const hex = "0123456789abcdef";
    for (bytes) |b| {
        switch (b) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            0x08 => try writer.writeAll("\\b"),
            0x0c => try writer.writeAll("\\f"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => {
                const esc = [6]u8{ '\\', 'u', '0', '0', hex[b >> 4], hex[b & 0x0f] };
                try writer.writeAll(&esc);
            },
            else => try writer.writeByte(b),
        }
    }
}

test "C23 ARM64 NEON JSON/HTTP scanners match scalar bit-for-bit across 0..129 offsets, escapes, UTF-8, and huge tool-call payloads" {
    // 1. Exhaustive 0..129 length & match-offset sweep (covers <16 B tail, 16..63 B single-vec, 64..129 B 4x unrolled).
    var buf: [160]u8 = undefined;
    for (0..130) |len| {
        // Fill with mix of printable ASCII and high-bit UTF-8 bytes (0x80..0xFE) to ensure unsigned `< 0x20` compare.
        for (0..len) |i| {
            buf[i] = switch (i % 5) {
                0 => 'a',
                1 => 0xE4, // UTF-8 CJK lead byte (>= 0x80, must NOT trigger < 0x20!)
                2 => 0xB8, // UTF-8 continuation
                3 => 0xAD,
                else => 'Z',
            };
        }
        // Test unaligned sub-slice starts too.
        const base = buf[0..len];
        try std.testing.expectEqual(scalarFindJsonStringSpecialRef(base), neonFindJsonStringSpecial(base));
        try std.testing.expectEqual(scalarFindQuoteOrBackslashRef(base), neonFindQuoteOrBackslash(base));
        try std.testing.expectEqual(len, neonFindByte(base, '"'));

        // Place each special byte category at every position `0..len` (sampled densely around SIMD boundaries).
        if (len > 0) {
            const specials = [_]u8{ '"', '\\', 0x00, 0x08, 0x09, 0x0A, 0x0D, 0x1F };
            for (0..len) |pos| {
                // Sweep all positions for len <= 72, and boundary-rich positions for len > 72.
                if (len > 72 and pos >= 18 and pos + 18 < len and (pos < 60 or pos > 70)) continue;
                const saved = buf[pos];
                for (specials) |sp| {
                    buf[pos] = sp;
                    const s = buf[0..len];
                    try std.testing.expectEqual(scalarFindJsonStringSpecialRef(s), neonFindJsonStringSpecial(s));
                    try std.testing.expectEqual(scalarFindQuoteOrBackslashRef(s), neonFindQuoteOrBackslash(s));
                    try std.testing.expectEqual(
                        std.mem.indexOfScalar(u8, s, sp) orelse len,
                        neonFindByte(s, sp),
                    );
                }
                buf[pos] = saved;
            }
        }
    }

    // 2. Whitespace scanner parity across 0..129 lengths and all 4 RFC 8259 whitespace bytes + non-ws bytes (0x00, 0x0B, 0x0C, 0x80, 'x').
    const ws_chars = [_]u8{ ' ', '\t', '\r', '\n' };
    const non_ws_chars = [_]u8{ 'x', '{', '"', 0x00, 0x0B, 0x0C, 0xA0, 0xFF };
    for (0..130) |len| {
        for (0..len) |i| buf[i] = ws_chars[i % ws_chars.len];
        try std.testing.expectEqual(scalarSkipJsonWhitespaceRef(buf[0..len]), neonSkipJsonWhitespace(buf[0..len]));
        for (0..len) |pos| {
            if (len > 72 and pos >= 18 and pos + 18 < len and (pos < 60 or pos > 70)) continue;
            const saved = buf[pos];
            for (non_ws_chars) |nw| {
                buf[pos] = nw;
                try std.testing.expectEqual(scalarSkipJsonWhitespaceRef(buf[0..len]), neonSkipJsonWhitespace(buf[0..len]));
            }
            buf[pos] = saved;
        }
    }

    // 3. HTTP CRLF & CRLFCRLF scanner parity across false `\r` triggers and 0..129 offsets.
    for (0..130) |len| {
        @memset(buf[0..len], 'H');
        if (len >= 5) buf[len / 3] = '\r'; // stray CR without LF
        try std.testing.expectEqual(std.mem.indexOf(u8, buf[0..len], "\r\n"), neonFindCrlf(buf[0..len]));
        try std.testing.expectEqual(std.mem.indexOf(u8, buf[0..len], "\r\n\r\n"), neonFindCrlfCrlf(buf[0..len]));
        if (len >= 4) {
            const p = len - 4;
            @memcpy(buf[p .. p + 4], "\r\n\r\n");
            try std.testing.expectEqual(std.mem.indexOf(u8, buf[0..len], "\r\n"), neonFindCrlf(buf[0..len]));
            try std.testing.expectEqual(std.mem.indexOf(u8, buf[0..len], "\r\n\r\n"), neonFindCrlfCrlf(buf[0..len]));
        }
    }

    // 4. Escaped quotes, UTF-8 CJK + emoji, control bytes, and round-trip parity (`writeJsonEscaped` -> `JsonReader.readStringInto` / `skipString`).
    const rich_payload =
        "Prefix 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef " ++
        "escaped \"quote\" and \\backslash\\ and \\\"nested\\\" " ++
        "中文日本語한국어 🚀🔥🧠 " ++
        "ctrl:\x00\x07\x08\x09\x0a\x0c\x0d\x1f " ++
        "suffix_tail_longer_than_64_bytes_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

    var neon_esc_buf: [2048]u8 = undefined;
    var scalar_esc_buf: [2048]u8 = undefined;
    var wn = FixedWriter.init(&neon_esc_buf);
    var ws = FixedWriter.init(&scalar_esc_buf);
    try wn.writeByte('"');
    try wn.writeJsonEscaped(rich_payload);
    try wn.writeByte('"');
    try ws.writeByte('"');
    try scalarWriteJsonEscapedRef(&ws, rich_payload);
    try ws.writeByte('"');
    try std.testing.expectEqualStrings(ws.written(), wn.written());

    var unesc_buf: [2048]u8 = undefined;
    var uw = FixedWriter.init(&unesc_buf);
    var jr = JsonReader{ .src = wn.written() };
    try jr.readStringInto(&uw);
    try std.testing.expectEqualStrings(rich_payload, uw.written());
    try std.testing.expectEqual(wn.written().len, jr.pos);

    var jr_skip = JsonReader{ .src = wn.written() };
    try jr_skip.skipString();
    try std.testing.expectEqual(wn.written().len, jr_skip.pos);

    // Raw unescaped control byte inside JSON string must still be rejected at > 64 B offset.
    var bad_json_str: [128]u8 = @splat('a');
    bad_json_str[0] = '"';
    bad_json_str[95] = 0x1F;
    bad_json_str[127] = '"';
    var bad_out: [128]u8 = undefined;
    var bad_w = FixedWriter.init(&bad_out);
    var bad_r = JsonReader{ .src = &bad_json_str };
    try std.testing.expectError(error.InvalidJson, bad_r.readStringInto(&bad_w));
    var bad_r2 = JsonReader{ .src = &bad_json_str };
    try std.testing.expectError(error.InvalidJson, bad_r2.skipString());

    // 5. Huge (> 16 KiB) indented tool-call JSON payload parsed end-to-end with zero heap allocation.
    const gpa = std.testing.allocator;
    const huge_json = try gpa.alloc(u8, 32 * 1024);
    defer gpa.free(huge_json);
    var hw = FixedWriter.init(huge_json);
    for (0..20) |_| try hw.writeAll("    \t\r\n"); // > 128 B leading whitespace
    try hw.writeAll("{\"model\":\"qwen3.8\",\"messages\":[{\"role\":\"user\",\"content\":\"");
    for (0..180) |_| {
        try hw.writeJsonEscaped("def compute(x: \"str\") -> str:\n\treturn \"结果🚀:\\\"ok\\\"\" # 0123456789abcdef\n");
    }
    try hw.writeAll("\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"run_sql\",\"description\":\"");
    for (0..80) |_| {
        try hw.writeAll("Execute analytical query over unified memory pool with zero copies; ");
    }
    try hw.writeAll("\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}}}}}],\"stream\":false}");
    try std.testing.expect(hw.written().len > 16 * 1024);

    // `findJsonFieldValueStart` must locate fields accurately even after huge escaped strings.
    const stream_pos = findJsonFieldValueStart(hw.written(), "stream") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.startsWith(u8, hw.written()[stream_pos..], "false"));

    const prompt_buf = try gpa.alloc(u8, 64 * 1024);
    defer gpa.free(prompt_buf);
    var model_buf: [MAX_MODEL_ID_BYTES]u8 = undefined;
    const parsed = try parseInferenceRequest(.chat_completions, hw.written(), "default", prompt_buf, &model_buf);
    try std.testing.expectEqualStrings("qwen3.8", model_buf[0..parsed.model_len]);
    try std.testing.expectEqual(@as(u8, 1), parsed.tool_count);
    try std.testing.expectEqualStrings("run_sql", parsed.toolsSlice()[0].nameSlice());
    try std.testing.expect(parsed.prompt_len > 10 * 1024);
}

test "W24 (a)+(b) reasoning_effort, chat_template_kwargs, contradiction 400 rejection, and Inkling 2 / Hy4 tool calling" {
    var prompt_buf: [8192]u8 = undefined;
    var model_buf: [MAX_MODEL_ID_BYTES]u8 = undefined;
    const ink_tpl = chat_template.ChatTemplate.preset(.inkling2);
    const hy4_tpl = chat_template.ChatTemplate.preset(.hy4);

    // 1. `/v1/chat/completions` top-level `reasoning_effort` + float + `chat_template_kwargs` on Inkling 2 & Hy4.
    {
        const body =
            \\{"messages":[{"role":"user","content":"Solve"}],"reasoning_effort":"xhigh"}
        ;
        const req = try parseInferenceRequestWithTemplate(.chat_completions, body, "ink", &ink_tpl, null, null, null, &prompt_buf, &model_buf);
        try std.testing.expect(req.enable_thinking);
        try std.testing.expectEqualStrings(
            "<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|><|message_user|><|content_text|>Solve<|end_message|>",
            prompt_buf[0..req.prompt_len],
        );
    }
    {
        const body =
            \\{"messages":[{"role":"user","content":"Solve"}],"chat_template_kwargs":{"reasoning_effort":0.5,"preserved_thinking":true,"enable_thinking":true}}
        ;
        const req = try parseInferenceRequestWithTemplate(.chat_completions, body, "ink", &ink_tpl, null, null, null, &prompt_buf, &model_buf);
        try std.testing.expect(req.enable_thinking);
        try std.testing.expectEqual(@as(?bool, true), req.preserved_thinking);
        try std.testing.expect(std.mem.indexOf(u8, prompt_buf[0..req.prompt_len], "Thinking effort level: 0.5") != null);
    }
    {
        const body =
            \\{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"}
        ;
        const req = try parseInferenceRequestWithTemplate(.chat_completions, body, "hy4", &hy4_tpl, null, null, null, &prompt_buf, &model_buf);
        try std.testing.expect(req.enable_thinking);
        try std.testing.expect(req.starts_in_think);
        try std.testing.expect(std.mem.indexOf(u8, prompt_buf[0..req.prompt_len], "<｜reasoning_mode:opensource｜>reasoning_effort:high") != null);
        try std.testing.expect(std.mem.endsWith(u8, prompt_buf[0..req.prompt_len], "<think:opensource>"));
    }
    {
        const body =
            \\{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"reasoning_effort":"no_think","enable_thinking":false}}
        ;
        const req = try parseInferenceRequestWithTemplate(.chat_completions, body, "hy4", &hy4_tpl, null, null, null, &prompt_buf, &model_buf);
        try std.testing.expect(!req.enable_thinking);
        try std.testing.expect(!req.starts_in_think);
        try std.testing.expect(std.mem.indexOf(u8, prompt_buf[0..req.prompt_len], "reasoning_effort:no_think") != null);
    }

    // 2. Contradictory thinking parameters MUST fail with `error.InvalidFieldValue`.
    const contradictions = [_][]const u8{
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"enable_thinking\":false,\"reasoning_effort\":\"high\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"enable_thinking\":true,\"reasoning_effort\":\"none\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"reasoning_effort\":\"low\",\"chat_template_kwargs\":{\"reasoning_effort\":\"high\"}}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"enable_thinking\":true,\"chat_template_kwargs\":{\"enable_thinking\":false}}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"thinking\":{\"type\":\"disabled\"},\"reasoning_effort\":\"medium\"}",
    };
    for (contradictions) |bad_body| {
        try std.testing.expectError(
            error.InvalidFieldValue,
            parseInferenceRequest(.chat_completions, bad_body, "m", &prompt_buf, &model_buf),
        );
    }

    // 3. HTTP loopback test: contradiction returns 400 + Inkling 2 & Hy4 tool calling SSE works end-to-end.
    const InklingMock = struct {
        fn generate(_: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(8);
            if (std.mem.indexOf(u8, job.prompt, "Thinking effort level: 0.7") == null) {
                stream.fail("missing inkling effort");
                return;
            }
            const chunks = [_][]const u8{
                "<|message_model|><|content_thin",
                "king|>plan<|end_mes",
                "sage|><|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|end_message|><|content_model_end_sampling|>",
            };
            for (chunks) |c| {
                if (!stream.emitTokenBytes(c)) return;
            }
            stream.finish(.stop, 8);
        }
    };
    var dummy: u8 = 0;
    const srv_ink = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "inkling-2",
        .chat_template = ink_tpl,
        .apply_qos = false,
    });
    defer srv_ink.deinit(std.testing.allocator);
    try srv_ink.start(.{ .ctx = &dummy, .generateFn = InklingMock.generate });
    defer srv_ink.stop();

    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16 * 1024]u8 = undefined;

    const bad_resp = try testHttpPostJson(
        srv_ink.boundPort(),
        "/v1/chat/completions",
        contradictions[0],
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, bad_resp, "HTTP/1.1 400 Bad Request\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, bad_resp, "invalid_request_error") != null);

    const ink_resp = try testHttpPostJson(
        srv_ink.boundPort(),
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"}}}],\"reasoning_effort\":\"medium\",\"stream\":false}",
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, ink_resp, "HTTP/1.1 200 OK\r\n"));
    const ink_json = extractHttpBody(ink_resp) orelse return error.TestUnexpectedResult;
    try expectValidJson(ink_json);
    try std.testing.expect(std.mem.indexOf(u8, ink_json, "\"reasoning_content\":\"plan\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ink_json, "\"content\":null") != null);
    try std.testing.expect(std.mem.indexOf(u8, ink_json, "<|message_model|>") == null);
    try std.testing.expect(std.mem.indexOf(u8, ink_json, "\"name\":\"get_weather\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ink_json, "Tokyo") != null);
    try std.testing.expect(std.mem.indexOf(u8, ink_json, "\"finish_reason\":\"tool_calls\"") != null);

    // 4. Hy4 loopback with starts_in_think == true + XML tool call!
    const Hy4Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(6);
            const chunks = [_][]const u8{
                "hy_plan</think:open",
                "source><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Kyoto</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
            };
            for (chunks) |c| {
                if (!stream.emitTokenBytes(c)) return;
            }
            stream.finish(.stop, 6);
        }
    };
    const srv_hy4 = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "hy4-flash",
        .chat_template = hy4_tpl,
        .apply_qos = false,
    });
    defer srv_hy4.deinit(std.testing.allocator);
    try srv_hy4.start(.{ .ctx = &dummy, .generateFn = Hy4Mock.generate });
    defer srv_hy4.stop();

    const hy_resp = try testHttpPostJson(
        srv_hy4.boundPort(),
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Kyoto?\"}],\"reasoning_effort\":\"low\",\"stream\":false}",
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, hy_resp, "HTTP/1.1 200 OK\r\n"));
    const hy_json = extractHttpBody(hy_resp) orelse return error.TestUnexpectedResult;
    try expectValidJson(hy_json);
    try std.testing.expect(std.mem.indexOf(u8, hy_json, "\"reasoning_content\":\"hy_plan\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hy_json, "\"name\":\"get_weather\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hy_json, "Kyoto") != null);
    try std.testing.expect(std.mem.indexOf(u8, hy_json, "\"finish_reason\":\"tool_calls\"") != null);
}

test "C18 (c)+(e) active thinking_budget_tokens enforcement and post-ThinkSplitter reasoning_tokens counting" {
    const BudgetMock = struct {
        mode: enum { ignore_budget, check_budget, split_edge } = .ignore_budget,
        saw_worker_cutoff: std.atomic.Value(bool) = .init(false),

        fn generate(ctx: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = stream.setPromptTokens(5);
            switch (self.mode) {
                .ignore_budget => {
                    // Worker ignores budget and emits 5 reasoning tokens + close + answer.
                    const toks = [_][]const u8{ "<think>", "t1", "t2", "t3", "t4", "t5", "</think>", "Done" };
                    for (toks) |t| {
                        if (!stream.emitTokenBytes(t)) return;
                    }
                },
                .check_budget => {
                    const toks = [_][]const u8{ "<think>", "r1", "r2", "r3", "r4" };
                    for (toks) |t| {
                        if (!stream.emitTokenBytes(t)) return;
                        if (stream.thinkingBudgetExceeded()) {
                            self.saw_worker_cutoff.store(true, .release);
                            _ = stream.emitTokenBytes("</think>");
                            break;
                        }
                    }
                    _ = stream.emitTokenBytes("Answer");
                },
                .split_edge => {
                    // Test (e): opening `<think>a` batch must count, closing `</think>body` must NOT overcount!
                    const toks = [_][]const u8{ "<think>a", "b", "</think>body" };
                    for (toks) |t| {
                        if (!stream.emitTokenBytes(t)) return;
                    }
                },
            }
            stream.finish(.stop, 5);
        }
    };

    var mock = BudgetMock{ .mode = .ignore_budget };
    const srv = try Server.init(std.testing.allocator, .{ .port = 0, .model_id = "qwen3", .apply_qos = false });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &mock, .generateFn = BudgetMock.generate });
    defer srv.stop();

    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16 * 1024]u8 = undefined;

    // 1. Server-enforced budget cutoff (`budget_tokens: 3`): drops `t4`, `t5`, keeps `Done`, `reasoning_tokens == 3`!
    const r1 = try testHttpPostJson(
        srv.boundPort(),
        "/v1/messages",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":3},\"max_tokens\":64,\"stream\":false}",
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));
    const j1 = extractHttpBody(r1) orelse return error.TestUnexpectedResult;
    try expectValidJson(j1);
    try std.testing.expect(std.mem.indexOf(u8, j1, "\"thinking\":\"t1t2t3\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j1, "t4") == null);
    try std.testing.expect(std.mem.indexOf(u8, j1, "\"text\":\"Done\"") != null);

    // 2. Worker-cooperative budget cutoff via `stream.thinkingBudgetExceeded()`.
    mock.mode = .check_budget;
    const r2 = try testHttpPostJson(
        srv.boundPort(),
        "/v1/messages",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":3},\"max_tokens\":64,\"stream\":true}",
        &req_buf,
        &resp_buf,
    );
    const sse2 = extractHttpBody(r2) orelse return error.TestUnexpectedResult;
    _ = try expectValidSseJsonFrames(sse2);
    try std.testing.expect(mock.saw_worker_cutoff.load(.acquire));
    try std.testing.expect(std.mem.indexOf(u8, sse2, "r4") == null);
    try std.testing.expect(std.mem.indexOf(u8, sse2, "\"text\":\"Answer\"") != null);

    // 3. (e) Opening `<think>a` + closing `</think>body` -> exact `completion_tokens=3`, `reasoning_tokens=2`!
    mock.mode = .split_edge;
    const r3 = try testHttpPostJson(
        srv.boundPort(),
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}",
        &req_buf,
        &resp_buf,
    );
    const j3 = extractHttpBody(r3) orelse return error.TestUnexpectedResult;
    try expectValidJson(j3);
    try std.testing.expect(std.mem.indexOf(u8, j3, "\"completion_tokens\":3") != null);
    try std.testing.expect(std.mem.indexOf(u8, j3, "\"reasoning_tokens\":2") != null);
    try std.testing.expect(std.mem.indexOf(u8, j3, "\"reasoning_content\":\"ab\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j3, "\"content\":\"body\"") != null);
}

test "Server owns HealthPowerState per instance and tears it down cleanly on deinit" {
    const Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            stream.finish(.stop, 0);
        }
    };
    var dummy_ctx: u8 = 0;

    // Two concurrent server instances hitting GET /health verify independent
    // per-instance HealthPowerState (no shared global state), followed by
    // direct Server.deinit teardown of a live monitor and idempotent deinit.
    const srv_a = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "health-power-a",
        .max_conns = 4,
        .max_active_requests = 2,
        .apply_qos = false,
    });
    var srv_a_alive = true;
    errdefer if (srv_a_alive) srv_a.deinit(std.testing.allocator);
    const srv_b = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "health-power-b",
        .max_conns = 4,
        .max_active_requests = 2,
        .apply_qos = false,
    });
    var srv_b_alive = true;
    errdefer if (srv_b_alive) srv_b.deinit(std.testing.allocator);

    try std.testing.expectEqual(.unknown, srv_a.health_power.state);
    try std.testing.expectEqual(.unknown, srv_b.health_power.state);
    try std.testing.expect(srv_a.health_power.monitor == null);
    try std.testing.expect(srv_b.health_power.monitor == null);

    try srv_a.start(.{ .ctx = &dummy_ctx, .generateFn = Mock.generate });
    try srv_b.start(.{ .ctx = &dummy_ctx, .generateFn = Mock.generate });

    var resp_buf_a: [8192]u8 = undefined;
    const resp_a = try testHttpExchange(srv_a.boundPort(), "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf_a);
    try std.testing.expect(std.mem.startsWith(u8, resp_a, "HTTP/1.1 200 OK\r\n"));
    try expectValidJson(extractHttpBody(resp_a) orelse return error.TestUnexpectedResult);

    var resp_buf_b: [8192]u8 = undefined;
    const resp_b = try testHttpExchange(srv_b.boundPort(), "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf_b);
    try std.testing.expect(std.mem.startsWith(u8, resp_b, "HTTP/1.1 200 OK\r\n"));
    try expectValidJson(extractHttpBody(resp_b) orelse return error.TestUnexpectedResult);

    // Tear down srv_a directly via Server.deinit (which must stop & release health_power),
    // then verify srv_b continues serving /health cleanly on its own independent monitor.
    srv_a_alive = false;
    srv_a.deinit(std.testing.allocator);

    var resp_buf_b2: [8192]u8 = undefined;
    const resp_b2 = try testHttpExchange(srv_b.boundPort(), "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf_b2);
    try std.testing.expect(std.mem.startsWith(u8, resp_b2, "HTTP/1.1 200 OK\r\n"));
    try expectValidJson(extractHttpBody(resp_b2) orelse return error.TestUnexpectedResult);

    srv_b.stop();
    try std.testing.expect(srv_b.health_power.state != .unknown);
    srv_b.health_power.deinit();
    try std.testing.expectEqual(.unknown, srv_b.health_power.state);
    try std.testing.expect(srv_b.health_power.monitor == null);
    try std.testing.expectEqual(@as(usize, 0), srv_b.health_power.json_len);
    // Second deinit inside Server.deinit must be idempotent.
    srv_b_alive = false;
    srv_b.deinit(std.testing.allocator);
}

test "C35 FailureKind on TokenEvent/TokenStream, max_gen == 0 empty-completion SSE, and post-prefill vs pre-prefill failure" {
    const gpa = std.testing.allocator;

    // 1. TokenEvent default failure_kind & ConnectionSlot.sse_headers_sent reset paths.
    {
        const default_ev = types.TokenEvent{};
        try std.testing.expectEqual(types.FailureKind.server_error, default_ev.failure_kind);

        const srv_unit = try Server.init(gpa, .{
            .port = 0,
            .max_conns = 2,
            .max_active_requests = 1,
            .apply_qos = false,
        });
        defer srv_unit.deinit(gpa);

        const slot = &srv_unit.slots[0];
        try std.testing.expect(!slot.sse_headers_sent);
        slot.sse_headers_sent = true;
        slot.preamble_sent = true;
        slot.endpoint = .messages;
        slot.resetForNextKeepAliveRequest(0, 123);
        try std.testing.expect(!slot.sse_headers_sent);
        try std.testing.expect(!slot.preamble_sent);
        try std.testing.expectEqual(types.Endpoint.chat_completions, slot.endpoint);

        // Direct TokenStream.fail vs failWithKind push semantics.
        var ts = TokenStream{
            .server = srv_unit,
            .slot = slot,
            .generation = 7,
        };
        ts.fail("legacy error");
        const ev1 = slot.token_ring.tryPop() orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(types.TokenEventKind.failed, ev1.kind);
        try std.testing.expectEqual(types.FailureKind.server_error, ev1.failure_kind);
        try std.testing.expectEqualStrings("legacy error", ev1.textSlice());

        var ts2 = TokenStream{
            .server = srv_unit,
            .slot = slot,
            .generation = 8,
            .defer_terminal = true,
        };
        ts2.failWithKind(.context_length_exceeded, "prompt exceeds max_seq_len");
        try std.testing.expect(ts2.finished);
        const ev2 = ts2.deferred_terminal orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(types.TokenEventKind.failed, ev2.kind);
        try std.testing.expectEqual(types.FailureKind.context_length_exceeded, ev2.failure_kind);
        try std.testing.expectEqualStrings("prompt exceeds max_seq_len", ev2.textSlice());
    }

    // 2. Live loopback server for max_gen == 0 streams, post-prefill SSE error, and invalid_request pre-prefill 400.
    const Mode = enum(u8) {
        max_gen_zero_with_prefill = 0,
        max_gen_zero_no_prefill = 1,
        fail_after_prefill = 2,
        fail_invalid_request_pre_prefill = 3,
    };

    const MockEngine = struct {
        mode: std.atomic.Value(u8) = .init(@backingInt(Mode.max_gen_zero_with_prefill)),

        fn generate(ctx: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const mode: Mode = @fromBackingInt(@intCast(self.mode.load(.acquire)));
            switch (mode) {
                .max_gen_zero_with_prefill => {
                    _ = stream.setPromptTokensWithCached(100, 85);
                    stream.finish(.length, 100);
                },
                .max_gen_zero_no_prefill => {
                    stream.finish(.length, 42);
                },
                .fail_after_prefill => {
                    _ = stream.setPromptTokens(20);
                    _ = stream.emitTokenBytes("partial ");
                    // Ensure network thread has flushed HTTP 200 SSE headers before `.failed`.
                    sleepNs(10 * std.time.ns_per_ms);
                    stream.failWithKind(.server_error, "decode aborted mid-stream");
                },
                .fail_invalid_request_pre_prefill => {
                    stream.failWithKind(.invalid_request, "unsupported runtime constraint");
                },
            }
        }
    };

    var mock = MockEngine{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "qwen4-c35-core",
        .max_conns = 8,
        .max_active_requests = 4,
        .stateful_response_slots = 4,
        .cors_allow_origin = "*",
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &mock, .generateFn = MockEngine.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    const routes = [_]struct {
        path: []const u8,
        stream_body: []const u8,
        nonstream_body: []const u8,
        is_anthropic: bool,
    }{
        .{
            .path = "/v1/messages",
            .stream_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"stream\":true,\"seed\":11}",
            .nonstream_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"stream\":false}",
            .is_anthropic = true,
        },
        .{
            .path = "/v1/chat/completions",
            .stream_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"stream\":true,\"seed\":11}",
            .nonstream_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"stream\":false}",
            .is_anthropic = false,
        },
        .{
            .path = "/v1/responses",
            .stream_body = "{\"input\":\"hi\",\"max_output_tokens\":1,\"stream\":true,\"seed\":11}",
            .nonstream_body = "{\"input\":\"hi\",\"max_output_tokens\":1,\"stream\":false}",
            .is_anthropic = false,
        },
        .{
            .path = "/v1/completions",
            .stream_body = "{\"prompt\":\"hi\",\"max_tokens\":1,\"stream\":true,\"seed\":11}",
            .nonstream_body = "{\"prompt\":\"hi\",\"max_tokens\":1,\"stream\":false}",
            .is_anthropic = false,
        },
    };

    // 2a. max_gen == 0 with `.prefill_done` across all 4 streaming routes.
    mock.mode.store(@backingInt(Mode.max_gen_zero_with_prefill), .release);
    for (routes) |rt| {
        const resp = try testHttpPostJson(port, rt.path, rt.stream_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("text/event-stream", extractHeaderValue(resp, "Content-Type") orelse "");
        try std.testing.expectEqualStrings("11", extractHeaderValue(resp, "X-Aminfer-Seed-Used") orelse "");
        try std.testing.expectEqualStrings("*", extractHeaderValue(resp, "Access-Control-Allow-Origin") orelse "");
        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        if (std.mem.eql(u8, rt.path, "/v1/messages")) {
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: message_start\n") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: message_delta\n") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: message_stop\n") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "\"cache_read_input_tokens\":85") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "\"stop_reason\":\"max_tokens\"") != null);
        } else if (std.mem.eql(u8, rt.path, "/v1/responses")) {
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.created\n") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.in_progress\n") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.completed\n") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "\"cached_tokens\":85") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "\"reason\":\"max_output_tokens\"") != null);
        } else {
            try std.testing.expect(std.mem.indexOf(u8, sse, "\"finish_reason\":\"length\"") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "\"cached_tokens\":85") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "data: [DONE]\n") != null);
        }
    }

    // 2b. max_gen == 0 WITHOUT `.prefill_done` (only `.finished`) still emits headers + preamble + finish cleanly.
    mock.mode.store(@backingInt(Mode.max_gen_zero_no_prefill), .release);
    for (routes) |rt| {
        const resp = try testHttpPostJson(port, rt.path, rt.stream_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("text/event-stream", extractHeaderValue(resp, "Content-Type") orelse "");
        const sse = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        if (std.mem.eql(u8, rt.path, "/v1/messages")) {
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: message_start\n") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "\"input_tokens\":42") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: message_stop\n") != null);
        } else if (std.mem.eql(u8, rt.path, "/v1/responses")) {
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.created\n") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.completed\n") != null);
        } else {
            try std.testing.expect(std.mem.indexOf(u8, sse, "\"prompt_tokens\":42") != null);
            try std.testing.expect(std.mem.indexOf(u8, sse, "data: [DONE]\n") != null);
        }
    }

    // 2c. stream: true failing AFTER `.prefill_done` (`sse_headers_sent == true`) emits HTTP 200 + SSE `event: error`.
    mock.mode.store(@backingInt(Mode.fail_after_prefill), .release);
    {
        const r_ant = try testHttpPostJson(port, "/v1/messages", routes[0].stream_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_ant, "HTTP/1.1 200 OK\r\n"));
        const sse_ant = extractHttpBody(r_ant) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse_ant);
        try std.testing.expect(std.mem.indexOf(u8, sse_ant, "event: message_start\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse_ant, "event: error\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse_ant, "\"type\":\"error\",\"error\":{\"type\":\"server_error\",\"message\":\"decode aborted mid-stream\"}") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse_ant, "data: [DONE]") == null);

        const r_oai = try testHttpPostJson(port, "/v1/chat/completions", routes[1].stream_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_oai, "HTTP/1.1 200 OK\r\n"));
        const sse_oai = extractHttpBody(r_oai) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse_oai);
        try std.testing.expect(std.mem.indexOf(u8, sse_oai, "event: error\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse_oai, "\"type\":\"server_error\",\"code\":\"inference_error\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse_oai, "data: [DONE]\n") != null);

        const r_resp = try testHttpPostJson(port, "/v1/responses", routes[2].stream_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_resp, "HTTP/1.1 200 OK\r\n"));
        const sse_resp = extractHttpBody(r_resp) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse_resp);
        try std.testing.expect(std.mem.indexOf(u8, sse_resp, "event: response.created\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse_resp, "event: error\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse_resp, "\"type\":\"server_error\"") != null);

        // Stateful `/v1/responses` record created during post-prefill failure is marked `.failed` (not `.in_progress`).
        var id_buf: [64]u8 = undefined;
        const failed_id = framing.findJsonStringField(sse_resp, "id", &id_buf) orelse return error.TestUnexpectedResult;
        var get_req_buf: [256]u8 = undefined;
        var gw = FixedWriter.init(&get_req_buf);
        try gw.print("GET /v1/responses/{s} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", .{failed_id});
        const get_resp = try testHttpExchange(port, gw.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, get_resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, get_resp, "\"status\":\"failed\"") != null);
    }

    // 2d. `.invalid_request` before `.prefill_done` returns HTTP 400 JSON on both stream: true and stream: false.
    mock.mode.store(@backingInt(Mode.fail_invalid_request_pre_prefill), .release);
    for ([_][]const u8{ routes[0].stream_body, routes[0].nonstream_body }) |body| {
        const r = try testHttpPostJson(port, "/v1/messages", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r, "HTTP/1.1 200 OK") == null);
        const json = extractHttpBody(r) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"unsupported runtime constraint\"}") != null);
    }
    for ([_][]const u8{ routes[1].stream_body, routes[1].nonstream_body }) |body| {
        const r = try testHttpPostJson(port, "/v1/chat/completions", body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 400 Bad Request\r\n"));
        const json = extractHttpBody(r) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"type\":\"invalid_request_error\",\"code\":\"invalid_request\"") != null);
    }

    const wait_deadline = monotonicNowNs() + 1 * std.time.ns_per_s;
    while (monotonicNowNs() < wait_deadline) {
        if (srv.stats().active_requests == 0 and srv.stats().active_conns == 0) break;
        sleepNs(500_000);
    }
    try std.testing.expectEqual(@as(usize, 0), srv.stats().active_requests);
    try std.testing.expectEqual(@as(usize, 0), srv.stats().active_conns);
}
