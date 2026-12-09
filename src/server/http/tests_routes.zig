//! Protocol parity, stateful `/v1/responses`, TLS 1.3/1.2, CORS/Host/chunked security,
//! and `M9.8` `LoopCD` regression tests.

const std = @import("std");
const batch_sched = @import("../../runtime/batch_scheduler.zig");
const tokenizer_mod = @import("../../model/tokenizer.zig");
const chat_template = @import("../../model/chat_template.zig");
const amf = @import("../../format/amf.zig");
const lora_mod = @import("../../model/lora.zig");
const tls_mod = @import("../../bridge/tls.zig");
const types = @import("types.zig");
const framing = @import("framing_json.zig");
const request_parser = @import("request_parser.zig");
const codecs_sse = @import("codecs_sse.zig");
const kqueue_server = @import("kqueue_server.zig");
const tests_core = @import("tests_core.zig");

const MallocStatistics = tests_core.MallocStatistics;
const malloc_zone_statistics = tests_core.malloc_zone_statistics;
const TestClientError = tests_core.TestClientError;
const testConnectLoopback = tests_core.testConnectLoopback;
const testSendAll = tests_core.testSendAll;
const testRecvAll = tests_core.testRecvAll;
const testRecvOneHttpResponse = tests_core.testRecvOneHttpResponse;
const testHttpExchange = tests_core.testHttpExchange;
const testHttpPostJson = tests_core.testHttpPostJson;
const testHttpPostJsonWithHeaders = tests_core.testHttpPostJsonWithHeaders;
const extractHeaderValue = tests_core.extractHeaderValue;
const extractHttpBody = tests_core.extractHttpBody;
const expectValidJson = tests_core.expectValidJson;
const expectValidSseJsonFrames = tests_core.expectValidSseJsonFrames;
const testConnectUnix = tests_core.testConnectUnix;
const testUnixExchange = tests_core.testUnixExchange;
const APPLE_PAGE_SIZE = types.APPLE_PAGE_SIZE;
const ConnectionSlot = types.ConnectionSlot;
const EmbedRequest = types.EmbedRequest;
const EmbedResult = types.EmbedResult;
const Endpoint = types.Endpoint;
const FimTokens = types.FimTokens;
const InferenceJob = types.InferenceJob;
const LoopCdRequestParams = types.LoopCdRequestParams;
const LoraAdapterMeta = types.LoraAdapterMeta;
const MAX_MEDIA_ITEMS_PER_REQUEST = types.MAX_MEDIA_ITEMS_PER_REQUEST;
const MAX_MODEL_ID_BYTES = types.MAX_MODEL_ID_BYTES;
const MAX_RESPONSE_ID_BYTES = types.MAX_RESPONSE_ID_BYTES;
const MediaKind = types.MediaKind;
const ModelDetailMeta = types.ModelDetailMeta;
const RerankItem = types.RerankItem;
const RerankRequest = types.RerankRequest;
const RerankResult = types.RerankResult;
const ResponseRecordStatus = types.ResponseRecordStatus;
const STATIC_100_CONTINUE = types.STATIC_100_CONTINUE;
const STATIC_503_RESPONSE = types.STATIC_503_RESPONSE;
const ServerConfig = types.ServerConfig;
const TokenStream = types.TokenStream;
const FixedWriter = framing.FixedWriter;
const JsonReader = framing.JsonReader;
const computeThinkingSignature = framing.computeThinkingSignature;
const decodeChunkedInPlace = framing.decodeChunkedInPlace;
const findJsonStringField = framing.findJsonStringField;
const findTopLevelJsonStringField = framing.findTopLevelJsonStringField;
const formatRfc3339Utc = framing.formatRfc3339Utc;
const monotonicNowNs = framing.monotonicNowNs;
const parseHttpHeaders = framing.parseHttpHeaders;
const parseStrictDecimalUsize = framing.parseStrictDecimalUsize;
const parseStrictHexUsize = framing.parseStrictHexUsize;
const percentDecodeUrlPath = framing.percentDecodeUrlPath;
const sleepNs = framing.sleepNs;
const verifyThinkingSignature = framing.verifyThinkingSignature;
const parseInferenceRequest = request_parser.parseInferenceRequest;
const parseInferenceRequestFullWithDefaults = request_parser.parseInferenceRequestFullWithDefaults;
const computeTimings = codecs_sse.computeTimings;
const rollbackStatefulResponseSlot = codecs_sse.rollbackStatefulResponseSlot;
const Server = kqueue_server.Server;

test "C18 (d)+(f)+(g) reasoning_text, summary modes, full response.completed output, and HMAC-SHA256 thinking signature" {
    const RichMock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(10);
            const reason =
                "First sentence establishes the problem framing carefully. " ++
                "Middle step explores intermediate algebraic transformations in considerable detail so total length exceeds concise threshold. " ++
                "Final sentence concludes the exact numerical result cleanly.";
            _ = stream.emitTokenBytes("<think>");
            _ = stream.emitTokenBytes(reason);
            _ = stream.emitTokenBytes("</think>Result=42");
            stream.finish(.stop, 10);
        }
    };
    var dummy: u8 = 0;
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-sig",
        .api_key = "test-secret-key",
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy, .generateFn = RichMock.generate });
    defer srv.stop();

    var req_buf: [4096]u8 = undefined;
    var resp_buf: [24 * 1024]u8 = undefined;
    const AuthHelper = struct {
        fn post(port: u16, path: []const u8, body: []const u8, rbuf: []u8, obuf: []u8) ![]const u8 {
            var w = FixedWriter.init(rbuf);
            try w.print(
                "POST {s} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-secret-key\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ path, body.len, body },
            );
            return testHttpExchange(port, w.written(), obuf);
        }
    };

    // 1. (d)+(f): `/v1/responses` with `summary: "concise"` streaming -> reasoning_text + head..tail summary + full response.completed!
    {
        const r = try AuthHelper.post(
            srv.boundPort(),
            "/v1/responses",
            "{\"input\":\"hi\",\"reasoning\":{\"effort\":\"high\",\"summary\":\"concise\"},\"stream\":true}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 200 OK\r\n"));
        const sse = extractHttpBody(r) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.reasoning_text.delta\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.reasoning_text.done\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "First sentence establishes the problem framing carefully. ... Final sentence concludes the exact numerical result cleanly.") != null);
        // `response.completed.response` includes `created_at`, `previous_response_id`, and `output` array!
        const comp_pos = std.mem.indexOf(u8, sse, "event: response.completed\n") orelse return error.TestUnexpectedResult;
        const comp_tail = sse[comp_pos..];
        try std.testing.expect(std.mem.indexOf(u8, comp_tail, "\"created_at\":") != null);
        try std.testing.expect(std.mem.indexOf(u8, comp_tail, "\"previous_response_id\":null") != null);
        try std.testing.expect(std.mem.indexOf(u8, comp_tail, "\"output\":[") != null);
        try std.testing.expect(std.mem.indexOf(u8, comp_tail, "\"type\":\"reasoning_text\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, comp_tail, "\"output_text\":\"Result=42\"") != null);
    }

    // 2. (d) `/v1/responses` with `summary: "none"` -> `content: [reasoning_text]`, `summary: []`.
    {
        const r = try AuthHelper.post(
            srv.boundPort(),
            "/v1/responses",
            "{\"input\":\"hi\",\"reasoning\":{\"effort\":\"high\",\"summary\":\"none\"},\"stream\":false}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 200 OK\r\n"));
        const json = extractHttpBody(r) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"type\":\"reasoning_text\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"summary\":[]") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"type\":\"summary_text\"") == null);
    }

    // 3. (g) Anthropic `/v1/messages`: extract HMAC-SHA256 signature from response, verify turn-2 echo passes & tampered signature returns 400!
    {
        const r_stream = try AuthHelper.post(
            srv.boundPort(),
            "/v1/messages",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":32,\"stream\":true}",
            &req_buf,
            &resp_buf,
        );
        const sse = extractHttpBody(r_stream) orelse return error.TestUnexpectedResult;
        _ = try expectValidSseJsonFrames(sse);

        const r_non = try AuthHelper.post(
            srv.boundPort(),
            "/v1/messages",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":32,\"stream\":false}",
            &req_buf,
            &resp_buf,
        );
        const json = extractHttpBody(r_non) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);

        var sig_buf: [128]u8 = undefined;
        const sig = findJsonStringField(json, "signature", &sig_buf) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(usize, 64), sig.len);
        // Streaming signature_delta emitted the exact same HMAC-SHA256 digest!
        try std.testing.expect(std.mem.indexOf(u8, sse, sig) != null);

        const reason =
            "First sentence establishes the problem framing carefully. " ++
            "Middle step explores intermediate algebraic transformations in considerable detail so total length exceeds concise threshold. " ++
            "Final sentence concludes the exact numerical result cleanly.";

        // Valid multi-turn echo with genuine HMAC signature -> 200 OK!
        var valid_body: [2048]u8 = undefined;
        var vw = FixedWriter.init(&valid_body);
        try vw.print(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}},{{\"role\":\"assistant\",\"content\":[{{\"type\":\"thinking\",\"thinking\":\"{s}\",\"signature\":\"{s}\"}},{{\"type\":\"text\",\"text\":\"Result=42\"}}]}},{{\"role\":\"user\",\"content\":\"next\"}}],\"max_tokens\":32,\"stream\":false}}",
            .{ reason, sig },
        );
        var hdr_req: [3072]u8 = undefined;
        var hw = FixedWriter.init(&hdr_req);
        try hw.print(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-secret-key\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ vw.pos, vw.written() },
        );
        const ok_turn2 = try testHttpExchange(srv.boundPort(), hw.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, ok_turn2, "HTTP/1.1 200 OK\r\n"));

        // Tampered signature (flip last hex char) -> 400 Bad Request!
        var bad_sig: [64]u8 = undefined;
        @memcpy(&bad_sig, sig[0..64]);
        bad_sig[63] = if (bad_sig[63] == '0') '1' else '0';
        var bad_body: [2048]u8 = undefined;
        var bw2 = FixedWriter.init(&bad_body);
        try bw2.print(
            "{{\"messages\":[{{\"role\":\"assistant\",\"content\":[{{\"type\":\"thinking\",\"thinking\":\"{s}\",\"signature\":\"{s}\"}}]}},{{\"role\":\"user\",\"content\":\"next\"}}],\"max_tokens\":32}}",
            .{ reason, bad_sig[0..] },
        );
        var bad_hdr: [3072]u8 = undefined;
        var bhw = FixedWriter.init(&bad_hdr);
        try bhw.print(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-secret-key\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ bw2.pos, bw2.written() },
        );
        const bad_turn2 = try testHttpExchange(srv.boundPort(), bhw.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, bad_turn2, "HTTP/1.1 400 Bad Request\r\n"));
    }
}

test "C18 (h)+(i)+(j) truncation incomplete status + refuse corrupt chain, non-evictable in_progress slots 503, and tryPush rollback" {
    // 1. (h) `max_response_bytes` cap sets `status: "incomplete"`, `incomplete_details`, and refuses corrupt chaining.
    {
        const LongMock = struct {
            fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
                _ = stream.setPromptTokens(4);
                _ = stream.emitTokenBytes("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
                stream.finish(.stop, 4);
            }
        };
        var dummy: u8 = 0;
        const srv = try Server.init(std.testing.allocator, .{
            .port = 0,
            .model_id = "qwen3-trunc",
            .max_response_bytes = 24,
            .apply_qos = false,
        });
        defer srv.deinit(std.testing.allocator);
        try srv.start(.{ .ctx = &dummy, .generateFn = LongMock.generate });
        defer srv.stop();

        var req_buf: [1024]u8 = undefined;
        var resp_buf: [8192]u8 = undefined;
        const r = try testHttpPostJson(
            srv.boundPort(),
            "/v1/responses",
            "{\"input\":\"long\",\"stream\":false}",
            &req_buf,
            &resp_buf,
        );
        const json = extractHttpBody(r) orelse return error.TestUnexpectedResult;
        try expectValidJson(json);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"status\":\"incomplete\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"reason\":\"max_response_bytes\"") != null);

        var id_buf: [64]u8 = undefined;
        const rid = findJsonStringField(json, "id", &id_buf) orelse return error.TestUnexpectedResult;
        var chain_body: [256]u8 = undefined;
        var cw = FixedWriter.init(&chain_body);
        try cw.print("{{\"input\":\"follow up\",\"previous_response_id\":\"{s}\",\"stream\":false}}", .{rid});
        const r_chain = try testHttpPostJson(srv.boundPort(), "/v1/responses", cw.written(), &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_chain, "HTTP/1.1 409 Conflict\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_chain, "incomplete_previous_response") != null);
    }

    // 2. (i)+(j): Active `.in_progress` stateful slots never evicted (`503 server_overloaded`) + `tryPush` rollback!
    {
        const GateMock = struct {
            entered: std.atomic.Value(u32) = .init(0),
            release: std.atomic.Value(bool) = .init(false),
            fn generate(ctx: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                _ = self.entered.fetchAdd(1, .acq_rel);
                _ = stream.setPromptTokens(2);
                while (!self.release.load(.acquire) and !stream.isCancelled()) {
                    sleepNs(500_000);
                }
                _ = stream.emitTokenBytes("ok");
                stream.finish(.stop, 2);
            }
        };
        var mock = GateMock{};
        // (i) 2 stateful slots, 6 conns, 4 active requests -> 2 active `/v1/responses` streams saturate store!
        const srv = try Server.init(std.testing.allocator, .{
            .port = 0,
            .model_id = "qwen3-slot",
            .max_conns = 6,
            .max_active_requests = 4,
            .stateful_response_slots = 2,
            .job_ring_cap = 8,
            .apply_qos = false,
        });
        defer srv.deinit(std.testing.allocator);
        try srv.start(.{ .ctx = &mock, .generateFn = GateMock.generate });
        defer srv.stop();

        const port = srv.boundPort();
        const stream_body = "{\"input\":\"hold\",\"stream\":true}";
        var sreq: [512]u8 = undefined;
        var sw = FixedWriter.init(&sreq);
        try sw.print("POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ stream_body.len, stream_body });

        const fd1 = try testConnectLoopback(port);
        defer _ = std.c.close(fd1);
        try testSendAll(fd1, sw.written());
        const fd2 = try testConnectLoopback(port);
        defer _ = std.c.close(fd2);
        try testSendAll(fd2, sw.written());

        // Wait until first request is held in worker AND second has at least been admitted (store holds 2 `.in_progress`).
        while (mock.entered.load(.acquire) < 1 or srv.stats().active_requests < 2) {
            sleepNs(500_000);
        }

        // 3rd `/v1/responses` MUST get `503 Service Unavailable` (`server_overloaded`), NOT evict `.in_progress` slots!
        var req_buf: [512]u8 = undefined;
        var resp_buf: [4096]u8 = undefined;
        const r3 = try testHttpPostJson(port, "/v1/responses", "{\"input\":\"overflow\",\"stream\":false}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r3, "HTTP/1.1 503 Service Unavailable\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r3, "server_overloaded") != null);

        // Both active slots remain intact!
        try std.testing.expectEqual(ResponseRecordStatus.in_progress, srv.response_store[0].status);
        try std.testing.expectEqual(ResponseRecordStatus.in_progress, srv.response_store[1].status);

        mock.release.store(true, .release);
        var tmp1: [4096]u8 = undefined;
        var tmp2: [4096]u8 = undefined;
        _ = try testRecvAll(fd1, &tmp1);
        _ = try testRecvAll(fd2, &tmp2);
    }

    // (j) Separate check: `max_active_requests = 2, job_ring_cap = 2` -> worker holds 1st, 2nd queued, 3rd returns 503 with zero leaked slot; plus direct `rollbackStatefulResponseSlot` verification!
    {
        const HoldMock = struct {
            entered: std.atomic.Value(bool) = .init(false),
            release: std.atomic.Value(bool) = .init(false),
            fn generate(ctx: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.entered.store(true, .release);
                _ = stream.setPromptTokens(1);
                while (!self.release.load(.acquire) and !stream.isCancelled()) {
                    sleepNs(500_000);
                }
                _ = stream.emitTokenBytes("done");
                stream.finish(.stop, 1);
            }
        };
        var hmock = HoldMock{};
        const srv = try Server.init(std.testing.allocator, .{
            .port = 0,
            .model_id = "qwen3-rollback",
            .max_conns = 6,
            .max_active_requests = 2,
            .stateful_response_slots = 4,
            .job_ring_cap = 2,
            .apply_qos = false,
        });
        defer srv.deinit(std.testing.allocator);
        try srv.start(.{ .ctx = &hmock, .generateFn = HoldMock.generate });
        defer srv.stop();

        const port = srv.boundPort();
        const b1 = "{\"input\":\"first\",\"stream\":false}";
        var rb1: [512]u8 = undefined;
        var w1 = FixedWriter.init(&rb1);
        try w1.print("POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ b1.len, b1 });
        const c1 = try testConnectLoopback(port);
        defer _ = std.c.close(c1);
        try testSendAll(c1, w1.written());
        while (!hmock.entered.load(.acquire)) sleepNs(500_000);

        // 2nd request queued while worker is held -> active_requests == 2.
        const c2 = try testConnectLoopback(port);
        defer _ = std.c.close(c2);
        try testSendAll(c2, w1.written());
        while (srv.stats().active_requests < 2) sleepNs(500_000);

        // 3rd request MUST hit 503 AND leave only 2 response_store slots occupied!
        var req_buf: [512]u8 = undefined;
        var resp_buf: [4096]u8 = undefined;
        const r3 = try testHttpPostJson(port, "/v1/responses", b1, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r3, "HTTP/1.1 503 Service Unavailable\r\n"));

        var occupied_in_progress: usize = 0;
        for (srv.response_store) |*rec| {
            if (rec.occupied) occupied_in_progress += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), occupied_in_progress);

        hmock.release.store(true, .release);
        var o1: [4096]u8 = undefined;
        var o2: [4096]u8 = undefined;
        _ = try testRecvAll(c1, &o1);
        _ = try testRecvAll(c2, &o2);

        // Direct `rollbackStatefulResponseSlot` check matching `job_ring.tryPush` failure cleanup.
        const rs_idx: usize = 3;
        srv.response_store[rs_idx].occupied = true;
        srv.response_store[rs_idx].active_conn_slot = 0;
        srv.response_store[rs_idx].id_len = 5;
        srv.response_store[rs_idx].chatml_len = 5;
        srv.slots[0].stateful_resp_slot_idx = rs_idx;
        codecs_sse.rollbackStatefulResponseSlot(srv, &srv.slots[0]);
        try std.testing.expect(!srv.response_store[rs_idx].occupied);
        try std.testing.expectEqual(@as(?u16, null), srv.response_store[rs_idx].active_conn_slot);
        try std.testing.expectEqual(@as(u8, 0), srv.response_store[rs_idx].id_len);
        try std.testing.expectEqual(@as(usize, 0), srv.response_store[rs_idx].chatml_len);
        try std.testing.expectEqual(@as(?u16, null), srv.slots[0].stateful_resp_slot_idx);
    }
}

test "C18 (k)+(l) http_read_timeout_ms 408 across headers/Content-Length/chunked, HTTP/1.1 keep-alive reuse, and separated timings" {
    const TimingMock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            sleepNs(3_000_000); // 3 ms simulated prefill
            _ = stream.setPromptTokens(6);
            sleepNs(2_000_000); // 2 ms to first generated token
            _ = stream.emitTokenBytes("tok");
            sleepNs(2_000_000); // 2 ms decode
            stream.finish(.stop, 6);
        }
    };
    var dummy: u8 = 0;
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .model_id = "qwen3-ka",
        .http_read_timeout_ms = 60,
        .keepalive_idle_timeout_ms = 120,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy, .generateFn = TimingMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var resp_buf: [8192]u8 = undefined;

    // 1. (k) Slow incomplete headers -> `408 Request Timeout`.
    {
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);
        try testSendAll(fd, "GET /health HTTP/1.1\r\nHost: localhost\r\n");
        const r = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 408 Request Timeout\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r, "request_timeout") != null);
    }

    // 2. (k) Incomplete `Content-Length` body -> `408 Request Timeout`.
    {
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);
        try testSendAll(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n\r\n{\"a\":");
        const r = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 408 Request Timeout\r\n"));
    }

    // 3. (k) Incomplete `Transfer-Encoding: chunked` body -> `408 Request Timeout`.
    {
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);
        try testSendAll(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n");
        const r = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 408 Request Timeout\r\n"));
    }

    // 4. (l) HTTP/1.1 `keep-alive` reuse across multiple sequential non-streaming requests + `Connection: close` + accurate timings!
    {
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);

        // Request 1 on socket (default HTTP/1.1 keep-alive)
        try testSendAll(fd, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        const r1 = try testRecvOneHttpResponse(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("keep-alive", extractHeaderValue(r1, "Connection") orelse "");

        // Request 2 on SAME socket: single-token inference verifying separated timings (`ttft_ms` >= 4ms, `tpot_ms` > 0ms)!
        const post_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}";
        var req2: [512]u8 = undefined;
        var w2 = FixedWriter.init(&req2);
        try w2.print("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ post_body.len, post_body });
        try testSendAll(fd, w2.written());
        const r2 = try testRecvOneHttpResponse(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("keep-alive", extractHeaderValue(r2, "Connection") orelse "");
        const j2 = extractHttpBody(r2) orelse return error.TestUnexpectedResult;
        try expectValidJson(j2);
        try std.testing.expect(std.mem.indexOf(u8, j2, "\"content\":\"tok\"") != null);
        // Single-token tpot_ms uses prefill_done_ns instead of 0.0!
        try std.testing.expect(std.mem.indexOf(u8, j2, "\"tpot_ms\":0.000") == null);

        // Request 3 + 4 pipelined in one send, with `Connection: close` on Request 4!
        try testSendAll(
            fd,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n" ++
                "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        // Read both pipelined responses back cleanly:
        const combined = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.indexOf(u8, combined, "\"object\":\"list\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, combined, "\"status\":\"ok\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, combined, "Connection: close\r\n") != null);
    }

    // 5. (l) Idle keep-alive socket reaped after `keepalive_idle_timeout_ms` without 408 or client-abort inflation.
    {
        const before_cancels = srv.stats().cancelled_count;
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);
        try testSendAll(fd, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        const r1 = try testRecvOneHttpResponse(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));

        // Wait past `keepalive_idle_timeout_ms` (120 ms): server closes TCP cleanly with EOF (`recv == 0`), NOT 408!
        const eof_tail = try testRecvAll(fd, &resp_buf);
        try std.testing.expectEqual(@as(usize, 0), eof_tail.len);
        try std.testing.expectEqual(before_cancels, srv.stats().cancelled_count);
    }
}

test "C18 M8.1 hardening: Inkling2 recipient-header tool call, model_id-bound HMAC, and zero-output TTFT" {
    const gpa = std.testing.allocator;

    // 1. Model-bound HMAC-SHA256 prevents cross-model signature replay sharing `--api-key`.
    var key: [32]u8 = @splat(0x42);
    var sig_a: [64]u8 = undefined;
    const s_a = computeThinkingSignature(&key, "model-a", "chain of thought", &sig_a);
    try std.testing.expect(verifyThinkingSignature(&key, "model-a", "chain of thought", s_a));
    try std.testing.expect(!verifyThinkingSignature(&key, "model-b", "chain of thought", s_a));
    try std.testing.expect(!verifyThinkingSignature(&key, "model-a", "tampered", s_a));

    // HTTP-level cross-model replay rejection (shared api_key, different model_id -> 400).
    const EchoMock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(4);
            _ = stream.emitTokenBytes("<think>secret thought</think>answer");
            stream.finish(.stop, 4);
        }
    };
    var dummy: u8 = 0;
    const srv_a = try Server.init(gpa, .{ .port = 0, .model_id = "model-a", .api_key = "shared-key", .apply_qos = false });
    defer srv_a.deinit(gpa);
    try srv_a.start(.{ .ctx = &dummy, .generateFn = EchoMock.generate });
    defer srv_a.stop();

    const srv_b = try Server.init(gpa, .{ .port = 0, .model_id = "model-b", .api_key = "shared-key", .apply_qos = false });
    defer srv_b.deinit(gpa);
    try srv_b.start(.{ .ctx = &dummy, .generateFn = EchoMock.generate });
    defer srv_b.stop();

    var req_buf: [4096]u8 = undefined;
    var resp_buf: [16 * 1024]u8 = undefined;

    // Turn 1 on model-a produces a valid model-a signature.
    const r_a = try testHttpPostJsonWithHeaders(
        srv_a.boundPort(),
        "/v1/messages",
        "x-api-key: shared-key\r\n",
        "{\"model\":\"model-a\",\"max_tokens\":32,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r_a, "HTTP/1.1 200 OK\r\n"));
    const body_a = extractHttpBody(r_a) orelse return error.TestUnexpectedResult;
    const sig_marker = "\"signature\":\"";
    const sig_pos = (std.mem.indexOf(u8, body_a, sig_marker) orelse return error.TestUnexpectedResult) + sig_marker.len;
    const sig_from_a = body_a[sig_pos .. sig_pos + 64];
    var saved_sig: [64]u8 = undefined;
    @memcpy(&saved_sig, sig_from_a);

    var replay_body_buf: [1024]u8 = undefined;
    const replay_a_json = try std.fmt.bufPrint(
        &replay_body_buf,
        "{{\"model\":\"model-a\",\"max_tokens\":16,\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}},{{\"role\":\"assistant\",\"content\":[{{\"type\":\"thinking\",\"thinking\":\"secret thought\",\"signature\":\"{s}\"}},{{\"type\":\"text\",\"text\":\"answer\"}}]}},{{\"role\":\"user\",\"content\":\"next\"}}]}}",
        .{saved_sig[0..]},
    );
    const ok_replay = try testHttpPostJsonWithHeaders(
        srv_a.boundPort(),
        "/v1/messages",
        "x-api-key: shared-key\r\n",
        replay_a_json,
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, ok_replay, "HTTP/1.1 200 OK\r\n"));

    const replay_b_json = try std.fmt.bufPrint(
        &replay_body_buf,
        "{{\"model\":\"model-b\",\"max_tokens\":16,\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}},{{\"role\":\"assistant\",\"content\":[{{\"type\":\"thinking\",\"thinking\":\"secret thought\",\"signature\":\"{s}\"}},{{\"type\":\"text\",\"text\":\"answer\"}}]}},{{\"role\":\"user\",\"content\":\"next\"}}]}}",
        .{saved_sig[0..]},
    );
    const bad_replay = try testHttpPostJsonWithHeaders(
        srv_b.boundPort(),
        "/v1/messages",
        "x-api-key: shared-key\r\n",
        replay_b_json,
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, bad_replay, "HTTP/1.1 400 Bad Request\r\n"));

    // 2. Inkling 2 `<|message_model|>{tool_name}<|content_invoke_tool_json|>{args}` leaves `content:null`!
    const InkHeaderMock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(6);
            const parts = [_][]const u8{
                "<|message_model|><|content_thinking|>check<|end_message|>",
                "<|message_model|>get_wea",
                "ther<|content_invoke_tool_json|>{\"city\":\"Osaka\"}<|end_message|><|content_model_end_sampling|>",
            };
            for (parts) |p| _ = stream.emitTokenBytes(p);
            stream.finish(.stop, 6);
        }
    };
    const srv_ink = try Server.init(gpa, .{
        .port = 0,
        .model_id = "inkling-2",
        .chat_template = chat_template.ChatTemplate.preset(.inkling2),
        .apply_qos = false,
    });
    defer srv_ink.deinit(gpa);
    try srv_ink.start(.{ .ctx = &dummy, .generateFn = InkHeaderMock.generate });
    defer srv_ink.stop();

    const r_ink = try testHttpPostJson(
        srv_ink.boundPort(),
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Osaka?\"}],\"stream\":false}",
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r_ink, "HTTP/1.1 200 OK\r\n"));
    const j_ink = extractHttpBody(r_ink) orelse return error.TestUnexpectedResult;
    try expectValidJson(j_ink);
    try std.testing.expect(std.mem.indexOf(u8, j_ink, "\"content\":null") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_ink, "\"reasoning_content\":\"check\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_ink, "\"name\":\"get_weather\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_ink, "Osaka") != null);

    // 3. `computeTimings` & live TTFT regression: immediate EOS, empty chunk, and stop-buffered zero visible output.
    const TimingMock = struct {
        fn generate(_: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(5);
            if (std.mem.indexOf(u8, job.prompt, "IMMEDIATE_EOS") != null) {
                // Sleep briefly so `end_ns - admit_ns > 5 ms`: TTFT must still be 0.000!
                var ts = std.c.timespec{ .sec = 0, .nsec = 10 * 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
                stream.finish(.stop, 5);
                return;
            }
            if (std.mem.indexOf(u8, job.prompt, "STOP_ZERO_VIS") != null) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 10 * 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
                _ = stream.emitTokenBytes("HALT");
                stream.finish(.stop, 5);
                return;
            }
            // Empty chunk followed by 25ms pause then visible token: TTFT must reflect visible token (>= 20ms)!
            _ = stream.emitBytes("", 1);
            var ts = std.c.timespec{ .sec = 0, .nsec = 25 * 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
            _ = stream.emitTokenBytes("hello");
            stream.finish(.stop, 5);
        }
    };
    const srv_t = try Server.init(gpa, .{ .port = 0, .model_id = "timing-test", .apply_qos = false });
    defer srv_t.deinit(gpa);
    try srv_t.start(.{ .ctx = &dummy, .generateFn = TimingMock.generate });
    defer srv_t.stop();

    // 3a. Immediate EOS (0 generated tokens): ttft_ms == 0.000, tpot_ms == 0.000
    const r_eos = try testHttpPostJson(
        srv_t.boundPort(),
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"IMMEDIATE_EOS\"}],\"stream\":false}",
        &req_buf,
        &resp_buf,
    );
    const j_eos = extractHttpBody(r_eos) orelse return error.TestUnexpectedResult;
    try expectValidJson(j_eos);
    try std.testing.expect(std.mem.indexOf(u8, j_eos, "\"ttft_ms\":0.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_eos, "\"tpot_ms\":0.000") != null);

    // 3b. Stop-sequence buffered zero visible output: ttft_ms == 0.000
    const r_stop = try testHttpPostJson(
        srv_t.boundPort(),
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"STOP_ZERO_VIS\"}],\"stop\":[\"HALT\"],\"stream\":false}",
        &req_buf,
        &resp_buf,
    );
    const j_stop = extractHttpBody(r_stop) orelse return error.TestUnexpectedResult;
    try expectValidJson(j_stop);
    try std.testing.expect(std.mem.indexOf(u8, j_stop, "\"ttft_ms\":0.000") != null);

    // 3c. Empty chunk before 25ms-delayed visible text: ttft_ms >= 20.0ms (NOT skewed by empty chunk!)
    const r_emp = try testHttpPostJson(
        srv_t.boundPort(),
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"EMPTY_THEN_TEXT\"}],\"stream\":false}",
        &req_buf,
        &resp_buf,
    );
    const j_emp = extractHttpBody(r_emp) orelse return error.TestUnexpectedResult;
    try expectValidJson(j_emp);
    const ttft_tag = "\"ttft_ms\":";
    const tpos = (std.mem.indexOf(u8, j_emp, ttft_tag) orelse return error.TestUnexpectedResult) + ttft_tag.len;
    const tend = std.mem.indexOfAnyPos(u8, j_emp, tpos, ",}") orelse return error.TestUnexpectedResult;
    const measured_ttft = try std.fmt.parseFloat(f64, j_emp[tpos..tend]);
    try std.testing.expect(measured_ttft >= 20.0);

    // 3d. Direct `computeTimings` unit check: `max_tokens == 0` / zero emitted bytes yields `ttft_ms == 0.0`.
    var zero_slot: ConnectionSlot = undefined;
    zero_slot.admit_ns = 1_000_000;
    zero_slot.prefill_done_ns = 12_000_000;
    zero_slot.first_emitted_ns = 0;
    zero_slot.first_generated_token_ns = 0;
    zero_slot.completion_tokens = 0;
    const zt = codecs_sse.computeTimings(&zero_slot, 25_000_000);
    try std.testing.expectEqual(@as(f64, 0.0), zt.ttft_ms);
    try std.testing.expectEqual(@as(f64, 0.0), zt.tpot_ms);
    try std.testing.expectEqual(@as(f64, 0.0), zt.tok_per_s);
}

test "C28 GET /v1/models (>4096 B) and GET /v1/models/{id} with LoRA adapters, percent-decoding, auth, and zero hot-path allocs" {
    const gpa = std.testing.allocator;
    const Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(2);
            _ = stream.emitTokenBytes("ok");
            stream.finish(.stop, 2);
        }

        fn embed(_: *anyopaque, _: *const EmbedRequest, _: []f32) anyerror!EmbedResult {
            return .{ .dim = 4, .prompt_tokens = 1 };
        }

        fn rerank(_: *anyopaque, _: *const RerankRequest, _: []RerankItem) anyerror!RerankResult {
            return .{ .count = 0, .prompt_tokens = 1 };
        }
    };
    var dummy: u8 = 0;

    // 1. Unit tests for `percentDecodeUrlPath` and `ModelDetailMeta.fromInspection` and `LoraAdapterMeta.populateFromRegistry`.
    {
        var out: [64]u8 = undefined;
        try std.testing.expectEqualStrings("unsloth/inkling-2-mini", try percentDecodeUrlPath("unsloth%2Finkling-2-mini", &out));
        try std.testing.expectEqualStrings("unsloth/inkling-2-mini:sql-r8", try percentDecodeUrlPath("unsloth%2finkling-2-mini%3asql-r8", &out));
        try std.testing.expectEqualStrings("a b+c+d", try percentDecodeUrlPath("a%20b%2Bc+d", &out));
        try std.testing.expectError(error.InvalidPercentEncoding, percentDecodeUrlPath("bad%ZZid", &out));
        try std.testing.expectError(error.InvalidPercentEncoding, percentDecodeUrlPath("bad%00id", &out));
        try std.testing.expectError(error.InvalidPercentEncoding, percentDecodeUrlPath("trunc%2", &out));
        try std.testing.expectError(error.InvalidPercentEncoding, percentDecodeUrlPath("trunc%", &out));
        var tiny: [4]u8 = undefined;
        try std.testing.expectError(error.BufferTooSmall, percentDecodeUrlPath("abcde", &tiny));
        try std.testing.expectError(error.InvalidPercentEncoding, percentDecodeUrlPath("abcd%ZZ", &tiny));

        var insp = std.mem.zeroInit(amf.AmfInspection, .{
            .path = @as([]u8, &.{}),
            .cold_weight_bytes = 1234,
            .sparse_table_bytes = 566,
            .estimated_total_wired_bytes = 6400 * (1024 * 1024),
            .effective_bits_per_weight = 4.375,
        });
        insp.arch.setArch("qwen3_vl_moe");
        insp.arch.vocab_size = 151936;
        insp.arch.max_position_embeddings = 131072;
        insp.arch.has_moe = true;
        insp.arch.has_vision = true;

        const m_auto = ModelDetailMeta.fromInspection(&insp, 0, .{ .reasoning = true });
        try std.testing.expectEqualStrings("qwen3_vl_moe", m_auto.architecture);
        try std.testing.expectEqual(@as(u32, 131072), m_auto.max_model_len);
        try std.testing.expectEqual(@as(u32, 151936), m_auto.vocab_size);
        try std.testing.expectApproxEqAbs(@as(f64, 4.375), m_auto.effective_bits_per_weight, 1e-6);
        try std.testing.expectEqual(@as(u64, 6400), m_auto.wired_mib);
        try std.testing.expectEqual(@as(u64, 1800), m_auto.cold_bytes);
        try std.testing.expect(m_auto.capabilities.reasoning);
        try std.testing.expect(m_auto.capabilities.moe);
        try std.testing.expect(m_auto.capabilities.vision);

        const m_override = ModelDetailMeta.fromInspection(&insp, 32768, null);
        try std.testing.expectEqual(@as(u32, 32768), m_override.max_model_len);

        insp.arch.arch_len = 0;
        const m_unk = ModelDetailMeta.fromInspection(&insp, 0, null);
        try std.testing.expectEqualStrings("unknown", m_unk.architecture);

        var reg = try lora_mod.LoraRegistry.init(.{
            .pool_bytes = APPLE_PAGE_SIZE,
            .allocator = gpa,
            .base_shape = .{ .num_layers = 1, .hidden_size = 64, .q_dim = 64, .kv_dim = 64, .intermediate_size = 128 },
        });
        defer reg.deinit(gpa);
        reg.slots[0].in_use = true;
        @memcpy(reg.slots[0].name[0..6], "sql-r8");
        reg.slots[0].name_len = 6;
        reg.slots[0].rank = 8;
        reg.slots[0].lora_alpha = 16.0;
        reg.slots[0].scale = 2.0;
        reg.slots[0].wired_bytes = 65536;
        reg.slots[3].in_use = true;
        @memcpy(reg.slots[3].name[0..7], "code-r4");
        reg.slots[3].name_len = 7;
        reg.slots[3].rank = 4;
        reg.slots[3].lora_alpha = 8.0;
        reg.slots[3].scale = 2.0;
        reg.slots[3].wired_bytes = 32768;

        var reg_out: [lora_mod.MAX_ADAPTERS]LoraAdapterMeta = undefined;
        const pop_n = LoraAdapterMeta.populateFromRegistry(&reg, &reg_out);
        try std.testing.expectEqual(@as(usize, 2), pop_n);
        try std.testing.expectEqualStrings("sql-r8", reg_out[0].name);
        try std.testing.expectEqual(@as(u32, 8), reg_out[0].rank);
        try std.testing.expectEqual(@as(u64, 65536), reg_out[0].wired_bytes);
        try std.testing.expectEqualStrings("code-r4", reg_out[1].name);
        try std.testing.expectEqual(@as(u32, 4), reg_out[1].rank);
    }

    // 2. Server.init validation checks for model_detail & lora_adapters.
    {
        const dup_adps = [_]LoraAdapterMeta{
            .{ .name = "dup", .rank = 8, .lora_alpha = 16.0, .scale = 2.0 },
            .{ .name = "dup", .rank = 16, .lora_alpha = 32.0, .scale = 2.0 },
        };
        try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
            .port = 0,
            .model_id = "m",
            .lora_adapters = &dup_adps,
            .apply_qos = false,
        }));

        const zero_rank = [_]LoraAdapterMeta{
            .{ .name = "bad", .rank = 0, .lora_alpha = 16.0, .scale = 2.0 },
        };
        try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
            .port = 0,
            .model_id = "m",
            .lora_adapters = &zero_rank,
            .apply_qos = false,
        }));

        const nan_scale = [_]LoraAdapterMeta{
            .{ .name = "nan", .rank = 8, .lora_alpha = 16.0, .scale = std.math.nan(f32) },
        };
        try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
            .port = 0,
            .model_id = "m",
            .lora_adapters = &nan_scale,
            .apply_qos = false,
        }));

        const long_model: [100]u8 = @splat('a');
        const long_adp: [29]u8 = @splat('b');
        const too_long_adp = [_]LoraAdapterMeta{
            .{ .name = &long_adp, .rank = 8, .lora_alpha = 16.0, .scale = 2.0 },
        };
        try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
            .port = 0,
            .model_id = &long_model,
            .lora_adapters = &too_long_adp,
            .apply_qos = false,
        }));

        var too_many: [lora_mod.MAX_ADAPTERS + 1]LoraAdapterMeta = undefined;
        for (&too_many, 0..) |*slot, idx| {
            slot.* = .{ .name = if (idx == 0) "a" else "b", .rank = 8, .lora_alpha = 16.0, .scale = 2.0 };
        }
        try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
            .port = 0,
            .model_id = "m",
            .lora_adapters = &too_many,
            .apply_qos = false,
        }));
    }

    // 3. Full HTTP integration: 8 mounted LoRA adapters (> 4096 B response), URL percent-decoding,
    //    dangling-slice safety, live wired_mib, 405/404/400/401, and zero hot-path mallocs!
    var arch_tmp: [20]u8 = undefined;
    @memcpy(&arch_tmp, "qwen3_next_moe_coder");
    var adp_names_tmp: [8][32]u8 = undefined;
    var adps_tmp: [8]LoraAdapterMeta = undefined;
    const adp_suffixes = [_][]const u8{
        "sql-r8",
        "code-python-r16",
        "rust-systems-r8",
        "zig-metal-r16",
        "finance-qa-r32",
        "medical-en-r16",
        "legal-zh-r8",
        "math-proof-r16",
    };
    for (adp_suffixes, 0..) |nm, idx| {
        const len = nm.len;
        @memcpy(adp_names_tmp[idx][0..len], nm);
        adps_tmp[idx] = .{
            .name = adp_names_tmp[idx][0..len],
            .rank = @intCast(8 * ((idx % 3) + 1)),
            .lora_alpha = @as(f32, @floatFromInt(16 * ((idx % 3) + 1))),
            .scale = 2.0 + @as(f32, @floatFromInt(idx)) * 0.25,
            .wired_bytes = @as(u64, 65536) * (idx + 1),
        };
    }

    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "unsloth/inkling-2-mini",
        .wired_mib = 0,
        .api_key = "sk-c28-test",
        .embedding_handler = .{ .ctx = &dummy, .embedFn = Mock.embed },
        .rerank_handler = .{ .ctx = &dummy, .rerankFn = Mock.rerank },
        .model_detail = .{
            .architecture = &arch_tmp,
            .max_model_len = 65536,
            .vocab_size = 151936,
            .effective_bits_per_weight = 4.25,
            .wired_mib = 4096,
            .cold_bytes = 987654321,
            .capabilities = .{
                .reasoning = true,
                .vision = true,
                .speculative_decoding = true,
                .moe = true,
            },
        },
        .lora_adapters = &adps_tmp,
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);

    // Poison caller stack buffers to prove `Server.init` owns copies with zero dangling slices!
    @memset(&arch_tmp, 'X');
    for (&adp_names_tmp) |*buf| @memset(buf, 'Z');

    try srv.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var resp_buf: [32768]u8 = undefined;

    const ModelCapsJson = struct {
        chat: bool,
        responses: bool,
        messages: bool,
        tool_calling: bool,
        structured_outputs: bool,
        reasoning: bool,
        vision: bool,
        embeddings: bool,
        rerank: bool,
        lora: bool,
        speculative_decoding: bool,
        moe: bool,
    };
    const ModelEntryJson = struct {
        id: []const u8,
        object: []const u8,
        type: []const u8,
        display_name: []const u8,
        created: i64,
        created_at: []const u8,
        owned_by: []const u8,
        root: []const u8,
        parent: ?[]const u8 = null,
        architecture: []const u8,
        max_model_len: u32,
        max_input_tokens: u32,
        max_tokens: u32,
        vocab_size: u32,
        effective_bits_per_weight: ?f64 = null,
        wired_mib: ?u64 = null,
        cold_bytes: ?u64 = null,
        rank: ?u32 = null,
        lora_alpha: ?f64 = null,
        scale: ?f64 = null,
        wired_bytes: ?u64 = null,
        capabilities: ModelCapsJson,
    };
    const ModelsListJson = struct {
        object: []const u8,
        data: []const ModelEntryJson,
        first_id: ?[]const u8 = null,
        last_id: ?[]const u8 = null,
        has_more: bool,
    };

    // 3a. GET /v1/models (> 4096 B payload parsed via std.json.parseFromSlice).
    {
        const resp = try testHttpExchange(
            port,
            "GET /v1/models?page=1 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
        try std.testing.expect(body.len > 4096);

        const parsed = try std.json.parseFromSlice(ModelsListJson, gpa, body, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("list", parsed.value.object);
        try std.testing.expectEqual(@as(usize, 9), parsed.value.data.len);

        const base = parsed.value.data[0];
        try std.testing.expectEqualStrings("unsloth/inkling-2-mini", base.id);
        try std.testing.expectEqualStrings("model", base.object);
        try std.testing.expectEqualStrings("aminfer", base.owned_by);
        try std.testing.expectEqualStrings("unsloth/inkling-2-mini", base.root);
        try std.testing.expectEqual(@as(?[]const u8, null), base.parent);
        try std.testing.expectEqualStrings("qwen3_next_moe_coder", base.architecture);
        try std.testing.expectEqual(@as(u32, 65536), base.max_model_len);
        try std.testing.expectEqual(@as(u32, 151936), base.vocab_size);
        try std.testing.expectApproxEqAbs(@as(f64, 4.25), base.effective_bits_per_weight.?, 1e-6);
        try std.testing.expectEqual(@as(u64, 4096), base.wired_mib.?);
        try std.testing.expectEqual(@as(u64, 987654321), base.cold_bytes.?);
        try std.testing.expect(base.capabilities.chat);
        try std.testing.expect(base.capabilities.responses);
        try std.testing.expect(base.capabilities.messages);
        try std.testing.expect(base.capabilities.tool_calling);
        try std.testing.expect(base.capabilities.structured_outputs);
        try std.testing.expect(base.capabilities.reasoning);
        try std.testing.expect(base.capabilities.vision);
        try std.testing.expect(base.capabilities.embeddings);
        try std.testing.expect(base.capabilities.rerank);
        try std.testing.expect(base.capabilities.lora);
        try std.testing.expect(base.capabilities.speculative_decoding);
        try std.testing.expect(base.capabilities.moe);

        for (adp_suffixes, 0..) |nm, idx| {
            const item = parsed.value.data[idx + 1];
            var exp_id_buf: [128]u8 = undefined;
            const exp_id = try std.fmt.bufPrint(&exp_id_buf, "unsloth/inkling-2-mini:{s}", .{nm});
            try std.testing.expectEqualStrings(exp_id, item.id);
            try std.testing.expectEqualStrings("model", item.object);
            try std.testing.expectEqualStrings("aminfer", item.owned_by);
            try std.testing.expectEqualStrings("unsloth/inkling-2-mini", item.root);
            try std.testing.expectEqualStrings("unsloth/inkling-2-mini", item.parent.?);
            try std.testing.expectEqualStrings("qwen3_next_moe_coder", item.architecture);
            try std.testing.expectEqual(@as(u32, 65536), item.max_model_len);
            try std.testing.expectEqual(@as(u32, 151936), item.vocab_size);
            try std.testing.expectEqual(adps_tmp[idx].rank, item.rank.?);
            try std.testing.expectApproxEqAbs(@as(f64, adps_tmp[idx].lora_alpha), item.lora_alpha.?, 1e-5);
            try std.testing.expectApproxEqAbs(@as(f64, adps_tmp[idx].scale), item.scale.?, 1e-5);
            try std.testing.expectEqual(adps_tmp[idx].wired_bytes, item.wired_bytes.?);
            try std.testing.expect(item.capabilities.lora);
        }
    }

    // Live wired_mib update overrides meta.wired_mib when > 0.
    srv.setWiredMib(8192);

    // 3b. GET /v1/models/{id} with uppercase & lowercase %2F / %3A.
    {
        const r_base_upper = try testHttpExchange(
            port,
            "GET /v1/models/unsloth%2Finkling-2-mini HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_base_upper, "HTTP/1.1 200 OK\r\n"));
        const p_base = try std.json.parseFromSlice(ModelEntryJson, gpa, extractHttpBody(r_base_upper).?, .{});
        defer p_base.deinit();
        try std.testing.expectEqualStrings("unsloth/inkling-2-mini", p_base.value.id);
        try std.testing.expectEqual(@as(u64, 8192), p_base.value.wired_mib.?);
        try std.testing.expectEqual(@as(?[]const u8, null), p_base.value.parent);

        const r_lora_upper = try testHttpExchange(
            port,
            "GET /v1/models/unsloth%2Finkling-2-mini%3Asql-r8 HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_lora_upper, "HTTP/1.1 200 OK\r\n"));
        const p_lora_u = try std.json.parseFromSlice(ModelEntryJson, gpa, extractHttpBody(r_lora_upper).?, .{});
        defer p_lora_u.deinit();
        try std.testing.expectEqualStrings("unsloth/inkling-2-mini:sql-r8", p_lora_u.value.id);
        try std.testing.expectEqualStrings("unsloth/inkling-2-mini", p_lora_u.value.parent.?);
        try std.testing.expectEqual(@as(u32, 8), p_lora_u.value.rank.?);

        const r_lora_lower = try testHttpExchange(
            port,
            "GET /v1/models/unsloth%2finkling-2-mini%3asql-r8?detail=full HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_lora_lower, "HTTP/1.1 200 OK\r\n"));
        const p_lora_l = try std.json.parseFromSlice(ModelEntryJson, gpa, extractHttpBody(r_lora_lower).?, .{});
        defer p_lora_l.deinit();
        try std.testing.expectEqualStrings("unsloth/inkling-2-mini:sql-r8", p_lora_l.value.id);
    }

    // 3c. 405 Method Not Allowed with Allow: GET (checked BEFORE lookup).
    {
        const r_post_id = try testHttpExchange(
            port,
            "POST /v1/models/unsloth%2Finkling-2-mini HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\nContent-Length: 0\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_post_id, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try std.testing.expectEqualStrings("GET", extractHeaderValue(r_post_id, "Allow") orelse "");
        try std.testing.expect(std.mem.indexOf(u8, extractHttpBody(r_post_id).?, "\"code\":\"method_not_allowed\"") != null);

        const r_del = try testHttpExchange(
            port,
            "DELETE /v1/models/foo HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_del, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try std.testing.expectEqualStrings("GET", extractHeaderValue(r_del, "Allow") orelse "");
    }

    // 3d. 404 Not Found with code="model_not_found".
    {
        const r_miss = try testHttpExchange(
            port,
            "GET /v1/models/nonexistent HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_miss, "HTTP/1.1 404 Not Found\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, extractHttpBody(r_miss).?, "\"code\":\"model_not_found\"") != null);

        const r_miss_adp = try testHttpExchange(
            port,
            "GET /v1/models/unsloth%2Finkling-2-mini%3Aunknown HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_miss_adp, "HTTP/1.1 404 Not Found\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, extractHttpBody(r_miss_adp).?, "\"code\":\"model_not_found\"") != null);

        const r_empty = try testHttpExchange(
            port,
            "GET /v1/models/ HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_empty, "HTTP/1.1 404 Not Found\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, extractHttpBody(r_empty).?, "\"code\":\"model_not_found\"") != null);

        const over_x: [140]u8 = @splat('x');
        var over_req_buf: [256]u8 = undefined;
        const over_req = try std.fmt.bufPrint(
            &over_req_buf,
            "GET /v1/models/{s} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            .{over_x[0..]},
        );
        const r_over_buf = try testHttpExchange(port, over_req, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_over_buf, "HTTP/1.1 404 Not Found\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, extractHttpBody(r_over_buf).?, "\"code\":\"model_not_found\"") != null);
    }

    // 3e. 400 Bad Request for malformed percent-encoding (%ZZ / %00) & 401 Unauthorized without API key.
    {
        const r_zz = try testHttpExchange(
            port,
            "GET /v1/models/bad%ZZid HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_zz, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, extractHttpBody(r_zz).?, "\"code\":\"invalid_model_id\"") != null);

        const r_nul = try testHttpExchange(
            port,
            "GET /v1/models/bad%00id HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_nul, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, extractHttpBody(r_nul).?, "\"code\":\"invalid_model_id\"") != null);

        const r_401 = try testHttpExchange(
            port,
            "GET /v1/models/unsloth%2Finkling-2-mini HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_401, "HTTP/1.1 401 Unauthorized\r\n"));
    }

    // 3f. Zero hot-path heap allocations across GET /v1/models and GET /v1/models/{id}.
    {
        _ = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n", &resp_buf);
        _ = try testHttpExchange(port, "GET /v1/models/unsloth%2Finkling-2-mini HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n", &resp_buf);
        _ = try testHttpExchange(port, "GET /v1/models/unsloth%2Finkling-2-mini%3Asql-r8 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n", &resp_buf);
        while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
            sleepNs(500_000);
        }

        var m_before: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_before);

        for (0..8) |_| {
            const rl = try testHttpExchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n", &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rl, "HTTP/1.1 200 OK\r\n"));
            const rb = try testHttpExchange(port, "GET /v1/models/unsloth%2Finkling-2-mini HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n", &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rb, "HTTP/1.1 200 OK\r\n"));
            const ra = try testHttpExchange(port, "GET /v1/models/unsloth%2Finkling-2-mini%3Asql-r8 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c28-test\r\n\r\n", &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, ra, "HTTP/1.1 200 OK\r\n"));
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

fn testRunCmdChecked(allocator: std.mem.Allocator, io: std.Io, argv: []const []const u8) !void {
    const res = try std.process.run(allocator, io, .{
        .argv = argv,
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code != 0) return error.SubprocessFailed,
        else => return error.SubprocessFailed,
    }
}

fn testNbSendAll(fd: std.c.fd_t, data: []const u8) TestClientError!void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = std.c.send(fd, data.ptr + sent, data.len - sent, 0);
        if (n > 0) {
            sent += @intCast(n);
            continue;
        }
        if (n < 0) {
            const err = std.c.errno(n);
            if (err == .INTR) continue;
            if (err == .AGAIN) {
                var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.OUT, .revents = 0 }};
                if (std.c.poll(&pfd, 1, 5000) <= 0) return error.SendFailed;
                continue;
            }
        }
        return error.SendFailed;
    }
}

fn testNbRecvAll(fd: std.c.fd_t, out_buf: []u8) TestClientError![]const u8 {
    var total: usize = 0;
    while (true) {
        if (total >= out_buf.len) return error.BufferTooSmall;
        const n = std.c.recv(fd, out_buf.ptr + total, out_buf.len - total, 0);
        if (n > 0) {
            total += @intCast(n);
            continue;
        }
        if (n == 0) return out_buf[0..total];
        const err = std.c.errno(n);
        if (err == .INTR) continue;
        if (err == .AGAIN) {
            var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.IN, .revents = 0 }};
            if (std.c.poll(&pfd, 1, 5000) <= 0) return error.RecvFailed;
            continue;
        }
        return error.RecvFailed;
    }
}

fn testNbRecvOneHttpResponse(fd: std.c.fd_t, out_buf: []u8) TestClientError![]const u8 {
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
            continue;
        }
        if (n == 0) return out_buf[0..total];
        const err = std.c.errno(n);
        if (err == .INTR) continue;
        if (err == .AGAIN) {
            var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.c.POLL.IN, .revents = 0 }};
            if (std.c.poll(&pfd, 1, 5000) <= 0) return error.RecvFailed;
            continue;
        }
        return error.RecvFailed;
    }
}

fn testTlsHttpExchange(
    port: u16,
    min_ver: u16,
    max_ver: u16,
    raw_request: []const u8,
    resp_buf: []u8,
) !struct { resp: []const u8, tls_version: u16 } {
    const cc = try tls_mod.clientConnectSocketpair(.{ 127, 0, 0, 1 }, port, min_ver, max_ver);
    defer _ = std.c.close(cc.fd);
    try testNbSendAll(cc.fd, raw_request);
    const resp = try testNbRecvOneHttpResponse(cc.fd, resp_buf);
    return .{ .resp = resp, .tls_version = cc.tls_version };
}

fn testTlsHttpSsePost(
    port: u16,
    min_ver: u16,
    max_ver: u16,
    path: []const u8,
    extra_headers: []const u8,
    json_body: []const u8,
    req_buf: []u8,
    resp_buf: []u8,
) !struct { resp: []const u8, tls_version: u16 } {
    var w = FixedWriter.init(req_buf);
    w.print(
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ path, extra_headers, json_body.len, json_body },
    ) catch return error.BufferTooSmall;
    const cc = try tls_mod.clientConnectSocketpair(.{ 127, 0, 0, 1 }, port, min_ver, max_ver);
    defer _ = std.c.close(cc.fd);
    try testNbSendAll(cc.fd, w.written());
    const resp = try testNbRecvAll(cc.fd, resp_buf);
    return .{ .resp = resp, .tls_version = cc.tls_version };
}

test "M8.3 HTTPS Server: TLS 1.3/1.2, encrypted PEM & .p12, C28 /v1/models/{id}, SSE, keep-alive, AF_UNIX, 503 saturation, and zero hot-path mallocs" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var threaded_io: std.Io.Threaded = .init(gpa, .{});
    defer threaded_io.deinit();
    const io = threaded_io.io();

    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);

    const ec_key = try std.fmt.allocPrint(gpa, "{s}/ec.key.pem", .{dir});
    defer gpa.free(ec_key);
    const ec_cert = try std.fmt.allocPrint(gpa, "{s}/ec.cert.pem", .{dir});
    defer gpa.free(ec_cert);
    const rsa_key = try std.fmt.allocPrint(gpa, "{s}/rsa.key.pem", .{dir});
    defer gpa.free(rsa_key);
    const rsa_cert = try std.fmt.allocPrint(gpa, "{s}/rsa.cert.pem", .{dir});
    defer gpa.free(rsa_cert);
    const rsa_enc_key = try std.fmt.allocPrint(gpa, "{s}/rsa.enc.key.pem", .{dir});
    defer gpa.free(rsa_enc_key);
    const ec_p12 = try std.fmt.allocPrint(gpa, "{s}/ec.p12", .{dir});
    defer gpa.free(ec_p12);
    const uds_path = try std.fmt.allocPrint(gpa, "/tmp/aminfer_m83_tls_{d}.sock", .{std.c.getpid()});
    defer gpa.free(uds_path);

    try testRunCmdChecked(gpa, io, &.{
        "/usr/bin/openssl", "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", ec_key,
    });
    try testRunCmdChecked(gpa, io, &.{
        "/usr/bin/openssl", "req", "-x509", "-new", "-key", ec_key, "-subj", "/CN=127.0.0.1", "-days", "1", "-out", ec_cert,
    });
    try testRunCmdChecked(gpa, io, &.{
        "/usr/bin/openssl", "req",           "-x509", "-newkey", "rsa:2048", "-nodes",
        "-subj",            "/CN=127.0.0.1", "-days", "1",       "-keyout",  rsa_key,
        "-out",             rsa_cert,
    });
    try testRunCmdChecked(gpa, io, &.{
        "/usr/bin/openssl", "pkcs8", "-topk8", "-v2", "aes256", "-in", rsa_key, "-passout", "pass:m83-p8-pass", "-out", rsa_enc_key,
    });
    try testRunCmdChecked(gpa, io, &.{
        "/usr/bin/openssl", "pkcs12", "-export", "-in", ec_cert, "-inkey", ec_key, "-passout", "pass:m83-p12-pass", "-out", ec_p12,
    });

    const Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(6);
            if (!stream.emitText("<think>plan</think>Hello TLS!", 4)) return;
            stream.finish(.stop, 6);
        }
    };
    var dummy: u8 = 0;
    var req_buf: [4096]u8 = undefined;
    var resp_buf: [32768]u8 = undefined;

    // 1. Encrypted PKCS#8 PEM & .p12 error propagation + successful TLS 1.3 handshake via Server.
    {
        var enc_files = try tls_mod.loadFiles(gpa, rsa_cert, rsa_enc_key);
        defer enc_files.deinit(gpa);

        try std.testing.expectError(error.TlsPassphraseRequired, Server.init(gpa, .{
            .port = 0,
            .tls = .{ .cert_bytes = enc_files.cert_bytes, .key_bytes = enc_files.key_bytes, .passphrase = null },
            .apply_qos = false,
        }));
        try std.testing.expectError(error.TlsIdentityInvalid, Server.init(gpa, .{
            .port = 0,
            .tls = .{ .cert_bytes = enc_files.cert_bytes, .key_bytes = enc_files.key_bytes, .passphrase = "wrong-pass" },
            .apply_qos = false,
        }));

        const srv_p8 = try Server.init(gpa, .{
            .port = 0,
            .max_conns = 4,
            .max_active_requests = 2,
            .tls = .{ .cert_bytes = enc_files.cert_bytes, .key_bytes = enc_files.key_bytes, .passphrase = "m83-p8-pass" },
            .apply_qos = false,
        });
        defer srv_p8.deinit(gpa);
        try std.testing.expect(srv_p8.isTlsEnabled());
        try srv_p8.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
        defer srv_p8.stop();

        const ex = try testTlsHttpExchange(
            srv_p8.boundPort(),
            tls_mod.TLS_VERSION_1_3,
            tls_mod.TLS_VERSION_1_3,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expectEqual(tls_mod.TLS_VERSION_1_3, ex.tls_version);
        try std.testing.expect(std.mem.startsWith(u8, ex.resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, ex.resp, "\"status\":\"ok\"") != null);
    }

    {
        var p12_files = try tls_mod.loadFiles(gpa, ec_p12, null);
        defer p12_files.deinit(gpa);

        try std.testing.expectError(error.TlsPassphraseRequired, Server.init(gpa, .{
            .port = 0,
            .tls = .{ .cert_bytes = p12_files.cert_bytes, .key_bytes = null, .passphrase = null },
            .apply_qos = false,
        }));
        try std.testing.expectError(error.TlsIdentityInvalid, Server.init(gpa, .{
            .port = 0,
            .tls = .{ .cert_bytes = p12_files.cert_bytes, .key_bytes = null, .passphrase = "bad-p12" },
            .apply_qos = false,
        }));

        const srv_p12 = try Server.init(gpa, .{
            .port = 0,
            .max_conns = 4,
            .max_active_requests = 2,
            .tls = .{ .cert_bytes = p12_files.cert_bytes, .key_bytes = null, .passphrase = "m83-p12-pass" },
            .apply_qos = false,
        });
        defer srv_p12.deinit(gpa);
        try std.testing.expect(srv_p12.isTlsEnabled());
        try srv_p12.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
        defer srv_p12.stop();

        const ex = try testTlsHttpExchange(
            srv_p12.boundPort(),
            tls_mod.TLS_VERSION_1_3,
            tls_mod.TLS_VERSION_1_3,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expectEqual(tls_mod.TLS_VERSION_1_3, ex.tls_version);
        try std.testing.expect(std.mem.startsWith(u8, ex.resp, "HTTP/1.1 200 OK\r\n"));
    }

    // 2. Full EC P-256 HTTPS Server + api_key + AF_UNIX + model_detail + 8 LoRA adapters.
    var ec_files = try tls_mod.loadFiles(gpa, ec_cert, ec_key);
    defer ec_files.deinit(gpa);

    const adp_suffixes = [_][]const u8{
        "sql-r8",         "code-python-r16", "rust-systems-r8", "zig-metal-r16",
        "finance-qa-r32", "medical-en-r16",  "legal-zh-r8",     "math-proof-r16",
    };
    var adps: [8]LoraAdapterMeta = undefined;
    for (adp_suffixes, 0..) |nm, idx| {
        adps[idx] = .{
            .name = nm,
            .rank = 8,
            .lora_alpha = 16.0,
            .scale = 2.0,
            .wired_bytes = @as(u64, 65536) * (idx + 1),
        };
    }

    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "unsloth/inkling-2-mini",
        .wired_mib = 4096,
        .api_key = "sk-m83-https",
        .unix_socket_path = uds_path,
        .model_detail = .{
            .architecture = "inkling2_moe",
            .max_model_len = 65536,
            .vocab_size = 151936,
            .effective_bits_per_weight = 4.25,
            .wired_mib = 4096,
            .cold_bytes = 0,
            .capabilities = .{ .reasoning = true, .moe = true, .lora = true },
        },
        .lora_adapters = &adps,
        .tls = .{ .cert_bytes = ec_files.cert_bytes, .key_bytes = ec_files.key_bytes },
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try std.testing.expect(srv.isTlsEnabled());
    try std.testing.expectEqualStrings(uds_path, srv.unixSocketPath().?);
    try srv.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();

    // 2a. TLS 1.3 (0x0304) and forced TLS 1.2 (0x0303) route matrix.
    for ([_]u16{ tls_mod.TLS_VERSION_1_3, tls_mod.TLS_VERSION_1_2 }) |ver| {
        const r_health = try testTlsHttpExchange(
            port,
            ver,
            ver,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expectEqual(ver, r_health.tls_version);
        try std.testing.expect(std.mem.startsWith(u8, r_health.resp, "HTTP/1.1 200 OK\r\n"));

        const r_models = try testTlsHttpExchange(
            port,
            ver,
            ver,
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer sk-m83-https\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expectEqual(ver, r_models.tls_version);
        try std.testing.expect(std.mem.startsWith(u8, r_models.resp, "HTTP/1.1 200 OK\r\n"));
        const body_models = extractHttpBody(r_models.resp) orelse return error.TestUnexpectedResult;
        try std.testing.expect(body_models.len > 4096);
        try expectValidJson(body_models);

        const r_base = try testTlsHttpExchange(
            port,
            ver,
            ver,
            "GET /v1/models/unsloth%2Finkling-2-mini HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: sk-m83-https\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_base.resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_base.resp, "\"id\":\"unsloth/inkling-2-mini\"") != null);

        const r_adp = try testTlsHttpExchange(
            port,
            ver,
            ver,
            "GET /v1/models/unsloth%2Finkling-2-mini%3Asql-r8 HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer sk-m83-https\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_adp.resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_adp.resp, "\"id\":\"unsloth/inkling-2-mini:sql-r8\"") != null);

        const r_405 = try testTlsHttpExchange(
            port,
            ver,
            ver,
            "POST /v1/models/unsloth%2Finkling-2-mini HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer sk-m83-https\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_405.resp, "HTTP/1.1 405 Method Not Allowed\r\n"));

        const r_404 = try testTlsHttpExchange(
            port,
            ver,
            ver,
            "GET /v1/models/unsloth%2Finkling-2-mini%3Anope HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer sk-m83-https\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_404.resp, "HTTP/1.1 404 Not Found\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_404.resp, "\"code\":\"model_not_found\"") != null);

        const r_401_missing = try testTlsHttpExchange(
            port,
            ver,
            ver,
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_401_missing.resp, "HTTP/1.1 401 Unauthorized\r\n"));

        const r_401_wrong = try testTlsHttpExchange(
            port,
            ver,
            ver,
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer sk-wrong\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_401_wrong.resp, "HTTP/1.1 401 Unauthorized\r\n"));
    }

    // 2b. Streaming SSE over HTTPS: /v1/chat/completions, /v1/responses, /v1/messages.
    {
        const sse_chat = try testTlsHttpSsePost(
            port,
            tls_mod.TLS_VERSION_1_3,
            tls_mod.TLS_VERSION_1_3,
            "/v1/chat/completions",
            "Authorization: Bearer sk-m83-https\r\n",
            "{\"model\":\"unsloth/inkling-2-mini\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, sse_chat.resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, sse_chat.resp, "text/event-stream") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse_chat.resp, "data: [DONE]") != null);
        _ = try expectValidSseJsonFrames(extractHttpBody(sse_chat.resp).?);

        const sse_resp = try testTlsHttpSsePost(
            port,
            tls_mod.TLS_VERSION_1_3,
            tls_mod.TLS_VERSION_1_3,
            "/v1/responses",
            "Authorization: Bearer sk-m83-https\r\n",
            "{\"model\":\"unsloth/inkling-2-mini\",\"stream\":true,\"input\":\"hi\"}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, sse_resp.resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, sse_resp.resp, "event: response.completed") != null);
        _ = try expectValidSseJsonFrames(extractHttpBody(sse_resp.resp).?);

        const sse_msg = try testTlsHttpSsePost(
            port,
            tls_mod.TLS_VERSION_1_3,
            tls_mod.TLS_VERSION_1_3,
            "/v1/messages",
            "x-api-key: sk-m83-https\r\nanthropic-version: 2023-06-01\r\n",
            "{\"model\":\"unsloth/inkling-2-mini\",\"max_tokens\":32,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, sse_msg.resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, sse_msg.resp, "event: message_stop") != null);
        _ = try expectValidSseJsonFrames(extractHttpBody(sse_msg.resp).?);
    }

    // 2c. Keep-alive multi-turn reuse over one TLS 1.3 connection + concurrent AF_UNIX plain HTTP
    //     + zero steady-state hot-path heap growth check.
    {
        const ka = try tls_mod.clientConnectSocketpair(.{ 127, 0, 0, 1 }, port, tls_mod.TLS_VERSION_1_3, tls_mod.TLS_VERSION_1_3);
        defer _ = std.c.close(ka.fd);
        try std.testing.expectEqual(tls_mod.TLS_VERSION_1_3, ka.tls_version);

        try testNbSendAll(ka.fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n");
        const ka1 = try testNbRecvOneHttpResponse(ka.fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, ka1, "HTTP/1.1 200 OK\r\n"));

        // Concurrent plain HTTP over AF_UNIX while the TLS keep-alive slot is open.
        {
            const ufd = try testConnectUnix(uds_path);
            defer _ = std.c.close(ufd);
            try testSendAll(ufd, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-m83-https\r\nConnection: close\r\n\r\n");
            const uresp = try testRecvOneHttpResponse(ufd, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, uresp, "HTTP/1.1 200 OK\r\n"));
            try std.testing.expect(extractHttpBody(uresp).?.len > 4096);
        }

        // Reuse the SAME TLS keep-alive fd for /v1/models/{id} and POST /v1/chat/completions.
        try testNbSendAll(ka.fd, "GET /v1/models/unsloth%2Finkling-2-mini%3Asql-r8 HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer sk-m83-https\r\nConnection: keep-alive\r\n\r\n");
        const ka2 = try testNbRecvOneHttpResponse(ka.fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, ka2, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, ka2, "\"id\":\"unsloth/inkling-2-mini:sql-r8\"") != null);

        const chat_body = "{\"model\":\"unsloth/inkling-2-mini\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}";
        var w = FixedWriter.init(&req_buf);
        try w.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer sk-m83-https\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: keep-alive\r\n\r\n{s}",
            .{ chat_body.len, chat_body },
        );
        try testNbSendAll(ka.fd, w.written());
        const ka3 = try testNbRecvOneHttpResponse(ka.fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, ka3, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, ka3, "Hello TLS!") != null);

        // Wait for earlier connections to drain, warm up steady-state TLS keep-alive path,
        // then verify 0 net hot-path heap growth (up to 3 full passes to absorb any one-time
        // macOS GCD workqueue thread creation; a real per-request leak fails every pass).
        while (srv.stats().active_conns > 1 or srv.stats().active_requests > 0) {
            sleepNs(500_000);
        }
        const ka_req = "GET /v1/models/unsloth%2Finkling-2-mini HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer sk-m83-https\r\nConnection: keep-alive\r\n\r\n";
        for (0..12) |_| {
            try testNbSendAll(ka.fd, ka_req);
            const rw = try testNbRecvOneHttpResponse(ka.fd, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rw, "HTTP/1.1 200 OK\r\n"));
        }
        sleepNs(20 * std.time.ns_per_ms);

        var zero_growth_verified = false;
        var pass_idx: usize = 0;
        while (pass_idx < 3) : (pass_idx += 1) {
            var m_before: MallocStatistics = std.mem.zeroes(MallocStatistics);
            malloc_zone_statistics(null, &m_before);
            for (0..12) |_| {
                try testNbSendAll(ka.fd, ka_req);
                const r = try testNbRecvOneHttpResponse(ka.fd, &resp_buf);
                try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 200 OK\r\n"));
            }

            var m_after: MallocStatistics = std.mem.zeroes(MallocStatistics);
            var settle_iter: usize = 0;
            while (settle_iter < 20) : (settle_iter += 1) {
                sleepNs(10 * std.time.ns_per_ms);
                malloc_zone_statistics(null, &m_after);
                if (m_after.blocks_in_use <= m_before.blocks_in_use) {
                    zero_growth_verified = true;
                    break;
                }
            }
            if (zero_growth_verified) break;
        }
        try std.testing.expect(zero_growth_verified);
    }

    // 3. 503 pool saturation over HTTPS delivers the complete STATIC_503_RESPONSE without truncation.
    {
        const srv_sat = try Server.init(gpa, .{
            .port = 0,
            .max_conns = 1,
            .max_active_requests = 1,
            .tls = .{ .cert_bytes = ec_files.cert_bytes, .key_bytes = ec_files.key_bytes },
            .apply_qos = false,
        });
        defer srv_sat.deinit(gpa);
        try srv_sat.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
        defer srv_sat.stop();

        const sat_port = srv_sat.boundPort();
        const holder = try tls_mod.clientConnectSocketpair(.{ 127, 0, 0, 1 }, sat_port, tls_mod.TLS_VERSION_1_3, tls_mod.TLS_VERSION_1_3);
        defer _ = std.c.close(holder.fd);
        try testNbSendAll(holder.fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n");
        const h_resp = try testNbRecvOneHttpResponse(holder.fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, h_resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(usize, 1), srv_sat.stats().active_conns);

        const overflow = try tls_mod.clientConnectSocketpair(.{ 127, 0, 0, 1 }, sat_port, tls_mod.TLS_VERSION_1_3, tls_mod.TLS_VERSION_1_3);
        defer _ = std.c.close(overflow.fd);
        try testNbSendAll(overflow.fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        const r503 = try testNbRecvAll(overflow.fd, &resp_buf);
        try std.testing.expectEqualStrings(STATIC_503_RESPONSE, r503);
        try std.testing.expect(srv_sat.stats().rejected_503_count >= 1);

        // Existing keep-alive holder connection remains healthy after rejecting the 2nd peer.
        try testNbSendAll(holder.fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n");
        const h_resp2 = try testNbRecvOneHttpResponse(holder.fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, h_resp2, "HTTP/1.1 200 OK\r\n"));
    }
}

test "C29 Anthropic /v1/models parity, RFC3339 civil-from-days, pagination cursors, and prefix-free route aliases with --api-key" {
    // 1. Verify integer-math civil-from-days UTC RFC 3339 formatter (zero heap allocs).
    {
        var ts_buf: [32]u8 = undefined;
        try std.testing.expectEqualStrings("1970-01-01T00:00:00Z", formatRfc3339Utc(0, &ts_buf));
        try std.testing.expectEqualStrings("2024-02-29T12:00:00Z", formatRfc3339Utc(1709208000, &ts_buf));
        try std.testing.expectEqualStrings("2026-11-26T14:00:00Z", formatRfc3339Utc(1795701600, &ts_buf));
    }

    const gpa = std.testing.allocator;
    const mini_tok_json =
        \\{"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"a":2,"b":3,"c":4,"d":5,"e":6,"f":7,"g":8,"h":9,"i":10,"j":11,"k":12,"l":13,"m":14,"n":15,"o":16,"p":17,"q":18,"r":19,"s":20,"t":21,"u":22,"v":23,"w":24,"x":25,"y":26,"z":27," ":28,"\n":29,"hello":30},"merges":[]},"added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true}]}
    ;
    var tok = try tokenizer_mod.Tokenizer.fromHuggingFaceJson(gpa, mini_tok_json);
    defer tok.deinit(gpa);

    const Handlers = struct {
        fn generate(_: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(3);
            if (!stream.emitText("ok:", 1)) return;
            if (!stream.emitText(job.model_base, 1)) return;
            stream.finish(.stop, 3);
        }

        fn embed(_: *anyopaque, req: *const EmbedRequest, out_vectors: []f32) anyerror!EmbedResult {
            for (0..req.input_count) |i| {
                out_vectors[i * 2] = 1.0;
                out_vectors[i * 2 + 1] = 0.0;
            }
            return .{ .dim = 2, .prompt_tokens = 2 };
        }

        fn rerank(_: *anyopaque, req: *const RerankRequest, out_items: []RerankItem) anyerror!RerankResult {
            for (0..req.document_count) |i| {
                out_items[i] = .{ .index = @intCast(i), .relevance_score = 0.9 };
            }
            return .{ .count = req.document_count, .prompt_tokens = 2 };
        }
    };

    const adps = [_]LoraAdapterMeta{
        .{ .name = "coder", .display_name = "Coder Adapter", .rank = 8, .lora_alpha = 16.0, .scale = 2.0, .wired_bytes = 1024 },
        .{ .name = "sql", .rank = 16, .lora_alpha = 32.0, .scale = 2.0, .wired_bytes = 2048 },
        .{ .name = "math", .display_name = "Math Adapter", .rank = 4, .lora_alpha = 8.0, .scale = 2.0, .wired_bytes = 512 },
    };

    var dummy: u8 = 0;
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "org/base-model",
        .api_key = "sk-c29-auth",
        .tokenizer = &tok,
        .embedding_handler = .{ .ctx = &dummy, .embedFn = Handlers.embed },
        .rerank_handler = .{ .ctx = &dummy, .rerankFn = Handlers.rerank },
        .model_detail = .{
            .architecture = "qwen3",
            .display_name = "Base Display",
            .max_model_len = 32768,
            .max_output_tokens = 8192,
            .vocab_size = 6,
            .effective_bits_per_weight = 4.5,
        },
        .lora_adapters = &adps,
        .max_conns = 6,
        .max_active_requests = 4,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &dummy, .generateFn = Handlers.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [32768]u8 = undefined;

    const ModelItem = struct {
        id: []const u8,
        object: []const u8,
        type: []const u8,
        display_name: []const u8,
        created: i64,
        created_at: []const u8,
        owned_by: []const u8,
        root: []const u8,
        parent: ?[]const u8 = null,
        architecture: []const u8,
        max_model_len: u32,
        max_input_tokens: u32,
        max_tokens: u32,
        vocab_size: u32,
        effective_bits_per_weight: ?f64 = null,
        wired_mib: ?u64 = null,
        cold_bytes: ?u64 = null,
        rank: ?u32 = null,
        lora_alpha: ?f64 = null,
        scale: ?f64 = null,
        wired_bytes: ?u64 = null,
        capabilities: std.json.Value,
    };
    const ModelsList = struct {
        object: []const u8,
        data: []const ModelItem,
        first_id: ?[]const u8 = null,
        last_id: ?[]const u8 = null,
        has_more: bool,
    };

    // 2. Verify Anthropic fields + OpenAI/C28 fields + pagination on both /v1/models and /models.
    {
        const r_p1 = try testHttpExchange(
            port,
            "GET /models?limit=2 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_p1, "HTTP/1.1 200 OK\r\n"));
        const p1 = try std.json.parseFromSlice(ModelsList, gpa, extractHttpBody(r_p1).?, .{});
        defer p1.deinit();
        try std.testing.expectEqual(@as(usize, 2), p1.value.data.len);
        try std.testing.expectEqualStrings("org/base-model", p1.value.first_id.?);
        try std.testing.expectEqualStrings("org/base-model:coder", p1.value.last_id.?);
        try std.testing.expect(p1.value.has_more);
        try std.testing.expectEqualStrings("model", p1.value.data[0].type);
        try std.testing.expectEqualStrings("Base Display", p1.value.data[0].display_name);
        try std.testing.expectEqual(@as(u32, 32768), p1.value.data[0].max_input_tokens);
        try std.testing.expectEqual(@as(u32, 8192), p1.value.data[0].max_tokens);
        try std.testing.expectEqual(@as(usize, 20), p1.value.data[0].created_at.len);
        try std.testing.expectEqualStrings("Coder Adapter", p1.value.data[1].display_name);

        // Next page with percent-encoded after_id.
        const r_p2 = try testHttpExchange(
            port,
            "GET /v1/models?after_id=org%2Fbase-model%3Acoder&limit=2 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_p2, "HTTP/1.1 200 OK\r\n"));
        const p2 = try std.json.parseFromSlice(ModelsList, gpa, extractHttpBody(r_p2).?, .{});
        defer p2.deinit();
        try std.testing.expectEqual(@as(usize, 2), p2.value.data.len);
        try std.testing.expectEqualStrings("org/base-model:sql", p2.value.data[0].id);
        // Empty LoRA display_name falls back to the item's full id.
        try std.testing.expectEqualStrings("org/base-model:sql", p2.value.data[0].display_name);
        try std.testing.expectEqualStrings("org/base-model:math", p2.value.data[1].id);
        try std.testing.expect(!p2.value.has_more);

        // Past-end cursor produces empty list with null first_id/last_id.
        const r_empty = try testHttpExchange(
            port,
            "GET /models?after_id=org%2Fbase-model%3Amath HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
            &resp_buf,
        );
        const pe = try std.json.parseFromSlice(ModelsList, gpa, extractHttpBody(r_empty).?, .{});
        defer pe.deinit();
        try std.testing.expectEqual(@as(usize, 0), pe.value.data.len);
        try std.testing.expectEqual(@as(?[]const u8, null), pe.value.first_id);
        try std.testing.expectEqual(@as(?[]const u8, null), pe.value.last_id);
        try std.testing.expect(!pe.value.has_more);

        // before_id cursor returns preceding items.
        const r_bef = try testHttpExchange(
            port,
            "GET /v1/models?before_id=org%2Fbase-model%3Amath&limit=2 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
            &resp_buf,
        );
        const pb = try std.json.parseFromSlice(ModelsList, gpa, extractHttpBody(r_bef).?, .{});
        defer pb.deinit();
        try std.testing.expectEqual(@as(usize, 2), pb.value.data.len);
        try std.testing.expectEqualStrings("org/base-model:coder", pb.value.data[0].id);
        try std.testing.expectEqualStrings("org/base-model:sql", pb.value.data[1].id);
        try std.testing.expect(pb.value.has_more);

        // Invalid limit and cursor percent-encoding -> 400 invalid_request_error.
        const bad_qs = [_][]const u8{
            "GET /models?limit=0 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
            "GET /models?limit=abc HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
            "GET /models?limit=1001 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
            "GET /models?after_id=bad%ZZ HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
        };
        for (bad_qs) |qreq| {
            const br = try testHttpExchange(port, qreq, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, br, "HTTP/1.1 400 Bad Request\r\n"));
            try std.testing.expect(std.mem.indexOf(u8, br, "\"invalid_request_error\"") != null);
        }

        // Prefix-free detail route GET /models/{id}.
        const r_det = try testHttpExchange(
            port,
            "GET /models/org%2Fbase-model%3Acoder HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-c29-auth\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_det, "HTTP/1.1 200 OK\r\n"));
        const pd = try std.json.parseFromSlice(ModelItem, gpa, extractHttpBody(r_det).?, .{});
        defer pd.deinit();
        try std.testing.expectEqualStrings("model", pd.value.type);
        try std.testing.expectEqualStrings("Coder Adapter", pd.value.display_name);
    }

    // 3. Prefix-free routes enforce --api-key identically and serve identical responses; /health remains open.
    {
        const r_health = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_health, "HTTP/1.1 200 OK\r\n"));

        const unauth_reqs = [_][]const u8{
            "GET /models HTTP/1.1\r\nHost: localhost\r\n\r\n",
            "POST /chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            "POST /completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            "POST /messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            "POST /responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            "POST /responses/input_tokens HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            "GET /responses/resp_1/input_items HTTP/1.1\r\nHost: localhost\r\n\r\n",
        };
        for (unauth_reqs) |ureq| {
            const ur = try testHttpExchange(port, ureq, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, ur, "HTTP/1.1 401 Unauthorized\r\n"));
        }

        const r_unk = try testHttpExchange(
            port,
            "GET /unknown-route HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-c29-auth\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_unk, "HTTP/1.1 404 Not Found\r\n"));

        const auth_hdr = "Authorization: Bearer sk-c29-auth\r\n";
        const r_chat = try testHttpPostJsonWithHeaders(port, "/chat/completions", auth_hdr, "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_chat, "HTTP/1.1 200 OK\r\n"));

        const r_msg = try testHttpPostJsonWithHeaders(port, "/messages", auth_hdr, "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_msg, "HTTP/1.1 200 OK\r\n"));

        const r_mc = try testHttpPostJsonWithHeaders(port, "/messages/count_tokens", auth_hdr, "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_mc, "HTTP/1.1 200 OK\r\n"));

        const r_emb = try testHttpPostJsonWithHeaders(port, "/embeddings", auth_hdr, "{\"input\":\"a\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_emb, "HTTP/1.1 200 OK\r\n"));

        const r_rer = try testHttpPostJsonWithHeaders(port, "/rerank", auth_hdr, "{\"query\":\"a\",\"documents\":[\"b\"]}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_rer, "HTTP/1.1 200 OK\r\n"));
    }
}

test "C29 /v1/responses/input_tokens and /v1/responses/{id}/input_items across previous_response_id chains" {
    const gpa = std.testing.allocator;
    const mini_tok_json =
        \\{"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"a":2,"b":3,"c":4,"d":5,"e":6,"f":7,"g":8,"h":9,"i":10,"j":11,"k":12,"l":13,"m":14,"n":15,"o":16,"p":17,"q":18,"r":19,"s":20,"t":21,"u":22,"v":23,"w":24,"x":25,"y":26,"z":27," ":28,"\n":29,"<":30,">":31,"/":32,"_":33,".":34,"!":35},"merges":[]},"added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true}]}
    ;
    var tok = try tokenizer_mod.Tokenizer.fromHuggingFaceJson(gpa, mini_tok_json);
    defer tok.deinit(gpa);

    const Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(4);
            if (!stream.emitText("done", 1)) return;
            stream.finish(.stop, 4);
        }
    };
    var dummy: u8 = 0;

    // Without tokenizer -> 501 Not Implemented on /v1/responses/input_tokens.
    {
        const srv_notok = try Server.init(gpa, .{
            .port = 0,
            .max_conns = 4,
            .max_active_requests = 2,
            .max_media_bytes = 4096,
            .apply_qos = false,
        });
        defer srv_notok.deinit(gpa);
        try srv_notok.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
        defer srv_notok.stop();

        var req_buf: [2048]u8 = undefined;
        var resp_buf: [8192]u8 = undefined;
        const r_501 = try testHttpPostJson(srv_notok.boundPort(), "/v1/responses/input_tokens", "{\"input\":\"hello\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_501, "HTTP/1.1 501 Not Implemented\r\n"));
    }

    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "qwen3-resp",
        .tokenizer = &tok,
        .max_conns = 6,
        .max_active_requests = 4,
        .max_media_bytes = 4096,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [4096]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    // 405 on GET /v1/responses/input_tokens.
    {
        const r_405 = try testHttpExchange(port, "GET /v1/responses/input_tokens HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_405, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try std.testing.expectEqualStrings("POST", extractHeaderValue(r_405, "Allow") orelse "");
    }

    // 404 on unknown previous_response_id.
    {
        const r_404 = try testHttpPostJson(port, "/responses/input_tokens", "{\"input\":\"hi\",\"previous_response_id\":\"resp_missing\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_404, "HTTP/1.1 404 Not Found\r\n"));
    }

    // Turn 1 stateful response with instructions + developer + user input items.
    const r1 = try testHttpPostJson(
        port,
        "/responses",
        "{\"instructions\":\"be brief\",\"input\":[{\"role\":\"developer\",\"content\":\"use json\"},{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"first turn\"}]}]}",
        &req_buf,
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));
    const RespObj = struct { id: []const u8 };
    const p_r1 = try std.json.parseFromSlice(RespObj, gpa, extractHttpBody(r1).?, .{ .ignore_unknown_fields = true });
    defer p_r1.deinit();
    var r1_id_buf: [MAX_RESPONSE_ID_BYTES]u8 = undefined;
    @memcpy(r1_id_buf[0..p_r1.value.id.len], p_r1.value.id);
    const r1_id = r1_id_buf[0..p_r1.value.id.len];

    // Count tokens for turn 1 alone vs turn 2 chained to resp_1.
    const TokCountObj = struct { object: []const u8, input_tokens: u32 };
    const r_cnt1 = try testHttpPostJson(port, "/v1/responses/input_tokens", "{\"input\":\"follow up\"}", &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_cnt1, "HTTP/1.1 200 OK\r\n"));
    const pc1 = try std.json.parseFromSlice(TokCountObj, gpa, extractHttpBody(r_cnt1).?, .{});
    defer pc1.deinit();
    try std.testing.expectEqualStrings("response.input_tokens", pc1.value.object);
    try std.testing.expect(pc1.value.input_tokens > 0);

    var chain_body_buf: [512]u8 = undefined;
    const chain_body = try std.fmt.bufPrint(
        &chain_body_buf,
        "{{\"previous_response_id\":\"{s}\",\"input\":\"follow up\"}}",
        .{r1_id},
    );
    const r_cnt2 = try testHttpPostJson(port, "/responses/input_tokens", chain_body, &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_cnt2, "HTTP/1.1 200 OK\r\n"));
    const pc2 = try std.json.parseFromSlice(TokCountObj, gpa, extractHttpBody(r_cnt2).?, .{});
    defer pc2.deinit();
    try std.testing.expect(pc2.value.input_tokens > pc1.value.input_tokens);

    // Turn 2 stateful response chained to turn 1.
    const r2 = try testHttpPostJson(port, "/v1/responses", chain_body, &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 200 OK\r\n"));
    const p_r2 = try std.json.parseFromSlice(RespObj, gpa, extractHttpBody(r2).?, .{ .ignore_unknown_fields = true });
    defer p_r2.deinit();
    var r2_id_buf: [MAX_RESPONSE_ID_BYTES]u8 = undefined;
    @memcpy(r2_id_buf[0..p_r2.value.id.len], p_r2.value.id);
    const r2_id = r2_id_buf[0..p_r2.value.id.len];

    // input_items validation: 405 on POST, 404 on missing id, 400 on bad order/limit.
    {
        var path_buf: [128]u8 = undefined;
        const p_post = try std.fmt.bufPrint(&path_buf, "/v1/responses/{s}/input_items", .{r2_id});
        const r_405 = try testHttpPostJson(port, p_post, "{}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_405, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try std.testing.expectEqualStrings("GET", extractHeaderValue(r_405, "Allow") orelse "");

        const r_404 = try testHttpExchange(port, "GET /v1/responses/resp_unknown/input_items HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_404, "HTTP/1.1 404 Not Found\r\n"));

        var bad_req_buf: [256]u8 = undefined;
        const bad_ord = try std.fmt.bufPrint(&bad_req_buf, "GET /responses/{s}/input_items?order=bad HTTP/1.1\r\nHost: localhost\r\n\r\n", .{r2_id});
        const r_bad_ord = try testHttpExchange(port, bad_ord, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_bad_ord, "HTTP/1.1 400 Bad Request\r\n"));
    }

    // Verify input_items preserves all 4 items across chain (system, developer, first turn, follow up), asc/desc + limit/after!
    const InputContent = struct { type: []const u8, text: []const u8 };
    const InputItem = struct {
        id: []const u8,
        type: []const u8,
        status: []const u8,
        role: []const u8,
        content: []const InputContent,
    };
    const InputItemsList = struct {
        object: []const u8,
        data: []const InputItem,
        first_id: ?[]const u8 = null,
        last_id: ?[]const u8 = null,
        has_more: bool,
    };

    var get_buf: [256]u8 = undefined;
    const req_asc = try std.fmt.bufPrint(&get_buf, "GET /v1/responses/{s}/input_items?order=asc HTTP/1.1\r\nHost: localhost\r\n\r\n", .{r2_id});
    const r_asc = try testHttpExchange(port, req_asc, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_asc, "HTTP/1.1 200 OK\r\n"));
    const p_asc = try std.json.parseFromSlice(InputItemsList, gpa, extractHttpBody(r_asc).?, .{});
    defer p_asc.deinit();
    try std.testing.expectEqualStrings("list", p_asc.value.object);
    try std.testing.expectEqual(@as(usize, 4), p_asc.value.data.len);
    try std.testing.expectEqualStrings("system", p_asc.value.data[0].role);
    try std.testing.expectEqualStrings("be brief", p_asc.value.data[0].content[0].text);
    try std.testing.expectEqualStrings("developer", p_asc.value.data[1].role);
    try std.testing.expectEqualStrings("use json", p_asc.value.data[1].content[0].text);
    try std.testing.expectEqualStrings("user", p_asc.value.data[2].role);
    try std.testing.expectEqualStrings("first turn", p_asc.value.data[2].content[0].text);
    try std.testing.expectEqualStrings("user", p_asc.value.data[3].role);
    try std.testing.expectEqualStrings("follow up", p_asc.value.data[3].content[0].text);
    try std.testing.expect(!p_asc.value.has_more);

    // Default desc order + limit=2 + after cursor pagination.
    const req_desc = try std.fmt.bufPrint(&get_buf, "GET /responses/{s}/input_items?limit=2 HTTP/1.1\r\nHost: localhost\r\n\r\n", .{r2_id});
    const r_desc = try testHttpExchange(port, req_desc, &resp_buf);
    const p_desc = try std.json.parseFromSlice(InputItemsList, gpa, extractHttpBody(r_desc).?, .{});
    defer p_desc.deinit();
    try std.testing.expectEqual(@as(usize, 2), p_desc.value.data.len);
    try std.testing.expectEqualStrings("follow up", p_desc.value.data[0].content[0].text);
    try std.testing.expectEqualStrings("first turn", p_desc.value.data[1].content[0].text);
    try std.testing.expect(p_desc.value.has_more);
    var last_item_id_buf: [48]u8 = undefined;
    @memcpy(last_item_id_buf[0..p_desc.value.last_id.?.len], p_desc.value.last_id.?);
    const last_item_id = last_item_id_buf[0..p_desc.value.last_id.?.len];

    const req_p2 = try std.fmt.bufPrint(&get_buf, "GET /v1/responses/{s}/input_items?order=desc&limit=2&after={s} HTTP/1.1\r\nHost: localhost\r\n\r\n", .{ r2_id, last_item_id });
    const r_p2 = try testHttpExchange(port, req_p2, &resp_buf);
    const p_p2 = try std.json.parseFromSlice(InputItemsList, gpa, extractHttpBody(r_p2).?, .{});
    defer p_p2.deinit();
    try std.testing.expectEqual(@as(usize, 2), p_p2.value.data.len);
    try std.testing.expectEqualStrings("use json", p_p2.value.data[0].content[0].text);
    try std.testing.expectEqualStrings("be brief", p_p2.value.data[1].content[0].text);
    try std.testing.expect(!p_p2.value.has_more);
}

test "C29 /v1/completions streaming SSE, non-streaming JSON, FIM suffix, token-ID array prompt, and batch_slot_streams" {
    const gpa = std.testing.allocator;
    const mini_tok_json =
        \\{"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"a":2,"b":3,"c":4,"d":5},"merges":[]},"added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true}]}
    ;
    var tok = try tokenizer_mod.Tokenizer.fromHuggingFaceJson(gpa, mini_tok_json);
    defer tok.deinit(gpa);

    const MockState = struct {
        last_prompt_buf: [2048]u8 = undefined,
        last_prompt_len: usize = 0,
        last_ids_buf: [64]u32 = undefined,
        last_ids_len: usize = 0,

        fn generate(ctx_ptr: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            self.last_prompt_len = @min(job.prompt.len, self.last_prompt_buf.len);
            @memcpy(self.last_prompt_buf[0..self.last_prompt_len], job.prompt[0..self.last_prompt_len]);
            if (job.prompt_token_ids) |ids| {
                self.last_ids_len = @min(ids.len, self.last_ids_buf.len);
                @memcpy(self.last_ids_buf[0..self.last_ids_len], ids[0..self.last_ids_len]);
            } else {
                self.last_ids_len = 0;
            }
            _ = stream.setPromptTokens(5);
            if (!stream.emitText("<think>keep</think>", 1)) return;
            if (!stream.emitText("world!", 1)) return;
            stream.finish(.stop, 5);
        }
    };

    // 1. Single-slot Server with custom FimTokens + Tokenizer.
    var mock = MockState{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "qwen3-coder",
        .tokenizer = &tok,
        .fim_tokens = .{
            .prefix = "<PRE>",
            .suffix = "<SUF>",
            .middle = "<MID>",
        },
        .max_conns = 6,
        .max_active_requests = 4,
        .max_media_bytes = 4096,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &mock, .generateFn = MockState.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [4096]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    // 405 on GET /v1/completions.
    {
        const r_405 = try testHttpExchange(port, "GET /v1/completions HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_405, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try std.testing.expectEqualStrings("POST", extractHeaderValue(r_405, "Allow") orelse "");
    }

    // Non-streaming raw prompt (no ChatML wrapping, and literal <think> preserved in text!).
    {
        const r = try testHttpPostJson(
            port,
            "/v1/completions",
            "{\"model\":\"qwen3-coder\",\"prompt\":\"def hi():\",\"logprobs\":3,\"max_tokens\":16,\"stream\":false}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("def hi():", mock.last_prompt_buf[0..mock.last_prompt_len]);
        try std.testing.expect(std.mem.indexOf(u8, mock.last_prompt_buf[0..mock.last_prompt_len], "<|im_start|>") == null);
        const body = extractHttpBody(r).?;
        try expectValidJson(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"object\":\"text_completion\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"id\":\"cmpl-") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"text\":\"<think>keep</think>world!\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"stop\"") != null);
    }

    // Invalid logprobs > 5 -> 400.
    {
        const r_bad = try testHttpPostJson(port, "/completions", "{\"prompt\":\"hi\",\"logprobs\":6}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_bad, "HTTP/1.1 400 Bad Request\r\n"));
    }

    // FIM suffix wrapping + streaming SSE with stream_options.include_usage.
    {
        const r_sse = try testHttpPostJson(
            port,
            "/completions",
            "{\"prompt\":\"fn add(a: i32, \",\"suffix\":\") -> i32 { a + b }\",\"stream\":true,\"stream_options\":{\"include_usage\":true}}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_sse, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("<PRE>fn add(a: i32, <SUF>) -> i32 { a + b }<MID>", mock.last_prompt_buf[0..mock.last_prompt_len]);
        const sse = extractHttpBody(r_sse).?;
        _ = try expectValidSseJsonFrames(sse);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"object\":\"text_completion\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "\"choices\":[],\"usage\":") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "data: [DONE]\n\n") != null);
    }

    // Token-ID array prompt [2, 3, 4] decoded via Tokenizer AND forwarded on InferenceJob.prompt_token_ids.
    {
        const r_ids = try testHttpPostJson(
            port,
            "/v1/completions",
            "{\"prompt\":[2,3,4],\"stream\":false}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_ids, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualSlices(u32, &.{ 2, 3, 4 }, mock.last_ids_buf[0..mock.last_ids_len]);
        try std.testing.expectEqualStrings("abc", mock.last_prompt_buf[0..mock.last_prompt_len]);
    }

    // 2. Continuous-batching `batch_slot_streams` path for .completions (default FimTokens + token_ids without tokenizer)!
    {
        const BatchMock = struct {
            saw_fim: bool = false,
            saw_ids: bool = false,

            fn tokenize(ctx_ptr: *anyopaque, job: *const InferenceJob, out_tokens: []u32) batch_sched.BackendError!usize {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (job.prompt_token_ids) |ids| {
                    self.saw_ids = std.mem.eql(u32, ids, &.{ 7, 8, 9 });
                    @memcpy(out_tokens[0..ids.len], ids);
                    return ids.len;
                }
                if (std.mem.eql(u8, job.prompt, "<|fim_prefix|>x<|fim_suffix|>z<|fim_middle|>")) {
                    self.saw_fim = true;
                }
                out_tokens[0] = 1;
                out_tokens[1] = 2;
                return 2;
            }
            fn detokenize(_: *anyopaque, tok_id: u32, out_bytes: []u8) []const u8 {
                if (tok_id == 10) return out_bytes[0..0];
                @memcpy(out_bytes[0..1], "y");
                return out_bytes[0..1];
            }
            fn lookupPrefix(_: *anyopaque, _: u16, _: []const u32) batch_sched.PrefixLookupResult {
                return .{};
            }
            fn prefillSlot(_: *anyopaque, chunk: *const batch_sched.PrefillChunkView) batch_sched.BackendError!batch_sched.PrefillResult {
                if (!chunk.is_final_chunk) return .{};
                return .{ .first_token = 11 };
            }
            fn stepDecodeBatch(_: *anyopaque, view: *const batch_sched.BatchStepView, out: []u32) batch_sched.BackendError!void {
                for (0..view.batchSize()) |i| {
                    out[i] = 10;
                }
            }
            fn releaseSlot(_: *anyopaque, _: u16, _: u64) void {}
        };
        var bmock = BatchMock{};
        const srv_b = try Server.init(gpa, .{
            .port = 0,
            .max_conns = 4,
            .max_active_requests = 4,
            .max_media_bytes = 4096,
            .apply_qos = false,
        });
        defer srv_b.deinit(gpa);
        try srv_b.startBatched(.{
            .ctx = &bmock,
            .tokenizeFn = BatchMock.tokenize,
            .detokenizeFn = BatchMock.detokenize,
            .backend = .{
                .ctx = &bmock,
                .lookupPrefixFn = BatchMock.lookupPrefix,
                .prefillSlotFn = BatchMock.prefillSlot,
                .stepDecodeBatchFn = BatchMock.stepDecodeBatch,
                .releaseSlotFn = BatchMock.releaseSlot,
            },
            .eos_token_ids = .{ 10, 0, 0, 0 },
            .eos_token_count = 1,
        });
        defer srv_b.stop();

        const r_b1 = try testHttpPostJson(srv_b.boundPort(), "/v1/completions", "{\"prompt\":\"x\",\"suffix\":\"z\",\"stream\":true}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_b1, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(bmock.saw_fim);
        try std.testing.expect(std.mem.indexOf(u8, r_b1, "\"object\":\"text_completion\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_b1, "\"text\":\"y\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_b1, "data: [DONE]\n\n") != null);

        const r_b2 = try testHttpPostJson(srv_b.boundPort(), "/completions", "{\"prompt\":[7,8,9],\"stream\":false}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_b2, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(bmock.saw_ids);
    }
}

test "C29 unauthenticated OPTIONS CORS preflight, CORS headers across JSON/SSE/HTTPS, base64 multimodal media ingress, and zero hot-path mallocs" {
    const gpa = std.testing.allocator;
    const mini_tok_json =
        \\{"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"a":2,"b":3,"c":4,"d":5,"e":6,"f":7,"g":8,"h":9,"i":10,"j":11,"k":12,"l":13,"m":14,"n":15,"o":16,"p":17,"q":18,"r":19,"s":20,"t":21,"u":22,"v":23,"w":24,"x":25,"y":26,"z":27," ":28,"\n":29},"merges":[]},"added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true}]}
    ;
    var tok = try tokenizer_mod.Tokenizer.fromHuggingFaceJson(gpa, mini_tok_json);
    defer tok.deinit(gpa);

    const MediaMock = struct {
        count: u8 = 0,
        kinds: [MAX_MEDIA_ITEMS_PER_REQUEST]MediaKind = undefined,
        mimes: [MAX_MEDIA_ITEMS_PER_REQUEST][32]u8 = undefined,
        mime_lens: [MAX_MEDIA_ITEMS_PER_REQUEST]u8 = @splat(0),
        data_buf: [MAX_MEDIA_ITEMS_PER_REQUEST][64]u8 = undefined,
        data_lens: [MAX_MEDIA_ITEMS_PER_REQUEST]usize = @splat(0),
        saw_image_tag: bool = false,
        saw_video_tag: bool = false,

        fn generate(ctx_ptr: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const items = job.mediaSlice();
            self.count = @intCast(items.len);
            for (items, 0..) |m, idx| {
                self.kinds[idx] = m.kind;
                const ms = m.mimeSlice();
                self.mime_lens[idx] = @intCast(ms.len);
                @memcpy(self.mimes[idx][0..ms.len], ms);
                const take = @min(m.data.len, self.data_buf[idx].len);
                self.data_lens[idx] = take;
                @memcpy(self.data_buf[idx][0..take], m.data[0..take]);
            }
            self.saw_image_tag = std.mem.indexOf(u8, job.prompt, "<|image_pad|>") != null;
            self.saw_video_tag = std.mem.indexOf(u8, job.prompt, "<|video_pad|>") != null;
            _ = stream.setPromptTokens(4);
            if (!stream.emitText("mm-ok", 1)) return;
            stream.finish(.stop, 4);
        }
    };

    var mm = MediaMock{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "qwen3-vl",
        .api_key = "sk-cors-test",
        .cors_allow_origin = "https://ui.local",
        .tokenizer = &tok,
        .max_conns = 6,
        .max_active_requests = 4,
        .max_media_bytes = 64,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &mm, .generateFn = MediaMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [8192]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    // 1. Unauthenticated OPTIONS preflight on known routes -> 204 No Content with full CORS headers.
    {
        const r_opt = try testHttpExchange(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_opt, "HTTP/1.1 204 No Content\r\n"));
        try std.testing.expectEqualStrings("0", extractHeaderValue(r_opt, "Content-Length") orelse "");
        try std.testing.expectEqualStrings("https://ui.local", extractHeaderValue(r_opt, "Access-Control-Allow-Origin") orelse "");
        try std.testing.expectEqualStrings("GET, POST, DELETE, OPTIONS", extractHeaderValue(r_opt, "Access-Control-Allow-Methods") orelse "");
        try std.testing.expect(std.mem.indexOf(u8, extractHeaderValue(r_opt, "Access-Control-Allow-Headers") orelse "", "anthropic-version") != null);
        try std.testing.expectEqualStrings("86400", extractHeaderValue(r_opt, "Access-Control-Max-Age") orelse "");

        const r_opt_pf = try testHttpExchange(port, "OPTIONS /completions HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_opt_pf, "HTTP/1.1 204 No Content\r\n"));
    }

    // 2. CORS headers injected on 401 error, 200 JSON, and SSE 200 OK headers.
    {
        const r_401 = try testHttpExchange(port, "GET /models HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_401, "HTTP/1.1 401 Unauthorized\r\n"));
        try std.testing.expectEqualStrings("https://ui.local", extractHeaderValue(r_401, "Access-Control-Allow-Origin") orelse "");
        try std.testing.expectEqualStrings("x-request-id, Content-Type", extractHeaderValue(r_401, "Access-Control-Expose-Headers") orelse "");

        const r_200 = try testHttpExchange(port, "GET /models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-cors-test\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_200, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("https://ui.local", extractHeaderValue(r_200, "Access-Control-Allow-Origin") orelse "");

        const r_sse = try testHttpPostJsonWithHeaders(
            port,
            "/v1/completions",
            "Authorization: Bearer sk-cors-test\r\n",
            "{\"prompt\":\"a\",\"stream\":true}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_sse, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqualStrings("https://ui.local", extractHeaderValue(r_sse, "Access-Control-Allow-Origin") orelse "");
    }

    // 3. Base64 media extraction across Chat Completions (image_url + video_url), Responses (input_image), Messages (source.base64).
    const auth_hdr = "Authorization: Bearer sk-cors-test\r\n";
    {
        // Standard base64 "PNG!" -> UExH is "PLG", "iVBORw0K" = \x89PNG\r\n ; use exact bytes "PNG_OK" = "UE5HX09L", "MP4_OK" = "TVA0X09L" (URL-safe + whitespace!).
        const chat_mm =
            \\{"messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,UE5H\nX09L"}},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,TVA0X09L"}}]}]}
        ;
        const r_cmm = try testHttpPostJsonWithHeaders(port, "/v1/chat/completions", auth_hdr, chat_mm, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_cmm, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(u8, 2), mm.count);
        try std.testing.expectEqual(MediaKind.image, mm.kinds[0]);
        try std.testing.expectEqualStrings("image/png", mm.mimes[0][0..mm.mime_lens[0]]);
        try std.testing.expectEqualStrings("PNG_OK", mm.data_buf[0][0..mm.data_lens[0]]);
        try std.testing.expectEqual(MediaKind.video, mm.kinds[1]);
        try std.testing.expectEqualStrings("video/mp4", mm.mimes[1][0..mm.mime_lens[1]]);
        try std.testing.expectEqualStrings("MP4_OK", mm.data_buf[1][0..mm.data_lens[1]]);
        try std.testing.expect(mm.saw_image_tag);
        try std.testing.expect(mm.saw_video_tag);

        // OpenAI /v1/responses input_image with URL-safe base64 ("-_8=" -> 0xfb 0xff).
        const resp_mm =
            \\{"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/webp;base64,-_8"}]}]}
        ;
        const r_rmm = try testHttpPostJsonWithHeaders(port, "/v1/responses", auth_hdr, resp_mm, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_rmm, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(u8, 1), mm.count);
        try std.testing.expectEqual(MediaKind.image, mm.kinds[0]);
        try std.testing.expectEqualStrings("image/webp", mm.mimes[0][0..mm.mime_lens[0]]);
        try std.testing.expectEqualSlices(u8, &.{ 0xfb, 0xff }, mm.data_buf[0][0..mm.data_lens[0]]);

        // Anthropic /v1/messages source.type=base64.
        const msg_mm =
            \\{"max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"SlBFRw=="}},{"type":"text","text":"hi"}]}]}
        ;
        const r_mmm = try testHttpPostJsonWithHeaders(port, "/v1/messages", auth_hdr, msg_mm, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_mmm, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(u8, 1), mm.count);
        try std.testing.expectEqualStrings("image/jpeg", mm.mimes[0][0..mm.mime_lens[0]]);
        try std.testing.expectEqualStrings("JPEG", mm.data_buf[0][0..mm.data_lens[0]]);
    }

    // 4. Reject remote URLs (400), invalid base64 (400), >4 items (400), and >max_media_bytes (413).
    {
        const remote_body =
            \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}
        ;
        const r_rem = try testHttpPostJsonWithHeaders(port, "/v1/chat/completions", auth_hdr, remote_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_rem, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_rem, "remote media URLs are not supported; provide base64 data") != null);

        const bad_b64_body =
            \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,@@@!"}}]}]}
        ;
        const r_b64 = try testHttpPostJsonWithHeaders(port, "/v1/chat/completions", auth_hdr, bad_b64_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_b64, "HTTP/1.1 400 Bad Request\r\n"));

        const five_items =
            \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}},{"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}},{"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}},{"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}},{"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}}]}]}
        ;
        const r_5 = try testHttpPostJsonWithHeaders(port, "/v1/chat/completions", auth_hdr, five_items, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_5, "HTTP/1.1 400 Bad Request\r\n"));

        // 72 decoded bytes (`QUFB...` 96 chars) > max_media_bytes (64) -> 413 Payload Too Large!
        const big_b64 = "QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFB";
        var big_body_buf: [512]u8 = undefined;
        const big_body = try std.fmt.bufPrint(
            &big_body_buf,
            "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,{s}\"}}}}]}}]}}",
            .{big_b64},
        );
        const r_413 = try testHttpPostJsonWithHeaders(port, "/v1/chat/completions", auth_hdr, big_body, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_413, "HTTP/1.1 413 Payload Too Large\r\n"));
    }

    // 5. Zero hot-path heap allocations (`malloc_zone_statistics`) across all new C29 routes!
    {
        const warm_chat_mm =
            \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,UE5HX09L"}}]}]}
        ;
        const r_resp_seed = try testHttpPostJsonWithHeaders(port, "/responses", auth_hdr, "{\"input\":\"seed item\"}", &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_resp_seed, "HTTP/1.1 200 OK\r\n"));
        const RespId = struct { id: []const u8 };
        const rid = try std.json.parseFromSlice(RespId, gpa, extractHttpBody(r_resp_seed).?, .{ .ignore_unknown_fields = true });
        defer rid.deinit();
        var rid_buf: [MAX_RESPONSE_ID_BYTES]u8 = undefined;
        @memcpy(rid_buf[0..rid.value.id.len], rid.value.id);
        const rid_slice = rid_buf[0..rid.value.id.len];

        var items_req_buf: [256]u8 = undefined;
        const items_req = try std.fmt.bufPrint(&items_req_buf, "GET /responses/{s}/input_items HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-cors-test\r\n\r\n", .{rid_slice});

        // Warm up every C29 route first.
        _ = try testHttpExchange(port, "OPTIONS /completions HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        _ = try testHttpExchange(port, "GET /models?limit=1 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-cors-test\r\n\r\n", &resp_buf);
        _ = try testHttpPostJsonWithHeaders(port, "/responses/input_tokens", auth_hdr, "{\"input\":\"abc\"}", &req_buf, &resp_buf);
        _ = try testHttpExchange(port, items_req, &resp_buf);
        _ = try testHttpPostJsonWithHeaders(port, "/completions", auth_hdr, "{\"prompt\":\"a\",\"suffix\":\"b\",\"stream\":false}", &req_buf, &resp_buf);
        _ = try testHttpPostJsonWithHeaders(port, "/v1/chat/completions", auth_hdr, warm_chat_mm, &req_buf, &resp_buf);

        while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
            sleepNs(500_000);
        }

        var m_before: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_before);

        for (0..4) |_| {
            const ro = try testHttpExchange(port, "OPTIONS /completions HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, ro, "HTTP/1.1 204 No Content\r\n"));
            const rm = try testHttpExchange(port, "GET /models?limit=1 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-cors-test\r\n\r\n", &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rm, "HTTP/1.1 200 OK\r\n"));
            const rit = try testHttpPostJsonWithHeaders(port, "/responses/input_tokens", auth_hdr, "{\"input\":\"abc\"}", &req_buf, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rit, "HTTP/1.1 200 OK\r\n"));
            const rii = try testHttpExchange(port, items_req, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rii, "HTTP/1.1 200 OK\r\n"));
            const rcm = try testHttpPostJsonWithHeaders(port, "/completions", auth_hdr, "{\"prompt\":\"a\",\"suffix\":\"b\",\"stream\":false}", &req_buf, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rcm, "HTTP/1.1 200 OK\r\n"));
            const rmm = try testHttpPostJsonWithHeaders(port, "/v1/chat/completions", auth_hdr, warm_chat_mm, &req_buf, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, rmm, "HTTP/1.1 200 OK\r\n"));
        }

        while (srv.stats().active_conns > 0 or srv.stats().active_requests > 0) {
            sleepNs(500_000);
        }

        var m_after: MallocStatistics = std.mem.zeroes(MallocStatistics);
        malloc_zone_statistics(null, &m_after);
        try std.testing.expect(m_after.blocks_in_use <= m_before.blocks_in_use);
        try std.testing.expect(m_after.size_in_use <= m_before.size_in_use);
    }

    // 6. CORS disabled (`cors_allow_origin: null`) + HTTPS TLS 1.3 CORS verification.
    {
        const srv_nocors = try Server.init(gpa, .{
            .port = 0,
            .cors_allow_origin = null,
            .max_conns = 2,
            .max_active_requests = 1,
            .max_media_bytes = 1024,
            .apply_qos = false,
        });
        defer srv_nocors.deinit(gpa);
        try srv_nocors.start(.{ .ctx = &mm, .generateFn = MediaMock.generate });
        defer srv_nocors.stop();

        const r_nc = try testHttpExchange(srv_nocors.boundPort(), "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_nc, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(?[]const u8, null), extractHeaderValue(r_nc, "Access-Control-Allow-Origin"));

        // HTTPS TLS 1.3 OPTIONS preflight + CORS header check.
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var threaded_io: std.Io.Threaded = .init(gpa, .{});
        defer threaded_io.deinit();
        const io = threaded_io.io();
        const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer gpa.free(dir);
        const ec_key = try std.fmt.allocPrint(gpa, "{s}/c29.key.pem", .{dir});
        defer gpa.free(ec_key);
        const ec_cert = try std.fmt.allocPrint(gpa, "{s}/c29.cert.pem", .{dir});
        defer gpa.free(ec_cert);
        try testRunCmdChecked(gpa, io, &.{
            "/usr/bin/openssl", "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", ec_key,
        });
        try testRunCmdChecked(gpa, io, &.{
            "/usr/bin/openssl", "req", "-x509", "-new", "-key", ec_key, "-subj", "/CN=127.0.0.1", "-days", "1", "-out", ec_cert,
        });
        const cert_bytes = try std.Io.Dir.cwd().readFileAlloc(io, ec_cert, gpa, .limited(64 * 1024));
        defer gpa.free(cert_bytes);
        const key_bytes = try std.Io.Dir.cwd().readFileAlloc(io, ec_key, gpa, .limited(64 * 1024));
        defer gpa.free(key_bytes);

        const srv_tls = try Server.init(gpa, .{
            .port = 0,
            .api_key = "sk-tls-c29",
            .cors_allow_origin = "*",
            .tls = .{ .cert_bytes = cert_bytes, .key_bytes = key_bytes },
            .max_conns = 4,
            .max_active_requests = 2,
            .max_media_bytes = 1024,
            .apply_qos = false,
        });
        defer srv_tls.deinit(gpa);
        try srv_tls.start(.{ .ctx = &mm, .generateFn = MediaMock.generate });
        defer srv_tls.stop();

        const r_tls_opt = try testTlsHttpExchange(
            srv_tls.boundPort(),
            tls_mod.TLS_VERSION_1_3,
            tls_mod.TLS_VERSION_1_3,
            "OPTIONS /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_tls_opt.resp, "HTTP/1.1 204 No Content\r\n"));
        try std.testing.expectEqualStrings("*", extractHeaderValue(r_tls_opt.resp, "Access-Control-Allow-Origin") orelse "");
    }
}

test "F1 & L4 overflow-free decodeChunkedInPlace, 413 oversized chunks, and strict HTTP number/TE parsing" {
    // 1. Appendix A.1 standalone `decodeChunkedInPlace` overflow and 413 checks.
    {
        var b1: [4096]u8 = undefined;
        const s1 = "fffffffffffffffe\r\n0\r\n\r\n";
        @memcpy(b1[0..s1.len], s1);
        try std.testing.expectError(error.PayloadTooLarge, decodeChunkedInPlace(b1[0..s1.len], b1.len));

        var b2: [4096]u8 = undefined;
        const s2 = "ffffffffffffffff\r\n0\r\n\r\n";
        @memcpy(b2[0..s2.len], s2);
        try std.testing.expectError(error.PayloadTooLarge, decodeChunkedInPlace(b2[0..s2.len], b2.len));

        var b3: [4096]u8 = undefined;
        const s3 = "2000\r\nabcd"; // chunk_len (8192) > rx_buf.len (4096)
        @memcpy(b3[0..s3.len], s3);
        try std.testing.expectError(error.PayloadTooLarge, decodeChunkedInPlace(b3[0..s3.len], b3.len));

        var b4: [4096]u8 = undefined;
        const s4 = "100000\r\npartial_unterminated";
        @memcpy(b4[0..s4.len], s4);
        try std.testing.expectError(error.PayloadTooLarge, decodeChunkedInPlace(b4[0..s4.len], b4.len));

        // Cumulative chunk size exceeding max_body_bytes (64): 40 + 40 = 80 > 64 -> 413!
        var b5: [128]u8 = undefined;
        const s5 = "28\r\n0123456789012345678901234567890123456789\r\n28\r\n";
        @memcpy(b5[0..s5.len], s5);
        try std.testing.expectError(error.PayloadTooLarge, decodeChunkedInPlace(b5[0..s5.len], 64));

        // Incomplete chunk within bounds returns `.incomplete` rather than erroring.
        var b6: [128]u8 = undefined;
        const s6 = "10\r\nhello";
        @memcpy(b6[0..s6.len], s6);
        const st6 = try decodeChunkedInPlace(b6[0..s6.len], b6.len);
        try std.testing.expect(st6 == .incomplete);
    }

    // 2. Appendix A.2 strict decimal/hex parsers and Transfer-Encoding exact match.
    {
        try std.testing.expectError(error.InvalidSyntax, parseStrictDecimalUsize(""));
        try std.testing.expectError(error.InvalidSyntax, parseStrictDecimalUsize("+5"));
        try std.testing.expectError(error.InvalidSyntax, parseStrictDecimalUsize("-0"));
        try std.testing.expectError(error.InvalidSyntax, parseStrictDecimalUsize("1_0"));
        try std.testing.expectError(error.InvalidSyntax, parseStrictDecimalUsize("0x10"));
        try std.testing.expectEqual(@as(usize, 42), try parseStrictDecimalUsize("42"));

        try std.testing.expectError(error.InvalidSyntax, parseStrictHexUsize(""));
        try std.testing.expectError(error.InvalidSyntax, parseStrictHexUsize("+a"));
        try std.testing.expectError(error.InvalidSyntax, parseStrictHexUsize("-1"));
        try std.testing.expectError(error.InvalidSyntax, parseStrictHexUsize("a_b"));
        try std.testing.expectError(error.InvalidSyntax, parseStrictHexUsize("0x10"));
        try std.testing.expectEqual(@as(usize, 0x1aF), try parseStrictHexUsize("1aF"));

        try std.testing.expectError(
            error.BadRequest,
            parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip, chunked\r\n\r\n"),
        );
        try std.testing.expectError(
            error.BadRequest,
            parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: +5\r\n\r\nhello"),
        );
        try std.testing.expectError(
            error.BadRequest,
            parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1_0\r\n\r\n0123456789"),
        );
        const ok_te = try parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: Chunked\r\n\r\n");
        try std.testing.expect(ok_te.chunked);
    }

    // 3. Live server wire checks for F1 (413) & L4 (400).
    const Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(1);
            _ = stream.emitTokenBytes("ok");
            stream.finish(.stop, 1);
        }
    };
    var dummy: u8 = 0;
    const srv = try Server.init(std.testing.allocator, .{
        .port = 0,
        .max_request_bytes = 2048,
        .max_conns = 4,
        .max_active_requests = 2,
        .apply_qos = false,
    });
    defer srv.deinit(std.testing.allocator);
    try srv.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var resp_buf: [4096]u8 = undefined;

    const r_overflow_fe = try testHttpExchange(
        port,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\nfffffffffffffffe\r\n0\r\n\r\n",
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r_overflow_fe, "HTTP/1.1 413 Payload Too Large\r\n"));

    const r_overflow_ff = try testHttpExchange(
        port,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n0\r\n\r\n",
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r_overflow_ff, "HTTP/1.1 413 Payload Too Large\r\n"));

    const r_huge_chunk = try testHttpExchange(
        port,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n1000\r\npartial",
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r_huge_chunk, "HTTP/1.1 413 Payload Too Large\r\n"));

    const r_bad_te = try testHttpExchange(
        port,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n",
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r_bad_te, "HTTP/1.1 400 Bad Request\r\n"));

    const r_bad_chunk_hex = try testHttpExchange(
        port,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n",
        &resp_buf,
    );
    try std.testing.expect(std.mem.startsWith(u8, r_bad_chunk_hex, "HTTP/1.1 400 Bad Request\r\n"));
}

test "F2 & L3 default CORS null, public-bind guard, Host DNS-rebinding rejection, early auth before 100-continue, header timeout, and peer cap" {
    const gpa = std.testing.allocator;
    const Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(2);
            _ = stream.emitTokenBytes("ok");
            stream.finish(.stop, 2);
        }
    };
    var dummy: u8 = 0;

    // 1. Default `ServerConfig` disables CORS (`cors_allow_origin == null`) and rejects non-loopback unauthenticated bind.
    const def_cfg = ServerConfig{};
    try std.testing.expect(def_cfg.cors_allow_origin == null);
    try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
        .host = .{ 0, 0, 0, 0 },
        .port = 0,
        .apply_qos = false,
    }));
    try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
        .host = .{ 192, 168, 1, 50 },
        .port = 0,
        .apply_qos = false,
    }));

    // Explicit override `allow_unauthenticated_public_bind = true` permits bind.
    {
        const pub_srv = try Server.init(gpa, .{
            .host = .{ 0, 0, 0, 0 },
            .port = 0,
            .allow_unauthenticated_public_bind = true,
            .max_conns = 2,
            .max_active_requests = 1,
            .apply_qos = false,
        });
        pub_srv.deinit(gpa);
    }

    // 2. Host validation & default-off CORS on TCP + unrestricted Host on AF_UNIX + header_read_timeout_ms.
    var uds_buf: [128]u8 = undefined;
    var uw = FixedWriter.init(&uds_buf);
    try uw.print("/tmp/aminfer_f2_l3_{d}.sock", .{std.c.getpid()});
    const uds_path = uw.written();

    const srv = try Server.init(gpa, .{
        .port = 0,
        .unix_socket_path = uds_path,
        .header_read_timeout_ms = 50,
        .http_read_timeout_ms = 5_000,
        .max_conns = 6,
        .max_active_requests = 2,
        .max_conns_per_peer = 2,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var resp_buf: [4096]u8 = undefined;

    // Default CORS is disabled.
    const r_def = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost:8080\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_def, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractHeaderValue(r_def, "Access-Control-Allow-Origin"));

    // Loopback Host variants allowed (`localhost`, `127.0.0.1`, `[::1]`, `0.0.0.0`).
    for ([_][]const u8{ "localhost", "127.0.0.1:8080", "[::1]:8080", "0.0.0.0" }) |h| {
        var req: [256]u8 = undefined;
        var rw = FixedWriter.init(&req);
        try rw.print("GET /health HTTP/1.1\r\nHost: {s}\r\n\r\n", .{h});
        const rh = try testHttpExchange(port, rw.written(), &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, rh, "HTTP/1.1 200 OK\r\n"));
    }

    // Foreign Host rejected with 403 against DNS rebinding; malformed/missing Host rejected with 400.
    const r_evil = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: evil.com\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_evil, "HTTP/1.1 403 Forbidden\r\n"));
    const r_sub = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost.evil.com:8080\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_sub, "HTTP/1.1 403 Forbidden\r\n"));
    const r_nohost = try testHttpExchange(port, "GET /health HTTP/1.1\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_nohost, "HTTP/1.1 400 Bad Request\r\n"));

    // AF_UNIX IPC allows arbitrary Host header even without api_key.
    const r_unix = try testUnixExchange(uds_path, "GET /health HTTP/1.1\r\nHost: local-ipc\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_unix, "HTTP/1.1 200 OK\r\n"));

    // Short header_read_timeout_ms (50 ms) fires 408 promptly even though http_read_timeout_ms = 5000 ms!
    {
        const t0 = monotonicNowNs();
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);
        try testSendAll(fd, "GET /health HTTP/1.1\r\nHost: localhost\r\n");
        const r_to = try testRecvAll(fd, &resp_buf);
        const elapsed_ms = (monotonicNowNs() -| t0) / std.time.ns_per_ms;
        try std.testing.expect(std.mem.startsWith(u8, r_to, "HTTP/1.1 408 Request Timeout\r\n"));
        try std.testing.expect(elapsed_ms < 1000);
    }

    // Per-peer cap ignores loopback (127.0.0.1) and caps non-loopback IPv4 peers at `max_conns_per_peer` (2).
    {
        srv.slots[0].state = .reading_request;
        srv.slots[0].peer_ipv4 = .{ 10, 20, 30, 40 };
        srv.slots[1].state = .reading_request;
        srv.slots[1].peer_ipv4 = .{ 10, 20, 30, 40 };
        defer {
            srv.slots[0].state = .free;
            srv.slots[0].peer_ipv4 = null;
            srv.slots[1].state = .free;
            srv.slots[1].peer_ipv4 = null;
        }
        try std.testing.expect(!kqueue_server.internal.shouldRejectPeerLimit(srv, .{ 127, 0, 0, 1 }));
        try std.testing.expect(kqueue_server.internal.shouldRejectPeerLimit(srv, .{ 10, 20, 30, 40 }));
        try std.testing.expect(!kqueue_server.internal.shouldRejectPeerLimit(srv, .{ 10, 20, 30, 41 }));
    }

    // 3. `allow_any_host = true` bypasses Host check, and early `--api-key` auth rejects BEFORE `100 Continue` & body buffering.
    const auth_srv = try Server.init(gpa, .{
        .port = 0,
        .api_key = "sk-early-auth",
        .allow_any_host = true,
        .max_conns = 4,
        .max_active_requests = 2,
        .apply_qos = false,
    });
    defer auth_srv.deinit(gpa);
    try auth_srv.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
    defer auth_srv.stop();

    {
        // Send ONLY headers with Expect: 100-continue + huge Content-Length (32768) and NO body and NO API key!
        // Server must reject immediately with 401 without waiting for body and without emitting 100 Continue.
        const fd = try testConnectLoopback(auth_srv.boundPort());
        defer _ = std.c.close(fd);
        try testSendAll(
            fd,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: evil.example\r\nExpect: 100-continue\r\nContent-Length: 32768\r\n\r\n",
        );
        const r_401 = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_401, "HTTP/1.1 401 Unauthorized\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_401, "100 Continue") == null);
    }
    {
        // With valid API key + Expect: 100-continue, server sends 100 Continue then accepts the body and replies 200 OK.
        const fd = try testConnectLoopback(auth_srv.boundPort());
        defer _ = std.c.close(fd);
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}";
        var hbuf: [256]u8 = undefined;
        var hw = FixedWriter.init(&hbuf);
        try hw.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: custom.local\r\nAuthorization: Bearer sk-early-auth\r\nExpect: 100-continue\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{body.len},
        );
        try testSendAll(fd, hw.written());
        var cont_buf: [64]u8 = undefined;
        var got: usize = 0;
        while (got < STATIC_100_CONTINUE.len) {
            const n = std.c.recv(fd, cont_buf[got..].ptr, cont_buf.len - got, 0);
            try std.testing.expect(n > 0);
            got += @intCast(n);
        }
        try std.testing.expectEqualStrings(STATIC_100_CONTINUE, cont_buf[0..STATIC_100_CONTINUE.len]);
        try testSendAll(fd, body);
        const r_ok = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_ok, "HTTP/1.1 200 OK\r\n"));
    }
}

test "F6 keep-alive slot waits for worker_active via .draining_worker on early stop-sequence completion without slot clobber" {
    const gpa = std.testing.allocator;
    const SlowTailMock = struct {
        req_count: std.atomic.Value(u32) = .init(0),
        req1_still_reading_prompt: std.atomic.Value(bool) = .init(false),
        saw_clobbered_prompt: std.atomic.Value(bool) = .init(false),

        fn generate(ctx_ptr: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const n = self.req_count.fetchAdd(1, .acq_rel) + 1;
            if (n == 1) {
                const had_first = std.mem.indexOf(u8, job.prompt, "FIRST_REQ") != null;
                _ = stream.setPromptTokens(4);
                _ = stream.emitTokenBytes("prefix STOP_NOW tail");
                // Deliberately hold worker_active == true AFTER stop sequence triggers early completion on kqueue,
                // then re-read job.prompt & job.rng to verify Request #2 did NOT clobber the slot!
                self.req1_still_reading_prompt.store(true, .release);
                sleepNs(25 * std.time.ns_per_ms);
                const still_first = std.mem.indexOf(u8, job.prompt, "FIRST_REQ") != null;
                const has_second = std.mem.indexOf(u8, job.prompt, "SECOND_REQ") != null;
                if (!had_first or !still_first or has_second) {
                    self.saw_clobbered_prompt.store(true, .release);
                }
                _ = job.rng.nextU64();
                stream.finish(.stop, 4);
            } else {
                _ = stream.setPromptTokens(4);
                _ = stream.emitTokenBytes("second_ok");
                stream.finish(.stop, 4);
            }
        }
    };

    var mock = SlowTailMock{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .max_conns = 2,
        .max_active_requests = 1,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &mock, .generateFn = SlowTailMock.generate });
    defer srv.stop();

    const fd = try testConnectLoopback(srv.boundPort());
    defer _ = std.c.close(fd);

    const b1 = "{\"messages\":[{\"role\":\"user\",\"content\":\"FIRST_REQ\"}],\"stop\":[\"STOP_NOW\"],\"stream\":false}";
    const b2 = "{\"messages\":[{\"role\":\"user\",\"content\":\"SECOND_REQ\"}],\"stream\":false}";
    var req_buf: [1024]u8 = undefined;
    var w = FixedWriter.init(&req_buf);
    try w.print(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: keep-alive\r\n\r\n{s}" ++
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ b1.len, b1, b2.len, b2 },
    );
    try testSendAll(fd, w.written());

    var resp_buf: [16384]u8 = undefined;
    const r1 = try testRecvOneHttpResponse(fd, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, r1, "\"content\":\"prefix \"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1, "STOP_NOW") == null);

    const r2 = try testRecvOneHttpResponse(fd, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, r2, "\"content\":\"second_ok\"") != null);
    try std.testing.expect(!mock.saw_clobbered_prompt.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), mock.req_count.load(.acquire));
}

test "F7 /v1/embeddings and /v1/rerank offload onto worker thread without kqueue model_mutex deadlock" {
    const gpa = std.testing.allocator;
    const SharedModelMock = struct {
        model_mutex: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        entered_gen: std.atomic.Value(bool) = .init(false),
        release_gen: std.atomic.Value(bool) = .init(false),
        embed_on_worker: std.atomic.Value(bool) = .init(false),
        rerank_on_worker: std.atomic.Value(bool) = .init(false),
        worker_tid: std.atomic.Value(usize) = .init(0),

        fn generate(ctx_ptr: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            self.worker_tid.store(@intFromPtr(std.c.pthread_self()), .release);
            _ = std.c.pthread_mutex_lock(&self.model_mutex);
            defer _ = std.c.pthread_mutex_unlock(&self.model_mutex);

            _ = stream.setPromptTokens(2);
            self.entered_gen.store(true, .release);
            // Hold model_mutex until cancelled by client disconnect or release flag.
            while (!self.release_gen.load(.acquire) and !stream.isCancelled()) {
                sleepNs(1_000_000);
            }
            if (stream.isCancelled()) return;
            _ = stream.emitTokenBytes("done");
            stream.finish(.stop, 2);
        }

        fn embed(ctx_ptr: *anyopaque, req: *const EmbedRequest, out_vectors: []f32) anyerror!EmbedResult {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            _ = std.c.pthread_mutex_lock(&self.model_mutex);
            defer _ = std.c.pthread_mutex_unlock(&self.model_mutex);
            const tid: usize = @intFromPtr(std.c.pthread_self());
            if (tid == self.worker_tid.load(.acquire)) {
                self.embed_on_worker.store(true, .release);
            }
            const dim: usize = if (req.dimensions) |d| @intCast(d) else 2;
            for (0..req.input_count) |i| {
                for (0..dim) |j| out_vectors[i * dim + j] = 0.5;
            }
            return .{ .dim = dim, .prompt_tokens = 3 };
        }

        fn rerank(ctx_ptr: *anyopaque, req: *const RerankRequest, out_items: []RerankItem) anyerror!RerankResult {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            _ = std.c.pthread_mutex_lock(&self.model_mutex);
            defer _ = std.c.pthread_mutex_unlock(&self.model_mutex);
            const tid: usize = @intFromPtr(std.c.pthread_self());
            if (tid == self.worker_tid.load(.acquire)) {
                self.rerank_on_worker.store(true, .release);
            }
            for (0..req.document_count) |i| {
                out_items[i] = .{ .index = @intCast(i), .relevance_score = 0.9 - @as(f32, @floatFromInt(i)) * 0.1 };
            }
            return .{ .count = req.document_count, .prompt_tokens = 4 };
        }
    };

    var mock = SharedModelMock{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .max_conns = 6,
        .max_active_requests = 2,
        .embedding_handler = .{ .ctx = &mock, .embedFn = SharedModelMock.embed },
        .rerank_handler = .{ .ctx = &mock, .rerankFn = SharedModelMock.rerank },
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &mock, .generateFn = SharedModelMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [1024]u8 = undefined;
    var resp_buf: [8192]u8 = undefined;

    // 1. Start streaming request holding `model_mutex` on the worker thread.
    const s_fd = try testConnectLoopback(port);
    errdefer _ = std.c.close(s_fd);
    const s_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hold\"}],\"stream\":true}";
    var sw = FixedWriter.init(&req_buf);
    try sw.print("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ s_body.len, s_body });
    try testSendAll(s_fd, sw.written());

    var waited: usize = 0;
    while (!mock.entered_gen.load(.acquire) and waited < 400) : (waited += 1) {
        sleepNs(1_000_000);
    }
    try std.testing.expect(mock.entered_gen.load(.acquire));

    // 2. While worker holds `model_mutex`, open `/v1/embeddings` request on a second socket (non-blocking send).
    const e_fd = try testConnectLoopback(port);
    defer _ = std.c.close(e_fd);
    const e_body = "{\"input\":\"vec\",\"dimensions\":2}";
    var ew = FixedWriter.init(&req_buf);
    try ew.print("POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ e_body.len, e_body });
    try testSendAll(e_fd, ew.written());

    // 3. Even with `/v1/embeddings` queued and `model_mutex` locked by worker, kqueue responds to `GET /health` immediately!
    const h_resp = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, h_resp, "HTTP/1.1 200 OK\r\n"));

    // 4. Disconnect stalled streaming client (`EV_EOF` handled by unblocked kqueue!), releasing worker & `model_mutex` -> `/v1/embeddings` completes!
    _ = std.c.close(s_fd);
    const e_resp = try testRecvAll(e_fd, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, e_resp, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(mock.embed_on_worker.load(.acquire));

    // 5. `/v1/rerank` also runs on the worker thread.
    const r_resp = try testHttpPostJson(port, "/v1/rerank", "{\"query\":\"q\",\"documents\":[\"d0\",\"d1\"]}", &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r_resp, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(mock.rerank_on_worker.load(.acquire));
}

test "F24 & L8 depth-1 previous_response_id scan, >64B keys, lone JSON surrogates, U+FFFD escaping, and /responses cancel body/SSE" {
    const gpa = std.testing.allocator;

    // 1. L8 `JsonReader.skipString` rejects lone surrogates, accepts valid pair, and `readKeyOrSkip` skips >64 B keys.
    {
        var r_lone_hi = JsonReader{ .src = "\"\\uD800\"" };
        try std.testing.expectError(error.InvalidJson, r_lone_hi.skipString());

        var r_lone_lo = JsonReader{ .src = "\"\\uDC00\"" };
        try std.testing.expectError(error.InvalidJson, r_lone_lo.skipString());

        var r_bad_pair = JsonReader{ .src = "\"\\uD800\\u0041\"" };
        try std.testing.expectError(error.InvalidJson, r_bad_pair.skipString());

        var r_good_pair = JsonReader{ .src = "\"\\uD83D\\uDE80\"" };
        try r_good_pair.skipString();

        // > 64 B unknown key skipped cleanly without `error.InvalidJson` (Appendix A.6 parity).
        const long_key_json = "{\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\":123,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        var pbuf: [1024]u8 = undefined;
        var mbuf: [MAX_MODEL_ID_BYTES]u8 = undefined;
        const parsed = try parseInferenceRequest(.chat_completions, long_key_json, "m", &pbuf, &mbuf);
        try std.testing.expect(parsed.prompt_len > 0);
    }

    // 2. L8 `writeJsonEscaped` replaces invalid UTF-8 bytes with U+FFFD (`\xEF\xBF\xBD`).
    {
        var out: [128]u8 = undefined;
        var w = FixedWriter.init(&out);
        try w.writeJsonEscaped("ok-\x80-\xE4\xBD-end");
        try std.testing.expect(std.unicode.utf8ValidateSlice(w.written()));
        try std.testing.expectEqualStrings("ok-\xEF\xBF\xBD-\xEF\xBF\xBD\xEF\xBF\xBD-end", w.written());
    }

    // 3. F24.1 `findTopLevelJsonStringField` ignores nested `"previous_response_id"` while matching top-level (even escaped or after >64 B key).
    {
        var dst: [MAX_RESPONSE_ID_BYTES]u8 = undefined;
        const nested_only =
            "{\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\":{\"previous_response_id\":\"resp_1\"}," ++
            "\"metadata\":{\"previous_response_id\":\"resp_1\"}," ++
            "\"input\":[{\"role\":\"user\",\"content\":\"{\\\"previous_response_id\\\":\\\"resp_1\\\"}\"}]}";
        try std.testing.expectEqual(@as(?[]const u8, null), findTopLevelJsonStringField(nested_only, "previous_response_id", &dst));

        const top_level_after_nested =
            "{\"metadata\":{\"previous_response_id\":\"resp_wrong\"},\"previous\\u005fresponse_id\":\"resp_right\"}";
        try std.testing.expectEqualStrings("resp_right", findTopLevelJsonStringField(top_level_after_nested, "previous_response_id", &dst).?);
    }

    // 4. Live server: F24.1 isolation + L8 `POST /v1/responses/{id}/cancel` sends valid cancelled JSON (`stream: false`) and `event: response.cancelled` (`stream: true`).
    const CancelMock = struct {
        hold_open: std.atomic.Value(bool) = .init(false),
        entered_hold: std.atomic.Value(bool) = .init(false),
        saw_secret: std.atomic.Value(bool) = .init(false),

        fn generate(ctx_ptr: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (std.mem.indexOf(u8, job.prompt, "TOP_SECRET_TURN1") != null) {
                self.saw_secret.store(true, .release);
            }
            _ = stream.setPromptTokens(4);
            if (self.hold_open.load(.acquire)) {
                self.entered_hold.store(true, .release);
                while (!stream.isCancelled()) {
                    sleepNs(1_000_000);
                }
                return;
            }
            _ = stream.emitTokenBytes("TOP_SECRET_TURN1");
            stream.finish(.stop, 4);
        }
    };

    var mock = CancelMock{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .max_conns = 6,
        .max_active_requests = 2,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &mock, .generateFn = CancelMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    // Seed resp_1 with TOP_SECRET_TURN1.
    const r1 = try testHttpPostJson(port, "/v1/responses", "{\"input\":\"turn1\",\"stream\":false}", &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));

    // Send nested `"previous_response_id":"resp_1"` inside metadata/input WITHOUT top-level previous_response_id -> must NOT leak resp_1 transcript!
    const nested_req =
        \\{"metadata":{"previous_response_id":"resp_1"},"input":[{"role":"user","content":"{\"previous_response_id\":\"resp_1\"} hi"}],"stream":false}
    ;
    const r2 = try testHttpPostJson(port, "/v1/responses", nested_req, &req_buf, &resp_buf);
    try std.testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(!mock.saw_secret.load(.acquire));

    // Non-streaming `/v1/responses` cancelled via `POST /v1/responses/resp_3/cancel` -> original requester receives valid JSON `"status":"cancelled"`.
    mock.hold_open.store(true, .release);
    {
        mock.entered_hold.store(false, .release);
        const orig_fd = try testConnectLoopback(port);
        defer _ = std.c.close(orig_fd);
        const body = "{\"input\":\"wait\",\"stream\":false}";
        var w = FixedWriter.init(&req_buf);
        try w.print("POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
        try testSendAll(orig_fd, w.written());

        var waited: usize = 0;
        while (!mock.entered_hold.load(.acquire) and waited < 400) : (waited += 1) sleepNs(1_000_000);
        try std.testing.expect(mock.entered_hold.load(.acquire));

        const c_resp = try testHttpExchange(port, "POST /v1/responses/resp_3/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, c_resp, "HTTP/1.1 200 OK\r\n"));

        const orig_resp = try testRecvAll(orig_fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, orig_resp, "HTTP/1.1 200 OK\r\n"));
        const orig_json = extractHttpBody(orig_resp) orelse return error.TestUnexpectedResult;
        try expectValidJson(orig_json);
        try std.testing.expect(std.mem.indexOf(u8, orig_json, "\"status\":\"cancelled\"") != null);
    }

    // Streaming `/v1/responses` cancelled via `POST /v1/responses/resp_4/cancel` -> original requester receives `event: response.cancelled`.
    {
        mock.entered_hold.store(false, .release);
        const orig_fd = try testConnectLoopback(port);
        defer _ = std.c.close(orig_fd);
        const body = "{\"input\":\"wait-sse\",\"stream\":true}";
        var w = FixedWriter.init(&req_buf);
        try w.print("POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
        try testSendAll(orig_fd, w.written());

        var waited: usize = 0;
        while (!mock.entered_hold.load(.acquire) and waited < 400) : (waited += 1) sleepNs(1_000_000);
        try std.testing.expect(mock.entered_hold.load(.acquire));

        const c_resp = try testHttpExchange(port, "POST /v1/responses/resp_4/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n", &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, c_resp, "HTTP/1.1 200 OK\r\n"));

        const orig_sse = try testRecvAll(orig_fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, orig_sse, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, orig_sse, "event: response.cancelled\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, orig_sse, "\"status\":\"cancelled\"") != null);
    }
}

test "M9.8 C30 LoopCD JSON parsing, defaults, object/flat forms, and 400 validation across OpenAI & Anthropic routes" {
    const gpa = std.testing.allocator;
    var prompt_buf: [4096]u8 = undefined;
    var model_buf: [MAX_MODEL_ID_BYTES]u8 = undefined;
    const tpl = chat_template.ChatTemplate.preset(.chatml);

    // 1. Default values when omitted across all 4 endpoints.
    {
        const cases = [_]struct { ep: Endpoint, body: []const u8 }{
            .{ .ep = .chat_completions, .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
            .{ .ep = .completions, .body = "{\"prompt\":\"hi\"}" },
            .{ .ep = .responses, .body = "{\"input\":\"hi\"}" },
            .{ .ep = .messages, .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        };
        for (cases) |c| {
            const p = try parseInferenceRequest(c.ep, c.body, "m", &prompt_buf, &model_buf);
            try std.testing.expect(!p.loop_cd.enabled);
            try std.testing.expectApproxEqAbs(@as(f32, 0.5), p.loop_cd.max_alpha, 1e-6);
            try std.testing.expectApproxEqAbs(@as(f32, 0.1), p.loop_cd.beta, 1e-6);
            try std.testing.expect(p.loop_cd.exclude_thinking);
            try std.testing.expectEqual(@as(u32, 0), p.loop_cd.max_loops);
        }
    }

    // 2. Flat JSON form across chat/completions, completions, responses, and messages.
    {
        const bodies = [_]struct { ep: Endpoint, body: []const u8 }{
            .{ .ep = .chat_completions, .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"loop_cd\":true,\"loop_cd_max_alpha\":0.8,\"loop_cd_beta\":0.25,\"loop_cd_exclude_thinking\":false,\"max_loops\":2}" },
            .{ .ep = .completions, .body = "{\"prompt\":\"hi\",\"loop_cd\":true,\"loop_cd_max_alpha\":0.8,\"loop_cd_beta\":0.25,\"loop_cd_exclude_thinking\":false,\"max_loops\":2}" },
            .{ .ep = .responses, .body = "{\"input\":\"hi\",\"loop_cd\":true,\"loop_cd_max_alpha\":0.8,\"loop_cd_beta\":0.25,\"loop_cd_exclude_thinking\":false,\"max_loops\":2}" },
            .{ .ep = .messages, .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"loop_cd\":true,\"loop_cd_max_alpha\":0.8,\"loop_cd_beta\":0.25,\"loop_cd_exclude_thinking\":false,\"max_loops\":2}" },
        };
        for (bodies) |c| {
            const p = try parseInferenceRequest(c.ep, c.body, "m", &prompt_buf, &model_buf);
            try std.testing.expect(p.loop_cd.enabled);
            try std.testing.expectApproxEqAbs(@as(f32, 0.8), p.loop_cd.max_alpha, 1e-6);
            try std.testing.expectApproxEqAbs(@as(f32, 0.25), p.loop_cd.beta, 1e-6);
            try std.testing.expect(!p.loop_cd.exclude_thinking);
            try std.testing.expectEqual(@as(u32, 2), p.loop_cd.max_loops);
        }
    }

    // 3. Nested object JSON form & server defaults inheritance / override.
    {
        const server_defaults: LoopCdRequestParams = .{
            .enabled = true,
            .max_alpha = 0.7,
            .beta = 0.2,
            .exclude_thinking = false,
            .max_loops = 2,
        };
        const p_inherit = try parseInferenceRequestFullWithDefaults(
            .chat_completions,
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "m",
            &tpl,
            null,
            null,
            null,
            null,
            .{},
            null,
            null,
            server_defaults,
            &prompt_buf,
            &model_buf,
        );
        try std.testing.expect(p_inherit.loop_cd.enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 0.7), p_inherit.loop_cd.max_alpha, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.2), p_inherit.loop_cd.beta, 1e-6);
        try std.testing.expect(!p_inherit.loop_cd.exclude_thinking);
        try std.testing.expectEqual(@as(u32, 2), p_inherit.loop_cd.max_loops);

        const p_obj = try parseInferenceRequest(
            .messages,
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"loop_cd\":{\"enabled\":true,\"max_alpha\":1.25,\"beta\":0.05,\"exclude_thinking\":false,\"max_loops\":3}}",
            "m",
            &prompt_buf,
            &model_buf,
        );
        try std.testing.expect(p_obj.loop_cd.enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 1.25), p_obj.loop_cd.max_alpha, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.05), p_obj.loop_cd.beta, 1e-6);
        try std.testing.expect(!p_obj.loop_cd.exclude_thinking);
        try std.testing.expectEqual(@as(u32, 3), p_obj.loop_cd.max_loops);

        // Object omitting "enabled" defaults enabled to true.
        const p_obj_implicit = try parseInferenceRequest(
            .responses,
            "{\"input\":\"hi\",\"loop_cd\":{\"max_alpha\":0.0,\"beta\":1.0}}",
            "m",
            &prompt_buf,
            &model_buf,
        );
        try std.testing.expect(p_obj_implicit.loop_cd.enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), p_obj_implicit.loop_cd.max_alpha, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), p_obj_implicit.loop_cd.beta, 1e-6);
    }

    // 4. Malformed & out-of-range LoopCD fields rejected at parser & over live HTTP 400 Bad Request across OpenAI & Anthropic routes.
    const bad_json_suffixes = [_][]const u8{
        "\"loop_cd\":\"true\"",
        "\"loop_cd\":123",
        "\"loop_cd\":[]",
        "\"loop_cd_max_alpha\":-0.1",
        "\"loop_cd_max_alpha\":4.01",
        "\"loop_cd_max_alpha\":1e40",
        "\"loop_cd_max_alpha\":\"0.5\"",
        "\"loop_cd_beta\":0.0",
        "\"loop_cd_beta\":-0.1",
        "\"loop_cd_beta\":1.01",
        "\"loop_cd_beta\":1e40",
        "\"loop_cd_beta\":false",
        "\"loop_cd_exclude_thinking\":\"yes\"",
        "\"max_loops\":-1",
        "\"max_loops\":1.5",
        "\"max_loops\":\"2\"",
        "\"loop_cd\":{\"enabled\":\"yes\"}",
        "\"loop_cd\":{\"max_alpha\":4.5}",
        "\"loop_cd\":{\"max_alpha\":-0.2}",
        "\"loop_cd\":{\"beta\":0.0}",
        "\"loop_cd\":{\"beta\":1.2}",
        "\"loop_cd\":{\"exclude_thinking\":1}",
        "\"loop_cd\":{\"max_loops\":\"bad\"}",
        "\"loop_cd\":{\"max_alpha\":0.5},\"loop_cd_max_alpha\":0.8",
    };

    const LoopCdCaptureMock = struct {
        last_loop_cd: LoopCdRequestParams = .{},
        calls: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        fn generate(ctx: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.last_loop_cd = job.loop_cd;
            _ = self.calls.fetchAdd(1, .monotonic);
            _ = stream.setPromptTokens(2);
            _ = stream.emitTokenBytes("ok");
            stream.finish(.stop, 1);
        }
    };

    var mock = LoopCdCaptureMock{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .max_conns = 8,
        .max_active_requests = 4,
        .apply_qos = false,
        .loop_cd_defaults = .{
            .enabled = false,
            .max_alpha = 0.5,
            .beta = 0.1,
            .exclude_thinking = true,
            .max_loops = 0,
        },
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &mock, .generateFn = LoopCdCaptureMock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [8192]u8 = undefined;
    var body_buf: [1024]u8 = undefined;

    // Live HTTP 200 verification on OpenAI & Anthropic routes propagating LoopCD into InferenceJob.
    {
        const r_oai = try testHttpPostJson(
            port,
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"loop_cd\":{\"enabled\":true,\"max_alpha\":1.1,\"beta\":0.15,\"exclude_thinking\":false,\"max_loops\":2},\"stream\":false}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_oai, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(mock.last_loop_cd.enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 1.1), mock.last_loop_cd.max_alpha, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.15), mock.last_loop_cd.beta, 1e-6);
        try std.testing.expect(!mock.last_loop_cd.exclude_thinking);
        try std.testing.expectEqual(@as(u32, 2), mock.last_loop_cd.max_loops);

        const r_ant = try testHttpPostJson(
            port,
            "/v1/messages",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"loop_cd\":true,\"loop_cd_max_alpha\":0.6,\"loop_cd_beta\":0.2,\"max_loops\":2,\"stream\":false}",
            &req_buf,
            &resp_buf,
        );
        try std.testing.expect(std.mem.startsWith(u8, r_ant, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(mock.last_loop_cd.enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 0.6), mock.last_loop_cd.max_alpha, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.2), mock.last_loop_cd.beta, 1e-6);
        try std.testing.expect(mock.last_loop_cd.exclude_thinking);
        try std.testing.expectEqual(@as(u32, 2), mock.last_loop_cd.max_loops);
    }

    // Live HTTP 400 Bad Request across OpenAI & Anthropic routes.
    const routes = [_]struct { path: []const u8, prefix: []const u8 }{
        .{ .path = "/v1/chat/completions", .prefix = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]," },
        .{ .path = "/v1/completions", .prefix = "{\"prompt\":\"hi\"," },
        .{ .path = "/v1/responses", .prefix = "{\"input\":\"hi\"," },
        .{ .path = "/v1/messages", .prefix = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]," },
    };
    for (routes) |rt| {
        for (bad_json_suffixes) |sfx| {
            const full_body = try std.fmt.bufPrint(&body_buf, "{s}{s}}}", .{ rt.prefix, sfx });
            const resp = try testHttpPostJson(port, rt.path, full_body, &req_buf, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request\r\n"));
        }
    }
    try std.testing.expectEqual(@as(u32, 2), mock.calls.load(.acquire));

    // Invalid ServerConfig.loop_cd_defaults rejected by Server.init.
    try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
        .port = 0,
        .loop_cd_defaults = .{ .max_alpha = 5.0 },
    }));
    try std.testing.expectError(error.InvalidConfig, Server.init(gpa, .{
        .port = 0,
        .loop_cd_defaults = .{ .beta = 0.0 },
    }));
}

test "L2 Expect: 100-continue checks Content-Length and Transfer-Encoding before 100 Continue, and unknown Expect returns 417" {
    const gpa = std.testing.allocator;

    // 1. Parser checks for Expect header values.
    const h_ok = try parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-Continue\r\nContent-Length: 2\r\n\r\n");
    try std.testing.expect(h_ok.expect_continue);
    const h_empty = try parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect:   \r\nContent-Length: 2\r\n\r\n");
    try std.testing.expect(!h_empty.expect_continue);
    try std.testing.expectError(
        error.ExpectationFailed,
        parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: something-else\r\n\r\n"),
    );
    try std.testing.expectError(
        error.ExpectationFailed,
        parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nExpect: unsupported\r\n\r\n"),
    );

    // 2. Live HTTP server checks.
    const Mock = struct {
        fn generate(_: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            _ = stream.setPromptTokens(1);
            _ = stream.emitTokenBytes("ok");
            stream.finish(.stop, 1);
        }
    };
    var dummy: u8 = 0;
    const srv = try Server.init(gpa, .{
        .port = 0,
        .max_request_bytes = 2048,
        .max_conns = 4,
        .max_active_requests = 2,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.start(.{ .ctx = &dummy, .generateFn = Mock.generate });
    defer srv.stop();

    const port = srv.boundPort();
    var resp_buf: [4096]u8 = undefined;

    // Oversized Content-Length + Expect: 100-continue -> 413 without emitting 100 Continue.
    {
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);
        try testSendAll(
            fd,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: 100-continue\r\nContent-Length: 32768\r\n\r\n",
        );
        const r_413 = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_413, "HTTP/1.1 413 Payload Too Large\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_413, "100 Continue") == null);
    }

    // Unsupported Transfer-Encoding + Expect: 100-continue -> 400 without emitting 100 Continue.
    {
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);
        try testSendAll(
            fd,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: 100-continue\r\nTransfer-Encoding: gzip\r\n\r\n",
        );
        const r_400 = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_400, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_400, "100 Continue") == null);
    }

    // Unrecognized non-empty Expect: -> 417 Expectation Failed without emitting 100 Continue.
    {
        const fd = try testConnectLoopback(port);
        defer _ = std.c.close(fd);
        try testSendAll(
            fd,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: custom-token\r\nContent-Length: 2\r\n\r\n{}",
        );
        const r_417 = try testRecvAll(fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_417, "HTTP/1.1 417 Expectation Failed\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, r_417, "100 Continue") == null);
    }

    // Empty Expect: value is ignored and valid request succeeds with 200 OK.
    {
        var req_buf: [512]u8 = undefined;
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}";
        const req = try std.fmt.bufPrint(
            &req_buf,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: \r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        );
        const r_ok = try testHttpExchange(port, req, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_ok, "HTTP/1.1 200 OK\r\n"));
    }
}

test "M3 Expect: 100-continue + Transfer-Encoding: chunked EAGAIN does not double-decode rx_buf" {
    const gpa = std.testing.allocator;

    const srv = try Server.init(gpa, .{
        .port = 0,
        .max_request_bytes = 4096,
        .max_conns = 2,
        .max_active_requests = 2,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);

    // 1. Complete pipelined chunked request hitting EAGAIN on 100 Continue must decode once after TX drains.
    {
        var sv: [2]std.c.fd_t = .{ -1, -1 };
        try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &sv));
        defer {
            if (sv[0] >= 0) _ = std.c.close(sv[0]);
            if (sv[1] >= 0) _ = std.c.close(sv[1]);
        }
        try framing.setNonBlocking(sv[0]);
        var sndbuf: c_int = 4096;
        _ = std.c.setsockopt(sv[0], std.c.SOL.SOCKET, std.c.SO.SNDBUF, &sndbuf, @sizeOf(c_int));

        var filler_sent: usize = 0;
        var filler: [1024]u8 = @splat('X');
        while (true) {
            const n = std.c.send(sv[0], &filler, filler.len, 0);
            if (n > 0) {
                filler_sent += @intCast(n);
                continue;
            }
            try std.testing.expectEqual(std.c.E.AGAIN, std.c.errno(n));
            break;
        }
        try std.testing.expect(filler_sent > 0);

        const slot = &srv.slots[0];
        _ = srv.active_conns.fetchAdd(1, .acq_rel);
        slot.resetForConnection(sv[0], false, null);

        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"chunked-eagain\"}],\"stream\":false}";
        var req_buf: [512]u8 = undefined;
        const req = try std.fmt.bufPrint(
            &req_buf,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: 100-continue\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{x}\r\n{s}\r\n0\r\n\r\n",
            .{ body.len, body },
        );
        try testSendAll(sv[1], req);

        // Server reads headers + pipelined chunked body, hits EAGAIN sending 100 Continue, and defers body decode.
        srv.handleReadable(slot, 0);
        try std.testing.expect(slot.sent_continue);
        try std.testing.expect(slot.pendingTxLen() > 0);
        try std.testing.expectEqual(types.SlotState.reading_request, slot.state);

        // Drain filler bytes on client so socket becomes writable, then flush 100 Continue and dispatch.
        var drain_buf: [1024]u8 = undefined;
        var drained: usize = 0;
        while (drained < filler_sent) {
            const want = @min(drain_buf.len, filler_sent - drained);
            const r = std.c.recv(sv[1], &drain_buf, want, 0);
            try std.testing.expect(r > 0);
            drained += @intCast(r);
        }
        srv.handleWritable(slot, 0);
        try std.testing.expectEqual(@as(usize, 0), slot.pendingTxLen());
        try std.testing.expectEqual(types.SlotState.streaming_active, slot.state);

        var cont_buf: [64]u8 = undefined;
        const c_n = std.c.recv(sv[1], &cont_buf, cont_buf.len, 0);
        try std.testing.expect(c_n > 0);
        try std.testing.expectEqualStrings("HTTP/1.1 100 Continue\r\n\r\n", cont_buf[0..@intCast(c_n)]);

        const job = srv.job_ring.tryPop() orelse return error.ExpectedEnqueuedJob;
        try std.testing.expect(std.mem.indexOf(u8, job.prompt, "chunked-eagain") != null);
        srv.closeSlotSocketAndRelease(slot, false);
        sv[0] = -1;
    }

    // 2. Truncated chunked body + client EOF hitting EAGAIN on 100 Continue preserves rx_eof_seen and returns 400.
    {
        var sv: [2]std.c.fd_t = .{ -1, -1 };
        try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &sv));
        defer {
            if (sv[0] >= 0) _ = std.c.close(sv[0]);
            if (sv[1] >= 0) _ = std.c.close(sv[1]);
        }
        try framing.setNonBlocking(sv[0]);
        var sndbuf: c_int = 4096;
        _ = std.c.setsockopt(sv[0], std.c.SOL.SOCKET, std.c.SO.SNDBUF, &sndbuf, @sizeOf(c_int));

        var filler_sent: usize = 0;
        var filler: [1024]u8 = @splat('Y');
        while (true) {
            const n = std.c.send(sv[0], &filler, filler.len, 0);
            if (n > 0) {
                filler_sent += @intCast(n);
                continue;
            }
            try std.testing.expectEqual(std.c.E.AGAIN, std.c.errno(n));
            break;
        }

        const slot = &srv.slots[0];
        _ = srv.active_conns.fetchAdd(1, .acq_rel);
        slot.resetForConnection(sv[0], false, null);

        try testSendAll(
            sv[1],
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: 100-continue\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhi",
        );
        _ = std.c.shutdown(sv[1], std.c.SHUT.WR);

        srv.handleReadable(slot, 0);
        try std.testing.expect(slot.rx_eof_seen);
        try std.testing.expect(slot.pendingTxLen() > 0);

        var drain_buf: [1024]u8 = undefined;
        var drained: usize = 0;
        while (drained < filler_sent) {
            const want = @min(drain_buf.len, filler_sent - drained);
            const r = std.c.recv(sv[1], &drain_buf, want, 0);
            try std.testing.expect(r > 0);
            drained += @intCast(r);
        }
        srv.handleWritable(slot, 0);
        sv[0] = -1;

        const all_rx = try testRecvAll(sv[1], &drain_buf);
        try std.testing.expect(std.mem.indexOf(u8, all_rx, "HTTP/1.1 100 Continue\r\n\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, all_rx, "HTTP/1.1 400 Bad Request\r\n") != null);
    }

    // 3. `ToolCallParser` parses Inkling 2 recipient-header calls whose raw JSON argument is named `"name"`,
    //    and `TokenStream` clears `thinking_budget_reached` when `</think>` closes naturally on the budget token.
    {
        var tcp: framing.ToolCallParser = .{};
        tcp.resetForDialect(7, .inkling2);
        const TcCap = struct {
            got_name: [64]u8 = undefined,
            got_name_len: usize = 0,
            args_buf: [128]u8 = undefined,
            args_len: usize = 0,
            ended: bool = false,
            fn onEv(c: *@This(), ev: framing.ToolCallStreamEvent) error{}!void {
                switch (ev) {
                    .tool_start => |ts| {
                        @memcpy(c.got_name[0..ts.name.len], ts.name);
                        c.got_name_len = ts.name.len;
                    },
                    .tool_args_delta => |ad| {
                        @memcpy(c.args_buf[c.args_len..][0..ad.delta.len], ad.delta);
                        c.args_len += ad.delta.len;
                    },
                    .tool_end => c.ended = true,
                    .text => {},
                }
            }
        };
        var tcap: TcCap = .{};
        try tcp.feed("<|message_model|>create_user<|content_invoke_tool_json|>{\"name\":\"Alice\"}<|end_message|>", &tcap, TcCap.onEv);
        try std.testing.expect(tcap.ended);
        try std.testing.expectEqualStrings("create_user", tcap.got_name[0..tcap.got_name_len]);
        try std.testing.expectEqualStrings("{\"name\":\"Alice\"}", tcap.args_buf[0..tcap.args_len]);

        const slot = &srv.slots[0];
        slot.resetForConnection(-1, false, null);
        var ts = types.TokenStream{ .server = srv, .slot = slot, .generation = slot.generation };
        ts.setThinkingBudget(2, .deepseek, true);
        try std.testing.expect(ts.emitTokenBytes("step1 "));
        try std.testing.expect(!ts.thinkingBudgetExceeded());
        try std.testing.expect(ts.emitTokenBytes("step2</think>{"));
        try std.testing.expect(!ts.thinkingBudgetExceeded());
    }
}

test "server access logging: lifecycle, streaming/non-streaming metrics, errors, health filtering & zero secret leakage" {
    const gpa = std.testing.allocator;

    const LogCapture = struct {
        buf: [16384]u8 = undefined,
        len: usize = 0,
        lines: usize = 0,

        fn reset(self: *@This()) void {
            self.len = 0;
            self.lines = 0;
        }

        fn slice(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }

        fn sink(self: *@This()) types.LogSink {
            return .{
                .ctx = self,
                .writeFn = onWrite,
            };
        }

        fn onWrite(ctx: *anyopaque, line: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const avail = self.buf.len -| self.len;
            const n = @min(avail, line.len);
            if (n > 0) {
                @memcpy(self.buf[self.len .. self.len + n], line[0..n]);
                self.len += n;
            }
            self.lines += 1;
        }
    };

    const MockGen = struct {
        fail_next: std.atomic.Value(bool) = .init(false),

        fn run(ctx: *anyopaque, job: *const InferenceJob, stream: *types.TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail_next.swap(false, .acq_rel)) {
                stream.fail("prompt exceeds max_seq_len or tokenizer scratch");
                return;
            }
            _ = stream.setPromptTokensWithCached(128, 96);
            _ = stream.emitTokenBytes("hello ");
            _ = stream.emitTokenBytes("world");
            stream.finish(.stop, 128);
            _ = job;
        }

        fn handler(self: *@This()) types.EngineHandler {
            return .{ .ctx = self, .generateFn = run };
        }
    };

    var capture = LogCapture{};
    var mock = MockGen{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "qwen4-log-test",
        .api_key = "super-secret-lan-key",
        .max_conns = 4,
        .max_active_requests = 2,
        .apply_qos = false,
        .log_level = .info,
        .log_sink = capture.sink(),
    });
    defer srv.deinit(gpa);
    try srv.startNetworkThread();
    var worker_thread = try std.Thread.spawn(.{}, struct {
        fn entry(s: *Server, m: *MockGen) void {
            s.runWorkerLoop(m.handler());
        }
    }.entry, .{ srv, &mock });
    defer {
        srv.stop();
        worker_thread.join();
    }

    const port = srv.boundPort();
    var resp_buf: [8192]u8 = undefined;

    // 1. GET /health at `.info` must NOT emit a log line (prevents poller spam).
    const h_resp = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.indexOf(u8, h_resp, "200 OK") != null);
    try std.testing.expectEqual(@as(usize, 0), capture.lines);

    // 2. Unauthorized request logs WARN 401 without leaking the rejected API key or query string.
    const unauth_resp = try testHttpExchange(
        port,
        "GET /v1/models?token=query-secret-999 HTTP/1.1\r\nHost: localhost\r\nx-api-key: wrong-secret-abc\r\nConnection: close\r\n\r\n",
        &resp_buf,
    );
    try std.testing.expect(std.mem.indexOf(u8, unauth_resp, "401 Unauthorized") != null);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "WARN ") != null);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "GET /v1/models 401 code=invalid_api_key") != null);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "wrong-secret-abc") == null);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "query-secret-999") == null);
    capture.reset();

    // 3. Authenticated streaming Anthropic /v1/messages logs start + 200 completion with tokens & timings, zero secret leakage.
    const ok_body = "{\"model\":\"qwen4-log-test\",\"max_tokens\":16,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var req_buf: [1024]u8 = undefined;
    const ok_req = try std.fmt.bufPrint(
        &req_buf,
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: super-secret-lan-key\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ ok_body.len, ok_body },
    );
    const ok_resp = try testHttpExchange(port, ok_req, &resp_buf);
    try std.testing.expect(std.mem.indexOf(u8, ok_resp, "200 OK") != null);
    try std.testing.expectEqual(@as(usize, 2), capture.lines);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "POST /v1/messages start stream=true model=qwen4-log-test") != null);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "POST /v1/messages 200 finish=stop prompt=128 cached=96 gen=2") != null);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "super-secret-lan-key") == null);
    capture.reset();

    // 4. Failed non-streaming generation logs start + single ERROR line (no duplicate sendErrorResponse log).
    mock.fail_next.store(true, .release);
    const fail_body = "{\"model\":\"qwen4-log-test\",\"max_tokens\":16,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"too long\"}]}";
    const fail_req = try std.fmt.bufPrint(
        &req_buf,
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: super-secret-lan-key\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ fail_body.len, fail_body },
    );
    const fail_resp = try testHttpExchange(port, fail_req, &resp_buf);
    try std.testing.expect(std.mem.indexOf(u8, fail_resp, "500 Internal Server Error") != null);
    try std.testing.expectEqual(@as(usize, 2), capture.lines);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "ERROR req=#") != null);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "err=\"prompt exceeds max_seq_len or tokenizer scratch\"") != null);
    capture.reset();

    // 5. Debug level logs GET /health 200 and prefill_done.
    srv.config.log_level = .debug;
    const h_dbg = try testHttpExchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", &resp_buf);
    try std.testing.expect(std.mem.indexOf(u8, h_dbg, "200 OK") != null);
    try std.testing.expectEqual(@as(usize, 1), capture.lines);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "DEBUG ") != null);
    try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "GET /health 200") != null);
}

test "serve payload auto-scaling accepts >64 KiB Anthropic bodies, 24 tools, and vision base64 budgets" {
    const gpa = std.testing.allocator;

    // 1. Auto-scaling formula checks across context sizes, vision, high max_conns, and explicit overrides.
    const b_4k = types.computeServePayloadBudgets(4096, 32, false, types.DEFAULT_MAX_MEDIA_BYTES, null, null);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), b_4k.max_request_bytes);
    try std.testing.expectEqual(@as(usize, 128 * 1024), b_4k.max_prompt_bytes);
    try std.testing.expectEqual(@as(usize, 128 * 1024), b_4k.nonstream_content_bytes);

    const b_32k = types.computeServePayloadBudgets(32768, 32, false, types.DEFAULT_MAX_MEDIA_BYTES, null, null);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), b_32k.max_request_bytes);
    try std.testing.expectEqual(@as(usize, 256 * 1024), b_32k.max_prompt_bytes);
    try std.testing.expectEqual(@as(usize, 256 * 1024), b_32k.nonstream_content_bytes);

    const b_128k = types.computeServePayloadBudgets(131072, 32, false, types.DEFAULT_MAX_MEDIA_BYTES, null, null);
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), b_128k.max_request_bytes);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), b_128k.max_prompt_bytes);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), b_128k.nonstream_content_bytes);

    const b_vis = types.computeServePayloadBudgets(32768, 32, true, 4 * 1024 * 1024, null, null);
    try std.testing.expect(b_vis.max_request_bytes >= 6 * 1024 * 1024);

    const b_many = types.computeServePayloadBudgets(262144, 512, false, types.DEFAULT_MAX_MEDIA_BYTES, null, null);
    try std.testing.expect((b_many.max_request_bytes + b_many.max_prompt_bytes + b_many.nonstream_content_bytes) * 512 <= types.AUTO_PAYLOAD_SLAB_SOFT_CAP_BYTES);

    const b_ovr = types.computeServePayloadBudgets(32768, 32, false, types.DEFAULT_MAX_MEDIA_BYTES, 3 * 1024 * 1024, 512 * 1024);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), b_ovr.max_request_bytes);
    try std.testing.expectEqual(@as(usize, 512 * 1024), b_ovr.max_prompt_bytes);
    try std.testing.expectEqual(@as(usize, 512 * 1024), b_ovr.nonstream_content_bytes);

    // 2. Live HTTP server configured with auto-scaled 32K budgets accepts a ~110 KiB Anthropic
    //    /v1/messages request carrying 24 tool definitions without 413 Payload Too Large!
    const MockOk = struct {
        seen_prompt_len: std.atomic.Value(usize) = .init(0),
        fn run(ctx: *anyopaque, job: *const InferenceJob, stream: *types.TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.seen_prompt_len.store(job.prompt.len, .release);
            _ = stream.setPromptTokens(1024);
            _ = stream.emitTokenBytes("ok");
            stream.finish(.stop, 1024);
        }
        fn handler(self: *@This()) types.EngineHandler {
            return .{ .ctx = self, .generateFn = run };
        }
    };
    var mock = MockOk{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "qwen4-large-payload-test",
        .max_conns = 2,
        .max_active_requests = 1,
        .max_request_bytes = b_32k.max_request_bytes,
        .max_prompt_bytes = b_32k.max_prompt_bytes,
        .nonstream_content_bytes = b_32k.nonstream_content_bytes,
        .max_prompt_tokens = 32768,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    try srv.startNetworkThread();
    var worker_thread = try std.Thread.spawn(.{}, struct {
        fn entry(s: *Server, m: *MockOk) void {
            s.runWorkerLoop(m.handler());
        }
    }.entry, .{ srv, &mock });
    defer {
        srv.stop();
        worker_thread.join();
    }

    // Build a ~110 KiB JSON request body with 24 tools (exceeds old 64 KiB body & 16-tool caps).
    const body_buf = try gpa.alloc(u8, 160 * 1024);
    defer gpa.free(body_buf);
    var bw = framing.FixedWriter.init(body_buf);
    try bw.writeAll("{\"model\":\"qwen4-large-payload-test\",\"max_tokens\":8,\"stream\":false,\"tools\":[");
    for (0..24) |ti| {
        if (ti > 0) try bw.writeByte(',');
        try bw.print(
            "{{\"name\":\"tool_{d}\",\"description\":\"Demo tool {d}\",\"input_schema\":{{\"type\":\"object\",\"properties\":{{\"arg\":{{\"type\":\"string\"}}}}}}}}",
            .{ ti, ti },
        );
    }
    try bw.writeAll("],\"messages\":[{\"role\":\"user\",\"content\":\"");
    for (0..105 * 1024) |_| try bw.writeByte('A');
    try bw.writeAll("\"}]}");
    const body = bw.written();
    try std.testing.expect(body.len > 100 * 1024);

    const req_buf = try gpa.alloc(u8, body.len + 512);
    defer gpa.free(req_buf);
    var rw = framing.FixedWriter.init(req_buf);
    try rw.print(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{body.len},
    );
    try rw.writeAll(body);

    var resp_buf: [8192]u8 = undefined;
    const resp = try testHttpExchange(srv.boundPort(), rw.written(), &resp_buf);
    try std.testing.expect(std.mem.indexOf(u8, resp, "200 OK") != null);
    try std.testing.expect(mock.seen_prompt_len.load(.acquire) > 100 * 1024);
}

test "C35 deferred SSE 400 context_length_exceeded, stateful rollback, access_log status=400, and cached_tokens/cache_read_input_tokens parity" {
    const gpa = std.testing.allocator;

    const LogCapture = struct {
        buf: [32768]u8 = undefined,
        len: usize = 0,
        lines: usize = 0,

        fn reset(self: *@This()) void {
            self.len = 0;
            self.lines = 0;
        }

        fn slice(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }

        fn sink(self: *@This()) types.LogSink {
            return .{
                .ctx = self,
                .writeFn = onWrite,
            };
        }

        fn onWrite(ctx: *anyopaque, line: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const avail = self.buf.len -| self.len;
            const n = @min(avail, line.len);
            if (n > 0) {
                @memcpy(self.buf[self.len .. self.len + n], line[0..n]);
                self.len += n;
            }
            self.lines += 1;
        }
    };

    const Mode = enum(u8) {
        overflow_400 = 0,
        cached_hit = 1,
        hold_pre_prefill = 2,
    };

    const MockC35 = struct {
        mode: std.atomic.Value(u8) = .init(@backingInt(Mode.overflow_400)),
        hold_entered: std.atomic.Value(bool) = .init(false),
        hold_saw_cancel: std.atomic.Value(bool) = .init(false),

        fn generate(ctx: *anyopaque, _: *const InferenceJob, stream: *TokenStream) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const mode: Mode = @fromBackingInt(@intCast(self.mode.load(.acquire)));
            switch (mode) {
                .overflow_400 => {
                    stream.failWithKind(.context_length_exceeded, "prompt exceeds max_seq_len");
                },
                .cached_hit => {
                    _ = stream.setPromptTokensWithCached(100, 85);
                    _ = stream.emitTokenBytes("ok");
                    stream.finish(.stop, 100);
                },
                .hold_pre_prefill => {
                    self.hold_entered.store(true, .release);
                    while (!stream.isCancelled()) {
                        sleepNs(1_000_000);
                    }
                    self.hold_saw_cancel.store(true, .release);
                },
            }
        }

        fn handler(self: *@This()) types.EngineHandler {
            return .{ .ctx = self, .generateFn = generate };
        }
    };

    var capture = LogCapture{};
    var mock = MockC35{};
    const srv = try Server.init(gpa, .{
        .port = 0,
        .model_id = "qwen4-c35-route",
        .api_key = "c35-secret-key",
        .max_conns = 8,
        .max_active_requests = 4,
        .stateful_response_slots = 4,
        .apply_qos = false,
        .log_level = .info,
        .log_sink = capture.sink(),
    });
    defer srv.deinit(gpa);
    try srv.startNetworkThread();
    var worker_thread = try std.Thread.spawn(.{}, struct {
        fn entry(s: *Server, m: *MockC35) void {
            s.runWorkerLoop(m.handler());
        }
    }.entry, .{ srv, &mock });
    defer {
        srv.stop();
        worker_thread.join();
    }

    const port = srv.boundPort();
    var req_buf: [2048]u8 = undefined;
    var resp_buf: [16384]u8 = undefined;

    const RouteCase = struct {
        path: []const u8,
        is_anthropic: bool,
        body_false: []const u8,
        body_true: []const u8,
    };
    const cases = [_]RouteCase{
        .{
            .path = "/v1/messages",
            .is_anthropic = true,
            .body_false = "{\"messages\":[{\"role\":\"user\",\"content\":\"SECRET_USER_PROMPT\"}],\"max_tokens\":8,\"stream\":false}",
            .body_true = "{\"messages\":[{\"role\":\"user\",\"content\":\"SECRET_USER_PROMPT\"}],\"max_tokens\":8,\"stream\":true}",
        },
        .{
            .path = "/v1/chat/completions",
            .is_anthropic = false,
            .body_false = "{\"messages\":[{\"role\":\"user\",\"content\":\"SECRET_USER_PROMPT\"}],\"max_tokens\":8,\"stream\":false}",
            .body_true = "{\"messages\":[{\"role\":\"user\",\"content\":\"SECRET_USER_PROMPT\"}],\"max_tokens\":8,\"stream\":true,\"stream_options\":{\"include_usage\":true}}",
        },
        .{
            .path = "/v1/responses",
            .is_anthropic = false,
            .body_false = "{\"input\":\"SECRET_USER_PROMPT\",\"max_output_tokens\":8,\"stream\":false}",
            .body_true = "{\"input\":\"SECRET_USER_PROMPT\",\"max_output_tokens\":8,\"stream\":true}",
        },
        .{
            .path = "/v1/completions",
            .is_anthropic = false,
            .body_false = "{\"prompt\":\"SECRET_USER_PROMPT\",\"max_tokens\":8,\"stream\":false}",
            .body_true = "{\"prompt\":\"SECRET_USER_PROMPT\",\"max_tokens\":8,\"stream\":true,\"stream_options\":{\"include_usage\":true}}",
        },
    };

    const auth_hdr = "Authorization: Bearer c35-secret-key\r\n";

    // 1. Pre-prefill `context_length_exceeded` on BOTH stream: false and stream: true across all 4 routes.
    mock.mode.store(@backingInt(Mode.overflow_400), .release);
    for (cases) |tc| {
        for ([_]struct { stream: bool, body: []const u8 }{
            .{ .stream = false, .body = tc.body_false },
            .{ .stream = true, .body = tc.body_true },
        }) |sub| {
            capture.reset();
            const resp = try testHttpPostJsonWithHeaders(port, tc.path, auth_hdr, sub.body, &req_buf, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request\r\n"));
            try std.testing.expect(std.mem.indexOf(u8, resp, "HTTP/1.1 200 OK") == null);
            try std.testing.expect(std.mem.indexOf(u8, resp, "text/event-stream") == null);
            try std.testing.expectEqualStrings("application/json", extractHeaderValue(resp, "Content-Type") orelse "");

            const json = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
            try expectValidJson(json);

            if (tc.is_anthropic) {
                try std.testing.expectEqualStrings(
                    "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt exceeds max_seq_len\"}}",
                    json,
                );
            } else {
                try std.testing.expectEqualStrings(
                    "{\"error\":{\"message\":\"prompt exceeds max_seq_len\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
                    json,
                );
            }

            // Stateful `/v1/responses` slot must be rolled back (zero occupied slots!).
            for (srv.response_store) |*rec| {
                try std.testing.expect(!rec.occupied);
            }

            // Verify access_log recorded status 400 at `.info` without leaking secret or prompt text.
            const expected_stream_tag = if (sub.stream) " 400 stream=true err=\"prompt exceeds max_seq_len\"" else " 400 stream=false err=\"prompt exceeds max_seq_len\"";
            try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "WARN ") != null);
            try std.testing.expect(std.mem.indexOf(u8, capture.slice(), expected_stream_tag) != null);
            try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "c35-secret-key") == null);
            try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "SECRET_USER_PROMPT") == null);
        }
    }

    // Verify `access_log` also logs 400 at `.err` (`--log-level error`), and verify HTTP/1.1 keep-alive reuse after 400.
    {
        capture.reset();
        srv.config.log_level = .err;
        const r_err_lvl = try testHttpPostJsonWithHeaders(port, "/v1/messages", auth_hdr, cases[0].body_true, &req_buf, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_err_lvl, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expectEqual(@as(usize, 1), capture.lines);
        try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "WARN ") != null);
        try std.testing.expect(std.mem.indexOf(u8, capture.slice(), "POST /v1/messages 400 stream=true err=\"prompt exceeds max_seq_len\"") != null);
        srv.config.log_level = .info;

        // Keep-alive socket remains healthy after non-streaming 400 -> subsequent 200 succeeds on same fd.
        const ka_fd = try testConnectLoopback(port);
        defer _ = std.c.close(ka_fd);
        var w1 = FixedWriter.init(&req_buf);
        try w1.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ auth_hdr, cases[1].body_false.len, cases[1].body_false },
        );
        try testSendAll(ka_fd, w1.written());
        const r_ka_400 = try testRecvOneHttpResponse(ka_fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_ka_400, "HTTP/1.1 400 Bad Request\r\n"));

        mock.mode.store(@backingInt(Mode.cached_hit), .release);
        var w2 = FixedWriter.init(&req_buf);
        try w2.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ auth_hdr, cases[1].body_false.len, cases[1].body_false },
        );
        try testSendAll(ka_fd, w2.written());
        const r_ka_200 = try testRecvOneHttpResponse(ka_fd, &resp_buf);
        try std.testing.expect(std.mem.startsWith(u8, r_ka_200, "HTTP/1.1 200 OK\r\n"));
    }

    // 2. Verify `stream.setPromptTokensWithCached(100, 85)` across stream: false & stream: true on all 4 routes + access_log `cached=85`.
    mock.mode.store(@backingInt(Mode.cached_hit), .release);
    for (cases) |tc| {
        for ([_]struct { stream: bool, body: []const u8 }{
            .{ .stream = false, .body = tc.body_false },
            .{ .stream = true, .body = tc.body_true },
        }) |sub| {
            capture.reset();
            const resp = try testHttpPostJsonWithHeaders(port, tc.path, auth_hdr, sub.body, &req_buf, &resp_buf);
            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
            const body = extractHttpBody(resp) orelse return error.TestUnexpectedResult;
            if (sub.stream) {
                _ = try expectValidSseJsonFrames(body);
            } else {
                try expectValidJson(body);
            }
            if (tc.is_anthropic) {
                try std.testing.expect(std.mem.indexOf(u8, body, "\"input_tokens\":100") != null);
                try std.testing.expect(std.mem.indexOf(u8, body, "\"cache_read_input_tokens\":85") != null);
            } else if (std.mem.eql(u8, tc.path, "/v1/responses")) {
                try std.testing.expect(std.mem.indexOf(u8, body, "\"input_tokens\":100") != null);
                try std.testing.expect(std.mem.indexOf(u8, body, "\"input_tokens_details\":{\"cached_tokens\":85}") != null);
            } else {
                try std.testing.expect(std.mem.indexOf(u8, body, "\"prompt_tokens\":100") != null);
                try std.testing.expect(std.mem.indexOf(u8, body, "\"prompt_tokens_details\":{\"cached_tokens\":85}") != null);
            }
            try std.testing.expect(std.mem.indexOf(u8, capture.slice(), " 200 finish=stop prompt=100 cached=85 ") != null);
        }
    }

    // 3. Abrupt client disconnect on stream: true `/v1/responses` BEFORE `.prefill_done` rolls back stateful slot cleanly.
    mock.mode.store(@backingInt(Mode.hold_pre_prefill), .release);
    mock.hold_entered.store(false, .release);
    mock.hold_saw_cancel.store(false, .release);
    {
        const fd = try testConnectLoopback(port);
        var w = FixedWriter.init(&req_buf);
        try w.print(
            "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ auth_hdr, cases[2].body_true.len, cases[2].body_true },
        );
        try testSendAll(fd, w.written());
        var waited: usize = 0;
        while (!mock.hold_entered.load(.acquire) and waited < 500) : (waited += 1) sleepNs(1_000_000);
        try std.testing.expect(mock.hold_entered.load(.acquire));
        _ = std.c.close(fd);
    }
    const cancel_deadline = monotonicNowNs() + 1 * std.time.ns_per_s;
    while (monotonicNowNs() < cancel_deadline) {
        if (mock.hold_saw_cancel.load(.acquire) and srv.stats().active_requests == 0 and srv.stats().active_conns == 0) break;
        sleepNs(1_000_000);
    }
    try std.testing.expect(mock.hold_saw_cancel.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), srv.stats().active_requests);
    try std.testing.expectEqual(@as(usize, 0), srv.stats().active_conns);
    var occupied_after: usize = 0;
    for (srv.response_store) |*rec| {
        try std.testing.expect(rec.status != .in_progress);
        if (rec.occupied) occupied_after += 1;
    }
    // Only the 2 completed responses from section 2 remain; section 3's pre-prefill disconnect rolled back cleanly.
    try std.testing.expectEqual(@as(usize, 2), occupied_after);
}
