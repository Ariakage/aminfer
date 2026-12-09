//! OpenAI Chat/Completions/Responses & Anthropic Messages/Models JSON and streaming SSE
//! codecs, HMAC-SHA256 thinking signatures, stop-sequence holdback, and stateful response store.

const std = @import("std");
const power_mod = @import("../../platform/power.zig");
const ring = @import("../../runtime/ring.zig");
const rng_mod = @import("../../runtime/rng.zig");
const ngram_nvme = @import("../../spec/ngram_nvme.zig");
const grammar_mod = @import("../../spec/grammar.zig");
const chat_template = @import("../../model/chat_template.zig");
const types = @import("types.zig");
const framing = @import("framing_json.zig");
const request_parser = @import("request_parser.zig");
const kqueue_server = @import("kqueue_server.zig");
const access_log = @import("access_log.zig");

const AnthropicBlockState = types.AnthropicBlockState;
const AuxWorkerError = types.AuxWorkerError;
const ConnectionSlot = types.ConnectionSlot;
const EffectiveSeedSource = types.EffectiveSeedSource;
const EmbedRequest = types.EmbedRequest;
const EmbedResult = types.EmbedResult;
const Endpoint = types.Endpoint;
const Error = types.Error;
const FailureKind = types.FailureKind;
const FinishReason = types.FinishReason;
const IncompleteReason = types.IncompleteReason;
const InferenceJob = types.InferenceJob;
const InputItemRole = types.InputItemRole;
const JobKind = types.JobKind;
const MAX_ANTHROPIC_VERSION_BYTES = types.MAX_ANTHROPIC_VERSION_BYTES;
const MAX_MODEL_ID_BYTES = types.MAX_MODEL_ID_BYTES;
const MAX_NGRAM_DOMAIN_BYTES = types.MAX_NGRAM_DOMAIN_BYTES;
const MAX_RESPONSE_ID_BYTES = types.MAX_RESPONSE_ID_BYTES;
const MAX_STATEFUL_INPUT_ITEMS = types.MAX_STATEFUL_INPUT_ITEMS;
const MAX_STORED_TOOL_CALLS = types.MAX_STORED_TOOL_CALLS;
const MAX_TOOLS_PER_REQUEST = types.MAX_TOOLS_PER_REQUEST;
const ModelCapabilities = types.ModelCapabilities;
const ParseError = types.ParseError;
const ReasoningSummaryMode = types.ReasoningSummaryMode;
const RerankItem = types.RerankItem;
const RerankRequest = types.RerankRequest;
const ResponseRecordStatus = types.ResponseRecordStatus;
const STREAM_TX_HEADROOM_BYTES = types.STREAM_TX_HEADROOM_BYTES;
const StatefulInputItem = types.StatefulInputItem;
const StatefulResponseSlot = types.StatefulResponseSlot;
const StoredLoraAdapter = types.StoredLoraAdapter;
const StoredToolCall = types.StoredToolCall;
const parseModelTag = types.parseModelTag;
const FixedWriter = framing.FixedWriter;
const HttpHeadersResult = framing.HttpHeadersResult;
const JsonReader = framing.JsonReader;
const StreamChannel = framing.StreamChannel;
const ThinkSplitter = framing.ThinkSplitter;
const ToolCallParser = framing.ToolCallParser;
const ToolCallStreamEvent = framing.ToolCallStreamEvent;
const computeThinkingSignature = framing.computeThinkingSignature;
const extractConciseReasoningSummary = framing.extractConciseReasoningSummary;
const findTopLevelJsonStringField = framing.findTopLevelJsonStringField;
const formatRfc3339Utc = framing.formatRfc3339Utc;
const initThinkingHmac = framing.initThinkingHmac;
const monotonicNowNs = framing.monotonicNowNs;
const percentDecodeUrlPath = framing.percentDecodeUrlPath;
const unixTimestampSec = framing.unixTimestampSec;
const parseEmbeddingsRequest = request_parser.parseEmbeddingsRequest;
const parseInferenceRequestFullWithDefaults = request_parser.parseInferenceRequestFullWithDefaults;
const parseRerankRequest = request_parser.parseRerankRequest;
const parseSelectNgramDomainRequest = request_parser.parseSelectNgramDomainRequest;
const Server = kqueue_server.Server;

pub fn formatEmbeddingsResponse(
    req: *const EmbedRequest,
    vectors: []const f32,
    res: EmbedResult,
    out_buf: []u8,
) error{BufferTooSmall}![]const u8 {
    var w = FixedWriter.init(out_buf);
    try w.writeAll("{\"object\":\"list\",\"data\":[");
    for (0..req.input_count) |idx| {
        if (idx > 0) try w.writeByte(',');
        try w.print("{{\"object\":\"embedding\",\"index\":{d},\"embedding\":", .{idx});
        const vec = vectors[idx * res.dim .. (idx + 1) * res.dim];
        switch (req.encoding_format) {
            .float => {
                try w.writeByte('[');
                for (vec, 0..) |val, j| {
                    if (j > 0) try w.writeByte(',');
                    try w.print("{d:.6}", .{val});
                }
                try w.writeByte(']');
            },
            .base64 => {
                try w.writeByte('"');
                const raw_bytes: []const u8 = std.mem.sliceAsBytes(vec);
                const encoded_len = std.base64.standard.Encoder.calcSize(raw_bytes.len);
                if (w.remaining() < encoded_len + 1) return error.BufferTooSmall;
                _ = std.base64.standard.Encoder.encode(w.buf[w.pos .. w.pos + encoded_len], raw_bytes);
                w.pos += encoded_len;
                try w.writeByte('"');
            },
        }
        try w.writeByte('}');
    }
    try w.writeAll("],\"model\":\"");
    try w.writeJsonEscaped(req.model);
    try w.print("\",\"usage\":{{\"prompt_tokens\":{d},\"total_tokens\":{d}}}}}", .{
        res.prompt_tokens,
        res.prompt_tokens,
    });
    return w.written();
}

/// Zero-allocation JSON response formatter for `POST /v1/rerank`.
pub fn formatRerankResponse(
    req: *const RerankRequest,
    items: []const RerankItem,
    prompt_tokens: u32,
    out_buf: []u8,
) error{BufferTooSmall}![]const u8 {
    const limit = if (req.top_n) |tn| @min(items.len, @as(usize, tn)) else items.len;
    var w = FixedWriter.init(out_buf);
    try w.writeAll("{\"model\":\"");
    try w.writeJsonEscaped(req.model);
    try w.writeAll("\",\"results\":[");
    for (items[0..limit], 0..) |it, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{{\"index\":{d},\"relevance_score\":{d:.6}", .{ it.index, it.relevance_score });
        if (req.return_documents and it.index < req.document_count) {
            try w.writeAll(",\"document\":{\"text\":\"");
            try w.writeJsonEscaped(req.documents[it.index]);
            try w.writeAll("\"}");
        }
        try w.writeByte('}');
    }
    try w.print("],\"usage\":{{\"total_tokens\":{d}}}}}", .{prompt_tokens});
    return w.written();
}

/// Zero-allocation parser for `POST /v1/ngram-packs/select` (`{"domain":"<id>"}`).
pub fn normalizeApiPath(path: []const u8) []const u8 {
    if (std.mem.startsWith(u8, path, "/v1/")) {
        return path["/v1".len..];
    }
    return path;
}

pub fn isKnownRoute(raw_path: []const u8, norm_path: []const u8) bool {
    if (std.mem.eql(u8, raw_path, "/health")) return true;
    if (std.mem.eql(u8, norm_path, "/models")) return true;
    if (std.mem.startsWith(u8, norm_path, "/models/") and norm_path.len > "/models/".len) return true;
    if (std.mem.eql(u8, norm_path, "/ngram-packs") or std.mem.eql(u8, norm_path, "/ngram-packs/select")) return true;
    if (std.mem.eql(u8, norm_path, "/embeddings") or std.mem.eql(u8, norm_path, "/rerank")) return true;
    if (std.mem.eql(u8, norm_path, "/messages") or std.mem.eql(u8, norm_path, "/messages/count_tokens")) return true;
    if (std.mem.eql(u8, norm_path, "/chat/completions") or std.mem.eql(u8, norm_path, "/completions")) return true;
    if (std.mem.eql(u8, norm_path, "/responses") or std.mem.eql(u8, norm_path, "/responses/input_tokens")) return true;
    if (std.mem.startsWith(u8, norm_path, "/responses/")) {
        const rest = norm_path["/responses/".len..];
        if (std.mem.endsWith(u8, rest, "/cancel")) {
            const rid = rest[0 .. rest.len - "/cancel".len];
            return rid.len > 0 and std.mem.indexOfScalar(u8, rid, '/') == null;
        }
        if (std.mem.endsWith(u8, rest, "/input_items")) {
            const rid = rest[0 .. rest.len - "/input_items".len];
            return rid.len > 0 and std.mem.indexOfScalar(u8, rid, '/') == null;
        }
        return rest.len > 0 and std.mem.indexOfScalar(u8, rest, '/') == null;
    }
    return false;
}

pub fn corsOriginSlice(self: *const Server) ?[]const u8 {
    if (self.cors_allow_origin_len == 0) return null;
    return self.cors_allow_origin_buf[0..self.cors_allow_origin_len];
}

pub fn appendCorsResponseHeaders(self: *const Server, w: *FixedWriter, is_preflight: bool) error{BufferTooSmall}!void {
    const origin = corsOriginSlice(self) orelse return;
    try w.writeAll("Access-Control-Allow-Origin: ");
    try w.writeAll(origin);
    try w.writeAll("\r\n");
    if (is_preflight) {
        try w.writeAll(
            "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, OpenAI-Beta\r\n" ++
                "Access-Control-Max-Age: 86400\r\n",
        );
    } else {
        try w.writeAll("Access-Control-Expose-Headers: x-request-id, Content-Type\r\n");
    }
}

pub fn handleOptionsPreflight(self: *Server, slot: *ConnectionSlot) void {
    var hdr_buf: [1024]u8 = undefined;
    var w = FixedWriter.init(&hdr_buf);
    w.print("HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: {s}\r\n", .{
        if (slot.keep_alive) "keep-alive" else "close",
    }) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    appendCorsResponseHeaders(self, &w, true) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.writeAll("\r\n") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    slot.appendTx(w.written()) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    if (!slot.log_emitted) {
        slot.log_emitted = true;
        access_log.logHttpAccess(&self.config, slot, 204, monotonicNowNs());
    }
    slot.state = .draining_response;
    if (kqueue_server.internal.flushTx(self, slot) and slot.pendingTxLen() == 0) {
        kqueue_server.internal.finishHttpExchange(self, slot);
    }
}

pub fn writeHttpJsonOkHeadersAndSend(
    self: *Server,
    slot: *ConnectionSlot,
    body_len: usize,
    header_reserve: usize,
    seed_used: ?u64,
    seed_source: ?EffectiveSeedSource,
) void {
    var hdr_buf: [1024]u8 = undefined;
    var hw = FixedWriter.init(&hdr_buf);
    hw.print(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: {s}\r\n",
        .{ body_len, if (slot.keep_alive) "keep-alive" else "close" },
    ) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    if (seed_used) |su| {
        hw.print("X-Aminfer-Seed-Used: {d}\r\n", .{su}) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    }
    if (seed_source) |ss| {
        hw.print("X-Aminfer-Seed-Source: {s}\r\n", .{ss.name()}) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    }
    appendCorsResponseHeaders(self, &hw, false) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    hw.writeAll("\r\n") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    if (hw.pos > header_reserve) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    }
    const hdr_start = header_reserve - hw.pos;
    @memcpy(slot.tx_buf[hdr_start..header_reserve], hw.written());
    slot.tx_read_pos = hdr_start;
    slot.tx_write_pos = header_reserve + body_len;
    if (!slot.log_emitted) {
        slot.log_emitted = true;
        access_log.logHttpAccess(&self.config, slot, 200, monotonicNowNs());
    }
    slot.state = .draining_response;
    if (kqueue_server.internal.flushTx(self, slot) and slot.pendingTxLen() == 0) {
        kqueue_server.internal.finishHttpExchange(self, slot);
    }
}

pub fn validateAnthropicHeaders(self: *Server, slot: *ConnectionSlot, hdr: *const HttpHeadersResult) bool {
    if (hdr.anthropic_version) |ver| {
        if (ver.len == 0 or ver.len > MAX_ANTHROPIC_VERSION_BYTES) {
            sendErrorResponse(
                self,
                slot,
                400,
                "Bad Request",
                null,
                "invalid anthropic-version header",
                "invalid_request_error",
                "invalid_anthropic_version",
            );
            return false;
        }
    } else if (self.config.require_anthropic_version) {
        sendErrorResponse(
            self,
            slot,
            400,
            "Bad Request",
            null,
            "missing required anthropic-version header",
            "invalid_request_error",
            "missing_anthropic_version",
        );
        return false;
    }
    return true;
}

pub fn sendJsonResponse(
    self: *Server,
    slot: *ConnectionSlot,
    status_code: u16,
    reason: []const u8,
    allow_header: ?[]const u8,
    seed_used: ?u64,
    seed_source: ?EffectiveSeedSource,
    json_body: []const u8,
) void {
    var hdr_buf: [1024]u8 = undefined;
    var w = FixedWriter.init(&hdr_buf);
    w.print("HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: {s}\r\n", .{
        status_code,
        reason,
        json_body.len,
        if (slot.keep_alive) "keep-alive" else "close",
    }) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    if (allow_header) |allow| {
        w.print("Allow: {s}\r\n", .{allow}) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    }
    if (seed_used) |su| {
        w.print("X-Aminfer-Seed-Used: {d}\r\n", .{su}) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    }
    if (seed_source) |ss| {
        w.print("X-Aminfer-Seed-Source: {s}\r\n", .{ss.name()}) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    }
    appendCorsResponseHeaders(self, &w, false) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.writeAll("\r\n") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };

    slot.appendTx(w.written()) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    slot.appendTx(json_body) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    if (!slot.log_emitted) {
        slot.log_emitted = true;
        access_log.logHttpAccess(&self.config, slot, status_code, monotonicNowNs());
    }
    slot.state = .draining_response;
    if (kqueue_server.internal.flushTx(self, slot) and slot.pendingTxLen() == 0) {
        kqueue_server.internal.finishHttpExchange(self, slot);
    }
}

fn isAnthropicErrorRoute(slot: *const ConnectionSlot) bool {
    const path = slot.logPathSlice();
    if (path.len > 0) {
        const norm = normalizeApiPath(path);
        return std.mem.eql(u8, norm, "/messages") or std.mem.eql(u8, norm, "/messages/count_tokens");
    }
    return slot.endpoint == .messages;
}

pub fn sendErrorResponse(
    self: *Server,
    slot: *ConnectionSlot,
    status_code: u16,
    reason: []const u8,
    allow_header: ?[]const u8,
    message: []const u8,
    err_type: []const u8,
    err_code: []const u8,
) void {
    if (!slot.log_emitted) {
        slot.log_emitted = true;
        access_log.logHttpError(&self.config, slot, status_code, err_code, message, monotonicNowNs());
    }
    var body_buf: [1024]u8 = undefined;
    var w = FixedWriter.init(&body_buf);
    const write_ok = blk: {
        if (isAnthropicErrorRoute(slot)) {
            w.print("{{\"type\":\"error\",\"error\":{{\"type\":\"{s}\",\"message\":\"", .{err_type}) catch break :blk false;
            w.writeJsonEscaped(message) catch break :blk false;
            w.writeAll("\"}}") catch break :blk false;
        } else {
            w.writeAll("{\"error\":{\"message\":\"") catch break :blk false;
            w.writeJsonEscaped(message) catch break :blk false;
            w.print("\",\"type\":\"{s}\",\"code\":\"{s}\"}}}}", .{ err_type, err_code }) catch break :blk false;
        }
        break :blk true;
    };
    if (!write_ok) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    }
    sendJsonResponse(self, slot, status_code, reason, allow_header, null, null, w.written());
}

/// Per-`Server` lazily-created power/frequency/temperature sampler for
/// `GET /health` pollers (ADR-0030 item 4). Owned by `Server` so `Server.deinit`
/// releases the underlying `ami_power` CoreFoundation / IOReport / IOHID handles
/// on shutdown (after `Server.stop` joins the NetRunner thread) and concurrent
/// `Server` instances never share mutable global state.
///
/// Zero-steady-state-allocation contract: the first poll performs TWO samples
/// back-to-back (priming + one real delta window), so every lazy CoreFoundation
/// cache inside IOReport/IOHID initializes during that first poll. Subsequent
/// polls re-sample at most once per second and otherwise reuse the cached
/// serialized JSON verbatim, keeping `/health` allocation-free in steady state.
pub const HealthPowerState = struct {
    state: enum(u8) { unknown, live, dead } = .unknown,
    monitor: ?power_mod.PowerMonitor = null,
    last_sample_ms: i64 = 0,
    json_len: usize = 0,
    json_buf: [800]u8 = undefined,

    pub fn deinit(self: *HealthPowerState) void {
        if (self.monitor) |*mon| {
            mon.deinit();
            self.monitor = null;
        }
        self.state = .unknown;
        self.last_sample_ms = 0;
        self.json_len = 0;
    }

    /// Writes `,"power":{...}` (leading comma) when the sampler is live and a
    /// measured window exists. Any init/sample failure omits the key entirely
    /// rather than reporting silent zeros.
    pub fn writeSuffix(self: *HealthPowerState, w: *FixedWriter) error{BufferTooSmall}!void {
        switch (self.state) {
            .dead => return,
            .unknown => {
                self.monitor = power_mod.PowerMonitor.init() catch null;
                self.state = if (self.monitor != null) .live else .dead;
                const mon = &(self.monitor orelse return);
                // Burn the priming sample plus one real delta window NOW: all lazy
                // per-process IOReport/IOHID caches initialize inside this first
                // (unmeasured-warmup) poll, keeping steady-state allocation-free.
                var burn: power_mod.Snapshot = .{};
                mon.sample(&burn) catch return;
                mon.sample(&burn) catch return;
            },
            .live => {},
        }
        var mon = &(self.monitor orelse return);
        const now_ms = healthPowerNowMs();
        if (self.json_len == 0 or now_ms - self.last_sample_ms >= 1000) {
            var snap: power_mod.Snapshot = .{};
            mon.sample(&snap) catch return;
            self.last_sample_ms = now_ms;
            if (snap.window_ns > 0) {
                const body = snap.writeJson(self.json_buf[2..]);
                if (body.len > 0) {
                    self.json_buf[0] = ',';
                    self.json_buf[1] = '"';
                    // NOTE: writeJson emits `{...}`; we frame the key prefix below.
                    self.json_len = body.len + 2;
                }
            }
        }
        if (self.json_len == 0) return;
        // json_buf = `,"` + `{...}` — the key name is written here.
        try w.writeAll(self.json_buf[0..2]);
        try w.writeAll("power\":");
        try w.writeAll(self.json_buf[2..self.json_len]);
    }
};

fn healthPowerNowMs() i64 {
    return @intCast(monotonicNowNs() / 1_000_000);
}

pub fn handleHealth(self: *Server, slot: *ConnectionSlot) void {
    var body_buf: [3072]u8 = undefined;
    var w = FixedWriter.init(&body_buf);
    const steps = self.total_batch_steps.load(.acquire);
    const slot_tokens = self.total_slot_tokens.load(.acquire);
    const mean_bs: f64 = if (steps == 0)
        0.0
    else
        @as(f64, @floatFromInt(slot_tokens)) / @as(f64, @floatFromInt(steps));
    const tok_per_s: f64 = @as(f64, @floatFromInt(self.last_tok_per_s_x100.load(.acquire))) / 100.0;

    var ang_buf: [MAX_NGRAM_DOMAIN_BYTES]u8 = undefined;
    const ang_pack: []const u8 = if (self.ngramRegistry()) |reg| reg.defaultDomainId(&ang_buf) else "";

    w.writeAll("{\"status\":\"ok\",\"model\":\"") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.writeJsonEscaped(self.modelId()) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.print(
        "\",\"wired_mib\":{d},\"active_requests\":{d},\"active_batch_size\":{d},\"mean_batch_size\":{d:.2},\"prefix_hit_tokens\":{d}," ++
            "\"active_prefill_slots\":{d},\"active_decode_slots\":{d},\"tok_per_s\":{d:.2},\"decode_share\":{d:.2}," ++
            "\"prefix_cache_hits\":{d},\"retired_q8_chunks\":{d},\"ang_pack\":",
        .{
            self.wired_mib.load(.acquire),
            self.active_requests.load(.acquire),
            self.active_batch_size.load(.acquire),
            mean_bs,
            self.prefix_hit_tokens.load(.acquire),
            self.active_prefill_slots.load(.acquire),
            self.active_decode_slots.load(.acquire),
            tok_per_s,
            self.config.decode_share,
            self.prefix_hit_requests.load(.acquire),
            self.retired_q8_chunks.load(.acquire),
        },
    ) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    if (ang_pack.len == 0) {
        w.writeAll("null") catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    } else {
        w.writeByte('"') catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        w.writeJsonEscaped(ang_pack) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        w.writeByte('"') catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    }
    w.print(",\"tb_peers\":{d}", .{self.tb_peers.load(.acquire)}) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    self.health_power.writeSuffix(&w) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.writeByte('}') catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    sendJsonResponse(self, slot, 200, "OK", null, null, null, w.written());
}

pub fn handleNgramPacks(self: *Server, slot: *ConnectionSlot) void {
    var body_buf: [4096]u8 = undefined;
    var w = FixedWriter.init(&body_buf);
    const reg = self.ngramRegistry() orelse {
        w.writeAll("{\"object\":\"list\",\"default_domain\":null,\"pack_count\":0,\"cache_pages\":0,\"wired_bytes\":0,\"data\":[]}") catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        sendJsonResponse(self, slot, 200, "OK", null, null, null, w.written());
        return;
    };

    var infos: [ngram_nvme.MAX_DOMAIN_PACKS]ngram_nvme.DomainPackInfo = undefined;
    const count = reg.snapshotPacks(&infos);
    var def_buf: [MAX_NGRAM_DOMAIN_BYTES]u8 = undefined;
    const def_dom = reg.defaultDomainId(&def_buf);

    w.writeAll("{\"object\":\"list\",\"default_domain\":") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    if (def_dom.len == 0) {
        w.writeAll("null") catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    } else {
        w.writeByte('"') catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        w.writeJsonEscaped(def_dom) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        w.writeByte('"') catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    }
    w.print(",\"pack_count\":{d},\"cache_pages\":{d},\"wired_bytes\":{d},\"data\":[", .{
        count,
        reg.cachePageCount(),
        reg.totalWiredBytes(),
    }) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };

    for (infos[0..count], 0..) |*info, idx| {
        if (idx > 0) {
            w.writeByte(',') catch {
                kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
                return;
            };
        }
        w.writeAll("{\"domain\":\"") catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        w.writeJsonEscaped(info.domainIdSlice()) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        w.writeAll("\",\"corpus_id\":\"") catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        w.writeJsonEscaped(info.corpusIdSlice()) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
        w.print(
            "\",\"is_default\":{s},\"entries\":{d},\"buckets\":{d},\"min_ngram\":{d},\"max_ngram\":{d},\"generation\":{d},\"swaps\":{d},\"stats\":{{\"queries\":{d},\"hits\":{d},\"seed_hits\":{d},\"branch_hits\":{d},\"cache_hits\":{d},\"prefetch_submitted\":{d},\"prefetch_hits\":{d},\"nvme_reads\":{d},\"hit_rate\":{d:.4}}}}}",
            .{
                if (info.is_default) "true" else "false",
                info.total_entries,
                info.num_buckets,
                info.min_ngram,
                info.max_ngram,
                info.generation,
                info.swaps,
                info.stats.queries,
                info.stats.hits,
                info.stats.seed_hits,
                info.stats.branch_hits,
                info.stats.cache_hits,
                info.stats.prefetch_submitted,
                info.stats.prefetch_hits,
                info.stats.nvme_reads,
                info.stats.hitRate(),
            },
        ) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            return;
        };
    }

    w.writeAll("]}") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    sendJsonResponse(self, slot, 200, "OK", null, null, null, w.written());
}

pub fn handleNgramPacksSelect(self: *Server, slot: *ConnectionSlot, body: []const u8) void {
    var dom_buf: [MAX_NGRAM_DOMAIN_BYTES]u8 = undefined;
    const domain = parseSelectNgramDomainRequest(body, &dom_buf) catch |err| {
        const msg = switch (err) {
            error.InvalidJson => "invalid JSON request body",
            error.MissingRequiredField => "missing required field 'domain'",
            error.InvalidFieldValue => "invalid 'domain' value",
            error.BufferTooSmall => "domain identifier too long",
            error.DepthExceeded => "JSON nesting depth exceeded",
            error.UnsupportedFeature => "unsupported request feature",
            error.RemoteMediaNotSupported, error.InvalidMediaBase64, error.TooManyMediaItems, error.MediaTooLarge => "invalid 'domain' value",
        };
        sendErrorResponse(self, slot, 400, "Bad Request", null, msg, "invalid_request_error", "bad_request");
        return;
    };

    const reg = self.ngramRegistry() orelse {
        sendErrorResponse(self, slot, 404, "Not Found", null, "no ngram pack registry configured", "invalid_request_error", "ngram_registry_unavailable");
        return;
    };

    reg.selectDefaultDomain(domain) catch |err| switch (err) {
        error.InvalidDomainId => {
            sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid domain identifier", "invalid_request_error", "invalid_domain");
            return;
        },
        error.DomainNotFound => {
            sendErrorResponse(self, slot, 404, "Not Found", null, "domain pack not found", "invalid_request_error", "domain_not_found");
            return;
        },
    };

    var resp_buf: [256]u8 = undefined;
    var w = FixedWriter.init(&resp_buf);
    w.writeAll("{\"status\":\"ok\",\"default_domain\":\"") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.writeJsonEscaped(domain) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.writeAll("\"}") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    sendJsonResponse(self, slot, 200, "OK", null, null, null, w.written());
}

inline fn jsonBoolStr(b: bool) []const u8 {
    return if (b) "true" else "false";
}

inline fn sanitizeFiniteF64(v: f64) f64 {
    if (!std.math.isFinite(v) or v == 0.0) return 0.0;
    return v;
}

inline fn sanitizeFiniteF32(v: f32) f32 {
    if (!std.math.isFinite(v) or v == 0.0) return 0.0;
    return v;
}

pub fn writeModelCapabilitiesJson(w: *FixedWriter, caps: ModelCapabilities) error{BufferTooSmall}!void {
    try w.print(
        "{{\"chat\":{s},\"responses\":{s},\"messages\":{s},\"tool_calling\":{s},\"structured_outputs\":{s},\"reasoning\":{s},\"vision\":{s},\"embeddings\":{s},\"rerank\":{s},\"lora\":{s},\"speculative_decoding\":{s},\"moe\":{s}}}",
        .{
            jsonBoolStr(caps.chat),
            jsonBoolStr(caps.responses),
            jsonBoolStr(caps.messages),
            jsonBoolStr(caps.tool_calling),
            jsonBoolStr(caps.structured_outputs),
            jsonBoolStr(caps.reasoning),
            jsonBoolStr(caps.vision),
            jsonBoolStr(caps.embeddings),
            jsonBoolStr(caps.rerank),
            jsonBoolStr(caps.lora),
            jsonBoolStr(caps.speculative_decoding),
            jsonBoolStr(caps.moe),
        },
    );
}

pub fn writeBaseModelJson(self: *const Server, w: *FixedWriter) error{BufferTooSmall}!void {
    const base_id = self.modelId();
    const arch = self.modelArchSlice();
    const meta = self.model_detail;
    const live_wired = self.wired_mib.load(.monotonic);
    const effective_wired_mib = if (live_wired > 0) live_wired else meta.wired_mib;
    const safe_bpw = sanitizeFiniteF64(meta.effective_bits_per_weight);
    var ts_buf: [32]u8 = undefined;
    const created_at = formatRfc3339Utc(self.created_unix_sec, &ts_buf);
    const display_name = if (self.model_display_name_len > 0)
        self.model_display_name_buf[0..self.model_display_name_len]
    else
        base_id;
    const max_output: u32 = if (meta.max_output_tokens > 0) meta.max_output_tokens else meta.max_model_len;

    try w.writeAll("{\"id\":\"");
    try w.writeJsonEscaped(base_id);
    try w.writeAll("\",\"object\":\"model\",\"type\":\"model\",\"display_name\":\"");
    try w.writeJsonEscaped(display_name);
    try w.print("\",\"created\":{d},\"created_at\":\"{s}\",\"owned_by\":\"aminfer\",\"root\":\"", .{
        self.created_unix_sec,
        created_at,
    });
    try w.writeJsonEscaped(base_id);
    try w.writeAll("\",\"parent\":null,\"architecture\":\"");
    try w.writeJsonEscaped(arch);
    try w.print(
        "\",\"max_model_len\":{d},\"max_input_tokens\":{d},\"max_tokens\":{d},\"vocab_size\":{d},\"effective_bits_per_weight\":{d:.6},\"wired_mib\":{d},\"cold_bytes\":{d},\"capabilities\":",
        .{
            meta.max_model_len,
            meta.max_model_len,
            max_output,
            meta.vocab_size,
            safe_bpw,
            effective_wired_mib,
            meta.cold_bytes,
        },
    );
    try writeModelCapabilitiesJson(w, meta.capabilities);
    try w.writeByte('}');
}

pub fn writeLoraModelJson(
    self: *const Server,
    w: *FixedWriter,
    adp: *const StoredLoraAdapter,
) error{BufferTooSmall}!void {
    const base_id = self.modelId();
    const arch = self.modelArchSlice();
    const meta = self.model_detail;
    const safe_alpha = sanitizeFiniteF32(adp.lora_alpha);
    const safe_scale = sanitizeFiniteF32(adp.scale);
    var ts_buf: [32]u8 = undefined;
    const created_at = formatRfc3339Utc(self.created_unix_sec, &ts_buf);
    const max_output: u32 = if (meta.max_output_tokens > 0) meta.max_output_tokens else meta.max_model_len;

    try w.writeAll("{\"id\":\"");
    try w.writeJsonEscaped(base_id);
    try w.writeByte(':');
    try w.writeJsonEscaped(adp.nameSlice());
    try w.writeAll("\",\"object\":\"model\",\"type\":\"model\",\"display_name\":\"");
    if (adp.display_name_len > 0) {
        try w.writeJsonEscaped(adp.displayNameSlice());
    } else {
        try w.writeJsonEscaped(base_id);
        try w.writeByte(':');
        try w.writeJsonEscaped(adp.nameSlice());
    }
    try w.print("\",\"created\":{d},\"created_at\":\"{s}\",\"owned_by\":\"aminfer\",\"root\":\"", .{
        self.created_unix_sec,
        created_at,
    });
    try w.writeJsonEscaped(base_id);
    try w.writeAll("\",\"parent\":\"");
    try w.writeJsonEscaped(base_id);
    try w.writeAll("\",\"architecture\":\"");
    try w.writeJsonEscaped(arch);
    try w.print(
        "\",\"max_model_len\":{d},\"max_input_tokens\":{d},\"max_tokens\":{d},\"vocab_size\":{d},\"rank\":{d},\"lora_alpha\":{d:.6},\"scale\":{d:.6},\"wired_bytes\":{d},\"capabilities\":",
        .{
            meta.max_model_len,
            meta.max_model_len,
            max_output,
            meta.vocab_size,
            adp.rank,
            safe_alpha,
            safe_scale,
            adp.wired_bytes,
        },
    );
    try writeModelCapabilitiesJson(w, meta.capabilities);
    try w.writeByte('}');
}

pub fn modelItemIdAt(self: *const Server, idx: usize, buf: *[MAX_MODEL_ID_BYTES]u8) []const u8 {
    if (idx == 0) return self.modelId();
    const adp = &self.lora_adapters_storage[idx - 1];
    return std.fmt.bufPrint(buf, "{s}:{s}", .{ self.modelId(), adp.nameSlice() }) catch self.modelId();
}

pub fn writeModelItemAt(self: *const Server, w: *FixedWriter, idx: usize) error{BufferTooSmall}!void {
    if (idx == 0) {
        try writeBaseModelJson(self, w);
    } else {
        try writeLoraModelJson(self, w, &self.lora_adapters_storage[idx - 1]);
    }
}

pub fn writeModelsListJson(
    self: *const Server,
    w: *FixedWriter,
    limit: usize,
    after_id: ?[]const u8,
    before_id: ?[]const u8,
) error{BufferTooSmall}!void {
    const total: usize = 1 + @as(usize, self.lora_adapter_count);
    var id_tmp: [MAX_MODEL_ID_BYTES]u8 = undefined;

    var range_start: usize = 0;
    var range_end: usize = total;
    if (after_id) |aid| {
        var matched: ?usize = null;
        for (0..total) |i| {
            if (std.mem.eql(u8, modelItemIdAt(self, i, &id_tmp), aid)) {
                matched = i;
                break;
            }
        }
        range_start = if (matched) |m| m + 1 else total;
    }
    if (before_id) |bid| {
        var matched: ?usize = null;
        for (0..total) |i| {
            if (std.mem.eql(u8, modelItemIdAt(self, i, &id_tmp), bid)) {
                matched = i;
                break;
            }
        }
        range_end = if (matched) |m| @max(range_start, m) else range_start;
    }

    const slice_start: usize, const slice_end: usize, const has_more: bool = if (before_id != null and after_id == null) blk: {
        const se = range_end;
        const ss = if (range_end - range_start > limit) range_end - limit else range_start;
        break :blk .{ ss, se, ss > range_start };
    } else blk: {
        const ss = range_start;
        const se = @min(range_end, range_start + limit);
        break :blk .{ ss, se, se < range_end };
    };

    try w.writeAll("{\"object\":\"list\",\"data\":[");
    var idx = slice_start;
    while (idx < slice_end) : (idx += 1) {
        if (idx > slice_start) try w.writeByte(',');
        try writeModelItemAt(self, w, idx);
    }
    try w.writeAll("],\"first_id\":");
    if (slice_start < slice_end) {
        try w.writeByte('"');
        try w.writeJsonEscaped(modelItemIdAt(self, slice_start, &id_tmp));
        try w.writeByte('"');
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\"last_id\":");
    if (slice_start < slice_end) {
        try w.writeByte('"');
        try w.writeJsonEscaped(modelItemIdAt(self, slice_end - 1, &id_tmp));
        try w.writeByte('"');
    } else {
        try w.writeAll("null");
    }
    try w.print(",\"has_more\":{s}}}", .{jsonBoolStr(has_more)});
}

pub fn sendModelJsonOrError(self: *Server, slot: *ConnectionSlot, json_body: []const u8) void {
    if (json_body.len + 768 > slot.tx_buf.len) {
        sendErrorResponse(self, slot, 500, "Internal Server Error", null, "model response exceeds slot tx buffer", "server_error", "response_too_large");
        return;
    }
    sendJsonResponse(self, slot, 200, "OK", null, null, null, json_body);
}

pub fn handleModels(self: *Server, slot: *ConnectionSlot, query: []const u8) void {
    var limit: usize = 20;
    var after_buf: [MAX_MODEL_ID_BYTES]u8 = undefined;
    var after_id: ?[]const u8 = null;
    var before_buf: [MAX_MODEL_ID_BYTES]u8 = undefined;
    var before_id: ?[]const u8 = null;

    if (query.len > 0) {
        var pairs = std.mem.splitScalar(u8, query, '&');
        while (pairs.next()) |pair| {
            if (pair.len == 0) continue;
            const eq = std.mem.indexOfScalar(u8, pair, '=');
            const k = if (eq) |e| pair[0..e] else pair;
            const v = if (eq) |e| pair[e + 1 ..] else "";
            if (std.mem.eql(u8, k, "limit")) {
                const parsed = std.fmt.parseInt(i64, v, 10) catch {
                    sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid limit query parameter", "invalid_request_error", "invalid_limit");
                    return;
                };
                if (parsed <= 0 or parsed > 1000) {
                    sendErrorResponse(self, slot, 400, "Bad Request", null, "limit must be between 1 and 1000", "invalid_request_error", "invalid_limit");
                    return;
                }
                limit = @intCast(parsed);
            } else if (std.mem.eql(u8, k, "after_id")) {
                if (v.len > 0) {
                    after_id = percentDecodeUrlPath(v, &after_buf) catch |err| switch (err) {
                        error.InvalidPercentEncoding => {
                            sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid percent-encoded after_id", "invalid_request_error", "invalid_cursor");
                            return;
                        },
                        error.BufferTooSmall => "__nonmatching__",
                    };
                }
            } else if (std.mem.eql(u8, k, "before_id")) {
                if (v.len > 0) {
                    before_id = percentDecodeUrlPath(v, &before_buf) catch |err| switch (err) {
                        error.InvalidPercentEncoding => {
                            sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid percent-encoded before_id", "invalid_request_error", "invalid_cursor");
                            return;
                        },
                        error.BufferTooSmall => "__nonmatching__",
                    };
                }
            }
        }
    }

    const HEADER_RESERVE: usize = 768;
    if (slot.tx_buf.len <= HEADER_RESERVE) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    }
    var bw = FixedWriter.init(slot.tx_buf[HEADER_RESERVE..]);
    writeModelsListJson(self, &bw, limit, after_id, before_id) catch {
        sendErrorResponse(self, slot, 500, "Internal Server Error", null, "models list exceeds response buffer", "server_error", "response_too_large");
        return;
    };
    writeHttpJsonOkHeadersAndSend(self, slot, bw.pos, HEADER_RESERVE, null, null);
}

pub fn handleModelById(self: *Server, slot: *ConnectionSlot, raw_id: []const u8) void {
    var decoded_buf: [MAX_MODEL_ID_BYTES]u8 = undefined;
    const decoded_id = percentDecodeUrlPath(raw_id, &decoded_buf) catch |err| switch (err) {
        error.InvalidPercentEncoding => {
            sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid percent-encoded model identifier", "invalid_request_error", "invalid_model_id");
            return;
        },
        error.BufferTooSmall => {
            sendErrorResponse(self, slot, 404, "Not Found", null, "model not found", "invalid_request_error", "model_not_found");
            return;
        },
    };

    const base_id = self.modelId();
    var body_buf: [4096]u8 = undefined;
    var w = FixedWriter.init(&body_buf);

    if (std.mem.eql(u8, decoded_id, base_id)) {
        writeBaseModelJson(self, &w) catch {
            sendErrorResponse(self, slot, 500, "Internal Server Error", null, "model detail exceeds response buffer", "server_error", "response_too_large");
            return;
        };
    } else if (decoded_id.len > base_id.len + 1 and
        std.mem.startsWith(u8, decoded_id, base_id) and
        decoded_id[base_id.len] == ':')
    {
        const adp_name = decoded_id[base_id.len + 1 ..];
        const matched: ?*const StoredLoraAdapter = for (self.lora_adapters_storage[0..self.lora_adapter_count]) |*adp| {
            if (std.mem.eql(u8, adp.nameSlice(), adp_name)) break adp;
        } else null;
        const adp = matched orelse {
            sendErrorResponse(self, slot, 404, "Not Found", null, "model not found", "invalid_request_error", "model_not_found");
            return;
        };
        writeLoraModelJson(self, &w, adp) catch {
            sendErrorResponse(self, slot, 500, "Internal Server Error", null, "model detail exceeds response buffer", "server_error", "response_too_large");
            return;
        };
    } else {
        sendErrorResponse(self, slot, 404, "Not Found", null, "model not found", "invalid_request_error", "model_not_found");
        return;
    }

    sendModelJsonOrError(self, slot, w.written());
}

// -----------------------------------------------------------------------
// C18 / C21 synchronous handlers: count_tokens, embeddings, rerank,
// stateful /v1/responses/{id} GET / DELETE / cancel
// -----------------------------------------------------------------------

pub fn sendParseErrorResponse(self: *Server, slot: *ConnectionSlot, err: ParseError) void {
    const msg = switch (err) {
        error.InvalidJson => "invalid JSON request body",
        error.MissingRequiredField => "missing required field in request body",
        error.InvalidFieldValue => "invalid parameter value in request body",
        error.UnsupportedFeature => "unsupported request feature",
        error.BufferTooSmall => "prompt exceeds preallocated slot buffer",
        error.DepthExceeded => "JSON nesting depth exceeded",
        error.RemoteMediaNotSupported => "remote media URLs are not supported; provide base64 data",
        error.InvalidMediaBase64 => "invalid base64 media data",
        error.TooManyMediaItems => "too many media items in request",
        error.MediaTooLarge => "decoded media exceeds preallocated max_media_bytes",
    };
    const err_code = switch (err) {
        error.BufferTooSmall, error.MediaTooLarge => "payload_too_large",
        error.RemoteMediaNotSupported => "unsupported_media_url",
        error.InvalidMediaBase64 => "invalid_media",
        error.TooManyMediaItems => "too_many_media_items",
        else => "bad_request",
    };
    const code: u16 = if (err == error.BufferTooSmall or err == error.MediaTooLarge) 413 else 400;
    const reason = if (code == 413) "Payload Too Large" else "Bad Request";
    sendErrorResponse(self, slot, code, reason, null, msg, "invalid_request_error", err_code);
}

pub fn handleMessagesCountTokens(self: *Server, slot: *ConnectionSlot, body: []const u8) void {
    const parsed = parseInferenceRequestFullWithDefaults(
        .messages,
        body,
        self.modelId(),
        &self.config.chat_template,
        null,
        null,
        slot.nonstream_content_buf,
        &self.signature_key,
        self.fim_tokens.asFimTokens(),
        self.tokenizer(),
        slot.media_buf,
        self.config.loop_cd_defaults,
        slot.prompt_buf,
        &slot.model_buf,
    ) catch |err| {
        sendParseErrorResponse(self, slot, err);
        return;
    };

    const tok = self.tokenizer() orelse {
        sendErrorResponse(
            self,
            slot,
            501,
            "Not Implemented",
            null,
            "native tokenizer not attached for /v1/messages/count_tokens",
            "api_error",
            "tokenizer_unavailable",
        );
        return;
    };

    const prompt_bytes = slot.prompt_buf[0..parsed.prompt_len];
    const spans_opt: ?[]const chat_template.PromptSpan = if (parsed.prompt_span_count > 0)
        parsed.promptSpansSlice()
    else
        null;
    const ids = chat_template.encodePromptSpansWithScratch(tok, &self.aux_encode_scratch, prompt_bytes, spans_opt, self.aux_token_ids) catch {
        sendErrorResponse(
            self,
            slot,
            413,
            "Payload Too Large",
            null,
            "prompt exceeds preallocated token counting capacity",
            "invalid_request_error",
            "token_limit_exceeded",
        );
        return;
    };

    var resp_buf: [128]u8 = undefined;
    var w = FixedWriter.init(&resp_buf);
    w.print("{{\"input_tokens\":{d}}}", .{ids.len}) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    sendJsonResponse(self, slot, 200, "OK", null, null, null, w.written());
}

pub fn handleResponsesInputTokens(self: *Server, slot: *ConnectionSlot, body: []const u8) void {
    var prior_chatml: ?[]const u8 = null;
    var prior_spans: ?[]const chat_template.PromptSpan = null;
    var prev_probe_buf: [MAX_RESPONSE_ID_BYTES]u8 = undefined;
    if (findTopLevelJsonStringField(body, "previous_response_id", &prev_probe_buf)) |prev_id| {
        if (prev_id.len > 0) {
            const prev_rec = findStatefulResponseById(self, prev_id) orelse {
                sendErrorResponse(
                    self,
                    slot,
                    404,
                    "Not Found",
                    null,
                    "previous_response_id not found or evicted",
                    "invalid_request_error",
                    "response_not_found",
                );
                return;
            };
            if (prev_rec.transcript_corrupt or prev_rec.status != .completed or prev_rec.chatml_len == 0) {
                sendErrorResponse(
                    self,
                    slot,
                    409,
                    "Conflict",
                    null,
                    "previous_response_id transcript is incomplete or truncated",
                    "invalid_request_error",
                    "incomplete_previous_response",
                );
                return;
            }
            prior_chatml = prev_rec.chatml_buf[0..prev_rec.chatml_len];
            if (prev_rec.chatml_span_count > 0) {
                prior_spans = prev_rec.chatmlSpansSlice();
            }
        }
    }

    const parsed = parseInferenceRequestFullWithDefaults(
        .responses,
        body,
        self.modelId(),
        &self.config.chat_template,
        prior_chatml,
        prior_spans,
        slot.nonstream_content_buf,
        &self.signature_key,
        self.fim_tokens.asFimTokens(),
        self.tokenizer(),
        slot.media_buf,
        self.config.loop_cd_defaults,
        slot.prompt_buf,
        &slot.model_buf,
    ) catch |err| {
        sendParseErrorResponse(self, slot, err);
        return;
    };

    const tok = self.tokenizer() orelse {
        sendErrorResponse(
            self,
            slot,
            501,
            "Not Implemented",
            null,
            "native tokenizer not attached for /v1/responses/input_tokens",
            "api_error",
            "tokenizer_unavailable",
        );
        return;
    };

    const prompt_bytes = slot.prompt_buf[0..parsed.prompt_len];
    const r_spans_opt: ?[]const chat_template.PromptSpan = if (parsed.prompt_span_count > 0)
        parsed.promptSpansSlice()
    else
        null;
    const ids = chat_template.encodePromptSpansWithScratch(tok, &self.aux_encode_scratch, prompt_bytes, r_spans_opt, self.aux_token_ids) catch {
        sendErrorResponse(
            self,
            slot,
            413,
            "Payload Too Large",
            null,
            "prompt exceeds preallocated token counting capacity",
            "invalid_request_error",
            "token_limit_exceeded",
        );
        return;
    };

    var resp_buf: [128]u8 = undefined;
    var w = FixedWriter.init(&resp_buf);
    w.print("{{\"object\":\"response.input_tokens\",\"input_tokens\":{d}}}", .{ids.len}) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    sendJsonResponse(self, slot, 200, "OK", null, null, null, w.written());
}

pub fn admitAuxWorkerRequest(
    self: *Server,
    slot: *ConnectionSlot,
    kind: JobKind,
    embed_req_opt: ?EmbedRequest,
    rerank_req_opt: ?RerankRequest,
) void {
    const current_active = self.active_requests.load(.acquire);
    if (current_active >= self.config.max_active_requests or self.job_ring.isFull()) {
        _ = self.rejected_503_count.fetchAdd(1, .monotonic);
        sendErrorResponse(
            self,
            slot,
            503,
            "Service Unavailable",
            null,
            "server busy: all preallocated request slots are in use",
            "server_error",
            "server_overloaded",
        );
        return;
    }

    slot.generation +%= 1;
    slot.request_id = self.next_request_id;
    self.next_request_id +%= 1;
    slot.aux_kind = kind;
    slot.aux_response_len = 0;
    slot.aux_err = .none;
    slot.stream = false;
    if (embed_req_opt) |er| slot.embed_req = er;
    if (rerank_req_opt) |rr| slot.rerank_req = rr;
    slot.cancelled.store(false, .release);
    while (slot.token_ring.tryPop() != null) {}

    slot.worker_active.store(true, .release);
    slot.state = .streaming_active;
    slot.request_counted = true;
    _ = self.active_requests.fetchAdd(1, .acq_rel);
    _ = self.total_requests.fetchAdd(1, .monotonic);

    const model_tag = if (kind == .embeddings) slot.embed_req.model_tag else slot.rerank_req.model_tag;
    const job = InferenceJob{
        .slot_index = slot.index,
        .generation = slot.generation,
        .request_id = slot.request_id,
        .kind = kind,
        .endpoint = .completions,
        .prompt = "",
        .rng = &slot.rng,
        .seed_used = 0,
        .seed_source = .greedy,
        .max_tokens = 0,
        .temperature = 0.0,
        .stream = false,
        .ignore_eos = false,
        .enable_thinking = false,
        .model_base = model_tag.base,
        .lora_adapter = model_tag.adapter,
    };

    if (!self.job_ring.tryPush(job)) {
        slot.worker_active.store(false, .release);
        kqueue_server.internal.releaseRequestCount(self, slot);
        _ = self.rejected_503_count.fetchAdd(1, .monotonic);
        slot.keep_alive = false;
        sendErrorResponse(
            self,
            slot,
            503,
            "Service Unavailable",
            null,
            "server busy: inference job queue full",
            "server_error",
            "server_overloaded",
        );
        return;
    }

    kqueue_server.internal.wakeWorkerLoop(self);
}

pub fn sendAuxErrorResponse(self: *Server, slot: *ConnectionSlot, err_kind: AuxWorkerError) void {
    switch (err_kind) {
        .none => kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false),
        .unavailable => sendErrorResponse(
            self,
            slot,
            501,
            "Not Implemented",
            null,
            if (slot.aux_kind == .embeddings) "embeddings backend not configured" else "rerank backend not configured",
            "api_error",
            if (slot.aux_kind == .embeddings) "embeddings_unavailable" else "rerank_unavailable",
        ),
        .payload_too_large => sendErrorResponse(
            self,
            slot,
            413,
            "Payload Too Large",
            null,
            "request input exceeds preallocated backend scratch capacity",
            "invalid_request_error",
            "payload_too_large",
        ),
        .embed_failed => sendErrorResponse(
            self,
            slot,
            500,
            "Internal Server Error",
            null,
            "embedding computation failed",
            "server_error",
            "embedding_failed",
        ),
        .embed_invalid_dim => sendErrorResponse(
            self,
            slot,
            500,
            "Internal Server Error",
            null,
            "invalid embedding dimension returned by backend",
            "server_error",
            "embedding_failed",
        ),
        .rerank_failed => sendErrorResponse(
            self,
            slot,
            500,
            "Internal Server Error",
            null,
            "rerank computation failed",
            "server_error",
            "rerank_failed",
        ),
        .tx_overflow => sendErrorResponse(
            self,
            slot,
            500,
            "Internal Server Error",
            null,
            if (slot.aux_kind == .embeddings) "embeddings response exceeds tx buffer" else "rerank response exceeds tx buffer",
            "server_error",
            "tx_overflow",
        ),
    }
}

pub fn handleEmbeddings(self: *Server, slot: *ConnectionSlot, body: []const u8) void {
    const scratch_buf = if (slot.nonstream_content_buf.len >= slot.prompt_buf.len)
        slot.nonstream_content_buf
    else
        slot.prompt_buf;
    const req = parseEmbeddingsRequest(
        body,
        self.modelId(),
        &slot.model_buf,
        scratch_buf,
    ) catch |err| {
        const msg = switch (err) {
            error.InvalidJson => "invalid JSON request body",
            error.MissingRequiredField => "missing required field 'input'",
            error.InvalidFieldValue => "invalid field value in embeddings request",
            error.BufferTooSmall => "embeddings request exceeds preallocated scratch capacity",
            error.DepthExceeded => "JSON nesting depth exceeded",
            error.UnsupportedFeature => "unsupported embeddings feature",
            error.RemoteMediaNotSupported, error.InvalidMediaBase64, error.TooManyMediaItems, error.MediaTooLarge => "invalid embeddings media field",
        };
        const code: u16 = if (err == error.BufferTooSmall or err == error.MediaTooLarge) 413 else 400;
        const reason = if (code == 413) "Payload Too Large" else "Bad Request";
        sendErrorResponse(self, slot, code, reason, null, msg, "invalid_request_error", "bad_request");
        return;
    };

    if (self.embedding_handler == null) {
        sendErrorResponse(
            self,
            slot,
            501,
            "Not Implemented",
            null,
            "embeddings backend not configured",
            "api_error",
            "embeddings_unavailable",
        );
        return;
    }

    // Offload `embedFn` execution onto the worker thread via `job_ring` (`F7`)
    // so `kqueue` never acquires `model_mutex`.
    admitAuxWorkerRequest(self, slot, .embeddings, req, null);
}

pub fn handleRerank(self: *Server, slot: *ConnectionSlot, body: []const u8) void {
    const scratch_buf = if (slot.nonstream_content_buf.len >= slot.prompt_buf.len)
        slot.nonstream_content_buf
    else
        slot.prompt_buf;
    const req = parseRerankRequest(
        body,
        self.modelId(),
        &slot.model_buf,
        scratch_buf,
    ) catch |err| {
        const msg = switch (err) {
            error.InvalidJson => "invalid JSON request body",
            error.MissingRequiredField => "missing required field 'query' or 'documents'",
            error.InvalidFieldValue => "invalid field value in rerank request",
            error.BufferTooSmall => "rerank request exceeds preallocated scratch capacity",
            error.DepthExceeded => "JSON nesting depth exceeded",
            error.UnsupportedFeature => "unsupported rerank feature",
            error.RemoteMediaNotSupported, error.InvalidMediaBase64, error.TooManyMediaItems, error.MediaTooLarge => "invalid rerank media field",
        };
        const code: u16 = if (err == error.BufferTooSmall or err == error.MediaTooLarge) 413 else 400;
        const reason = if (code == 413) "Payload Too Large" else "Bad Request";
        sendErrorResponse(self, slot, code, reason, null, msg, "invalid_request_error", "bad_request");
        return;
    };

    if (self.rerank_handler == null) {
        sendErrorResponse(
            self,
            slot,
            501,
            "Not Implemented",
            null,
            "rerank backend not configured",
            "api_error",
            "rerank_unavailable",
        );
        return;
    }

    // Offload `rerankFn` execution onto the worker thread via `job_ring` (`F7`)
    // so `kqueue` never acquires `model_mutex`.
    admitAuxWorkerRequest(self, slot, .rerank, null, req);
}

pub fn findStatefulResponseById(self: *Server, resp_id: []const u8) ?*StatefulResponseSlot {
    for (self.response_store) |*rec| {
        if (rec.occupied and std.mem.eql(u8, rec.idSlice(), resp_id)) {
            rec.lru_tick = self.response_lru_clock;
            self.response_lru_clock +%= 1;
            return rec;
        }
    }
    return null;
}

/// Allocates or LRU-evicts (`evict_first`) a preallocated fixed slot for a `/v1/responses` record.
/// Never evicts active `.in_progress` slots (`C18`/`W24`).
pub fn allocStatefulResponseSlot(self: *Server) ?u16 {
    if (self.response_store.len == 0) return null;
    var victim_idx: ?usize = null;
    var oldest_tick: u64 = std.math.maxInt(u64);
    for (self.response_store, 0..) |*rec, idx| {
        if (!rec.occupied) {
            return @intCast(idx);
        }
        // Only completed/cancelled/failed/incomplete slots are eligible for eviction.
        if (rec.status != .in_progress and rec.lru_tick < oldest_tick) {
            oldest_tick = rec.lru_tick;
            victim_idx = idx;
        }
    }
    return if (victim_idx) |vi| @intCast(vi) else null;
}

pub fn writeResponsesOutputArrayJson(
    bw: *FixedWriter,
    request_id: u64,
    item_status: []const u8,
    reasoning: []const u8,
    content: []const u8,
    summary_mode: ReasoningSummaryMode,
    has_tools: bool,
    tool_calls: []const StoredToolCall,
) error{BufferTooSmall}!void {
    try bw.writeByte('[');
    var need_comma = false;
    if (reasoning.len > 0) {
        try bw.print("{{\"id\":\"rs_{d}\",\"type\":\"reasoning\",\"status\":\"completed\",", .{request_id});
        try bw.writeAll("\"content\":[{\"type\":\"reasoning_text\",\"text\":\"");
        try bw.writeJsonEscaped(reasoning);
        try bw.writeAll("\"}],\"summary\":[");
        switch (summary_mode) {
            .none => {},
            .auto, .detailed => {
                try bw.writeAll("{\"type\":\"summary_text\",\"text\":\"");
                try bw.writeJsonEscaped(reasoning);
                try bw.writeAll("\"}");
            },
            .concise => {
                var cbuf: [320]u8 = undefined;
                const concise = extractConciseReasoningSummary(reasoning, &cbuf);
                if (concise.len > 0) {
                    try bw.writeAll("{\"type\":\"summary_text\",\"text\":\"");
                    try bw.writeJsonEscaped(concise);
                    try bw.writeAll("\"}");
                }
            },
        }
        try bw.writeAll("]}");
        need_comma = true;
    }
    if (content.len > 0 or !has_tools) {
        if (need_comma) try bw.writeByte(',');
        try bw.print(
            "{{\"id\":\"msg_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"{s}\",\"content\":[{{\"type\":\"output_text\",\"text\":\"",
            .{ request_id, item_status },
        );
        try bw.writeJsonEscaped(content);
        try bw.writeAll("\"}]}");
        need_comma = true;
    }
    for (tool_calls, 0..) |*tc, idx| {
        if (need_comma) try bw.writeByte(',');
        try bw.print("{{\"id\":\"fc_{d}_{d}\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"", .{
            request_id,
            idx,
        });
        try bw.writeJsonEscaped(tc.idSlice());
        try bw.writeAll("\",\"name\":\"");
        try bw.writeJsonEscaped(tc.nameSlice());
        try bw.writeAll("\",\"arguments\":\"");
        try bw.writeJsonEscaped(if (tc.args_len > 0) tc.argsSlice() else "{}");
        try bw.writeAll("\"}");
        need_comma = true;
    }
    try bw.writeByte(']');
}

pub fn writeResponseObjectJson(bw: *FixedWriter, rec: *const StatefulResponseSlot) error{BufferTooSmall}!void {
    try bw.writeAll("{\"id\":\"");
    try bw.writeJsonEscaped(rec.idSlice());
    try bw.print("\",\"object\":\"response\",\"created_at\":{d},\"status\":\"{s}\",\"model\":\"", .{
        rec.created_unix,
        rec.status.name(),
    });
    try bw.writeJsonEscaped(rec.modelSlice());
    try bw.print("\",\"seed_used\":{d},\"seed_source\":\"{s}\"", .{
        rec.seed_used,
        rec.seed_source.name(),
    });
    if (rec.status == .incomplete and rec.incomplete_reason != .none) {
        try bw.print(",\"incomplete_details\":{{\"reason\":\"{s}\"}}", .{rec.incomplete_reason.name()});
    }
    if (rec.previous_id_len > 0) {
        try bw.writeAll(",\"previous_response_id\":\"");
        try bw.writeJsonEscaped(rec.previousIdSlice());
        try bw.writeByte('"');
    }
    const reasoning = rec.reasoning_buf[0..rec.reasoning_len];
    const content = rec.content_buf[0..rec.content_len];
    try bw.writeAll(",\"output\":");
    try writeResponsesOutputArrayJson(
        bw,
        rec.request_id,
        rec.status.name(),
        reasoning,
        content,
        rec.reasoning_summary,
        rec.tool_call_count > 0,
        rec.tool_calls[0..rec.tool_call_count],
    );

    const total_tokens = rec.prompt_tokens +| rec.completion_tokens;
    try bw.writeAll(",\"output_text\":\"");
    try bw.writeJsonEscaped(content);
    try bw.print(
        "\",\"usage\":{{\"input_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}},\"output_tokens\":{d},\"output_tokens_details\":{{\"reasoning_tokens\":{d}}},\"total_tokens\":{d}}}}}",
        .{
            rec.prompt_tokens,
            rec.cached_tokens,
            rec.completion_tokens,
            rec.reasoning_tokens,
            total_tokens,
        },
    );
}

pub fn handleResponseGet(self: *Server, slot: *ConnectionSlot, resp_id: []const u8) void {
    const rec = findStatefulResponseById(self, resp_id) orelse {
        sendErrorResponse(self, slot, 404, "Not Found", null, "response not found", "invalid_request_error", "response_not_found");
        return;
    };
    const HEADER_RESERVE: usize = 768;
    if (slot.tx_buf.len <= HEADER_RESERVE) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    }
    var bw = FixedWriter.init(slot.tx_buf[HEADER_RESERVE..]);
    writeResponseObjectJson(&bw, rec) catch {
        sendErrorResponse(self, slot, 500, "Internal Server Error", null, "response exceeds tx buffer", "server_error", "tx_overflow");
        return;
    };
    writeHttpJsonOkHeadersAndSend(self, slot, bw.pos, HEADER_RESERVE, null, null);
}

pub const InputItemsOrder = enum { asc, desc };

pub fn formatInputItemId(item: *const StatefulInputItem, buf: *[48]u8) []const u8 {
    return std.fmt.bufPrint(buf, "msg_{d}_{d}", .{ item.origin_request_id, item.origin_item_idx }) catch "msg_0_0";
}

pub fn handleResponseInputItems(
    self: *Server,
    slot: *ConnectionSlot,
    resp_id: []const u8,
    query: []const u8,
) void {
    var limit: usize = 20;
    var order: InputItemsOrder = .desc;
    var after_buf: [64]u8 = undefined;
    var after_id: ?[]const u8 = null;

    if (query.len > 0) {
        var pairs = std.mem.splitScalar(u8, query, '&');
        while (pairs.next()) |pair| {
            if (pair.len == 0) continue;
            const eq = std.mem.indexOfScalar(u8, pair, '=');
            const k = if (eq) |e| pair[0..e] else pair;
            const v = if (eq) |e| pair[e + 1 ..] else "";
            if (std.mem.eql(u8, k, "limit")) {
                const parsed = std.fmt.parseInt(i64, v, 10) catch {
                    sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid limit query parameter", "invalid_request_error", "invalid_limit");
                    return;
                };
                if (parsed <= 0 or parsed > 100) {
                    sendErrorResponse(self, slot, 400, "Bad Request", null, "limit must be between 1 and 100", "invalid_request_error", "invalid_limit");
                    return;
                }
                limit = @intCast(parsed);
            } else if (std.mem.eql(u8, k, "order")) {
                if (std.mem.eql(u8, v, "asc")) {
                    order = .asc;
                } else if (std.mem.eql(u8, v, "desc")) {
                    order = .desc;
                } else {
                    sendErrorResponse(self, slot, 400, "Bad Request", null, "order must be 'asc' or 'desc'", "invalid_request_error", "invalid_order");
                    return;
                }
            } else if (std.mem.eql(u8, k, "after")) {
                if (v.len > 0) {
                    after_id = percentDecodeUrlPath(v, &after_buf) catch |err| switch (err) {
                        error.InvalidPercentEncoding => {
                            sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid percent-encoded after cursor", "invalid_request_error", "invalid_cursor");
                            return;
                        },
                        error.BufferTooSmall => "__nonmatching__",
                    };
                }
            }
        }
    }

    const rec = findStatefulResponseById(self, resp_id) orelse {
        sendErrorResponse(self, slot, 404, "Not Found", null, "response not found", "invalid_request_error", "response_not_found");
        return;
    };

    const total: usize = rec.input_item_count;
    var id_tmp: [48]u8 = undefined;
    var start_pos: usize = 0;
    if (after_id) |aid| {
        var matched: ?usize = null;
        for (0..total) |pos| {
            const idx = if (order == .asc) pos else (total - 1 - pos);
            if (std.mem.eql(u8, formatInputItemId(&rec.input_items[idx], &id_tmp), aid)) {
                matched = pos;
                break;
            }
        }
        start_pos = if (matched) |m| m + 1 else total;
    }
    const end_pos = @min(total, start_pos + limit);
    const has_more = end_pos < total;

    const HEADER_RESERVE: usize = 768;
    if (slot.tx_buf.len <= HEADER_RESERVE) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    }
    var bw = FixedWriter.init(slot.tx_buf[HEADER_RESERVE..]);
    const write_ok: bool = blk: {
        bw.writeAll("{\"object\":\"list\",\"data\":[") catch break :blk false;
        var pos = start_pos;
        while (pos < end_pos) : (pos += 1) {
            if (pos > start_pos) bw.writeByte(',') catch break :blk false;
            const idx = if (order == .asc) pos else (total - 1 - pos);
            const item = &rec.input_items[idx];
            const item_id = formatInputItemId(item, &id_tmp);
            const off: usize = item.offset;
            const len: usize = item.len;
            const text = if (off + len <= rec.input_items_buf.len)
                rec.input_items_buf[off .. off + len]
            else
                "";
            bw.print(
                "{{\"id\":\"{s}\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"{s}\",\"content\":[{{\"type\":\"input_text\",\"text\":\"",
                .{ item_id, item.role.name() },
            ) catch break :blk false;
            bw.writeJsonEscaped(text) catch break :blk false;
            bw.writeAll("\"}]}") catch break :blk false;
        }
        bw.writeAll("],\"first_id\":") catch break :blk false;
        if (start_pos < end_pos) {
            const f_idx = if (order == .asc) start_pos else (total - 1 - start_pos);
            bw.print("\"{s}\"", .{formatInputItemId(&rec.input_items[f_idx], &id_tmp)}) catch break :blk false;
        } else {
            bw.writeAll("null") catch break :blk false;
        }
        bw.writeAll(",\"last_id\":") catch break :blk false;
        if (start_pos < end_pos) {
            const l_idx = if (order == .asc) (end_pos - 1) else (total - end_pos);
            bw.print("\"{s}\"", .{formatInputItemId(&rec.input_items[l_idx], &id_tmp)}) catch break :blk false;
        } else {
            bw.writeAll("null") catch break :blk false;
        }
        bw.print(",\"has_more\":{s}}}", .{jsonBoolStr(has_more)}) catch break :blk false;
        break :blk true;
    };
    if (!write_ok) {
        sendErrorResponse(self, slot, 500, "Internal Server Error", null, "input items exceed tx buffer", "server_error", "tx_overflow");
        return;
    }
    writeHttpJsonOkHeadersAndSend(self, slot, bw.pos, HEADER_RESERVE, null, null);
}

pub fn handleResponseDelete(self: *Server, slot: *ConnectionSlot, resp_id: []const u8) void {
    const rec = findStatefulResponseById(self, resp_id) orelse {
        sendErrorResponse(self, slot, 404, "Not Found", null, "response not found", "invalid_request_error", "response_not_found");
        return;
    };
    if (rec.status == .in_progress) {
        if (rec.active_conn_slot) |cidx| {
            if (cidx < self.slots.len and self.slots[cidx].generation == rec.active_generation) {
                self.slots[cidx].cancelled.store(true, .release);
                kqueue_server.internal.wakeWorkerLoop(self);
            }
        }
    }
    var resp_buf: [256]u8 = undefined;
    var w = FixedWriter.init(&resp_buf);
    w.writeAll("{\"id\":\"") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.writeJsonEscaped(rec.idSlice()) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    w.writeAll("\",\"object\":\"response.deleted\",\"deleted\":true}") catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    };
    rec.occupied = false;
    rec.active_conn_slot = null;
    sendJsonResponse(self, slot, 200, "OK", null, null, null, w.written());
}

pub fn handleResponseCancel(self: *Server, slot: *ConnectionSlot, resp_id: []const u8) void {
    const rec = findStatefulResponseById(self, resp_id) orelse {
        sendErrorResponse(self, slot, 404, "Not Found", null, "response not found", "invalid_request_error", "response_not_found");
        return;
    };
    if (rec.status == .in_progress) {
        rec.status = .cancelled;
        if (rec.active_conn_slot) |cidx| {
            if (cidx < self.slots.len and self.slots[cidx].generation == rec.active_generation) {
                self.slots[cidx].api_cancelled = true;
                if (!self.slots[cidx].cancelled.swap(true, .acq_rel)) {
                    _ = self.cancelled_count.fetchAdd(1, .monotonic);
                }
                kqueue_server.internal.wakeWorkerLoop(self);
                kqueue_server.internal.wakeNetworkLoop(self);
            }
        }
        rec.active_conn_slot = null;
    }
    const HEADER_RESERVE: usize = 768;
    if (slot.tx_buf.len <= HEADER_RESERVE) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    }
    var bw = FixedWriter.init(slot.tx_buf[HEADER_RESERVE..]);
    writeResponseObjectJson(&bw, rec) catch {
        sendErrorResponse(self, slot, 500, "Internal Server Error", null, "response exceeds tx buffer", "server_error", "tx_overflow");
        return;
    };
    writeHttpJsonOkHeadersAndSend(self, slot, bw.pos, HEADER_RESERVE, null, null);
}

pub fn appendTranscriptSlice(
    cw: *FixedWriter,
    span_rec: *chat_template.PromptSpanRecorder,
    bytes: []const u8,
    allow_special: bool,
) error{BufferTooSmall}!void {
    if (bytes.len == 0) return;
    try cw.writeAll(bytes);
    span_rec.record(bytes.len, allow_special) catch return error.BufferTooSmall;
}

pub fn appendTranscriptJsonEscaped(
    cw: *FixedWriter,
    span_rec: *chat_template.PromptSpanRecorder,
    bytes: []const u8,
) error{BufferTooSmall}!void {
    if (bytes.len == 0) return;
    const begin_pos = cw.pos;
    try cw.writeJsonEscaped(bytes);
    span_rec.record(cw.pos - begin_pos, false) catch return error.BufferTooSmall;
}

pub fn appendCompletedTranscriptTurn(
    tpl: *const chat_template.ChatTemplate,
    rec: *const StatefulResponseSlot,
    prompt_bytes: []const u8,
    prompt_spans: []const chat_template.PromptSpan,
    cw: *FixedWriter,
    span_rec: *chat_template.PromptSpanRecorder,
) error{BufferTooSmall}!void {
    try cw.writeAll(prompt_bytes);
    if (prompt_spans.len > 0) {
        for (prompt_spans) |sp| {
            span_rec.record(sp.len, sp.allow_special) catch return error.BufferTooSmall;
        }
    } else {
        span_rec.record(prompt_bytes.len, true) catch return error.BufferTooSmall;
    }
    const reasoning = rec.reasoning_buf[0..rec.reasoning_len];
    const content = rec.content_buf[0..rec.content_len];
    switch (tpl.dialect) {
        .inkling2 => {
            if (reasoning.len > 0) {
                try appendTranscriptSlice(cw, span_rec, tpl.role_tokens.header_assistant.slice(), true);
                try appendTranscriptSlice(cw, span_rec, tpl.thinking.open_tag.slice(), true);
                try appendTranscriptSlice(cw, span_rec, reasoning, false);
                try appendTranscriptSlice(cw, span_rec, tpl.role_tokens.end_message_tag.slice(), true);
            }
            if (content.len > 0) {
                try appendTranscriptSlice(cw, span_rec, tpl.role_tokens.header_assistant.slice(), true);
                try appendTranscriptSlice(cw, span_rec, tpl.role_tokens.content_text_tag.slice(), true);
                try appendTranscriptSlice(cw, span_rec, content, false);
                try appendTranscriptSlice(cw, span_rec, tpl.role_tokens.end_message_tag.slice(), true);
            }
            for (rec.tool_calls[0..rec.tool_call_count]) |*tc| {
                try appendTranscriptSlice(cw, span_rec, tpl.role_tokens.header_assistant.slice(), true);
                try appendTranscriptSlice(cw, span_rec, tc.nameSlice(), false);
                try appendTranscriptSlice(cw, span_rec, tpl.tool_calling.call_open.slice(), true);
                try appendTranscriptSlice(cw, span_rec, "{\"name\":\"", true);
                try appendTranscriptJsonEscaped(cw, span_rec, tc.nameSlice());
                try appendTranscriptSlice(cw, span_rec, "\",\"args\":", true);
                try appendTranscriptSlice(cw, span_rec, if (tc.args_len > 0) tc.argsSlice() else "{}", false);
                try appendTranscriptSlice(cw, span_rec, "}", true);
                try appendTranscriptSlice(cw, span_rec, tpl.tool_calling.call_close.slice(), true);
            }
            try appendTranscriptSlice(cw, span_rec, tpl.eos_token.slice(), true);
        },
        .hy4 => {
            const open_tag = tpl.thinking.open_tag.slice();
            if (std.mem.endsWith(u8, prompt_bytes, open_tag)) {
                try appendTranscriptSlice(cw, span_rec, reasoning, false);
                try appendTranscriptSlice(cw, span_rec, tpl.thinking.close_tag.slice(), true);
            } else if (reasoning.len > 0) {
                try appendTranscriptSlice(cw, span_rec, open_tag, true);
                try appendTranscriptSlice(cw, span_rec, reasoning, false);
                try appendTranscriptSlice(cw, span_rec, tpl.thinking.close_tag.slice(), true);
            }
            if (content.len > 0) try appendTranscriptSlice(cw, span_rec, content, false);
            if (rec.tool_call_count > 0) {
                try appendTranscriptSlice(cw, span_rec, tpl.tool_calling.call_open.slice(), true);
                for (rec.tool_calls[0..rec.tool_call_count]) |*tc| {
                    try appendTranscriptSlice(cw, span_rec, "<tool_call:opensource>", true);
                    try appendTranscriptSlice(cw, span_rec, tc.nameSlice(), false);
                    try appendTranscriptSlice(cw, span_rec, "<arg_key:opensource>args</arg_key:opensource><arg_value:opensource>", true);
                    try appendTranscriptSlice(cw, span_rec, if (tc.args_len > 0) tc.argsSlice() else "{}", false);
                    try appendTranscriptSlice(cw, span_rec, "</arg_value:opensource></tool_call:opensource>", true);
                }
                try appendTranscriptSlice(cw, span_rec, tpl.tool_calling.call_close.slice(), true);
            }
            try appendTranscriptSlice(cw, span_rec, tpl.role_tokens.hy4_end.slice(), true);
        },
        .chatml, .deepseek, .custom => {
            if (content.len > 0) try appendTranscriptSlice(cw, span_rec, content, false);
            for (rec.tool_calls[0..rec.tool_call_count]) |*tc| {
                try appendTranscriptSlice(cw, span_rec, tpl.tool_calling.call_open.slice(), true);
                try appendTranscriptSlice(cw, span_rec, "{\"name\":\"", true);
                try appendTranscriptJsonEscaped(cw, span_rec, tc.nameSlice());
                try appendTranscriptSlice(cw, span_rec, "\",\"arguments\":", true);
                try appendTranscriptSlice(cw, span_rec, if (tc.args_len > 0) tc.argsSlice() else "{}", false);
                try appendTranscriptSlice(cw, span_rec, "}", true);
                try appendTranscriptSlice(cw, span_rec, tpl.tool_calling.call_close.slice(), true);
            }
            try appendTranscriptSlice(cw, span_rec, tpl.assistantEndDelimiter(), true);
        },
    }
}

pub fn finalizeStatefulResponseRecord(self: *Server, slot: *ConnectionSlot, status: ResponseRecordStatus, inc_reason: IncompleteReason) void {
    const r_idx = slot.stateful_resp_slot_idx orelse return;
    if (r_idx >= self.response_store.len) return;
    const rec = &self.response_store[r_idx];
    if (!rec.occupied or rec.request_id != slot.request_id) return;

    const was_truncated = slot.nonstream_reasoning_truncated or
        slot.nonstream_content_truncated or
        slot.tool_calls_truncated or
        (slot.nonstream_reasoning_len > rec.reasoning_buf.len) or
        (slot.nonstream_content_len > rec.content_buf.len);

    var final_status = status;
    var final_inc_reason = inc_reason;
    if (was_truncated and final_status == .completed) {
        final_status = .incomplete;
        if (final_inc_reason == .none) final_inc_reason = .max_response_bytes;
    }

    rec.status = final_status;
    rec.incomplete_reason = final_inc_reason;
    rec.reasoning_summary = slot.reasoning_summary;
    rec.active_conn_slot = null;
    rec.prompt_tokens = slot.prompt_tokens;
    rec.cached_tokens = slot.cached_tokens;
    rec.completion_tokens = slot.completion_tokens;
    rec.reasoning_tokens = slot.reasoning_tokens;
    rec.lru_tick = self.response_lru_clock;
    self.response_lru_clock +%= 1;

    const r_len = @min(slot.nonstream_reasoning_len, rec.reasoning_buf.len);
    if (r_len > 0) @memcpy(rec.reasoning_buf[0..r_len], slot.nonstream_reasoning_buf[0..r_len]);
    rec.reasoning_len = r_len;

    const c_len = @min(slot.nonstream_content_len, rec.content_buf.len);
    if (c_len > 0) @memcpy(rec.content_buf[0..c_len], slot.nonstream_content_buf[0..c_len]);
    rec.content_len = c_len;

    rec.tool_call_count = slot.stored_tool_call_count;
    for (0..slot.stored_tool_call_count) |i| {
        rec.tool_calls[i] = slot.stored_tool_calls[i];
    }

    // Refuse to persist truncated or incomplete transcripts into `rec.chatml_buf` (`W24`/`C18`).
    if (was_truncated or final_status != .completed) {
        rec.transcript_corrupt = true;
        rec.chatml_len = 0;
        return;
    }

    var cw = FixedWriter.init(rec.chatml_buf);
    var c_spans = chat_template.PromptSpanRecorder.init(&rec.chatml_spans);
    const slot_spans = slot.prompt_spans_buf[0..slot.prompt_span_count];
    appendCompletedTranscriptTurn(&self.config.chat_template, rec, slot.prompt_buf[0..slot.prompt_len], slot_spans, &cw, &c_spans) catch {
        rec.status = .incomplete;
        rec.incomplete_reason = .max_response_bytes;
        rec.transcript_corrupt = true;
        rec.chatml_len = 0;
        rec.chatml_span_count = 0;
        return;
    };
    rec.transcript_corrupt = false;
    rec.chatml_len = cw.pos;
    rec.chatml_span_count = @intCast(c_spans.count);
}

pub const TempInputItem = struct {
    role: InputItemRole,
    text: []const u8,
};

pub fn appendContentTextToScratch(content_raw: []const u8, scratch: []u8, scratch_pos: *usize) []const u8 {
    var r = JsonReader{ .src = content_raw };
    const ch = r.peek() orelse return "";
    const text_start = scratch_pos.*;
    if (ch == '"') {
        var fw = FixedWriter.init(scratch[text_start..]);
        r.readStringInto(&fw) catch return "";
        scratch_pos.* += fw.pos;
        return fw.written();
    }
    if (ch != '[') return "";
    r.pos += 1;
    if (r.peek() == ']') return "";
    var fw = FixedWriter.init(scratch[text_start..]);
    while (true) {
        r.expectByte('{') catch break;
        var btype_buf: [32]u8 = undefined;
        var btype: []const u8 = "";
        var text_raw: ?[]const u8 = null;
        if (r.peek() != '}') {
            while (true) {
                var kb: [64]u8 = undefined;
                const mk = r.readKeyOrSkip(&kb) catch break;
                r.expectByte(':') catch break;
                if (mk) |key| {
                    if (std.mem.eql(u8, key, "type")) {
                        btype = r.readSmallString(&btype_buf) catch "";
                    } else if (std.mem.eql(u8, key, "text")) {
                        text_raw = r.captureValueSlice(4) catch null;
                    } else {
                        r.skipValue(4) catch break;
                    }
                } else {
                    r.skipValue(4) catch break;
                }
                const sep = r.peek() orelse break;
                if (sep == ',') {
                    r.pos += 1;
                } else if (sep == '}') {
                    r.pos += 1;
                    break;
                } else break;
            }
        } else r.pos += 1;
        if (btype.len == 0 or std.mem.eql(u8, btype, "text") or std.mem.eql(u8, btype, "input_text") or std.mem.eql(u8, btype, "output_text")) {
            if (text_raw) |tr| {
                var sr = JsonReader{ .src = tr };
                if (sr.peek() == '"') {
                    sr.readStringInto(&fw) catch break;
                }
            }
        }
        const sep2 = r.peek() orelse break;
        if (sep2 == ',') {
            r.pos += 1;
        } else break;
    }
    scratch_pos.* += fw.pos;
    return fw.written();
}

pub fn collectResponsesInputItemsFromBody(
    body: []const u8,
    scratch: []u8,
    out_items: *[MAX_STATEFUL_INPUT_ITEMS]TempInputItem,
) usize {
    var r = JsonReader{ .src = body };
    r.expectByte('{') catch return 0;
    var instr_raw: ?[]const u8 = null;
    var input_raw: ?[]const u8 = null;
    if (r.peek() != '}') {
        while (true) {
            var kb: [64]u8 = undefined;
            const mk = r.readKeyOrSkip(&kb) catch return 0;
            r.expectByte(':') catch return 0;
            if (mk) |key| {
                if (std.mem.eql(u8, key, "instructions") or std.mem.eql(u8, key, "system")) {
                    if (!r.consumeKeyword("null")) {
                        instr_raw = r.captureValueSlice(2) catch null;
                    }
                } else if (std.mem.eql(u8, key, "input")) {
                    input_raw = r.captureValueSlice(2) catch null;
                } else {
                    r.skipValue(2) catch return 0;
                }
            } else {
                r.skipValue(2) catch return 0;
            }
            const sep = r.peek() orelse return 0;
            if (sep == ',') {
                r.pos += 1;
            } else if (sep == '}') {
                break;
            } else return 0;
        }
    }

    var count: usize = 0;
    var scratch_pos: usize = 0;
    if (instr_raw) |ir| {
        const txt = appendContentTextToScratch(ir, scratch, &scratch_pos);
        if (txt.len > 0 and count < MAX_STATEFUL_INPUT_ITEMS) {
            out_items[count] = .{ .role = .system, .text = txt };
            count += 1;
        }
    }
    const inp = input_raw orelse return count;
    var ir = JsonReader{ .src = inp };
    const ch = ir.peek() orelse return count;
    if (ch == '"') {
        if (count < MAX_STATEFUL_INPUT_ITEMS) {
            const txt = appendContentTextToScratch(inp[ir.pos..], scratch, &scratch_pos);
            out_items[count] = .{ .role = .user, .text = txt };
            count += 1;
        }
        return count;
    }
    if (ch != '[') return count;
    ir.pos += 1;
    if (ir.peek() == ']') return count;
    while (count < MAX_STATEFUL_INPUT_ITEMS) {
        ir.expectByte('{') catch break;
        var role_buf: [32]u8 = undefined;
        var role_str: []const u8 = "";
        var itype_buf: [32]u8 = undefined;
        var itype: []const u8 = "";
        var content_raw: ?[]const u8 = null;
        var output_raw: ?[]const u8 = null;
        if (ir.peek() != '}') {
            while (true) {
                var kb: [64]u8 = undefined;
                const mk = ir.readKeyOrSkip(&kb) catch break;
                ir.expectByte(':') catch break;
                if (mk) |key| {
                    if (std.mem.eql(u8, key, "role")) {
                        role_str = ir.readSmallString(&role_buf) catch "";
                    } else if (std.mem.eql(u8, key, "type")) {
                        itype = ir.readSmallString(&itype_buf) catch "";
                    } else if (std.mem.eql(u8, key, "content")) {
                        content_raw = ir.captureValueSlice(3) catch null;
                    } else if (std.mem.eql(u8, key, "output")) {
                        output_raw = ir.captureValueSlice(3) catch null;
                    } else {
                        ir.skipValue(3) catch break;
                    }
                } else {
                    ir.skipValue(3) catch break;
                }
                const sep = ir.peek() orelse break;
                if (sep == ',') {
                    ir.pos += 1;
                } else if (sep == '}') {
                    ir.pos += 1;
                    break;
                } else break;
            }
        } else ir.pos += 1;

        if (std.mem.eql(u8, itype, "function_call_output")) {
            if (output_raw) |oraw| {
                const txt = appendContentTextToScratch(oraw, scratch, &scratch_pos);
                out_items[count] = .{ .role = .tool, .text = txt };
                count += 1;
            }
        } else if (!std.mem.eql(u8, itype, "function_call")) {
            const mapped_role: InputItemRole = if (std.mem.eql(u8, role_str, "system"))
                .system
            else if (std.mem.eql(u8, role_str, "developer"))
                .developer
            else if (std.mem.eql(u8, role_str, "assistant"))
                .assistant
            else if (std.mem.eql(u8, role_str, "tool"))
                .tool
            else
                .user;
            const txt = if (content_raw) |cr| appendContentTextToScratch(cr, scratch, &scratch_pos) else "";
            out_items[count] = .{ .role = mapped_role, .text = txt };
            count += 1;
        }
        const sep2 = ir.peek() orelse break;
        if (sep2 == ',') {
            ir.pos += 1;
        } else break;
    }
    return count;
}

pub fn populateStatefulResponseInputItems(
    rec: *StatefulResponseSlot,
    prev_rec_opt: ?*const StatefulResponseSlot,
    new_items: []const TempInputItem,
) void {
    rec.input_item_count = 0;
    rec.input_items_len = 0;

    const prev_count: usize = if (prev_rec_opt) |pr| if (pr != rec) pr.input_item_count else 0 else 0;
    const cap_new = @min(new_items.len, MAX_STATEFUL_INPUT_ITEMS);
    const keep_prev = @min(prev_count, MAX_STATEFUL_INPUT_ITEMS - cap_new);
    const skip_prev = prev_count - keep_prev;

    var buf_off: usize = 0;
    if (prev_rec_opt) |pr| {
        if (pr != rec) {
            var pi: usize = skip_prev;
            while (pi < prev_count) : (pi += 1) {
                const src_item = &pr.input_items[pi];
                const avail = rec.input_items_buf.len -| buf_off;
                const take = @min(avail, @as(usize, src_item.len));
                const s_off: usize = src_item.offset;
                if (take > 0 and s_off + take <= pr.input_items_buf.len) {
                    @memcpy(rec.input_items_buf[buf_off .. buf_off + take], pr.input_items_buf[s_off .. s_off + take]);
                }
                rec.input_items[rec.input_item_count] = .{
                    .origin_request_id = src_item.origin_request_id,
                    .origin_item_idx = src_item.origin_item_idx,
                    .offset = @intCast(buf_off),
                    .len = @intCast(take),
                    .role = src_item.role,
                };
                rec.input_item_count += 1;
                buf_off += take;
            }
        }
    }

    for (new_items[0..cap_new], 0..) |item, idx| {
        const avail = rec.input_items_buf.len -| buf_off;
        const take = @min(avail, item.text.len);
        if (take > 0) {
            @memcpy(rec.input_items_buf[buf_off .. buf_off + take], item.text[0..take]);
        }
        rec.input_items[rec.input_item_count] = .{
            .origin_request_id = rec.request_id,
            .origin_item_idx = @intCast(idx),
            .offset = @intCast(buf_off),
            .len = @intCast(take),
            .role = item.role,
        };
        rec.input_item_count += 1;
        buf_off += take;
    }
    rec.input_items_len = buf_off;
}

pub fn admitInferenceRequest(self: *Server, slot: *ConnectionSlot, endpoint: Endpoint, body: []const u8) void {
    // Resolve optional `previous_response_id` on `/v1/responses` before building ChatML prompt
    // so the full chained transcript is prepended directly into `slot.prompt_buf` (`0` heap alloc).
    var prior_chatml: ?[]const u8 = null;
    var prior_spans: ?[]const chat_template.PromptSpan = null;
    var prev_rec_ptr: ?*const StatefulResponseSlot = null;
    if (endpoint == .responses) {
        var prev_probe_buf: [MAX_RESPONSE_ID_BYTES]u8 = undefined;
        if (findTopLevelJsonStringField(body, "previous_response_id", &prev_probe_buf)) |prev_id| {
            if (prev_id.len > 0) {
                const prev_rec = findStatefulResponseById(self, prev_id) orelse {
                    sendErrorResponse(
                        self,
                        slot,
                        404,
                        "Not Found",
                        null,
                        "previous_response_id not found or evicted",
                        "invalid_request_error",
                        "response_not_found",
                    );
                    return;
                };
                if (prev_rec.transcript_corrupt or prev_rec.status != .completed or prev_rec.chatml_len == 0) {
                    sendErrorResponse(
                        self,
                        slot,
                        409,
                        "Conflict",
                        null,
                        "previous_response_id transcript is incomplete or truncated",
                        "invalid_request_error",
                        "incomplete_previous_response",
                    );
                    return;
                }
                prior_chatml = prev_rec.chatml_buf[0..prev_rec.chatml_len];
                if (prev_rec.chatml_span_count > 0) {
                    prior_spans = prev_rec.chatmlSpansSlice();
                }
                prev_rec_ptr = prev_rec;
            }
        }
    }

    const parsed = parseInferenceRequestFullWithDefaults(
        endpoint,
        body,
        self.modelId(),
        &self.config.chat_template,
        prior_chatml,
        prior_spans,
        slot.nonstream_content_buf,
        &self.signature_key,
        self.fim_tokens.asFimTokens(),
        self.tokenizer(),
        slot.media_buf,
        self.config.loop_cd_defaults,
        slot.prompt_buf,
        &slot.model_buf,
    ) catch |err| {
        sendParseErrorResponse(self, slot, err);
        return;
    };

    // Compile `C22` preallocated grammar program at request admission when structured outputs
    // (`json_object`, `json_schema`, `gbnf`) or forced strict tool schemas are requested.
    // Strictly bypassed (`grammar_program = null`) when unconstrained!
    slot.has_grammar = false;
    const gprog = &self.grammar_programs[slot.grammar_slot_index];
    const tpl_ref = &self.config.chat_template;
    const think_env_mode: grammar_mod.ThinkingEnvelopeMode = if (parsed.starts_in_think)
        .already_in_think
    else if (parsed.enable_thinking and tpl_ref.thinking.supported)
        .optional_block
    else
        .none;
    const think_open_str: []const u8 = if (tpl_ref.dialect == .inkling2)
        "<|message_model|><|content_thinking|>"
    else
        tpl_ref.thinking.open_tag.slice();
    const think_close_str: []const u8 = tpl_ref.thinking.close_tag.slice();
    const json_env: grammar_mod.StructuredEnvelopeOpts = .{
        .thinking_mode = think_env_mode,
        .think_open = think_open_str,
        .think_close = think_close_str,
        .content_prefix = if (tpl_ref.dialect == .inkling2) "<|message_model|><|content_text|>" else "",
        .content_suffix = if (tpl_ref.dialect == .inkling2) "<|end_message|>" else "",
    };
    const tool_fmt: grammar_mod.ToolCallDialectFormat = switch (tpl_ref.tool_calling.format) {
        .qwen_xml_json, .custom => .qwen_xml_json,
        .deepseek => .deepseek,
        .inkling2_xml_json => .inkling2_xml_json,
        .hy4_xml_arg => .hy4_xml_arg,
    };

    switch (parsed.response_format) {
        .text => {
            // Forced tool call (`required` or `named`) with tools -> compile strict dialect tool-call grammar!
            if (parsed.tool_count > 0 and (parsed.tool_choice == .required or parsed.tool_choice == .named)) {
                var specs: [MAX_TOOLS_PER_REQUEST]grammar_mod.ToolSchemaSpec = undefined;
                var spec_count: usize = 0;
                const chosen_name = parsed.toolChoiceNameSlice();
                for (parsed.toolsSlice()) |*t| {
                    if (parsed.tool_choice == .named and !std.mem.eql(u8, t.nameSlice(), chosen_name)) {
                        continue;
                    }
                    specs[spec_count] = .{
                        .name = t.nameSlice(),
                        .parameters_json = if (t.parameters_json.len > 0) t.parameters_json else "{\"type\":\"object\"}",
                    };
                    spec_count += 1;
                }
                if (parsed.tool_choice == .named and spec_count == 0) {
                    sendErrorResponse(self, slot, 400, "Bad Request", null, "tool_choice references unknown tool", "invalid_request_error", "invalid_tool_choice");
                    return;
                }
                if (spec_count > 0) {
                    grammar_mod.compileStrictToolCallsWithOpts(
                        gprog,
                        specs[0..spec_count],
                        parsed.parallel_tool_calls,
                        .{
                            .format = tool_fmt,
                            .thinking_mode = think_env_mode,
                            .think_open = think_open_str,
                            .think_close = think_close_str,
                        },
                    ) catch {
                        sendErrorResponse(self, slot, 400, "Bad Request", null, "failed to compile tool JSON schema", "invalid_request_error", "invalid_schema");
                        return;
                    };
                    slot.has_grammar = true;
                }
            }
        },
        .json_object => {
            grammar_mod.compileJsonObjectWithEnvelope(gprog, json_env) catch {
                sendErrorResponse(self, slot, 400, "Bad Request", null, "failed to compile json_object grammar", "invalid_request_error", "invalid_schema");
                return;
            };
            slot.has_grammar = true;
        },
        .json_schema => {
            grammar_mod.compileJsonSchemaWithEnvelope(gprog, parsed.response_format_schema_json, json_env) catch {
                sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid json_schema in response_format/text.format", "invalid_request_error", "invalid_schema");
                return;
            };
            slot.has_grammar = true;
        },
        .gbnf => {
            // Unescape JSON string literal for GBNF grammar into `aux_text_scratch` if quoted.
            var gbnf_text = parsed.response_format_schema_json;
            if (gbnf_text.len >= 2 and gbnf_text[0] == '"') {
                var gr = JsonReader{ .src = gbnf_text };
                var gw = FixedWriter.init(self.aux_text_scratch);
                gr.readStringInto(&gw) catch {
                    sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid GBNF grammar string", "invalid_request_error", "invalid_grammar");
                    return;
                };
                gbnf_text = gw.written();
            }
            grammar_mod.compileGbnfWithEnvelope(gprog, gbnf_text, json_env) catch {
                sendErrorResponse(self, slot, 400, "Bad Request", null, "invalid GBNF grammar syntax", "invalid_request_error", "invalid_grammar");
                return;
            };
            slot.has_grammar = true;
        },
    }

    // Validate requested `"ngram_domain"` against attached DomainNgramRegistry when present.
    if (parsed.ngram_domain_len > 0) {
        if (self.ngramRegistry()) |reg| {
            if (!reg.hasDomain(parsed.ngramDomainSlice())) {
                sendErrorResponse(
                    self,
                    slot,
                    400,
                    "Bad Request",
                    null,
                    "unknown ngram_domain",
                    "invalid_request_error",
                    "domain_not_found",
                );
                return;
            }
        }
    }

    // Graceful 503 backpressure when all active inference slots or job ring entries are busy.
    const current_active = self.active_requests.load(.acquire);
    if (current_active >= self.config.max_active_requests or self.job_ring.isFull()) {
        _ = self.rejected_503_count.fetchAdd(1, .monotonic);
        sendErrorResponse(
            self,
            slot,
            503,
            "Service Unavailable",
            null,
            "server busy: all preallocated request slots are in use",
            "server_error",
            "server_overloaded",
        );
        return;
    }

    // D11 two-tier per-request RNG initialization.
    if (parsed.seed) |explicit_seed| {
        slot.rng = rng_mod.RequestRng.initDeterministic(explicit_seed);
        slot.seed_used = explicit_seed;
        slot.seed_source = .explicit;
    } else if (parsed.temperature > 0.0) {
        slot.rng = rng_mod.RequestRng.init(null) catch {
            sendErrorResponse(self, slot, 503, "Service Unavailable", null, "hardware entropy unavailable", "server_error", "entropy_unavailable");
            return;
        };
        slot.seed_used = slot.rng.seed_used;
        slot.seed_source = .hardware_trng;
    } else {
        slot.rng = rng_mod.RequestRng.initDeterministic(0);
        slot.seed_used = 0;
        slot.seed_source = .greedy;
    }

    slot.generation +%= 1;
    slot.request_id = self.next_request_id;
    self.next_request_id +%= 1;
    slot.endpoint = endpoint;
    slot.stream = parsed.stream;
    slot.model_len = parsed.model_len;
    slot.prompt_len = parsed.prompt_len;
    slot.prompt_token_ids_len = parsed.prompt_token_ids_len;
    if (parsed.prompt_token_ids_len > 0) {
        @memcpy(
            slot.prompt_token_ids_buf[0..parsed.prompt_token_ids_len],
            parsed.prompt_token_ids_buf[0..parsed.prompt_token_ids_len],
        );
    }
    slot.prompt_span_count = parsed.prompt_span_count;
    if (parsed.prompt_span_count > 0) {
        @memcpy(
            slot.prompt_spans_buf[0..parsed.prompt_span_count],
            parsed.prompt_spans_buf[0..parsed.prompt_span_count],
        );
    }
    slot.legacy_logprobs = parsed.legacy_logprobs;
    slot.ngram_domain_buf = parsed.ngram_domain_buf;
    slot.ngram_domain_len = parsed.ngram_domain_len;
    slot.logit_bias_entries = parsed.logit_bias_entries;
    slot.logit_bias_len = parsed.logit_bias_len;
    slot.stop_config = parsed.stop_config;
    slot.stop_holdback.reset();
    slot.stream_include_usage = parsed.stream_include_usage;
    slot.store_response = parsed.store_response;
    slot.previous_response_id_buf = parsed.previous_response_id_buf;
    slot.previous_response_id_len = parsed.previous_response_id_len;
    slot.stateful_resp_slot_idx = null;
    slot.admit_ns = monotonicNowNs();
    slot.prefill_done_ns = 0;
    slot.first_generated_token_ns = 0;
    slot.first_emitted_ns = 0;
    slot.first_token_ns = 0;
    slot.created_unix = unixTimestampSec();
    slot.prompt_tokens = 0;
    slot.cached_tokens = 0;
    slot.completion_tokens = 0;
    slot.reasoning_tokens = 0;
    slot.nonstream_reasoning_truncated = false;
    slot.nonstream_content_truncated = false;
    slot.tool_calls_truncated = false;
    slot.thinking_budget_tokens = parsed.thinking_budget_tokens;
    slot.thinking_budget_exhausted = false;
    slot.reasoning_summary = parsed.reasoning_summary;
    slot.template_dialect = parsed.template_dialect;
    slot.thinking_hmac = initThinkingHmac(&self.signature_key, slot.modelSlice());
    slot.anthropic_block_had_delta = false;
    slot.sent_first_chunk = false;
    slot.sse_headers_sent = false;
    slot.preamble_sent = false;
    slot.responses_seq_num = 0;
    slot.responses_output_index = 0;
    slot.responses_reasoning_opened = false;
    slot.responses_reasoning_closed = false;
    slot.responses_reasoning_output_idx = 0;
    slot.responses_text_opened = false;
    slot.responses_text_closed = false;
    slot.responses_text_output_idx = 0;
    slot.responses_active_call_output_idx = 0;
    slot.anthropic_block = .none;
    slot.anthropic_block_idx = 0;
    slot.nonstream_reasoning_len = 0;
    slot.nonstream_content_len = 0;
    slot.think_splitter.resetForDialect(parsed.template_dialect, parsed.starts_in_think);
    // Downstream `ToolCallParser` consumes Inkling 2 `<|message_model|>` recipient headers
    // and `<|end_message|>` closers on the `.content` channel and strips envelope tags itself.
    slot.think_splitter.strip_envelope_tags = false;
    slot.tool_parser.resetForDialect(slot.request_id, parsed.template_dialect);
    slot.stored_tool_call_count = 0;
    slot.cancelled.store(false, .release);
    while (slot.token_ring.tryPop() != null) {}

    // Reserve stateful `/v1/responses` slot (`in_progress`) so GET, input_items & POST /cancel work live!
    // Never evict active `.in_progress` slots (`503 server_overloaded` when all slots active).
    if (endpoint == .responses and parsed.store_response) {
        var new_items: [MAX_STATEFUL_INPUT_ITEMS]TempInputItem = undefined;
        const new_item_count = collectResponsesInputItemsFromBody(body, slot.nonstream_content_buf, &new_items);

        const r_idx = allocStatefulResponseSlot(self) orelse {
            _ = self.rejected_503_count.fetchAdd(1, .monotonic);
            sendErrorResponse(
                self,
                slot,
                503,
                "Service Unavailable",
                null,
                "server busy: all stateful response slots in progress",
                "server_error",
                "server_overloaded",
            );
            return;
        };
        const rec = &self.response_store[r_idx];
        rec.occupied = true;
        rec.lru_tick = self.response_lru_clock;
        self.response_lru_clock +%= 1;
        rec.request_id = slot.request_id;
        rec.created_unix = slot.created_unix;
        rec.status = .in_progress;
        rec.incomplete_reason = .none;
        rec.reasoning_summary = parsed.reasoning_summary;
        rec.transcript_corrupt = false;
        rec.seed_used = slot.seed_used;
        rec.seed_source = slot.seed_source;
        rec.prompt_tokens = 0;
        rec.cached_tokens = 0;
        rec.completion_tokens = 0;
        rec.reasoning_tokens = 0;
        rec.active_conn_slot = slot.index;
        rec.active_generation = slot.generation;
        var idw = FixedWriter.init(&rec.id_buf);
        idw.print("resp_{d}", .{slot.request_id}) catch {
            rec.occupied = false;
        };
        rec.id_len = @intCast(idw.pos);
        rec.model_len = slot.model_len;
        @memcpy(rec.model_buf[0..slot.model_len], slot.model_buf[0..slot.model_len]);
        rec.previous_id_len = slot.previous_response_id_len;
        if (rec.previous_id_len > 0) {
            @memcpy(rec.previous_id_buf[0..rec.previous_id_len], slot.previous_response_id_buf[0..rec.previous_id_len]);
        }
        rec.chatml_len = 0;
        rec.reasoning_len = 0;
        rec.content_len = 0;
        rec.tool_call_count = 0;
        populateStatefulResponseInputItems(rec, prev_rec_ptr, new_items[0..new_item_count]);
        slot.stateful_resp_slot_idx = r_idx;
    }

    if (parsed.stream) {
        slot.keep_alive = false;
    }

    slot.worker_active.store(true, .release);
    slot.state = .streaming_active;
    slot.request_counted = true;
    _ = self.active_requests.fetchAdd(1, .acq_rel);
    _ = self.total_requests.fetchAdd(1, .monotonic);

    const model_tag = parseModelTag(slot.modelSlice());
    var samp_params = parsed.samplingParams();
    samp_params.logit_bias = slot.logit_bias_entries[0..slot.logit_bias_len];

    const job = InferenceJob{
        .slot_index = slot.index,
        .generation = slot.generation,
        .request_id = slot.request_id,
        .endpoint = endpoint,
        .prompt = slot.prompt_buf[0..parsed.prompt_len],
        .last_user_msg_byte_offset = parsed.last_user_msg_byte_offset,
        .rng = &slot.rng,
        .seed_used = slot.seed_used,
        .seed_source = slot.seed_source,
        .max_tokens = parsed.max_tokens,
        .temperature = parsed.temperature,
        .stream = parsed.stream,
        .ignore_eos = parsed.ignore_eos,
        .enable_thinking = parsed.enable_thinking,
        .ngram_domain = slot.ngramDomainSlice(),
        .model_base = model_tag.base,
        .lora_adapter = model_tag.adapter,
        .sampling = samp_params,
        .stop_config = &slot.stop_config,
        .grammar_program = if (slot.has_grammar) gprog else null,
        .response_format = parsed.response_format,
        .tool_choice = parsed.tool_choice,
        .parallel_tool_calls = parsed.parallel_tool_calls,
        .has_tools = parsed.tool_count > 0,
        .reasoning_effort = parsed.reasoning_effort,
        .thinking_budget_tokens = parsed.thinking_budget_tokens,
        .cache_control_pin = parsed.cache_control_pin,
        .template_dialect = parsed.template_dialect,
        .starts_in_think = parsed.starts_in_think,
        .stream_include_usage = parsed.stream_include_usage,
        .prompt_token_ids = if (slot.prompt_token_ids_len > 0)
            slot.prompt_token_ids_buf[0..slot.prompt_token_ids_len]
        else
            null,
        .prompt_spans = if (slot.prompt_span_count > 0)
            slot.prompt_spans_buf[0..slot.prompt_span_count]
        else
            null,
        .media_items = parsed.media_items,
        .media_count = parsed.media_count,
        .loop_cd = parsed.loop_cd,
    };

    if (!self.job_ring.tryPush(job)) {
        rollbackStatefulResponseSlot(self, slot);
        slot.worker_active.store(false, .release);
        kqueue_server.internal.releaseRequestCount(self, slot);
        _ = self.rejected_503_count.fetchAdd(1, .monotonic);
        slot.tx_read_pos = 0;
        slot.tx_write_pos = 0;
        slot.keep_alive = false;
        sendErrorResponse(
            self,
            slot,
            503,
            "Service Unavailable",
            null,
            "server busy: inference job queue full",
            "server_error",
            "server_overloaded",
        );
        return;
    }

    access_log.logGenerationStart(&self.config, slot, parsed.prompt_len, parsed.media_count);
    kqueue_server.internal.wakeWorkerLoop(self);
}

pub fn rollbackStatefulResponseSlot(self: *Server, slot: *ConnectionSlot) void {
    if (slot.stateful_resp_slot_idx) |r_idx| {
        if (r_idx < self.response_store.len) {
            const rec = &self.response_store[r_idx];
            rec.occupied = false;
            rec.status = .cancelled;
            rec.active_conn_slot = null;
            rec.id_len = 0;
            rec.chatml_len = 0;
        }
        slot.stateful_resp_slot_idx = null;
    }
}

pub fn drainAllSlots(self: *Server) void {
    for (self.slots) |*slot| {
        switch (slot.state) {
            .streaming_active => drainSlotTokens(self, slot),
            .waiting_worker_cancel => {
                if (!slot.worker_active.load(.acquire)) {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
                }
            },
            .draining_response => {
                if (kqueue_server.internal.flushTx(self, slot) and slot.pendingTxLen() == 0) {
                    kqueue_server.internal.finishHttpExchange(self, slot);
                }
            },
            .draining_worker => {
                if (!slot.worker_active.load(.acquire)) {
                    kqueue_server.internal.completeKeepAliveRecycle(self, slot);
                }
            },
            .free, .reading_request => {},
        }
    }
}

pub fn drainSlotTokens(self: *Server, slot: *ConnectionSlot) void {
    while (slot.state == .streaming_active) {
        // Preserve TX headroom so slow TCP clients apply clean backpressure
        // back to `token_ring` without ever truncating a formatted SSE frame.
        if (slot.stream and slot.txHeadroom() < STREAM_TX_HEADROOM_BYTES) {
            if (!kqueue_server.internal.flushTx(self, slot)) return;
            if (slot.txHeadroom() < STREAM_TX_HEADROOM_BYTES) {
                kqueue_server.internal.setWriteInterest(self, slot, true);
                return;
            }
        }

        const ev = slot.token_ring.tryPop() orelse {
            // If worker exited unexpectedly (or stopped after API cancel) without pushing `.finished`.
            if (!slot.worker_active.load(.acquire) and slot.token_ring.isEmpty()) {
                if (slot.cancelled.load(.acquire)) {
                    if (slot.api_cancelled and slot.fd >= 0) {
                        finishSlotResponse(self, slot, .cancelled);
                    } else {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
                    }
                } else if (slot.aux_kind != .generate) {
                    kqueue_server.internal.releaseRequestCount(self, slot);
                    sendAuxErrorResponse(self, slot, if (slot.aux_err != .none) slot.aux_err else .embed_failed);
                } else {
                    finishSlotResponse(self, slot, .stop);
                }
            }
            break;
        };

        if (ev.generation != slot.generation) continue;

        if (slot.aux_kind != .generate) {
            switch (ev.kind) {
                .finished => {
                    kqueue_server.internal.releaseRequestCount(self, slot);
                    const HEADER_RESERVE: usize = 768;
                    if (slot.tx_buf.len <= HEADER_RESERVE) {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
                        return;
                    }
                    if (slot.aux_err != .none) {
                        sendAuxErrorResponse(self, slot, slot.aux_err);
                        return;
                    }
                    writeHttpJsonOkHeadersAndSend(self, slot, slot.aux_response_len, HEADER_RESERVE, null, null);
                    return;
                },
                .failed => {
                    kqueue_server.internal.releaseRequestCount(self, slot);
                    sendAuxErrorResponse(self, slot, if (slot.aux_err != .none) slot.aux_err else .embed_failed);
                    return;
                },
                .prefill_done, .token_text => continue,
            }
        }

        switch (ev.kind) {
            .prefill_done => {
                slot.prompt_tokens = ev.token_count;
                slot.cached_tokens = ev.cached_tokens;
                if (slot.prefill_done_ns == 0) {
                    slot.prefill_done_ns = if (ev.timestamp_ns != 0) ev.timestamp_ns else monotonicNowNs();
                }
                access_log.logPrefillDone(&self.config, slot, slot.prefill_done_ns);
                if (slot.stream) {
                    if (!ensureStreamPreamble(self, slot)) return;
                }
            },
            .token_text => {
                const text = ev.textSlice();
                if (ev.token_count > 0) {
                    slot.completion_tokens +|= ev.token_count;
                    if (text.len > 0 and slot.first_generated_token_ns == 0) {
                        slot.first_generated_token_ns = if (ev.timestamp_ns != 0) ev.timestamp_ns else monotonicNowNs();
                    }
                }
                if (slot.stream) {
                    if (!ensureStreamPreamble(self, slot)) return;
                }
                if (text.len > 0) {
                    feedSlotText(self, slot, text, ev.token_count);
                    if (slot.stop_holdback.stopped) {
                        // Matched a stop sequence: stop worker immediately and emit final frame
                        // without ever leaking the stop string!
                        slot.cancelled.store(true, .release);
                        kqueue_server.internal.wakeWorkerLoop(self);
                        finishSlotResponse(self, slot, .stop_sequence);
                        return;
                    }
                }
            },
            .finished => {
                if (ev.token_count > 0) slot.prompt_tokens = ev.token_count;
                const final_reason: FinishReason = if (slot.api_cancelled)
                    .cancelled
                else if (slot.stop_holdback.stopped)
                    .stop_sequence
                else
                    ev.finish_reason;
                finishSlotResponse(self, slot, final_reason);
                return;
            },
            .failed => {
                if (ev.token_count > 0) slot.prompt_tokens = ev.token_count;
                failSlotResponse(self, slot, ev.failure_kind, ev.textSlice());
                return;
            },
        }

        if (slot.stream and slot.pendingTxLen() > 0) {
            if (!kqueue_server.internal.flushTx(self, slot)) return;
        }
    }
}

pub fn feedSlotText(self: *Server, slot: *ConnectionSlot, text: []const u8, token_count: u32) void {
    if (slot.endpoint == .completions) {
        const RawHoldCtx = struct {
            server: *Server,
            slot: *ConnectionSlot,
            fn onSafe(ctx: *@This(), safe_bytes: []const u8) error{BufferTooSmall}!void {
                if (safe_bytes.len == 0) return;
                if (ctx.slot.first_emitted_ns == 0) {
                    const now = monotonicNowNs();
                    ctx.slot.first_emitted_ns = now;
                    if (ctx.slot.first_token_ns == 0) ctx.slot.first_token_ns = now;
                }
                appendNonStreamSpan(ctx.server, ctx.slot, .content, safe_bytes);
                if (ctx.slot.stream) {
                    try appendStreamDelta(ctx.server, ctx.slot, .content, safe_bytes);
                }
            }
        };
        var rctx = RawHoldCtx{ .server = self, .slot = slot };
        _ = slot.stop_holdback.feed(&slot.stop_config, text, &rctx, RawHoldCtx.onSafe) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
            return;
        };
        return;
    }
    const ThinkCtx = struct {
        server: *Server,
        slot: *ConnectionSlot,
        reasoning_bytes: usize = 0,
        content_bytes: usize = 0,

        fn onSpan(tctx: *@This(), channel: StreamChannel, span: []const u8) error{BufferTooSmall}!void {
            if (span.len == 0) return;
            if (channel == .reasoning) {
                if (tctx.slot.thinking_budget_exhausted) return;
                tctx.reasoning_bytes += span.len;
                try dispatchChannelSpan(tctx.server, tctx.slot, .reasoning, span);
            } else {
                tctx.content_bytes += span.len;
                try dispatchChannelSpan(tctx.server, tctx.slot, .content, span);
            }
        }
    };
    const HoldCtx = struct {
        tctx: *ThinkCtx,
        fn onSafe(ctx: *@This(), safe_bytes: []const u8) error{BufferTooSmall}!void {
            if (safe_bytes.len == 0) return;
            try ctx.tctx.slot.think_splitter.feed(safe_bytes, ctx.tctx, ThinkCtx.onSpan);
        }
    };
    var tctx = ThinkCtx{ .server = self, .slot = slot };
    var hctx = HoldCtx{ .tctx = &tctx };
    _ = slot.stop_holdback.feed(&slot.stop_config, text, &hctx, HoldCtx.onSafe) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
        return;
    };

    // Post-`ThinkSplitter` channel-attributed `reasoning_tokens` (`W24`/`C18`).
    if (tctx.reasoning_bytes > 0 and token_count > 0) {
        if (tctx.content_bytes == 0 or token_count == 1) {
            slot.reasoning_tokens +|= token_count;
        } else {
            const total_b = tctx.reasoning_bytes + tctx.content_bytes;
            const numer = @as(u64, token_count) * tctx.reasoning_bytes + total_b / 2;
            const r_toks: u32 = @max(@as(u32, 1), @min(token_count, @as(u32, @intCast(numer / total_b))));
            slot.reasoning_tokens +|= r_toks;
        }
    }

    if (!slot.thinking_budget_exhausted) {
        if (slot.thinking_budget_tokens) |budget| {
            if (slot.reasoning_tokens >= budget and slot.think_splitter.in_think) {
                slot.thinking_budget_exhausted = true;
                forceCloseThinkingAfterBudget(self, slot) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                };
            }
        }
    }
}

pub fn forceCloseThinkingAfterBudget(self: *Server, slot: *ConnectionSlot) error{BufferTooSmall}!void {
    if (!slot.stream) return;
    switch (slot.endpoint) {
        .messages => {
            if (slot.anthropic_block == .thinking) {
                var buf: [512]u8 = undefined;
                var w = FixedWriter.init(&buf);
                try writeAnthropicBlockStop(self, slot, &w);
                slot.anthropic_block_idx += 1;
                slot.anthropic_block = .none;
                try slot.appendTx(w.written());
            }
        },
        .responses => {
            if (slot.responses_reasoning_opened and !slot.responses_reasoning_closed) {
                try flushAndCloseResponsesOpenItems(self, slot);
            }
        },
        .chat_completions, .completions => {},
    }
}

pub fn dispatchChannelSpan(
    self: *Server,
    slot: *ConnectionSlot,
    channel: StreamChannel,
    span: []const u8,
) error{BufferTooSmall}!void {
    if (channel == .reasoning) {
        if (span.len > 0 and slot.first_emitted_ns == 0) {
            const now = monotonicNowNs();
            slot.first_emitted_ns = now;
            if (slot.first_token_ns == 0) slot.first_token_ns = now;
        }
        slot.thinking_hmac.update(span);
        appendNonStreamSpan(self, slot, .reasoning, span);
        if (slot.stream) {
            try appendStreamDelta(self, slot, .reasoning, span);
        }
        return;
    }
    // `.content` channel flows through the zero-alloc streaming `<tool_call>` parser!
    const ToolCtx = struct {
        server: *Server,
        slot: *ConnectionSlot,
        fn onToolEvent(ctx: *@This(), tev: ToolCallStreamEvent) error{BufferTooSmall}!void {
            try handleToolCallEvent(ctx.server, ctx.slot, tev);
        }
    };
    var tctx = ToolCtx{ .server = self, .slot = slot };
    try slot.tool_parser.feed(span, &tctx, ToolCtx.onToolEvent);
}

pub fn handleToolCallEvent(
    self: *Server,
    slot: *ConnectionSlot,
    tev: ToolCallStreamEvent,
) error{BufferTooSmall}!void {
    switch (tev) {
        .text => |txt| {
            if (txt.len == 0) return;
            if (slot.first_emitted_ns == 0) {
                const now = monotonicNowNs();
                slot.first_emitted_ns = now;
                if (slot.first_token_ns == 0) slot.first_token_ns = now;
            }
            appendNonStreamSpan(self, slot, .content, txt);
            if (slot.stream) {
                try appendStreamDelta(self, slot, .content, txt);
            }
        },
        .tool_start => |st| {
            if (slot.first_emitted_ns == 0) {
                const now = monotonicNowNs();
                slot.first_emitted_ns = now;
                if (slot.first_token_ns == 0) slot.first_token_ns = now;
            }
            if (slot.stored_tool_call_count < MAX_STORED_TOOL_CALLS) {
                const dst = &slot.stored_tool_calls[slot.stored_tool_call_count];
                const il = @min(st.id.len, dst.id_buf.len);
                @memcpy(dst.id_buf[0..il], st.id[0..il]);
                dst.id_len = @intCast(il);
                const nl = @min(st.name.len, dst.name_buf.len);
                @memcpy(dst.name_buf[0..nl], st.name[0..nl]);
                dst.name_len = @intCast(nl);
                dst.args_len = 0;
                slot.stored_tool_call_count += 1;
            } else {
                slot.tool_calls_truncated = true;
            }
            if (slot.stream) {
                try appendToolStartStream(self, slot, st.index, st.id, st.name);
            }
        },
        .tool_args_delta => |ad| {
            if (ad.index < slot.stored_tool_call_count) {
                const dst = &slot.stored_tool_calls[ad.index];
                const avail = dst.args_buf.len - dst.args_len;
                const take = @min(avail, ad.delta.len);
                if (take > 0) {
                    @memcpy(dst.args_buf[dst.args_len .. dst.args_len + take], ad.delta[0..take]);
                    dst.args_len += @intCast(take);
                }
                if (take < ad.delta.len) slot.tool_calls_truncated = true;
            } else {
                slot.tool_calls_truncated = true;
            }
            if (slot.stream) {
                try appendToolArgsDeltaStream(self, slot, ad.index, ad.id, ad.delta);
            }
        },
        .tool_end => |en| {
            if (slot.stream) {
                try appendToolEndStream(self, slot, en.index, en.id, en.name);
            }
        },
    }
}

pub fn appendToolStartStream(
    self: *Server,
    slot: *ConnectionSlot,
    index: u16,
    id: []const u8,
    name: []const u8,
) error{BufferTooSmall}!void {
    var buf: [STREAM_TX_HEADROOM_BYTES]u8 = undefined;
    var w = FixedWriter.init(&buf);
    switch (slot.endpoint) {
        .chat_completions => {
            try w.print(
                "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"",
                .{ slot.request_id, slot.created_unix },
            );
            try w.writeJsonEscaped(slot.modelSlice());
            try w.print(
                "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{",
                .{ slot.seed_used, slot.seed_source.name() },
            );
            if (!slot.sent_first_chunk) {
                try w.writeAll("\"role\":\"assistant\",");
                slot.sent_first_chunk = true;
            }
            try w.print("\"tool_calls\":[{{\"index\":{d},\"id\":\"", .{index});
            try w.writeJsonEscaped(id);
            try w.writeAll("\",\"type\":\"function\",\"function\":{\"name\":\"");
            try w.writeJsonEscaped(name);
            try w.writeAll("\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
            try slot.appendTx(w.written());
        },
        .responses => {
            try flushAndCloseResponsesOpenItems(self, slot);
            const out_idx = slot.responses_output_index;
            slot.responses_output_index += 1;
            slot.responses_active_call_output_idx = out_idx;
            const seq = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            try w.print(
                "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"id\":\"fc_{d}_{d}\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"",
                .{ seq, out_idx, slot.request_id, index },
            );
            try w.writeJsonEscaped(id);
            try w.writeAll("\",\"name\":\"");
            try w.writeJsonEscaped(name);
            try w.writeAll("\",\"arguments\":\"\"}}\n\n");
            try slot.appendTx(w.written());
        },
        .messages => {
            if (slot.anthropic_block != .none) {
                try writeAnthropicBlockStop(self, slot, &w);
                slot.anthropic_block_idx += 1;
            }
            slot.anthropic_block = .tool_use;
            try w.print(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"",
                .{slot.anthropic_block_idx},
            );
            try w.writeJsonEscaped(id);
            try w.writeAll("\",\"name\":\"");
            try w.writeJsonEscaped(name);
            try w.writeAll("\",\"input\":{}}}\n\n");
            try slot.appendTx(w.written());
        },
        .completions => return,
    }
}

pub fn appendToolArgsDeltaStream(
    _: *Server,
    slot: *ConnectionSlot,
    index: u16,
    id: []const u8,
    delta: []const u8,
) error{BufferTooSmall}!void {
    if (delta.len == 0) return;
    _ = id;
    var buf: [STREAM_TX_HEADROOM_BYTES]u8 = undefined;
    var w = FixedWriter.init(&buf);
    switch (slot.endpoint) {
        .chat_completions => {
            try w.print(
                "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"",
                .{ slot.request_id, slot.created_unix },
            );
            try w.writeJsonEscaped(slot.modelSlice());
            try w.print(
                "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"function\":{{\"arguments\":\"",
                .{ slot.seed_used, slot.seed_source.name(), index },
            );
            try w.writeJsonEscaped(delta);
            try w.writeAll("\"}}]},\"finish_reason\":null}]}\n\n");
            try slot.appendTx(w.written());
        },
        .responses => {
            const seq = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            try w.print(
                "event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":{d},\"item_id\":\"fc_{d}_{d}\",\"output_index\":{d},\"delta\":\"",
                .{ seq, slot.request_id, index, slot.responses_active_call_output_idx },
            );
            try w.writeJsonEscaped(delta);
            try w.writeAll("\"}\n\n");
            try slot.appendTx(w.written());
        },
        .messages => {
            try w.print(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"",
                .{slot.anthropic_block_idx},
            );
            try w.writeJsonEscaped(delta);
            try w.writeAll("\"}}\n\n");
            try slot.appendTx(w.written());
        },
        .completions => return,
    }
}

pub fn appendToolEndStream(
    _: *Server,
    slot: *ConnectionSlot,
    index: u16,
    id: []const u8,
    name: []const u8,
) error{BufferTooSmall}!void {
    var buf: [STREAM_TX_HEADROOM_BYTES]u8 = undefined;
    var w = FixedWriter.init(&buf);
    switch (slot.endpoint) {
        .chat_completions, .completions => return,
        .responses => {
            const args = if (index < slot.stored_tool_call_count)
                slot.stored_tool_calls[index].argsSlice()
            else
                "{}";
            const seq1 = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            try w.print(
                "event: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"sequence_number\":{d},\"item_id\":\"fc_{d}_{d}\",\"output_index\":{d},\"arguments\":\"",
                .{ seq1, slot.request_id, index, slot.responses_active_call_output_idx },
            );
            try w.writeJsonEscaped(args);
            try w.writeAll("\"}\n\n");

            const seq2 = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            try w.print(
                "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"id\":\"fc_{d}_{d}\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"",
                .{ seq2, slot.responses_active_call_output_idx, slot.request_id, index },
            );
            try w.writeJsonEscaped(id);
            try w.writeAll("\",\"name\":\"");
            try w.writeJsonEscaped(name);
            try w.writeAll("\",\"arguments\":\"");
            try w.writeJsonEscaped(args);
            try w.writeAll("\"}}\n\n");
            try slot.appendTx(w.written());
        },
        .messages => {
            if (slot.anthropic_block == .tool_use) {
                try w.print(
                    "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n",
                    .{slot.anthropic_block_idx},
                );
                slot.anthropic_block_idx += 1;
                slot.anthropic_block = .none;
                try slot.appendTx(w.written());
            }
        },
    }
}

pub fn writeAnthropicBlockStop(self: *Server, slot: *ConnectionSlot, w: *FixedWriter) error{BufferTooSmall}!void {
    if (slot.anthropic_block == .thinking) {
        // Emit cryptographic HMAC-SHA256 `signature_delta` before closing a `thinking` block (`C18`/`W24`).
        var mac = slot.thinking_hmac;
        var tag: [32]u8 = undefined;
        mac.final(&tag);
        const sig_hex = std.fmt.bytesToHex(tag, .lower);
        try w.print(
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{s}\"}}}}\n\n",
            .{ slot.anthropic_block_idx, sig_hex[0..] },
        );
        slot.thinking_hmac = initThinkingHmac(&self.signature_key, slot.modelSlice());
    }
    try w.print(
        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n",
        .{slot.anthropic_block_idx},
    );
}

pub fn flushAndCloseResponsesOpenItems(self: *Server, slot: *ConnectionSlot) error{BufferTooSmall}!void {
    if ((!slot.responses_reasoning_opened or slot.responses_reasoning_closed) and
        (!slot.responses_text_opened or slot.responses_text_closed))
    {
        return;
    }
    _ = kqueue_server.internal.flushTx(self, slot);
    slot.compactTx();
    var fw = FixedWriter.init(slot.tx_buf[slot.tx_write_pos..]);
    try closeResponsesOpenItems(self, slot, &fw);
    slot.tx_write_pos += fw.pos;
}

pub fn closeResponsesOpenItems(_: *Server, slot: *ConnectionSlot, w: *FixedWriter) error{BufferTooSmall}!void {
    if (slot.responses_reasoning_opened and !slot.responses_reasoning_closed) {
        slot.responses_reasoning_closed = true;
        const reasoning = slot.nonstream_reasoning_buf[0..slot.nonstream_reasoning_len];

        const s_done = slot.responses_seq_num;
        slot.responses_seq_num += 1;
        try w.print(
            "event: response.reasoning_text.done\ndata: {{\"type\":\"response.reasoning_text.done\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"content_index\":0,\"text\":\"",
            .{ s_done, slot.request_id, slot.responses_reasoning_output_idx },
        );
        try w.writeJsonEscaped(reasoning);
        try w.writeAll("\"}\n\n");

        const s_part = slot.responses_seq_num;
        slot.responses_seq_num += 1;
        try w.print(
            "event: response.content_part.done\ndata: {{\"type\":\"response.content_part.done\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"reasoning_text\",\"text\":\"",
            .{ s_part, slot.request_id, slot.responses_reasoning_output_idx },
        );
        try w.writeJsonEscaped(reasoning);
        try w.writeAll("\"}}\n\n");

        var concise_buf: [320]u8 = undefined;
        const summary_text: []const u8 = switch (slot.reasoning_summary) {
            .none => "",
            .auto, .detailed => reasoning,
            .concise => extractConciseReasoningSummary(reasoning, &concise_buf),
        };
        if (slot.reasoning_summary == .concise and summary_text.len > 0) {
            const s_pa = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            try w.print(
                "event: response.reasoning_summary_part.added\ndata: {{\"type\":\"response.reasoning_summary_part.added\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"summary_index\":0,\"part\":{{\"type\":\"summary_text\",\"text\":\"\"}}}}\n\n",
                .{ s_pa, slot.request_id, slot.responses_reasoning_output_idx },
            );
            const s_dl = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            try w.print(
                "event: response.reasoning_summary_text.delta\ndata: {{\"type\":\"response.reasoning_summary_text.delta\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"summary_index\":0,\"delta\":\"",
                .{ s_dl, slot.request_id, slot.responses_reasoning_output_idx },
            );
            try w.writeJsonEscaped(summary_text);
            try w.writeAll("\"}\n\n");
        }
        if (slot.reasoning_summary != .none) {
            const s1 = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            try w.print(
                "event: response.reasoning_summary_text.done\ndata: {{\"type\":\"response.reasoning_summary_text.done\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"summary_index\":0,\"text\":\"",
                .{ s1, slot.request_id, slot.responses_reasoning_output_idx },
            );
            try w.writeJsonEscaped(summary_text);
            try w.writeAll("\"}\n\n");

            const s_spd = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            try w.print(
                "event: response.reasoning_summary_part.done\ndata: {{\"type\":\"response.reasoning_summary_part.done\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"summary_index\":0,\"part\":{{\"type\":\"summary_text\",\"text\":\"",
                .{ s_spd, slot.request_id, slot.responses_reasoning_output_idx },
            );
            try w.writeJsonEscaped(summary_text);
            try w.writeAll("\"}}\n\n");
        }

        const s2 = slot.responses_seq_num;
        slot.responses_seq_num += 1;
        try w.print(
            "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"id\":\"rs_{d}\",\"type\":\"reasoning\",\"status\":\"completed\",\"content\":[{{\"type\":\"reasoning_text\",\"text\":\"",
            .{ s2, slot.responses_reasoning_output_idx, slot.request_id },
        );
        try w.writeJsonEscaped(reasoning);
        try w.writeAll("\"}],\"summary\":[");
        if (slot.reasoning_summary != .none and (slot.reasoning_summary != .concise or summary_text.len > 0)) {
            try w.writeAll("{\"type\":\"summary_text\",\"text\":\"");
            try w.writeJsonEscaped(summary_text);
            try w.writeAll("\"}");
        }
        try w.writeAll("]}}\n\n");
    }
    if (slot.responses_text_opened and !slot.responses_text_closed) {
        slot.responses_text_closed = true;
        const content = slot.nonstream_content_buf[0..slot.nonstream_content_len];
        const s1 = slot.responses_seq_num;
        slot.responses_seq_num += 1;
        try w.print(
            "event: response.output_text.done\ndata: {{\"type\":\"response.output_text.done\",\"sequence_number\":{d},\"item_id\":\"msg_{d}\",\"output_index\":{d},\"content_index\":0,\"text\":\"",
            .{ s1, slot.request_id, slot.responses_text_output_idx },
        );
        try w.writeJsonEscaped(content);
        try w.writeAll("\"}\n\n");

        const s2 = slot.responses_seq_num;
        slot.responses_seq_num += 1;
        try w.print(
            "event: response.content_part.done\ndata: {{\"type\":\"response.content_part.done\",\"sequence_number\":{d},\"item_id\":\"msg_{d}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"",
            .{ s2, slot.request_id, slot.responses_text_output_idx },
        );
        try w.writeJsonEscaped(content);
        try w.writeAll("\"}}\n\n");

        const s3 = slot.responses_seq_num;
        slot.responses_seq_num += 1;
        try w.print(
            "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"id\":\"msg_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"",
            .{ s3, slot.responses_text_output_idx, slot.request_id },
        );
        try w.writeJsonEscaped(content);
        try w.writeAll("\"}]}}\n\n");
    }
}

pub fn appendNonStreamSpan(self: *Server, slot: *ConnectionSlot, channel: StreamChannel, span: []const u8) void {
    const max_total: usize = self.config.max_response_bytes orelse std.math.maxInt(usize);
    const total_used = slot.nonstream_reasoning_len + slot.nonstream_content_len;
    const total_avail = max_total -| total_used;
    switch (channel) {
        .reasoning => {
            const buf_avail = slot.nonstream_reasoning_buf.len - slot.nonstream_reasoning_len;
            const avail = @min(buf_avail, total_avail);
            const n = @min(avail, span.len);
            if (n > 0) {
                @memcpy(slot.nonstream_reasoning_buf[slot.nonstream_reasoning_len .. slot.nonstream_reasoning_len + n], span[0..n]);
                slot.nonstream_reasoning_len += n;
            }
            if (n < span.len) slot.nonstream_reasoning_truncated = true;
        },
        .content => {
            const buf_avail = slot.nonstream_content_buf.len - slot.nonstream_content_len;
            const avail = @min(buf_avail, total_avail);
            const n = @min(avail, span.len);
            if (n > 0) {
                @memcpy(slot.nonstream_content_buf[slot.nonstream_content_len .. slot.nonstream_content_len + n], span[0..n]);
                slot.nonstream_content_len += n;
            }
            if (n < span.len) slot.nonstream_content_truncated = true;
        },
    }
}

/// Emits HTTP/1.1 200 OK SSE headers lazily on the first `.prefill_done`,
/// `.token_text`, or `.finished` event so pre-prefill runner rejections
/// (e.g. `context_length_exceeded`) can return true HTTP 400 JSON responses
/// even when `stream: true`.
pub fn ensureStreamHeadersSent(self: *Server, slot: *ConnectionSlot) bool {
    if (slot.sse_headers_sent) return true;
    var hdr_buf: [1024]u8 = undefined;
    var w = FixedWriter.init(&hdr_buf);
    const write_ok = blk: {
        w.print(
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: text/event-stream\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "Connection: close\r\n" ++
                "X-Aminfer-Seed-Used: {d}\r\n" ++
                "X-Aminfer-Seed-Source: {s}\r\n",
            .{ slot.seed_used, slot.seed_source.name() },
        ) catch break :blk false;
        appendCorsResponseHeaders(self, &w, false) catch break :blk false;
        w.writeAll("\r\n") catch break :blk false;
        break :blk true;
    };
    if (!write_ok) {
        rollbackStatefulResponseSlot(self, slot);
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return false;
    }
    slot.appendTx(w.written()) catch {
        rollbackStatefulResponseSlot(self, slot);
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return false;
    };
    slot.sse_headers_sent = true;
    return true;
}

pub fn ensureStreamPreamble(self: *Server, slot: *ConnectionSlot) bool {
    if (!ensureStreamHeadersSent(self, slot)) return false;
    if (slot.preamble_sent) return true;
    slot.preamble_sent = true;

    var buf: [1536]u8 = undefined;
    var w = FixedWriter.init(&buf);
    const write_ok = blk: {
        switch (slot.endpoint) {
            .chat_completions, .completions => return true,
            .responses => {
                const s0 = slot.responses_seq_num;
                slot.responses_seq_num += 1;
                w.print(
                    "event: response.created\ndata: {{\"type\":\"response.created\",\"sequence_number\":{d},\"response\":{{\"id\":\"resp_{d}\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"",
                    .{ s0, slot.request_id },
                ) catch break :blk false;
                w.writeJsonEscaped(slot.modelSlice()) catch break :blk false;
                w.print("\",\"seed_used\":{d},\"seed_source\":\"{s}\"}}}}\n\n", .{
                    slot.seed_used,
                    slot.seed_source.name(),
                }) catch break :blk false;

                const s1 = slot.responses_seq_num;
                slot.responses_seq_num += 1;
                w.print(
                    "event: response.in_progress\ndata: {{\"type\":\"response.in_progress\",\"sequence_number\":{d},\"response\":{{\"id\":\"resp_{d}\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"",
                    .{ s1, slot.request_id },
                ) catch break :blk false;
                w.writeJsonEscaped(slot.modelSlice()) catch break :blk false;
                w.writeAll("\"}}\n\n") catch break :blk false;
            },
            .messages => {
                w.print(
                    "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"",
                    .{slot.request_id},
                ) catch break :blk false;
                w.writeJsonEscaped(slot.modelSlice()) catch break :blk false;
                w.print(
                    "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"content\":[],\"stop_reason\":null,\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":0}}}}}}\n\n",
                    .{ slot.seed_used, slot.seed_source.name(), slot.prompt_tokens, slot.cached_tokens },
                ) catch break :blk false;
            },
        }
        break :blk true;
    };
    if (!write_ok) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
        return false;
    }
    slot.appendTx(w.written()) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
        return false;
    };
    return true;
}

pub fn appendStreamDelta(
    self: *Server,
    slot: *ConnectionSlot,
    channel: StreamChannel,
    span: []const u8,
) error{BufferTooSmall}!void {
    var buf: [STREAM_TX_HEADROOM_BYTES]u8 = undefined;
    var w = FixedWriter.init(&buf);

    switch (slot.endpoint) {
        .chat_completions => {
            try w.print(
                "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"",
                .{ slot.request_id, slot.created_unix },
            );
            try w.writeJsonEscaped(slot.modelSlice());
            try w.print(
                "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{",
                .{ slot.seed_used, slot.seed_source.name() },
            );
            if (!slot.sent_first_chunk) {
                try w.writeAll("\"role\":\"assistant\",");
                slot.sent_first_chunk = true;
            }
            switch (channel) {
                .reasoning => try w.writeAll("\"reasoning_content\":\""),
                .content => try w.writeAll("\"content\":\""),
            }
            try w.writeJsonEscaped(span);
            try w.writeAll("\"},\"finish_reason\":null}]}\n\n");
            try slot.appendTx(w.written());
        },
        .completions => {
            try w.print(
                "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"",
                .{ slot.request_id, slot.created_unix },
            );
            try w.writeJsonEscaped(slot.modelSlice());
            try w.print(
                "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"choices\":[{{\"text\":\"",
                .{ slot.seed_used, slot.seed_source.name() },
            );
            try w.writeJsonEscaped(span);
            try w.writeAll("\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n");
            try slot.appendTx(w.written());
        },
        .responses => {
            switch (channel) {
                .reasoning => {
                    if (!slot.responses_reasoning_opened) {
                        slot.responses_reasoning_opened = true;
                        slot.responses_reasoning_output_idx = slot.responses_output_index;
                        slot.responses_output_index += 1;
                        const s0 = slot.responses_seq_num;
                        slot.responses_seq_num += 1;
                        try w.print(
                            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"id\":\"rs_{d}\",\"type\":\"reasoning\",\"status\":\"in_progress\",\"content\":[],\"summary\":[]}}}}\n\n",
                            .{ s0, slot.responses_reasoning_output_idx, slot.request_id },
                        );
                        const s1 = slot.responses_seq_num;
                        slot.responses_seq_num += 1;
                        try w.print(
                            "event: response.content_part.added\ndata: {{\"type\":\"response.content_part.added\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"reasoning_text\",\"text\":\"\"}}}}\n\n",
                            .{ s1, slot.request_id, slot.responses_reasoning_output_idx },
                        );
                        if (slot.reasoning_summary == .auto or slot.reasoning_summary == .detailed) {
                            const s2 = slot.responses_seq_num;
                            slot.responses_seq_num += 1;
                            try w.print(
                                "event: response.reasoning_summary_part.added\ndata: {{\"type\":\"response.reasoning_summary_part.added\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"summary_index\":0,\"part\":{{\"type\":\"summary_text\",\"text\":\"\"}}}}\n\n",
                                .{ s2, slot.request_id, slot.responses_reasoning_output_idx },
                            );
                        }
                    }
                    const srt = slot.responses_seq_num;
                    slot.responses_seq_num += 1;
                    try w.print(
                        "event: response.reasoning_text.delta\ndata: {{\"type\":\"response.reasoning_text.delta\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"content_index\":0,\"delta\":\"",
                        .{ srt, slot.request_id, slot.responses_reasoning_output_idx },
                    );
                    try w.writeJsonEscaped(span);
                    try w.writeAll("\"}\n\n");

                    if (slot.reasoning_summary == .auto or slot.reasoning_summary == .detailed) {
                        const sd = slot.responses_seq_num;
                        slot.responses_seq_num += 1;
                        try w.print(
                            "event: response.reasoning_summary_text.delta\ndata: {{\"type\":\"response.reasoning_summary_text.delta\",\"sequence_number\":{d},\"item_id\":\"rs_{d}\",\"output_index\":{d},\"summary_index\":0,\"delta\":\"",
                            .{ sd, slot.request_id, slot.responses_reasoning_output_idx },
                        );
                        try w.writeJsonEscaped(span);
                        try w.writeAll("\"}\n\n");
                    }
                },
                .content => {
                    if (slot.responses_reasoning_opened and !slot.responses_reasoning_closed) {
                        try flushAndCloseResponsesOpenItems(self, slot);
                    }
                    if (!slot.responses_text_opened) {
                        slot.responses_text_opened = true;
                        slot.responses_text_output_idx = slot.responses_output_index;
                        slot.responses_output_index += 1;
                        const s0 = slot.responses_seq_num;
                        slot.responses_seq_num += 1;
                        try w.print(
                            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"id\":\"msg_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}}}\n\n",
                            .{ s0, slot.responses_text_output_idx, slot.request_id },
                        );
                        const s1 = slot.responses_seq_num;
                        slot.responses_seq_num += 1;
                        try w.print(
                            "event: response.content_part.added\ndata: {{\"type\":\"response.content_part.added\",\"sequence_number\":{d},\"item_id\":\"msg_{d}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\"}}}}\n\n",
                            .{ s1, slot.request_id, slot.responses_text_output_idx },
                        );
                    }
                    const sd = slot.responses_seq_num;
                    slot.responses_seq_num += 1;
                    try w.print(
                        "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"sequence_number\":{d},\"item_id\":\"msg_{d}\",\"output_index\":{d},\"content_index\":0,\"delta\":\"",
                        .{ sd, slot.request_id, slot.responses_text_output_idx },
                    );
                    try w.writeJsonEscaped(span);
                    try w.writeAll("\"}\n\n");
                },
            }
            try slot.appendTx(w.written());
        },
        .messages => {
            const desired: AnthropicBlockState = switch (channel) {
                .reasoning => .thinking,
                .content => .text,
            };
            if (slot.anthropic_block != desired) {
                if (slot.anthropic_block != .none) {
                    try writeAnthropicBlockStop(self, slot, &w);
                    slot.anthropic_block_idx += 1;
                }
                slot.anthropic_block = desired;
                switch (desired) {
                    .thinking => try w.print(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
                        .{slot.anthropic_block_idx},
                    ),
                    .text => try w.print(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
                        .{slot.anthropic_block_idx},
                    ),
                    .none, .tool_use => unreachable,
                }
            }
            switch (desired) {
                .thinking => {
                    try w.print(
                        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"",
                        .{slot.anthropic_block_idx},
                    );
                    try w.writeJsonEscaped(span);
                    try w.writeAll("\"}}\n\n");
                },
                .text => {
                    try w.print(
                        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":\"",
                        .{slot.anthropic_block_idx},
                    );
                    try w.writeJsonEscaped(span);
                    try w.writeAll("\"}}\n\n");
                },
                .none, .tool_use => unreachable,
            }
            try slot.appendTx(w.written());
        },
    }
}

pub const Timings = struct {
    ttft_ms: f64,
    tpot_ms: f64,
    tok_per_s: f64,
};

pub fn computeTimings(slot: *const ConnectionSlot, end_ns: u64) Timings {
    const ttft_ms: f64 = if (slot.first_emitted_ns > 0)
        @as(f64, @floatFromInt(slot.first_emitted_ns -| slot.admit_ns)) / 1_000_000.0
    else
        0.0;

    if (slot.completion_tokens > 1) {
        const gen_anchor: u64 = if (slot.first_generated_token_ns > 0)
            slot.first_generated_token_ns
        else if (slot.prefill_done_ns > 0)
            slot.prefill_done_ns
        else
            0;
        if (gen_anchor > 0) {
            const decode_ns = end_ns -| gen_anchor;
            if (decode_ns > 0) {
                const denom = @as(f64, @floatFromInt(slot.completion_tokens - 1));
                const decode_s = @as(f64, @floatFromInt(decode_ns)) / 1_000_000_000.0;
                return .{
                    .ttft_ms = ttft_ms,
                    .tpot_ms = (decode_s * 1000.0) / denom,
                    .tok_per_s = denom / decode_s,
                };
            }
        }
    }
    if (slot.completion_tokens >= 1) {
        const decode_anchor = if (slot.prefill_done_ns > 0 and slot.prefill_done_ns <= end_ns)
            slot.prefill_done_ns
        else if (slot.first_generated_token_ns > 0 and slot.first_generated_token_ns <= end_ns)
            slot.first_generated_token_ns
        else
            slot.admit_ns;
        const total_ns = end_ns -| decode_anchor;
        if (total_ns > 0) {
            const total_s = @as(f64, @floatFromInt(total_ns)) / 1_000_000_000.0;
            const cnt = @as(f64, @floatFromInt(slot.completion_tokens));
            return .{
                .ttft_ms = ttft_ms,
                .tpot_ms = (total_s * 1000.0) / cnt,
                .tok_per_s = cnt / total_s,
            };
        }
    }
    return .{ .ttft_ms = ttft_ms, .tpot_ms = 0.0, .tok_per_s = 0.0 };
}

pub fn finishSlotResponse(self: *Server, slot: *ConnectionSlot, raw_reason: FinishReason) void {
    if (slot.stream) {
        if (!ensureStreamPreamble(self, slot)) return;
    }
    if (slot.endpoint == .completions) {
        const RawHoldFlushCtx = struct {
            server: *Server,
            slot: *ConnectionSlot,
            fn onSafe(ctx: *@This(), safe_bytes: []const u8) error{BufferTooSmall}!void {
                if (safe_bytes.len == 0) return;
                if (ctx.slot.first_emitted_ns == 0) {
                    const now = monotonicNowNs();
                    ctx.slot.first_emitted_ns = now;
                    if (ctx.slot.first_token_ns == 0) ctx.slot.first_token_ns = now;
                }
                appendNonStreamSpan(ctx.server, ctx.slot, .content, safe_bytes);
                if (ctx.slot.stream) {
                    try appendStreamDelta(ctx.server, ctx.slot, .content, safe_bytes);
                }
            }
        };
        var rhfctx = RawHoldFlushCtx{ .server = self, .slot = slot };
        slot.stop_holdback.flush(&rhfctx, RawHoldFlushCtx.onSafe) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
            return;
        };
    } else {
        // 1. Flush any un-matched partial stop-sequence prefix bytes (only when NOT stopped by a match!).
        {
            const HoldFlushCtx = struct {
                server: *Server,
                slot: *ConnectionSlot,
                fn onSafe(ctx: *@This(), safe_bytes: []const u8) error{BufferTooSmall}!void {
                    if (safe_bytes.len == 0) return;
                    const ThinkCtx = struct {
                        server: *Server,
                        slot: *ConnectionSlot,
                        fn onSpan(tctx: *@This(), channel: StreamChannel, span: []const u8) error{BufferTooSmall}!void {
                            if (span.len == 0) return;
                            if (channel == .reasoning and tctx.slot.thinking_budget_exhausted) return;
                            try dispatchChannelSpan(tctx.server, tctx.slot, channel, span);
                        }
                    };
                    var tctx = ThinkCtx{ .server = ctx.server, .slot = ctx.slot };
                    try ctx.slot.think_splitter.feed(safe_bytes, &tctx, ThinkCtx.onSpan);
                }
            };
            var hfctx = HoldFlushCtx{ .server = self, .slot = slot };
            slot.stop_holdback.flush(&hfctx, HoldFlushCtx.onSafe) catch {
                kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                return;
            };
        }

        // 2. Flush any buffered partial `<think>` / `</think>` bytes.
        {
            const FlushCtx = struct {
                server: *Server,
                slot: *ConnectionSlot,
                fn onSpan(ctx: *@This(), channel: StreamChannel, span: []const u8) error{BufferTooSmall}!void {
                    if (span.len == 0) return;
                    if (channel == .reasoning and ctx.slot.thinking_budget_exhausted) return;
                    try dispatchChannelSpan(ctx.server, ctx.slot, channel, span);
                }
            };
            var fctx = FlushCtx{ .server = self, .slot = slot };
            slot.think_splitter.flush(&fctx, FlushCtx.onSpan) catch {
                kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                return;
            };
        }

        // 3. Flush any buffered partial `<tool_call>` bytes.
        {
            const ToolFlushCtx = struct {
                server: *Server,
                slot: *ConnectionSlot,
                fn onToolEvent(ctx: *@This(), tev: ToolCallStreamEvent) error{BufferTooSmall}!void {
                    try handleToolCallEvent(ctx.server, ctx.slot, tev);
                }
            };
            var tfctx = ToolFlushCtx{ .server = self, .slot = slot };
            slot.tool_parser.flush(&tfctx, ToolFlushCtx.onToolEvent) catch {
                kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                return;
            };
        }
    }

    // Upgrade finish_reason to `.tool_calls` (`"tool_calls"` / `"tool_use"`) when tool calls were emitted!
    const reason: FinishReason = if (slot.endpoint != .completions and slot.tool_parser.hasToolCalls() and (raw_reason == .stop or raw_reason == .stop_sequence))
        .tool_calls
    else if (slot.stop_holdback.stopped)
        .stop_sequence
    else
        raw_reason;

    const end_ns = monotonicNowNs();
    const timings = computeTimings(slot, end_ns);
    if (timings.tok_per_s > 0.0 and std.math.isFinite(timings.tok_per_s)) {
        self.last_tok_per_s_x100.store(@intFromFloat(@min(timings.tok_per_s * 100.0, 1e12)), .release);
    }
    if (!slot.log_emitted) {
        slot.log_emitted = true;
        access_log.logGenerationDone(
            &self.config,
            slot,
            reason,
            .{ .ttft_ms = timings.ttft_ms, .tok_per_s = timings.tok_per_s },
            end_ns,
        );
    }
    const total_tokens: u32 = slot.prompt_tokens +| slot.completion_tokens;
    const was_truncated = slot.nonstream_reasoning_truncated or slot.nonstream_content_truncated or slot.tool_calls_truncated;
    const inc_reason: IncompleteReason = if (was_truncated)
        .max_response_bytes
    else if (reason == .length)
        .max_output_tokens
    else
        .none;
    const rec_status: ResponseRecordStatus = if (reason == .cancelled)
        .cancelled
    else if (was_truncated or reason == .length)
        .incomplete
    else
        .completed;
    finalizeStatefulResponseRecord(self, slot, rec_status, inc_reason);

    if (slot.stream) {
        if (slot.endpoint == .responses) {
            flushAndCloseResponsesOpenItems(self, slot) catch {
                kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                return;
            };
            _ = kqueue_server.internal.flushTx(self, slot);
            slot.compactTx();
            var w = FixedWriter.init(slot.tx_buf[slot.tx_write_pos..]);
            const sc = slot.responses_seq_num;
            slot.responses_seq_num += 1;
            const reasoning = slot.nonstream_reasoning_buf[0..slot.nonstream_reasoning_len];
            const content = slot.nonstream_content_buf[0..slot.nonstream_content_len];
            const write_ok: bool = blk: {
                const term_event_name = if (rec_status == .cancelled) "response.cancelled" else "response.completed";
                w.print(
                    "event: {s}\ndata: {{\"type\":\"{s}\",\"sequence_number\":{d},\"response\":{{\"id\":\"resp_{d}\",\"object\":\"response\",\"created_at\":{d},\"status\":\"{s}\",\"model\":\"",
                    .{ term_event_name, term_event_name, sc, slot.request_id, slot.created_unix, rec_status.name() },
                ) catch break :blk false;
                w.writeJsonEscaped(slot.modelSlice()) catch break :blk false;
                w.print("\",\"seed_used\":{d},\"seed_source\":\"{s}\"", .{
                    slot.seed_used,
                    slot.seed_source.name(),
                }) catch break :blk false;
                if (rec_status == .incomplete and inc_reason != .none) {
                    w.print(",\"incomplete_details\":{{\"reason\":\"{s}\"}}", .{inc_reason.name()}) catch break :blk false;
                }
                if (slot.previous_response_id_len > 0) {
                    w.writeAll(",\"previous_response_id\":\"") catch break :blk false;
                    w.writeJsonEscaped(slot.previousResponseIdSlice()) catch break :blk false;
                    w.writeByte('"') catch break :blk false;
                } else {
                    w.writeAll(",\"previous_response_id\":null") catch break :blk false;
                }
                w.writeAll(",\"output\":") catch break :blk false;
                writeResponsesOutputArrayJson(
                    &w,
                    slot.request_id,
                    rec_status.name(),
                    reasoning,
                    content,
                    slot.reasoning_summary,
                    slot.stored_tool_call_count > 0,
                    slot.stored_tool_calls[0..slot.stored_tool_call_count],
                ) catch break :blk false;
                w.writeAll(",\"output_text\":\"") catch break :blk false;
                w.writeJsonEscaped(content) catch break :blk false;
                w.print(
                    "\",\"usage\":{{\"input_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}},\"output_tokens\":{d},\"output_tokens_details\":{{\"reasoning_tokens\":{d}}},\"total_tokens\":{d}}}," ++
                        "\"aminfer_timings\":{{\"ttft_ms\":{d:.3},\"tpot_ms\":{d:.3},\"tok_per_s\":{d:.2}}}}}}}\n\n",
                    .{
                        slot.prompt_tokens,
                        slot.cached_tokens,
                        slot.completion_tokens,
                        slot.reasoning_tokens,
                        total_tokens,
                        timings.ttft_ms,
                        timings.tpot_ms,
                        timings.tok_per_s,
                    },
                ) catch break :blk false;
                break :blk true;
            };
            if (!write_ok) {
                kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                return;
            }
            slot.tx_write_pos += w.pos;
            kqueue_server.internal.releaseRequestCount(self, slot);
            slot.state = .draining_response;
            if (kqueue_server.internal.flushTx(self, slot) and slot.pendingTxLen() == 0) {
                kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
            }
            return;
        }

        var buf: [4096]u8 = undefined;
        var w = FixedWriter.init(&buf);
        switch (slot.endpoint) {
            .chat_completions => {
                w.print(
                    "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"",
                    .{ slot.request_id, slot.created_unix },
                ) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
                w.writeJsonEscaped(slot.modelSlice()) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
                w.print(
                    "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]," ++
                        "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}}}," ++
                        "\"aminfer_timings\":{{\"ttft_ms\":{d:.3},\"tpot_ms\":{d:.3},\"tok_per_s\":{d:.2}}}}}\n\n",
                    .{
                        slot.seed_used,
                        slot.seed_source.name(),
                        reason.openAiName(),
                        slot.prompt_tokens,
                        slot.completion_tokens,
                        total_tokens,
                        slot.cached_tokens,
                        slot.reasoning_tokens,
                        timings.ttft_ms,
                        timings.tpot_ms,
                        timings.tok_per_s,
                    },
                ) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
                if (slot.stream_include_usage) {
                    // OpenAI `stream_options.include_usage`: emit dedicated final usage chunk (`choices: []`).
                    w.print(
                        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"",
                        .{ slot.request_id, slot.created_unix },
                    ) catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                    w.writeJsonEscaped(slot.modelSlice()) catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                    w.print(
                        "\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}}}}}\n\n",
                        .{
                            slot.prompt_tokens,
                            slot.completion_tokens,
                            total_tokens,
                            slot.cached_tokens,
                            slot.reasoning_tokens,
                        },
                    ) catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                }
                w.writeAll("data: [DONE]\n\n") catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
            },
            .completions => {
                w.print(
                    "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"",
                    .{ slot.request_id, slot.created_unix },
                ) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
                w.writeJsonEscaped(slot.modelSlice()) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
                w.print(
                    "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"{s}\"}}]," ++
                        "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}}}," ++
                        "\"aminfer_timings\":{{\"ttft_ms\":{d:.3},\"tpot_ms\":{d:.3},\"tok_per_s\":{d:.2}}}}}\n\n",
                    .{
                        slot.seed_used,
                        slot.seed_source.name(),
                        reason.openAiName(),
                        slot.prompt_tokens,
                        slot.completion_tokens,
                        total_tokens,
                        slot.cached_tokens,
                        slot.reasoning_tokens,
                        timings.ttft_ms,
                        timings.tpot_ms,
                        timings.tok_per_s,
                    },
                ) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
                if (slot.stream_include_usage) {
                    w.print(
                        "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"",
                        .{ slot.request_id, slot.created_unix },
                    ) catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                    w.writeJsonEscaped(slot.modelSlice()) catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                    w.print(
                        "\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}}}}}\n\n",
                        .{
                            slot.prompt_tokens,
                            slot.completion_tokens,
                            total_tokens,
                            slot.cached_tokens,
                            slot.reasoning_tokens,
                        },
                    ) catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                }
                w.writeAll("data: [DONE]\n\n") catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
            },
            .responses => unreachable,
            .messages => {
                if (slot.anthropic_block != .none) {
                    writeAnthropicBlockStop(self, slot, &w) catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                    slot.anthropic_block = .none;
                }
                w.print(
                    "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":",
                    .{reason.anthropicName()},
                ) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
                if (slot.stop_holdback.matchedSequence(&slot.stop_config)) |mseq| {
                    w.writeByte('"') catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                    w.writeJsonEscaped(mseq) catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                    w.writeByte('"') catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                } else {
                    w.writeAll("null") catch {
                        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                        return;
                    };
                }
                w.print(
                    "}},\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}},\"aminfer_timings\":{{\"ttft_ms\":{d:.3},\"tpot_ms\":{d:.3},\"tok_per_s\":{d:.2}}}}}\n\n" ++
                        "event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                    .{
                        slot.prompt_tokens,
                        slot.cached_tokens,
                        slot.completion_tokens,
                        timings.ttft_ms,
                        timings.tpot_ms,
                        timings.tok_per_s,
                    },
                ) catch {
                    kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
                    return;
                };
            },
        }

        slot.appendTx(w.written()) catch {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
            return;
        };

        // Request accounting transitions to `.draining_response` once worker finishes.
        kqueue_server.internal.releaseRequestCount(self, slot);
        slot.state = .draining_response;
        if (kqueue_server.internal.flushTx(self, slot) and slot.pendingTxLen() == 0) {
            kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        }
        return;
    }

    // Non-streaming JSON response: format directly into `slot.tx_buf` with a
    // reserved header prefix so zero extra scratch buffers are required.
    kqueue_server.internal.releaseRequestCount(self, slot);
    writeNonStreamJsonResponse(self, slot, reason, rec_status, inc_reason, timings, total_tokens);
}

pub fn writeNonStreamJsonResponse(
    self: *Server,
    slot: *ConnectionSlot,
    reason: FinishReason,
    rec_status: ResponseRecordStatus,
    inc_reason: IncompleteReason,
    timings: Timings,
    total_tokens: u32,
) void {
    const HEADER_RESERVE: usize = 768;
    if (slot.tx_buf.len <= HEADER_RESERVE) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, false);
        return;
    }
    var bw = FixedWriter.init(slot.tx_buf[HEADER_RESERVE..]);
    const reasoning = slot.nonstream_reasoning_buf[0..slot.nonstream_reasoning_len];
    const content = slot.nonstream_content_buf[0..slot.nonstream_content_len];
    const has_tools = slot.stored_tool_call_count > 0;

    const ok: bool = blk: {
        switch (slot.endpoint) {
            .completions => {
                bw.print(
                    "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"",
                    .{ slot.request_id, slot.created_unix },
                ) catch break :blk false;
                bw.writeJsonEscaped(slot.modelSlice()) catch break :blk false;
                bw.print(
                    "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"choices\":[{{\"text\":\"",
                    .{ slot.seed_used, slot.seed_source.name() },
                ) catch break :blk false;
                bw.writeJsonEscaped(content) catch break :blk false;
                bw.print(
                    "\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}}}," ++
                        "\"aminfer_timings\":{{\"ttft_ms\":{d:.3},\"tpot_ms\":{d:.3},\"tok_per_s\":{d:.2}}}}}",
                    .{
                        reason.openAiName(),
                        slot.prompt_tokens,
                        slot.completion_tokens,
                        total_tokens,
                        slot.cached_tokens,
                        slot.reasoning_tokens,
                        timings.ttft_ms,
                        timings.tpot_ms,
                        timings.tok_per_s,
                    },
                ) catch break :blk false;
            },
            .chat_completions => {
                bw.print(
                    "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"",
                    .{ slot.request_id, slot.created_unix },
                ) catch break :blk false;
                bw.writeJsonEscaped(slot.modelSlice()) catch break :blk false;
                bw.print(
                    "\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":",
                    .{ slot.seed_used, slot.seed_source.name() },
                ) catch break :blk false;
                if (has_tools and content.len == 0) {
                    bw.writeAll("null") catch break :blk false;
                } else {
                    bw.writeByte('"') catch break :blk false;
                    bw.writeJsonEscaped(content) catch break :blk false;
                    bw.writeByte('"') catch break :blk false;
                }
                if (reasoning.len > 0) {
                    bw.writeAll(",\"reasoning_content\":\"") catch break :blk false;
                    bw.writeJsonEscaped(reasoning) catch break :blk false;
                    bw.writeByte('"') catch break :blk false;
                } else {
                    bw.writeAll(",\"reasoning_content\":null") catch break :blk false;
                }
                if (has_tools) {
                    bw.writeAll(",\"tool_calls\":[") catch break :blk false;
                    for (slot.stored_tool_calls[0..slot.stored_tool_call_count], 0..) |*tc, idx| {
                        if (idx > 0) bw.writeByte(',') catch break :blk false;
                        bw.writeAll("{\"id\":\"") catch break :blk false;
                        bw.writeJsonEscaped(tc.idSlice()) catch break :blk false;
                        bw.writeAll("\",\"type\":\"function\",\"function\":{\"name\":\"") catch break :blk false;
                        bw.writeJsonEscaped(tc.nameSlice()) catch break :blk false;
                        bw.writeAll("\",\"arguments\":\"") catch break :blk false;
                        bw.writeJsonEscaped(if (tc.args_len > 0) tc.argsSlice() else "{}") catch break :blk false;
                        bw.writeAll("\"}}") catch break :blk false;
                    }
                    bw.writeByte(']') catch break :blk false;
                }
                bw.print(
                    "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}}}," ++
                        "\"aminfer_timings\":{{\"ttft_ms\":{d:.3},\"tpot_ms\":{d:.3},\"tok_per_s\":{d:.2}}}}}",
                    .{
                        reason.openAiName(),
                        slot.prompt_tokens,
                        slot.completion_tokens,
                        total_tokens,
                        slot.cached_tokens,
                        slot.reasoning_tokens,
                        timings.ttft_ms,
                        timings.tpot_ms,
                        timings.tok_per_s,
                    },
                ) catch break :blk false;
            },
            .responses => {
                bw.print(
                    "{{\"id\":\"resp_{d}\",\"object\":\"response\",\"created_at\":{d},\"status\":\"{s}\",\"model\":\"",
                    .{ slot.request_id, slot.created_unix, rec_status.name() },
                ) catch break :blk false;
                bw.writeJsonEscaped(slot.modelSlice()) catch break :blk false;
                bw.print("\",\"seed_used\":{d},\"seed_source\":\"{s}\"", .{
                    slot.seed_used,
                    slot.seed_source.name(),
                }) catch break :blk false;
                if (rec_status == .incomplete and inc_reason != .none) {
                    bw.print(",\"incomplete_details\":{{\"reason\":\"{s}\"}}", .{inc_reason.name()}) catch break :blk false;
                }
                if (slot.previous_response_id_len > 0) {
                    bw.writeAll(",\"previous_response_id\":\"") catch break :blk false;
                    bw.writeJsonEscaped(slot.previousResponseIdSlice()) catch break :blk false;
                    bw.writeByte('"') catch break :blk false;
                }
                bw.writeAll(",\"output\":") catch break :blk false;
                writeResponsesOutputArrayJson(
                    &bw,
                    slot.request_id,
                    rec_status.name(),
                    reasoning,
                    content,
                    slot.reasoning_summary,
                    has_tools,
                    slot.stored_tool_calls[0..slot.stored_tool_call_count],
                ) catch break :blk false;
                bw.writeAll(",\"output_text\":\"") catch break :blk false;
                bw.writeJsonEscaped(content) catch break :blk false;
                bw.print(
                    "\",\"usage\":{{\"input_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}},\"output_tokens\":{d},\"output_tokens_details\":{{\"reasoning_tokens\":{d}}},\"total_tokens\":{d}}}," ++
                        "\"aminfer_timings\":{{\"ttft_ms\":{d:.3},\"tpot_ms\":{d:.3},\"tok_per_s\":{d:.2}}}}}",
                    .{
                        slot.prompt_tokens,
                        slot.cached_tokens,
                        slot.completion_tokens,
                        slot.reasoning_tokens,
                        total_tokens,
                        timings.ttft_ms,
                        timings.tpot_ms,
                        timings.tok_per_s,
                    },
                ) catch break :blk false;
            },
            .messages => {
                bw.print(
                    "{{\"id\":\"msg_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"",
                    .{slot.request_id},
                ) catch break :blk false;
                bw.writeJsonEscaped(slot.modelSlice()) catch break :blk false;
                bw.print("\",\"seed_used\":{d},\"seed_source\":\"{s}\",\"content\":[", .{
                    slot.seed_used,
                    slot.seed_source.name(),
                }) catch break :blk false;
                var need_comma = false;
                if (reasoning.len > 0) {
                    var sig_hex: [64]u8 = undefined;
                    const sig = computeThinkingSignature(&self.signature_key, slot.modelSlice(), reasoning, &sig_hex);
                    bw.writeAll("{\"type\":\"thinking\",\"thinking\":\"") catch break :blk false;
                    bw.writeJsonEscaped(reasoning) catch break :blk false;
                    bw.writeAll("\",\"signature\":\"") catch break :blk false;
                    bw.writeAll(sig) catch break :blk false;
                    bw.writeAll("\"}") catch break :blk false;
                    need_comma = true;
                }
                if (content.len > 0 or !has_tools) {
                    if (need_comma) bw.writeByte(',') catch break :blk false;
                    bw.writeAll("{\"type\":\"text\",\"text\":\"") catch break :blk false;
                    bw.writeJsonEscaped(content) catch break :blk false;
                    bw.writeAll("\"}") catch break :blk false;
                    need_comma = true;
                }
                for (slot.stored_tool_calls[0..slot.stored_tool_call_count]) |*tc| {
                    if (need_comma) bw.writeByte(',') catch break :blk false;
                    bw.writeAll("{\"type\":\"tool_use\",\"id\":\"") catch break :blk false;
                    bw.writeJsonEscaped(tc.idSlice()) catch break :blk false;
                    bw.writeAll("\",\"name\":\"") catch break :blk false;
                    bw.writeJsonEscaped(tc.nameSlice()) catch break :blk false;
                    bw.writeAll("\",\"input\":") catch break :blk false;
                    bw.writeAll(if (tc.args_len > 0) tc.argsSlice() else "{}") catch break :blk false;
                    bw.writeByte('}') catch break :blk false;
                    need_comma = true;
                }
                bw.print(
                    "],\"stop_reason\":\"{s}\",\"stop_sequence\":",
                    .{reason.anthropicName()},
                ) catch break :blk false;
                if (slot.stop_holdback.matchedSequence(&slot.stop_config)) |mseq| {
                    bw.writeByte('"') catch break :blk false;
                    bw.writeJsonEscaped(mseq) catch break :blk false;
                    bw.writeByte('"') catch break :blk false;
                } else {
                    bw.writeAll("null") catch break :blk false;
                }
                bw.print(
                    ",\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}}," ++
                        "\"aminfer_timings\":{{\"ttft_ms\":{d:.3},\"tpot_ms\":{d:.3},\"tok_per_s\":{d:.2}}}}}",
                    .{
                        slot.prompt_tokens,
                        slot.cached_tokens,
                        slot.completion_tokens,
                        timings.ttft_ms,
                        timings.tpot_ms,
                        timings.tok_per_s,
                    },
                ) catch break :blk false;
            },
        }
        break :blk true;
    };

    if (!ok) {
        sendErrorResponse(self, slot, 500, "Internal Server Error", null, "response exceeded preallocated tx buffer", "server_error", "tx_overflow");
        return;
    }

    const body_len = bw.pos;
    writeHttpJsonOkHeadersAndSend(self, slot, body_len, HEADER_RESERVE, slot.seed_used, slot.seed_source);
}

pub fn failSlotResponse(self: *Server, slot: *ConnectionSlot, kind: FailureKind, message: []const u8) void {
    const msg = if (message.len > 0) message else "inference engine error";
    const status_code: u16 = switch (kind) {
        .context_length_exceeded, .invalid_request => 400,
        .server_error => 500,
    };
    const reason: []const u8 = switch (kind) {
        .context_length_exceeded, .invalid_request => "Bad Request",
        .server_error => "Internal Server Error",
    };
    const err_type: []const u8 = switch (kind) {
        .context_length_exceeded, .invalid_request => "invalid_request_error",
        .server_error => "server_error",
    };
    const err_code: []const u8 = switch (kind) {
        .context_length_exceeded => "context_length_exceeded",
        .invalid_request => "invalid_request",
        .server_error => "inference_error",
    };

    if (!slot.stream or !slot.sse_headers_sent) {
        rollbackStatefulResponseSlot(self, slot);
        if (!slot.log_emitted) {
            slot.log_emitted = true;
            access_log.logGenerationFailed(&self.config, slot, status_code, msg, monotonicNowNs());
        }
        kqueue_server.internal.releaseRequestCount(self, slot);
        sendErrorResponse(self, slot, status_code, reason, null, msg, err_type, err_code);
        return;
    }

    // SSE headers already sent: finalize stateful response as failed, emit terminal
    // error event, log status 200, and close cleanly.
    finalizeStatefulResponseRecord(self, slot, .failed, .none);
    if (!slot.log_emitted) {
        slot.log_emitted = true;
        access_log.logGenerationFailed(&self.config, slot, 200, msg, monotonicNowNs());
    }
    var buf: [1024]u8 = undefined;
    var w = FixedWriter.init(&buf);
    const write_ok = blk: {
        if (slot.endpoint == .messages) {
            w.print("event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"{s}\",\"message\":\"", .{err_type}) catch break :blk false;
            w.writeJsonEscaped(msg) catch break :blk false;
            w.writeAll("\"}}\n\n") catch break :blk false;
        } else {
            w.writeAll("event: error\ndata: {\"error\":{\"message\":\"") catch break :blk false;
            w.writeJsonEscaped(msg) catch break :blk false;
            w.print("\",\"type\":\"{s}\",\"code\":\"{s}\"}}}}\n\ndata: [DONE]\n\n", .{ err_type, err_code }) catch break :blk false;
        }
        break :blk true;
    };
    if (!write_ok) {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
        return;
    }
    slot.appendTx(w.written()) catch {
        kqueue_server.internal.closeSlotSocketAndRelease(self, slot, true);
        return;
    };
    kqueue_server.internal.releaseRequestCount(self, slot);
    slot.state = .draining_response;
    if (kqueue_server.internal.flushTx(self, slot) and slot.pendingTxLen() == 0) {
        kqueue_server.internal.finishHttpExchange(self, slot);
    }
}
