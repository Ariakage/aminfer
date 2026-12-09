//! Shared configuration, error sets, constants, request/job types, connection slots,
//! and lock-free `TokenStream` for the bare-metal HTTP/1.1 + SSE server.

const std = @import("std");
const ring = @import("../../runtime/ring.zig");
const rng_mod = @import("../../runtime/rng.zig");
const batch_sched = @import("../../runtime/batch_scheduler.zig");
const ngram_nvme = @import("../../spec/ngram_nvme.zig");
const paths = @import("../../platform/paths.zig");
const grammar_mod = @import("../../spec/grammar.zig");
const sampling_mod = @import("../../spec/sampling.zig");
const tokenizer_mod = @import("../../model/tokenizer.zig");
const chat_template = @import("../../model/chat_template.zig");
const amf = @import("../../format/amf.zig");
const lora_mod = @import("../../model/lora.zig");
const tls_mod = @import("../../bridge/tls.zig");
const HmacSha256 = std.crypto.auth.hmac.sha2.HmacSha256;
const framing = @import("framing_json.zig");
const kqueue_server = @import("kqueue_server.zig");
const access_log = @import("access_log.zig");

pub const LogLevel = access_log.LogLevel;
pub const LogSink = access_log.LogSink;
pub const MAX_LOG_PATH_BYTES = access_log.MAX_LOG_PATH_BYTES;

pub const APPLE_PAGE_SIZE: usize = 16384;
/// Maximum byte length of a per-request `"ngram_domain"` identifier.
pub const MAX_NGRAM_DOMAIN_BYTES: usize = ngram_nvme.MAX_DOMAIN_ID_BYTES;

pub const DEFAULT_MAX_CONNS: usize = 32;
pub const DEFAULT_MAX_ACTIVE_REQUESTS: usize = 16;
pub const DEFAULT_MAX_REQUEST_BYTES: usize = 64 * 1024;
pub const DEFAULT_MAX_PROMPT_BYTES: usize = 64 * 1024;
pub const DEFAULT_TX_BUF_BYTES: usize = 256 * 1024;
pub const DEFAULT_NONSTREAM_REASONING_BYTES: usize = 64 * 1024;
pub const DEFAULT_NONSTREAM_CONTENT_BYTES: usize = 128 * 1024;
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 256 * 1024;
pub const DEFAULT_TOKEN_RING_CAP: usize = 256;
pub const DEFAULT_JOB_RING_CAP: usize = 64;
pub const DEFAULT_MAX_TOKENS: u32 = 256;

/// Maximum UTF-8 bytes carried in one lock-free `TokenEvent`.
pub const MAX_CHUNK_TEXT_BYTES: usize = 128;
pub const MAX_MODEL_ID_BYTES: usize = 128;
pub const MAX_JSON_DEPTH: usize = 64;
pub const MAX_API_KEY_BYTES: usize = 256;
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 103;
pub const MAX_ANTHROPIC_VERSION_BYTES: usize = 32;
pub const MAX_RESPONSE_ID_BYTES: usize = 48;
pub const MAX_TOOL_NAME_BYTES: usize = 64;
pub const MAX_TOOL_CALL_ID_BYTES: usize = 48;
pub const MAX_TOOLS_PER_REQUEST: usize = 64;
pub const MAX_STORED_TOOL_CALLS: usize = 8;

/// Upper bounds for startup auto-scaled HTTP payload & prompt buffers (`computeServePayloadBudgets`).
pub const MAX_AUTO_PROMPT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_AUTO_TEXT_REQUEST_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_AUTO_TOTAL_REQUEST_BYTES: usize = 32 * 1024 * 1024;
pub const AUTO_PAYLOAD_SLAB_SOFT_CAP_BYTES: usize = 512 * 1024 * 1024;

pub const ServePayloadBudgets = struct {
    max_request_bytes: usize,
    max_prompt_bytes: usize,
    nonstream_content_bytes: usize,
};

/// Computes startup preallocated HTTP request/prompt/scratch budgets from `max_seq_len`,
/// vision capability, `max_media_bytes`, and `max_conns` (zero hot-path heap allocation).
/// Explicit caller overrides (`explicit_request_bytes`, `explicit_prompt_bytes`) always win.
pub fn computeServePayloadBudgets(
    max_seq_len: u32,
    max_conns: usize,
    has_vision: bool,
    max_media_bytes: usize,
    explicit_request_bytes: ?usize,
    explicit_prompt_bytes: ?usize,
) ServePayloadBudgets {
    const seq_bytes: usize = std.math.mul(usize, @as(usize, max_seq_len), 8) catch MAX_AUTO_PROMPT_BYTES;
    var auto_prompt: usize = std.mem.alignForward(
        usize,
        @max(@as(usize, 128 * 1024), @min(seq_bytes, MAX_AUTO_PROMPT_BYTES)),
        APPLE_PAGE_SIZE,
    );
    const text_req_unclamped: usize = std.math.mul(usize, auto_prompt, 4) catch MAX_AUTO_TEXT_REQUEST_BYTES;
    const text_req: usize = std.mem.alignForward(
        usize,
        @max(@as(usize, 1024 * 1024), @min(text_req_unclamped, MAX_AUTO_TEXT_REQUEST_BYTES)),
        APPLE_PAGE_SIZE,
    );
    const vision_b64_extra: usize = if (has_vision and max_media_bytes > 0) blk: {
        const b64_bytes = std.math.mul(usize, (max_media_bytes + 2) / 3, 4) catch MAX_AUTO_TOTAL_REQUEST_BYTES;
        const with_hdr = b64_bytes +| (64 * 1024);
        break :blk std.mem.alignForward(usize, @min(with_hdr, MAX_AUTO_TOTAL_REQUEST_BYTES), APPLE_PAGE_SIZE);
    } else 0;
    var auto_req: usize = @min(MAX_AUTO_TOTAL_REQUEST_BYTES, text_req +| vision_b64_extra);

    // Keep auto-scaled virtual slab bounded on extreme `--max-conns` without clipping normal servers.
    if (explicit_request_bytes == null and explicit_prompt_bytes == null and max_conns > 0) {
        const per_conn_soft_cap: usize = @max(@as(usize, 512 * 1024), AUTO_PAYLOAD_SLAB_SOFT_CAP_BYTES / max_conns);
        const auto_ns: usize = @max(DEFAULT_NONSTREAM_CONTENT_BYTES, auto_prompt);
        const total_per_conn: usize = auto_req +| auto_prompt +| auto_ns;
        if (total_per_conn > per_conn_soft_cap) {
            const capped_prompt = std.mem.alignBackward(
                usize,
                @max(@as(usize, 128 * 1024), @min(auto_prompt, per_conn_soft_cap / 4)),
                APPLE_PAGE_SIZE,
            );
            const capped_req = std.mem.alignBackward(
                usize,
                @max(@as(usize, 256 * 1024), @min(auto_req, per_conn_soft_cap -| (capped_prompt * 2))),
                APPLE_PAGE_SIZE,
            );
            auto_prompt = capped_prompt;
            auto_req = @max(capped_req, capped_prompt);
        }
    }

    const final_prompt: usize = explicit_prompt_bytes orelse auto_prompt;
    const final_req: usize = explicit_request_bytes orelse @max(auto_req, final_prompt);
    const final_ns_content: usize = @max(DEFAULT_NONSTREAM_CONTENT_BYTES, final_prompt);
    return .{
        .max_request_bytes = final_req,
        .max_prompt_bytes = final_prompt,
        .nonstream_content_bytes = final_ns_content,
    };
}
pub const DEFAULT_STATEFUL_RESPONSE_SLOTS: usize = 64;
pub const DEFAULT_STATEFUL_RESPONSE_PROMPT_BYTES: usize = 64 * 1024;
pub const DEFAULT_STATEFUL_RESPONSE_CONTENT_BYTES: usize = 64 * 1024;
pub const DEFAULT_STATEFUL_RESPONSE_REASONING_BYTES: usize = 32 * 1024;
pub const DEFAULT_STATEFUL_RESPONSE_INPUT_ITEMS_BYTES: usize = 16 * 1024;
pub const MAX_STATEFUL_INPUT_ITEMS: usize = 16;
pub const MAX_DISPLAY_NAME_BYTES: usize = 96;
pub const MAX_CORS_ORIGIN_BYTES: usize = 256;
pub const MAX_FIM_TOKEN_BYTES: usize = 64;
pub const MAX_COMPLETION_TOKEN_IDS: usize = 1024;
pub const MAX_MEDIA_ITEMS_PER_REQUEST: usize = 4;
pub const DEFAULT_MAX_MEDIA_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_EMBEDDING_INPUTS: usize = 32;
pub const MAX_RERANK_DOCS: usize = 64;
pub const MAX_EMBEDDING_DIM: usize = 8192;

/// Minimum contiguous TX headroom required before popping another streaming
/// `TokenEvent` from a slot's SPSC ring (prevents truncation under TCP backpressure).
pub const STREAM_TX_HEADROOM_BYTES: usize = 2048;

pub const UDATA_LISTEN: u64 = std.math.maxInt(u64);
pub const UDATA_WAKEUP: u64 = std.math.maxInt(u64) - 1;
pub const UDATA_UNIX_LISTEN: u64 = std.math.maxInt(u64) - 2;
pub const USER_IDENT_WAKEUP: u64 = 1;
pub const WORKER_IDENT_WAKEUP: u64 = 2;

pub const STATIC_503_BODY: []const u8 =
    "{\"error\":{\"message\":\"server busy: all preallocated request slots are in use\",\"type\":\"server_error\",\"code\":\"server_overloaded\"}}";

pub const STATIC_503_RESPONSE: []const u8 = std.fmt.comptimePrint(
    "HTTP/1.1 503 Service Unavailable\r\n" ++
        "Content-Type: application/json\r\n" ++
        "Content-Length: {d}\r\n" ++
        "Connection: close\r\n" ++
        "\r\n" ++
        "{s}",
    .{ STATIC_503_BODY.len, STATIC_503_BODY },
);

pub const STATIC_100_CONTINUE: []const u8 = "HTTP/1.1 100 Continue\r\n\r\n";

pub const Error = error{
    InvalidConfig,
    InvalidIpv4,
    OutOfMemory,
    SocketFailed,
    SetSockOptFailed,
    FcntlFailed,
    BindFailed,
    ListenFailed,
    GetSockNameFailed,
    KqueueFailed,
    KeventFailed,
    ThreadSpawnFailed,
    AlreadyStarted,
    RingInitFailed,
} || tls_mod.TlsError;

pub const ParseError = error{
    InvalidJson,
    MissingRequiredField,
    InvalidFieldValue,
    UnsupportedFeature,
    BufferTooSmall,
    DepthExceeded,
    RemoteMediaNotSupported,
    InvalidMediaBase64,
    TooManyMediaItems,
    MediaTooLarge,
};

pub const Endpoint = enum(u8) {
    chat_completions = 0,
    responses = 1,
    messages = 2,
    completions = 3,
};

pub const JobKind = enum(u8) {
    generate = 0,
    embeddings = 1,
    rerank = 2,
};

pub const EffectiveSeedSource = enum(u8) {
    greedy = 0,
    explicit = 1,
    hardware_trng = 2,

    pub fn name(self: EffectiveSeedSource) []const u8 {
        return switch (self) {
            .greedy => "greedy",
            .explicit => "explicit",
            .hardware_trng => "hardware_trng",
        };
    }
};

pub const FinishReason = enum(u8) {
    stop = 0,
    length = 1,
    cancelled = 2,
    err = 3,
    tool_calls = 4,
    stop_sequence = 5,

    pub fn openAiName(self: FinishReason) []const u8 {
        return switch (self) {
            .stop, .stop_sequence => "stop",
            .length => "length",
            .cancelled => "stop",
            .err => "stop",
            .tool_calls => "tool_calls",
        };
    }

    pub fn anthropicName(self: FinishReason) []const u8 {
        return switch (self) {
            .stop => "end_turn",
            .length => "max_tokens",
            .cancelled, .stop_sequence => "stop_sequence",
            .err => "end_turn",
            .tool_calls => "tool_use",
        };
    }
};

/// `W19` model selector split (`"<base>:<adapter>"`).
pub const ModelTag = struct {
    base: []const u8,
    adapter: ?[]const u8 = null,
};

/// Splits `"<base>:<adapter>"` (`W19` multi-LoRA selector) with zero allocation.
/// Empty base or trailing colon without adapter falls back cleanly to `adapter = null`.
pub fn parseModelTag(model_id: []const u8) ModelTag {
    if (std.mem.lastIndexOfScalar(u8, model_id, ':')) |colon| {
        if (colon > 0 and colon + 1 < model_id.len) {
            return .{
                .base = model_id[0..colon],
                .adapter = model_id[colon + 1 ..],
            };
        }
    }
    return .{ .base = model_id, .adapter = null };
}

/// Constant-time API key comparison (`C18`, zero branch timing leaks on key bytes).
pub const ToolChoiceMode = enum(u8) {
    auto = 0,
    none = 1,
    required = 2,
    named = 3,
};

pub const ReasoningEffort = chat_template.ReasoningEffort;

pub const ReasoningSummaryMode = enum(u8) {
    auto = 0,
    detailed = 1,
    concise = 2,
    none = 3,

    pub fn parseString(raw: []const u8) error{InvalidFieldValue}!ReasoningSummaryMode {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "detailed")) return .detailed;
        if (std.mem.eql(u8, s, "concise")) return .concise;
        if (std.mem.eql(u8, s, "none")) return .none;
        return error.InvalidFieldValue;
    }

    pub fn name(self: ReasoningSummaryMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .detailed => "detailed",
            .concise => "concise",
            .none => "none",
        };
    }
};

pub const ResponseFormatKind = enum(u8) {
    text = 0,
    json_object = 1,
    json_schema = 2,
    gbnf = 3,
};

pub const ParsedToolSpec = struct {
    name_buf: [MAX_TOOL_NAME_BYTES]u8 = @splat(0),
    name_len: u8 = 0,
    strict: bool = false,
    /// Raw JSON slice of `parameters` (OpenAI) or `input_schema` (Anthropic) inside the request body.
    parameters_json: []const u8 = "",
    description_json: []const u8 = "",

    pub fn nameSlice(self: *const ParsedToolSpec) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

pub const EmbedEncodingFormat = enum(u8) {
    float = 0,
    base64 = 1,
};

pub const EmbedRequest = struct {
    model: []const u8,
    model_tag: ModelTag,
    inputs: [MAX_EMBEDDING_INPUTS][]const u8 = undefined,
    input_count: usize = 0,
    dimensions: ?u32 = null,
    encoding_format: EmbedEncodingFormat = .float,
};

pub const EmbedResult = struct {
    /// Flattened `input_count * dim` f32 embeddings written into `out_vectors`.
    dim: usize,
    prompt_tokens: u32 = 0,
};

pub const EmbeddingHandler = struct {
    ctx: *anyopaque,
    embedFn: *const fn (
        ctx: *anyopaque,
        req: *const EmbedRequest,
        out_vectors: []f32,
    ) anyerror!EmbedResult,
};

pub const RerankRequest = struct {
    model: []const u8,
    model_tag: ModelTag,
    query: []const u8,
    documents: [MAX_RERANK_DOCS][]const u8 = undefined,
    document_count: usize = 0,
    top_n: ?u32 = null,
    return_documents: bool = false,
};

pub const RerankItem = struct {
    index: u32,
    relevance_score: f32,
};

pub const RerankResult = struct {
    count: usize,
    prompt_tokens: u32 = 0,
};

pub const RerankHandler = struct {
    ctx: *anyopaque,
    rerankFn: *const fn (
        ctx: *anyopaque,
        req: *const RerankRequest,
        out_items: []RerankItem,
    ) anyerror!RerankResult,
};

/// Extended live telemetry fields exposed on `GET /health` for `aminfer monitor --server`.
pub const HealthTelemetry = struct {
    active_prefill_slots: u32 = 0,
    active_decode_slots: u32 = 0,
    tok_per_s: f64 = 0.0,
    decode_share: f32 = 0.0,
    prefix_cache_hits: u64 = 0,
    retired_q8_chunks: u64 = 0,
    ang_pack: []const u8 = "",
    tb_peers: u32 = 0,
};

pub const TokenEventKind = enum(u8) {
    prefill_done = 0,
    token_text = 1,
    finished = 2,
    failed = 3,
};

pub const FailureKind = enum(u8) {
    server_error = 0,
    invalid_request = 1,
    context_length_exceeded = 2,
};

pub const TokenEvent = struct {
    generation: u64 = 0,
    kind: TokenEventKind = .token_text,
    finish_reason: FinishReason = .stop,
    failure_kind: FailureKind = .server_error,
    token_count: u32 = 0,
    cached_tokens: u32 = 0,
    timestamp_ns: u64 = 0,
    text_len: u16 = 0,
    text: [MAX_CHUNK_TEXT_BYTES]u8 = undefined,

    pub fn textSlice(self: *const TokenEvent) []const u8 {
        return self.text[0..self.text_len];
    }
};

pub const ModelCapabilities = struct {
    chat: bool = true,
    responses: bool = true,
    messages: bool = true,
    tool_calling: bool = true,
    structured_outputs: bool = true,
    reasoning: bool = false,
    vision: bool = false,
    embeddings: bool = false,
    rerank: bool = false,
    lora: bool = false,
    speculative_decoding: bool = false,
    moe: bool = false,
};

pub const ModelDetailMeta = struct {
    architecture: []const u8 = "unknown",
    display_name: []const u8 = "",
    max_model_len: u32 = 0,
    max_output_tokens: u32 = 0,
    vocab_size: u32 = 0,
    effective_bits_per_weight: f64 = 0.0,
    wired_mib: u64 = 0,
    cold_bytes: u64 = 0,
    capabilities: ModelCapabilities = .{},

    pub fn fromInspection(
        insp: *const amf.AmfInspection,
        max_seq_len: u32,
        caps_override: ?ModelCapabilities,
    ) ModelDetailMeta {
        const arch = insp.archSlice();
        var caps = caps_override orelse ModelCapabilities{};
        if (insp.arch.has_moe) caps.moe = true;
        if (insp.arch.has_vision) caps.vision = true;
        return .{
            .architecture = if (arch.len > 0) arch else "unknown",
            .max_model_len = if (max_seq_len > 0) max_seq_len else insp.arch.max_position_embeddings,
            .vocab_size = insp.arch.vocab_size,
            .effective_bits_per_weight = insp.effective_bits_per_weight,
            .wired_mib = insp.estimated_total_wired_bytes >> 20,
            .cold_bytes = insp.cold_weight_bytes + insp.sparse_table_bytes,
            .capabilities = caps,
        };
    }
};

pub const LoraAdapterMeta = struct {
    name: []const u8,
    display_name: []const u8 = "",
    rank: u32,
    lora_alpha: f32,
    scale: f32,
    wired_bytes: u64 = 0,

    pub fn populateFromRegistry(
        reg: *const lora_mod.LoraRegistry,
        out: *[lora_mod.MAX_ADAPTERS]LoraAdapterMeta,
    ) usize {
        var count: usize = 0;
        for (&reg.slots) |*slot| {
            if (!slot.in_use) continue;
            out[count] = .{
                .name = slot.nameSlice(),
                .rank = slot.rank,
                .lora_alpha = slot.lora_alpha,
                .scale = slot.scale,
                .wired_bytes = slot.wired_bytes,
            };
            count += 1;
        }
        return count;
    }
};

pub const MediaKind = enum(u8) {
    image = 0,
    video = 1,
};

pub const MediaAttachment = struct {
    kind: MediaKind,
    mime_buf: [32]u8 = @splat(0),
    mime_len: u8 = 0,
    data: []const u8,

    pub fn mimeSlice(self: *const MediaAttachment) []const u8 {
        return self.mime_buf[0..self.mime_len];
    }
};

pub const FimTokens = struct {
    prefix: []const u8 = "<|fim_prefix|>",
    suffix: []const u8 = "<|fim_suffix|>",
    middle: []const u8 = "<|fim_middle|>",
};

/// Formats a Unix epoch timestamp (seconds) as RFC 3339 UTC (`YYYY-MM-DDTHH:MM:SSZ`)
/// using Howard Hinnant's civil-from-days integer math with zero heap allocations.
pub const ServerTlsConfig = struct {
    cert_bytes: []const u8,
    key_bytes: ?[]const u8 = null,
    passphrase: ?[]const u8 = null,
};

/// M9.8 `C30` per-request / server-default `LoopCD` contrastive decoding controls (`ADR-0027`).
pub const LoopCdRequestParams = struct {
    enabled: bool = false,
    max_alpha: f32 = 0.5,
    beta: f32 = 0.1,
    exclude_thinking: bool = true,
    max_loops: u32 = 0,
};

pub const ServerConfig = struct {
    host: [4]u8 = .{ 127, 0, 0, 1 },
    /// `0` binds an ephemeral loopback port; read back via `server.boundPort()`.
    port: u16 = 8080,
    model_id: []const u8 = "aminfer-local",
    wired_mib: u64 = 0,
    max_conns: usize = DEFAULT_MAX_CONNS,
    /// Maximum concurrent in-flight inference requests before returning `503`.
    /// Must be `>= 1` and `<= max_conns`.
    max_active_requests: usize = DEFAULT_MAX_ACTIVE_REQUESTS,
    max_request_bytes: usize = DEFAULT_MAX_REQUEST_BYTES,
    max_prompt_bytes: usize = DEFAULT_MAX_PROMPT_BYTES,
    tx_buf_bytes: usize = DEFAULT_TX_BUF_BYTES,
    nonstream_reasoning_bytes: usize = DEFAULT_NONSTREAM_REASONING_BYTES,
    nonstream_content_bytes: usize = DEFAULT_NONSTREAM_CONTENT_BYTES,
    /// Power-of-two capacity of each connection's lock-free token SPSC ring.
    token_ring_cap: usize = DEFAULT_TOKEN_RING_CAP,
    /// Power-of-two capacity of the server->worker lock-free job SPSC ring.
    job_ring_cap: usize = DEFAULT_JOB_RING_CAP,
    backlog: u32 = 128,
    /// Steer the kqueue network thread to `QOS_CLASS_USER_INITIATED` (`runtime-pipeline.md`).
    apply_qos: bool = true,
    /// Maximum concurrent decode batch size in `BatchScheduler` (`0` = `min(max_active_requests, MAX_BATCH_SLOTS)`).
    max_batch_size: usize = 0,
    /// Chunked prefill token budget per continuous-batching iteration (`C14`).
    max_prefill_chunk_tokens: u32 = batch_sched.DEFAULT_MAX_PREFILL_CHUNK_TOKENS,
    /// Preallocated `u32` prompt token capacity per continuous-batching slot.
    max_prompt_tokens: usize = batch_sched.DEFAULT_MAX_PROMPT_TOKENS,
    /// Enable ChatML pre-last-user message-boundary `PrefixCache` checkpoints (`C15`, ADR-0020).
    message_boundary_cache: bool = true,
    /// Target decode wall-time share (`0.0..=1.0`, `0.0` = off) under prefill/decode contention (`C15`, ADR-0020).
    decode_share: f32 = batch_sched.DEFAULT_DECODE_SHARE,
    /// Narrow background prefill chunks (`8K -> 256`, `16K -> 128`) while decode slots are active (`C15`, ADR-0020).
    adaptive_prefill_narrow: bool = true,
    /// Optional hot-swappable multi-pack `.ang` NVMe domain registry exposed on `/v1/ngram-packs*`.
    ngram_registry: ?*ngram_nvme.DomainNgramRegistry = null,
    /// Opt-in constant-time API key (`C18`); when non-null and non-empty, requires matching
    /// `Authorization: Bearer <key>` or `x-api-key: <key>` on `/v1/*` routes.
    api_key: ?[]const u8 = null,
    /// Optional `AF_UNIX` local IPC socket path (`--unix-socket <path>`, `C18`) served
    /// concurrently on the same `kqueue` loop alongside TCP.
    unix_socket_path: ?[]const u8 = null,
    /// Fixed preallocated capacity of stateful `/v1/responses` slot table (`evict_first` LRU).
    stateful_response_slots: usize = DEFAULT_STATEFUL_RESPONSE_SLOTS,
    chat_template: chat_template.ChatTemplate = chat_template.ChatTemplate.preset(.chatml),
    max_response_bytes: ?usize = null,
    http_read_timeout_ms: u32 = 30_000,
    /// Shorter deadline (ms) for receiving HTTP request line + headers (`\r\n\r\n`, `L3`).
    header_read_timeout_ms: u32 = 5_000,
    keepalive_idle_timeout_ms: u32 = 60_000,
    /// Maximum concurrent connections allowed from a single non-loopback IPv4 peer (`0` = unlimited, `L3`).
    max_conns_per_peer: usize = 8,
    /// Explicit override permitting unauthenticated non-loopback TCP binds (`F2`).
    allow_unauthenticated_public_bind: bool = false,
    /// Explicit override bypassing TCP `Host` allowlist validation when `api_key == null` (`F2`).
    allow_any_host: bool = false,
    /// Optional native Zig BPE `Tokenizer` (`W5`) backing `POST /v1/messages/count_tokens`.
    tokenizer: ?*const tokenizer_mod.Tokenizer = null,
    /// Optional `C21` embeddings backend callback for `POST /v1/embeddings`.
    embedding_handler: ?EmbeddingHandler = null,
    /// Optional `C21` rerank backend callback for `POST /v1/rerank`.
    rerank_handler: ?RerankHandler = null,
    /// Require `anthropic-version` header on `/v1/messages*` when set to `true` (default `false`
    /// keeps legacy clients working while still validating non-empty header format when provided).
    require_anthropic_version: bool = false,
    /// Optional model metadata reported on `GET /v1/models` and `GET /v1/models/{id}` (`C28`).
    model_detail: ?ModelDetailMeta = null,
    /// Optional mounted LoRA adapter metadata reported alongside the base model (`C28`).
    lora_adapters: []const LoraAdapterMeta = &.{},
    /// Optional native macOS `Network.framework` TLS 1.2/1.3 listener configuration (`C18`).
    tls: ?ServerTlsConfig = null,
    /// Optional CORS `Access-Control-Allow-Origin` header value (`null` or `""` disables CORS, `F2`/`C29`).
    cors_allow_origin: ?[]const u8 = null,
    /// Configurable Fill-in-the-Middle delimiters for `POST /v1/completions` when `suffix` is non-empty (`C29`).
    fim_tokens: FimTokens = .{},
    /// Per-connection preallocated decoded media buffer capacity carved from `arena_slab` at `Server.init` (`C29`).
    max_media_bytes: usize = DEFAULT_MAX_MEDIA_BYTES,
    /// Default M9.8 `LoopCD` contrastive decoding settings when omitted per request (`C30`).
    loop_cd_defaults: LoopCdRequestParams = .{},
    /// Structured server access & error logging verbosity (default `.off` keeps unit tests quiet;
    /// `aminfer serve` CLI enables `.info` by default).
    log_level: LogLevel = .off,
    /// Optional zero-allocation callback sink overriding `stderr` (primarily for deterministic tests).
    log_sink: ?LogSink = null,
};

/// Parses a dotted-quad IPv4 address string (e.g. `"127.0.0.1"`, `"0.0.0.0"`).
pub fn parseIpv4(text: []const u8) Error![4]u8 {
    var out: [4]u8 = undefined;
    var octet_idx: usize = 0;
    var it = std.mem.splitScalar(u8, text, '.');
    while (it.next()) |part| {
        if (octet_idx >= 4 or part.len == 0) return error.InvalidIpv4;
        const val = std.fmt.parseInt(u8, part, 10) catch return error.InvalidIpv4;
        out[octet_idx] = val;
        octet_idx += 1;
    }
    if (octet_idx != 4) return error.InvalidIpv4;
    return out;
}

pub const ServerStats = struct {
    active_conns: usize,
    active_requests: usize,
    total_requests: u64,
    rejected_503_count: u64,
    cancelled_count: u64,
    wired_mib: u64,
    active_batch_size: u32 = 0,
    max_observed_batch_size: u32 = 0,
    total_batch_steps: u64 = 0,
    total_slot_tokens: u64 = 0,
    mean_batch_size: f64 = 0.0,
    prefix_hit_tokens: u64 = 0,
    prefix_hit_requests: u64 = 0,
    qos_decode_steps: u64 = 0,
    qos_prefill_steps: u64 = 0,
    narrowed_prefill_chunks: u64 = 0,
    message_boundary_checkpoints: u64 = 0,
};

/// Admitted inference job handed from the `kqueue` server thread to the inference
/// worker through the preallocated lock-free `SpscRing(InferenceJob)`.
pub const InferenceJob = struct {
    slot_index: u16,
    generation: u64,
    request_id: u64,
    kind: JobKind = .generate,
    endpoint: Endpoint,
    /// Preformatted Qwen3 ChatML prompt stored in the slot's preallocated buffer.
    /// Valid for the entire duration of `EngineHandler.generateFn` or until the
    /// slot finishes in `runBatchedWorkerLoop`.
    prompt: []const u8,
    /// Exact byte offset in `prompt` immediately before the final ChatML `user`
    /// turn (`<|im_start|>user\n`) on multi-turn requests (`>= 2` messages where
    /// the final turn is `user`, `C15` ADR-0020); `null` otherwise.
    last_user_msg_byte_offset: ?usize = null,
    /// Dedicated 32-byte `RequestRng` (`D11`) owned by this slot for this request.
    rng: *rng_mod.RequestRng,
    seed_used: u64,
    seed_source: EffectiveSeedSource,
    max_tokens: u32,
    temperature: f32,
    stream: bool,
    ignore_eos: bool,
    enable_thinking: bool,
    /// Optional per-request `.ang` domain pack ID (`""` selects active default pack).
    ngram_domain: []const u8 = "",
    /// `W19` parsed `"<base>:<adapter>"` model selector (`adapter == null` when base-only).
    model_base: []const u8 = "",
    lora_adapter: ?[]const u8 = null,
    /// Shared `C18` sampling controls (`top_p`, `top_k`, `min_p`, penalties, sparse `logit_bias`, `logprobs`).
    sampling: sampling_mod.SamplingParams = .{},
    /// Preallocated `C18` `stop` / `stop_sequences` configuration.
    stop_config: *const sampling_mod.StopConfig = &EMPTY_STOP_CONFIG,
    /// Optional compiled `C22` grammar program (`null` = strict zero-overhead bypass).
    grammar_program: ?*const grammar_mod.GrammarProgram = null,
    response_format: ResponseFormatKind = .text,
    tool_choice: ToolChoiceMode = .auto,
    parallel_tool_calls: bool = true,
    has_tools: bool = false,
    reasoning_effort: ?ReasoningEffort = null,
    thinking_budget_tokens: ?u32 = null,
    cache_control_pin: bool = false,
    template_dialect: chat_template.Dialect = .chatml,
    starts_in_think: bool = false,
    stream_include_usage: bool = false,
    /// Optional pre-tokenized completion prompt token IDs (`POST /v1/completions` with `[u32, ...]`, `C29`).
    prompt_token_ids: ?[]const u32 = null,
    /// Role-isolated `(len, allow_special)` spans covering `prompt` (`F13`).
    prompt_spans: ?[]const chat_template.PromptSpan = null,
    /// Preallocated decoded multimodal attachments pointing into `slot.media_buf` (`C29`).
    media_items: [MAX_MEDIA_ITEMS_PER_REQUEST]MediaAttachment = undefined,
    media_count: u8 = 0,
    /// M9.8 `LoopCD` contrastive decoding and optional `Core` loop override (`C30`).
    loop_cd: LoopCdRequestParams = .{},

    pub fn mediaSlice(self: *const InferenceJob) []const MediaAttachment {
        return self.media_items[0..self.media_count];
    }
};

pub const EMPTY_STOP_CONFIG: sampling_mod.StopConfig = .{};

/// Decoupled single-slot inference callback interface implemented by real `Qwen3Model` /
/// `SpecEngine` runners or deterministic mock generators in tests.
pub const EngineHandler = struct {
    ctx: *anyopaque,
    generateFn: *const fn (ctx: *anyopaque, job: *const InferenceJob, stream: *TokenStream) void,
};

pub const InferenceBackend = EngineHandler;

/// Zero-allocation tokenization result carrying both the total prompt token
/// count and optional exact `message_boundary_token` mapped from
/// `InferenceJob.last_user_msg_byte_offset` (`C15`, ADR-0020).
pub const TokenizeResult = struct {
    prompt_len: usize,
    message_boundary_token: ?u32 = null,
};

/// Iteration-level continuous-batching inference handler (`C14` / `C15`) bridging
/// HTTP ChatML requests and per-slot SSE `TokenStream`s with `batch_sched.BatchScheduler`.
pub const BatchEngineHandler = struct {
    ctx: *anyopaque,
    /// Tokenizes `job.prompt` directly into the slot's preallocated `out_tokens` buffer,
    /// returning the number of prompt tokens written (`>= 1`).
    tokenizeFn: *const fn (
        ctx: *anyopaque,
        job: *const InferenceJob,
        out_tokens: []u32,
    ) batch_sched.BackendError!usize,
    /// Optional boundary-aware tokenizer (`C15`, ADR-0020): tokenizes `job.prompt`
    /// into `out_tokens` and maps `job.last_user_msg_byte_offset` to an exact
    /// token index (`message_boundary_token`) with zero heap allocation.
    /// When `null`, `runBatchedWorkerLoop` invokes `tokenizeFn` with `message_boundary_token = null`.
    tokenizeWithBoundaryFn: ?*const fn (
        ctx: *anyopaque,
        job: *const InferenceJob,
        out_tokens: []u32,
    ) batch_sched.BackendError!TokenizeResult = null,
    /// Detokenizes `token_id` into raw UTF-8 bytes in `out_bytes` (`0` heap allocs).
    detokenizeFn: *const fn (
        ctx: *anyopaque,
        token_id: u32,
        out_bytes: []u8,
    ) []const u8,
    /// Continuous-batching backend (`lookupPrefix`, `prefillSlot`, `stepDecodeBatch`, `releaseSlot`).
    backend: batch_sched.BatchBackend,
    /// Optional default EOS/stop token IDs for this model.
    eos_token_ids: [batch_sched.MAX_STOP_TOKENS]u32 = @splat(0),
    eos_token_count: u8 = 0,
};

pub const BatchInferenceBackend = BatchEngineHandler;

// ---------------------------------------------------------------------------
// C23: ARM64 NEON structural JSON & HTTP vector scanners (ADR-0023)
//   - Explicit 16-byte / 64-byte unrolled `@Vector(16, u8)` NEON fast paths
//   - `shrn`-equivalent nibble-mask reduction (compatible with `-Dcpu=apple_m1`)
//   - Clean `< 16 B` scalar tail fallback, zero dynamic heap allocation
// ---------------------------------------------------------------------------

pub const ParsedRequest = struct {
    endpoint: Endpoint,
    model_len: u16,
    prompt_len: usize,
    /// Exact byte offset in `prompt_buf` right before the final `<|im_start|>user\n`
    /// turn on multi-turn chat requests (`>= 2` messages ending with a `user` turn).
    last_user_msg_byte_offset: ?usize = null,
    max_tokens: u32,
    temperature: f32,
    seed: ?u64,
    stream: bool,
    ignore_eos: bool,
    enable_thinking: bool,
    ngram_domain_buf: [MAX_NGRAM_DOMAIN_BYTES]u8 = @splat(0),
    ngram_domain_len: u8 = 0,

    // C18 extended sampling, stop sequences, tool calling, structured outputs & protocol parity:
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    min_p: f32 = 0.0,
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    repetition_penalty: f32 = 1.0,
    logit_bias_entries: [sampling_mod.MAX_LOGIT_BIAS_ENTRIES]sampling_mod.LogitBiasEntry = undefined,
    logit_bias_len: u8 = 0,
    logprobs: bool = false,
    top_logprobs: u8 = 0,
    stop_config: sampling_mod.StopConfig = .{},

    stream_include_usage: bool = false,
    cache_control_pin: bool = false,
    thinking_budget_tokens: ?u32 = null,
    reasoning_effort: ?ReasoningEffort = null,
    preserved_thinking: ?bool = null,
    reasoning_summary: ReasoningSummaryMode = .auto,
    starts_in_think: bool = false,
    template_dialect: chat_template.Dialect = .chatml,
    store_response: bool = true,

    previous_response_id_buf: [MAX_RESPONSE_ID_BYTES]u8 = @splat(0),
    previous_response_id_len: u8 = 0,

    tools: [MAX_TOOLS_PER_REQUEST]ParsedToolSpec = undefined,
    tool_count: u8 = 0,
    tool_choice: ToolChoiceMode = .auto,
    tool_choice_name_buf: [MAX_TOOL_NAME_BYTES]u8 = @splat(0),
    tool_choice_name_len: u8 = 0,
    parallel_tool_calls: bool = true,

    response_format: ResponseFormatKind = .text,
    response_format_strict: bool = false,
    /// Slice referencing the caller's request body for `json_schema` / `gbnf` compilation.
    response_format_schema_json: []const u8 = "",

    /// Optional legacy integer `logprobs` (`0..5`) on `POST /v1/completions` (`C29`).
    legacy_logprobs: ?u8 = null,
    /// Pre-tokenized prompt IDs on `POST /v1/completions` when `prompt` is `[u32, ...]` (`C29`).
    prompt_token_ids_buf: [MAX_COMPLETION_TOKEN_IDS]u32 = undefined,
    prompt_token_ids_len: u16 = 0,
    /// Role-isolated `(len, allow_special)` spans for `prompt_buf[0..prompt_len]` (`F13`).
    prompt_spans_buf: [chat_template.MAX_PROMPT_SPANS]chat_template.PromptSpan = undefined,
    prompt_span_count: u16 = 0,
    /// Decoded multimodal attachments extracted into `media_buf` (`C29`).
    media_items: [MAX_MEDIA_ITEMS_PER_REQUEST]MediaAttachment = undefined,
    media_count: u8 = 0,
    /// M9.8 `LoopCD` contrastive decoding and optional `Core` loop override (`C30`).
    loop_cd: LoopCdRequestParams = .{},

    pub fn promptSpansSlice(self: *const ParsedRequest) []const chat_template.PromptSpan {
        return self.prompt_spans_buf[0..self.prompt_span_count];
    }

    pub fn promptTokenIdsSlice(self: *const ParsedRequest) []const u32 {
        return self.prompt_token_ids_buf[0..self.prompt_token_ids_len];
    }

    pub fn mediaSlice(self: *const ParsedRequest) []const MediaAttachment {
        return self.media_items[0..self.media_count];
    }

    pub fn ngramDomainSlice(self: *const ParsedRequest) []const u8 {
        return self.ngram_domain_buf[0..self.ngram_domain_len];
    }

    pub fn previousResponseIdSlice(self: *const ParsedRequest) []const u8 {
        return self.previous_response_id_buf[0..self.previous_response_id_len];
    }

    pub fn toolChoiceNameSlice(self: *const ParsedRequest) []const u8 {
        return self.tool_choice_name_buf[0..self.tool_choice_name_len];
    }

    pub fn logitBiasSlice(self: *const ParsedRequest) []const sampling_mod.LogitBiasEntry {
        return self.logit_bias_entries[0..self.logit_bias_len];
    }

    pub fn toolsSlice(self: *const ParsedRequest) []const ParsedToolSpec {
        return self.tools[0..self.tool_count];
    }

    pub fn samplingParams(self: *const ParsedRequest) sampling_mod.SamplingParams {
        return .{
            .temperature = self.temperature,
            .top_p = self.top_p,
            .top_k = self.top_k,
            .min_p = self.min_p,
            .presence_penalty = self.presence_penalty,
            .frequency_penalty = self.frequency_penalty,
            .repetition_penalty = self.repetition_penalty,
            .logit_bias = self.logitBiasSlice(),
            .logprobs = self.logprobs,
            .top_logprobs = self.top_logprobs,
        };
    }
};

// Preallocated ConnectionSlot & TokenStream
// ---------------------------------------------------------------------------

pub const SlotState = enum(u8) {
    free = 0,
    reading_request = 1,
    streaming_active = 2,
    draining_response = 3,
    waiting_worker_cancel = 4,
    draining_worker = 5,
};

pub const AuxWorkerError = enum(u8) {
    none = 0,
    unavailable = 1,
    payload_too_large = 2,
    embed_failed = 3,
    embed_invalid_dim = 4,
    rerank_failed = 5,
    tx_overflow = 6,
};

pub const AnthropicBlockState = enum(u8) {
    none = 0,
    thinking = 1,
    text = 2,
    tool_use = 3,
};

pub const StoredToolCall = struct {
    id_buf: [MAX_TOOL_CALL_ID_BYTES]u8 = @splat(0),
    id_len: u8 = 0,
    name_buf: [MAX_TOOL_NAME_BYTES]u8 = @splat(0),
    name_len: u8 = 0,
    args_buf: [1024]u8 = undefined,
    args_len: u16 = 0,

    pub fn idSlice(self: *const StoredToolCall) []const u8 {
        return self.id_buf[0..self.id_len];
    }

    pub fn nameSlice(self: *const StoredToolCall) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn argsSlice(self: *const StoredToolCall) []const u8 {
        return self.args_buf[0..self.args_len];
    }
};

pub const ResponseRecordStatus = enum(u8) {
    in_progress = 0,
    completed = 1,
    cancelled = 2,
    failed = 3,
    incomplete = 4,

    pub fn name(self: ResponseRecordStatus) []const u8 {
        return switch (self) {
            .in_progress => "in_progress",
            .completed => "completed",
            .cancelled => "cancelled",
            .failed => "failed",
            .incomplete => "incomplete",
        };
    }
};

pub const IncompleteReason = enum(u8) {
    none = 0,
    max_output_tokens = 1,
    max_response_bytes = 2,

    pub fn name(self: IncompleteReason) []const u8 {
        return switch (self) {
            .none => "",
            .max_output_tokens => "max_output_tokens",
            .max_response_bytes => "max_response_bytes",
        };
    }
};

pub const InputItemRole = enum(u8) {
    user = 0,
    system = 1,
    developer = 2,
    assistant = 3,
    tool = 4,

    pub fn name(self: InputItemRole) []const u8 {
        return switch (self) {
            .user => "user",
            .system => "system",
            .developer => "developer",
            .assistant => "assistant",
            .tool => "tool",
        };
    }
};

pub const StatefulInputItem = struct {
    origin_request_id: u64 = 0,
    origin_item_idx: u16 = 0,
    offset: u32 = 0,
    len: u32 = 0,
    role: InputItemRole = .user,
};

/// Preallocated fixed-slot stateful `/v1/responses` record (`evict_first` LRU,
/// zero steady-state heap allocation, `C18`).
pub const StatefulResponseSlot = struct {
    occupied: bool = false,
    lru_tick: u64 = 0,
    request_id: u64 = 0,
    created_unix: u64 = 0,
    status: ResponseRecordStatus = .completed,
    incomplete_reason: IncompleteReason = .none,
    reasoning_summary: ReasoningSummaryMode = .auto,
    transcript_corrupt: bool = false,
    seed_used: u64 = 0,
    seed_source: EffectiveSeedSource = .greedy,
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    reasoning_tokens: u32 = 0,
    /// Optional owning `ConnectionSlot.index` while `status == .in_progress` (for `POST /v1/responses/{id}/cancel`).
    active_conn_slot: ?u16 = null,
    active_generation: u64 = 0,
    id_buf: [MAX_RESPONSE_ID_BYTES]u8 = @splat(0),
    id_len: u8 = 0,
    model_buf: [MAX_MODEL_ID_BYTES]u8 = @splat(0),
    model_len: u16 = 0,
    previous_id_buf: [MAX_RESPONSE_ID_BYTES]u8 = @splat(0),
    previous_id_len: u8 = 0,
    /// Slices carved once at `Server.init` from `response_store_slab` (16 KiB aligned).
    chatml_buf: []u8 = &.{},
    chatml_len: usize = 0,
    chatml_spans: [chat_template.MAX_PROMPT_SPANS]chat_template.PromptSpan = undefined,
    chatml_span_count: u16 = 0,
    reasoning_buf: []u8 = &.{},
    reasoning_len: usize = 0,
    content_buf: []u8 = &.{},
    content_len: usize = 0,
    input_items_buf: []u8 = &.{},
    input_items_len: usize = 0,
    input_items: [MAX_STATEFUL_INPUT_ITEMS]StatefulInputItem = undefined,
    input_item_count: u8 = 0,
    tool_calls: [MAX_STORED_TOOL_CALLS]StoredToolCall = undefined,
    tool_call_count: u8 = 0,

    pub fn idSlice(self: *const StatefulResponseSlot) []const u8 {
        return self.id_buf[0..self.id_len];
    }

    pub fn modelSlice(self: *const StatefulResponseSlot) []const u8 {
        return self.model_buf[0..self.model_len];
    }

    pub fn previousIdSlice(self: *const StatefulResponseSlot) []const u8 {
        return self.previous_id_buf[0..self.previous_id_len];
    }

    pub fn chatmlSpansSlice(self: *const StatefulResponseSlot) []const chat_template.PromptSpan {
        return self.chatml_spans[0..self.chatml_span_count];
    }
};

pub const ConnectionSlot = struct {
    index: u16,
    fd: std.c.fd_t,
    state: SlotState,
    read_armed: bool,
    write_armed: bool,
    headers_received: bool,
    is_network_tcp: bool,
    peer_ipv4: ?[4]u8,
    sent_continue: bool,
    rx_eof_seen: bool,
    /// Server-thread-only flag guaranteeing `active_requests` is decremented
    /// at most once per admitted request across all completion/abort races.
    request_counted: bool,
    api_cancelled: bool,
    aux_kind: JobKind,
    embed_req: EmbedRequest,
    rerank_req: RerankRequest,
    aux_response_len: usize,
    aux_err: AuxWorkerError,

    // Preallocated slices carved once from `Server.arena_slab`.
    rx_buf: []u8,
    rx_len: usize,
    prompt_buf: []u8,
    prompt_len: usize,
    tx_buf: []u8,
    tx_read_pos: usize,
    tx_write_pos: usize,
    nonstream_reasoning_buf: []u8,
    nonstream_reasoning_len: usize,
    nonstream_content_buf: []u8,
    nonstream_content_len: usize,
    media_buf: []u8,
    prompt_token_ids_buf: [MAX_COMPLETION_TOKEN_IDS]u32,
    prompt_token_ids_len: u16,
    prompt_spans_buf: [chat_template.MAX_PROMPT_SPANS]chat_template.PromptSpan,
    prompt_span_count: u16,
    legacy_logprobs: ?u8,

    // Lock-free worker->server token ring backed by `Server.token_ring_storage`.
    token_ring: ring.SpscRing(TokenEvent),

    // Cross-thread cancellation & lifecycle handoff flags.
    cancelled: std.atomic.Value(bool) align(ring.CACHE_LINE_BYTES),
    worker_active: std.atomic.Value(bool) align(ring.CACHE_LINE_BYTES),

    // Per-request state & embedded D11 RequestRng (32B Xoshiro256).
    generation: u64,
    request_id: u64,
    endpoint: Endpoint,
    stream: bool,
    model_buf: [MAX_MODEL_ID_BYTES]u8,
    model_len: u16,
    ngram_domain_buf: [MAX_NGRAM_DOMAIN_BYTES]u8,
    ngram_domain_len: u8,
    rng: rng_mod.RequestRng,
    seed_used: u64,
    seed_source: EffectiveSeedSource,

    // C18 extended per-request sampling, stop holdback, grammar, tool calling & stateful response tracking:
    logit_bias_entries: [sampling_mod.MAX_LOGIT_BIAS_ENTRIES]sampling_mod.LogitBiasEntry,
    logit_bias_len: u8,
    stop_config: sampling_mod.StopConfig,
    stop_holdback: sampling_mod.StopHoldback,
    has_grammar: bool,
    grammar_slot_index: u16,
    stream_include_usage: bool,
    store_response: bool,
    previous_response_id_buf: [MAX_RESPONSE_ID_BYTES]u8,
    previous_response_id_len: u8,
    stateful_resp_slot_idx: ?u16,

    // Timing, accounting, and streaming protocol state.
    keep_alive: bool,
    has_completed_request: bool,
    rx_consumed_len: usize,
    read_start_ns: u64,
    last_activity_ns: u64,
    log_method: framing.HttpMethod,
    log_path_buf: [MAX_LOG_PATH_BYTES]u8,
    log_path_len: u8,
    log_start_ns: u64,
    log_emitted: bool,
    admit_ns: u64,
    prefill_done_ns: u64,
    first_generated_token_ns: u64,
    first_emitted_ns: u64,
    first_token_ns: u64,
    created_unix: u64,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    reasoning_tokens: u32,
    nonstream_reasoning_truncated: bool,
    nonstream_content_truncated: bool,
    tool_calls_truncated: bool,
    thinking_budget_tokens: ?u32,
    thinking_budget_exhausted: bool,
    reasoning_summary: ReasoningSummaryMode,
    template_dialect: chat_template.Dialect,
    thinking_hmac: HmacSha256,
    anthropic_block_had_delta: bool,
    sent_first_chunk: bool,
    sse_headers_sent: bool,
    preamble_sent: bool,
    responses_seq_num: u32,
    responses_output_index: u32,
    responses_reasoning_opened: bool,
    responses_reasoning_closed: bool,
    responses_reasoning_output_idx: u32,
    responses_text_opened: bool,
    responses_text_closed: bool,
    responses_text_output_idx: u32,
    responses_active_call_output_idx: u32,
    anthropic_block: AnthropicBlockState,
    anthropic_block_idx: u32,
    think_splitter: framing.ThinkSplitter,
    tool_parser: framing.ToolCallParser,
    stored_tool_calls: [MAX_STORED_TOOL_CALLS]StoredToolCall,
    stored_tool_call_count: u8,

    pub fn modelSlice(self: *const ConnectionSlot) []const u8 {
        return self.model_buf[0..self.model_len];
    }

    pub fn ngramDomainSlice(self: *const ConnectionSlot) []const u8 {
        return self.ngram_domain_buf[0..self.ngram_domain_len];
    }

    pub fn previousResponseIdSlice(self: *const ConnectionSlot) []const u8 {
        return self.previous_response_id_buf[0..self.previous_response_id_len];
    }

    pub fn logPathSlice(self: *const ConnectionSlot) []const u8 {
        return self.log_path_buf[0..self.log_path_len];
    }

    pub fn recordRequestForLog(self: *ConnectionSlot, method: framing.HttpMethod, path: []const u8, start_ns: u64) void {
        self.log_method = method;
        const n: usize = @min(path.len, self.log_path_buf.len);
        if (n > 0) @memcpy(self.log_path_buf[0..n], path[0..n]);
        self.log_path_len = @intCast(n);
        if (self.log_start_ns == 0) self.log_start_ns = start_ns;
    }

    pub fn pendingTxLen(self: *const ConnectionSlot) usize {
        return self.tx_write_pos - self.tx_read_pos;
    }

    pub fn txHeadroom(self: *const ConnectionSlot) usize {
        return self.tx_buf.len - (self.tx_write_pos - self.tx_read_pos);
    }

    pub fn compactTx(self: *ConnectionSlot) void {
        const pending = self.tx_write_pos - self.tx_read_pos;
        if (pending == 0) {
            self.tx_read_pos = 0;
            self.tx_write_pos = 0;
        } else if (self.tx_read_pos > 0) {
            std.mem.copyForwards(u8, self.tx_buf[0..pending], self.tx_buf[self.tx_read_pos..self.tx_write_pos]);
            self.tx_read_pos = 0;
            self.tx_write_pos = pending;
        }
    }

    pub fn appendTx(self: *ConnectionSlot, data: []const u8) error{BufferTooSmall}!void {
        if (data.len == 0) return;
        if (self.tx_buf.len - self.tx_write_pos < data.len) {
            self.compactTx();
        }
        if (self.tx_buf.len - self.tx_write_pos < data.len) {
            return error.BufferTooSmall;
        }
        @memcpy(self.tx_buf[self.tx_write_pos .. self.tx_write_pos + data.len], data);
        self.tx_write_pos += data.len;
    }

    pub fn resetForConnection(self: *ConnectionSlot, fd: std.c.fd_t, is_network_tcp: bool, peer_ipv4: ?[4]u8) void {
        self.fd = fd;
        self.state = .reading_request;
        self.read_armed = false;
        self.write_armed = false;
        self.headers_received = false;
        self.is_network_tcp = is_network_tcp;
        self.peer_ipv4 = peer_ipv4;
        self.sent_continue = false;
        self.rx_eof_seen = false;
        self.request_counted = false;
        self.keep_alive = false;
        self.has_completed_request = false;
        self.rx_len = 0;
        self.rx_consumed_len = 0;
        const now = framing.monotonicNowNs();
        self.read_start_ns = now;
        self.last_activity_ns = now;
        self.resetPerRequestState();
        // Drain any stale token events from a previous generation.
        while (self.token_ring.tryPop() != null) {}
    }

    pub fn resetForNextKeepAliveRequest(self: *ConnectionSlot, rem_rx_len: usize, now_ns: u64) void {
        self.state = .reading_request;
        self.write_armed = false;
        self.headers_received = false;
        self.sent_continue = false;
        self.request_counted = false;
        self.has_completed_request = true;
        self.rx_len = rem_rx_len;
        self.rx_consumed_len = 0;
        self.read_start_ns = if (rem_rx_len > 0) now_ns else 0;
        self.last_activity_ns = now_ns;
        self.resetPerRequestState();
        while (self.token_ring.tryPop() != null) {}
    }

    pub fn resetPerRequestState(self: *ConnectionSlot) void {
        self.api_cancelled = false;
        self.aux_kind = .generate;
        self.aux_response_len = 0;
        self.aux_err = .none;
        self.endpoint = .chat_completions;
        self.prompt_len = 0;
        self.prompt_token_ids_len = 0;
        self.prompt_span_count = 0;
        self.legacy_logprobs = null;
        self.tx_read_pos = 0;
        self.tx_write_pos = 0;
        self.nonstream_reasoning_len = 0;
        self.nonstream_content_len = 0;
        self.nonstream_reasoning_truncated = false;
        self.nonstream_content_truncated = false;
        self.tool_calls_truncated = false;
        self.thinking_budget_tokens = null;
        self.thinking_budget_exhausted = false;
        self.reasoning_summary = .auto;
        self.template_dialect = .chatml;
        self.anthropic_block_had_delta = false;
        self.ngram_domain_len = 0;
        self.logit_bias_len = 0;
        self.stop_config.reset();
        self.stop_holdback.reset();
        self.has_grammar = false;
        self.stream_include_usage = false;
        self.store_response = true;
        self.previous_response_id_len = 0;
        self.stateful_resp_slot_idx = null;
        self.cancelled.store(false, .release);
        self.log_method = .other;
        self.log_path_len = 0;
        self.log_start_ns = 0;
        self.log_emitted = false;
        self.admit_ns = 0;
        self.prefill_done_ns = 0;
        self.first_generated_token_ns = 0;
        self.first_emitted_ns = 0;
        self.first_token_ns = 0;
        self.created_unix = 0;
        self.prompt_tokens = 0;
        self.cached_tokens = 0;
        self.completion_tokens = 0;
        self.reasoning_tokens = 0;
        self.sent_first_chunk = false;
        self.sse_headers_sent = false;
        self.preamble_sent = false;
        self.responses_seq_num = 0;
        self.responses_output_index = 0;
        self.responses_reasoning_opened = false;
        self.responses_reasoning_closed = false;
        self.responses_reasoning_output_idx = 0;
        self.responses_text_opened = false;
        self.responses_text_closed = false;
        self.responses_text_output_idx = 0;
        self.responses_active_call_output_idx = 0;
        self.anthropic_block = .none;
        self.anthropic_block_idx = 0;
        self.think_splitter.reset(false);
        self.tool_parser.reset(0);
        self.stored_tool_call_count = 0;
    }
};

/// Handle passed to `EngineHandler.generateFn` for pushing detokenized bytes
/// onto the slot's preallocated lock-free SPSC token ring and waking `kqueue`
/// via `EVFILT_USER`.
pub const TokenStream = struct {
    server: *kqueue_server.Server,
    slot: *ConnectionSlot,
    generation: u64,
    utf8: framing.Utf8StreamAssembler = .{},
    prompt_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    finished: bool = false,
    defer_terminal: bool = false,
    deferred_terminal: ?TokenEvent = null,
    thinking_budget_tokens: ?u32 = null,
    worker_think_splitter: framing.ThinkSplitter = .{},
    worker_splitter_initialized: bool = false,
    reasoning_tokens_seen: u32 = 0,
    thinking_budget_reached: std.atomic.Value(bool) = .init(false),

    pub fn setThinkingBudget(
        self: *TokenStream,
        budget: ?u32,
        dialect: chat_template.Dialect,
        starts_in_think: bool,
    ) void {
        self.thinking_budget_tokens = budget;
        self.worker_think_splitter.resetForDialect(dialect, starts_in_think);
        self.worker_splitter_initialized = true;
        self.reasoning_tokens_seen = 0;
        self.thinking_budget_reached.store(false, .release);
    }

    pub fn thinkingBudgetExceeded(self: *const TokenStream) bool {
        return self.thinking_budget_reached.load(.acquire);
    }

    pub fn thinkingBudgetRemaining(self: *const TokenStream) ?u32 {
        const budget = self.thinking_budget_tokens orelse self.slot.thinking_budget_tokens orelse return null;
        return budget -| self.reasoning_tokens_seen;
    }

    /// Non-blocking cancellation check (`true` if the client disconnected or
    /// server shutdown was requested).
    pub fn isCancelled(self: *const TokenStream) bool {
        return self.slot.cancelled.load(.acquire) or self.server.stop_requested.load(.acquire);
    }

    /// Reports the exact prompt token count right after prefill completes.
    pub fn setPromptTokens(self: *TokenStream, count: u32) bool {
        return self.setPromptTokensWithCached(count, 0);
    }

    /// Reports both prompt token count and `PrefixCache` cached token count (`C18`).
    pub fn setPromptTokensWithCached(self: *TokenStream, count: u32, cached_tokens: u32) bool {
        self.prompt_tokens = count;
        if (self.isCancelled()) return false;
        const ev = TokenEvent{
            .generation = self.generation,
            .kind = .prefill_done,
            .token_count = count,
            .cached_tokens = cached_tokens,
            .timestamp_ns = framing.monotonicNowNs(),
            .text_len = 0,
        };
        return self.pushEvent(ev);
    }

    /// Pushes raw detokenized bytes (e.g. from `Tokenizer.tokenBytes`) representing
    /// `token_delta` newly generated tokens. Safely buffers split multi-byte UTF-8
    /// sequences across token boundaries. Returns `false` if cancelled.
    pub fn emitBytes(self: *TokenStream, bytes: []const u8, token_delta: u32) bool {
        if (self.isCancelled()) return false;
        self.completion_tokens +|= token_delta;
        const now_ns = framing.monotonicNowNs();
        if (!self.worker_splitter_initialized) {
            self.worker_think_splitter.resetForDialect(self.slot.template_dialect, self.slot.think_splitter.in_think);
            self.worker_splitter_initialized = true;
            if (self.thinking_budget_tokens == null) {
                self.thinking_budget_tokens = self.slot.thinking_budget_tokens;
            }
        }

        const EmitCtx = struct {
            stream: *TokenStream,
            pending_tokens: u32,
            ts_ns: u64,
            emitted_any: bool = false,
            had_reasoning: bool = false,

            fn onSplitSpan(ctx: *@This(), ch: framing.StreamChannel, span: []const u8) error{}!void {
                if (ch == .reasoning and span.len > 0) {
                    ctx.had_reasoning = true;
                }
            }

            fn onUtf8(ctx: *@This(), valid_utf8: []const u8) bool {
                ctx.stream.worker_think_splitter.feed(valid_utf8, ctx, onSplitSpan) catch unreachable;
                var off: usize = 0;
                while (off < valid_utf8.len) {
                    const take = utf8ChunkLen(valid_utf8[off..], MAX_CHUNK_TEXT_BYTES);
                    const tok_cnt = ctx.pending_tokens;
                    ctx.pending_tokens = 0;
                    var ev = TokenEvent{
                        .generation = ctx.stream.generation,
                        .kind = .token_text,
                        .token_count = tok_cnt,
                        .timestamp_ns = ctx.ts_ns,
                        .text_len = @intCast(take),
                    };
                    @memcpy(ev.text[0..take], valid_utf8[off .. off + take]);
                    if (!ctx.stream.pushEvent(ev)) return false;
                    ctx.emitted_any = true;
                    off += take;
                }
                return true;
            }
        };

        var ctx = EmitCtx{
            .stream = self,
            .pending_tokens = token_delta,
            .ts_ns = now_ns,
        };
        if (!self.utf8.push(bytes, &ctx, EmitCtx.onUtf8)) return false;

        if (ctx.had_reasoning and token_delta > 0) {
            self.reasoning_tokens_seen +|= token_delta;
        }
        if (!self.worker_think_splitter.in_think) {
            self.thinking_budget_reached.store(false, .release);
        } else if (self.thinking_budget_tokens orelse self.slot.thinking_budget_tokens) |budget| {
            if (self.reasoning_tokens_seen >= budget) {
                self.thinking_budget_reached.store(true, .release);
            }
        }

        // If `bytes` only buffered incomplete UTF-8 carry bytes (or was empty) while
        // advancing `token_delta`, still record the token count accurately.
        if (!ctx.emitted_any and ctx.pending_tokens > 0) {
            const ev = TokenEvent{
                .generation = self.generation,
                .kind = .token_text,
                .token_count = ctx.pending_tokens,
                .timestamp_ns = now_ns,
                .text_len = 0,
            };
            if (!self.pushEvent(ev)) return false;
        }
        return true;
    }

    /// Convenience wrapper for emitting a single token's raw bytes.
    pub fn emitTokenBytes(self: *TokenStream, bytes: []const u8) bool {
        return self.emitBytes(bytes, 1);
    }

    /// Emits a zero-token-count synthetic dialect control delimiter (e.g. closing
    /// `</think>` injected into the model's KV state after `thinking_budget_tokens`
    /// cutoff) so the network-side `framing.ThinkSplitter` transitions cleanly to `.content`
    /// without inflating `completion_tokens` or skewing `TTFT`/`TPOT`.
    pub fn emitControlBytes(self: *TokenStream, bytes: []const u8) bool {
        return self.emitBytes(bytes, 0);
    }

    /// Convenience wrapper for emitting already-valid UTF-8 text.
    pub fn emitText(self: *TokenStream, text: []const u8, token_delta: u32) bool {
        return self.emitBytes(text, token_delta);
    }

    /// Flushes any trailing incomplete UTF-8 sequence and emits the terminal
    /// `.finished` event.
    pub fn finish(self: *TokenStream, reason: FinishReason, prompt_tokens: u32) void {
        if (self.finished) return;
        self.finished = true;
        if (prompt_tokens > 0) self.prompt_tokens = prompt_tokens;
        if (self.isCancelled()) return;

        const FlushCtx = struct {
            stream: *TokenStream,
            fn onUtf8(ctx: *@This(), valid_utf8: []const u8) bool {
                var ev = TokenEvent{
                    .generation = ctx.stream.generation,
                    .kind = .token_text,
                    .token_count = 0,
                    .text_len = @intCast(@min(valid_utf8.len, MAX_CHUNK_TEXT_BYTES)),
                };
                @memcpy(ev.text[0..ev.text_len], valid_utf8[0..ev.text_len]);
                return ctx.stream.pushEvent(ev);
            }
        };
        var fctx = FlushCtx{ .stream = self };
        _ = self.utf8.flush(&fctx, FlushCtx.onUtf8);

        const ev = TokenEvent{
            .generation = self.generation,
            .kind = .finished,
            .finish_reason = reason,
            .token_count = self.prompt_tokens,
            .text_len = 0,
        };
        if (self.defer_terminal) {
            self.deferred_terminal = ev;
        } else {
            _ = self.pushEvent(ev);
        }
    }

    /// Signals a classified unrecoverable inference error for this request.
    pub fn failWithKind(self: *TokenStream, kind: FailureKind, message: []const u8) void {
        if (self.finished) return;
        self.finished = true;
        if (self.isCancelled()) return;
        const n: usize = @min(message.len, MAX_CHUNK_TEXT_BYTES);
        var ev = TokenEvent{
            .generation = self.generation,
            .kind = .failed,
            .finish_reason = .err,
            .failure_kind = kind,
            .token_count = self.prompt_tokens,
            .text_len = @intCast(n),
        };
        if (n > 0) @memcpy(ev.text[0..n], message[0..n]);
        if (self.defer_terminal) {
            self.deferred_terminal = ev;
        } else {
            _ = self.pushEvent(ev);
        }
    }

    /// Signals an unrecoverable inference error for this request.
    pub fn fail(self: *TokenStream, message: []const u8) void {
        self.failWithKind(.server_error, message);
    }

    pub fn pushEvent(self: *TokenStream, ev: TokenEvent) bool {
        while (true) {
            if (self.isCancelled()) return false;
            if (self.slot.token_ring.tryPush(ev)) {
                kqueue_server.internal.wakeNetworkLoop(self.server);
                return true;
            }
            // Ring momentarily full under slow client TCP backpressure: wake kqueue
            // to drain and yield briefly until space opens or client cancels.
            kqueue_server.internal.wakeNetworkLoop(self.server);
            framing.sleepNs(50_000); // 50 us
        }
    }
};

pub fn utf8ChunkLen(slice: []const u8, max_len: usize) usize {
    if (slice.len <= max_len) return slice.len;
    var cut = max_len;
    // Do not split in the middle of a multi-byte UTF-8 continuation sequence.
    while (cut > 0 and (slice[cut] & 0xC0) == 0x80) {
        cut -= 1;
    }
    return if (cut == 0) max_len else cut;
}

pub const StoredLoraAdapter = struct {
    name_buf: [lora_mod.MAX_ADAPTER_NAME_LEN]u8 = @splat(0),
    name_len: u8 = 0,
    display_name_buf: [MAX_DISPLAY_NAME_BYTES]u8 = @splat(0),
    display_name_len: u8 = 0,
    rank: u32 = 0,
    lora_alpha: f32 = 0.0,
    scale: f32 = 0.0,
    wired_bytes: u64 = 0,

    pub fn nameSlice(self: *const StoredLoraAdapter) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn displayNameSlice(self: *const StoredLoraAdapter) []const u8 {
        return self.display_name_buf[0..self.display_name_len];
    }
};

pub const StoredFimTokens = struct {
    prefix_buf: [MAX_FIM_TOKEN_BYTES]u8 = @splat(0),
    prefix_len: u8 = 0,
    suffix_buf: [MAX_FIM_TOKEN_BYTES]u8 = @splat(0),
    suffix_len: u8 = 0,
    middle_buf: [MAX_FIM_TOKEN_BYTES]u8 = @splat(0),
    middle_len: u8 = 0,

    pub fn asFimTokens(self: *const StoredFimTokens) FimTokens {
        return .{
            .prefix = self.prefix_buf[0..self.prefix_len],
            .suffix = self.suffix_buf[0..self.suffix_len],
            .middle = self.middle_buf[0..self.middle_len],
        };
    }
};
