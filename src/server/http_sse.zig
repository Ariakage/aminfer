//! Bare-metal zero-allocation macOS `kqueue` HTTP/1.1 + SSE inference server
//! (capabilities C7 & C8, `docs/architecture/runtime-pipeline.md`).
//!
//! Architecture:
//! - Pure Zig `std` + Darwin `std.c.kqueue` / `kevent64` (`EVFILT_READ`,
//!   `EVFILT_WRITE`, `EVFILT_USER` cross-thread lock-free wakeup, `O_NONBLOCK`,
//!   `SO_REUSEADDR`, `TCP_NODELAY`, and Darwin `SO_NOSIGPIPE`).
//! - All connection slots, HTTP receive buffers, formatted ChatML prompt buffers,
//!   outbound TX buffers, non-streaming response accumulators, per-slot `SpscRing`
//!   token rings, server-to-worker `SpscRing` job queue, and embedded 32-byte
//!   `RequestRng` (`D11` Xoshiro256) states are preallocated once in `Server.init`.
//! - Steady-state request parsing, `D11` hardware TRNG seeding (`getentropy`),
//!   UTF-8 streaming assembly, `<think>...</think>` splitting, JSON escaping, and
//!   SSE / JSON response emission perform zero dynamic heap allocations and zero
//!   swallowed errors.
//! - Stateless API contract:
//!   - `GET /health` (includes `active_batch_size`, `mean_batch_size`, `prefix_hit_tokens`)
//!   - `GET /v1/models`
//!   - `GET /v1/ngram-packs` (loaded `.ang` NVMe domain packs & hit stats)
//!   - `POST /v1/ngram-packs/select` (atomic runtime default domain switch)
//!   - `POST /v1/chat/completions` (OpenAI streaming SSE & JSON, `reasoning_content`, `seed_used`, optional `ngram_domain`)
//!   - `POST /v1/responses` (stateless OpenAI Responses adapter)
//!   - `POST /v1/messages` (stateless Anthropic Messages adapter)

const types = @import("http/types.zig");
const framing = @import("http/framing_json.zig");
const request_parser = @import("http/request_parser.zig");
const codecs_sse = @import("http/codecs_sse.zig");
const kqueue_server = @import("http/kqueue_server.zig");
const access_log = @import("http/access_log.zig");
const tests_core = @import("http/tests_core.zig");
const tests_routes = @import("http/tests_routes.zig");

pub const APPLE_PAGE_SIZE = types.APPLE_PAGE_SIZE;
pub const MAX_NGRAM_DOMAIN_BYTES = types.MAX_NGRAM_DOMAIN_BYTES;
pub const DEFAULT_MAX_CONNS = types.DEFAULT_MAX_CONNS;
pub const DEFAULT_MAX_ACTIVE_REQUESTS = types.DEFAULT_MAX_ACTIVE_REQUESTS;
pub const DEFAULT_MAX_REQUEST_BYTES = types.DEFAULT_MAX_REQUEST_BYTES;
pub const DEFAULT_MAX_PROMPT_BYTES = types.DEFAULT_MAX_PROMPT_BYTES;
pub const ServePayloadBudgets = types.ServePayloadBudgets;
pub const computeServePayloadBudgets = types.computeServePayloadBudgets;
pub const DEFAULT_TX_BUF_BYTES = types.DEFAULT_TX_BUF_BYTES;
pub const DEFAULT_NONSTREAM_REASONING_BYTES = types.DEFAULT_NONSTREAM_REASONING_BYTES;
pub const DEFAULT_NONSTREAM_CONTENT_BYTES = types.DEFAULT_NONSTREAM_CONTENT_BYTES;
pub const DEFAULT_MAX_RESPONSE_BYTES = types.DEFAULT_MAX_RESPONSE_BYTES;
pub const DEFAULT_TOKEN_RING_CAP = types.DEFAULT_TOKEN_RING_CAP;
pub const DEFAULT_JOB_RING_CAP = types.DEFAULT_JOB_RING_CAP;
pub const DEFAULT_MAX_TOKENS = types.DEFAULT_MAX_TOKENS;
pub const MAX_CHUNK_TEXT_BYTES = types.MAX_CHUNK_TEXT_BYTES;
pub const MAX_MODEL_ID_BYTES = types.MAX_MODEL_ID_BYTES;
pub const MAX_JSON_DEPTH = types.MAX_JSON_DEPTH;
pub const MAX_API_KEY_BYTES = types.MAX_API_KEY_BYTES;
pub const MAX_UNIX_SOCKET_PATH_BYTES = types.MAX_UNIX_SOCKET_PATH_BYTES;
pub const MAX_ANTHROPIC_VERSION_BYTES = types.MAX_ANTHROPIC_VERSION_BYTES;
pub const MAX_RESPONSE_ID_BYTES = types.MAX_RESPONSE_ID_BYTES;
pub const MAX_TOOL_NAME_BYTES = types.MAX_TOOL_NAME_BYTES;
pub const MAX_TOOL_CALL_ID_BYTES = types.MAX_TOOL_CALL_ID_BYTES;
pub const MAX_TOOLS_PER_REQUEST = types.MAX_TOOLS_PER_REQUEST;
pub const MAX_STORED_TOOL_CALLS = types.MAX_STORED_TOOL_CALLS;
pub const DEFAULT_STATEFUL_RESPONSE_SLOTS = types.DEFAULT_STATEFUL_RESPONSE_SLOTS;
pub const DEFAULT_STATEFUL_RESPONSE_PROMPT_BYTES = types.DEFAULT_STATEFUL_RESPONSE_PROMPT_BYTES;
pub const DEFAULT_STATEFUL_RESPONSE_CONTENT_BYTES = types.DEFAULT_STATEFUL_RESPONSE_CONTENT_BYTES;
pub const DEFAULT_STATEFUL_RESPONSE_REASONING_BYTES = types.DEFAULT_STATEFUL_RESPONSE_REASONING_BYTES;
pub const DEFAULT_STATEFUL_RESPONSE_INPUT_ITEMS_BYTES = types.DEFAULT_STATEFUL_RESPONSE_INPUT_ITEMS_BYTES;
pub const MAX_STATEFUL_INPUT_ITEMS = types.MAX_STATEFUL_INPUT_ITEMS;
pub const MAX_DISPLAY_NAME_BYTES = types.MAX_DISPLAY_NAME_BYTES;
pub const MAX_CORS_ORIGIN_BYTES = types.MAX_CORS_ORIGIN_BYTES;
pub const MAX_FIM_TOKEN_BYTES = types.MAX_FIM_TOKEN_BYTES;
pub const MAX_COMPLETION_TOKEN_IDS = types.MAX_COMPLETION_TOKEN_IDS;
pub const MAX_MEDIA_ITEMS_PER_REQUEST = types.MAX_MEDIA_ITEMS_PER_REQUEST;
pub const DEFAULT_MAX_MEDIA_BYTES = types.DEFAULT_MAX_MEDIA_BYTES;
pub const MAX_EMBEDDING_INPUTS = types.MAX_EMBEDDING_INPUTS;
pub const MAX_RERANK_DOCS = types.MAX_RERANK_DOCS;
pub const MAX_EMBEDDING_DIM = types.MAX_EMBEDDING_DIM;
pub const Error = types.Error;
pub const ParseError = types.ParseError;
pub const Endpoint = types.Endpoint;
pub const JobKind = types.JobKind;
pub const EffectiveSeedSource = types.EffectiveSeedSource;
pub const FinishReason = types.FinishReason;
pub const ModelTag = types.ModelTag;
pub const parseModelTag = types.parseModelTag;
pub const constantTimeEql = framing.constantTimeEql;
pub const ToolChoiceMode = types.ToolChoiceMode;
pub const ReasoningEffort = types.ReasoningEffort;
pub const ReasoningSummaryMode = types.ReasoningSummaryMode;
pub const extractConciseReasoningSummary = framing.extractConciseReasoningSummary;
pub const initThinkingHmac = framing.initThinkingHmac;
pub const computeThinkingSignature = framing.computeThinkingSignature;
pub const verifyThinkingSignature = framing.verifyThinkingSignature;
pub const ResponseFormatKind = types.ResponseFormatKind;
pub const ParsedToolSpec = types.ParsedToolSpec;
pub const EmbedEncodingFormat = types.EmbedEncodingFormat;
pub const EmbedRequest = types.EmbedRequest;
pub const EmbedResult = types.EmbedResult;
pub const EmbeddingHandler = types.EmbeddingHandler;
pub const RerankRequest = types.RerankRequest;
pub const RerankItem = types.RerankItem;
pub const RerankResult = types.RerankResult;
pub const RerankHandler = types.RerankHandler;
pub const HealthTelemetry = types.HealthTelemetry;
pub const TokenEventKind = types.TokenEventKind;
pub const FailureKind = types.FailureKind;
pub const TokenEvent = types.TokenEvent;
pub const ModelCapabilities = types.ModelCapabilities;
pub const ModelDetailMeta = types.ModelDetailMeta;
pub const LoraAdapterMeta = types.LoraAdapterMeta;
pub const MediaKind = types.MediaKind;
pub const MediaAttachment = types.MediaAttachment;
pub const FimTokens = types.FimTokens;
pub const formatRfc3339Utc = framing.formatRfc3339Utc;
pub const percentDecodeUrlPath = framing.percentDecodeUrlPath;
pub const ServerTlsConfig = types.ServerTlsConfig;
pub const LoopCdRequestParams = types.LoopCdRequestParams;
pub const LogLevel = access_log.LogLevel;
pub const LogSink = access_log.LogSink;
pub const MAX_LOG_PATH_BYTES = access_log.MAX_LOG_PATH_BYTES;
pub const logLifecycle = access_log.logLifecycle;
pub const ServerConfig = types.ServerConfig;
pub const parseIpv4 = types.parseIpv4;
pub const ServerStats = types.ServerStats;
pub const InferenceJob = types.InferenceJob;
pub const EngineHandler = types.EngineHandler;
pub const InferenceBackend = types.InferenceBackend;
pub const TokenizeResult = types.TokenizeResult;
pub const BatchEngineHandler = types.BatchEngineHandler;
pub const BatchInferenceBackend = types.BatchInferenceBackend;
pub const neonFindJsonStringSpecial = framing.neonFindJsonStringSpecial;
pub const neonFindQuoteOrBackslash = framing.neonFindQuoteOrBackslash;
pub const neonFindByte = framing.neonFindByte;
pub const neonSkipJsonWhitespace = framing.neonSkipJsonWhitespace;
pub const neonFindCrlf = framing.neonFindCrlf;
pub const neonFindCrlfCrlf = framing.neonFindCrlfCrlf;
pub const FixedWriter = framing.FixedWriter;
pub const Utf8StreamAssembler = framing.Utf8StreamAssembler;
pub const StreamChannel = framing.StreamChannel;
pub const ThinkSplitter = framing.ThinkSplitter;
pub const ToolCallStreamEvent = framing.ToolCallStreamEvent;
pub const ToolCallParser = framing.ToolCallParser;
pub const ParsedRequest = types.ParsedRequest;
pub const fuzzJsonReader = framing.fuzzJsonReader;
pub const parseInferenceRequest = request_parser.parseInferenceRequest;
pub const parseInferenceRequestWithPriorPrompt = request_parser.parseInferenceRequestWithPriorPrompt;
pub const parseInferenceRequestWithTemplate = request_parser.parseInferenceRequestWithTemplate;
pub const parseInferenceRequestFull = request_parser.parseInferenceRequestFull;
pub const parseInferenceRequestFullWithPriorSpans = request_parser.parseInferenceRequestFullWithPriorSpans;
pub const parseInferenceRequestFullWithDefaults = request_parser.parseInferenceRequestFullWithDefaults;
pub const parseEmbeddingsRequest = request_parser.parseEmbeddingsRequest;
pub const parseRerankRequest = request_parser.parseRerankRequest;
pub const formatEmbeddingsResponse = codecs_sse.formatEmbeddingsResponse;
pub const formatRerankResponse = codecs_sse.formatRerankResponse;
pub const parseSelectNgramDomainRequest = request_parser.parseSelectNgramDomainRequest;
pub const fuzzParseHttpHeaders = framing.fuzzParseHttpHeaders;
pub const fuzzDecodeChunkedInPlace = framing.fuzzDecodeChunkedInPlace;
pub const TokenStream = types.TokenStream;
pub const Server = kqueue_server.Server;
pub const StatefulResponseSlot = types.StatefulResponseSlot;

test {
    comptime {
        _ = types;
        _ = framing;
        _ = request_parser;
        _ = codecs_sse;
        _ = kqueue_server;
        _ = access_log;
        _ = tests_core;
        _ = tests_routes;
        if (FailureKind != types.FailureKind) @compileError("FailureKind re-export mismatch");
    }
}
