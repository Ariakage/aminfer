//! Zero-allocation `kqueue` HTTP/1.1 + SSE Server, TCP/TLS/AF_UNIX admission,
//! single-slot & continuous-batching worker loops, and `/v1/embeddings` + `/v1/rerank` dispatch.

const std = @import("std");
const ring = @import("../../runtime/ring.zig");
const rng_mod = @import("../../runtime/rng.zig");
const batch_sched = @import("../../runtime/batch_scheduler.zig");
const ngram_nvme = @import("../../spec/ngram_nvme.zig");
const grammar_mod = @import("../../spec/grammar.zig");
const tokenizer_mod = @import("../../model/tokenizer.zig");
const qos = @import("../../platform/qos.zig");
const lora_mod = @import("../../model/lora.zig");
const tls_mod = @import("../../bridge/tls.zig");
const HmacSha256 = std.crypto.auth.hmac.sha2.HmacSha256;
const Sha256 = std.crypto.hash.sha2.Sha256;
const types = @import("types.zig");
const framing = @import("framing_json.zig");
const codecs_sse = @import("codecs_sse.zig");
const access_log = @import("access_log.zig");

const APPLE_PAGE_SIZE = types.APPLE_PAGE_SIZE;
const BatchEngineHandler = types.BatchEngineHandler;
const ConnectionSlot = types.ConnectionSlot;
const DEFAULT_STATEFUL_RESPONSE_CONTENT_BYTES = types.DEFAULT_STATEFUL_RESPONSE_CONTENT_BYTES;
const DEFAULT_STATEFUL_RESPONSE_INPUT_ITEMS_BYTES = types.DEFAULT_STATEFUL_RESPONSE_INPUT_ITEMS_BYTES;
const DEFAULT_STATEFUL_RESPONSE_PROMPT_BYTES = types.DEFAULT_STATEFUL_RESPONSE_PROMPT_BYTES;
const DEFAULT_STATEFUL_RESPONSE_REASONING_BYTES = types.DEFAULT_STATEFUL_RESPONSE_REASONING_BYTES;
const DEFAULT_STATEFUL_RESPONSE_SLOTS = types.DEFAULT_STATEFUL_RESPONSE_SLOTS;
const EmbeddingHandler = types.EmbeddingHandler;
const Endpoint = types.Endpoint;
const EngineHandler = types.EngineHandler;
const Error = types.Error;
const FinishReason = types.FinishReason;
const InferenceJob = types.InferenceJob;
const MAX_API_KEY_BYTES = types.MAX_API_KEY_BYTES;
const MAX_CHUNK_TEXT_BYTES = types.MAX_CHUNK_TEXT_BYTES;
const MAX_CORS_ORIGIN_BYTES = types.MAX_CORS_ORIGIN_BYTES;
const MAX_DISPLAY_NAME_BYTES = types.MAX_DISPLAY_NAME_BYTES;
const MAX_EMBEDDING_DIM = types.MAX_EMBEDDING_DIM;
const MAX_EMBEDDING_INPUTS = types.MAX_EMBEDDING_INPUTS;
const MAX_FIM_TOKEN_BYTES = types.MAX_FIM_TOKEN_BYTES;
const MAX_MODEL_ID_BYTES = types.MAX_MODEL_ID_BYTES;
const MAX_RERANK_DOCS = types.MAX_RERANK_DOCS;
const MAX_UNIX_SOCKET_PATH_BYTES = types.MAX_UNIX_SOCKET_PATH_BYTES;
const ModelDetailMeta = types.ModelDetailMeta;
const RerankHandler = types.RerankHandler;
const RerankItem = types.RerankItem;
const STATIC_100_CONTINUE = types.STATIC_100_CONTINUE;
const STATIC_503_RESPONSE = types.STATIC_503_RESPONSE;
const STREAM_TX_HEADROOM_BYTES = types.STREAM_TX_HEADROOM_BYTES;
const ServerConfig = types.ServerConfig;
const ServerStats = types.ServerStats;
const StatefulResponseSlot = types.StatefulResponseSlot;
const StoredFimTokens = types.StoredFimTokens;
const StoredLoraAdapter = types.StoredLoraAdapter;
const TokenEvent = types.TokenEvent;
const TokenStream = types.TokenStream;
const TokenizeResult = types.TokenizeResult;
const UDATA_LISTEN = types.UDATA_LISTEN;
const UDATA_UNIX_LISTEN = types.UDATA_UNIX_LISTEN;
const UDATA_WAKEUP = types.UDATA_WAKEUP;
const USER_IDENT_WAKEUP = types.USER_IDENT_WAKEUP;
const WORKER_IDENT_WAKEUP = types.WORKER_IDENT_WAKEUP;
const HttpHeadersResult = framing.HttpHeadersResult;
const constantTimeEql = framing.constantTimeEql;
const decodeChunkedInPlace = framing.decodeChunkedInPlace;
const isLoopbackIpv4 = framing.isLoopbackIpv4;
const monotonicNowNs = framing.monotonicNowNs;
const nsToTimespec = framing.nsToTimespec;
const parseHttpHeaders = framing.parseHttpHeaders;
const registerUserWakeup = framing.registerUserWakeup;
const setCloexec = framing.setCloexec;
const setNonBlocking = framing.setNonBlocking;
const setSockOptInt = framing.setSockOptInt;
const sleepNs = framing.sleepNs;
const triggerUserWakeup = framing.triggerUserWakeup;
const unixTimestampSec = framing.unixTimestampSec;
const validateHostHeader = framing.validateHostHeader;
const formatEmbeddingsResponse = codecs_sse.formatEmbeddingsResponse;
const formatRerankResponse = codecs_sse.formatRerankResponse;
const isKnownRoute = codecs_sse.isKnownRoute;
const normalizeApiPath = codecs_sse.normalizeApiPath;

pub const Server = struct {
    config: ServerConfig,
    model_id_buf: [MAX_MODEL_ID_BYTES]u8,
    model_id_len: u16,
    created_unix_sec: i64,
    model_arch_buf: [64]u8,
    model_arch_len: u8,
    model_display_name_buf: [MAX_DISPLAY_NAME_BYTES]u8,
    model_display_name_len: u8,
    model_detail: ModelDetailMeta,
    lora_adapters_storage: [lora_mod.MAX_ADAPTERS]StoredLoraAdapter,
    lora_adapter_count: u8,
    api_key_buf: [MAX_API_KEY_BYTES]u8,
    api_key_len: u16,
    cors_allow_origin_buf: [MAX_CORS_ORIGIN_BYTES]u8,
    cors_allow_origin_len: u16,
    fim_tokens: StoredFimTokens,
    signature_key: [32]u8,
    unix_socket_path_buf: [MAX_UNIX_SOCKET_PATH_BYTES + 1]u8,
    unix_socket_path_len: u16,

    kq_fd: std.c.fd_t,
    worker_kq_fd: std.c.fd_t,
    listen_fd: std.c.fd_t,
    tls_listener: ?tls_mod.TlsListener,
    unix_listen_fd: std.c.fd_t,
    bound_port: u16,

    // Preallocated startup-only backing allocations (freed once in `deinit`).
    arena_slab: []align(APPLE_PAGE_SIZE) u8,
    slots: []ConnectionSlot,
    grammar_programs: []grammar_mod.GrammarProgram,
    response_store_slab: []align(APPLE_PAGE_SIZE) u8,
    response_store: []StatefulResponseSlot,
    response_lru_clock: u64,
    token_ring_storage: []TokenEvent,
    job_ring_storage: []InferenceJob,
    events: []std.c.kevent64_s,
    /// Preallocated scratch for synchronous `/v1/messages/count_tokens`, `/v1/embeddings`, `/v1/rerank`.
    aux_text_scratch: []u8,
    aux_embed_vectors: []f32,
    aux_token_ids: []u32,
    aux_encode_scratch: tokenizer_mod.EncodeScratch,

    // Lock-free server->worker inference job queue (`C1`).
    job_ring: ring.SpscRing(InferenceJob),

    // Preallocated C14 iteration-level continuous batch scheduler & slot stream state.
    batch_scheduler: batch_sched.BatchScheduler,
    batch_slot_conns: [batch_sched.MAX_BATCH_SLOTS]?u16,
    batch_slot_streams: [batch_sched.MAX_BATCH_SLOTS]TokenStream,

    // Optional hot-swappable multi-pack `.ang` NVMe domain registry (`0` = none).
    ngram_registry_ptr: std.atomic.Value(usize),
    // Optional native Zig `Tokenizer` (`W5`) for `POST /v1/messages/count_tokens`.
    tokenizer_ptr: std.atomic.Value(usize),
    // Optional `C21` embedding and rerank backend callbacks.
    embedding_handler: ?EmbeddingHandler,
    rerank_handler: ?RerankHandler,

    // Shared atomic counters & wakeup coalescing flags.
    stop_requested: std.atomic.Value(bool) align(ring.CACHE_LINE_BYTES),
    wakeup_pending: std.atomic.Value(bool) align(ring.CACHE_LINE_BYTES),
    worker_wakeup_pending: std.atomic.Value(bool) align(ring.CACHE_LINE_BYTES),
    wired_mib: std.atomic.Value(u64),
    active_conns: std.atomic.Value(usize),
    active_requests: std.atomic.Value(usize),
    total_requests: std.atomic.Value(u64),
    rejected_503_count: std.atomic.Value(u64),
    cancelled_count: std.atomic.Value(u64),
    active_batch_size: std.atomic.Value(u32),
    active_prefill_slots: std.atomic.Value(u32),
    active_decode_slots: std.atomic.Value(u32),
    max_observed_batch_size: std.atomic.Value(u32),
    total_batch_steps: std.atomic.Value(u64),
    total_slot_tokens: std.atomic.Value(u64),
    prefix_hit_tokens: std.atomic.Value(u64),
    prefix_hit_requests: std.atomic.Value(u64),
    qos_decode_steps: std.atomic.Value(u64),
    qos_prefill_steps: std.atomic.Value(u64),
    narrowed_prefill_chunks: std.atomic.Value(u64),
    message_boundary_checkpoints: std.atomic.Value(u64),
    last_tok_per_s_x100: std.atomic.Value(u64),
    retired_q8_chunks: std.atomic.Value(u64),
    tb_peers: std.atomic.Value(u32),
    next_request_id: u64,

    // Optional managed threads (when started via `start` / `startNetworkThread`).
    net_thread: ?std.Thread,
    worker_thread: ?std.Thread,
    // Per-server lazy `/health` power sampler (torn down in `deinit` after `stop`).
    health_power: codecs_sse.HealthPowerState,

    /// Preallocates all connection slots, 16 KiB-aligned request/TX/prompt slabs,
    /// grammar programs, stateful response slots, lock-free rings, TCP listen socket
    /// (`SO_REUSEADDR`, `SO_NOSIGPIPE`, `O_NONBLOCK`), optional `AF_UNIX` socket,
    /// and `kqueue` descriptors once at startup.
    pub fn init(allocator: std.mem.Allocator, config: ServerConfig) Error!*Server {
        if (config.max_conns == 0 or config.max_conns > std.math.maxInt(u16)) return error.InvalidConfig;
        if (config.max_active_requests == 0 or config.max_active_requests > config.max_conns) return error.InvalidConfig;
        if (config.max_request_bytes < 512 or config.max_prompt_bytes < 256) return error.InvalidConfig;
        if (config.tx_buf_bytes < STREAM_TX_HEADROOM_BYTES * 2) return error.InvalidConfig;
        if (config.nonstream_reasoning_bytes < 256 or config.nonstream_content_bytes < 256) return error.InvalidConfig;
        if (config.model_id.len == 0 or config.model_id.len > MAX_MODEL_ID_BYTES) return error.InvalidConfig;
        if (config.lora_adapters.len > lora_mod.MAX_ADAPTERS) return error.InvalidConfig;
        for (config.lora_adapters, 0..) |adp, i| {
            if (adp.name.len == 0 or adp.name.len > lora_mod.MAX_ADAPTER_NAME_LEN) return error.InvalidConfig;
            if (adp.display_name.len > MAX_DISPLAY_NAME_BYTES) return error.InvalidConfig;
            if (adp.rank == 0) return error.InvalidConfig;
            if (!std.math.isFinite(adp.lora_alpha) or !std.math.isFinite(adp.scale)) return error.InvalidConfig;
            if (config.model_id.len + 1 + adp.name.len > MAX_MODEL_ID_BYTES) return error.InvalidConfig;
            for (config.lora_adapters[0..i]) |prev| {
                if (std.mem.eql(u8, prev.name, adp.name)) return error.InvalidConfig;
            }
        }
        var init_meta = config.model_detail orelse ModelDetailMeta{};
        if (init_meta.display_name.len > MAX_DISPLAY_NAME_BYTES) return error.InvalidConfig;
        if (!std.math.isFinite(init_meta.effective_bits_per_weight)) return error.InvalidConfig;
        if (config.cors_allow_origin) |origin| {
            if (origin.len > MAX_CORS_ORIGIN_BYTES) return error.InvalidConfig;
            if (std.mem.indexOfAny(u8, origin, "\r\n") != null) return error.InvalidConfig;
        }
        if (config.fim_tokens.prefix.len > MAX_FIM_TOKEN_BYTES or
            config.fim_tokens.suffix.len > MAX_FIM_TOKEN_BYTES or
            config.fim_tokens.middle.len > MAX_FIM_TOKEN_BYTES)
        {
            return error.InvalidConfig;
        }
        if (config.api_key) |ak| {
            if (ak.len > MAX_API_KEY_BYTES) return error.InvalidConfig;
        }
        const has_api_key = if (config.api_key) |ak| ak.len > 0 else false;
        if (!isLoopbackIpv4(config.host) and !has_api_key and !config.allow_unauthenticated_public_bind) {
            return error.InvalidConfig;
        }
        if (config.unix_socket_path) |up| {
            if (up.len == 0 or up.len > MAX_UNIX_SOCKET_PATH_BYTES) return error.InvalidConfig;
        }
        if (!std.math.isPowerOfTwo(config.token_ring_cap) or !std.math.isPowerOfTwo(config.job_ring_cap)) {
            return error.InvalidConfig;
        }
        if (config.job_ring_cap < config.max_active_requests) return error.InvalidConfig;

        const eff_batch_size: usize = if (config.max_batch_size == 0)
            @min(config.max_active_requests, batch_sched.MAX_BATCH_SLOTS)
        else
            config.max_batch_size;
        if (eff_batch_size == 0 or eff_batch_size > batch_sched.MAX_BATCH_SLOTS or eff_batch_size > config.max_active_requests) {
            return error.InvalidConfig;
        }
        if (config.max_prefill_chunk_tokens == 0 or config.max_prompt_tokens == 0) {
            return error.InvalidConfig;
        }
        if (std.math.isNan(config.decode_share) or config.decode_share < 0.0 or config.decode_share > 1.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(config.loop_cd_defaults.max_alpha) or
            config.loop_cd_defaults.max_alpha < 0.0 or
            config.loop_cd_defaults.max_alpha > 4.0)
        {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(config.loop_cd_defaults.beta) or
            config.loop_cd_defaults.beta <= 0.0 or
            config.loop_cd_defaults.beta > 1.0)
        {
            return error.InvalidConfig;
        }

        const self = allocator.create(Server) catch return error.OutOfMemory;
        errdefer allocator.destroy(self);

        const per_slot_bytes = blk: {
            var sum: usize = 0;
            sum = std.math.add(usize, sum, config.max_request_bytes) catch return error.InvalidConfig;
            sum = std.math.add(usize, sum, config.max_prompt_bytes) catch return error.InvalidConfig;
            sum = std.math.add(usize, sum, config.tx_buf_bytes) catch return error.InvalidConfig;
            sum = std.math.add(usize, sum, config.nonstream_reasoning_bytes) catch return error.InvalidConfig;
            sum = std.math.add(usize, sum, config.nonstream_content_bytes) catch return error.InvalidConfig;
            sum = std.math.add(usize, sum, config.max_media_bytes) catch return error.InvalidConfig;
            break :blk sum;
        };
        const raw_slab_bytes = std.math.mul(usize, per_slot_bytes, config.max_conns) catch return error.InvalidConfig;
        const aligned_slab_bytes = std.mem.alignForward(usize, raw_slab_bytes, APPLE_PAGE_SIZE);

        const arena_slab = allocator.alignedAlloc(u8, .fromByteUnits(APPLE_PAGE_SIZE), aligned_slab_bytes) catch {
            return error.OutOfMemory;
        };
        errdefer allocator.free(arena_slab);

        const slots = allocator.alloc(ConnectionSlot, config.max_conns) catch return error.OutOfMemory;
        errdefer allocator.free(slots);

        const grammar_programs = allocator.alloc(grammar_mod.GrammarProgram, config.max_conns) catch return error.OutOfMemory;
        errdefer allocator.free(grammar_programs);

        // Preallocated fixed-slot stateful `/v1/responses` table (`evict_first` LRU, 16 KiB aligned).
        const resp_slot_count = if (config.stateful_response_slots == DEFAULT_STATEFUL_RESPONSE_SLOTS and config.max_conns > config.stateful_response_slots)
            config.max_conns
        else
            config.stateful_response_slots;
        const stateful_prompt_bytes = @max(
            DEFAULT_STATEFUL_RESPONSE_PROMPT_BYTES,
            @min(config.max_prompt_bytes, @as(usize, 512 * 1024)),
        );
        const per_resp_bytes = stateful_prompt_bytes +
            DEFAULT_STATEFUL_RESPONSE_REASONING_BYTES +
            DEFAULT_STATEFUL_RESPONSE_CONTENT_BYTES +
            DEFAULT_STATEFUL_RESPONSE_INPUT_ITEMS_BYTES;
        const raw_resp_bytes = std.math.mul(usize, per_resp_bytes, resp_slot_count) catch return error.InvalidConfig;
        const aligned_resp_bytes = if (raw_resp_bytes == 0)
            APPLE_PAGE_SIZE
        else
            std.mem.alignForward(usize, raw_resp_bytes, APPLE_PAGE_SIZE);
        const response_store_slab = allocator.alignedAlloc(u8, .fromByteUnits(APPLE_PAGE_SIZE), aligned_resp_bytes) catch {
            return error.OutOfMemory;
        };
        errdefer allocator.free(response_store_slab);

        const response_store = allocator.alloc(StatefulResponseSlot, resp_slot_count) catch return error.OutOfMemory;
        errdefer allocator.free(response_store);
        {
            var r_off: usize = 0;
            for (response_store) |*rs| {
                const c_buf = response_store_slab[r_off .. r_off + stateful_prompt_bytes];
                r_off += stateful_prompt_bytes;
                const r_buf = response_store_slab[r_off .. r_off + DEFAULT_STATEFUL_RESPONSE_REASONING_BYTES];
                r_off += DEFAULT_STATEFUL_RESPONSE_REASONING_BYTES;
                const o_buf = response_store_slab[r_off .. r_off + DEFAULT_STATEFUL_RESPONSE_CONTENT_BYTES];
                r_off += DEFAULT_STATEFUL_RESPONSE_CONTENT_BYTES;
                const ii_buf = response_store_slab[r_off .. r_off + DEFAULT_STATEFUL_RESPONSE_INPUT_ITEMS_BYTES];
                r_off += DEFAULT_STATEFUL_RESPONSE_INPUT_ITEMS_BYTES;
                rs.* = .{
                    .chatml_buf = c_buf,
                    .reasoning_buf = r_buf,
                    .content_buf = o_buf,
                    .input_items_buf = ii_buf,
                };
            }
        }

        const aux_text_scratch = allocator.alloc(u8, config.max_request_bytes) catch return error.OutOfMemory;
        errdefer allocator.free(aux_text_scratch);
        const aux_embed_vectors = allocator.alloc(f32, MAX_EMBEDDING_INPUTS * MAX_EMBEDDING_DIM) catch return error.OutOfMemory;
        errdefer allocator.free(aux_embed_vectors);
        const aux_token_ids = allocator.alloc(u32, @max(config.max_prompt_tokens, 4096)) catch return error.OutOfMemory;
        errdefer allocator.free(aux_token_ids);
        const aux_scratch_cap: usize = @max(@as(usize, 8192), @min(config.max_prompt_tokens *| 2, 262_144));
        var aux_encode_scratch = tokenizer_mod.EncodeScratch.init(allocator, aux_scratch_cap) catch return error.OutOfMemory;
        errdefer aux_encode_scratch.deinit(allocator);

        const total_token_slots = std.math.mul(usize, config.max_conns, config.token_ring_cap) catch return error.InvalidConfig;
        const token_ring_storage = allocator.alloc(TokenEvent, total_token_slots) catch return error.OutOfMemory;
        errdefer allocator.free(token_ring_storage);

        const job_ring_storage = allocator.alloc(InferenceJob, config.job_ring_cap) catch return error.OutOfMemory;
        errdefer allocator.free(job_ring_storage);

        const event_cap = config.max_conns * 2 + 6;
        const events = allocator.alloc(std.c.kevent64_s, event_cap) catch return error.OutOfMemory;
        errdefer allocator.free(events);

        var batch_scheduler = batch_sched.BatchScheduler.init(allocator, .{
            .max_batch_size = eff_batch_size,
            .max_prefill_chunk_tokens = config.max_prefill_chunk_tokens,
            .max_prompt_tokens = config.max_prompt_tokens,
            .decode_share = config.decode_share,
            .adaptive_prefill_narrow = config.adaptive_prefill_narrow,
            .message_boundary_cache = config.message_boundary_cache,
        }) catch |err| return switch (err) {
            error.InvalidConfig => error.InvalidConfig,
            error.OutOfMemory => error.OutOfMemory,
        };
        errdefer batch_scheduler.deinit(allocator);

        const job_ring = ring.SpscRing(InferenceJob).init(job_ring_storage) catch return error.RingInitFailed;

        // Carve per-slot slices from the single 16 KiB-aligned backing slab.
        var slab_off: usize = 0;
        for (slots, 0..) |*slot, i| {
            const rx = arena_slab[slab_off .. slab_off + config.max_request_bytes];
            slab_off += config.max_request_bytes;
            const prompt = arena_slab[slab_off .. slab_off + config.max_prompt_bytes];
            slab_off += config.max_prompt_bytes;
            const tx = arena_slab[slab_off .. slab_off + config.tx_buf_bytes];
            slab_off += config.tx_buf_bytes;
            const ns_reason = arena_slab[slab_off .. slab_off + config.nonstream_reasoning_bytes];
            slab_off += config.nonstream_reasoning_bytes;
            const ns_content = arena_slab[slab_off .. slab_off + config.nonstream_content_bytes];
            slab_off += config.nonstream_content_bytes;
            const media = arena_slab[slab_off .. slab_off + config.max_media_bytes];
            slab_off += config.max_media_bytes;

            const tok_start = i * config.token_ring_cap;
            const tok_ring = ring.SpscRing(TokenEvent).init(
                token_ring_storage[tok_start .. tok_start + config.token_ring_cap],
            ) catch return error.RingInitFailed;

            grammar_programs[i].reset();

            slot.* = .{
                .index = @intCast(i),
                .fd = -1,
                .state = .free,
                .read_armed = false,
                .write_armed = false,
                .headers_received = false,
                .is_network_tcp = false,
                .peer_ipv4 = null,
                .sent_continue = false,
                .rx_eof_seen = false,
                .request_counted = false,
                .api_cancelled = false,
                .aux_kind = .generate,
                .embed_req = .{ .model = "", .model_tag = .{ .base = "" } },
                .rerank_req = .{ .model = "", .model_tag = .{ .base = "" }, .query = "" },
                .aux_response_len = 0,
                .aux_err = .none,
                .rx_buf = rx,
                .rx_len = 0,
                .prompt_buf = prompt,
                .prompt_len = 0,
                .tx_buf = tx,
                .tx_read_pos = 0,
                .tx_write_pos = 0,
                .nonstream_reasoning_buf = ns_reason,
                .nonstream_reasoning_len = 0,
                .nonstream_content_buf = ns_content,
                .nonstream_content_len = 0,
                .media_buf = media,
                .prompt_token_ids_buf = undefined,
                .prompt_token_ids_len = 0,
                .prompt_spans_buf = undefined,
                .prompt_span_count = 0,
                .legacy_logprobs = null,
                .token_ring = tok_ring,
                .cancelled = .init(false),
                .worker_active = .init(false),
                .generation = 0,
                .request_id = 0,
                .endpoint = .chat_completions,
                .stream = false,
                .model_buf = undefined,
                .model_len = 0,
                .ngram_domain_buf = @splat(0),
                .ngram_domain_len = 0,
                .rng = rng_mod.RequestRng.initDeterministic(0),
                .seed_used = 0,
                .seed_source = .greedy,
                .logit_bias_entries = undefined,
                .logit_bias_len = 0,
                .stop_config = .{},
                .stop_holdback = .{},
                .has_grammar = false,
                .grammar_slot_index = @intCast(i),
                .stream_include_usage = false,
                .store_response = true,
                .previous_response_id_buf = @splat(0),
                .previous_response_id_len = 0,
                .stateful_resp_slot_idx = null,
                .keep_alive = false,
                .has_completed_request = false,
                .rx_consumed_len = 0,
                .read_start_ns = 0,
                .last_activity_ns = 0,
                .log_method = .other,
                .log_path_buf = @splat(0),
                .log_path_len = 0,
                .log_start_ns = 0,
                .log_emitted = false,
                .admit_ns = 0,
                .prefill_done_ns = 0,
                .first_generated_token_ns = 0,
                .first_emitted_ns = 0,
                .first_token_ns = 0,
                .created_unix = 0,
                .prompt_tokens = 0,
                .cached_tokens = 0,
                .completion_tokens = 0,
                .reasoning_tokens = 0,
                .nonstream_reasoning_truncated = false,
                .nonstream_content_truncated = false,
                .tool_calls_truncated = false,
                .thinking_budget_tokens = null,
                .thinking_budget_exhausted = false,
                .reasoning_summary = .auto,
                .template_dialect = .chatml,
                .thinking_hmac = HmacSha256.init(&@as([32]u8, @splat(0))),
                .anthropic_block_had_delta = false,
                .sent_first_chunk = false,
                .sse_headers_sent = false,
                .preamble_sent = false,
                .responses_seq_num = 0,
                .responses_output_index = 0,
                .responses_reasoning_opened = false,
                .responses_reasoning_closed = false,
                .responses_reasoning_output_idx = 0,
                .responses_text_opened = false,
                .responses_text_closed = false,
                .responses_text_output_idx = 0,
                .responses_active_call_output_idx = 0,
                .anthropic_block = .none,
                .anthropic_block_idx = 0,
                .think_splitter = .{},
                .tool_parser = .{},
                .stored_tool_calls = undefined,
                .stored_tool_call_count = 0,
            };
        }

        // Open network & worker kqueues and register EVFILT_USER wakeups.
        const kq_fd = std.c.kqueue();
        if (kq_fd < 0) return error.KqueueFailed;
        errdefer _ = std.c.close(kq_fd);
        try setCloexec(kq_fd);
        try registerUserWakeup(kq_fd, USER_IDENT_WAKEUP, UDATA_WAKEUP);

        const worker_kq_fd = std.c.kqueue();
        if (worker_kq_fd < 0) return error.KqueueFailed;
        errdefer _ = std.c.close(worker_kq_fd);
        try setCloexec(worker_kq_fd);
        try registerUserWakeup(worker_kq_fd, WORKER_IDENT_WAKEUP, WORKER_IDENT_WAKEUP);

        // Open either the native TLS 1.2/1.3 listener (`Network.framework`) or the
        // plain non-blocking TCP socket and register it on `kq_fd` under `UDATA_LISTEN`.
        var listen_fd: std.c.fd_t = -1;
        var tls_listener: ?tls_mod.TlsListener = null;
        var bound_port: u16 = 0;
        errdefer {
            if (listen_fd >= 0) _ = std.c.close(listen_fd);
            if (tls_listener) |tl| tl.deinit();
        }
        var empty: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};

        if (config.tls) |tcfg| {
            const max_pending_tls: u32 = @intCast(@min(@max(@as(usize, config.max_conns) * 2, 1), 4096));
            const hs_timeout_ms: u32 = if (config.header_read_timeout_ms > 0) config.header_read_timeout_ms else 5_000;
            var tls_lis = try tls_mod.TlsListener.init(.{
                .host_ipv4 = config.host,
                .port = config.port,
                .backlog = @intCast(@min(config.backlog, std.math.maxInt(u16))),
                .max_pending_conns = max_pending_tls,
                .handshake_timeout_ms = hs_timeout_ms,
                .cert_bytes = tcfg.cert_bytes,
                .key_bytes = tcfg.key_bytes,
                .passphrase = tcfg.passphrase,
            });
            errdefer tls_lis.deinit();

            const notify_fd = tls_lis.notifyFd();
            if (notify_fd < 0) return error.KeventFailed;
            const listen_ev = [1]std.c.kevent64_s{.{
                .ident = @intCast(notify_fd),
                .filter = std.c.EVFILT.READ,
                .flags = std.c.EV.ADD | std.c.EV.ENABLE,
                .fflags = 0,
                .data = 0,
                .udata = UDATA_LISTEN,
                .ext = .{ 0, 0 },
            }};
            if (std.c.kevent64(kq_fd, &listen_ev, 1, &empty, 0, std.c.KEVENT.FLAG.NONE, null) < 0) {
                return error.KeventFailed;
            }
            bound_port = tls_lis.boundPort();
            tls_listener = tls_lis;
        } else {
            const tcp_fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
            if (tcp_fd < 0) return error.SocketFailed;
            listen_fd = tcp_fd;

            try setCloexec(tcp_fd);
            try setNonBlocking(tcp_fd);
            try setSockOptInt(tcp_fd, std.c.SOL.SOCKET, std.c.SO.REUSEADDR, 1);
            try setSockOptInt(tcp_fd, std.c.SOL.SOCKET, std.c.SO.NOSIGPIPE, 1);

            var addr = std.c.sockaddr.in{
                .port = std.mem.nativeToBig(u16, config.port),
                .addr = @bitCast(config.host),
            };
            if (std.c.bind(tcp_fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) {
                return error.BindFailed;
            }
            if (std.c.listen(tcp_fd, config.backlog) != 0) {
                return error.ListenFailed;
            }

            var bound_addr: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
            var bound_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
            if (std.c.getsockname(tcp_fd, @ptrCast(&bound_addr), &bound_len) != 0) {
                return error.GetSockNameFailed;
            }
            bound_port = std.mem.bigToNative(u16, bound_addr.port);

            // Register TCP listening socket on `kq_fd`.
            const listen_ev = [1]std.c.kevent64_s{.{
                .ident = @intCast(tcp_fd),
                .filter = std.c.EVFILT.READ,
                .flags = std.c.EV.ADD | std.c.EV.ENABLE,
                .fflags = 0,
                .data = 0,
                .udata = UDATA_LISTEN,
                .ext = .{ 0, 0 },
            }};
            if (std.c.kevent64(kq_fd, &listen_ev, 1, &empty, 0, std.c.KEVENT.FLAG.NONE, null) < 0) {
                return error.KeventFailed;
            }
        }

        // Optional `AF_UNIX` local IPC socket (`--unix-socket <path>`, `C18`) on the same kqueue!
        var unix_listen_fd: std.c.fd_t = -1;
        var unix_path_buf: [MAX_UNIX_SOCKET_PATH_BYTES + 1]u8 = @splat(0);
        var unix_path_len: u16 = 0;
        errdefer {
            if (unix_listen_fd >= 0) _ = std.c.close(unix_listen_fd);
            if (unix_path_len > 0) _ = std.c.unlink(@ptrCast(&unix_path_buf));
        }

        if (config.unix_socket_path) |upath| {
            @memcpy(unix_path_buf[0..upath.len], upath);
            unix_path_buf[upath.len] = 0;
            unix_path_len = @intCast(upath.len);
            // Best-effort remove stale socket node from previous run before binding.
            _ = std.c.unlink(@ptrCast(&unix_path_buf));

            const ufd = std.c.socket(std.c.AF.UNIX, std.c.SOCK.STREAM, 0);
            if (ufd < 0) return error.SocketFailed;
            unix_listen_fd = ufd;

            try setCloexec(ufd);
            try setNonBlocking(ufd);
            try setSockOptInt(ufd, std.c.SOL.SOCKET, std.c.SO.NOSIGPIPE, 1);

            var uaddr = std.c.sockaddr.un{
                .path = @splat(0),
            };
            @memcpy(uaddr.path[0..upath.len], upath);
            if (std.c.bind(ufd, @ptrCast(&uaddr), @sizeOf(std.c.sockaddr.un)) != 0) {
                return error.BindFailed;
            }
            if (std.c.listen(ufd, config.backlog) != 0) {
                return error.ListenFailed;
            }
            const uev = [1]std.c.kevent64_s{.{
                .ident = @intCast(ufd),
                .filter = std.c.EVFILT.READ,
                .flags = std.c.EV.ADD | std.c.EV.ENABLE,
                .fflags = 0,
                .data = 0,
                .udata = UDATA_UNIX_LISTEN,
                .ext = .{ 0, 0 },
            }};
            if (std.c.kevent64(kq_fd, &uev, 1, &empty, 0, std.c.KEVENT.FLAG.NONE, null) < 0) {
                return error.KeventFailed;
            }
        }

        var api_key_buf: [MAX_API_KEY_BYTES]u8 = @splat(0);
        var api_key_len: u16 = 0;
        var signature_key: [32]u8 = undefined;
        if (config.api_key) |ak| {
            if (ak.len > 0) {
                @memcpy(api_key_buf[0..ak.len], ak);
                api_key_len = @intCast(ak.len);
                var sh = Sha256.init(.{});
                sh.update("aminfer-anthropic-thinking-hmac-v1:");
                sh.update(ak);
                sh.final(&signature_key);
            } else {
                var r = rng_mod.RequestRng.init(null) catch rng_mod.RequestRng.initDeterministic(monotonicNowNs() ^ 0x5A17_9A23);
                r.random().bytes(&signature_key);
            }
        } else {
            var r = rng_mod.RequestRng.init(null) catch rng_mod.RequestRng.initDeterministic(monotonicNowNs() ^ 0x5A17_9A23);
            r.random().bytes(&signature_key);
        }

        const raw_arch = if (init_meta.architecture.len > 0) init_meta.architecture else "unknown";
        var model_arch_buf: [64]u8 = @splat(0);
        const model_arch_len: u8 = @intCast(@min(raw_arch.len, model_arch_buf.len));
        @memcpy(model_arch_buf[0..model_arch_len], raw_arch[0..model_arch_len]);

        var model_display_name_buf: [MAX_DISPLAY_NAME_BYTES]u8 = @splat(0);
        const model_display_name_len: u8 = @intCast(init_meta.display_name.len);
        if (model_display_name_len > 0) {
            @memcpy(model_display_name_buf[0..model_display_name_len], init_meta.display_name);
        }

        var cors_allow_origin_buf: [MAX_CORS_ORIGIN_BYTES]u8 = @splat(0);
        var cors_allow_origin_len: u16 = 0;
        if (config.cors_allow_origin) |origin| {
            if (origin.len > 0) {
                @memcpy(cors_allow_origin_buf[0..origin.len], origin);
                cors_allow_origin_len = @intCast(origin.len);
            }
        }

        var fim_tokens_stored: StoredFimTokens = .{};
        if (config.fim_tokens.prefix.len > 0) {
            @memcpy(fim_tokens_stored.prefix_buf[0..config.fim_tokens.prefix.len], config.fim_tokens.prefix);
            fim_tokens_stored.prefix_len = @intCast(config.fim_tokens.prefix.len);
        }
        if (config.fim_tokens.suffix.len > 0) {
            @memcpy(fim_tokens_stored.suffix_buf[0..config.fim_tokens.suffix.len], config.fim_tokens.suffix);
            fim_tokens_stored.suffix_len = @intCast(config.fim_tokens.suffix.len);
        }
        if (config.fim_tokens.middle.len > 0) {
            @memcpy(fim_tokens_stored.middle_buf[0..config.fim_tokens.middle.len], config.fim_tokens.middle);
            fim_tokens_stored.middle_len = @intCast(config.fim_tokens.middle.len);
        }

        init_meta.architecture = &.{};
        init_meta.display_name = &.{};
        if (init_meta.max_model_len == 0) {
            init_meta.max_model_len = @intCast(@min(config.max_prompt_tokens, std.math.maxInt(u32)));
        }
        if (init_meta.vocab_size == 0) {
            if (config.tokenizer) |tok| {
                init_meta.vocab_size = @intCast(@min(tok.vocabSize(), std.math.maxInt(u32)));
            }
        }
        init_meta.capabilities.embeddings = init_meta.capabilities.embeddings or (config.embedding_handler != null);
        init_meta.capabilities.rerank = init_meta.capabilities.rerank or (config.rerank_handler != null);
        init_meta.capabilities.lora = init_meta.capabilities.lora or (config.lora_adapters.len > 0);

        var lora_adapters_storage: [lora_mod.MAX_ADAPTERS]StoredLoraAdapter = @splat(.{});
        for (config.lora_adapters, 0..) |adp, i| {
            @memcpy(lora_adapters_storage[i].name_buf[0..adp.name.len], adp.name);
            lora_adapters_storage[i].name_len = @intCast(adp.name.len);
            if (adp.display_name.len > 0) {
                @memcpy(lora_adapters_storage[i].display_name_buf[0..adp.display_name.len], adp.display_name);
                lora_adapters_storage[i].display_name_len = @intCast(adp.display_name.len);
            }
            lora_adapters_storage[i].rank = adp.rank;
            lora_adapters_storage[i].lora_alpha = adp.lora_alpha;
            lora_adapters_storage[i].scale = adp.scale;
            lora_adapters_storage[i].wired_bytes = adp.wired_bytes;
        }
        const created_unix_sec: i64 = @intCast(@min(unixTimestampSec(), @as(u64, std.math.maxInt(i64))));

        var stored_config = config;
        stored_config.model_detail = null;
        stored_config.lora_adapters = &.{};
        stored_config.tls = null;
        stored_config.cors_allow_origin = null;
        stored_config.fim_tokens = .{};

        self.* = .{
            .config = stored_config,
            .model_id_buf = undefined,
            .model_id_len = @intCast(config.model_id.len),
            .created_unix_sec = created_unix_sec,
            .model_arch_buf = model_arch_buf,
            .model_arch_len = model_arch_len,
            .model_display_name_buf = model_display_name_buf,
            .model_display_name_len = model_display_name_len,
            .model_detail = init_meta,
            .lora_adapters_storage = lora_adapters_storage,
            .lora_adapter_count = @intCast(config.lora_adapters.len),
            .api_key_buf = api_key_buf,
            .api_key_len = api_key_len,
            .cors_allow_origin_buf = cors_allow_origin_buf,
            .cors_allow_origin_len = cors_allow_origin_len,
            .fim_tokens = fim_tokens_stored,
            .signature_key = signature_key,
            .unix_socket_path_buf = unix_path_buf,
            .unix_socket_path_len = unix_path_len,
            .kq_fd = kq_fd,
            .worker_kq_fd = worker_kq_fd,
            .listen_fd = listen_fd,
            .tls_listener = tls_listener,
            .unix_listen_fd = unix_listen_fd,
            .bound_port = bound_port,
            .arena_slab = arena_slab,
            .slots = slots,
            .grammar_programs = grammar_programs,
            .response_store_slab = response_store_slab,
            .response_store = response_store,
            .response_lru_clock = 1,
            .token_ring_storage = token_ring_storage,
            .job_ring_storage = job_ring_storage,
            .events = events,
            .aux_text_scratch = aux_text_scratch,
            .aux_embed_vectors = aux_embed_vectors,
            .aux_token_ids = aux_token_ids,
            .aux_encode_scratch = aux_encode_scratch,
            .job_ring = job_ring,
            .batch_scheduler = batch_scheduler,
            .batch_slot_conns = @splat(null),
            .batch_slot_streams = undefined,
            .ngram_registry_ptr = .init(if (config.ngram_registry) |r| @intFromPtr(r) else 0),
            .tokenizer_ptr = .init(if (config.tokenizer) |t| @intFromPtr(t) else 0),
            .embedding_handler = config.embedding_handler,
            .rerank_handler = config.rerank_handler,
            .stop_requested = .init(false),
            .wakeup_pending = .init(false),
            .worker_wakeup_pending = .init(false),
            .wired_mib = .init(config.wired_mib),
            .active_conns = .init(0),
            .active_requests = .init(0),
            .total_requests = .init(0),
            .rejected_503_count = .init(0),
            .cancelled_count = .init(0),
            .active_batch_size = .init(0),
            .active_prefill_slots = .init(0),
            .active_decode_slots = .init(0),
            .max_observed_batch_size = .init(0),
            .total_batch_steps = .init(0),
            .total_slot_tokens = .init(0),
            .prefix_hit_tokens = .init(0),
            .prefix_hit_requests = .init(0),
            .qos_decode_steps = .init(0),
            .qos_prefill_steps = .init(0),
            .narrowed_prefill_chunks = .init(0),
            .message_boundary_checkpoints = .init(0),
            .last_tok_per_s_x100 = .init(0),
            .retired_q8_chunks = .init(0),
            .tb_peers = .init(0),
            .next_request_id = 1,
            .net_thread = null,
            .worker_thread = null,
            .health_power = .{},
        };
        @memcpy(self.model_id_buf[0..config.model_id.len], config.model_id);
        return self;
    }

    pub fn deinit(self: *Server, allocator: std.mem.Allocator) void {
        self.stop();
        self.health_power.deinit();

        for (self.slots) |*slot| {
            if (slot.fd >= 0) {
                _ = std.c.close(slot.fd);
                slot.fd = -1;
            }
            slot.state = .free;
        }
        if (self.tls_listener) |*tl| {
            tl.deinit();
            self.tls_listener = null;
        }
        if (self.listen_fd >= 0) {
            _ = std.c.close(self.listen_fd);
            self.listen_fd = -1;
        }
        if (self.unix_listen_fd >= 0) {
            _ = std.c.close(self.unix_listen_fd);
            self.unix_listen_fd = -1;
        }
        if (self.unix_socket_path_len > 0) {
            _ = std.c.unlink(@ptrCast(&self.unix_socket_path_buf));
            self.unix_socket_path_len = 0;
        }
        if (self.kq_fd >= 0) {
            _ = std.c.close(self.kq_fd);
            self.kq_fd = -1;
        }
        if (self.worker_kq_fd >= 0) {
            _ = std.c.close(self.worker_kq_fd);
            self.worker_kq_fd = -1;
        }

        self.batch_scheduler.deinit(allocator);
        self.aux_encode_scratch.deinit(allocator);
        allocator.free(self.aux_token_ids);
        allocator.free(self.aux_embed_vectors);
        allocator.free(self.aux_text_scratch);
        allocator.free(self.response_store);
        allocator.free(self.response_store_slab);
        allocator.free(self.grammar_programs);
        allocator.free(self.events);
        allocator.free(self.job_ring_storage);
        allocator.free(self.token_ring_storage);
        allocator.free(self.slots);
        allocator.free(self.arena_slab);
        allocator.destroy(self);
    }

    pub fn boundPort(self: *const Server) u16 {
        return self.bound_port;
    }

    pub fn isTlsEnabled(self: *const Server) bool {
        return self.tls_listener != null;
    }

    pub fn unixSocketPath(self: *const Server) ?[]const u8 {
        if (self.unix_socket_path_len == 0) return null;
        return self.unix_socket_path_buf[0..self.unix_socket_path_len];
    }

    pub fn modelId(self: *const Server) []const u8 {
        return self.model_id_buf[0..self.model_id_len];
    }

    pub fn modelArchSlice(self: *const Server) []const u8 {
        return self.model_arch_buf[0..self.model_arch_len];
    }

    pub fn setWiredMib(self: *Server, mib: u64) void {
        self.wired_mib.store(mib, .release);
    }

    pub fn setRetiredQ8Chunks(self: *Server, chunks: u64) void {
        self.retired_q8_chunks.store(chunks, .release);
    }

    pub fn setTbPeers(self: *Server, peers: u32) void {
        self.tb_peers.store(peers, .release);
    }

    /// Lock-free query used by continuous-batching workers (`BatchServeRunner`)
    /// to check whether `slot_id` has exceeded its `thinking_budget_tokens` and
    /// requires injecting the dialect thinking-close delimiter into KV state.
    pub fn isBatchSlotThinkingBudgetExceeded(self: *const Server, slot_id: u16) bool {
        if (slot_id >= batch_sched.MAX_BATCH_SLOTS) return false;
        return self.batch_slot_streams[slot_id].thinkingBudgetExceeded();
    }

    pub fn setTokenizer(self: *Server, tok: ?*const tokenizer_mod.Tokenizer) void {
        self.tokenizer_ptr.store(if (tok) |t| @intFromPtr(t) else 0, .release);
    }

    pub fn tokenizer(self: *const Server) ?*const tokenizer_mod.Tokenizer {
        const ptr_val = self.tokenizer_ptr.load(.acquire);
        if (ptr_val == 0) return null;
        return @ptrFromInt(ptr_val);
    }

    pub fn setEmbeddingHandler(self: *Server, h: ?EmbeddingHandler) void {
        self.embedding_handler = h;
    }

    pub fn setRerankHandler(self: *Server, h: ?RerankHandler) void {
        self.rerank_handler = h;
    }

    pub fn setNgramRegistry(self: *Server, registry: ?*ngram_nvme.DomainNgramRegistry) void {
        self.ngram_registry_ptr.store(if (registry) |r| @intFromPtr(r) else 0, .release);
    }

    pub fn ngramRegistry(self: *const Server) ?*ngram_nvme.DomainNgramRegistry {
        const ptr_val = self.ngram_registry_ptr.load(.acquire);
        if (ptr_val == 0) return null;
        return @ptrFromInt(ptr_val);
    }

    pub fn stats(self: *const Server) ServerStats {
        const steps = self.total_batch_steps.load(.acquire);
        const slot_tokens = self.total_slot_tokens.load(.acquire);
        const mean_bs: f64 = if (steps == 0)
            0.0
        else
            @as(f64, @floatFromInt(slot_tokens)) / @as(f64, @floatFromInt(steps));
        return .{
            .active_conns = self.active_conns.load(.acquire),
            .active_requests = self.active_requests.load(.acquire),
            .total_requests = self.total_requests.load(.acquire),
            .rejected_503_count = self.rejected_503_count.load(.acquire),
            .cancelled_count = self.cancelled_count.load(.acquire),
            .wired_mib = self.wired_mib.load(.acquire),
            .active_batch_size = self.active_batch_size.load(.acquire),
            .max_observed_batch_size = self.max_observed_batch_size.load(.acquire),
            .total_batch_steps = steps,
            .total_slot_tokens = slot_tokens,
            .mean_batch_size = mean_bs,
            .prefix_hit_tokens = self.prefix_hit_tokens.load(.acquire),
            .prefix_hit_requests = self.prefix_hit_requests.load(.acquire),
            .qos_decode_steps = self.qos_decode_steps.load(.acquire),
            .qos_prefill_steps = self.qos_prefill_steps.load(.acquire),
            .narrowed_prefill_chunks = self.narrowed_prefill_chunks.load(.acquire),
            .message_boundary_checkpoints = self.message_boundary_checkpoints.load(.acquire),
        };
    }

    /// Signals graceful shutdown to both the `kqueue` loop and worker loop,
    /// cancelling all in-flight inference jobs immediately.
    pub fn requestStop(self: *Server) void {
        self.stop_requested.store(true, .seq_cst);
        for (self.slots) |*slot| {
            slot.cancelled.store(true, .release);
        }
        self.wakeNetworkLoop();
        self.wakeWorkerLoop();
    }

    /// Spawns ONLY the `kqueue` network thread (`QOS_CLASS_USER_INITIATED`).
    /// Callers who want to run `runWorkerLoop(handler)` on their own scheduler
    /// thread (e.g. main thread owning Metal/ANE context) use this entrypoint.
    pub fn startNetworkThread(self: *Server) Error!void {
        if (self.net_thread != null) return error.AlreadyStarted;
        self.stop_requested.store(false, .release);
        const NetRunner = struct {
            fn entry(s: *Server) void {
                if (s.config.apply_qos) {
                    qos.applyRole(.server) catch |err| {
                        std.debug.assert(err == error.PermissionDenied or err == error.InvalidArgument or err == error.Unexpected);
                    };
                }
                s.serveLoop() catch |err| {
                    std.debug.assert(err == error.KeventFailed);
                };
            }
        };
        self.net_thread = std.Thread.spawn(.{}, NetRunner.entry, .{self}) catch {
            return error.ThreadSpawnFailed;
        };
    }

    /// Spawns both the `kqueue` network thread (`QOS_CLASS_USER_INITIATED`) and
    /// an inference worker thread executing single-slot `handler`.
    pub fn start(self: *Server, handler: EngineHandler) Error!void {
        if (self.net_thread != null or self.worker_thread != null) return error.AlreadyStarted;
        try self.startNetworkThread();
        errdefer {
            self.requestStop();
            if (self.net_thread) |t| {
                t.join();
                self.net_thread = null;
            }
        }

        const WorkerRunner = struct {
            fn entry(s: *Server, h: EngineHandler) void {
                s.runWorkerLoop(h);
            }
        };
        self.worker_thread = std.Thread.spawn(.{}, WorkerRunner.entry, .{ self, handler }) catch {
            return error.ThreadSpawnFailed;
        };
    }

    /// Spawns both the `kqueue` network thread (`QOS_CLASS_USER_INITIATED`) and
    /// a `C14` iteration-level continuous-batching worker thread executing up to
    /// `max_batch_size` concurrent requests simultaneously via `BatchScheduler`.
    pub fn startBatched(self: *Server, handler: BatchEngineHandler) Error!void {
        if (self.net_thread != null or self.worker_thread != null) return error.AlreadyStarted;
        try self.startNetworkThread();
        errdefer {
            self.requestStop();
            if (self.net_thread) |t| {
                t.join();
                self.net_thread = null;
            }
        }

        const BatchWorkerRunner = struct {
            fn entry(s: *Server, h: BatchEngineHandler) void {
                s.runBatchedWorkerLoop(h);
            }
        };
        self.worker_thread = std.Thread.spawn(.{}, BatchWorkerRunner.entry, .{ self, handler }) catch {
            return error.ThreadSpawnFailed;
        };
    }

    /// Requests shutdown and joins any managed worker & network threads.
    pub fn stop(self: *Server) void {
        if (self.net_thread == null and self.worker_thread == null) {
            self.requestStop();
            return;
        }
        self.requestStop();
        if (self.worker_thread) |t| {
            t.join();
            self.worker_thread = null;
        }
        if (self.net_thread) |t| {
            t.join();
            self.net_thread = null;
        }
    }

    fn publishBatchTelemetry(self: *Server) void {
        const tel = self.batch_scheduler.telemetry();
        self.active_batch_size.store(tel.active_batch_size, .release);
        self.active_prefill_slots.store(@intCast(self.batch_scheduler.prefillReadySlotCount()), .release);
        self.active_decode_slots.store(@intCast(self.batch_scheduler.decodingSlotCount()), .release);
        self.max_observed_batch_size.store(tel.max_observed_batch_size, .release);
        self.total_batch_steps.store(tel.total_batch_steps, .release);
        self.total_slot_tokens.store(tel.total_slot_tokens, .release);
        self.prefix_hit_tokens.store(tel.prefix_hit_tokens, .release);
        self.prefix_hit_requests.store(tel.prefix_hit_requests, .release);
        self.qos_decode_steps.store(tel.qos_decode_steps, .release);
        self.qos_prefill_steps.store(tel.qos_prefill_steps, .release);
        self.narrowed_prefill_chunks.store(tel.narrowed_prefill_chunks, .release);
        self.message_boundary_checkpoints.store(tel.message_boundary_checkpoints, .release);
    }

    fn pushSlotControlEvent(self: *Server, slot: *ConnectionSlot, ev: TokenEvent) bool {
        while (true) {
            if (slot.cancelled.load(.acquire) or self.stop_requested.load(.acquire)) return false;
            if (slot.token_ring.tryPush(ev)) {
                self.wakeNetworkLoop();
                return true;
            }
            self.wakeNetworkLoop();
            sleepNs(50_000);
        }
    }

    fn executeAuxWorkerJob(self: *Server, job: *const InferenceJob) void {
        const slot = &self.slots[job.slot_index];
        const HEADER_RESERVE: usize = 768;
        if (!self.stop_requested.load(.acquire) and !slot.cancelled.load(.acquire)) {
            slot.aux_response_len = 0;
            slot.aux_err = .none;
            switch (job.kind) {
                .embeddings => {
                    if (self.embedding_handler) |handler| {
                        if (handler.embedFn(handler.ctx, &slot.embed_req, self.aux_embed_vectors)) |res| {
                            if (res.dim == 0 or slot.embed_req.input_count * res.dim > self.aux_embed_vectors.len) {
                                slot.aux_err = .embed_invalid_dim;
                            } else if (slot.tx_buf.len <= HEADER_RESERVE) {
                                slot.aux_err = .tx_overflow;
                            } else if (formatEmbeddingsResponse(
                                &slot.embed_req,
                                self.aux_embed_vectors[0 .. slot.embed_req.input_count * res.dim],
                                res,
                                slot.tx_buf[HEADER_RESERVE..],
                            )) |json_body| {
                                slot.aux_response_len = json_body.len;
                            } else |_| {
                                slot.aux_err = .tx_overflow;
                            }
                        } else |err| {
                            slot.aux_err = if (err == error.BufferTooSmall) .payload_too_large else .embed_failed;
                        }
                    } else {
                        slot.aux_err = .unavailable;
                    }
                },
                .rerank => {
                    if (self.rerank_handler) |handler| {
                        var items_buf: [MAX_RERANK_DOCS]RerankItem = undefined;
                        if (handler.rerankFn(handler.ctx, &slot.rerank_req, &items_buf)) |res| {
                            const n = @min(res.count, MAX_RERANK_DOCS);
                            if (slot.tx_buf.len <= HEADER_RESERVE) {
                                slot.aux_err = .tx_overflow;
                            } else if (formatRerankResponse(
                                &slot.rerank_req,
                                items_buf[0..n],
                                res.prompt_tokens,
                                slot.tx_buf[HEADER_RESERVE..],
                            )) |json_body| {
                                slot.aux_response_len = json_body.len;
                            } else |_| {
                                slot.aux_err = .tx_overflow;
                            }
                        } else |err| {
                            slot.aux_err = if (err == error.BufferTooSmall) .payload_too_large else .rerank_failed;
                        }
                    } else {
                        slot.aux_err = .unavailable;
                    }
                },
                .generate => {},
            }
            const ev = TokenEvent{
                .generation = job.generation,
                .kind = if (slot.aux_err == .none) .finished else .failed,
                .token_count = @intCast(@min(slot.aux_response_len, std.math.maxInt(u32))),
            };
            _ = self.pushSlotControlEvent(slot, ev);
        }
        slot.worker_active.store(false, .release);
        self.wakeNetworkLoop();
    }

    /// Single-slot inference worker loop (backward compatible with M5 `EngineHandler`):
    /// blocks with 0% idle CPU in `worker_kq_fd` (`EVFILT_USER`), drains admitted
    /// `InferenceJob`s from the lock-free `job_ring`, and executes `handler.generateFn`
    /// with zero heap allocation.
    pub fn runWorkerLoop(self: *Server, handler: EngineHandler) void {
        var empty_changes: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};
        var ev_out: [4]std.c.kevent64_s = undefined;

        while (true) {
            // Clear wakeup latch before polling `job_ring` (seq_cst barrier guarantees
            // no lost wakeup between `job_ring.tryPush` and `worker_wakeup_pending`).
            self.worker_wakeup_pending.store(false, .seq_cst);

            while (self.job_ring.tryPop()) |job| {
                if (job.kind != .generate) {
                    self.executeAuxWorkerJob(&job);
                    continue;
                }
                const slot = &self.slots[job.slot_index];
                if (!self.stop_requested.load(.acquire) and !slot.cancelled.load(.acquire)) {
                    self.active_batch_size.store(1, .release);
                    var stream = TokenStream{
                        .server = self,
                        .slot = slot,
                        .generation = job.generation,
                        .defer_terminal = true,
                    };
                    stream.setThinkingBudget(job.thinking_budget_tokens, job.template_dialect, job.starts_in_think);
                    handler.generateFn(handler.ctx, &job, &stream);
                    if (!stream.finished and !stream.isCancelled()) {
                        stream.finish(.stop, stream.prompt_tokens);
                    }
                    self.active_batch_size.store(0, .release);
                    if (stream.deferred_terminal) |term_ev| {
                        if (!stream.isCancelled()) {
                            _ = stream.pushEvent(term_ev);
                        }
                    }
                }
                // Release worker ownership of the slot and wake kqueue so cancelled
                // or keep-alive slots recycle immediately.
                slot.worker_active.store(false, .release);
                self.wakeNetworkLoop();
            }

            if (self.stop_requested.load(.acquire)) return;

            var timeout = nsToTimespec(50 * std.time.ns_per_ms);
            const rc = std.c.kevent64(
                self.worker_kq_fd,
                &empty_changes,
                0,
                &ev_out,
                @intCast(ev_out.len),
                std.c.KEVENT.FLAG.NONE,
                &timeout,
            );
            if (rc < 0 and std.c.errno(rc) != .INTR) return;
        }
    }

    fn enqueueBatchGenerateJob(
        self: *Server,
        handler: *const BatchEngineHandler,
        free_bsid: u16,
        job: *const InferenceJob,
    ) void {
        const conn = &self.slots[job.slot_index];
        if (self.stop_requested.load(.acquire) or conn.cancelled.load(.acquire)) {
            conn.worker_active.store(false, .release);
            self.wakeNetworkLoop();
            return;
        }

        self.batch_slot_streams[free_bsid] = .{
            .server = self,
            .slot = conn,
            .generation = job.generation,
        };
        self.batch_slot_streams[free_bsid].setThinkingBudget(job.thinking_budget_tokens, job.template_dialect, job.starts_in_think);

        const prompt_buf = self.batch_scheduler.slotPromptBuffer(free_bsid);
        const tok_res: TokenizeResult = if (handler.tokenizeWithBoundaryFn) |f|
            f(handler.ctx, job, prompt_buf) catch {
                self.batch_slot_streams[free_bsid].fail("prompt tokenization failed");
                conn.worker_active.store(false, .release);
                self.wakeNetworkLoop();
                return;
            }
        else blk: {
            const prompt_len = handler.tokenizeFn(handler.ctx, job, prompt_buf) catch {
                self.batch_slot_streams[free_bsid].fail("prompt tokenization failed");
                conn.worker_active.store(false, .release);
                self.wakeNetworkLoop();
                return;
            };
            break :blk .{ .prompt_len = prompt_len, .message_boundary_token = null };
        };

        const msg_boundary_tok: ?u32 = if (self.config.message_boundary_cache) blk: {
            if (tok_res.message_boundary_token) |b| {
                if (b > 0 and b < tok_res.prompt_len) break :blk b;
            }
            break :blk null;
        } else null;

        self.batch_scheduler.enqueueInPlace(free_bsid, tok_res.prompt_len, .{
            .request_id = job.request_id,
            .user_tag = job.slot_index,
            .max_tokens = job.max_tokens,
            .temperature = job.temperature,
            .external_rng = job.rng,
            .ignore_eos = job.ignore_eos,
            .eos_token_ids = handler.eos_token_ids[0..handler.eos_token_count],
            .ngram_domain = job.ngram_domain,
            .message_boundary_token = msg_boundary_tok,
        }) catch {
            self.batch_slot_streams[free_bsid].fail("failed to enqueue batch slot");
            conn.worker_active.store(false, .release);
            self.wakeNetworkLoop();
            return;
        };

        self.batch_slot_conns[free_bsid] = job.slot_index;
    }

    /// `C14` iteration-level continuous-batching worker loop:
    /// drains admitted `InferenceJob`s into preallocated `BatchScheduler` slots,
    /// executes fair chunked prefill (`max_prefill_chunk_tokens` + `R8` prefix skip)
    /// and batched `M = B` decode steps advancing all `B` active requests together
    /// per iteration, interleaving SSE chunks to all open client sockets via `kqueue`
    /// `EVFILT_USER` + `EVFILT_WRITE` with zero steady-state heap allocations.
    pub fn runBatchedWorkerLoop(self: *Server, handler: BatchEngineHandler) void {
        var empty_changes: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};
        var ev_out: [4]std.c.kevent64_s = undefined;
        var pending_gen_job: ?InferenceJob = null;

        for (0..batch_sched.MAX_BATCH_SLOTS) |i| {
            self.batch_slot_conns[i] = null;
        }

        const BatchObserverCtx = struct {
            server: *Server,
            handler: *const BatchEngineHandler,

            fn onPrefillDone(ctx_ptr: *anyopaque, slot_id: u16, _: u64, prompt_tokens: u32, prefix_hit_tokens: u32) bool {
                const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                return ctx.server.batch_slot_streams[slot_id].setPromptTokensWithCached(prompt_tokens, prefix_hit_tokens);
            }

            fn onToken(ctx_ptr: *anyopaque, slot_id: u16, _: u64, token_id: u32, _: u32) bool {
                const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                var tok_buf: [MAX_CHUNK_TEXT_BYTES]u8 = undefined;
                const bytes = ctx.handler.detokenizeFn(ctx.handler.ctx, token_id, &tok_buf);
                return ctx.server.batch_slot_streams[slot_id].emitTokenBytes(bytes);
            }

            fn onFinish(
                ctx_ptr: *anyopaque,
                slot_id: u16,
                _: u64,
                reason: batch_sched.FinishReason,
                prompt_tokens: u32,
                _: u32,
            ) void {
                const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                const stream = &ctx.server.batch_slot_streams[slot_id];
                const mapped_reason: FinishReason = switch (reason) {
                    .stop, .none => .stop,
                    .length => .length,
                    .cancelled => .cancelled,
                    .err => .err,
                };
                if (ctx.server.batch_slot_conns[slot_id]) |conn_idx| {
                    ctx.server.batch_slot_conns[slot_id] = null;
                    if (mapped_reason != .cancelled and !stream.finished and !stream.isCancelled()) {
                        stream.finish(mapped_reason, prompt_tokens);
                    }
                    ctx.server.slots[conn_idx].worker_active.store(false, .release);
                    ctx.server.wakeNetworkLoop();
                }
            }

            fn onError(ctx_ptr: *anyopaque, slot_id: u16, _: u64, _: batch_sched.BackendError) void {
                const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                const stream = &ctx.server.batch_slot_streams[slot_id];
                if (ctx.server.batch_slot_conns[slot_id]) |conn_idx| {
                    ctx.server.batch_slot_conns[slot_id] = null;
                    if (!stream.finished and !stream.isCancelled()) {
                        stream.fail("batched inference step failed");
                    }
                    ctx.server.slots[conn_idx].worker_active.store(false, .release);
                    ctx.server.wakeNetworkLoop();
                }
            }
        };

        var obs_ctx = BatchObserverCtx{
            .server = self,
            .handler = &handler,
        };
        const observer = batch_sched.StepObserver{
            .ctx = &obs_ctx,
            .onPrefillDoneFn = BatchObserverCtx.onPrefillDone,
            .onTokenFn = BatchObserverCtx.onToken,
            .onFinishFn = BatchObserverCtx.onFinish,
            .onErrorFn = BatchObserverCtx.onError,
        };

        const max_b = self.batch_scheduler.maxBatchSize();

        while (true) {
            self.worker_wakeup_pending.store(false, .seq_cst);

            // 1. Cancel any active batch slots whose TCP client disconnected or on shutdown.
            const stopping = self.stop_requested.load(.acquire);
            for (0..max_b) |i| {
                const conn_idx = self.batch_slot_conns[i] orelse continue;
                const conn = &self.slots[conn_idx];
                if (stopping or conn.cancelled.load(.acquire)) {
                    _ = self.batch_scheduler.cancelSlot(@intCast(i), handler.backend, observer);
                    if (self.batch_slot_conns[i] != null) {
                        self.batch_slot_conns[i] = null;
                        conn.worker_active.store(false, .release);
                        self.wakeNetworkLoop();
                    }
                }
            }
            if (pending_gen_job) |pj| {
                const pconn = &self.slots[pj.slot_index];
                if (stopping or pconn.cancelled.load(.acquire)) {
                    pconn.worker_active.store(false, .release);
                    self.wakeNetworkLoop();
                    pending_gen_job = null;
                }
            }

            // 2. Drain newly admitted jobs into all available preallocated batch slots
            //    and execute any `/v1/embeddings` / `/v1/rerank` jobs on the worker thread.
            if (pending_gen_job) |pj| {
                if (self.batch_scheduler.findFreeSlot()) |free_bsid| {
                    pending_gen_job = null;
                    self.enqueueBatchGenerateJob(&handler, free_bsid, &pj);
                }
            }
            while (pending_gen_job == null) {
                const job = self.job_ring.tryPop() orelse break;
                if (job.kind != .generate) {
                    self.executeAuxWorkerJob(&job);
                    continue;
                }
                if (self.batch_scheduler.findFreeSlot()) |free_bsid| {
                    self.enqueueBatchGenerateJob(&handler, free_bsid, &job);
                } else {
                    pending_gen_job = job;
                    break;
                }
            }

            // 3. On shutdown, release any remaining queued jobs cleanly before returning.
            if (self.stop_requested.load(.acquire)) {
                if (pending_gen_job) |pj| {
                    self.slots[pj.slot_index].worker_active.store(false, .release);
                    self.wakeNetworkLoop();
                    pending_gen_job = null;
                }
                while (self.job_ring.tryPop()) |job| {
                    self.slots[job.slot_index].worker_active.store(false, .release);
                    self.wakeNetworkLoop();
                }
                self.publishBatchTelemetry();
                return;
            }

            // 4. Advance all active slots together in ONE iteration-level batch step!
            if (self.batch_scheduler.activeSlotCount() > 0) {
                self.publishBatchTelemetry();
                _ = self.batch_scheduler.step(handler.backend, observer);
                self.publishBatchTelemetry();
                continue;
            }

            // 5. Idle: publish 0 active batch size and wait with 0% CPU in `worker_kq_fd`.
            self.publishBatchTelemetry();
            if (self.stop_requested.load(.acquire)) return;

            var timeout = nsToTimespec(50 * std.time.ns_per_ms);
            const rc = std.c.kevent64(
                self.worker_kq_fd,
                &empty_changes,
                0,
                &ev_out,
                @intCast(ev_out.len),
                std.c.KEVENT.FLAG.NONE,
                &timeout,
            );
            if (rc < 0 and std.c.errno(rc) != .INTR) return;
        }
    }

    /// Runs the `kqueue` event loop until `requestStop()` is called.
    pub fn serveLoop(self: *Server) Error!void {
        while (!self.stop_requested.load(.acquire)) {
            _ = try self.runOnce(50 * std.time.ns_per_ms);
        }
        // Final drain pass to reclaim any newly cancelled slots.
        self.drainAllSlots();
    }

    /// Executes one `kevent64` pump (up to `timeout_ns`; `null` blocks until
    /// an event arrives). Returns the number of kernel events processed.
    pub fn runOnce(self: *Server, timeout_ns: ?u64) Error!usize {
        // Clear coalesced wakeup flag before draining all token rings so any
        // concurrent worker push either becomes visible now or triggers EVFILT_USER.
        self.wakeup_pending.store(false, .seq_cst);
        self.drainAllSlots();

        const now_before = monotonicNowNs();
        self.sweepConnectionTimeouts(now_before);

        var eff_timeout_ns = timeout_ns;
        if (self.nextConnectionDeadlineNs(now_before)) |rem_ns| {
            eff_timeout_ns = if (eff_timeout_ns) |cur| @min(cur, rem_ns) else rem_ns;
        }

        var empty_changes: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};
        var ts: std.c.timespec = undefined;
        const ts_ptr: ?*const std.c.timespec = if (eff_timeout_ns) |ns| blk: {
            ts = nsToTimespec(ns);
            break :blk &ts;
        } else null;

        const nev = std.c.kevent64(
            self.kq_fd,
            &empty_changes,
            0,
            self.events.ptr,
            @intCast(self.events.len),
            std.c.KEVENT.FLAG.NONE,
            ts_ptr,
        );
        if (nev < 0) {
            if (std.c.errno(nev) == .INTR) return 0;
            return error.KeventFailed;
        }

        const count: usize = @intCast(nev);
        var need_ring_drain = false;
        for (self.events[0..count]) |ev| {
            if (ev.udata == UDATA_LISTEN) {
                if (self.tls_listener) |*tl| {
                    self.acceptPendingTlsConnections(tl);
                } else {
                    self.acceptPendingConnectionsOn(self.listen_fd, true);
                }
            } else if (ev.udata == UDATA_UNIX_LISTEN) {
                self.acceptPendingConnectionsOn(self.unix_listen_fd, false);
            } else if (ev.udata == UDATA_WAKEUP) {
                need_ring_drain = true;
            } else if (ev.udata < self.slots.len) {
                const slot = &self.slots[@intCast(ev.udata)];
                if (slot.state == .free or slot.fd < 0) continue;
                if (@as(u64, @intCast(slot.fd)) != ev.ident) continue;

                if (ev.filter == std.c.EVFILT.READ) {
                    self.handleReadable(slot, ev.flags);
                } else if (ev.filter == std.c.EVFILT.WRITE) {
                    self.handleWritable(slot, ev.flags);
                }
            }
        }

        if (need_ring_drain) {
            self.wakeup_pending.store(false, .seq_cst);
            self.drainAllSlots();
        }
        self.sweepConnectionTimeouts(monotonicNowNs());
        return count;
    }

    fn findFreeSlot(self: *Server) ?*ConnectionSlot {
        for (self.slots) |*slot| {
            if (slot.state == .free and !slot.worker_active.load(.acquire)) {
                return slot;
            }
        }
        return null;
    }

    fn countActiveConnsFromPeer(self: *const Server, peer_ipv4: [4]u8) usize {
        var count: usize = 0;
        for (self.slots) |*slot| {
            if (slot.state != .free) {
                if (slot.peer_ipv4) |p| {
                    if (std.mem.eql(u8, &p, &peer_ipv4)) count += 1;
                }
            }
        }
        return count;
    }

    fn rejectClientWith503(self: *Server, client_fd: std.c.fd_t) void {
        _ = self.rejected_503_count.fetchAdd(1, .monotonic);
        _ = std.c.send(client_fd, STATIC_503_RESPONSE.ptr, STATIC_503_RESPONSE.len, 0);
        _ = std.c.shutdown(client_fd, std.c.SHUT.WR);
        var drain_sink: [512]u8 = undefined;
        _ = std.c.recv(client_fd, &drain_sink, drain_sink.len, 0);
        _ = std.c.close(client_fd);
    }

    fn admitAcceptedClientFd(self: *Server, client_fd: std.c.fd_t, is_network_tcp: bool, peer_ipv4: ?[4]u8) void {
        if (peer_ipv4) |p| {
            if (self.shouldRejectPeerLimit(p)) {
                access_log.logRejected503(&self.config, peer_ipv4, is_network_tcp, "peer_limit");
                self.rejectClientWith503(client_fd);
                return;
            }
        }
        const slot = self.findFreeSlot() orelse {
            // Connection pool completely saturated: best-effort zero-alloc 503 + graceful half-close.
            access_log.logRejected503(&self.config, peer_ipv4, is_network_tcp, "pool_full");
            self.rejectClientWith503(client_fd);
            return;
        };

        slot.resetForConnection(client_fd, is_network_tcp, peer_ipv4);
        _ = self.active_conns.fetchAdd(1, .acq_rel);

        const reg = [1]std.c.kevent64_s{.{
            .ident = @intCast(client_fd),
            .filter = std.c.EVFILT.READ,
            .flags = std.c.EV.ADD | std.c.EV.ENABLE,
            .fflags = 0,
            .data = 0,
            .udata = slot.index,
            .ext = .{ 0, 0 },
        }};
        var empty: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};
        const rc = std.c.kevent64(self.kq_fd, &reg, 1, &empty, 0, std.c.KEVENT.FLAG.NONE, null);
        if (rc < 0) {
            self.closeSlotSocketAndRelease(slot, false);
            return;
        }
        slot.read_armed = true;
    }

    fn acceptPendingTlsConnections(self: *Server, tl: *tls_mod.TlsListener) void {
        while (true) {
            const accepted = (tl.popAccepted() catch return) orelse return;
            // Accepted TLS bridge fd is already an AF_UNIX SOCK_STREAM socketpair with
            // FD_CLOEXEC, O_NONBLOCK, and SO_NOSIGPIPE configured by `apple_bridge.m`;
            // do NOT apply TCP_NODELAY to it. TLS clients arrive over TCP so Host validation applies.
            self.admitAcceptedClientFd(accepted.fd, true, accepted.peer_ipv4);
        }
    }

    fn acceptPendingConnectionsOn(self: *Server, listen_fd: std.c.fd_t, is_tcp: bool) void {
        if (listen_fd < 0) return;
        while (true) {
            var peer_addr: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
            var peer_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
            const client_fd = if (is_tcp)
                std.c.accept(listen_fd, @ptrCast(&peer_addr), &peer_len)
            else
                std.c.accept(listen_fd, null, null);
            if (client_fd < 0) {
                const err = std.c.errno(client_fd);
                if (err == .INTR) continue;
                return;
            }

            // Configure non-blocking + SO_NOSIGPIPE (+ TCP_NODELAY on IPv4 TCP sockets) immediately.
            setCloexec(client_fd) catch {
                _ = std.c.close(client_fd);
                continue;
            };
            setNonBlocking(client_fd) catch {
                _ = std.c.close(client_fd);
                continue;
            };
            setSockOptInt(client_fd, std.c.SOL.SOCKET, std.c.SO.NOSIGPIPE, 1) catch {
                _ = std.c.close(client_fd);
                continue;
            };
            if (is_tcp) {
                setSockOptInt(client_fd, std.c.IPPROTO.TCP, std.c.TCP.NODELAY, 1) catch {
                    _ = std.c.close(client_fd);
                    continue;
                };
            }

            const peer_ipv4: ?[4]u8 = if (is_tcp and peer_len >= @sizeOf(std.c.sockaddr.in))
                @bitCast(peer_addr.addr)
            else
                null;
            self.admitAcceptedClientFd(client_fd, is_tcp, peer_ipv4);
        }
    }

    fn setReadInterest(self: *Server, slot: *ConnectionSlot, enable: bool) void {
        if (slot.fd < 0 or slot.read_armed == enable) return;
        const flags: u16 = if (enable) std.c.EV.ENABLE else std.c.EV.DISABLE;
        const change = [1]std.c.kevent64_s{.{
            .ident = @intCast(slot.fd),
            .filter = std.c.EVFILT.READ,
            .flags = flags,
            .fflags = 0,
            .data = 0,
            .udata = slot.index,
            .ext = .{ 0, 0 },
        }};
        var empty: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};
        _ = std.c.kevent64(self.kq_fd, &change, 1, &empty, 0, std.c.KEVENT.FLAG.NONE, null);
        slot.read_armed = enable;
    }

    fn effectiveReadTimeoutMs(self: *const Server, slot: *const ConnectionSlot) u32 {
        const body_ms = self.config.http_read_timeout_ms;
        if (body_ms == 0) return 0;
        if (slot.headers_received) return body_ms;
        const hdr_ms = self.config.header_read_timeout_ms;
        return if (hdr_ms > 0) @min(hdr_ms, body_ms) else body_ms;
    }

    fn nextConnectionDeadlineNs(self: *const Server, now_ns: u64) ?u64 {
        const idle_ms = self.config.keepalive_idle_timeout_ms;
        var min_rem: ?u64 = null;
        for (self.slots) |*slot| {
            if (slot.state != .reading_request) continue;
            const read_ms = self.effectiveReadTimeoutMs(slot);
            const deadline_ns: ?u64 = if (slot.read_start_ns > 0 and read_ms > 0)
                slot.read_start_ns + @as(u64, read_ms) * std.time.ns_per_ms
            else if (slot.read_start_ns == 0 and slot.has_completed_request and idle_ms > 0)
                slot.last_activity_ns + @as(u64, idle_ms) * std.time.ns_per_ms
            else
                null;
            if (deadline_ns) |dl| {
                const rem = dl -| now_ns;
                min_rem = if (min_rem) |prev| @min(prev, rem) else rem;
            }
        }
        return min_rem;
    }

    fn sweepConnectionTimeouts(self: *Server, now_ns: u64) void {
        const idle_ms = self.config.keepalive_idle_timeout_ms;
        for (self.slots) |*slot| {
            if (slot.state != .reading_request) continue;
            const read_ms = self.effectiveReadTimeoutMs(slot);
            if (slot.read_start_ns > 0 and read_ms > 0) {
                if ((now_ns -| slot.read_start_ns) >= @as(u64, read_ms) * std.time.ns_per_ms) {
                    slot.keep_alive = false;
                    self.sendErrorResponse(
                        slot,
                        408,
                        "Request Timeout",
                        null,
                        "request read timed out",
                        "invalid_request_error",
                        "request_timeout",
                    );
                }
            } else if (slot.read_start_ns == 0 and slot.has_completed_request and idle_ms > 0) {
                if ((now_ns -| slot.last_activity_ns) >= @as(u64, idle_ms) * std.time.ns_per_ms) {
                    self.closeSlotSocketAndRelease(slot, false);
                }
            }
        }
    }

    pub fn handleReadable(self: *Server, slot: *ConnectionSlot, ev_flags: u16) void {
        switch (slot.state) {
            .reading_request => {
                var eof_seen = slot.rx_eof_seen or ((ev_flags & std.c.EV.EOF) != 0);
                while (slot.rx_len < slot.rx_buf.len) {
                    const avail = slot.rx_buf[slot.rx_len..];
                    const n = std.c.recv(slot.fd, avail.ptr, avail.len, 0);
                    if (n > 0) {
                        const now = monotonicNowNs();
                        if (slot.read_start_ns == 0) slot.read_start_ns = now;
                        slot.last_activity_ns = now;
                        slot.rx_len += @intCast(n);
                    } else if (n == 0) {
                        eof_seen = true;
                        break;
                    } else {
                        const err = std.c.errno(n);
                        if (err == .INTR) continue;
                        if (err == .AGAIN) break;
                        self.closeSlotSocketAndRelease(slot, true);
                        return;
                    }
                }
                if (eof_seen) slot.rx_eof_seen = true;

                self.tryDispatchHttpRequest(slot, slot.rx_eof_seen);
            },
            .streaming_active => {
                // Detect mid-stream client disconnect immediately via EV_EOF or recv == 0.
                var discard: [64]u8 = undefined;
                const n = std.c.recv(slot.fd, &discard, discard.len, 0);
                if (n == 0 or (ev_flags & (std.c.EV.EOF | std.c.EV.ERROR)) != 0) {
                    self.closeSlotSocketAndRelease(slot, true);
                    return;
                }
                if (n < 0) {
                    const err = std.c.errno(n);
                    if (err != .AGAIN and err != .INTR) {
                        self.closeSlotSocketAndRelease(slot, true);
                    }
                }
            },
            .draining_response => {
                if ((ev_flags & std.c.EV.ERROR) != 0) {
                    self.closeSlotSocketAndRelease(slot, true);
                }
            },
            .free, .waiting_worker_cancel, .draining_worker => {},
        }
    }

    pub fn handleWritable(self: *Server, slot: *ConnectionSlot, ev_flags: u16) void {
        if ((ev_flags & std.c.EV.ERROR) != 0) {
            self.closeSlotSocketAndRelease(slot, true);
            return;
        }
        if (!self.flushTx(slot)) return;
        if (slot.state == .streaming_active) {
            self.drainSlotTokens(slot);
        } else if (slot.state == .draining_response and slot.pendingTxLen() == 0) {
            self.finishHttpExchange(slot);
        } else if (slot.state == .reading_request and slot.pendingTxLen() == 0 and slot.rx_len > 0) {
            self.tryDispatchHttpRequest(slot, slot.rx_eof_seen);
        }
    }

    fn checkApiKeyHeaders(self: *const Server, hdr: *const HttpHeadersResult) bool {
        if (self.api_key_len == 0) return true;
        const expected = self.api_key_buf[0..self.api_key_len];
        if (hdr.authorization_bearer) |b| {
            if (constantTimeEql(b, expected)) return true;
        }
        if (hdr.x_api_key) |k| {
            if (constantTimeEql(k, expected)) return true;
        }
        return false;
    }

    fn tryDispatchHttpRequest(self: *Server, slot: *ConnectionSlot, eof_seen: bool) void {
        const hdr = parseHttpHeaders(slot.rx_buf[0..slot.rx_len]) catch |err| switch (err) {
            error.Incomplete => {
                if (slot.rx_len >= slot.rx_buf.len) {
                    slot.keep_alive = false;
                    self.sendErrorResponse(slot, 413, "Payload Too Large", null, "request headers exceed preallocated slot buffer", "invalid_request_error", "payload_too_large");
                } else if (eof_seen) {
                    const was_abort = (slot.rx_len > 0) or !slot.has_completed_request;
                    self.closeSlotSocketAndRelease(slot, was_abort);
                }
                return;
            },
            error.BadRequest => {
                slot.keep_alive = false;
                self.sendErrorResponse(slot, 400, "Bad Request", null, "malformed HTTP/1.1 request", "invalid_request_error", "bad_request");
                return;
            },
            error.PayloadTooLarge => {
                slot.keep_alive = false;
                self.sendErrorResponse(slot, 413, "Payload Too Large", null, "request exceeds preallocated slot buffer", "invalid_request_error", "payload_too_large");
                return;
            },
            error.ExpectationFailed => {
                slot.keep_alive = false;
                self.sendErrorResponse(slot, 417, "Expectation Failed", null, "unsupported Expect header value", "invalid_request_error", "expectation_failed");
                return;
            },
        };

        slot.headers_received = true;
        slot.keep_alive = !hdr.connection_close;
        slot.recordRequestForLog(hdr.method, hdr.path, if (slot.read_start_ns > 0) slot.read_start_ns else monotonicNowNs());

        // Validate `Host` header against DNS rebinding on TCP sockets when `api_key` is unset (`F2`).
        if (self.api_key_len == 0 and !self.config.allow_any_host and slot.is_network_tcp) {
            const raw_host = hdr.host orelse {
                slot.keep_alive = false;
                self.sendErrorResponse(slot, 400, "Bad Request", null, "missing Host header", "invalid_request_error", "bad_request");
                return;
            };
            switch (validateHostHeader(raw_host, self.config.host)) {
                .ok => {},
                .bad_request => {
                    slot.keep_alive = false;
                    self.sendErrorResponse(slot, 400, "Bad Request", null, "invalid Host header", "invalid_request_error", "bad_request");
                    return;
                },
                .forbidden => {
                    slot.keep_alive = false;
                    self.sendErrorResponse(slot, 403, "Forbidden", null, "Host header rejected", "invalid_request_error", "forbidden_host");
                    return;
                },
            }
        }

        const route_path = hdr.path;
        const norm_path = normalizeApiPath(route_path);
        const is_preflight = (hdr.method == .options and isKnownRoute(route_path, norm_path));
        const is_health = std.mem.eql(u8, route_path, "/health");

        // Early `--api-key` validation (`L3`) as soon as `\r\n\r\n` arrives, BEFORE `100 Continue`
        // and BEFORE buffering multi-MB request bodies.
        if (self.api_key_len > 0 and !is_preflight and !is_health) {
            if (!self.checkApiKeyHeaders(&hdr)) {
                slot.keep_alive = false;
                self.sendErrorResponse(
                    slot,
                    401,
                    "Unauthorized",
                    null,
                    "invalid or missing API key",
                    "authentication_error",
                    "invalid_api_key",
                );
                return;
            }
        }

        // Reject oversized Content-Length BEFORE emitting `100 Continue` so clients are never invited to upload a body we will reject with 413.
        const max_inline = slot.rx_buf.len - hdr.header_end;
        if (hdr.content_length) |cl| {
            if (cl > max_inline) {
                slot.keep_alive = false;
                self.sendErrorResponse(slot, 413, "Payload Too Large", null, "request body exceeds preallocated slot buffer", "invalid_request_error", "payload_too_large");
                return;
            }
        }

        // Support curl's `Expect: 100-continue` immediately so large POST bodies never stall (`L3` checked send).
        if (hdr.expect_continue and !slot.sent_continue) {
            slot.sent_continue = true;
            var sent: usize = 0;
            while (sent < STATIC_100_CONTINUE.len) {
                const n = std.c.send(slot.fd, STATIC_100_CONTINUE[sent..].ptr, STATIC_100_CONTINUE.len - sent, 0);
                if (n > 0) {
                    sent += @intCast(n);
                } else if (n < 0) {
                    const err = std.c.errno(n);
                    if (err == .INTR) continue;
                    if (err == .AGAIN) {
                        slot.appendTx(STATIC_100_CONTINUE[sent..]) catch {
                            self.closeSlotSocketAndRelease(slot, true);
                            return;
                        };
                        self.setWriteInterest(slot, true);
                        break;
                    }
                    self.closeSlotSocketAndRelease(slot, true);
                    return;
                } else {
                    self.closeSlotSocketAndRelease(slot, true);
                    return;
                }
            }
        }

        if (slot.pendingTxLen() > 0) return;

        // Wait until the full request body (if any) has arrived.
        var body: []const u8 = "";
        slot.rx_consumed_len = hdr.header_end;
        if (hdr.chunked) {
            const decoded = decodeChunkedInPlace(slot.rx_buf[hdr.header_end..slot.rx_len], max_inline) catch |err| switch (err) {
                error.BadRequest => {
                    slot.keep_alive = false;
                    self.sendErrorResponse(slot, 400, "Bad Request", null, "malformed chunked request body", "invalid_request_error", "bad_request");
                    return;
                },
                error.PayloadTooLarge => {
                    slot.keep_alive = false;
                    self.sendErrorResponse(slot, 413, "Payload Too Large", null, "chunked body exceeds preallocated slot buffer", "invalid_request_error", "payload_too_large");
                    return;
                },
            };
            switch (decoded) {
                .incomplete => {
                    if (slot.rx_len >= slot.rx_buf.len) {
                        slot.keep_alive = false;
                        self.sendErrorResponse(slot, 413, "Payload Too Large", null, "chunked body exceeds preallocated slot buffer", "invalid_request_error", "payload_too_large");
                    } else if (eof_seen) {
                        slot.keep_alive = false;
                        self.sendErrorResponse(slot, 400, "Bad Request", null, "truncated chunked request body", "invalid_request_error", "bad_request");
                    }
                    return;
                },
                .complete => |cd| {
                    body = slot.rx_buf[hdr.header_end .. hdr.header_end + cd.decoded_len];
                    slot.rx_consumed_len = hdr.header_end + cd.consumed_len;
                },
            }
        } else if (hdr.content_length) |cl| {
            const total_needed = hdr.header_end + cl;
            if (slot.rx_len < total_needed) {
                if (eof_seen) {
                    slot.keep_alive = false;
                    self.sendErrorResponse(slot, 400, "Bad Request", null, "truncated HTTP request body", "invalid_request_error", "bad_request");
                }
                return;
            }
            body = slot.rx_buf[hdr.header_end..total_needed];
            slot.rx_consumed_len = total_needed;
        }

        if (slot.pendingTxLen() > 0) return;

        // Handle CORS preflight (`OPTIONS`) BEFORE `--api-key` authentication on known routes (`C29`).
        if (is_preflight) {
            self.handleOptionsPreflight(slot);
            return;
        }

        // Route dispatch.
        if (is_health) {
            if (hdr.method != .get) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "GET", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            self.handleHealth(slot);
            return;
        }

        // Constant-time `--api-key` defense-in-depth check.
        if (!self.checkApiKeyHeaders(&hdr)) {
            self.sendErrorResponse(
                slot,
                401,
                "Unauthorized",
                null,
                "invalid or missing API key",
                "authentication_error",
                "invalid_api_key",
            );
            return;
        }

        if (std.mem.eql(u8, norm_path, "/models")) {
            if (hdr.method != .get) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "GET", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            self.handleModels(slot, hdr.query);
            return;
        }
        if (std.mem.startsWith(u8, norm_path, "/models/")) {
            const raw_id = norm_path["/models/".len..];
            if (raw_id.len == 0) {
                self.sendErrorResponse(slot, 404, "Not Found", null, "model not found", "invalid_request_error", "model_not_found");
                return;
            }
            if (hdr.method != .get) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "GET", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            self.handleModelById(slot, raw_id);
            return;
        }
        if (std.mem.eql(u8, norm_path, "/ngram-packs")) {
            if (hdr.method != .get) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "GET", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            self.handleNgramPacks(slot);
            return;
        }
        if (std.mem.eql(u8, norm_path, "/ngram-packs/select")) {
            if (hdr.method != .post) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "POST", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            self.handleNgramPacksSelect(slot, body);
            return;
        }
        if (std.mem.eql(u8, norm_path, "/embeddings")) {
            if (hdr.method != .post) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "POST", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            self.handleEmbeddings(slot, body);
            return;
        }
        if (std.mem.eql(u8, norm_path, "/rerank")) {
            if (hdr.method != .post) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "POST", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            self.handleRerank(slot, body);
            return;
        }
        if (std.mem.eql(u8, norm_path, "/messages/count_tokens")) {
            if (hdr.method != .post) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "POST", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            if (!self.validateAnthropicHeaders(slot, &hdr)) return;
            self.handleMessagesCountTokens(slot, body);
            return;
        }
        if (std.mem.eql(u8, norm_path, "/responses/input_tokens")) {
            if (hdr.method != .post) {
                self.sendErrorResponse(slot, 405, "Method Not Allowed", "POST", "method not allowed", "invalid_request_error", "method_not_allowed");
                return;
            }
            self.handleResponsesInputTokens(slot, body);
            return;
        }

        // Stateful `/v1/responses/{id}`, `/v1/responses/{id}/cancel`, and `/v1/responses/{id}/input_items` (`C18`/`C29`).
        if (std.mem.startsWith(u8, norm_path, "/responses/")) {
            const rest = norm_path["/responses/".len..];
            if (std.mem.endsWith(u8, rest, "/cancel")) {
                const resp_id = rest[0 .. rest.len - "/cancel".len];
                if (resp_id.len == 0 or std.mem.indexOfScalar(u8, resp_id, '/') != null) {
                    self.sendErrorResponse(slot, 404, "Not Found", null, "endpoint not found", "invalid_request_error", "not_found");
                    return;
                }
                if (hdr.method != .post) {
                    self.sendErrorResponse(slot, 405, "Method Not Allowed", "POST", "method not allowed", "invalid_request_error", "method_not_allowed");
                    return;
                }
                self.handleResponseCancel(slot, resp_id);
                return;
            }
            if (std.mem.endsWith(u8, rest, "/input_items")) {
                const resp_id = rest[0 .. rest.len - "/input_items".len];
                if (resp_id.len == 0 or std.mem.indexOfScalar(u8, resp_id, '/') != null) {
                    self.sendErrorResponse(slot, 404, "Not Found", null, "endpoint not found", "invalid_request_error", "not_found");
                    return;
                }
                if (hdr.method != .get) {
                    self.sendErrorResponse(slot, 405, "Method Not Allowed", "GET", "method not allowed", "invalid_request_error", "method_not_allowed");
                    return;
                }
                self.handleResponseInputItems(slot, resp_id, hdr.query);
                return;
            }
            if (rest.len > 0 and std.mem.indexOfScalar(u8, rest, '/') == null) {
                switch (hdr.method) {
                    .get => self.handleResponseGet(slot, rest),
                    .delete => self.handleResponseDelete(slot, rest),
                    else => self.sendErrorResponse(slot, 405, "Method Not Allowed", "GET, DELETE", "method not allowed", "invalid_request_error", "method_not_allowed"),
                }
                return;
            }
        }

        const endpoint: Endpoint = if (std.mem.eql(u8, norm_path, "/chat/completions"))
            .chat_completions
        else if (std.mem.eql(u8, norm_path, "/completions"))
            .completions
        else if (std.mem.eql(u8, norm_path, "/responses"))
            .responses
        else if (std.mem.eql(u8, norm_path, "/messages"))
            .messages
        else {
            self.sendErrorResponse(slot, 404, "Not Found", null, "endpoint not found", "invalid_request_error", "not_found");
            return;
        };

        if (hdr.method != .post) {
            self.sendErrorResponse(slot, 405, "Method Not Allowed", "POST", "method not allowed", "invalid_request_error", "method_not_allowed");
            return;
        }
        if (endpoint == .messages and !self.validateAnthropicHeaders(slot, &hdr)) return;

        self.admitInferenceRequest(slot, endpoint, body);
    }

    // Internal kqueue helpers exposed to sibling modules via `internal`.
    const wakeNetworkLoop = internal.wakeNetworkLoop;
    const wakeWorkerLoop = internal.wakeWorkerLoop;
    const releaseRequestCount = internal.releaseRequestCount;
    const setWriteInterest = internal.setWriteInterest;
    const finishHttpExchange = internal.finishHttpExchange;
    const completeKeepAliveRecycle = internal.completeKeepAliveRecycle;
    pub const closeSlotSocketAndRelease = internal.closeSlotSocketAndRelease;
    const flushTx = internal.flushTx;
    const shouldRejectPeerLimit = internal.shouldRejectPeerLimit;

    // Protocol & SSE/JSON codec methods implemented in `codecs_sse.zig`.
    const admitInferenceRequest = codecs_sse.admitInferenceRequest;
    const drainAllSlots = codecs_sse.drainAllSlots;
    const drainSlotTokens = codecs_sse.drainSlotTokens;
    const handleEmbeddings = codecs_sse.handleEmbeddings;
    const handleHealth = codecs_sse.handleHealth;
    const handleMessagesCountTokens = codecs_sse.handleMessagesCountTokens;
    const handleModelById = codecs_sse.handleModelById;
    const handleModels = codecs_sse.handleModels;
    const handleNgramPacks = codecs_sse.handleNgramPacks;
    const handleNgramPacksSelect = codecs_sse.handleNgramPacksSelect;
    const handleOptionsPreflight = codecs_sse.handleOptionsPreflight;
    const handleRerank = codecs_sse.handleRerank;
    const handleResponseCancel = codecs_sse.handleResponseCancel;
    const handleResponseDelete = codecs_sse.handleResponseDelete;
    const handleResponseGet = codecs_sse.handleResponseGet;
    const handleResponseInputItems = codecs_sse.handleResponseInputItems;
    const handleResponsesInputTokens = codecs_sse.handleResponsesInputTokens;
    const sendErrorResponse = codecs_sse.sendErrorResponse;
    const validateAnthropicHeaders = codecs_sse.validateAnthropicHeaders;
};

pub const internal = struct {
    pub fn wakeNetworkLoop(self: *Server) void {
        if (!self.wakeup_pending.swap(true, .seq_cst)) {
            if (self.kq_fd >= 0) {
                triggerUserWakeup(self.kq_fd, USER_IDENT_WAKEUP, UDATA_WAKEUP);
            }
        }
    }

    pub fn wakeWorkerLoop(self: *Server) void {
        if (!self.worker_wakeup_pending.swap(true, .seq_cst)) {
            if (self.worker_kq_fd >= 0) {
                triggerUserWakeup(self.worker_kq_fd, WORKER_IDENT_WAKEUP, WORKER_IDENT_WAKEUP);
            }
        }
    }

    pub fn shouldRejectPeerLimit(self: *const Server, peer_ipv4: [4]u8) bool {
        if (isLoopbackIpv4(peer_ipv4)) return false;
        if (self.config.max_conns_per_peer == 0) return false;
        return self.countActiveConnsFromPeer(peer_ipv4) >= self.config.max_conns_per_peer;
    }

    pub fn setWriteInterest(self: *Server, slot: *ConnectionSlot, enable: bool) void {
        if (slot.fd < 0 or slot.write_armed == enable) return;
        const flags: u16 = if (enable)
            (std.c.EV.ADD | std.c.EV.ENABLE)
        else
            std.c.EV.DELETE;
        const change = [1]std.c.kevent64_s{.{
            .ident = @intCast(slot.fd),
            .filter = std.c.EVFILT.WRITE,
            .flags = flags,
            .fflags = 0,
            .data = 0,
            .udata = slot.index,
            .ext = .{ 0, 0 },
        }};
        var empty: [1]std.c.kevent64_s = .{std.mem.zeroes(std.c.kevent64_s)};
        _ = std.c.kevent64(self.kq_fd, &change, 1, &empty, 0, std.c.KEVENT.FLAG.NONE, null);
        slot.write_armed = enable;
    }

    pub fn releaseRequestCount(self: *Server, slot: *ConnectionSlot) void {
        if (slot.request_counted) {
            slot.request_counted = false;
            _ = self.active_requests.fetchSub(1, .acq_rel);
        }
    }

    pub fn finishHttpExchange(self: *Server, slot: *ConnectionSlot) void {
        if (!slot.keep_alive or slot.fd < 0) {
            self.closeSlotSocketAndRelease(slot, false);
            return;
        }
        if (slot.worker_active.load(.acquire)) {
            // Worker is still unwinding its turn (e.g. early `stop`-sequence completion):
            // park keep-alive recycling until worker clears `worker_active` (`F6`).
            self.setWriteInterest(slot, false);
            self.setReadInterest(slot, false);
            slot.state = .draining_worker;
            return;
        }
        self.completeKeepAliveRecycle(slot);
    }

    pub fn completeKeepAliveRecycle(self: *Server, slot: *ConnectionSlot) void {
        if (!slot.keep_alive or slot.fd < 0) {
            self.closeSlotSocketAndRelease(slot, false);
            return;
        }
        if (slot.worker_active.load(.acquire)) {
            self.setWriteInterest(slot, false);
            self.setReadInterest(slot, false);
            slot.state = .draining_worker;
            return;
        }
        const rem = slot.rx_len -| slot.rx_consumed_len;
        if (rem > 0 and slot.rx_consumed_len > 0) {
            std.mem.copyForwards(
                u8,
                slot.rx_buf[0..rem],
                slot.rx_buf[slot.rx_consumed_len..slot.rx_len],
            );
        }
        self.setWriteInterest(slot, false);
        self.setReadInterest(slot, true);
        slot.resetForNextKeepAliveRequest(rem, monotonicNowNs());
        if (rem > 0) {
            self.tryDispatchHttpRequest(slot, slot.rx_eof_seen);
        }
    }

    pub fn closeSlotSocketAndRelease(self: *Server, slot: *ConnectionSlot, was_client_abort: bool) void {
        if (slot.fd >= 0) {
            _ = std.c.close(slot.fd);
            slot.fd = -1;
            slot.read_armed = false;
            slot.write_armed = false;
            _ = self.active_conns.fetchSub(1, .acq_rel);
        }

        const had_active_job = (slot.state == .streaming_active or slot.state == .waiting_worker_cancel);
        if (was_client_abort and had_active_job) {
            if (!slot.cancelled.swap(true, .acq_rel)) {
                _ = self.cancelled_count.fetchAdd(1, .monotonic);
            }
            if (!slot.log_emitted) {
                slot.log_emitted = true;
                access_log.logClientAbort(&self.config, slot, monotonicNowNs());
            }
        }

        if (slot.worker_active.load(.acquire)) {
            slot.cancelled.store(true, .release);
            slot.state = .waiting_worker_cancel;
            self.wakeWorkerLoop();
            return;
        }

        if (slot.stateful_resp_slot_idx) |r_idx| {
            if (r_idx < self.response_store.len and
                self.response_store[r_idx].occupied and
                self.response_store[r_idx].request_id == slot.request_id and
                self.response_store[r_idx].status == .in_progress)
            {
                if (!slot.sse_headers_sent) {
                    codecs_sse.rollbackStatefulResponseSlot(self, slot);
                } else {
                    codecs_sse.finalizeStatefulResponseRecord(self, slot, .cancelled, .none);
                }
            }
            slot.stateful_resp_slot_idx = null;
        }

        self.releaseRequestCount(slot);
        while (slot.token_ring.tryPop() != null) {}
        slot.peer_ipv4 = null;
        slot.state = .free;
    }

    /// Flushes queued `tx_buf` bytes to `slot.fd` using non-blocking `send`.
    /// Returns `false` if the socket broke and the slot was closed/cancelled.
    pub fn flushTx(self: *Server, slot: *ConnectionSlot) bool {
        while (slot.pendingTxLen() > 0) {
            const slice = slot.tx_buf[slot.tx_read_pos..slot.tx_write_pos];
            const n = std.c.send(slot.fd, slice.ptr, slice.len, 0);
            if (n > 0) {
                slot.tx_read_pos += @intCast(n);
                if (slot.tx_read_pos == slot.tx_write_pos) {
                    slot.tx_read_pos = 0;
                    slot.tx_write_pos = 0;
                }
            } else if (n < 0) {
                const err = std.c.errno(n);
                if (err == .INTR) continue;
                if (err == .AGAIN) {
                    self.setWriteInterest(slot, true);
                    return true;
                }
                // EPIPE / ECONNRESET / etc. — abrupt client disconnect.
                self.closeSlotSocketAndRelease(slot, true);
                return false;
            } else {
                break;
            }
        }
        self.setWriteInterest(slot, false);
        return true;
    }
};
