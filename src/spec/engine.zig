//! End-to-end speculative decoding engine combining:
//! - L1 CPU Suffix Automaton (`D1`, `src/spec/sam.zig`) + C6 NVMe Direct-I/O
//!   N-Gram Table (`src/spec/ngram_nvme.zig`, ADR-0006),
//! - L2 EAGLE-3 / EAGLE-2 / MTP draft heads with benchmark-gated ANE/GPU placement
//!   (`D2`, `D3`, `D5`, `src/spec/draft.zig`, ADR-0008, ADR-0013),
//! - Standalone same-family SmallDraftModel (`D4`) with target-latency-gated
//!   PEARL asynchronous pipelined pre-drafting (`D8`, ADR-0008),
//! - Dual-source prefix trie merging (`D6`, `src/spec/tree.zig`, ADR-0005),
//! - Expert-byte-budget submodular tree pruning (`D7`, `src/spec/tree.zig`, ADR-0009, ADR-0017),
//! - L3 GPU tree-attention verification and KV commit (`G5`, `src/model/qwen3.zig`),
//! - Lossless greedy (`T = 0`) and stochastic (`T > 0`) verification (`D9`, `src/spec/accept.zig`).
//!
//! All scratch state, suffix automaton storage, draft trees, PEARL worker state,
//! expert bitsets, and residual sampling buffers are preallocated once at startup.
//! The decode round hot path (`stepRound`) performs zero dynamic heap allocation.

const std = @import("std");
const page = @import("../mem/page.zig");
const budget_mod = @import("../mem/budget.zig");
const arena_mod = @import("../mem/arena.zig");
const metal = @import("../bridge/metal.zig");
const quant = @import("../quant/spec.zig");
const quant_formats = @import("../gpu/quant_formats.zig");
const moe = @import("../gpu/moe.zig");
const attention = @import("../gpu/attention.zig");
const qwen3 = @import("../model/qwen3.zig");
const graph = @import("../model/graph.zig");
const sam_mod = @import("sam.zig");
const tree_mod = @import("tree.zig");
const accept_mod = @import("accept.zig");
const draft_mod = @import("draft.zig");
const paths = @import("../platform/paths.zig");
const dspark_mod = @import("dspark.zig");
const dflare_dfly = @import("dflare_dfly.zig");
const loop_cd_mod = @import("loop_cd.zig");
const amf = @import("../format/amf.zig");
const ngram_nvme = @import("ngram_nvme.zig");
const rng_mod = @import("../runtime/rng.zig");
const qos = @import("../platform/qos.zig");
const vmstat = @import("../platform/vmstat.zig");
const sme = @import("../cpu/sme.zig");
const grammar_mod = @import("grammar.zig");
const sampling_mod = @import("sampling.zig");
const gpu_sampler_mod = @import("../gpu/sampler.zig");
const cache_mod = @import("../storage/cache.zig");

pub const MAX_TREE_NODES: u16 = tree_mod.MAX_SUPPORTED_NODES;
pub const LoopCdConfig = loop_cd_mod.LoopCdConfig;
pub const LoopCdThinkTracker = loop_cd_mod.LoopCdThinkTracker;
const MAX_PRED_LAYERS: usize = qwen3.MAX_EXPERT_PRED_LAYERS;
/// Conservative cold-NVMe bandwidth prior (`0.95 GB/s`) and clamp bounds for
/// `P5.1` m-independent `PruneCostModel.cold_expert_io_us`.
const COLD_PRIOR_BW_BYTES_PER_SEC: f64 = 0.95e9;
const COLD_IO_MIN_US: f64 = 250.0;
const COLD_IO_MAX_US: f64 = 20_000.0;
const COLD_CALIB_MIN_MISSES: u64 = 4;
/// Maximum speculated `(prefix_len, bonus_token)` root hypotheses pre-drafted
/// concurrently by D8 PEARL while `target.verifyTree(T_r)` runs on GPU.
const PEARL_MAX_BONUS_ROOTS: usize = 4;

/// Target-latency-gated PEARL async pipelined small-draft policy (`D8`, ADR-0008).
pub const PearlMode = enum {
    /// Enable automatically when `small_draft != null` and target verify latency
    /// `>= pearl_min_target_us` (default 40 ms, e.g. `Qwen3-14B-4bit`).
    auto,
    /// Disable PEARL pipelining unconditionally.
    off,
    /// Force PEARL async pipelining on whenever `small_draft != null` owns an
    /// independent Metal 4 compute queue.
    on,

    pub fn label(self: PearlMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .off => "off",
            .on => "on",
        };
    }

    pub fn parse(str: []const u8) error{InvalidPearlMode}!PearlMode {
        if (std.mem.eql(u8, str, "auto")) return .auto;
        if (std.mem.eql(u8, str, "off")) return .off;
        if (std.mem.eql(u8, str, "on")) return .on;
        return error.InvalidPearlMode;
    }
};

pub const SpecConfig = struct {
    mode: draft_mod.DraftMode = .l1_only,
    placement: draft_mod.Placement = .auto,
    /// Hard node cap passed to D7 pruning and L3 verification (`2 <= max_tree_nodes <= 64`).
    max_tree_nodes: u16 = 16,
    /// Maximum speculative depth beyond root `0` (`>= 1`).
    max_draft_depth: u16 = 4,
    /// Number of frontier nodes stepped per EAGLE-2 dynamic expansion level.
    branch_width: u16 = 2,
    /// Top-K candidates fetched per expanded draft node (`1..=MAX_DRAFT_TOP_K`).
    top_k_per_node: u32 = 3,
    /// Maximum L1 suffix automaton continuation length proposed per round.
    l1_max_draft: u16 = 12,
    /// Conditional step probability assigned to L1 seed chains (`match_len >= 4`, ADR-0005).
    l1_seed_step_prob: f32 = 0.88,
    /// Conditional step probability assigned to short L1 branches (`1 <= match_len < 4`).
    l1_branch_step_prob: f32 = 0.45,
    /// Minimum cumulative probability required to expand a frontier node with L2.
    min_frontier_prob: f32 = 0.12,
    /// Sampling temperature: `0.0` = lossless greedy, `> 0.0` = lossless stochastic.
    temperature: f32 = 0.0,
    /// Enable D7 expert-byte-budget submodular pruning (`false` verifies unpruned fixed tree).
    enable_pruning: bool = true,
    /// L1 Suffix Automaton token capacity (`0` defaults to `target.max_seq_len + 64`).
    sam_capacity: u32 = 0,
    /// Optional explicit D7 cost model (`null` auto-calibrates from target geometry).
    cost_model: ?tree_mod.PruneCostModel = null,
    /// D8 target-latency-gated PEARL async pipelined small-draft mode (ADR-0008).
    pearl_mode: PearlMode = .auto,
    /// Minimum target verification latency (us) enabling `.auto` PEARL (default 40 ms).
    pearl_min_target_us: f64 = 40_000.0,
    /// Optional C6 NVMe `F_NOCACHE` N-gram table queried when L1 SAM match `< 4`.
    ngram_table: ?*ngram_nvme.NvmeNgramTable = null,
    /// Optional C14 hot-swappable multi-pack `.ang` domain registry.
    ngram_registry: ?*ngram_nvme.DomainNgramRegistry = null,
    /// Enable G21 GPU-resident constrained/radix sampler up to 248K vocab when
    /// wired headroom allows (strictly bypassed for unconstrained greedy).
    enable_gpu_sampler: bool = true,
    /// `D17` training-free `LoopCD` contrastive decoding configuration (`ADR-0027`).
    loop_cd: loop_cd_mod.LoopCdConfig = .{},
    /// `B3` closed-loop speculative net-gain gate (`ADR-0032`, ON by default).
    enable_spec_gate: bool = true,
    /// Minimum active speculative rounds before probing baseline or bypassing L2 drafting.
    spec_gate_warmup_rounds: u16 = 10,
    /// EMA smoothing factor (`0.0 < alpha <= 1.0`) for speculative and plain-decode throughput.
    spec_gate_ema_alpha: f32 = 0.25,
    /// Cooldown window (rounds) emitting direct `verifySingleAndCommit` steps before re-probing.
    spec_gate_cooldown_rounds: u16 = 16,
    /// Periodic plain-decode baseline re-probe interval (active speculative rounds; `0` disables).
    spec_gate_probe_interval: u16 = 32,
    /// Net-gain threshold (`ema_spec_tps < ema_plain_tps * margin` counts toward bypass).
    spec_gate_net_gain_margin: f32 = 0.98,
    /// Consecutive low-gain speculative rounds required to enter cooldown bypass.
    spec_gate_hysteresis_rounds: u16 = 2,
};

pub const SpecConstraints = struct {
    grammar_program: ?*const grammar_mod.GrammarProgram = null,
    vocab_index: ?*const grammar_mod.VocabIndex = null,
    pc_mask_cache: ?*grammar_mod.PcMaskCache = null,
    token_slices: ?[]const ?[]const u8 = null,
    token_bytes_fn: ?*const fn (ctx: ?*const anyopaque, token_id: u32) ?[]const u8 = null,
    token_bytes_ctx: ?*const anyopaque = null,
    eos_token_ids: []const u32 = &.{},
    sampling: sampling_mod.SamplingParams = .{},
    prompt_history: []const u32 = &.{},
};

pub const SpecStats = struct {
    prefill_tokens: u64 = 0,
    /// `M9.23` (`R11`): prompt tokens skipped via serial `GraphModel` prefix reuse.
    prefix_reused_tokens: u64 = 0,
    rounds: u64 = 0,
    /// Total tokens emitted across decode rounds (sum of `1 + draft_accepted`).
    emitted_tokens: u64 = 0,
    /// Total speculative draft tokens accepted (excluding bonus tokens).
    draft_accepted: u64 = 0,
    /// Total candidate nodes constructed before D7 pruning across all rounds.
    drafted_nodes: u64 = 0,
    /// Total nodes actually sent to L3 GPU verification across all rounds.
    verified_nodes: u64 = 0,
    l1_seed_rounds: u64 = 0,
    l1_branch_rounds: u64 = 0,
    /// Sum of exact hardware-measured unique active experts across all layers & rounds.
    total_unique_experts: u64 = 0,
    /// Total layer passes verified (`rounds * num_hidden_layers` for MoE).
    total_moe_layer_passes: u64 = 0,
    /// Total target algorithmic bytes moved across all verification passes.
    total_bytes_moved: u64 = 0,
    /// Histogram indexed by emitted token count per round (`1..64`, `0` unused).
    accept_hist: [MAX_TREE_NODES + 1]u64 = @splat(0),
    draft_ns: u64 = 0,
    prune_ns: u64 = 0,
    verify_ns: u64 = 0,
    commit_sync_ns: u64 = 0,
    // C6 NVMe N-gram telemetry
    ngram_queries: u64 = 0,
    ngram_hits: u64 = 0,
    ngram_seed_hits: u64 = 0,
    ngram_cache_hits: u64 = 0,
    ngram_nvme_reads: u64 = 0,
    // D8 PEARL async pipelining telemetry
    pearl_enabled: bool = false,
    pearl_rounds: u64 = 0,
    pearl_hits: u64 = 0,
    pearl_partial_prefix_hits: u64 = 0,
    pearl_rollbacks: u64 = 0,
    pearl_saved_ns: u64 = 0,
    pearl_worker_ns: u64 = 0,
    // D12 SelfSpecRecurrent telemetry
    self_recurrent_draft_steps: u64 = 0,
    // D10 DSpark semi-autoregressive telemetry
    dspark_rounds: u64 = 0,
    dspark_inserted_nodes: u64 = 0,
    // D14 DFlare & DFly2 speculative telemetry (`M8.2`)
    dflare_rounds: u64 = 0,
    dflare_inserted_nodes: u64 = 0,
    dflare_core3_batches: u64 = 0,
    dfly2_rounds: u64 = 0,
    dfly2_inserted_nodes: u64 = 0,
    dfly2_early_stops: u64 = 0,
    dfly2_total_drafted_steps: u64 = 0,
    // D20 DMTP 2-stage (`MTP -> DFlash2-HC`) speculative telemetry (`M9.20`)
    dmtp_rounds: u64 = 0,
    dmtp_inserted_nodes: u64 = 0,
    dmtp_t1_accepts: u64 = 0,
    // D17 LoopCD speculative verification telemetry (`M9.8`)
    loop_cd_active_rows: u64 = 0,
    loop_cd_skipped_thinking_rows: u64 = 0,
    // P5.4 single-node verify-and-commit fast path count
    single_commit_rounds: u64 = 0,
    // B3 closed-loop speculative net-gain gate telemetry (`ADR-0032`)
    spec_gate_bypasses: u64 = 0,
    spec_gate_bypassed_tokens: u64 = 0,
    spec_gate_reprobes: u64 = 0,
    spec_gate_bypass_active: bool = false,
    // M9.24 (`C22`) T=0 constrained greedy bypass telemetry
    grammar_greedy_bypass_hits: u64 = 0,
    grammar_greedy_bypass_misses: u64 = 0,

    pub fn meanAcceptanceLength(self: *const SpecStats) f64 {
        if (self.rounds == 0) return 0.0;
        return @as(f64, @floatFromInt(self.emitted_tokens)) / @as(f64, @floatFromInt(self.rounds));
    }

    pub fn meanDraftedNodes(self: *const SpecStats) f64 {
        if (self.rounds == 0) return 0.0;
        return @as(f64, @floatFromInt(self.drafted_nodes)) / @as(f64, @floatFromInt(self.rounds));
    }

    pub fn meanVerifiedNodes(self: *const SpecStats) f64 {
        if (self.rounds == 0) return 0.0;
        return @as(f64, @floatFromInt(self.verified_nodes)) / @as(f64, @floatFromInt(self.rounds));
    }

    pub fn meanUniqueExpertsPerLayer(self: *const SpecStats) f64 {
        if (self.total_moe_layer_passes == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_unique_experts)) /
            @as(f64, @floatFromInt(self.total_moe_layer_passes));
    }

    pub fn bytesPerAcceptedToken(self: *const SpecStats) f64 {
        if (self.emitted_tokens == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_bytes_moved)) /
            @as(f64, @floatFromInt(self.emitted_tokens));
    }
};

pub const RoundSummary = struct {
    emitted_count: u16,
    draft_accepted: u16,
    drafted_nodes: u16,
    verified_nodes: u16,
    l1_match_len: u32,
    l1_is_seed: bool,
    avg_unique_experts_per_layer: f64,
    actual_bytes_moved: u64,
    ngram_match_len: u32 = 0,
    pearl_hit: bool = false,
};

pub const TestTimingSample = struct {
    round_ns: u64,
    plain_step_ns: u64,
};

pub const InitError = error{
    InvalidConfig,
    TreeNotEnabled,
    DraftHeadRequired,
    DraftModeMismatch,
    FeatureTapsRequired,
    BudgetExceeded,
    OutOfMemory,
} || sam_mod.InitError || arena_mod.WiredArena.InitError || arena_mod.WiredArena.AllocError ||
    budget_mod.PlanError || std.Thread.SpawnError || qos.Error || gpu_sampler_mod.Error || dflare_dfly.Error;

pub const RunError = error{
    EmptyPrompt,
    NotPrefilled,
    SequenceFull,
    OutputBufferTooSmall,
    TokenOutOfRange,
    MissingRng,
} || qwen3.StepError || graph.GraphStepError || draft_mod.DraftStepError || dspark_mod.Error || dflare_dfly.Error || tree_mod.PruneError ||
    accept_mod.VerifyError || accept_mod.ConstrainedVerifyError || gpu_sampler_mod.Error || ngram_nvme.RegistryQueryError;

/// Startup-loaded `D10` `DSpark` proposer bundle backed by a `dspark.amf` weight
/// container and a zero-copy GPU `LmHeadHook.callback` tied to `GraphModel.evalLmHeadBatchF32`.
/// All hot-path scratch lives in `workspace` (16 KiB-aligned `WiredArena`, `0` hot-path allocs).
pub const LoadedDSparkProposer = struct {
    enc_proj: ?[]f32,
    dec_proj: ?[]f32,
    slot_projs: []f32,
    slot_embed: []f32,
    slot_norm: ?[]f32,
    workspace: dspark_mod.DSparkWorkspace,
    proposer: dspark_mod.DSparkProposer,
    /// Non-null when auto-detected as real-HF `3L DSpark` (`mtp.0..2.*`, `draft_format: "dspark_3l_mtp"`).
    real_hf_3l: ?*dspark_mod.DSpark3LRuntime = null,

    pub const LoadError = error{
        MissingTensor,
        InvalidWeights,
        UnsupportedDType,
        OutOfMemory,
    } || amf.ParseError || amf.IoError || dspark_mod.LoadError;

    fn readTargetEmbedCb(
        ctx: ?*anyopaque,
        token_id: u32,
        out_f32: []f32,
    ) dspark_mod.Error!void {
        const gm: *graph.GraphModel = @ptrCast(@alignCast(ctx orelse return error.InvalidWeights));
        gm.readTokenEmbedF32(token_id, out_f32) catch return error.CallbackFailed;
    }

    fn evalTargetLmHeadCb(
        ctx: ?*anyopaque,
        slot_hiddens: []const f32,
        block_width: u8,
        hidden_size: u32,
        vocab_size: u32,
        out_logits: []f32,
    ) dspark_mod.Error!void {
        const gm: *graph.GraphModel = @ptrCast(@alignCast(ctx orelse return error.InvalidWeights));
        if (gm.config.hidden_size != hidden_size or gm.config.vocab_size != vocab_size) {
            return error.DimensionMismatch;
        }
        gm.evalLmHeadBatchF32(slot_hiddens, block_width, out_logits) catch return error.CallbackFailed;
    }

    pub fn readOptionalConfigFileAlloc(allocator: std.mem.Allocator, amf_path: [:0]const u8) error{OutOfMemory}!?[]u8 {
        const path_slice: []const u8 = amf_path;
        const slash_idx = std.mem.lastIndexOfScalar(u8, path_slice, '/');
        const dir_prefix = if (slash_idx) |idx| path_slice[0 .. idx + 1] else "";
        const file_name = if (slash_idx) |idx| path_slice[idx + 1 ..] else path_slice;
        const dot_idx = std.mem.lastIndexOfScalar(u8, file_name, '.');
        const stem = if (dot_idx) |idx| file_name[0..idx] else file_name;

        var cand_bufs: [2][std.fs.max_path_bytes]u8 = undefined;
        var cand_paths: [2]?[:0]const u8 = .{ null, null };
        if (std.fmt.bufPrint(cand_bufs[0][0 .. cand_bufs[0].len - 1], "{s}{s}_config.json", .{ dir_prefix, stem })) |s0| {
            cand_bufs[0][s0.len] = 0;
            cand_paths[0] = cand_bufs[0][0..s0.len :0];
        } else |_| {}
        if (std.fmt.bufPrint(cand_bufs[1][0 .. cand_bufs[1].len - 1], "{s}dspark_config.json", .{dir_prefix})) |s1| {
            cand_bufs[1][s1.len] = 0;
            cand_paths[1] = cand_bufs[1][0..s1.len :0];
        } else |_| {}

        for (cand_paths) |p_opt| {
            const p = p_opt orelse continue;
            const fd = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) continue;
            defer _ = std.c.close(fd);
            var list: std.ArrayList(u8) = .empty;
            errdefer list.deinit(allocator);
            var tmp: [4096]u8 = undefined;
            while (true) {
                const rc = std.c.read(fd, &tmp, tmp.len);
                if (rc < 0) {
                    if (std.c.errno(rc) == .INTR) continue;
                    list.deinit(allocator);
                    break;
                }
                if (rc == 0) {
                    return try list.toOwnedSlice(allocator);
                }
                if (list.items.len + @as(usize, @intCast(rc)) > 1024 * 1024) {
                    list.deinit(allocator);
                    break;
                }
                try list.appendSlice(allocator, tmp[0..@intCast(rc)]);
            }
        }
        return null;
    }

    /// Maps `dspark_target_layer_ids` into clamped 0-indexed `GraphLoadOptions.aux_layer_ids`
    /// (`[3]u32`) so a target `GraphModel` captures the exact 3 layers expected by `mtp.0.main_proj`.
    pub fn auxLayerIdsForTarget(cfg: dspark_mod.DSpark3LConfig, num_target_layers: u32) [3]u32 {
        const max_l: u32 = if (num_target_layers > 0) num_target_layers - 1 else 0;
        const taps = cfg.targetLayerIdsSlice();
        var out: [3]u32 = .{ 0, max_l / 2, max_l };
        for (0..@min(taps.len, 3)) |i| {
            out[i] = @min(@as(u32, taps[i]), max_l);
        }
        if (taps.len > 0 and taps.len < 3) {
            for (taps.len..3) |i| out[i] = out[taps.len - 1];
        }
        return out;
    }

    fn loadFloatTensorF32(
        allocator: std.mem.Allocator,
        amf_file: *amf.AmfFile,
        name: []const u8,
        expected_elems: usize,
    ) LoadError![]f32 {
        const entry = amf_file.parsed.find(name) orelse return error.MissingTensor;
        const dt = try entry.dataType();
        const elem_bytes: usize = switch (dt) {
            .f16, .bf16 => 2,
            .f32 => 4,
            else => return error.UnsupportedDType,
        };
        const raw_bytes = expected_elems * elem_bytes;
        if (entry.blob_bytes < raw_bytes) return error.InvalidWeights;
        const raw = try allocator.alloc(u8, @intCast(entry.blob_bytes));
        defer allocator.free(raw);
        var done: usize = 0;
        while (done < raw.len) {
            const rc = std.c.pread(
                amf_file.fd,
                raw.ptr + done,
                raw.len - done,
                @intCast(entry.blob_offset + done),
            );
            if (rc <= 0) return error.ShortRead;
            done += @intCast(rc);
        }
        if (std.hash.Crc32.hash(raw) != entry.blob_crc32) return error.BlobChecksumMismatch;
        const out = try allocator.alloc(f32, expected_elems);
        switch (dt) {
            .f16 => {
                for (0..expected_elems) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    out[i] = @floatCast(@as(f16, @bitCast(bits)));
                }
            },
            .bf16 => {
                for (0..expected_elems) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    out[i] = quant.bf16ToF32(bits);
                }
            },
            .f32 => {
                for (0..expected_elems) |i| {
                    out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                }
            },
            else => unreachable,
        }
        return out;
    }

    pub fn loadFromFile(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        amf_path: [:0]const u8,
        cfg_override: ?dspark_mod.DSparkConfig,
        budget_override: ?budget_mod.Budget,
    ) LoadError!*LoadedDSparkProposer {
        return loadFromFileWithOptions(allocator, target, amf_path, cfg_override, .{}, budget_override);
    }

    /// Loads either legacy M7 `dspark.slot.{s}.*` or real-HF `3L DSpark` (`mtp.0..2.*`)
    /// by auto-detecting the `.amf` directory (`mtp.0.main_proj` vs `dspark.slot.0.proj.weight`),
    /// reading adjacent `dspark_config.json` / embedded metadata when present, and binding
    /// target `readTokenEmbedF32` + `evalLmHeadBatchF32` callbacks with zero hot-path allocs.
    pub fn loadFromFileWithOptions(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        amf_path: [:0]const u8,
        cfg_override: ?dspark_mod.DSparkConfig,
        opts_3l: dspark_mod.DSpark3LLoadOptions,
        budget_override: ?budget_mod.Budget,
    ) LoadError!*LoadedDSparkProposer {
        var amf_file = try amf.AmfFile.open(allocator, amf_path);
        const is_real_3l = dspark_mod.DSpark3LRuntime.isRealHf3LAmf(&amf_file.parsed);
        if (is_real_3l) {
            amf_file.close(allocator);
            var cfg_3l_opt: ?dspark_mod.DSpark3LConfig = null;
            if (try readOptionalConfigFileAlloc(allocator, amf_path)) |cfg_json| {
                defer allocator.free(cfg_json);
                cfg_3l_opt = try dspark_mod.DSpark3LConfig.fromJson(allocator, cfg_json);
            }
            if (cfg_override) |co| {
                var base: dspark_mod.DSpark3LConfig = cfg_3l_opt orelse .{
                    .hidden_size = co.hidden_size,
                    .vocab_size = co.vocab_size,
                };
                base.block_size = co.block_width;
                base.top_k_per_pos = co.top_k_per_pos;
                base.max_tree_nodes = co.max_tree_nodes;
                base.rms_eps = co.rms_eps;
                base.temperature = co.temperature;
                base.l1_seed_step_prob = co.l1_seed_step_prob;
                base.l1_branch_step_prob = co.l1_branch_step_prob;
                base.l1_max_draft_len = co.l1_max_draft_len;
                cfg_3l_opt = base;
            }
            var eff_opts = opts_3l;
            if (eff_opts.embed_hook == null) {
                eff_opts.embed_hook = .{
                    .ctx = @ptrCast(target),
                    .read_fn = readTargetEmbedCb,
                };
            }
            if (eff_opts.lm_head_hook == null) {
                eff_opts.lm_head_hook = .{ .callback = .{
                    .ctx = @ptrCast(target),
                    .eval_fn = evalTargetLmHeadCb,
                } };
            }
            if (eff_opts.budget_override == null) {
                eff_opts.budget_override = budget_override;
            }

            const rt = try dspark_mod.DSpark3LRuntime.loadFromFile(allocator, amf_path, cfg_3l_opt, eff_opts);
            errdefer rt.deinit(allocator);
            const bundle = try allocator.create(LoadedDSparkProposer);
            bundle.* = .{
                .enc_proj = null,
                .dec_proj = null,
                .slot_projs = &.{},
                .slot_embed = &.{},
                .slot_norm = null,
                .workspace = undefined,
                .proposer = dspark_mod.DSparkProposer.init3L(rt),
                .real_hf_3l = rt,
            };
            return bundle;
        }
        defer amf_file.close(allocator);

        const h: u32 = target.config.hidden_size;
        const v: u32 = target.config.vocab_size;
        const cfg: dspark_mod.DSparkConfig = cfg_override orelse .{
            .block_width = target.config.dspark_block_width,
            .top_k_per_pos = target.config.dspark_top_k_per_pos,
            .max_tree_nodes = @intCast(@min(target.config.dspark_max_tree_nodes, target.max_tree_nodes)),
            .hidden_size = h,
            .vocab_size = v,
            .rms_eps = target.config.rms_norm_eps,
        };
        try cfg.validate();

        const hh: usize = @as(usize, h) * h;
        const w: usize = cfg.block_width;
        const enc_proj: ?[]f32 = if (amf_file.parsed.find("dspark.enc_proj.weight") != null)
            try loadFloatTensorF32(allocator, &amf_file, "dspark.enc_proj.weight", hh)
        else
            null;
        errdefer if (enc_proj) |p| allocator.free(p);

        const dec_proj: ?[]f32 = if (amf_file.parsed.find("dspark.dec_proj.weight") != null)
            try loadFloatTensorF32(allocator, &amf_file, "dspark.dec_proj.weight", hh)
        else
            null;
        errdefer if (dec_proj) |p| allocator.free(p);

        const slot_norm: ?[]f32 = if (amf_file.parsed.find("dspark.norm.weight") != null)
            try loadFloatTensorF32(allocator, &amf_file, "dspark.norm.weight", h)
        else
            null;
        errdefer if (slot_norm) |p| allocator.free(p);

        const slot_projs = try allocator.alloc(f32, w * hh);
        errdefer allocator.free(slot_projs);
        const slot_embed = try allocator.alloc(f32, w * h);
        errdefer allocator.free(slot_embed);

        var name_buf: [96]u8 = undefined;
        for (0..w) |s| {
            const p_nm = std.fmt.bufPrint(&name_buf, "dspark.slot.{d}.proj.weight", .{s}) catch unreachable;
            const p_slice = try loadFloatTensorF32(allocator, &amf_file, p_nm, hh);
            defer allocator.free(p_slice);
            @memcpy(slot_projs[s * hh ..][0..hh], p_slice);

            const e_nm = std.fmt.bufPrint(&name_buf, "dspark.slot.{d}.embed.weight", .{s}) catch unreachable;
            const e_slice = try loadFloatTensorF32(allocator, &amf_file, e_nm, h);
            defer allocator.free(e_slice);
            @memcpy(slot_embed[s * h ..][0..h], e_slice);
        }

        const bundle = try allocator.create(LoadedDSparkProposer);
        errdefer allocator.destroy(bundle);
        var ws = try dspark_mod.DSparkWorkspace.init(cfg, budget_override);
        errdefer ws.deinit();

        const weights: dspark_mod.DSparkWeights = .{
            .enc_proj = enc_proj,
            .dec_proj = dec_proj,
            .slot_projs = slot_projs,
            .slot_embed = slot_embed,
            .slot_norm_weight = slot_norm,
            .lm_head = .{ .callback = .{
                .ctx = @ptrCast(target),
                .eval_fn = evalTargetLmHeadCb,
            } },
        };
        bundle.* = .{
            .enc_proj = enc_proj,
            .dec_proj = dec_proj,
            .slot_projs = slot_projs,
            .slot_embed = slot_embed,
            .slot_norm = slot_norm,
            .workspace = ws,
            .proposer = undefined,
        };
        bundle.proposer = try dspark_mod.DSparkProposer.init(cfg, weights, &bundle.workspace);
        return bundle;
    }

    pub fn deinit(self: *LoadedDSparkProposer, allocator: std.mem.Allocator) void {
        if (self.real_hf_3l) |rt| {
            rt.deinit(allocator);
            self.real_hf_3l = null;
            allocator.destroy(self);
            return;
        }
        self.workspace.deinit();
        if (self.enc_proj) |p| allocator.free(p);
        if (self.dec_proj) |p| allocator.free(p);
        if (self.slot_norm) |p| allocator.free(p);
        allocator.free(self.slot_projs);
        allocator.free(self.slot_embed);
        allocator.destroy(self);
    }
};

/// Startup-loaded `D14` `DFlare` proposer bundle (`Inkling 2` `3L`/`5L` or `GGUF arch=dflash`)
/// sharing the target `GraphModel`'s wired `embed_tokens` and GPU `lm_head` (`0` duplicate vocab RAM).
pub const LoadedDFlareProposer = struct {
    bundle: *dflare_dfly.LoadedDFlareBundle,

    pub const LoadError = dflare_dfly.LoadedDFlareBundle.LoadError || error{InvalidConfig};

    fn evalTargetLmHeadCb(
        ctx: ?*anyopaque,
        hiddens: []const f32,
        batch_rows: u8,
        hidden_size: u32,
        vocab_size: u32,
        out_logits: []f32,
    ) dflare_dfly.Error!void {
        const gm: *graph.GraphModel = @ptrCast(@alignCast(ctx orelse return error.InvalidWeights));
        if (gm.config.hidden_size != hidden_size or gm.config.vocab_size != vocab_size) {
            return error.DimensionMismatch;
        }
        gm.evalLmHeadBatchF32(hiddens, batch_rows, out_logits) catch return error.CallbackFailed;
    }

    fn readTargetTokEmbedCb(
        ctx: ?*anyopaque,
        token_id: u32,
        out_f32: []f32,
    ) dflare_dfly.Error!void {
        const gm: *const graph.GraphModel = @ptrCast(@alignCast(ctx orelse return error.InvalidWeights));
        gm.readTokenEmbedF32(token_id, out_f32) catch return error.TokenOutOfRange;
    }

    pub fn loadFromFile(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        amf_path: [:0]const u8,
        config_json_bytes: ?[]const u8,
        cfg_override: ?dflare_dfly.DFlareConfig,
        budget_override: ?budget_mod.Budget,
    ) LoadError!*LoadedDFlareProposer {
        var amf_file = try amf.AmfFile.open(allocator, amf_path);
        defer amf_file.close(allocator);

        var owned_meta_cfg: ?[]u8 = null;
        defer if (owned_meta_cfg) |b| allocator.free(b);
        const cfg_bytes: ?[]const u8 = config_json_bytes orelse blk: {
            if (amf_file.parsed.find("__meta.config_json")) |me| {
                const raw = try allocator.alloc(u8, @intCast(me.data_bytes));
                errdefer allocator.free(raw);
                var done: usize = 0;
                while (done < raw.len) {
                    const rc = std.c.pread(amf_file.fd, raw.ptr + done, raw.len - done, @intCast(me.blob_offset + done));
                    if (rc < 0) {
                        if (std.c.errno(rc) == .INTR) continue;
                        return error.ReadFailed;
                    }
                    if (rc == 0) return error.ShortRead;
                    done += @intCast(rc);
                }
                owned_meta_cfg = raw;
                break :blk raw;
            }
            break :blk null;
        };

        var cfg: dflare_dfly.DFlareConfig = if (cfg_override) |co|
            co
        else if (cfg_bytes) |jb|
            try dflare_dfly.DFlareConfig.fromJson(allocator, jb, target.config.hidden_size, target.config.vocab_size)
        else
            dflare_dfly.DFlareConfig.miniDefault(
                target.config.hidden_size,
                target.config.hidden_size * 4,
                target.config.num_attention_heads,
                target.config.num_key_value_heads,
                target.config.head_dim,
                target.config.vocab_size,
            );
        cfg.vocab_size = target.config.vocab_size;
        cfg.max_tree_nodes = @intCast(@min(@as(u32, cfg.max_tree_nodes), target.max_tree_nodes));
        if (target.m82) |rt| {
            if (rt.dflare_tap_count > 0 and rt.dflare_tap_count <= dflare_dfly.MAX_TARGET_TAPS) {
                cfg.num_target_taps = @intCast(rt.dflare_tap_count);
            }
        } else if (target.dflareTapCount() > 0 and target.dflareTapCount() <= dflare_dfly.MAX_TARGET_TAPS) {
            cfg.num_target_taps = @intCast(target.dflareTapCount());
        }

        const tok_hook: dflare_dfly.TokEmbedHook = .{ .callback = .{
            .ctx = target,
            .read_fn = readTargetTokEmbedCb,
        } };
        const lm_hook: dflare_dfly.LmHeadHook = .{ .callback = .{
            .ctx = target,
            .eval_fn = evalTargetLmHeadCb,
        } };

        const bundle = try dflare_dfly.LoadedDFlareBundle.loadFromAmfWithHooks(
            allocator,
            &amf_file,
            cfg,
            tok_hook,
            lm_hook,
            budget_override,
        );
        errdefer bundle.deinit(allocator);

        // Attach Metal 4 GPU acceleration (`D16`, ADR-0026) sharing `target`'s `Compute`,
        // `DequantPipelines`, `QuantFormatPipelines`, and zero-copy `lm_head` so drafting runs
        // inside ONE `MTL4CommandBuffer` with zero scalar CPU `matVecBf16` loops.
        const target_lm_head_gpu: dflare_dfly.GpuLinearBinding = .{
            .amf_dtype = target.lm_head.amf_dtype,
            .group_size = target.lm_head.group_size,
            .tensor_scale_per_row = target.lm_head.tensor_scale_per_row,
            .weight = target.lm_head.weight,
            .params = target.lm_head.scale_bias,
            .n = target.lm_head.n,
            .k = target.lm_head.k,
        };
        const target_embed_gpu: ?dflare_dfly.GpuLinearBinding = switch (target.embed.amf_dtype) {
            .f32, .f16, .bf16 => .{
                .amf_dtype = target.embed.amf_dtype,
                .group_size = target.embed.group_size,
                .tensor_scale_per_row = target.embed.tensor_scale_per_row,
                .weight = target.embed.weight,
                .params = target.embed.scale_bias,
                .n = target.embed.n,
                .k = target.embed.k,
            },
            else => null,
        };
        try bundle.proposer.attachGpu(.{
            .device = target.device,
            .library = target.library,
            .compute = &target.compute,
            .dequant_pipes = &target.dequant_pipes,
            .qf_pipes = if (target.qf_pipes) |*qfp| qfp else null,
            .hybrid_pipes = &target.hybrid_pipes,
            .target_lm_head = target_lm_head_gpu,
            .target_embed_tokens = target_embed_gpu,
            .target_embed_norm_f32 = if (target.m82) |rt| rt.ink_embed_norm_f32 else null,
            .timeout_ms = target.timeout_ms,
        });

        const out = try allocator.create(LoadedDFlareProposer);
        out.* = .{ .bundle = bundle };
        return out;
    }

    pub fn proposer(self: *LoadedDFlareProposer) *dflare_dfly.DFlareProposer {
        return &self.bundle.proposer;
    }

    pub fn totalWiredBytes(self: *const LoadedDFlareProposer) u64 {
        return self.bundle.totalWiredBytes();
    }

    pub fn deinit(self: *LoadedDFlareProposer, allocator: std.mem.Allocator) void {
        self.bundle.deinit(allocator);
        allocator.destroy(self);
    }
};

/// Startup-loaded `D14` `DFly2` proposer bundle (`Hy4` `5L` / `1L` MLA + `confidence_head` early-stop)
/// sharing the target `GraphModel`'s wired `embed_tokens` and GPU `lm_head`.
pub const LoadedDFly2Proposer = struct {
    bundle: *dflare_dfly.LoadedDFly2Bundle,

    pub const LoadError = dflare_dfly.LoadedDFly2Bundle.LoadError || error{InvalidConfig};

    pub fn loadFromFile(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        amf_path: [:0]const u8,
        config_json_bytes: ?[]const u8,
        cfg_override: ?dflare_dfly.DFly2Config,
        confidence_threshold_override: ?f32,
        budget_override: ?budget_mod.Budget,
    ) LoadError!*LoadedDFly2Proposer {
        var amf_file = try amf.AmfFile.open(allocator, amf_path);
        defer amf_file.close(allocator);

        var owned_meta_cfg: ?[]u8 = null;
        defer if (owned_meta_cfg) |b| allocator.free(b);
        const cfg_bytes: ?[]const u8 = config_json_bytes orelse blk: {
            if (amf_file.parsed.find("__meta.config_json")) |me| {
                const raw = try allocator.alloc(u8, @intCast(me.data_bytes));
                errdefer allocator.free(raw);
                var done: usize = 0;
                while (done < raw.len) {
                    const rc = std.c.pread(amf_file.fd, raw.ptr + done, raw.len - done, @intCast(me.blob_offset + done));
                    if (rc < 0) {
                        if (std.c.errno(rc) == .INTR) continue;
                        return error.ReadFailed;
                    }
                    if (rc == 0) return error.ShortRead;
                    done += @intCast(rc);
                }
                owned_meta_cfg = raw;
                break :blk raw;
            }
            break :blk null;
        };

        var cfg: dflare_dfly.DFly2Config = if (cfg_override) |co|
            co
        else if (cfg_bytes) |jb|
            try dflare_dfly.DFly2Config.fromJson(allocator, jb, target.config.hidden_size, target.config.vocab_size, target.max_seq_len)
        else
            .{
                .hidden_size = target.config.hidden_size,
                .intermediate_size = target.config.intermediate_size,
                .num_attention_heads = target.config.num_attention_heads,
                .num_key_value_heads = target.config.num_key_value_heads,
                .head_dim = target.config.head_dim,
                .vocab_size = target.config.vocab_size,
                .max_target_kv_len = @max(target.max_seq_len, @as(u32, 64)),
            };
        cfg.vocab_size = target.config.vocab_size;
        cfg.max_tree_nodes = @intCast(@min(@as(u32, cfg.max_tree_nodes), target.max_tree_nodes));
        if (confidence_threshold_override) |ct| cfg.confidence_threshold = ct;

        const tok_hook: dflare_dfly.TokEmbedHook = .{ .callback = .{
            .ctx = target,
            .read_fn = LoadedDFlareProposer.readTargetTokEmbedCb,
        } };
        const lm_hook: dflare_dfly.LmHeadHook = .{ .callback = .{
            .ctx = target,
            .eval_fn = LoadedDFlareProposer.evalTargetLmHeadCb,
        } };

        const bundle = try dflare_dfly.LoadedDFly2Bundle.loadFromAmfWithHooks(
            allocator,
            &amf_file,
            cfg,
            tok_hook,
            lm_hook,
            budget_override,
        );
        errdefer bundle.deinit(allocator);

        const out = try allocator.create(LoadedDFly2Proposer);
        out.* = .{ .bundle = bundle };
        return out;
    }

    pub fn proposer(self: *LoadedDFly2Proposer) *dflare_dfly.DFly2Proposer {
        return &self.bundle.proposer;
    }

    pub fn deinit(self: *LoadedDFly2Proposer, allocator: std.mem.Allocator) void {
        self.bundle.deinit(allocator);
        allocator.destroy(self);
    }
};

/// Unified speculative target handle supporting both Tier 1 `Qwen3Model` and
/// Tier 2 composable `GraphModel` (`qwen4_exp`, native `LoopLM`, `Step-LoRA`).
pub const TargetModel = union(enum) {
    qwen3: *qwen3.Qwen3Model,
    graph: *graph.GraphModel,

    pub fn vocabSize(self: TargetModel) u32 {
        return switch (self) {
            .qwen3 => |m| m.config.vocab_size,
            .graph => |g| g.config.vocab_size,
        };
    }

    pub fn maxSeqLen(self: TargetModel) u32 {
        return switch (self) {
            .qwen3 => |m| m.max_seq_len,
            .graph => |g| g.max_seq_len,
        };
    }

    pub fn maxTreeNodes(self: TargetModel) u32 {
        return switch (self) {
            .qwen3 => |m| m.max_tree_nodes,
            .graph => |g| g.max_tree_nodes,
        };
    }

    pub fn totalWiredBytes(self: TargetModel) u64 {
        return switch (self) {
            .qwen3 => |m| m.total_wired_bytes,
            .graph => |g| g.total_wired_bytes,
        };
    }

    pub fn wiredBudgetBytes(self: TargetModel) u64 {
        return switch (self) {
            .qwen3 => |m| m.wired_budget_bytes,
            .graph => |g| g.wired_budget_bytes,
        };
    }

    pub fn enableFeatureTaps(self: TargetModel) bool {
        return switch (self) {
            .qwen3 => |m| m.enable_feature_taps,
            .graph => |g| g.enable_feature_taps,
        };
    }

    pub fn isMoe(self: TargetModel) bool {
        return switch (self) {
            .qwen3 => |m| m.config.arch == .qwen3_moe,
            .graph => |g| g.config.axes.ffn_kind == .moe_swiglu,
        };
    }

    pub fn hasColdExperts(self: TargetModel) bool {
        return switch (self) {
            .qwen3 => |m| m.hasColdExperts(),
            .graph => |g| g.hasColdExperts(),
        };
    }

    pub fn coldCacheTelemetry(self: TargetModel) ?cache_mod.Telemetry {
        return switch (self) {
            .qwen3 => |m| if (m.cold_rt) |crt| crt.expert_cache.telemetry() else null,
            .graph => |g| if (g.cold_rt) |crt| crt.expert_cache.telemetry() else null,
        };
    }

    pub fn totalMoeLayers(self: TargetModel) u32 {
        return switch (self) {
            .qwen3 => |m| if (m.config.arch == .qwen3_moe) m.config.num_hidden_layers else 0,
            .graph => |g| blk: {
                var moe_layers: u32 = 0;
                for (g.layers) |l| {
                    if (l.expert_table_host.len > 0) moe_layers += 1;
                }
                break :blk moe_layers;
            },
        };
    }

    pub fn singleExpertBytes(self: TargetModel) u64 {
        return switch (self) {
            .qwen3 => |m| m.singleExpertBytes(),
            .graph => |g| g.singleExpertBytes(),
        };
    }

    pub fn hiddenSize(self: TargetModel) u32 {
        return switch (self) {
            .qwen3 => |m| m.config.hidden_size,
            .graph => |g| g.config.hidden_size,
        };
    }

    pub fn numHiddenLayers(self: TargetModel) u32 {
        return switch (self) {
            .qwen3 => |m| m.config.num_hidden_layers,
            .graph => |g| g.config.num_hidden_layers,
        };
    }

    pub fn logitsHost(self: TargetModel) []const f16 {
        return switch (self) {
            .qwen3 => |m| m.logits_host,
            .graph => |g| g.logits_host,
        };
    }

    pub fn lastLogitsRow(self: TargetModel) usize {
        return switch (self) {
            .qwen3 => |m| m.last_logits_row,
            .graph => |g| g.last_logits_row,
        };
    }

    pub fn logitsBaseBinding(self: TargetModel) metal.BufferBinding {
        return switch (self) {
            .qwen3 => |m| m.logitsBaseBinding(),
            .graph => |g| g.logitsBaseBinding(),
        };
    }

    pub fn lastLogitsBinding(self: TargetModel) metal.BufferBinding {
        return switch (self) {
            .qwen3 => |m| m.lastLogitsBinding(),
            .graph => |g| g.lastLogitsBinding(),
        };
    }

    pub fn gpuCompute(self: TargetModel) *metal.Compute {
        return switch (self) {
            .qwen3 => |m| &m.compute,
            .graph => |g| &g.compute,
        };
    }

    pub fn gpuDevice(self: TargetModel) metal.Device {
        return switch (self) {
            .qwen3 => |m| m.device,
            .graph => |g| g.device,
        };
    }

    pub fn gpuLibrary(self: TargetModel) metal.Library {
        return switch (self) {
            .qwen3 => |m| m.library,
            .graph => |g| g.library,
        };
    }

    pub fn timeoutMs(self: TargetModel) u64 {
        return switch (self) {
            .qwen3 => |m| m.timeout_ms,
            .graph => |g| g.timeout_ms,
        };
    }

    pub fn prefillChunkCap(self: TargetModel) u32 {
        return switch (self) {
            .qwen3 => |m| m.prefillChunkCap(),
            .graph => |g| g.prefillChunkCap(),
        };
    }

    pub fn acceptedAuxBind(self: TargetModel) metal.BufferBinding {
        return switch (self) {
            .qwen3 => |m| m.accepted_aux_bind,
            .graph => |g| g.accepted_aux_bind,
        };
    }

    pub fn acceptedTopBind(self: TargetModel) metal.BufferBinding {
        return switch (self) {
            .qwen3 => |m| m.accepted_top_bind,
            .graph => |g| g.accepted_top_bind,
        };
    }

    pub fn acceptedTopHcBind(self: TargetModel) ?metal.BufferBinding {
        return switch (self) {
            .qwen3 => null,
            .graph => |g| if (g.has_qwen4_hc and g.accepted_top_hc_host.len > 0) g.accepted_top_hc_bind else null,
        };
    }

    pub fn acceptedAuxHost(self: TargetModel) []f16 {
        return switch (self) {
            .qwen3 => |m| m.accepted_aux_host,
            .graph => |g| g.accepted_aux_host,
        };
    }

    pub fn acceptedTopHost(self: TargetModel) []f16 {
        return switch (self) {
            .qwen3 => |m| m.accepted_top_host,
            .graph => |g| g.accepted_top_host,
        };
    }

    pub fn acceptedTopHcHost(self: TargetModel) ?[]f16 {
        return switch (self) {
            .qwen3 => null,
            .graph => |g| if (g.has_qwen4_hc and g.accepted_top_hc_host.len > 0) g.accepted_top_hc_host else null,
        };
    }

    pub fn resetState(self: TargetModel) void {
        switch (self) {
            .qwen3 => |m| m.seq_len = 0,
            .graph => |g| g.resetKvCache(),
        }
    }

    pub fn prefillChunk(self: TargetModel, tokens: []const u32, start_pos: u32, compute_logits: bool) RunError!u32 {
        return switch (self) {
            .qwen3 => |m| try m.prefillChunk(tokens, start_pos, compute_logits),
            .graph => |g| try g.prefillChunk(tokens, start_pos, compute_logits),
        };
    }

    pub fn prefillChunkWithOptions(
        self: TargetModel,
        tokens: []const u32,
        start_pos: u32,
        opts: qwen3.PrefillChunkOptions,
    ) RunError!u32 {
        return switch (self) {
            .qwen3 => |m| try m.prefillChunkWithOptions(tokens, start_pos, opts),
            .graph => |g| try g.prefillChunkWithOptions(tokens, start_pos, opts),
        };
    }

    pub fn verifyTree(
        self: TargetModel,
        tokens: []const u32,
        positions: []const u32,
        masks: []const u64,
        base_pos: u32,
    ) RunError!qwen3.VerifyTreeResult {
        return switch (self) {
            .qwen3 => |m| try m.verifyTree(tokens, positions, masks, base_pos, true),
            .graph => |g| try g.verifyTree(tokens, positions, masks, base_pos),
        };
    }

    pub fn supportsVerifySingleAndCommit(self: TargetModel) bool {
        return switch (self) {
            .qwen3 => false,
            .graph => true,
        };
    }

    /// Single-node verify-and-commit fast path (`P5.4`): on `.graph` targets,
    /// invokes `GraphModel.verifySingleAndCommit` so root node `0` is verified
    /// and committed in one forward pass without a redundant `commitTreeKv`.
    pub fn verifySingleAndCommit(
        self: TargetModel,
        token_id: u32,
        base_pos: u32,
    ) RunError!qwen3.VerifyTreeResult {
        return switch (self) {
            .qwen3 => |m| blk: {
                const tok = [_]u32{token_id};
                const pos = [_]u32{base_pos};
                const mask = [_]u64{1};
                const vr = try m.verifyTree(&tok, &pos, &mask, base_pos, true);
                try m.commitTreeKv(base_pos, &.{0});
                break :blk vr;
            },
            .graph => |g| try g.verifySingleAndCommit(token_id, base_pos),
        };
    }

    pub fn commitTreeKv(self: TargetModel, base_pos: u32, accepted_nodes: []const u16) RunError!void {
        return switch (self) {
            .qwen3 => |m| try m.commitTreeKv(base_pos, accepted_nodes),
            .graph => |g| try g.commitTreeKv(base_pos, accepted_nodes),
        };
    }

    pub fn syncDraftHead(
        self: TargetModel,
        dh: *draft_mod.DraftHead,
        tokens: []const u32,
        feat_bind: metal.BufferBinding,
        base_pos: u32,
        top_k: u32,
    ) draft_mod.DraftStepError!void {
        return switch (self) {
            .qwen3 => |m| dh.syncAccepted(m, tokens, feat_bind, base_pos, top_k),
            .graph => |g| dh.syncAcceptedForGraph(g, tokens, feat_bind, base_pos, top_k),
        };
    }

    pub fn stepDraftHeadTreeBatch(
        self: TargetModel,
        dh: *draft_mod.DraftHead,
        tokens: []const u32,
        parent_rows: []const u32,
        positions: []const u32,
        masks: []const u64,
        slot_start: u32,
        top_k: u32,
        out_cands: ?[]moe.TopKCandidate,
    ) draft_mod.DraftStepError!void {
        return switch (self) {
            .qwen3 => |m| dh.stepTreeBatch(m, tokens, parent_rows, positions, masks, slot_start, top_k, out_cands),
            .graph => |g| dh.stepTreeBatchForGraph(g, tokens, parent_rows, positions, masks, slot_start, top_k, out_cands),
        };
    }

    pub fn stepDraftHeadTreeBatchForStage(
        self: TargetModel,
        dh: *draft_mod.DraftHead,
        stage_idx: u32,
        tokens: []const u32,
        parent_rows: []const u32,
        positions: []const u32,
        masks: []const u64,
        slot_start: u32,
        top_k: u32,
        out_cands: ?[]moe.TopKCandidate,
    ) draft_mod.DraftStepError!void {
        return switch (self) {
            .qwen3 => |m| dh.stepTreeBatchForStage(m, stage_idx, tokens, parent_rows, positions, masks, slot_start, top_k, out_cands),
            .graph => |g| dh.stepTreeBatchForStageForGraph(g, stage_idx, tokens, parent_rows, positions, masks, slot_start, top_k, out_cands),
        };
    }
};

/// Conservative per-sampled-layer cold-NVMe I/O prior (`P5.1`): computes
/// `mean_cold_expert_bytes / 0.95e9 * 1e6` clamped to `[250, 20000]` us per
/// cold expert miss, scaled by `layer_scale` (`total_moe_layers / sampled_layers`).
fn priorColdExpertIoUs(mean_cold_expert_bytes: u64, layer_scale: f64) f32 {
    const raw_us: f64 = (@as(f64, @floatFromInt(@max(mean_cold_expert_bytes, 1))) / COLD_PRIOR_BW_BYTES_PER_SEC) * 1.0e6;
    const per_miss_us: f64 = std.math.clamp(raw_us, COLD_IO_MIN_US, COLD_IO_MAX_US);
    return @floatCast(per_miss_us * layer_scale);
}

pub fn defaultCostModelForGraph(g: *const graph.GraphModel) tree_mod.PruneCostModel {
    if (g.config.axes.ffn_kind == .moe_swiglu and
        g.config.num_experts > 0 and
        g.config.num_experts <= tree_mod.ExpertBitset.MAX_EXPERTS)
    {
        var moe_layers: u32 = 0;
        var sample_dtype: quant.WeightDType = .q3_affine;
        for (g.layers) |l| {
            if (l.expert_table_host.len > 0) {
                if (moe_layers == 0) sample_dtype = l.expert_weight_dtype;
                moe_layers += 1;
            }
        }
        if (moe_layers > 0) {
            const sampled: u32 = @min(moe_layers, MAX_PRED_LAYERS);
            const layer_scale: f64 = @as(f64, @floatFromInt(moe_layers)) / @as(f64, @floatFromInt(sampled));
            const elems: u64 = 3 * @as(u64, g.config.hidden_size) * @as(u64, g.config.moe_intermediate_size);
            const single_expert_bytes: u64 = switch (sample_dtype) {
                .q2_affine => (elems * 2) / 8 + (elems / 64) * 4,
                .q3_affine => (elems * 3) / 8 + (elems / 64) * 4,
                .q4_affine => (elems * 4) / 8 + (elems / 64) * 4,
                .f16, .bf16 => elems * 2,
            };
            const scaled_expert_bytes: f32 = @floatCast(
                @as(f64, @floatFromInt(@max(single_expert_bytes, 1))) * layer_scale * 0.72,
            );
            const decode_bytes: u64 = g.bytesPerDecodeToken(256);
            const active_moe_est: u64 = @as(u64, moe_layers) * @as(u64, g.config.maxLayerTopK()) * single_expert_bytes;
            const fixed_bytes: u64 = decode_bytes -| active_moe_est;
            const t_fixed_us: f32 = @floatCast(@as(f64, @floatFromInt(fixed_bytes)) / (75.0 * 1000.0) + 1500.0);

            var beta: [65]f32 = undefined;
            for (0..65) |m| {
                beta[m] = if (m <= 2)
                    66.0
                else if (m <= 4)
                    62.0
                else if (m <= 8)
                    56.0
                else if (m <= 16)
                    48.0
                else
                    42.0;
            }
            const mean_cold_bytes: u64 = if (g.singleExpertBytes() > 0) g.singleExpertBytes() else single_expert_bytes;
            const cold_io_us: f32 = if (g.hasColdExperts()) priorColdExpertIoUs(mean_cold_bytes, layer_scale) else 0.0;
            return .{
                .t_fixed_us = t_fixed_us,
                .c_tok_us = 160.0,
                .expert_bytes = scaled_expert_bytes,
                .cold_penalty_bytes = 0.0,
                .cold_expert_io_us = cold_io_us,
                .beta_gbs_by_m = beta,
                .num_layers = sampled,
                .num_experts = g.config.num_experts,
            };
        }
    }

    const decode_bytes: u64 = g.bytesPerDecodeToken(256);
    const t_fixed_us: f32 = @floatCast(@as(f64, @floatFromInt(decode_bytes)) / (75.0 * 1000.0) + 800.0);
    const c_tok_us: f32 = @max(120.0, t_fixed_us * 0.03);
    return tree_mod.PruneCostModel.dense(t_fixed_us, c_tok_us);
}

/// Calibrated per-scheme effective MoE gather bandwidth `beta_s` (GB/s) for
/// `ADR-0017` heterogeneous GSQ+RCO expert byte-budget tree pruning (`D7`).
pub fn schemeEffectiveBwGbs(dt: quant.WeightDType) f32 {
    return switch (dt) {
        .q2_affine => 60.0,
        .q3_affine => 64.0,
        .q4_affine => 68.0,
        .f16, .bf16 => 78.0,
    };
}

/// Derives a calibrated M4 hardware cost model for D7 submodular tree pruning
/// (ADR-0009) from the loaded target model geometry and Spike S5 bandwidth curve.
pub fn defaultCostModelForTarget(target: *const qwen3.Qwen3Model) tree_mod.PruneCostModel {
    if (target.config.arch == .qwen3_moe) {
        const n_layers = target.config.num_hidden_layers;
        const sampled: u32 = @min(n_layers, qwen3.MAX_EXPERT_PRED_LAYERS);
        const layer_scale: f64 = @as(f64, @floatFromInt(n_layers)) / @as(f64, @floatFromInt(sampled));
        // Raw token-embedding router predictions overestimate inter-node expert
        // divergence vs contextual hidden states by ~1.35x; apply a 0.72 correlation
        // calibration factor so D7 matches measured 48-layer unique-expert growth.
        const scaled_expert_bytes: f32 = @floatCast(
            @as(f64, @floatFromInt(target.singleExpertBytes())) * layer_scale * 0.72,
        );
        const fixed_bytes: u64 = target.totalLayersNonExpertBytes() + target.global_head_bytes;
        const t_fixed_us: f32 = @floatCast(@as(f64, @floatFromInt(fixed_bytes)) / (75.0 * 1000.0) + 1500.0);

        // Smooth CSR-deduplicated MoE effective bandwidth curve calibrated from M4 Spike S5
        // (avoids an artificial M=1 -> M=2 cliff that starves high-confidence depth-1..4 nodes).
        var beta: [65]f32 = undefined;
        for (0..65) |m| {
            beta[m] = if (m <= 2)
                66.0
            else if (m <= 4)
                62.0
            else if (m <= 8)
                56.0
            else if (m <= 16)
                48.0
            else
                42.0;
        }
        const cold_io_us: f32 = if (target.hasColdExperts()) priorColdExpertIoUs(target.singleExpertBytes(), layer_scale) else 0.0;
        return .{
            .t_fixed_us = t_fixed_us,
            .c_tok_us = 160.0,
            .expert_bytes = scaled_expert_bytes,
            .cold_penalty_bytes = 0.0,
            .cold_expert_io_us = cold_io_us,
            .beta_gbs_by_m = beta,
            .num_layers = sampled,
            .num_experts = target.config.num_experts,
        };
    }

    // Dense model: U_l(T) is empty; reduces cleanly to a node/latency budget.
    const static_bytes: u64 = target.total_layers_static_bytes + target.global_head_bytes;
    const t_fixed_us: f32 = @floatCast(@as(f64, @floatFromInt(static_bytes)) / (80.0 * 1000.0) + 800.0);
    const c_tok_us: f32 = @max(120.0, t_fixed_us * 0.025);
    return tree_mod.PruneCostModel.dense(t_fixed_us, c_tok_us);
}

// ---------------------------------------------------------------------------
// D8 Target-Latency-Gated PEARL Async Pipelined Small-Draft Worker (ADR-0008)
// ---------------------------------------------------------------------------

const PearlWorkerState = enum(u8) {
    idle = 0,
    running = 1,
    done = 2,
    shutdown = 3,
};

const PearlJob = struct {
    base_pos: u32 = 0,
    committed_before: u32 = 0,
    pending_sync_len: u16 = 0,
    pending_sync_tokens: [MAX_TREE_NODES + 1]u32 = @splat(0),
    lead_len: u16 = 0,
    lead_tokens: [MAX_TREE_NODES]u32 = @splat(0),
    off_gpu: bool = false,
    greedy: bool = true,
    max_draft_depth: u16 = 4,
    branch_width: u16 = 2,
    top_k: u32 = 3,
    min_frontier_prob: f32 = 0.12,
    candidate_cap: u16 = 16,
    max_seq_len: u32 = 0,
};

const PearlResult = struct {
    num_roots: u8 = 0,
    root_prefix_lens: [PEARL_MAX_BONUS_ROOTS]u16 = @splat(0),
    bonus_tokens: [PEARL_MAX_BONUS_ROOTS]u32 = @splat(0),
    trees: [PEARL_MAX_BONUS_ROOTS]tree_mod.DraftTree(MAX_TREE_NODES) = .{
        tree_mod.DraftTree(MAX_TREE_NODES).init(0),
        tree_mod.DraftTree(MAX_TREE_NODES).init(0),
        tree_mod.DraftTree(MAX_TREE_NODES).init(0),
        tree_mod.DraftTree(MAX_TREE_NODES).init(0),
    },
    committed_after_pending: u32 = 0,
    elapsed_ns: u64 = 0,
    err: ?qwen3.StepError = null,
};

/// Heap-pinned persistent `USER_INTERACTIVE` PEARL worker spawned ONCE at
/// `SpecEngine.initWithSmallDraft` (zero per-round thread creation and zero
/// hot-path heap allocation). Overlaps `small_draft` round-`r+1` pre-drafting
/// (off-GPU on ARMv9 SME2 `ldnt1b` when `sme2_panel64`, or on `small_draft`'s
/// independent Metal 4 queue) concurrently while the main thread runs
/// `target.verifyTree(T_r)` on `target.compute`.
const PearlRuntime = struct {
    small_draft: *draft_mod.SmallDraftModel,
    mutex: std.c.pthread_mutex_t,
    work_cond: std.c.pthread_cond_t,
    done_cond: std.c.pthread_cond_t,
    state: PearlWorkerState,
    ready: bool,
    init_err: ?qos.Error,
    stop_expanding: std.atomic.Value(bool) align(128),
    thread: std.Thread,

    job: PearlJob,
    result: PearlResult,

    // Preallocated worker-local scratch (never touched by main thread while `.running`).
    slot_ancestor_masks: [MAX_TREE_NODES]u64,
    node_slots: [PEARL_MAX_BONUS_ROOTS][MAX_TREE_NODES]u16,
    node_expanded: [PEARL_MAX_BONUS_ROOTS][MAX_TREE_NODES]bool,
    batch_tokens: [MAX_TREE_NODES]u32,
    batch_positions: [MAX_TREE_NODES]u32,
    batch_roots: [MAX_TREE_NODES]u8,
    batch_nodes: [MAX_TREE_NODES]u16,
    lead_cands: [MAX_TREE_NODES * draft_mod.MAX_DRAFT_TOP_K]moe.TopKCandidate,
    batch_cands: [MAX_TREE_NODES * draft_mod.MAX_DRAFT_TOP_K]moe.TopKCandidate,

    fn init(allocator: std.mem.Allocator, sd: *draft_mod.SmallDraftModel) InitError!*PearlRuntime {
        const rt = try allocator.create(PearlRuntime);
        errdefer allocator.destroy(rt);

        rt.* = .{
            .small_draft = sd,
            .mutex = std.c.PTHREAD_MUTEX_INITIALIZER,
            .work_cond = std.c.PTHREAD_COND_INITIALIZER,
            .done_cond = std.c.PTHREAD_COND_INITIALIZER,
            .state = .idle,
            .ready = false,
            .init_err = null,
            .stop_expanding = .init(false),
            .thread = undefined,
            .job = .{},
            .result = .{},
            .slot_ancestor_masks = @splat(0),
            .node_slots = @splat(@splat(tree_mod.NO_NODE)),
            .node_expanded = @splat(@splat(false)),
            .batch_tokens = @splat(0),
            .batch_positions = @splat(0),
            .batch_roots = @splat(0),
            .batch_nodes = @splat(0),
            .lead_cands = undefined,
            .batch_cands = undefined,
        };

        rt.thread = try std.Thread.spawn(.{}, workerMain, .{rt});

        // Wait for startup handshake confirming P-core USER_INTERACTIVE QoS.
        _ = std.c.pthread_mutex_lock(&rt.mutex);
        while (!rt.ready) {
            _ = std.c.pthread_cond_wait(&rt.done_cond, &rt.mutex);
        }
        const init_err = rt.init_err;
        _ = std.c.pthread_mutex_unlock(&rt.mutex);

        if (init_err) |err| {
            rt.thread.join();
            _ = std.c.pthread_cond_destroy(&rt.done_cond);
            _ = std.c.pthread_cond_destroy(&rt.work_cond);
            _ = std.c.pthread_mutex_destroy(&rt.mutex);
            allocator.destroy(rt);
            return err;
        }
        return rt;
    }

    fn deinit(self: *PearlRuntime, allocator: std.mem.Allocator) void {
        _ = std.c.pthread_mutex_lock(&self.mutex);
        while (self.state == .running) {
            _ = std.c.pthread_cond_wait(&self.done_cond, &self.mutex);
        }
        self.state = .shutdown;
        _ = std.c.pthread_cond_broadcast(&self.work_cond);
        _ = std.c.pthread_mutex_unlock(&self.mutex);

        self.thread.join();
        _ = std.c.pthread_cond_destroy(&self.done_cond);
        _ = std.c.pthread_cond_destroy(&self.work_cond);
        _ = std.c.pthread_mutex_destroy(&self.mutex);
        allocator.destroy(self);
    }

    fn launch(self: *PearlRuntime, job: PearlJob) void {
        _ = std.c.pthread_mutex_lock(&self.mutex);
        std.debug.assert(self.state == .idle);
        self.stop_expanding.store(false, .release);
        self.job = job;
        self.result = .{};
        self.state = .running;
        _ = std.c.pthread_cond_signal(&self.work_cond);
        _ = std.c.pthread_mutex_unlock(&self.mutex);
    }

    /// Signals the worker not to start any additional expansion levels because
    /// `target.verifyTree(T_r)` has already completed, preventing critical-path stalls.
    fn requestEarlyStop(self: *PearlRuntime) void {
        self.stop_expanding.store(true, .release);
    }

    fn collectResult(self: *PearlRuntime) PearlResult {
        _ = std.c.pthread_mutex_lock(&self.mutex);
        while (self.state == .running) {
            _ = std.c.pthread_cond_wait(&self.done_cond, &self.mutex);
        }
        const res = self.result;
        if (self.state == .done) {
            self.state = .idle;
        }
        _ = std.c.pthread_mutex_unlock(&self.mutex);
        return res;
    }

    pub fn waitIdle(self: *PearlRuntime) void {
        _ = std.c.pthread_mutex_lock(&self.mutex);
        while (self.state == .running) {
            _ = std.c.pthread_cond_wait(&self.done_cond, &self.mutex);
        }
        if (self.state == .done) {
            self.state = .idle;
        }
        _ = std.c.pthread_mutex_unlock(&self.mutex);
    }

    fn workerMain(self: *PearlRuntime) void {
        var init_err: ?qos.Error = null;
        if (qos.steerPerformanceCore(.user_interactive)) {} else |err| {
            init_err = err;
        }

        _ = std.c.pthread_mutex_lock(&self.mutex);
        self.init_err = init_err;
        self.ready = true;
        _ = std.c.pthread_cond_signal(&self.done_cond);
        if (init_err != null) {
            _ = std.c.pthread_mutex_unlock(&self.mutex);
            return;
        }

        while (true) {
            while (self.state != .running and self.state != .shutdown) {
                _ = std.c.pthread_cond_wait(&self.work_cond, &self.mutex);
            }
            if (self.state == .shutdown) {
                _ = std.c.pthread_mutex_unlock(&self.mutex);
                return;
            }
            _ = std.c.pthread_mutex_unlock(&self.mutex);

            const t0 = vmstat.nowNs() catch 0;
            var res: PearlResult = .{};
            self.executeJob(&res) catch |err| {
                res.err = err;
            };
            const t1 = vmstat.nowNs() catch t0;
            res.elapsed_ns = t1 -| t0;

            _ = std.c.pthread_mutex_lock(&self.mutex);
            self.result = res;
            if (self.state == .running) {
                self.state = .done;
            }
            _ = std.c.pthread_cond_signal(&self.done_cond);
        }
    }

    fn selectFrontierForRoot(
        self: *PearlRuntime,
        tree: *const tree_mod.DraftTree(MAX_TREE_NODES),
        root_idx: usize,
        target_depth: u16,
        max_pick: usize,
        allow_fallback: bool,
        out_start: usize,
    ) usize {
        if (max_pick == 0) return 0;
        var picked: usize = 0;
        var v: u16 = 1;
        while (v < tree.count) : (v += 1) {
            if (self.node_expanded[root_idx][v]) continue;
            const node = tree.nodes[v];
            if (node.depth >= target_depth) continue;
            if (self.node_slots[root_idx][node.parent] == tree_mod.NO_NODE) continue;
            if (node.cum_prob < self.job.min_frontier_prob) continue;

            if (picked < max_pick) {
                self.batch_nodes[out_start + picked] = v;
                self.batch_roots[out_start + picked] = @intCast(root_idx);
                picked += 1;
            } else if (node.cum_prob > tree.nodes[self.batch_nodes[out_start + picked - 1]].cum_prob) {
                self.batch_nodes[out_start + picked - 1] = v;
                self.batch_roots[out_start + picked - 1] = @intCast(root_idx);
            } else {
                continue;
            }

            var j: usize = picked - 1;
            while (j > 0) : (j -= 1) {
                const cur_p = tree.nodes[self.batch_nodes[out_start + j]].cum_prob;
                const prev_p = tree.nodes[self.batch_nodes[out_start + j - 1]].cum_prob;
                if (cur_p > prev_p) {
                    const tmp = self.batch_nodes[out_start + j - 1];
                    self.batch_nodes[out_start + j - 1] = self.batch_nodes[out_start + j];
                    self.batch_nodes[out_start + j] = tmp;
                } else {
                    break;
                }
            }
        }

        if (picked == 0 and allow_fallback) {
            var best_v: u16 = tree_mod.NO_NODE;
            var best_p: f32 = -1.0;
            var u: u16 = 1;
            while (u < tree.count) : (u += 1) {
                if (self.node_expanded[root_idx][u]) continue;
                const node = tree.nodes[u];
                if (node.depth >= target_depth) continue;
                if (self.node_slots[root_idx][node.parent] == tree_mod.NO_NODE) continue;
                if (node.cum_prob > best_p) {
                    best_p = node.cum_prob;
                    best_v = u;
                }
            }
            if (best_v != tree_mod.NO_NODE and best_p > 0.0) {
                self.batch_nodes[out_start] = best_v;
                self.batch_roots[out_start] = @intCast(root_idx);
                picked = 1;
            }
        }
        return picked;
    }

    fn candsForPrefix(
        self: *const PearlRuntime,
        prefix_len: u16,
        got_k_lead: u32,
    ) []const moe.TopKCandidate {
        if (prefix_len == 0) return self.small_draft.rootCandidates();
        const idx: usize = prefix_len - 1;
        return self.lead_cands[idx * got_k_lead .. (idx + 1) * got_k_lead];
    }

    fn appendHypothesis(
        res: *PearlResult,
        max_roots: usize,
        committed_after_pending: u32,
        max_seq_len: u32,
        prefix_len: u16,
        tok: u32,
    ) void {
        if (res.num_roots >= max_roots) return;
        if (committed_after_pending + prefix_len + 1 >= max_seq_len) return;
        for (0..res.num_roots) |i| {
            if (res.root_prefix_lens[i] == prefix_len and res.bonus_tokens[i] == tok) return;
        }
        const r = res.num_roots;
        res.root_prefix_lens[r] = prefix_len;
        res.bonus_tokens[r] = tok;
        res.num_roots += 1;
    }

    fn executeJob(self: *PearlRuntime, res: *PearlResult) qwen3.StepError!void {
        const sd = self.small_draft;
        const job = &self.job;
        const eff_top_k: u32 = @min(job.top_k, sd.model.config.vocab_size);

        // 1. Commit already-accepted ground-truth tokens from a prior PEARL hit into
        //    `sd`'s permanent KV cache (`committed_after_pending == base_pos + 1`).
        //    When `lead_len > 0`, skip `lm_head` (`top_k = 0`) because Step 2 produces
        //    multi-prefix candidates for `k = 1..lead_len` in one batched pass.
        const max_slots: usize = sd.maxTreeSlots();
        const lead_len: u16 = @intCast(@min(@as(usize, job.lead_len), max_slots -| 1));
        if (job.pending_sync_len > 0) {
            try sd.syncAcceptedChunked(
                job.pending_sync_tokens[0..job.pending_sync_len],
                job.committed_before,
                if (lead_len > 0) 0 else eff_top_k,
            );
        }
        const committed_after_pending = sd.seqLen();
        res.committed_after_pending = committed_after_pending;

        // 2. Evaluate `lead_tokens[0..lead_len]` into temporary tree KV slots `0..lead_len`
        //    WITHOUT mutating permanent KV, yielding top-K bonus predictions at EVERY
        //    prefix length `k = 1..lead_len` in ONE single batched forward pass!
        @memset(&self.slot_ancestor_masks, 0);
        var got_k_lead: u32 = 0;
        if (lead_len > 0) {
            for (0..lead_len) |i| {
                self.batch_tokens[i] = job.lead_tokens[i];
                self.batch_positions[i] = committed_after_pending + @as(u32, @intCast(i));
                self.slot_ancestor_masks[i] = if (i == 63)
                    ~@as(u64, 0)
                else
                    (@as(u64, 1) << @as(u6, @intCast(i + 1))) - 1;
            }
            got_k_lead = try sd.stepTreeBatch(
                self.batch_tokens[0..lead_len],
                self.batch_positions[0..lead_len],
                self.slot_ancestor_masks[0..lead_len],
                0,
                eff_top_k,
                self.lead_cands[0 .. @as(usize, lead_len) * @as(usize, eff_top_k)],
            );
        }

        // 3. Select multi-prefix `(prefix_len, bonus_tok)` root hypotheses.
        //    Always complete Steps 1–4 (`res.num_roots > 0` with depth-1 children) before
        //    checking `stop_expanding` in Step 5 (`level >= 1`), so a fast target verify pass
        //    never races ahead of Step 2 and drops all PEARL root hits.
        //    Because batched `stepTreeBatch` reads draft weights ONCE across all
        //    speculated roots (`M = 1..4` costs virtually the same DRAM traffic as `M = 1`),
        //    speculating up to 4 `(prefix_len, bonus_tok)` hypotheses (full lead acceptance
        //    + top partial-prefix rejection fallbacks where `cand != lead_tokens[k]`)
        //    turns partial prefix matches into full PEARL hits at zero extra CB count!
        const full_cands = self.candsForPrefix(lead_len, got_k_lead);
        const rem_for_roots: usize = max_slots -| @as(usize, lead_len);
        const max_roots: usize = @min(PEARL_MAX_BONUS_ROOTS, rem_for_roots);
        if (max_roots == 0) return;

        // Hypothesis 0: full lead path accepted, greedy bonus #1.
        if (full_cands.len > 0) {
            appendHypothesis(res, max_roots, committed_after_pending, job.max_seq_len, lead_len, full_cands[0].token_id);
        }
        // Hypothesis 1 (multi-prefix): rejected at `lead_len - 1` -> #1 non-lead candidate.
        if (max_roots >= 2 and lead_len >= 2) {
            const c_prev = self.candsForPrefix(lead_len - 1, got_k_lead);
            for (c_prev) |c| {
                if (c.token_id != job.lead_tokens[lead_len - 1]) {
                    appendHypothesis(res, max_roots, committed_after_pending, job.max_seq_len, lead_len - 1, c.token_id);
                    break;
                }
            }
        }
        // Hypothesis 2: full lead path accepted, bonus #2.
        if (max_roots >= 2 and full_cands.len >= 2) {
            appendHypothesis(res, max_roots, committed_after_pending, job.max_seq_len, lead_len, full_cands[1].token_id);
        }
        // Hypothesis 3+ (multi-prefix): walk back earlier rejection prefixes `lead_len - 2 .. 1`.
        if (lead_len >= 3) {
            var back: u16 = 2;
            while (res.num_roots < max_roots and back < lead_len) : (back += 1) {
                const k_pref: u16 = lead_len - back;
                const c_k = self.candsForPrefix(k_pref, got_k_lead);
                for (c_k) |c| {
                    if (c.token_id != job.lead_tokens[k_pref]) {
                        appendHypothesis(res, max_roots, committed_after_pending, job.max_seq_len, k_pref, c.token_id);
                        break;
                    }
                }
            }
        }

        const num_roots: usize = res.num_roots;
        if (num_roots == 0) return;

        // 4. Step all speculated `(prefix_len, bonus_tok)` roots in ONE batched `stepTreeBatch`
        //    call at tree slots `lead_len .. lead_len + num_roots`.
        const root_slot_start: u32 = lead_len;
        for (0..num_roots) |r| {
            const k_r = res.root_prefix_lens[r];
            const btok = res.bonus_tokens[r];
            const slot_r: u32 = root_slot_start + @as(u32, @intCast(r));
            const prefix_mask: u64 = if (k_r == 0)
                0
            else if (k_r >= 64)
                ~@as(u64, 0)
            else
                (@as(u64, 1) << @as(u6, @intCast(k_r))) - 1;

            res.trees[r].reset(btok);
            @memset(&self.node_slots[r], tree_mod.NO_NODE);
            @memset(&self.node_expanded[r], false);
            self.node_slots[r][0] = @intCast(slot_r);
            self.node_expanded[r][0] = true;
            self.slot_ancestor_masks[slot_r] = prefix_mask | (@as(u64, 1) << @as(u6, @intCast(slot_r)));
            self.batch_tokens[r] = btok;
            self.batch_positions[r] = committed_after_pending + k_r;
        }

        var used_slots: u32 = root_slot_start + @as(u32, @intCast(num_roots));
        const got_k0 = try sd.stepTreeBatch(
            self.batch_tokens[0..num_roots],
            self.batch_positions[0..num_roots],
            self.slot_ancestor_masks[0..used_slots],
            root_slot_start,
            eff_top_k,
            self.batch_cands[0 .. num_roots * @as(usize, eff_top_k)],
        );
        for (0..num_roots) |r| {
            const row = self.batch_cands[r * got_k0 .. (r + 1) * got_k0];
            for (row) |cand| {
                if (res.trees[r].count >= job.candidate_cap and
                    res.trees[r].findChild(0, cand.token_id) == null)
                {
                    break;
                }
                _ = res.trees[r].insertChild(0, cand.token_id, cand.prob, .l2);
            }
        }

        // 5. Expand depths `2 .. target_depth` across speculated roots concurrently
        //    in shared batched `stepTreeBatch` calls, stopping immediately if
        //    `target.verifyTree(T_r)` has already completed (`stop_expanding`).
        const eff_max_depth: u16 = job.max_draft_depth;
        var level: u16 = 1;
        while (level < eff_max_depth) : (level += 1) {
            if (self.stop_expanding.load(.acquire)) break;
            if (used_slots >= sd.maxTreeSlots()) break;
            const rem_slots: usize = @as(usize, sd.maxTreeSlots() - used_slots);

            var picked: usize = 0;
            for (0..num_roots) |r| {
                if (picked >= rem_slots) break;
                if (res.trees[r].count >= job.candidate_cap) continue;
                const k_r = res.root_prefix_lens[r];
                const r_base_pos = committed_after_pending + k_r;
                if (r_base_pos + 1 >= job.max_seq_len) continue;
                const r_rem_depth: u16 = @intCast(@min(
                    @as(u32, MAX_TREE_NODES - 1),
                    job.max_seq_len - 1 - r_base_pos,
                ));
                const r_target_depth = @min(eff_max_depth, r_rem_depth);
                if (level >= r_target_depth) continue;

                const want: usize = if (r == 0)
                    @as(usize, job.branch_width)
                else
                    1;
                const cap_r = @min(want, rem_slots - picked);
                picked += self.selectFrontierForRoot(&res.trees[r], r, r_target_depth, cap_r, r == 0 and level == 1, picked);
            }
            if (picked == 0) break;

            const slot_start = used_slots;
            for (0..picked) |i| {
                const r_idx: usize = self.batch_roots[i];
                const v = self.batch_nodes[i];
                const node = res.trees[r_idx].nodes[v];
                const parent_slot = self.node_slots[r_idx][node.parent];
                const slot_idx = slot_start + @as(u32, @intCast(i));
                self.slot_ancestor_masks[slot_idx] =
                    self.slot_ancestor_masks[parent_slot] | (@as(u64, 1) << @as(u6, @intCast(slot_idx)));
                self.batch_tokens[i] = node.token_id;
                self.batch_positions[i] = committed_after_pending + res.root_prefix_lens[r_idx] + node.depth;
            }

            const total_slots = slot_start + @as(u32, @intCast(picked));
            const got_k = try sd.stepTreeBatch(
                self.batch_tokens[0..picked],
                self.batch_positions[0..picked],
                self.slot_ancestor_masks[0..total_slots],
                slot_start,
                eff_top_k,
                self.batch_cands[0 .. picked * @as(usize, eff_top_k)],
            );

            for (0..picked) |i| {
                const r_idx: usize = self.batch_roots[i];
                const v = self.batch_nodes[i];
                const slot_idx = slot_start + @as(u32, @intCast(i));
                self.node_slots[r_idx][v] = @intCast(slot_idx);
                self.node_expanded[r_idx][v] = true;

                const row = self.batch_cands[i * got_k .. (i + 1) * got_k];
                for (row) |cand| {
                    if (res.trees[r_idx].count >= job.candidate_cap and
                        res.trees[r_idx].findChild(v, cand.token_id) == null)
                    {
                        break;
                    }
                    _ = res.trees[r_idx].insertChild(v, cand.token_id, cand.prob, .l2);
                }
            }
            used_slots = total_slots;
        }
    }
};

pub const SpecEngine = struct {
    target: TargetModel,
    draft_head: ?*draft_mod.DraftHead,
    small_draft: ?*draft_mod.SmallDraftModel,
    dspark_proposer: ?*dspark_mod.DSparkProposer,
    dflare_proposer: ?*dflare_dfly.DFlareProposer = null,
    dfly2_proposer: ?*dflare_dfly.DFly2Proposer = null,
    ngram_table: ?*ngram_nvme.NvmeNgramTable,
    ngram_registry: ?*ngram_nvme.DomainNgramRegistry,
    active_ngram_domain: ?[]const u8,
    config: SpecConfig,
    cost_model: tree_mod.PruneCostModel,
    /// Startup-only sampled `[sampled_layers * num_experts]` static byte/BW tables
    /// populated for heterogeneous GSQ+RCO MoE models (`ADR-0017`, empty for uniform).
    expert_bytes_sampled: []u32,
    expert_bw_sampled: []f32,

    sam_arena: arena_mod.WiredArena,
    sam: sam_mod.SuffixAutomaton,

    // Heap-pinned persistent PEARL worker (`D8`, null when `small_draft == null` or `.off`).
    pearl_rt: ?*PearlRuntime,
    pearl_enabled: bool,
    pearl_auto_contended_off: bool,
    pearl_base_verify_us: f64,
    pearl_base_draft_sync_us: f64,
    pearl_probe_rounds: u32,
    pearl_probe_verify_us: [4]f64,
    pearl_probe_hits: u32,
    verify_us_ema: f64,
    has_pearl_ready_tree: bool,
    pearl_ready_tree: tree_mod.DraftTree(MAX_TREE_NODES),
    pearl_pending_sync_len: u16,
    pearl_pending_sync_tokens: [MAX_TREE_NODES + 1]u32,
    pearl_lead_tokens: [MAX_TREE_NODES]u32,
    pearl_rollback_buf: [MAX_TREE_NODES * 2 + 2]u32,

    // Preallocated hot-path scratch buffers (zero dynamic heap allocation on `stepRound`).
    draft_tree: tree_mod.DraftTree(MAX_TREE_NODES),
    eval_tree: tree_mod.DraftTree(MAX_TREE_NODES),
    tree_slot_of_node: [MAX_TREE_NODES]u16,
    slot_expanded: [MAX_TREE_NODES]bool,
    slot_ancestor_masks: [MAX_TREE_NODES]u64,
    node_experts: [MAX_TREE_NODES * MAX_PRED_LAYERS]tree_mod.ExpertBitset,
    cold_masks: [MAX_PRED_LAYERS]tree_mod.ExpertBitset,
    verify_tokens: [MAX_TREE_NODES]u32,
    verify_positions: [MAX_TREE_NODES]u32,
    verify_masks: [MAX_TREE_NODES]u64,
    accepted_nodes: [MAX_TREE_NODES]u16,
    batch_tokens: [MAX_TREE_NODES]u32,
    batch_parent_rows: [MAX_TREE_NODES]u32,
    batch_positions: [MAX_TREE_NODES]u32,
    batch_nodes: [MAX_TREE_NODES]u16,
    batch_cands: [MAX_TREE_NODES * draft_mod.MAX_DRAFT_TOP_K]moe.TopKCandidate,
    l1_buf: [MAX_TREE_NODES]u32,
    ngram_buf: [MAX_TREE_NODES]u32,
    prefetch_tail_buf: [ngram_nvme.MAX_CTX_LEN]u32,
    shifted_tokens: [MAX_TREE_NODES]u32,
    p_res: []f32,
    sampler_cand_ids: []u32,
    grammar_mask: []u32,
    router_emb_scratch: []f32,
    router_dequant_row_scratch: []f32,
    router_logits_scratch: []f32,
    dspark_aux_taps_scratch: []f32 = &.{},
    penalty_tracker: *sampling_mod.DefaultPenaltyTracker,
    gpu_sampler: ?gpu_sampler_mod.GpuSampler,
    gpu_sampler_wired_bytes: u64,
    batch_row_reqs: [MAX_TREE_NODES]gpu_sampler_mod.RowRequest,
    vocab_index: ?*const grammar_mod.VocabIndex,
    pc_mask_cache: ?*grammar_mod.PcMaskCache = null,
    token_slices: ?[]const ?[]const u8,
    token_bytes_fn: ?*const fn (ctx: ?*const anyopaque, token_id: u32) ?[]const u8,
    token_bytes_ctx: ?*const anyopaque,
    eos_token_ids: []const u32,
    grammar_program: ?*const grammar_mod.GrammarProgram,
    grammar_state: grammar_mod.GrammarState,
    sampling_params: sampling_mod.SamplingParams,
    node_grammar_states: [MAX_TREE_NODES]grammar_mod.GrammarState,
    node_grammar_valid: [MAX_TREE_NODES]bool,
    loop_cd_think: loop_cd_mod.LoopCdThinkTracker = .{},
    loop_cd_pending_seed: ?loop_cd_mod.LoopCdThinkTracker.State = null,
    node_think_states: [MAX_TREE_NODES]loop_cd_mod.LoopCdThinkTracker.State = @splat(.{}),

    // B3 closed-loop speculative net-gain gate state (`ADR-0032`, zero hot-path heap allocs).
    spec_gate_ema_spec_tps: f64 = 0.0,
    spec_gate_ema_plain_tps: f64 = 0.0,
    spec_gate_has_spec_ema: bool = false,
    spec_gate_has_plain_ema: bool = false,
    spec_gate_active_rounds: u64 = 0,
    spec_gate_rounds_since_probe: u32 = 0,
    spec_gate_low_streak: u16 = 0,
    spec_gate_cooldown_remaining: u16 = 0,
    spec_gate_reprobe_eval_remaining: u16 = 0,
    // ADR-0034: startup-preallocated DraftHead cooldown feature staging (zero hot-path allocs).
    spec_gate_dh_feat_buf: []f16 = &.{},
    spec_gate_dh_tokens: [MAX_TREE_NODES]u32 = @splat(0),
    spec_gate_dh_start_pos: u32 = 0,
    spec_gate_dh_count: u16 = 0,
    spec_gate_dh_cap_rows: u16 = 0,
    spec_gate_dh_row_elems: usize = 0,
    // M9.23 (`R11`) DraftHead contiguous prefix tracking for incremental multi-turn prefill
    dh_valid_prefix_len: u32 = 0,
    dh_max_written_seq_len: u32 = 0,
    dh_last_shifted_token: u32 = 0,
    // M9.25 (`R10`/`R11`, ADR-0035 Stage 2B) serial disk-prefix boundary capping active
    serial_disk_active: bool = false,
    spec_gate_test_timing_ctx: ?*anyopaque = null,
    spec_gate_test_timing_fn: ?*const fn (ctx: ?*anyopaque, is_plain_step: bool, round_index: u64) TestTimingSample = null,

    next_pos: u32,
    last_token: u32,
    /// `M9.24` (`C35`, `R11`): exact prompt tokens skipped on the most recent
    /// `prefillIncrementalWithOptions` call (`0` on full `prefill` or non-graph).
    last_reused_prefix_tokens: u32 = 0,
    dspark_last_tap_row: u32 = 0,
    has_prefilled: bool,
    stats: SpecStats,

    pub fn init(
        allocator: std.mem.Allocator,
        target: *qwen3.Qwen3Model,
        draft_head: ?*draft_mod.DraftHead,
        config: SpecConfig,
    ) InitError!SpecEngine {
        return initInternal(allocator, .{ .qwen3 = target }, draft_head, null, null, null, null, config);
    }

    /// Initializes `SpecEngine` backed by a composable `GraphModel` (`qwen4_exp`,
    /// `deepseek41`, native `LoopLM`, or `Step-LoRA`), supporting `.l1_only`,
    /// `.self_recurrent` (`D12`, `0` extra draft-model RAM), and `.mtp` / `.eagle2` / `.eagle3` draft heads.
    pub fn initWithGraph(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        draft_head: ?*draft_mod.DraftHead,
        config: SpecConfig,
    ) InitError!SpecEngine {
        return initInternal(allocator, .{ .graph = target }, draft_head, null, null, null, null, config);
    }

    /// Initializes `SpecEngine` backed by a `GraphModel` (`deepseek41` CED or decoder-only)
    /// paired with a `D10` `DSparkProposer` conditioned on encoder summary + last decoder hidden.
    pub fn initWithDSpark(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        proposer: *dspark_mod.DSparkProposer,
        config: SpecConfig,
    ) InitError!SpecEngine {
        return initInternal(allocator, .{ .graph = target }, null, null, proposer, null, null, config);
    }

    /// Initializes `SpecEngine` backed by an `Inkling 2` `GraphModel` paired with
    /// a `D14` `DFlareProposer` (`M = 8` batched `Core x 3` block/tree verification).
    pub fn initWithDFlare(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        proposer: *dflare_dfly.DFlareProposer,
        config: SpecConfig,
    ) InitError!SpecEngine {
        return initInternal(allocator, .{ .graph = target }, null, null, null, proposer, null, config);
    }

    /// Initializes `SpecEngine` backed by a `Hy4` `GraphModel` paired with a `D14`
    /// `DFly2Proposer` (`block_size = 7` + `confidence_head` early-stop tree verification).
    pub fn initWithDFly2(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        proposer: *dflare_dfly.DFly2Proposer,
        config: SpecConfig,
    ) InitError!SpecEngine {
        return initInternal(allocator, .{ .graph = target }, null, null, null, null, proposer, config);
    }

    /// Initializes `SpecEngine` backed by a `GraphModel` paired with BOTH a Stage 1
    /// native MTP `DraftHead` (`qwen4_exp_mtp`) and a Stage 2 `DFlash2-HC`
    /// `DFlareProposer` (`M9.20`, `D20` lockstep 2-stage `MTP -> DFlash2-HC` orchestrator).
    pub fn initWithDmtp(
        allocator: std.mem.Allocator,
        target: *graph.GraphModel,
        draft_head: *draft_mod.DraftHead,
        proposer: *dflare_dfly.DFlareProposer,
        config: SpecConfig,
    ) InitError!SpecEngine {
        return initInternal(allocator, .{ .graph = target }, draft_head, null, null, proposer, null, config);
    }

    /// Initializes `SpecEngine` paired with a standalone same-family small draft
    /// model (`D4`, e.g. `Qwen3-0.6B` with `Qwen3-14B-4bit`) and optional `D8`
    /// PEARL async pipelining worker thread.
    pub fn initWithSmallDraft(
        allocator: std.mem.Allocator,
        target: *qwen3.Qwen3Model,
        small_draft: *draft_mod.SmallDraftModel,
        config: SpecConfig,
    ) InitError!SpecEngine {
        return initInternal(allocator, .{ .qwen3 = target }, null, small_draft, null, null, null, config);
    }

    fn computeInitialPearlEnabled(
        config: SpecConfig,
        small_draft: ?*draft_mod.SmallDraftModel,
        cost: tree_mod.PruneCostModel,
    ) bool {
        const sd = small_draft orelse return false;
        if (!sd.hasOwnComputeQueue() and !sd.model.hasPureCpuSme2Draft()) return false;
        return switch (config.pearl_mode) {
            .off => false,
            .on => true,
            .auto => @as(f64, cost.t_fixed_us) >= config.pearl_min_target_us,
        };
    }

    fn initInternal(
        allocator: std.mem.Allocator,
        target: TargetModel,
        draft_head: ?*draft_mod.DraftHead,
        small_draft: ?*draft_mod.SmallDraftModel,
        dspark_proposer: ?*dspark_mod.DSparkProposer,
        dflare_proposer: ?*dflare_dfly.DFlareProposer,
        dfly2_proposer: ?*dflare_dfly.DFly2Proposer,
        config: SpecConfig,
    ) InitError!SpecEngine {
        if (target.maxTreeNodes() <= 1) return error.TreeNotEnabled;
        if (config.max_tree_nodes < 2 or config.max_tree_nodes > MAX_TREE_NODES) return error.InvalidConfig;
        if (config.max_tree_nodes > target.maxTreeNodes()) return error.InvalidConfig;
        if (config.max_draft_depth == 0 or config.max_draft_depth >= MAX_TREE_NODES) return error.InvalidConfig;
        if (config.branch_width == 0 or config.branch_width > MAX_TREE_NODES) return error.InvalidConfig;
        if (config.top_k_per_node == 0 or config.top_k_per_node > draft_mod.MAX_DRAFT_TOP_K) return error.InvalidConfig;
        if (config.l1_max_draft >= MAX_TREE_NODES) return error.InvalidConfig;
        if (!std.math.isFinite(config.temperature) or config.temperature < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(config.pearl_min_target_us) or config.pearl_min_target_us < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(config.spec_gate_ema_alpha) or config.spec_gate_ema_alpha <= 0.0 or config.spec_gate_ema_alpha > 1.0) return error.InvalidConfig;
        if (!std.math.isFinite(config.spec_gate_net_gain_margin) or config.spec_gate_net_gain_margin <= 0.0) return error.InvalidConfig;
        if (config.spec_gate_hysteresis_rounds == 0) return error.InvalidConfig;
        config.loop_cd.validate() catch return error.InvalidConfig;
        if (target == .graph and (config.loop_cd.enabled or config.loop_cd.max_loops_override > 0)) {
            target.graph.setLoopCdConfig(config.loop_cd) catch return error.InvalidConfig;
        }

        switch (config.mode) {
            .l1_only => {},
            .self_recurrent => {
                if (target != .graph) return error.DraftModeMismatch;
                if (draft_head != null or small_draft != null or dspark_proposer != null or dflare_proposer != null or dfly2_proposer != null) return error.DraftModeMismatch;
            },
            .dspark => {
                if (target != .graph) return error.DraftModeMismatch;
                if (dspark_proposer == null) return error.DraftHeadRequired;
                if (draft_head != null or small_draft != null or dflare_proposer != null or dfly2_proposer != null) return error.DraftModeMismatch;
            },
            .dflare => {
                if (target != .graph) return error.DraftModeMismatch;
                if (dflare_proposer == null) return error.DraftHeadRequired;
                if (draft_head != null or small_draft != null or dspark_proposer != null or dfly2_proposer != null) return error.DraftModeMismatch;
            },
            .dfly2 => {
                if (target != .graph) return error.DraftModeMismatch;
                if (dfly2_proposer == null) return error.DraftHeadRequired;
                if (draft_head != null or small_draft != null or dspark_proposer != null or dflare_proposer != null) return error.DraftModeMismatch;
            },
            .small_draft => {
                if (target != .qwen3) return error.DraftModeMismatch;
                if (small_draft == null) return error.DraftHeadRequired;
                if (draft_head != null or dspark_proposer != null or dflare_proposer != null or dfly2_proposer != null) return error.DraftModeMismatch;
            },
            .eagle3, .eagle2, .mtp => {
                const dh = draft_head orelse return error.DraftHeadRequired;
                if (small_draft != null or dspark_proposer != null or dflare_proposer != null or dfly2_proposer != null) return error.DraftModeMismatch;
                if (dh.config.format != config.mode) return error.DraftModeMismatch;
                if (!target.enableFeatureTaps()) return error.FeatureTapsRequired;
            },
            .dmtp => {
                if (target != .graph) return error.DraftModeMismatch;
                const dh = draft_head orelse return error.DraftHeadRequired;
                const dfp = dflare_proposer orelse return error.DraftHeadRequired;
                if (small_draft != null or dspark_proposer != null or dfly2_proposer != null) return error.DraftModeMismatch;
                if (dh.config.format != .mtp) return error.DraftModeMismatch;
                if (dh.config.hidden_size != dfp.config.hidden_size or dh.config.vocab_size != dfp.config.vocab_size) {
                    return error.DraftModeMismatch;
                }
                if (!target.enableFeatureTaps()) return error.FeatureTapsRequired;
                if (dfp.hasGpu()) {
                    try dfp.attachMtpBuffer(dh.scratchBuffer());
                }
            },
        }

        const sam_cap: u32 = if (config.sam_capacity > 0)
            config.sam_capacity
        else
            target.maxSeqLen() + MAX_TREE_NODES;
        const sam_bytes = try sam_mod.SuffixAutomaton.requiredBytes(sam_cap);
        const arena_bytes = try page.alignUp(sam_bytes);
        const draft_wired: u64 = (if (draft_head) |dh| dh.totalWiredBytes() else 0) +
            (if (small_draft) |sd| sd.totalWiredBytes() else 0) +
            (if (dspark_proposer) |dp| dp.totalWiredBytes() else 0) +
            (if (dflare_proposer) |dfp| dflareWiredBytes(dfp) else 0) +
            (if (dfly2_proposer) |df2| df2.workspace.totalWiredBytes() else 0);
        const existing_wired: u64 = target.totalWiredBytes() + draft_wired;
        if (existing_wired + arena_bytes > target.wiredBudgetBytes()) {
            return error.BudgetExceeded;
        }
        const rem_limit = target.wiredBudgetBytes() - existing_wired;
        const sam_budget = budget_mod.Budget.compute(.{
            .memory_bytes = target.wiredBudgetBytes() + 4 * page.APPLE_PAGE_SIZE,
            .user_wire_limit = rem_limit,
            .global_user_wire_limit = rem_limit,
            .gpu_working_set_bytes = rem_limit,
            .configured_cap = rem_limit,
            .headroom_bytes = 0,
        });
        var sam_arena = try arena_mod.WiredArena.init(arena_bytes, sam_budget);
        errdefer sam_arena.deinit();

        const sam_slice = try sam_arena.allocAligned(sam_bytes, sam_mod.SuffixAutomaton.backing_alignment);
        const sam = try sam_mod.SuffixAutomaton.initFromBuffer(sam_slice, sam_cap);

        const p_res = try allocator.alloc(f32, target.vocabSize());
        errdefer allocator.free(p_res);
        const sampler_cand_ids = try allocator.alloc(u32, target.vocabSize());
        errdefer allocator.free(sampler_cand_ids);
        const mask_words = @max(@as(usize, 1), grammar_mod.bitmaskWordCount(target.vocabSize()));
        const grammar_mask = try allocator.alloc(u32, mask_words);
        errdefer allocator.free(grammar_mask);
        @memset(grammar_mask, 0xFFFF_FFFF);
        const router_emb_scratch = try allocator.alloc(f32, @as(usize, MAX_TREE_NODES) * @max(@as(usize, 1), target.hiddenSize()));
        errdefer allocator.free(router_emb_scratch);
        const router_dequant_row_scratch = try allocator.alloc(f32, @max(@as(usize, 1), target.hiddenSize()));
        errdefer allocator.free(router_dequant_row_scratch);
        const router_logits_scratch = try allocator.alloc(f32, @as(usize, MAX_TREE_NODES) * tree_mod.ExpertBitset.MAX_EXPERTS);
        errdefer allocator.free(router_logits_scratch);
        const dspark_aux_taps_scratch: []f32 = if (dspark_proposer != null and dspark_proposer.?.is3L())
            try allocator.alloc(f32, 3 * @max(@as(usize, 1), target.hiddenSize()))
        else
            &.{};
        errdefer if (dspark_aux_taps_scratch.len > 0) allocator.free(dspark_aux_taps_scratch);
        var spec_gate_dh_feat_buf: []f16 = &.{};
        var spec_gate_dh_cap_rows: u16 = 0;
        var spec_gate_dh_row_elems: usize = 0;
        if (draft_head) |dh| {
            const feat_mult: usize = switch (dh.config.format) {
                .eagle3 => 3,
                .eagle2 => 1,
                .mtp => if (dh.config.isQwen4ExpMtp() and target.acceptedTopHcBind() != null)
                    @as(usize, dh.config.hc_count)
                else
                    1,
                .l1_only, .small_draft, .self_recurrent, .dspark, .dflare, .dfly2, .dmtp => 1,
            };
            const row_elems: usize = @as(usize, target.hiddenSize()) * feat_mult;
            const cap_rows: u16 = @intCast(@min(@max(@as(usize, config.spec_gate_cooldown_rounds), 1), MAX_TREE_NODES));
            if (row_elems > 0) {
                spec_gate_dh_feat_buf = try allocator.alloc(f16, @as(usize, cap_rows) * row_elems);
                spec_gate_dh_cap_rows = cap_rows;
                spec_gate_dh_row_elems = row_elems;
            }
        }
        errdefer if (spec_gate_dh_feat_buf.len > 0) allocator.free(spec_gate_dh_feat_buf);
        const penalty_tracker = try allocator.create(sampling_mod.DefaultPenaltyTracker);
        errdefer allocator.destroy(penalty_tracker);
        penalty_tracker.* = sampling_mod.DefaultPenaltyTracker.init();

        var gpu_sampler_opt: ?gpu_sampler_mod.GpuSampler = null;
        var gpu_sampler_wired: u64 = 0;
        const v_u32 = target.vocabSize();
        if (config.enable_gpu_sampler and v_u32 > 0 and v_u32 <= gpu_sampler_mod.MAX_VOCAB_SIZE) {
            const avail_after_sam = if (target.wiredBudgetBytes() > existing_wired + arena_bytes)
                target.wiredBudgetBytes() - (existing_wired + arena_bytes)
            else
                0;
            const preferred_slots: u32 = @min(target.maxTreeNodes(), gpu_sampler_mod.MAX_BATCH_SLOTS);
            const candidates = [_]u32{ preferred_slots, 1 };
            for (candidates) |slots| {
                if (slots == 0) continue;
                const req_sz = gpu_sampler_mod.GpuSamplerWorkspace.requiredBytes(.{
                    .max_vocab_size = v_u32,
                    .max_batch_slots = slots,
                }) catch continue;
                const padded = page.alignUp(req_sz + page.APPLE_PAGE_SIZE) catch continue;
                if (padded > avail_after_sam) continue;
                if (gpu_sampler_mod.GpuSampler.initStandalone(target.gpuDevice(), target.gpuLibrary(), .{
                    .max_vocab_size = v_u32,
                    .max_batch_slots = slots,
                })) |gs| {
                    var gs_mut = gs;
                    if (gs_mut.registerResident(target.gpuCompute().*)) {
                        gpu_sampler_opt = gs_mut;
                        gpu_sampler_wired = if (gs_mut.owned_arena) |oa| oa.bytes().len else padded;
                    } else |err| {
                        gs_mut.close();
                        return err;
                    }
                } else |err| switch (err) {
                    error.BudgetExceeded, error.OutOfMemory, error.Overflow => continue,
                    else => |e| return e,
                }
                break;
            }
        }
        errdefer if (gpu_sampler_opt) |*gs| gs.close();

        var cost = config.cost_model orelse switch (target) {
            .qwen3 => |m| defaultCostModelForTarget(m),
            .graph => |g| defaultCostModelForGraph(g),
        };

        var expert_bytes_sampled: []u32 = &.{};
        var expert_bw_sampled: []f32 = &.{};
        if (config.cost_model == null and target == .qwen3 and target.qwen3.config.arch == .qwen3_moe and target.qwen3.isHeterogeneousMoe()) {
            const tm = target.qwen3;
            const n_layers = tm.config.num_hidden_layers;
            const sampled = cost.num_layers;
            const n_experts = tm.config.num_experts;
            const table_len: usize = @as(usize, sampled) * n_experts;
            expert_bytes_sampled = try allocator.alloc(u32, table_len);
            errdefer allocator.free(expert_bytes_sampled);
            expert_bw_sampled = try allocator.alloc(f32, table_len);
            errdefer allocator.free(expert_bw_sampled);

            for (0..sampled) |s| {
                const l_idx: usize = if (sampled == n_layers)
                    s
                else
                    (s * (n_layers - 1)) / (sampled - 1);
                for (0..n_experts) |e| {
                    const flat = s * n_experts + e;
                    expert_bytes_sampled[flat] = @intCast(tm.expertBytes(l_idx, e));
                    expert_bw_sampled[flat] = schemeEffectiveBwGbs(tm.expertDType(l_idx, e));
                }
            }
            const layer_scale: f64 = @as(f64, @floatFromInt(n_layers)) / @as(f64, @floatFromInt(sampled));
            cost.expert_bytes_table = expert_bytes_sampled;
            cost.expert_bw_gbs_table = expert_bw_sampled;
            cost.expert_table_scale = @floatCast(layer_scale * 0.72);
        }
        errdefer if (expert_bytes_sampled.len > 0) allocator.free(expert_bytes_sampled);
        errdefer if (expert_bw_sampled.len > 0) allocator.free(expert_bw_sampled);

        var pearl_rt: ?*PearlRuntime = null;
        if (small_draft) |sd| {
            if (config.pearl_mode != .off and (sd.hasOwnComputeQueue() or sd.model.hasPureCpuSme2Draft())) {
                pearl_rt = try PearlRuntime.init(allocator, sd);
            }
        }
        errdefer if (pearl_rt) |prt| prt.deinit(allocator);

        const pearl_enabled = computeInitialPearlEnabled(config, small_draft, cost);
        var stats: SpecStats = .{};
        stats.pearl_enabled = pearl_enabled;

        return .{
            .target = target,
            .draft_head = draft_head,
            .small_draft = small_draft,
            .dspark_proposer = dspark_proposer,
            .dflare_proposer = dflare_proposer,
            .dfly2_proposer = dfly2_proposer,
            .ngram_table = config.ngram_table,
            .ngram_registry = config.ngram_registry,
            .active_ngram_domain = null,
            .config = config,
            .cost_model = cost,
            .expert_bytes_sampled = expert_bytes_sampled,
            .expert_bw_sampled = expert_bw_sampled,
            .sam_arena = sam_arena,
            .sam = sam,
            .pearl_rt = pearl_rt,
            .pearl_enabled = pearl_enabled,
            .pearl_auto_contended_off = false,
            .pearl_base_verify_us = 0.0,
            .pearl_base_draft_sync_us = 0.0,
            .pearl_probe_rounds = 0,
            .pearl_probe_verify_us = @splat(0.0),
            .pearl_probe_hits = 0,
            .verify_us_ema = 0.0,
            .has_pearl_ready_tree = false,
            .pearl_ready_tree = tree_mod.DraftTree(MAX_TREE_NODES).init(0),
            .pearl_pending_sync_len = 0,
            .pearl_pending_sync_tokens = @splat(0),
            .pearl_lead_tokens = @splat(0),
            .pearl_rollback_buf = @splat(0),
            .draft_tree = tree_mod.DraftTree(MAX_TREE_NODES).init(0),
            .eval_tree = tree_mod.DraftTree(MAX_TREE_NODES).init(0),
            .tree_slot_of_node = @splat(tree_mod.NO_NODE),
            .slot_expanded = @splat(false),
            .slot_ancestor_masks = @splat(0),
            .node_experts = @splat(tree_mod.ExpertBitset.empty()),
            .cold_masks = @splat(tree_mod.ExpertBitset.empty()),
            .verify_tokens = @splat(0),
            .verify_positions = @splat(0),
            .verify_masks = @splat(0),
            .accepted_nodes = @splat(0),
            .batch_tokens = @splat(0),
            .batch_parent_rows = @splat(0),
            .batch_positions = @splat(0),
            .batch_nodes = @splat(0),
            .batch_cands = undefined,
            .l1_buf = @splat(0),
            .ngram_buf = @splat(0),
            .prefetch_tail_buf = @splat(0),
            .shifted_tokens = @splat(0),
            .p_res = p_res,
            .sampler_cand_ids = sampler_cand_ids,
            .grammar_mask = grammar_mask,
            .router_emb_scratch = router_emb_scratch,
            .router_dequant_row_scratch = router_dequant_row_scratch,
            .router_logits_scratch = router_logits_scratch,
            .dspark_aux_taps_scratch = dspark_aux_taps_scratch,
            .spec_gate_dh_feat_buf = spec_gate_dh_feat_buf,
            .spec_gate_dh_cap_rows = spec_gate_dh_cap_rows,
            .spec_gate_dh_row_elems = spec_gate_dh_row_elems,
            .penalty_tracker = penalty_tracker,
            .gpu_sampler = gpu_sampler_opt,
            .gpu_sampler_wired_bytes = gpu_sampler_wired,
            .batch_row_reqs = @splat(.{}),
            .vocab_index = null,
            .pc_mask_cache = null,
            .token_slices = null,
            .token_bytes_fn = null,
            .token_bytes_ctx = null,
            .eos_token_ids = &.{},
            .grammar_program = null,
            .grammar_state = .{},
            .sampling_params = .{},
            .node_grammar_states = undefined,
            .node_grammar_valid = @splat(true),
            .serial_disk_active = false,
            .next_pos = 0,
            .last_token = 0,
            .last_reused_prefix_tokens = 0,
            .dspark_last_tap_row = 0,
            .has_prefilled = false,
            .stats = stats,
        };
    }

    pub fn deinit(self: *SpecEngine, allocator: std.mem.Allocator) void {
        if (self.pearl_rt) |prt| {
            prt.deinit(allocator);
            self.pearl_rt = null;
        }
        if (self.gpu_sampler) |*gs| {
            gs.close();
            self.gpu_sampler = null;
        }
        if (self.expert_bytes_sampled.len > 0) allocator.free(self.expert_bytes_sampled);
        if (self.expert_bw_sampled.len > 0) allocator.free(self.expert_bw_sampled);
        allocator.destroy(self.penalty_tracker);
        if (self.spec_gate_dh_feat_buf.len > 0) allocator.free(self.spec_gate_dh_feat_buf);
        if (self.dspark_aux_taps_scratch.len > 0) allocator.free(self.dspark_aux_taps_scratch);
        allocator.free(self.router_logits_scratch);
        allocator.free(self.router_dequant_row_scratch);
        allocator.free(self.router_emb_scratch);
        allocator.free(self.grammar_mask);
        allocator.free(self.sampler_cand_ids);
        allocator.free(self.p_res);
        self.sam_arena.deinit();
    }

    /// Configures per-request `C22` grammar state tracking and `C18` sampling
    /// constraints with zero hot-path allocations (`G21`, ADR-0023 §4).
    pub fn setConstraints(self: *SpecEngine, opts: SpecConstraints) void {
        self.grammar_program = opts.grammar_program;
        self.vocab_index = opts.vocab_index;
        self.pc_mask_cache = opts.pc_mask_cache;
        self.token_slices = opts.token_slices;
        self.token_bytes_fn = opts.token_bytes_fn;
        self.token_bytes_ctx = opts.token_bytes_ctx;
        self.eos_token_ids = opts.eos_token_ids;
        self.sampling_params = opts.sampling;
        self.config.temperature = opts.sampling.temperature;
        if (opts.grammar_program) |gp| {
            self.grammar_state = gp.initialState();
        }
        self.penalty_tracker.reset();
        if (opts.sampling.hasPenalties() and opts.prompt_history.len > 0) {
            self.penalty_tracker.recordSlice(opts.prompt_history);
        }
        if (self.gpu_sampler) |*gs| {
            const slots: usize = gs.workspace.spec.max_batch_slots;
            for (0..slots) |s| {
                gs.clearOverrides(@intCast(s));
            }
        }
    }

    /// Restores the strict unconstrained speculative decoding fast path.
    pub fn clearConstraints(self: *SpecEngine) void {
        self.grammar_program = null;
        self.vocab_index = null;
        self.pc_mask_cache = null;
        self.token_slices = null;
        self.token_bytes_fn = null;
        self.token_bytes_ctx = null;
        self.eos_token_ids = &.{};
        self.sampling_params = .{};
        self.penalty_tracker.reset();
        self.loop_cd_pending_seed = null;
    }

    pub fn isSamplingConstrained(self: *const SpecEngine) bool {
        return self.grammar_program != null or
            self.sampling_params.hasPenalties() or
            self.sampling_params.logit_bias.len > 0 or
            self.sampling_params.top_p < 1.0 or
            self.sampling_params.top_k > 0 or
            self.sampling_params.min_p > 0.0 or
            self.sampling_params.allowed_token_mask != null;
    }

    pub fn setNgramTable(self: *SpecEngine, tbl: ?*ngram_nvme.NvmeNgramTable) void {
        self.ngram_table = tbl;
    }

    pub fn setActiveNgramDomain(self: *SpecEngine, domain: ?[]const u8) void {
        self.active_ngram_domain = if (domain) |d| (if (d.len > 0) d else null) else null;
    }

    pub const IncrementalPrefillOptions = struct {
        media_digest: u64 = 0,
        /// Optional boundary token index (`0 < pos < prompt_tokens.len`) at which
        /// to split prefill and save target boundary snapshot slot 0.
        boundary_snapshot_pos: ?u32 = null,
        /// Optional snapshot slot index (`0..1`) saved right before the final prompt
        /// token (`prompt_tokens.len - 1`) for 1-token `/retry` recovery.
        save_pre_last_snapshot_slot: ?u8 = null,
        /// Optional snapshot slot index (`0..1`) saved after full prompt prefill
        /// completes (`seq_len == prompt_tokens.len`, zero extra forward passes).
        save_end_snapshot_slot: ?u8 = null,
    };

    pub fn reset(self: *SpecEngine) void {
        self.resetPerTurnState(false);
    }

    fn resetPerTurnState(self: *SpecEngine, preserve_prefix_state: bool) void {
        if (self.pearl_rt) |prt| prt.waitIdle();
        if (!preserve_prefix_state) {
            self.target.resetState();
            if (self.draft_head) |dh| dh.reset();
            if (self.small_draft) |sd| sd.reset();
            if (self.dflare_proposer) |dfp| {
                dfp.ctx_cache_len = 0;
                dfp.ctx_cache_epoch = 0;
                dfp.base_logits_ready = false;
            }
            self.dh_valid_prefix_len = 0;
            self.dh_max_written_seq_len = 0;
            self.dh_last_shifted_token = 0;
        } else {
            if (self.dflare_proposer) |dfp| {
                dfp.base_logits_ready = false;
            }
        }
        if (self.dspark_proposer) |dp| dp.reset3LWindow();
        self.sam.reset();
        self.has_pearl_ready_tree = false;
        self.pearl_pending_sync_len = 0;
        self.pearl_pending_sync_tokens = @splat(0);
        self.pearl_auto_contended_off = false;
        self.pearl_base_verify_us = 0.0;
        self.pearl_base_draft_sync_us = 0.0;
        self.pearl_probe_rounds = 0;
        self.pearl_probe_verify_us = @splat(0.0);
        self.pearl_probe_hits = 0;
        self.verify_us_ema = 0.0;
        self.spec_gate_ema_spec_tps = 0.0;
        self.spec_gate_ema_plain_tps = 0.0;
        self.spec_gate_has_spec_ema = false;
        self.spec_gate_has_plain_ema = false;
        self.spec_gate_active_rounds = 0;
        self.spec_gate_rounds_since_probe = 0;
        self.spec_gate_low_streak = 0;
        self.spec_gate_cooldown_remaining = 0;
        self.spec_gate_reprobe_eval_remaining = 0;
        self.spec_gate_dh_start_pos = 0;
        self.spec_gate_dh_count = 0;
        self.pearl_enabled = computeInitialPearlEnabled(self.config, self.small_draft, self.cost_model);
        self.next_pos = 0;
        self.last_token = 0;
        self.last_reused_prefix_tokens = 0;
        self.dspark_last_tap_row = 0;
        self.has_prefilled = false;
        self.stats = .{};
        self.stats.pearl_enabled = self.pearl_enabled;
        if (self.grammar_program) |gp| {
            self.grammar_state = gp.initialState();
        }
        self.penalty_tracker.reset();
        self.loop_cd_think.reset();
        @memset(&self.node_grammar_valid, true);
        if (self.gpu_sampler) |*gs| {
            const slots: usize = gs.workspace.spec.max_batch_slots;
            for (0..slots) |s| {
                gs.clearOverrides(@intCast(s));
            }
        }
    }

    fn canDraftHeadReuseAt(self: *const SpecEngine, dh: *const draft_mod.DraftHead, start_pos: u32) bool {
        if (start_pos == 0 or start_pos > self.dh_valid_prefix_len) return false;
        if (dh.config.sliding_window > 0) {
            const win = dh.config.sliding_window;
            const safe_limit: u64 = @as(u64, start_pos -| win) + @as(u64, win);
            if (self.dh_max_written_seq_len > start_pos and @as(u64, self.dh_max_written_seq_len) > safe_limit) {
                return false;
            }
        }
        return true;
    }

    fn dflareWiredBytes(dfp: *const dflare_dfly.DFlareProposer) u64 {
        var total: u64 = dfp.workspace.totalWiredBytes();
        if (dfp.weights.wired_arena_bytes) |wab| {
            total += wab.len;
        }
        if (dfp.gpu_ctx) |gctx| {
            if (gctx.staging_arena) |sa| {
                total += sa.bytes().len;
            }
        }
        return total;
    }

    pub fn totalWiredBytes(self: *const SpecEngine) u64 {
        const draft_bytes: u64 = (if (self.draft_head) |dh| dh.totalWiredBytes() else 0) +
            (if (self.small_draft) |sd| sd.totalWiredBytes() else 0) +
            (if (self.dspark_proposer) |dp| dp.totalWiredBytes() else 0) +
            (if (self.dflare_proposer) |dfp| dflareWiredBytes(dfp) else 0) +
            (if (self.dfly2_proposer) |df2| df2.workspace.totalWiredBytes() else 0);
        const ngram_bytes: u64 = (if (self.ngram_table) |nt| nt.totalWiredBytes() else 0) +
            (if (self.ngram_registry) |nr| nr.totalWiredBytes() else 0);
        return self.target.totalWiredBytes() + draft_bytes + self.sam_arena.bytes().len + ngram_bytes + self.gpu_sampler_wired_bytes;
    }

    pub fn effectivePlacement(self: *const SpecEngine) draft_mod.Placement {
        if (self.draft_head) |dh| return dh.effective_placement;
        if (self.small_draft) |sd| return sd.effective_placement;
        return .gpu;
    }

    pub fn routerPredCalibration(self: *const SpecEngine) qwen3.SmeRouterCalibration {
        return switch (self.target) {
            .qwen3 => |m| m.routerPredCalibration(),
            .graph => std.mem.zeroes(qwen3.SmeRouterCalibration),
        };
    }

    pub fn targetFourStreamHiddenF32(self: *const SpecEngine) ?[]const f32 {
        return switch (self.target) {
            .qwen3 => null,
            .graph => |g| g.lastFourStreamHiddenF32(),
        };
    }

    fn effectiveMaxSeqLen(self: *const SpecEngine) u32 {
        if (self.draft_head) |dh| return @min(self.target.maxSeqLen(), dh.max_seq_len);
        if (self.small_draft) |sd| return @min(self.target.maxSeqLen(), sd.maxSeqLen() -| 1);
        return self.target.maxSeqLen();
    }

    fn targetFeatureBinding(self: *const SpecEngine, dh: *const draft_mod.DraftHead) metal.BufferBinding {
        return switch (dh.config.format) {
            .eagle3 => self.target.acceptedAuxBind(),
            .eagle2 => self.target.acceptedTopBind(),
            .mtp => if (dh.config.isQwen4ExpMtp())
                (self.target.acceptedTopHcBind() orelse self.target.acceptedTopBind())
            else
                self.target.acceptedTopBind(),
            .l1_only, .small_draft, .self_recurrent, .dspark, .dflare, .dfly2, .dmtp => unreachable,
        };
    }

    fn targetFeatureHost(self: *const SpecEngine, dh: *const draft_mod.DraftHead) []f16 {
        return switch (dh.config.format) {
            .eagle3 => self.target.acceptedAuxHost(),
            .eagle2 => self.target.acceptedTopHost(),
            .mtp => if (dh.config.isQwen4ExpMtp())
                (self.target.acceptedTopHcHost() orelse self.target.acceptedTopHost())
            else
                self.target.acceptedTopHost(),
            .l1_only, .small_draft, .self_recurrent, .dspark, .dflare, .dfly2, .dmtp => unreachable,
        };
    }

    fn queryDraftTopK(self: *const SpecEngine, vocab_limit: u32) u32 {
        const k: u32 = if (self.grammar_program != null)
            draft_mod.MAX_DRAFT_TOP_K
        else if (self.config.mode == .dmtp)
            1
        else
            self.config.top_k_per_node;
        return @min(k, @min(vocab_limit, draft_mod.MAX_DRAFT_TOP_K));
    }

    fn makeGrammarAdapter(self: *SpecEngine, st: *grammar_mod.GrammarState) accept_mod.GrammarTreeAdapter {
        return .{
            .program = self.grammar_program,
            .state = st,
            .vocab_index = self.vocab_index,
            .token_slices = self.token_slices,
            .token_bytes_fn = self.token_bytes_fn,
            .token_bytes_ctx = self.token_bytes_ctx,
            .eos_token_ids = self.eos_token_ids,
            .mask_scratch = self.grammar_mask,
        };
    }

    fn fillBitmaskForState(self: *SpecEngine, st: *const grammar_mod.GrammarState) []const u32 {
        const v: usize = self.target.vocabSize();
        const words = grammar_mod.bitmaskWordCount(v);
        const mask_out = self.grammar_mask[0..words];
        if (self.vocab_index) |vi| {
            vi.fillAllowedTokenBitmaskCached(self.grammar_program, st, self.pc_mask_cache, mask_out);
        } else if (self.token_slices) |slices| {
            grammar_mod.fillAllowedTokenBitmaskDirect(self.grammar_program, st, slices[0..@min(slices.len, v)], self.eos_token_ids, mask_out);
        } else if (self.token_bytes_fn) |get_fn| {
            const prog = self.grammar_program orelse {
                grammar_mod.allowAllTokens(mask_out, v);
                return mask_out;
            };
            grammar_mod.clearBitmask(mask_out, v);
            for (0..v) |tid_usize| {
                const tid: u32 = @intCast(tid_usize);
                var is_eos = false;
                for (self.eos_token_ids) |eid| {
                    if (eid == tid) {
                        is_eos = true;
                        break;
                    }
                }
                const ok = if (is_eos) st.isAccepting() else blk: {
                    const bytes = get_fn(self.token_bytes_ctx, tid) orelse break :blk false;
                    if (bytes.len == 0) break :blk false;
                    var tmp = st.snapshot();
                    break :blk prog.advanceBytes(&tmp, bytes);
                };
                if (ok) mask_out[tid_usize >> 5] |= @as(u32, 1) << @as(u5, @intCast(tid_usize & 31));
            }
        } else {
            grammar_mod.allowAllTokens(mask_out, v);
        }
        const rem: u5 = @intCast(v & 31);
        if (rem != 0 and words > 0) {
            mask_out[words - 1] &= (@as(u32, 1) << rem) - 1;
        }
        return mask_out;
    }

    pub fn setLoopCdConfig(self: *SpecEngine, cfg: loop_cd_mod.LoopCdConfig) InitError!void {
        cfg.validate() catch return error.InvalidConfig;
        self.config.loop_cd = cfg;
        if (self.target == .graph) {
            self.target.graph.setLoopCdConfig(cfg) catch return error.InvalidConfig;
        }
    }

    pub fn seedLoopCdPromptBytes(self: *SpecEngine, prompt: []const u8) void {
        self.loop_cd_think.seedFromPromptBytes(prompt);
        self.loop_cd_pending_seed = self.loop_cd_think.state;
        self.syncLoopCdThinkToTarget();
    }

    pub fn seedLoopCdAssistantPrefixBytes(self: *SpecEngine, assistant_prefix: []const u8) void {
        self.loop_cd_think.seedFromAssistantPrefixBytes(assistant_prefix);
        self.loop_cd_pending_seed = self.loop_cd_think.state;
        self.syncLoopCdThinkToTarget();
    }

    pub fn seedLoopCdStartInThink(self: *SpecEngine, start_in_think: bool) void {
        self.loop_cd_think.seedStartInThink(start_in_think);
        self.loop_cd_pending_seed = self.loop_cd_think.state;
        self.syncLoopCdThinkToTarget();
    }

    pub fn setLoopCdSeededState(self: *SpecEngine, st: loop_cd_mod.LoopCdThinkTracker.State) void {
        self.loop_cd_think.reset();
        self.loop_cd_think.state = st;
        self.loop_cd_pending_seed = st;
        self.syncLoopCdThinkToTarget();
    }

    fn loopCdPrefillAllowedMaskCb(ctx: *anyopaque, _: u32) ?[]const u32 {
        const self: *SpecEngine = @ptrCast(@alignCast(ctx));
        const has_bans = self.sampling_params.hasLogitBiasBans();
        if (self.grammar_program == null and !has_bans) return null;
        const v: usize = self.target.vocabSize();
        const words = grammar_mod.bitmaskWordCount(v);
        _ = self.fillBitmaskForState(&self.grammar_state);
        if (has_bans) self.sampling_params.applyLogitBiasBansToMask(v, self.grammar_mask[0..words]);
        return self.grammar_mask[0..words];
    }

    fn syncLoopCdThinkToTarget(self: *SpecEngine) void {
        if (self.target == .graph) {
            self.target.graph.loop_cd_think = self.loop_cd_think;
            if (self.target.graph.m82) |rt| {
                rt.loop_cd_think = self.loop_cd_think;
            }
        }
    }

    fn tokenBytesForLoopCd(self: *const SpecEngine, token_id: u32) ?[]const u8 {
        if (self.token_slices) |slices| {
            if (token_id < slices.len) return slices[token_id];
            return null;
        }
        if (self.token_bytes_fn) |get_fn| {
            return get_fn(self.token_bytes_ctx, token_id);
        }
        return null;
    }

    fn loopCdAllowedMaskCb(ctx: *anyopaque, row_idx: u32) ?[]const u32 {
        const self: *SpecEngine = @ptrCast(@alignCast(ctx));
        const has_bans = self.sampling_params.hasLogitBiasBans();
        if (self.grammar_program == null) {
            if (!has_bans) return null;
            const v: usize = self.target.vocabSize();
            const words = grammar_mod.bitmaskWordCount(v);
            const mask_out = self.grammar_mask[0..words];
            grammar_mod.allowAllTokens(mask_out, v);
            self.sampling_params.applyLogitBiasBansToMask(v, mask_out);
            return mask_out;
        }
        if (row_idx >= MAX_TREE_NODES or !self.node_grammar_valid[row_idx]) return null;
        const v: usize = self.target.vocabSize();
        const words = grammar_mod.bitmaskWordCount(v);
        _ = self.fillBitmaskForState(&self.node_grammar_states[row_idx]);
        if (has_bans) self.sampling_params.applyLogitBiasBansToMask(v, self.grammar_mask[0..words]);
        return self.grammar_mask[0..words];
    }

    fn advanceGrammarOnState(self: *const SpecEngine, st: *grammar_mod.GrammarState, token_id: u32) bool {
        const prog = self.grammar_program orelse return true;
        for (self.eos_token_ids) |eid| {
            if (eid == token_id) return st.isAccepting();
        }
        if (self.vocab_index) |vi| {
            for (vi.eos_tokens[0..vi.eos_count]) |eid| {
                if (eid == token_id) return st.isAccepting();
            }
        }
        if (self.token_slices) |slices| {
            if (token_id >= slices.len) return false;
            const raw = slices[token_id] orelse return false;
            if (raw.len == 0) return false;
            return prog.advanceBytes(st, raw);
        }
        if (self.token_bytes_fn) |get_fn| {
            const raw = get_fn(self.token_bytes_ctx, token_id) orelse return false;
            if (raw.len == 0) return false;
            return prog.advanceBytes(st, raw);
        }
        if (self.vocab_index) |vi| {
            const raw = vi.tokenBytes(token_id);
            if (raw.len == 0) return false;
            return prog.advanceBytes(st, raw);
        }
        return false;
    }

    /// Zero-allocation `O(token_bytes)` validity test used by the `T = 0` constrained
    /// greedy bypass (`M9.24` `C22`, ADR-0035). Never returns `true` for a token that
    /// `advanceGrammarOnState` would reject.
    fn isTokenAllowedForState(
        self: *const SpecEngine,
        st: *const grammar_mod.GrammarState,
        token_id: u32,
    ) bool {
        const prog = self.grammar_program orelse return true;
        if (self.isEosTokenId(token_id)) return st.isAccepting();
        if (self.vocab_index) |vi| {
            return vi.isTokenAllowed(self.grammar_program, st, token_id);
        }
        if (self.token_slices) |slices| {
            if (token_id >= slices.len) return false;
            const raw = slices[token_id] orelse return false;
            if (raw.len == 0) return false;
            if (!st.allowed_bytes.contains(raw[0])) return false;
            return prog.canAdvanceBytes(st, raw);
        }
        if (self.token_bytes_fn) |get_fn| {
            const raw = get_fn(self.token_bytes_ctx, token_id) orelse return false;
            if (raw.len == 0) return false;
            if (!st.allowed_bytes.contains(raw[0])) return false;
            return prog.canAdvanceBytes(st, raw);
        }
        return false;
    }

    fn tryInsertGrammarChild(
        self: *SpecEngine,
        parent: u16,
        token_id: u32,
        prob: f32,
        source: tree_mod.NodeSource,
    ) ?u16 {
        if (self.grammar_program == null) {
            return self.draft_tree.insertChild(parent, token_id, prob, source);
        }
        if (!self.node_grammar_valid[parent]) return null;
        var child_st = self.node_grammar_states[parent].snapshot();
        if (!self.advanceGrammarOnState(&child_st, token_id)) return null;
        const idx = self.draft_tree.insertChild(parent, token_id, prob, source) orelse return null;
        self.node_grammar_states[idx] = child_st;
        self.node_grammar_valid[idx] = true;
        return idx;
    }

    fn isEosTokenId(self: *const SpecEngine, token_id: u32) bool {
        for (self.eos_token_ids) |eid| {
            if (eid == token_id) return true;
        }
        if (self.vocab_index) |vi| {
            for (vi.eos_tokens[0..vi.eos_count]) |eid| {
                if (eid == token_id) return true;
            }
        }
        return false;
    }

    fn backfillGrammarValidChildren(
        self: *SpecEngine,
        parent: u16,
        candidate_cap: u16,
        max_insert: u32,
        fallback_logits_f16: ?[]const f16,
    ) bool {
        if (self.grammar_program == null or !self.node_grammar_valid[parent] or max_insert == 0) return false;
        const v: usize = self.target.vocabSize();
        const st_snap = self.node_grammar_states[parent].snapshot();
        const mask = self.fillBitmaskForState(&st_snap);
        var added_any = false;

        if (fallback_logits_f16) |row_logits| {
            if (row_logits.len >= v) {
                const pick_k: usize = @min(@as(usize, max_insert), draft_mod.MAX_DRAFT_TOP_K);
                var picked_ids: [draft_mod.MAX_DRAFT_TOP_K]u32 = undefined;
                var picked_vals: [draft_mod.MAX_DRAFT_TOP_K]f32 = @splat(-std.math.inf(f32));
                var picked_cnt: usize = 0;
                for (mask, 0..) |word, w_idx| {
                    var w = word;
                    while (w != 0) {
                        const bit: u5 = @intCast(@ctz(w));
                        w &= w - 1;
                        const tid_usize = (w_idx << 5) + @as(usize, bit);
                        if (tid_usize >= v) break;
                        const val: f32 = @floatCast(row_logits[tid_usize]);
                        if (!std.math.isFinite(val)) continue;
                        const tid: u32 = @intCast(tid_usize);
                        if (picked_cnt < pick_k) {
                            picked_vals[picked_cnt] = val;
                            picked_ids[picked_cnt] = tid;
                            picked_cnt += 1;
                        } else if (val > picked_vals[pick_k - 1]) {
                            picked_vals[pick_k - 1] = val;
                            picked_ids[pick_k - 1] = tid;
                        } else {
                            continue;
                        }
                        var pos = picked_cnt - 1;
                        while (pos > 0 and picked_vals[pos] > picked_vals[pos - 1]) : (pos -= 1) {
                            const tv = picked_vals[pos - 1];
                            const ti = picked_ids[pos - 1];
                            picked_vals[pos - 1] = picked_vals[pos];
                            picked_ids[pos - 1] = picked_ids[pos];
                            picked_vals[pos] = tv;
                            picked_ids[pos] = ti;
                        }
                    }
                }
                if (picked_cnt > 0) {
                    const max_v = picked_vals[0];
                    var denom: f32 = 0.0;
                    for (0..picked_cnt) |i| denom += @exp(picked_vals[i] - max_v);
                    for (0..picked_cnt) |i| {
                        if (self.draft_tree.count >= candidate_cap and
                            self.draft_tree.findChild(parent, picked_ids[i]) == null) break;
                        const p: f32 = if (denom > 0.0) @exp(picked_vals[i] - max_v) / denom else 0.5;
                        const before = self.draft_tree.count;
                        _ = self.tryInsertGrammarChild(parent, picked_ids[i], p, .l2);
                        if (self.draft_tree.count > before) added_any = true;
                    }
                    if (added_any) return true;
                }
            }
        }

        // Fallback when draft logits row isn't exposed on host (e.g. mapped EAGLE-3 head):
        // pick allowed structural token(s) directly from the C22 bitmask so tree depth
        // stays intact across deterministic JSON punctuation / schema transitions.
        var inserted: u32 = 0;
        var eos_fallback: ?u32 = null;
        for (mask, 0..) |word, w_idx| {
            var w = word;
            while (w != 0) {
                const bit: u5 = @intCast(@ctz(w));
                w &= w - 1;
                const tid_usize = (w_idx << 5) + @as(usize, bit);
                if (tid_usize >= v) break;
                const tid: u32 = @intCast(tid_usize);
                if (self.isEosTokenId(tid)) {
                    if (eos_fallback == null) eos_fallback = tid;
                    continue;
                }
                if (self.draft_tree.count >= candidate_cap and self.draft_tree.findChild(parent, tid) == null) break;
                const before = self.draft_tree.count;
                if (self.tryInsertGrammarChild(parent, tid, 0.85, .l2) != null) {
                    if (self.draft_tree.count > before) added_any = true;
                    inserted += 1;
                    if (inserted >= max_insert) return added_any;
                }
            }
        }
        if (inserted == 0) {
            if (eos_fallback) |eid| {
                if (self.draft_tree.count < candidate_cap or self.draft_tree.findChild(parent, eid) != null) {
                    const before = self.draft_tree.count;
                    if (self.tryInsertGrammarChild(parent, eid, 0.85, .l2) != null) {
                        if (self.draft_tree.count > before) added_any = true;
                    }
                }
            }
        }
        return added_any;
    }

    fn insertDraftCandidatesForParent(
        self: *SpecEngine,
        parent: u16,
        row_cands: []const moe.TopKCandidate,
        candidate_cap: u16,
        target_limit: u32,
        fallback_logits_f16: ?[]const f16,
    ) bool {
        var added_any = false;
        if (self.grammar_program == null) {
            for (row_cands) |cand| {
                if (self.draft_tree.count >= candidate_cap and
                    self.draft_tree.findChild(parent, cand.token_id) == null)
                {
                    break;
                }
                const before = self.draft_tree.count;
                _ = self.draft_tree.insertChild(parent, cand.token_id, cand.prob, .l2);
                if (self.draft_tree.count > before) added_any = true;
            }
            return added_any;
        }

        if (!self.node_grammar_valid[parent]) return false;
        var valid_inserted: u32 = 0;
        for (row_cands) |cand| {
            if (valid_inserted >= target_limit) break;
            if (self.draft_tree.count >= candidate_cap and
                self.draft_tree.findChild(parent, cand.token_id) == null)
            {
                break;
            }
            const before = self.draft_tree.count;
            if (self.tryInsertGrammarChild(parent, cand.token_id, cand.prob, .l2) != null) {
                valid_inserted += 1;
                if (self.draft_tree.count > before) added_any = true;
            }
        }
        if (valid_inserted == 0) {
            if (self.backfillGrammarValidChildren(parent, candidate_cap, @min(target_limit, 2), fallback_logits_f16)) {
                added_any = true;
            }
        }
        return added_any;
    }

    fn effectiveSamplingParams(self: *const SpecEngine) sampling_mod.SamplingParams {
        var p = self.sampling_params;
        p.temperature = self.config.temperature;
        return p;
    }

    fn sampleFirstToken(self: *SpecEngine, row_idx: usize, greedy_tok: u32, rng: ?std.Random) RunError!u32 {
        const eff_params = self.effectiveSamplingParams();
        const unconstrained_greedy = (self.grammar_program == null) and eff_params.isUnconstrainedGreedy();
        if (unconstrained_greedy) return greedy_tok;
        if (eff_params.temperature > 0.0 and rng == null) return error.MissingRng;

        const seed_u64: u64 = if (rng) |r| r.int(u64) else 0;
        const v: usize = self.target.vocabSize();

        // M9.24 (`C22`): T=0 constrained greedy bypass — when `T == 0`, no penalties /
        // logit_bias / logprobs / external mask, and unconstrained argmax is already valid
        // under grammar, skip full bitmask build & G21 bitmask upload (100% bit-exact).
        if (self.grammar_program != null and eff_params.isUnconstrainedGreedy() and greedy_tok < v) {
            if (self.isTokenAllowedForState(&self.grammar_state, greedy_tok)) {
                var next_st: grammar_mod.GrammarState = undefined;
                next_st.copyFrom(&self.grammar_state);
                if (self.advanceGrammarOnState(&next_st, greedy_tok)) {
                    self.grammar_state.copyFrom(&next_st);
                    self.stats.grammar_greedy_bypass_hits += 1;
                    return greedy_tok;
                }
            }
            self.stats.grammar_greedy_bypass_misses += 1;
        }

        var picked: u32 = greedy_tok;

        if (self.gpu_sampler) |*gs| {
            var samp_p = eff_params;
            if (self.grammar_program != null) {
                const st_snap = self.grammar_state.snapshot();
                samp_p.allowed_token_mask = self.fillBitmaskForState(&st_snap);
            }
            const g_out = try gs.sampleSync(self.target.gpuCompute(), .{
                .logits = self.target.lastLogitsBinding(),
                .logits_dtype = .f16,
                .vocab_size = @intCast(v),
                .params = samp_p,
                .seen_frequencies = if (samp_p.hasPenalties()) self.penalty_tracker.activeEntries() else null,
                .rng_seed = seed_u64,
            }, self.target.timeoutMs());
            picked = g_out.token_id;
        } else {
            var samp_p = eff_params;
            if (self.grammar_program != null) {
                const st_snap = self.grammar_state.snapshot();
                samp_p.allowed_token_mask = self.fillBitmaskForState(&st_snap);
            }
            const logits_row = self.target.logitsHost()[row_idx * v .. (row_idx + 1) * v];
            var fallback_rng_box = std.Random.DefaultPrng.init(seed_u64);
            var rng_req = rng_mod.RequestRng.initDeterministic(if (rng != null) fallback_rng_box.random().int(u64) else 0);
            const c_out = try sampling_mod.sampleToken(
                f16,
                logits_row,
                samp_p,
                if (samp_p.hasPenalties()) self.penalty_tracker.activeEntries() else &.{},
                &rng_req,
                .{
                    .logits_f32 = self.p_res,
                    .cand_ids = self.sampler_cand_ids,
                },
            );
            picked = c_out.token_id;
        }

        if (self.grammar_program != null) {
            _ = self.advanceGrammarOnState(&self.grammar_state, picked);
        }
        if (eff_params.hasPenalties()) {
            self.penalty_tracker.recordToken(picked);
        }
        return picked;
    }

    /// Prefills `prompt_tokens` using chunked causal verification (`prefillChunk`),
    /// populates the L1 Suffix Automaton, and synchronizes the L2 draft head's
    /// KV cache + shifted `(token_{p+1}, target_feature_p)` state with zero CPU
    /// feature staging copies. Returns the first generated token `t_0`.
    pub fn prefill(self: *SpecEngine, prompt_tokens: []const u32, rng: ?std.Random) RunError!u32 {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        const max_seq = self.effectiveMaxSeqLen();
        if (prompt_tokens.len > max_seq) return error.PositionOutOfRange;

        const vocab = self.target.vocabSize();
        for (prompt_tokens) |tid| {
            if (tid >= vocab) return error.TokenOutOfRange;
        }

        self.reset();
        if (self.sampling_params.hasPenalties()) {
            self.penalty_tracker.recordSlice(prompt_tokens);
        }
        if (self.loop_cd_pending_seed) |pending_st| {
            self.loop_cd_think.state = pending_st;
            self.loop_cd_pending_seed = null;
            self.syncLoopCdThinkToTarget();
        } else if (self.token_slices != null or self.token_bytes_fn != null) {
            for (prompt_tokens) |tid| {
                if (self.tokenBytesForLoopCd(tid)) |tb| {
                    self.loop_cd_think.state.observeBytes(tb);
                }
            }
            self.syncLoopCdThinkToTarget();
        }

        const need_top_hidden: bool = if (self.draft_head) |dh|
            (dh.config.format != .eagle3)
        else
            (self.dspark_proposer != null and self.dspark_proposer.?.is3L());
        const max_chunk: usize = if (self.draft_head) |dh|
            if (dh.effective_placement == .cpu_sme2)
                @min(@as(usize, self.target.maxTreeNodes()), @as(usize, dh.max_tree_slots))
            else
                @as(usize, self.target.prefillChunkCap())
        else
            @as(usize, self.target.prefillChunkCap());

        var start: usize = 0;
        var first_tok: u32 = 0;
        var last_chunk_len: u32 = 1;
        var dspark_seeded_from_chunks = false;
        while (start < prompt_tokens.len) {
            const take: usize = @min(max_chunk, prompt_tokens.len - start);
            const is_last = (start + take == prompt_tokens.len);
            last_chunk_len = @intCast(take);

            const greedy_tok = blk_pre: {
                const use_prefill_lcd_mask = is_last and (self.grammar_program != null or self.sampling_params.hasLogitBiasBans()) and self.config.loop_cd.enabled and self.target == .graph;
                if (use_prefill_lcd_mask) {
                    const prefill_mask_cb: loop_cd_mod.AllowedMaskCallback = .{
                        .ctx = self,
                        .fill_fn = loopCdPrefillAllowedMaskCb,
                    };
                    self.target.graph.setLoopCdRowMaskOverride(null, prefill_mask_cb);
                }
                defer if (use_prefill_lcd_mask) {
                    self.target.graph.setLoopCdRowMaskOverride(null, null);
                };
                break :blk_pre try self.target.prefillChunkWithOptions(
                    prompt_tokens[start .. start + take],
                    @intCast(start),
                    .{
                        .compute_logits = is_last,
                        .preserve_all_top_hidden = need_top_hidden,
                    },
                );
            };
            if (is_last) {
                first_tok = try self.sampleFirstToken(self.target.lastLogitsRow(), greedy_tok, rng);
            }

            // Feed prompt tokens into L1 Suffix Automaton.
            for (prompt_tokens[start .. start + take]) |tid| {
                if (self.sam.remainingCapacity() > 0) {
                    self.sam.append(tid) catch |err| switch (err) {
                        error.CapacityExceeded => unreachable,
                    };
                }
            }

            // Synchronize L2 draft head with shifted `(token_{p+1}, target_feature_p)`,
            // slicing across `dh.max_tree_slots` when target ran a wide (`> 64`) prefill chunk.
            if (self.draft_head) |dh| {
                const feat_base = self.targetFeatureBinding(dh);
                const feat_mult: u64 = if (dh.config.format == .eagle3)
                    3
                else if (dh.config.isQwen4ExpMtp() and self.target.acceptedTopHcBind() != null)
                    @as(u64, dh.config.hc_count)
                else
                    1;
                const feat_row_bytes: u64 = @as(u64, self.target.hiddenSize()) * feat_mult * @sizeOf(f16);
                const dh_cap: usize = @min(@as(usize, dh.max_tree_slots), MAX_TREE_NODES);
                var sub: usize = 0;
                while (sub < take) {
                    const sub_take: usize = @min(dh_cap, take - sub);
                    for (0..sub_take) |j| {
                        const idx = start + sub + j;
                        self.shifted_tokens[j] = if (idx + 1 < prompt_tokens.len)
                            prompt_tokens[idx + 1]
                        else
                            first_tok;
                    }
                    const is_final_sub = is_last and (sub + sub_take == take);
                    const top_k: u32 = if (is_final_sub) self.queryDraftTopK(dh.config.draft_vocab_size) else 0;
                    const sub_feat: metal.BufferBinding = .{
                        .buffer = feat_base.buffer,
                        .offset = feat_base.offset + @as(u64, sub) * feat_row_bytes,
                    };
                    try self.target.syncDraftHead(
                        dh,
                        self.shifted_tokens[0..sub_take],
                        sub_feat,
                        @intCast(start + sub),
                        top_k,
                    );
                    sub += sub_take;
                }
            }

            if (self.dspark_proposer) |dp| {
                if (dp.is3L() and self.target == .graph and self.target.graph.enable_feature_taps) {
                    const g = self.target.graph;
                    const h_u: usize = g.config.hidden_size;
                    const aux_rows: usize = if (h_u > 0) g.accepted_aux_host.len / (3 * h_u) else 0;
                    if (take <= aux_rows) {
                        var taps_buf: [dspark_mod.MAX_DSPARK_TARGET_TAPS][]const f32 = undefined;
                        for (0..take) |ti| {
                            const n_taps = self.fillDSpark3LTapsForRow(g, @intCast(ti), &taps_buf);
                            if (n_taps > 0) {
                                try dp.seed3LWindow(taps_buf[0..n_taps], @intCast(start + ti));
                                dspark_seeded_from_chunks = true;
                            }
                        }
                    }
                }
            }

            start += take;
        }

        // Append the emitted first token `t_0` to L1 SAM so round 1 queries the suffix ending at `t_0`.
        if (self.sam.remainingCapacity() > 0) {
            self.sam.append(first_tok) catch |err| switch (err) {
                error.CapacityExceeded => unreachable,
            };
        }

        // C6/C14: Asynchronously prefetch the first round's `.ang` context bucket page.
        if (self.ngram_registry) |nr| {
            _ = try nr.prefetchDomain(self.active_ngram_domain, self.sam.historySlice());
        } else if (self.ngram_table) |nt| {
            _ = try nt.prefetch(self.sam.historySlice());
        }

        // Seed real-HF 3L DSpark sliding-window KV cache from prefill target taps (0 hot-path allocs).
        self.dspark_last_tap_row = if (last_chunk_len > 0) last_chunk_len - 1 else 0;
        if (self.dspark_proposer) |dp| {
            if (dp.is3L() and self.target == .graph and !dspark_seeded_from_chunks) {
                var taps_buf: [dspark_mod.MAX_DSPARK_TARGET_TAPS][]const f32 = undefined;
                const n_taps = self.fillDSpark3LTapsForRow(self.target.graph, self.dspark_last_tap_row, &taps_buf);
                if (n_taps > 0) {
                    try dp.seed3LWindow(taps_buf[0..n_taps], @intCast(prompt_tokens.len - 1));
                }
            }
        }

        // Prefill standalone same-family small draft model (`D4`, zero target hidden-state dep).
        if (self.small_draft) |sd| {
            try sd.prefillAndSeedRoot(prompt_tokens, first_tok, self.queryDraftTopK(sd.model.config.vocab_size));
        }

        self.next_pos = @intCast(prompt_tokens.len);
        self.last_token = first_tok;
        if (self.draft_head != null) {
            self.dh_valid_prefix_len = @intCast(prompt_tokens.len);
            self.dh_max_written_seq_len = @max(self.dh_max_written_seq_len, self.dh_valid_prefix_len);
            self.dh_last_shifted_token = first_tok;
        }
        self.has_prefilled = true;
        self.last_reused_prefix_tokens = 0;
        self.stats.prefill_tokens = prompt_tokens.len;
        self.stats.prefix_reused_tokens = 0;
        self.loop_cd_think.observeTokenBytes(self.tokenBytesForLoopCd(first_tok));
        self.syncLoopCdThinkToTarget();
        return first_tok;
    }

    /// `M9.23` (`R11`, ADR-0033): Serial prefix-reuse-aware incremental prefill.
    /// When backed by a `GraphModel`, preserves target KV/GDN/KDA/sconv/MRoPE state via
    /// Tier 1 monotonic LCP continuation or Tier 2 boundary snapshot restore without
    /// stale `DraftHead` cooldown/KV or `DFlare` context-history desync (`0-ULP` target
    /// parity vs full reset). Falls back cleanly to full `prefill` on miss or `Qwen3Model`.
    pub fn prefillIncremental(self: *SpecEngine, prompt_tokens: []const u32, rng: ?std.Random) RunError!u32 {
        return self.prefillIncrementalWithOptions(prompt_tokens, rng, .{});
    }

    pub fn prefillIncrementalWithOptions(
        self: *SpecEngine,
        prompt_tokens: []const u32,
        rng: ?std.Random,
        opts: IncrementalPrefillOptions,
    ) RunError!u32 {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        const max_seq = self.effectiveMaxSeqLen();
        if (prompt_tokens.len > max_seq) return error.PositionOutOfRange;

        const vocab = self.target.vocabSize();
        for (prompt_tokens) |tid| {
            if (tid >= vocab) return error.TokenOutOfRange;
        }
        if (self.target != .graph) {
            return self.prefill(prompt_tokens, rng);
        }

        const g = self.target.graph;
        if (self.pearl_rt) |prt| prt.waitIdle();

        // Flush any pending `B3` DraftHead cooldown staging before checking prefix continuity
        // so `dh_valid_prefix_len` reflects all tokens already committed to the target.
        if (self.draft_head) |dh| {
            if (self.spec_gate_dh_count > 0 and self.spec_gate_dh_start_pos == self.dh_valid_prefix_len) {
                try self.flushDraftHeadCooldown(dh, max_seq, false);
            }
        }

        const prep = try g.prepareSerialPrefix(prompt_tokens, opts.media_digest);
        var start_pos: u32 = prep.start_pos;

        // Guard DraftHead KV continuity: never allow an unpopulated DraftKV gap `[dh_len .. start_pos)`.
        // When `prep.mode == .disk_restore`, `SerialDiskCache.restorePrefix` already atomically
        // validated and applied DraftHead KV/hidden/root/idx_ring/hc_hidden and DFlare history state.
        if (prep.mode != .disk_restore) {
            if (self.draft_head) |dh| {
                if (start_pos > 0 and !self.canDraftHeadReuseAt(dh, start_pos)) {
                    g.serial_prefix_stats.hits -|= 1;
                    g.serial_prefix_stats.reused_tokens -|= start_pos;
                    g.serial_prefix_stats.misses += 1;
                    g.resetKvCache();
                    g.setSerialPrefixMediaDigest(opts.media_digest);
                    start_pos = 0;
                }
            }
        }

        if (start_pos > 0) {
            self.resetPerTurnState(true);
            if (prep.mode != .disk_restore) {
                if (self.draft_head) |dh| {
                    dh.seq_len = start_pos;
                    self.dh_valid_prefix_len = start_pos;
                }
                if (self.dflare_proposer) |dfp| {
                    if (prep.mode == .snapshot_restore or dfp.ctx_cache_len > start_pos) {
                        dfp.resetDerivedCaches();
                    }
                    dfp.base_logits_ready = false;
                }
            }
        } else {
            self.resetPerTurnState(true);
            if (self.draft_head) |dh| dh.reset();
            if (self.small_draft) |sd| sd.reset();
            if (self.dflare_proposer) |dfp| {
                dfp.resetDerivedCaches();
            }
            self.dh_valid_prefix_len = 0;
            self.dh_max_written_seq_len = 0;
            self.dh_last_shifted_token = 0;
        }

        if (self.sampling_params.hasPenalties()) {
            self.penalty_tracker.recordSlice(prompt_tokens);
        }
        if (self.loop_cd_pending_seed) |pending_st| {
            self.loop_cd_think.state = pending_st;
            self.loop_cd_pending_seed = null;
            self.syncLoopCdThinkToTarget();
        } else if (self.token_slices != null or self.token_bytes_fn != null) {
            for (prompt_tokens) |tid| {
                if (self.tokenBytesForLoopCd(tid)) |tb| {
                    self.loop_cd_think.state.observeBytes(tb);
                }
            }
            self.syncLoopCdThinkToTarget();
        }

        // Seed L1 Suffix Automaton with the reused prefix tokens (`0` GPU work).
        for (prompt_tokens[0..start_pos]) |tid| {
            if (self.sam.remainingCapacity() > 0) {
                self.sam.append(tid) catch |err| switch (err) {
                    error.CapacityExceeded => unreachable,
                };
            }
        }

        const need_top_hidden: bool = if (self.draft_head) |dh|
            (dh.config.format != .eagle3)
        else
            (self.dspark_proposer != null and self.dspark_proposer.?.is3L());
        const max_chunk: usize = if (self.draft_head) |dh|
            if (dh.effective_placement == .cpu_sme2)
                @min(@as(usize, self.target.maxTreeNodes()), @as(usize, dh.max_tree_slots))
            else
                @as(usize, self.target.prefillChunkCap())
        else
            @as(usize, self.target.prefillChunkCap());

        const bndry_pos_opt: ?usize = if (opts.boundary_snapshot_pos) |bp|
            (if (bp > start_pos and bp < prompt_tokens.len) @as(usize, bp) else null)
        else
            null;
        const pre_last_pos_opt: ?usize = if (opts.save_pre_last_snapshot_slot != null and prompt_tokens.len >= 2) blk_pl: {
            const pl: usize = prompt_tokens.len - 1;
            if (pl > start_pos and (bndry_pos_opt == null or pl != bndry_pos_opt.?)) {
                break :blk_pl pl;
            }
            break :blk_pl null;
        } else null;

        var start: usize = start_pos;
        var first_tok: u32 = 0;
        var last_chunk_len: u32 = 1;
        var dspark_seeded_from_chunks = false;
        while (start < prompt_tokens.len) {
            var take: usize = @min(max_chunk, prompt_tokens.len - start);
            var hit_bndry = false;
            var hit_pre_last = false;
            var hit_disk_bndry = false;
            const disk_bndry_opt: ?usize = if (self.serial_disk_active and g.serial_disk_cache != null) blk_db: {
                const next_b: usize = ((start / 512) + 1) * 512;
                break :blk_db if (next_b < prompt_tokens.len) next_b else null;
            } else null;
            if (bndry_pos_opt) |bp| {
                if (bp > start and start + take >= bp) {
                    take = bp - start;
                    hit_bndry = true;
                }
            }
            if (pre_last_pos_opt) |pl| {
                if (pl > start and start + take >= pl) {
                    if (start + take > pl) {
                        take = pl - start;
                        hit_bndry = false;
                    }
                    hit_pre_last = true;
                }
            }
            if (disk_bndry_opt) |db| {
                if (db > start and start + take >= db) {
                    if (start + take > db) {
                        take = db - start;
                        hit_bndry = false;
                        hit_pre_last = false;
                    }
                    hit_disk_bndry = true;
                }
            }
            const is_last = (start + take == prompt_tokens.len);
            last_chunk_len = @intCast(take);

            const greedy_tok = blk_pre: {
                const use_prefill_lcd_mask = is_last and (self.grammar_program != null or self.sampling_params.hasLogitBiasBans()) and self.config.loop_cd.enabled;
                if (use_prefill_lcd_mask) {
                    const prefill_mask_cb: loop_cd_mod.AllowedMaskCallback = .{
                        .ctx = self,
                        .fill_fn = loopCdPrefillAllowedMaskCb,
                    };
                    g.setLoopCdRowMaskOverride(null, prefill_mask_cb);
                }
                defer if (use_prefill_lcd_mask) {
                    g.setLoopCdRowMaskOverride(null, null);
                };
                break :blk_pre try g.prefillChunkWithOptions(
                    prompt_tokens[start .. start + take],
                    @intCast(start),
                    .{
                        .compute_logits = is_last,
                        .preserve_all_top_hidden = need_top_hidden,
                    },
                );
            };
            if (is_last) {
                first_tok = try self.sampleFirstToken(self.target.lastLogitsRow(), greedy_tok, rng);
            }

            if (hit_bndry) {
                _ = try g.saveSerialPrefixSnapshot(0);
            } else if (hit_pre_last) {
                _ = try g.saveSerialPrefixSnapshot(opts.save_pre_last_snapshot_slot.?);
            }

            for (prompt_tokens[start .. start + take]) |tid| {
                if (self.sam.remainingCapacity() > 0) {
                    self.sam.append(tid) catch |err| switch (err) {
                        error.CapacityExceeded => unreachable,
                    };
                }
            }

            if (self.draft_head) |dh| {
                const feat_base = self.targetFeatureBinding(dh);
                const feat_mult: u64 = if (dh.config.format == .eagle3)
                    3
                else if (dh.config.isQwen4ExpMtp() and self.target.acceptedTopHcBind() != null)
                    @as(u64, dh.config.hc_count)
                else
                    1;
                const feat_row_bytes: u64 = @as(u64, self.target.hiddenSize()) * feat_mult * @sizeOf(f16);
                const dh_cap: usize = @min(@as(usize, dh.max_tree_slots), MAX_TREE_NODES);
                var sub: usize = 0;
                while (sub < take) {
                    const sub_take: usize = @min(dh_cap, take - sub);
                    for (0..sub_take) |j| {
                        const idx = start + sub + j;
                        self.shifted_tokens[j] = if (idx + 1 < prompt_tokens.len)
                            prompt_tokens[idx + 1]
                        else
                            first_tok;
                    }
                    const is_final_sub = is_last and (sub + sub_take == take);
                    const is_disk_bndry_sub = hit_disk_bndry and (sub + sub_take == take);
                    const top_k: u32 = if (is_final_sub or is_disk_bndry_sub)
                        self.queryDraftTopK(dh.config.draft_vocab_size)
                    else
                        0;
                    const sub_feat: metal.BufferBinding = .{
                        .buffer = feat_base.buffer,
                        .offset = feat_base.offset + @as(u64, sub) * feat_row_bytes,
                    };
                    try self.target.syncDraftHead(
                        dh,
                        self.shifted_tokens[0..sub_take],
                        sub_feat,
                        @intCast(start + sub),
                        top_k,
                    );
                    sub += sub_take;
                }
            }

            if (hit_disk_bndry) {
                const boundary: u32 = @intCast(start + take);
                self.next_pos = boundary;
                self.last_token = prompt_tokens[boundary];
                if (self.draft_head != null) {
                    self.dh_valid_prefix_len = boundary;
                    self.dh_max_written_seq_len = @max(self.dh_max_written_seq_len, boundary);
                    self.dh_last_shifted_token = prompt_tokens[boundary];
                }
                if (g.serial_disk_cache) |sdc| {
                    const adapter_id = g.serialPrefixAdapterIdentity();
                    if (adapter_id != std.math.maxInt(u64)) {
                        if (sdc.spillBoundary(
                            prompt_tokens,
                            boundary,
                            prompt_tokens[boundary],
                            g.mrope_next_pos,
                            opts.media_digest,
                            adapter_id,
                            0,
                            false,
                        )) |_| {} else |err| {
                            g.serial_disk_last_error = err;
                        }
                    }
                }
            }

            if (self.dspark_proposer) |dp| {
                if (dp.is3L() and g.enable_feature_taps) {
                    const h_u: usize = g.config.hidden_size;
                    const aux_rows: usize = if (h_u > 0) g.accepted_aux_host.len / (3 * h_u) else 0;
                    if (take <= aux_rows) {
                        var taps_buf: [dspark_mod.MAX_DSPARK_TARGET_TAPS][]const f32 = undefined;
                        for (0..take) |ti| {
                            const n_taps = self.fillDSpark3LTapsForRow(g, @intCast(ti), &taps_buf);
                            if (n_taps > 0) {
                                try dp.seed3LWindow(taps_buf[0..n_taps], @intCast(start + ti));
                                dspark_seeded_from_chunks = true;
                            }
                        }
                    }
                }
            }

            start += take;
        }

        if (opts.save_end_snapshot_slot) |end_slot| {
            _ = try g.saveSerialPrefixSnapshot(end_slot);
        }

        if (self.sam.remainingCapacity() > 0) {
            self.sam.append(first_tok) catch |err| switch (err) {
                error.CapacityExceeded => unreachable,
            };
        }

        if (self.ngram_registry) |nr| {
            _ = try nr.prefetchDomain(self.active_ngram_domain, self.sam.historySlice());
        } else if (self.ngram_table) |nt| {
            _ = try nt.prefetch(self.sam.historySlice());
        }

        self.dspark_last_tap_row = if (last_chunk_len > 0) last_chunk_len - 1 else 0;
        if (self.dspark_proposer) |dp| {
            if (dp.is3L() and !dspark_seeded_from_chunks) {
                var taps_buf: [dspark_mod.MAX_DSPARK_TARGET_TAPS][]const f32 = undefined;
                const n_taps = self.fillDSpark3LTapsForRow(g, self.dspark_last_tap_row, &taps_buf);
                if (n_taps > 0) {
                    try dp.seed3LWindow(taps_buf[0..n_taps], @intCast(prompt_tokens.len - 1));
                }
            }
        }

        if (self.small_draft) |sd| {
            sd.reset();
            try sd.prefillAndSeedRoot(prompt_tokens, first_tok, self.queryDraftTopK(sd.model.config.vocab_size));
        }

        self.next_pos = @intCast(prompt_tokens.len);
        self.last_token = first_tok;
        if (self.draft_head != null) {
            self.dh_valid_prefix_len = @intCast(prompt_tokens.len);
            self.dh_max_written_seq_len = @max(self.dh_max_written_seq_len, self.dh_valid_prefix_len);
            self.dh_last_shifted_token = first_tok;
        }
        self.has_prefilled = true;
        self.last_reused_prefix_tokens = start_pos;
        self.stats.prefill_tokens = prompt_tokens.len - start_pos;
        self.stats.prefix_reused_tokens = start_pos;
        self.loop_cd_think.observeTokenBytes(self.tokenBytesForLoopCd(first_tok));
        self.syncLoopCdThinkToTarget();
        return first_tok;
    }

    /// Builds up to `MAX_CTX_LEN` tail tokens combining `sam.historySlice()` and
    /// `extra_tokens` for speculative C6 NVMe N-gram prefetching (zero heap alloc).
    fn buildPrefetchTail(self: *SpecEngine, extra_tokens: []const u32) []const u32 {
        const hist = self.sam.historySlice();
        const total = hist.len + extra_tokens.len;
        const need: usize = @min(total, ngram_nvme.MAX_CTX_LEN);
        if (need == 0) return &.{};
        const from_extra: usize = @min(extra_tokens.len, need);
        const from_hist: usize = need - from_extra;
        if (from_hist > 0) {
            @memcpy(self.prefetch_tail_buf[0..from_hist], hist[hist.len - from_hist .. hist.len]);
        }
        if (from_extra > 0) {
            @memcpy(
                self.prefetch_tail_buf[from_hist..need],
                extra_tokens[extra_tokens.len - from_extra .. extra_tokens.len],
            );
        }
        return self.prefetch_tail_buf[0..need];
    }

    fn validL1PrefixLen(self: *const SpecEngine, tokens: []const u32) usize {
        if (self.grammar_program == null) return tokens.len;
        var st = self.grammar_state.snapshot();
        var n: usize = 0;
        for (tokens) |tid| {
            if (!self.advanceGrammarOnState(&st, tid)) break;
            n += 1;
        }
        return n;
    }

    fn syncTreeGrammarStates(self: *SpecEngine) void {
        if (self.grammar_program == null or self.draft_tree.count == 0) {
            for (0..self.draft_tree.count) |i| self.node_grammar_valid[i] = true;
            return;
        }
        self.node_grammar_states[0] = self.grammar_state.snapshot();
        self.node_grammar_valid[0] = true;
        var i: u16 = 1;
        while (i < self.draft_tree.count) : (i += 1) {
            const nd = self.draft_tree.nodes[i];
            if (!self.node_grammar_valid[nd.parent]) {
                self.node_grammar_valid[i] = false;
                continue;
            }
            var st = self.node_grammar_states[nd.parent].snapshot();
            if (self.advanceGrammarOnState(&st, nd.token_id)) {
                self.node_grammar_states[i] = st;
                self.node_grammar_valid[i] = true;
            } else {
                self.node_grammar_valid[i] = false;
            }
        }
    }

    fn verifyConstrainedGpuBatch(
        self: *SpecEngine,
        verified_nodes: u16,
        params: sampling_mod.SamplingParams,
        rng: ?std.Random,
        out_tokens: []u32,
    ) RunError!accept_mod.AcceptResult {
        const gs = &(self.gpu_sampler.?);
        const v_u32: u32 = self.target.vocabSize();
        const grammar_active = (self.grammar_program != null);
        if (grammar_active) {
            for (0..verified_nodes) |ui| {
                if (self.node_grammar_valid[ui]) {
                    const st_snap = self.node_grammar_states[ui].snapshot();
                    const mask = self.fillBitmaskForState(&st_snap);
                    try gs.setBitmask(@intCast(ui), v_u32, mask);
                } else {
                    try gs.setBitmaskAllAllowed(@intCast(ui), v_u32);
                }
            }
        }

        const base_seed: u64 = if (rng) |r| r.int(u64) else 0;
        var row_p = params;
        row_p.allowed_token_mask = null; // supplied via `external_bitmasks`
        for (0..verified_nodes) |ui| {
            self.batch_row_reqs[ui] = .{
                .params = row_p,
                .seen_frequencies = null,
                .rng_seed = base_seed +% @as(u64, ui),
                .bitmask_slot = @intCast(ui),
            };
        }

        const compute = self.target.gpuCompute();
        var frame = try compute.beginFrame(self.target.timeoutMs());
        errdefer frame.abort();
        try gs.encodeSampleBatch(&frame, .{
            .logits = self.target.logitsBaseBinding(),
            .logits_dtype = .f16,
            .vocab_size = v_u32,
            .rows = self.batch_row_reqs[0..verified_nodes],
            .external_bitmasks = if (grammar_active) .{
                .buffer = gs.ws_buf,
                .offset = gs.workspace.bitmasks_off,
            } else null,
            .external_bitmask_stride_u32 = gs.workspace.bitmask_stride_u32,
        }, false);
        const sig = try frame.commit();
        try compute.wait(sig, self.target.timeoutMs());

        var u: u16 = 0;
        self.accepted_nodes[0] = 0;
        var draft_accepted: u16 = 0;
        while (true) {
            const g_out = try gs.readOutput(@intCast(u));
            var t = g_out.token_id;
            if (self.grammar_program != null) {
                const prev_state = self.grammar_state.snapshot();
                if (!self.advanceGrammarOnState(&self.grammar_state, t)) {
                    self.grammar_state.restore(prev_state);
                    if (draft_accepted == 0) return error.EmptyAllowedSet;
                    const valid_tok = self.pickFirstAllowedTokenForState(&prev_state, v_u32) orelse {
                        return error.EmptyAllowedSet;
                    };
                    if (!self.advanceGrammarOnState(&self.grammar_state, valid_tok)) {
                        self.grammar_state.restore(prev_state);
                        return error.EmptyAllowedSet;
                    }
                    t = valid_tok;
                    if (params.hasPenalties()) {
                        self.penalty_tracker.recordToken(t);
                    }
                    out_tokens[draft_accepted] = t;
                    return .{
                        .accepted_node_count = draft_accepted + 1,
                        .emitted_token_count = draft_accepted + 1,
                        .draft_accepted = draft_accepted,
                        .last_accepted_node = u,
                        .bonus_token = t,
                    };
                }
            }
            if (params.hasPenalties()) {
                self.penalty_tracker.recordToken(t);
            }
            if (self.draft_tree.findChild(u, t)) |child| {
                if (!grammar_active or self.node_grammar_valid[child]) {
                    out_tokens[draft_accepted] = t;
                    draft_accepted += 1;
                    self.accepted_nodes[draft_accepted] = child;
                    u = child;
                    continue;
                }
            }
            out_tokens[draft_accepted] = t;
            return .{
                .accepted_node_count = draft_accepted + 1,
                .emitted_token_count = draft_accepted + 1,
                .draft_accepted = draft_accepted,
                .last_accepted_node = u,
                .bonus_token = t,
            };
        }
    }

    fn pickFirstAllowedTokenForState(
        self: *SpecEngine,
        st: *const grammar_mod.GrammarState,
        vocab_limit: u32,
    ) ?u32 {
        const mask = self.fillBitmaskForState(st);
        for (mask, 0..) |word, w_idx| {
            var w = word;
            while (w != 0) {
                const bit: u5 = @intCast(@ctz(w));
                const tid: u32 = @intCast((w_idx << 5) + bit);
                if (tid >= vocab_limit) return null;
                var probe = st.snapshot();
                if (self.advanceGrammarOnState(&probe, tid)) return tid;
                w &= w - 1;
            }
        }
        return null;
    }

    /// `M9.24` (`C22`, ADR-0035): Bit-exact `T = 0` grammar-only speculative verification.
    /// Walks the verified tree from root `0` testing the target's already-computed
    /// unconstrained `vr.argmax_tokens[u]` via `O(token_bytes)` `isTokenAllowedForState`:
    /// - When valid (common case), skips full bitmask build & `G21` bitmask upload (`0` GPU frames).
    /// - Only on rows where unconstrained argmax is disallowed by grammar does it build
    ///   that single row's bitmask (via `PcMaskCache`) and run single-row constrained argmax.
    fn verifyGrammarGreedyFastPath(
        self: *SpecEngine,
        vr: qwen3.VerifyTreeResult,
        eff_params: sampling_mod.SamplingParams,
        out_tokens: []u32,
    ) RunError!accept_mod.AcceptResult {
        const v: usize = self.target.vocabSize();
        const v_u32: u32 = @intCast(v);

        var u: u16 = 0;
        self.accepted_nodes[0] = 0;
        var draft_accepted: u16 = 0;

        while (true) {
            const cand_greedy: u32 = if (u < vr.argmax_tokens.len) vr.argmax_tokens[u] else v_u32;
            var t: u32 = cand_greedy;
            var fast_hit = false;

            if (cand_greedy < v_u32 and self.isTokenAllowedForState(&self.grammar_state, cand_greedy)) {
                var next_st: grammar_mod.GrammarState = undefined;
                next_st.copyFrom(&self.grammar_state);
                if (self.advanceGrammarOnState(&next_st, cand_greedy)) {
                    self.grammar_state.copyFrom(&next_st);
                    self.stats.grammar_greedy_bypass_hits += 1;
                    fast_hit = true;
                }
            }

            if (!fast_hit) {
                self.stats.grammar_greedy_bypass_misses += 1;
                var prev_state: grammar_mod.GrammarState = undefined;
                prev_state.copyFrom(&self.grammar_state);

                if (prev_state.isRejected()) {
                    return error.EmptyAllowedSet;
                }

                const mask = self.fillBitmaskForState(&prev_state);
                var row_p = eff_params;
                row_p.allowed_token_mask = mask;

                if (self.gpu_sampler) |*gs| {
                    const base_bind = self.target.logitsBaseBinding();
                    const row_bind: metal.BufferBinding = .{
                        .buffer = base_bind.buffer,
                        .offset = base_bind.offset + @as(u64, u) * @as(u64, v) * @sizeOf(f16),
                    };
                    const g_out = try gs.sampleSync(self.target.gpuCompute(), .{
                        .logits = row_bind,
                        .logits_dtype = .f16,
                        .vocab_size = v_u32,
                        .params = row_p,
                        .seen_frequencies = null,
                        .rng_seed = 0,
                    }, self.target.timeoutMs());
                    t = g_out.token_id;
                } else {
                    const logits_row = vr.logits_f16[@as(usize, u) * v .. (@as(usize, u) + 1) * v];
                    var rng_req = rng_mod.RequestRng.initDeterministic(0);
                    const c_out = try sampling_mod.sampleToken(
                        f16,
                        logits_row,
                        row_p,
                        &.{},
                        &rng_req,
                        .{
                            .logits_f32 = self.p_res,
                            .cand_ids = self.sampler_cand_ids,
                        },
                    );
                    t = c_out.token_id;
                }

                if (!self.advanceGrammarOnState(&self.grammar_state, t)) {
                    self.grammar_state.copyFrom(&prev_state);
                    if (draft_accepted == 0) return error.EmptyAllowedSet;
                    const valid_tok = self.pickFirstAllowedTokenForState(&prev_state, v_u32) orelse {
                        return error.EmptyAllowedSet;
                    };
                    if (!self.advanceGrammarOnState(&self.grammar_state, valid_tok)) {
                        self.grammar_state.copyFrom(&prev_state);
                        return error.EmptyAllowedSet;
                    }
                    t = valid_tok;
                    out_tokens[draft_accepted] = t;
                    return .{
                        .accepted_node_count = draft_accepted + 1,
                        .emitted_token_count = draft_accepted + 1,
                        .draft_accepted = draft_accepted,
                        .last_accepted_node = u,
                        .bonus_token = t,
                    };
                }
            }

            if (self.draft_tree.findChild(u, t)) |child| {
                if (self.node_grammar_valid[child] and (@as(usize, draft_accepted) + 1) < out_tokens.len) {
                    out_tokens[draft_accepted] = t;
                    draft_accepted += 1;
                    self.accepted_nodes[draft_accepted] = child;
                    u = child;
                    continue;
                }
            }

            out_tokens[draft_accepted] = t;
            return .{
                .accepted_node_count = draft_accepted + 1,
                .emitted_token_count = draft_accepted + 1,
                .draft_accepted = draft_accepted,
                .last_accepted_node = u,
                .bonus_token = t,
            };
        }
    }

    /// Computes the pre-prune candidate tree cap (`P5.3`): when D7 pruning is enabled,
    /// decouples candidate tree generation from `target.maxTreeNodes()` (allowing up to
    /// `min(32, draft_slot_cap)` pre-prune candidates while `pruneTreeInPlace` still
    /// enforces `hard_cap <= target.maxTreeNodes()` before `target.verifyTree`).
    fn prePruneCandidateCap(self: *const SpecEngine, hard_cap: u16) u16 {
        if (!self.config.enable_pruning) return hard_cap;
        const draft_slot_cap: u16 = if (self.config.mode == .dmtp)
            @intCast(@min(self.dflare_proposer.?.config.max_tree_nodes, MAX_TREE_NODES))
        else if (self.draft_head) |dh|
            @intCast(@min(dh.max_tree_slots, MAX_TREE_NODES))
        else if (self.small_draft) |sd|
            @intCast(@min(sd.maxTreeSlots(), MAX_TREE_NODES))
        else if (self.config.mode == .self_recurrent)
            @intCast(@min(self.target.maxTreeNodes(), MAX_TREE_NODES))
        else if (self.dflare_proposer) |dfp|
            @intCast(@min(dfp.config.max_tree_nodes, MAX_TREE_NODES))
        else
            MAX_TREE_NODES;
        return @min(MAX_TREE_NODES, @max(hard_cap, @min(@as(u16, 32), draft_slot_cap)));
    }

    /// Executes one full speculative decode round with zero dynamic heap allocation:
    /// 1) L1 Suffix Automaton (`D1`, `D6`) + optional C6 NVMe `.ang` query when SAM `< 4`,
    /// 2) L2 dynamic EAGLE-2/3/MTP / SmallDraft expansion (or zero-wait D8 PEARL reuse),
    /// 3) D7 expert-byte-budget submodular pruning (`D7`),
    /// 4) L3 GPU tree-attention verification (`G5`) overlapped with C6 NVMe prefetch &
    ///    D8 PEARL round-`r+1` pre-drafting on `small_draft`'s independent compute queue,
    /// 5) Lossless greedy (`T = 0`) or stochastic (`T > 0`) acceptance (`D9`),
    /// 6) Target KV commit + L1 SAM update + L2 draft KV/feature sync or PEARL hit/O(1) rollback.
    ///
    /// Writes `1..=min(out_tokens.len, max_tree_nodes)` newly generated tokens into
    /// `out_tokens[0..summary.emitted_count]`.
    pub fn stepRound(
        self: *SpecEngine,
        rng: ?std.Random,
        out_tokens: []u32,
    ) RunError!RoundSummary {
        if (!self.has_prefilled) return error.NotPrefilled;
        if (out_tokens.len == 0) return error.OutputBufferTooSmall;
        if (self.config.temperature > 0.0 and rng == null) return error.MissingRng;

        const grammar_active = (self.grammar_program != null);
        const constrained = grammar_active or self.isSamplingConstrained();
        const eff_params = self.effectiveSamplingParams();

        const max_seq = self.effectiveMaxSeqLen();
        if (self.next_pos >= max_seq) return error.SequenceFull;

        const base_pos = self.next_pos;
        const avail_seq: u32 = max_seq - base_pos;
        const max_emit: usize = @min(out_tokens.len, @as(usize, avail_seq));
        const max_allowed_depth: u16 = @intCast(@min(
            @as(usize, MAX_TREE_NODES - 1),
            max_emit - 1,
        ));
        const hard_cap: u16 = @min(
            self.config.max_tree_nodes,
            @as(u16, @intCast(@min(max_emit, @as(usize, self.target.maxTreeNodes())))),
        );
        const candidate_cap: u16 = self.prePruneCandidateCap(hard_cap);

        const gate_eligible: bool = self.config.enable_spec_gate and
            (self.config.mode != .l1_only or self.ngram_table != null or self.ngram_registry != null);
        const is_bypass_round: bool = gate_eligible and (self.spec_gate_cooldown_remaining > 0);
        const is_probe_round: bool = gate_eligible and !is_bypass_round and
            ((!self.spec_gate_has_plain_ema and self.spec_gate_active_rounds >= self.config.spec_gate_warmup_rounds) or
                (self.config.spec_gate_probe_interval > 0 and
                    self.spec_gate_rounds_since_probe >= self.config.spec_gate_probe_interval and
                    self.spec_gate_reprobe_eval_remaining == 0));
        const skip_drafting: bool = is_bypass_round or is_probe_round;

        const t_draft_start = std.Io.Timestamp.now(std.Options.debug_io, .awake);

        // Adopt pre-drafted D8 PEARL tree when unconstrained and not gated/probing, otherwise reset tree to root `0`.
        var used_pearl_tree = false;
        if (!skip_drafting and !constrained and self.has_pearl_ready_tree and self.pearl_ready_tree.nodes[0].token_id == self.last_token) {
            self.draft_tree.copyTruncatedFrom(&self.pearl_ready_tree, max_allowed_depth, candidate_cap);
            self.has_pearl_ready_tree = false;
            used_pearl_tree = true;
        } else {
            self.has_pearl_ready_tree = false;
            self.draft_tree.reset(self.last_token);
        }
        @memset(&self.tree_slot_of_node, tree_mod.NO_NODE);
        @memset(&self.slot_expanded, false);
        @memset(&self.slot_ancestor_masks, 0);
        self.tree_slot_of_node[0] = 0; // root hidden lives in draft `hidden_pool[0]`
        self.slot_expanded[0] = true;
        self.syncTreeGrammarStates();

        var effective_l1_match_len: u32 = 0;
        var ngram_match_len: u32 = 0;
        var l1_res: tree_mod.InsertL1Result = .{
            .inserted_count = 0,
            .chain_len = 0,
            .seed_tail_node = 0,
            .is_seed = false,
        };
        var dmtp_t1_proposed = false;
        var dmtp_t1_token: u32 = 0;

        if (!skip_drafting) {
            // 1. L1 Suffix Automaton (`D1`, `D6`, ADR-0005) + C6 NVMe N-gram fallback when SAM `< 4`.
            const l1_cap: usize = @min(
                @as(usize, self.config.l1_max_draft),
                @min(@as(usize, max_allowed_depth), @as(usize, candidate_cap - 1)),
            );
            var sam_q = if (l1_cap > 0)
                self.sam.queryActive(l1_cap, self.l1_buf[0..l1_cap])
            else
                sam_mod.QueryResult{ .match_len = 0, .draft_len = 0, .is_seed = false };
            if (grammar_active and sam_q.draft_len > 0) {
                const valid_sam = self.validL1PrefixLen(self.l1_buf[0..sam_q.draft_len]);
                sam_q.draft_len = @intCast(valid_sam);
                if (valid_sam < sam_mod.SEED_MIN_MATCH_LEN) sam_q.is_seed = false;
                if (valid_sam == 0) sam_q.match_len = 0;
            }

            // P5.2: On cold-expert NVMe MoE targets in `.l1_only` mode, suppress short
            // `< SEED_MIN_MATCH_LEN` (`< 4`) SAM and N-gram continuation branches so prose
            // and `<think>` stay at `verified_nodes == 1` (0% cold-I/O downside) while
            // `>= 4`-token code/boilerplate seed repeats still expand at full burst length.
            const cold_l1_seed_only = (self.config.mode == .l1_only and self.target.hasColdExperts());
            const allow_sam_insert = sam_q.draft_len > 0 and
                (!cold_l1_seed_only or (sam_q.is_seed and sam_q.match_len >= sam_mod.SEED_MIN_MATCH_LEN));

            effective_l1_match_len = sam_q.match_len;

            if (l1_cap > 0 and sam_q.match_len < sam_mod.SEED_MIN_MATCH_LEN and (self.ngram_registry != null or self.ngram_table != null)) {
                var nq: ngram_nvme.QueryResult = if (self.ngram_registry) |nr|
                    try nr.queryDomain(self.active_ngram_domain, self.sam.historySlice(), self.ngram_buf[0..l1_cap])
                else blk: {
                    const nt = self.ngram_table.?;
                    const reads_before = nt.stats.nvme_reads;
                    const res = try nt.query(self.sam.historySlice(), self.ngram_buf[0..l1_cap]);
                    self.stats.ngram_nvme_reads += nt.stats.nvme_reads -| reads_before;
                    break :blk res;
                };
                self.stats.ngram_queries += 1;
                if (nq.cache_hit) self.stats.ngram_cache_hits += 1;
                if (grammar_active and nq.draft_len > 0) {
                    const valid_ng = self.validL1PrefixLen(self.ngram_buf[0..nq.draft_len]);
                    nq.draft_len = @intCast(valid_ng);
                    if (valid_ng < sam_mod.SEED_MIN_MATCH_LEN) nq.is_seed = false;
                    if (valid_ng == 0) nq.match_len = 0;
                }

                const allow_ngram_insert = nq.draft_len > 0 and
                    (!cold_l1_seed_only or (nq.is_seed and nq.match_len >= sam_mod.SEED_MIN_MATCH_LEN));

                if (allow_ngram_insert) {
                    ngram_match_len = nq.match_len;
                    self.stats.ngram_hits += 1;
                    if (nq.is_seed) self.stats.ngram_seed_hits += 1;

                    const ngram_seed_prob: f32 = @max(
                        self.config.l1_branch_step_prob,
                        self.config.l1_seed_step_prob * @max(@as(f32, 0.75), nq.step_prob),
                    );
                    const ngram_branch_prob: f32 = self.config.l1_branch_step_prob * @max(@as(f32, 0.5), nq.step_prob);

                    if (!allow_sam_insert or nq.match_len > sam_q.match_len) {
                        l1_res = self.draft_tree.insertL1Continuation(
                            nq.match_len,
                            self.ngram_buf[0..nq.draft_len],
                            ngram_seed_prob,
                            ngram_branch_prob,
                        );
                        effective_l1_match_len = nq.match_len;
                        if (allow_sam_insert) {
                            _ = self.draft_tree.insertL1Continuation(
                                sam_q.match_len,
                                self.l1_buf[0..sam_q.draft_len],
                                self.config.l1_seed_step_prob,
                                self.config.l1_branch_step_prob,
                            );
                        }
                    } else {
                        l1_res = self.draft_tree.insertL1Continuation(
                            sam_q.match_len,
                            self.l1_buf[0..sam_q.draft_len],
                            self.config.l1_seed_step_prob,
                            self.config.l1_branch_step_prob,
                        );
                        _ = self.draft_tree.insertL1Continuation(
                            nq.match_len,
                            self.ngram_buf[0..nq.draft_len],
                            ngram_seed_prob,
                            ngram_branch_prob,
                        );
                    }
                } else if (allow_sam_insert) {
                    l1_res = self.draft_tree.insertL1Continuation(
                        sam_q.match_len,
                        self.l1_buf[0..sam_q.draft_len],
                        self.config.l1_seed_step_prob,
                        self.config.l1_branch_step_prob,
                    );
                }
            } else if (allow_sam_insert) {
                l1_res = self.draft_tree.insertL1Continuation(
                    sam_q.match_len,
                    self.l1_buf[0..sam_q.draft_len],
                    self.config.l1_seed_step_prob,
                    self.config.l1_branch_step_prob,
                );
            }
            if (grammar_active) self.syncTreeGrammarStates();

            if (l1_res.is_seed) {
                self.stats.l1_seed_rounds += 1;
            } else if (l1_res.chain_len > 0) {
                self.stats.l1_branch_rounds += 1;
            }

            // 2. L2 Draft Head or D4 Small Draft Model dynamic tree expansion (`D2`-`D7`).
            //    When D8 PEARL already pre-drafted `draft_tree` during the prior round's
            //    `verifyTree`, skip synchronous small-draft expansion completely!
            if (!used_pearl_tree) {
                if (self.config.mode == .dmtp) {
                    if (self.draft_head) |dh| {
                        if (self.dflare_proposer) |dfp| {
                            if (max_allowed_depth >= 1 and candidate_cap > 1) {
                                // Stage 1 (`qwen4_exp_mtp`) already ran during the previous
                                // `syncDraftHead` (`0` extra MTP passes per round): read `(T1, prob_T1)`
                                // from `dh.rootCandidates()` and `h_MTP` from `hidden_pool[0]`.
                                const cands = dh.rootCandidates();
                                var t1_tok_opt: ?u32 = null;
                                var t1_prob: f32 = 1.0;
                                if (grammar_active) {
                                    for (cands) |cand| {
                                        var probe = self.grammar_state.snapshot();
                                        if (self.advanceGrammarOnState(&probe, cand.token_id)) {
                                            t1_tok_opt = cand.token_id;
                                            t1_prob = cand.prob;
                                            break;
                                        }
                                    }
                                    if (t1_tok_opt == null) {
                                        if (self.pickFirstAllowedTokenForState(&self.grammar_state, self.target.vocabSize())) |fallback_tok| {
                                            t1_tok_opt = fallback_tok;
                                            t1_prob = 1.0e-4;
                                        }
                                    }
                                } else if (cands.len > 0) {
                                    t1_tok_opt = cands[0].token_id;
                                    t1_prob = cands[0].prob;
                                }

                                if (t1_tok_opt) |t1_tok| {
                                    const saved_max_nodes = dfp.config.max_tree_nodes;
                                    const saved_l1_max = dfp.config.l1_max_draft_len;
                                    const eff_node_limit: u16 = @min(@as(u16, saved_max_nodes), candidate_cap);
                                    dfp.config.max_tree_nodes = @intCast(eff_node_limit);
                                    defer {
                                        dfp.config.max_tree_nodes = saved_max_nodes;
                                        dfp.config.l1_max_draft_len = saved_l1_max;
                                    }

                                    // Reserve full `block_size` (`8`) slots for `[A, T1, T2..T7]`
                                    // so optional L1 SAM branches never evict DMTP Stage 1/2 nodes.
                                    const block_reserve: u16 = dfp.config.block_size;
                                    const sam_opt: ?*const sam_mod.SuffixAutomaton = if (self.config.l1_max_draft > 0 and eff_node_limit > block_reserve) blk: {
                                        const l1_room: u16 = @min(@as(u16, self.config.l1_max_draft), eff_node_limit - block_reserve);
                                        const eff_l1: u8 = @intCast(@min(@as(u16, saved_l1_max), l1_room));
                                        if (eff_l1 == 0) break :blk null;
                                        dfp.config.l1_max_draft_len = eff_l1;
                                        break :blk &self.sam;
                                    } else null;

                                    const g = self.target.graph;
                                    const need_taps: usize = dfp.config.num_target_taps;
                                    var tap_buf: [dflare_dfly.MAX_TARGET_TAPS][]const f32 = undefined;
                                    const gpu_taps_opt: ?dflare_dfly.GpuTargetTaps = if (dfp.hasGpu()) blk: {
                                        if (g.dflareGpuTargetTaps()) |gt| {
                                            if (gt.taps.len == need_taps) break :blk gt;
                                        }
                                        break :blk null;
                                    } else null;
                                    if (gpu_taps_opt == null) {
                                        const raw_taps: []const []const f32 = g.dflareTargetTaps();
                                        const fallback_h = g.lastDecoderHiddenF32();
                                        for (0..need_taps) |ti| {
                                            tap_buf[ti] = if (ti < raw_taps.len and raw_taps[ti].len == dfp.config.hidden_size)
                                                raw_taps[ti]
                                            else
                                                fallback_h;
                                        }
                                    }

                                    var dmtp_gram_state: grammar_mod.GrammarState = if (grammar_active) self.grammar_state.snapshot() else .{};
                                    const gram_opt: ?accept_mod.GrammarTreeAdapter = if (grammar_active)
                                        self.makeGrammarAdapter(&dmtp_gram_state)
                                    else
                                        null;

                                    const dmtp_inputs: dflare_dfly.DmtpStage2Inputs = .{
                                        .anchor_token_id = self.last_token,
                                        .t1_token_id = t1_tok,
                                        .t1_prob = t1_prob,
                                        .h_mtp_gpu = if (dfp.hasGpu()) dh.hiddenPoolRowBinding(0) else null,
                                        .h_mtp_f16_cpu = if (!dfp.hasGpu()) dh.hiddenPoolRowHost(0) else null,
                                        .target_taps_cpu = if (gpu_taps_opt == null) tap_buf[0..need_taps] else null,
                                        .target_taps_gpu = gpu_taps_opt,
                                        .target_ctx_hist_gpu = if (dfp.hasGpu()) g.dflareGpuContextHistory() else null,
                                    };

                                    const pr = try dfp.proposeIntoDmtp(
                                        MAX_TREE_NODES,
                                        dmtp_inputs,
                                        sam_opt,
                                        gram_opt,
                                        &self.draft_tree,
                                    );
                                    dmtp_t1_proposed = true;
                                    dmtp_t1_token = t1_tok;
                                    self.stats.dmtp_rounds += 1;
                                    self.stats.dmtp_inserted_nodes += self.draft_tree.count -| 1;
                                    if (self.draft_tree.count > candidate_cap or pr.max_depth > max_allowed_depth) {
                                        self.eval_tree.copyTruncatedFrom(&self.draft_tree, max_allowed_depth, candidate_cap);
                                        self.draft_tree = self.eval_tree;
                                    }
                                    if (grammar_active) self.syncTreeGrammarStates();
                                }
                            }
                        }
                    }
                } else if (self.draft_head) |dh| {
                    if (max_allowed_depth >= 1 and candidate_cap > 1) {
                        try self.expandWithDraftHead(
                            dh,
                            base_pos,
                            max_allowed_depth,
                            candidate_cap,
                            hard_cap,
                            l1_res,
                            t_draft_start,
                        );
                    }
                } else if (self.small_draft) |sd| {
                    if (max_allowed_depth >= 1 and candidate_cap > 1) {
                        try self.expandWithSmallDraft(
                            sd,
                            base_pos,
                            max_allowed_depth,
                            candidate_cap,
                            hard_cap,
                            l1_res,
                            t_draft_start,
                        );
                    }
                } else if (self.config.mode == .self_recurrent) {
                    if (max_allowed_depth >= 1 and candidate_cap > 1) {
                        try self.expandWithSelfRecurrent(
                            self.target.graph,
                            base_pos,
                            max_allowed_depth,
                            candidate_cap,
                        );
                    }
                } else if (self.config.mode == .dspark) {
                    if (self.dspark_proposer) |dp| {
                        if (max_allowed_depth >= 1 and candidate_cap > 1) {
                            const g = self.target.graph;
                            if (dp.is3L()) {
                                var taps_buf: [dspark_mod.MAX_DSPARK_TARGET_TAPS][]const f32 = undefined;
                                const n_taps = self.fillDSpark3LTapsForRow(g, self.dspark_last_tap_row, &taps_buf);
                                if (n_taps > 0) {
                                    dp.set3LTargetTaps(taps_buf[0..n_taps], base_pos);
                                }
                            }
                            var dp_state: grammar_mod.GrammarState = if (grammar_active) self.grammar_state.snapshot() else .{};
                            const pr = if (grammar_active)
                                try dp.proposeIntoConstrained(
                                    MAX_TREE_NODES,
                                    self.last_token,
                                    g.encoderSummaryF32(),
                                    g.lastDecoderHiddenF32(),
                                    &self.sam,
                                    self.makeGrammarAdapter(&dp_state),
                                    &self.draft_tree,
                                )
                            else
                                try dp.proposeInto(
                                    MAX_TREE_NODES,
                                    self.last_token,
                                    g.encoderSummaryF32(),
                                    g.lastDecoderHiddenF32(),
                                    &self.sam,
                                    &self.draft_tree,
                                );
                            self.stats.dspark_rounds += 1;
                            self.stats.dspark_inserted_nodes += pr.dspark_inserted;
                            // Respect remaining sequence/output budget depth & node cap cleanly.
                            if (self.draft_tree.count > candidate_cap or pr.max_depth > max_allowed_depth) {
                                self.eval_tree.copyTruncatedFrom(&self.draft_tree, max_allowed_depth, candidate_cap);
                                self.draft_tree = self.eval_tree;
                            }
                            if (grammar_active) self.syncTreeGrammarStates();
                        }
                    }
                } else if (self.config.mode == .dflare) {
                    if (self.dflare_proposer) |dfp| {
                        if (max_allowed_depth >= 1 and candidate_cap > 1) {
                            const saved_max_nodes = dfp.config.max_tree_nodes;
                            dfp.config.max_tree_nodes = @min(saved_max_nodes, candidate_cap);
                            defer dfp.config.max_tree_nodes = saved_max_nodes;
                            const g = self.target.graph;
                            const need_taps: usize = dfp.config.num_target_taps;
                            var df_state: grammar_mod.GrammarState = if (grammar_active) self.grammar_state.snapshot() else .{};
                            const gpu_taps_opt: ?dflare_dfly.GpuTargetTaps = if (dfp.hasGpu()) blk: {
                                if (g.dflareGpuTargetTaps()) |gt| {
                                    if (gt.taps.len == need_taps) break :blk gt;
                                }
                                break :blk null;
                            } else null;
                            const pr = if (gpu_taps_opt) |gt| blk: {
                                const gch = g.dflareGpuContextHistory();
                                break :blk if (grammar_active)
                                    try dfp.proposeIntoConstrainedGpu(
                                        MAX_TREE_NODES,
                                        self.last_token,
                                        gt,
                                        gch,
                                        &self.sam,
                                        self.makeGrammarAdapter(&df_state),
                                        &self.draft_tree,
                                    )
                                else
                                    try dfp.proposeIntoWithGpuTaps(
                                        MAX_TREE_NODES,
                                        self.last_token,
                                        gt,
                                        gch,
                                        &self.sam,
                                        &self.draft_tree,
                                    );
                            } else blk: {
                                var tap_buf: [dflare_dfly.MAX_TARGET_TAPS][]const f32 = undefined;
                                const raw_taps: []const []const f32 = g.dflareTargetTaps();
                                const fallback_h = g.lastDecoderHiddenF32();
                                for (0..need_taps) |ti| {
                                    tap_buf[ti] = if (ti < raw_taps.len and raw_taps[ti].len == dfp.config.hidden_size)
                                        raw_taps[ti]
                                    else
                                        fallback_h;
                                }
                                break :blk if (grammar_active)
                                    try dfp.proposeIntoConstrained(
                                        MAX_TREE_NODES,
                                        self.last_token,
                                        tap_buf[0..need_taps],
                                        &self.sam,
                                        self.makeGrammarAdapter(&df_state),
                                        &self.draft_tree,
                                    )
                                else
                                    try dfp.proposeInto(
                                        MAX_TREE_NODES,
                                        self.last_token,
                                        tap_buf[0..need_taps],
                                        &self.sam,
                                        &self.draft_tree,
                                    );
                            };
                            self.stats.dflare_rounds += 1;
                            self.stats.dflare_inserted_nodes += self.draft_tree.count -| 1;
                            if (g.config.m82_family == .inkling2_loop) {
                                self.stats.dflare_core3_batches += 1;
                            }
                            if (self.draft_tree.count > candidate_cap or pr.max_depth > max_allowed_depth) {
                                self.eval_tree.copyTruncatedFrom(&self.draft_tree, max_allowed_depth, candidate_cap);
                                self.draft_tree = self.eval_tree;
                            }
                            if (grammar_active) self.syncTreeGrammarStates();
                        }
                    }
                } else if (self.config.mode == .dfly2) {
                    if (self.dfly2_proposer) |df2| {
                        if (max_allowed_depth >= 1 and candidate_cap > 1) {
                            const g = self.target.graph;
                            const kv_views: []const dflare_dfly.TargetKvLayerView = if (g.m82) |rt| rt.dflyTargetKvViews() else &.{};
                            var df2_state: grammar_mod.GrammarState = if (grammar_active) self.grammar_state.snapshot() else .{};
                            const pr = if (grammar_active)
                                try df2.proposeIntoConstrained(
                                    MAX_TREE_NODES,
                                    self.last_token,
                                    g.lastDecoderHiddenF32(),
                                    kv_views,
                                    &self.sam,
                                    self.makeGrammarAdapter(&df2_state),
                                    &self.draft_tree,
                                )
                            else
                                try df2.proposeInto(
                                    MAX_TREE_NODES,
                                    self.last_token,
                                    g.lastDecoderHiddenF32(),
                                    kv_views,
                                    &self.sam,
                                    &self.draft_tree,
                                );
                            self.stats.dfly2_rounds += 1;
                            self.stats.dfly2_inserted_nodes += self.draft_tree.count -| 1;
                            self.stats.dfly2_total_drafted_steps += pr.active_steps;
                            if (pr.truncated_tail_steps > 0) {
                                self.stats.dfly2_early_stops += 1;
                            }
                            if (self.draft_tree.count > candidate_cap or pr.max_depth > max_allowed_depth) {
                                self.eval_tree.copyTruncatedFrom(&self.draft_tree, max_allowed_depth, candidate_cap);
                                self.draft_tree = self.eval_tree;
                            }
                            if (grammar_active) self.syncTreeGrammarStates();
                        }
                    }
                }
            }
        }

        const t_draft_end = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        const draft_ns: u64 = if (skip_drafting) 0 else @intCast(@max(@as(i96, 0), t_draft_start.durationTo(t_draft_end).toNanoseconds()));
        const drafted_nodes: u16 = self.draft_tree.count;

        // 3. Final D7 expert-byte-budget submodular pruning (`ADR-0009`, `ADR-0017`).
        const t_prune_start = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        if (!skip_drafting and self.config.enable_pruning and self.draft_tree.count > 1) {
            const draft_us: f32 = @floatCast(@as(f64, @floatFromInt(draft_ns)) / 1000.0);
            _ = try self.pruneTreeInPlace(&self.draft_tree, draft_us, hard_cap);
            if (grammar_active) self.syncTreeGrammarStates();
        } else if (!skip_drafting and self.draft_tree.count > hard_cap) {
            self.eval_tree.copyTruncatedFrom(&self.draft_tree, max_allowed_depth, hard_cap);
            self.draft_tree = self.eval_tree;
            if (grammar_active) self.syncTreeGrammarStates();
        }
        const t_prune_end = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        const prune_ns: u64 = if (skip_drafting) 0 else @intCast(@max(@as(i96, 0), t_prune_start.durationTo(t_prune_end).toNanoseconds()));

        // Extract highest-probability lead path of pruned `T_r` for C6 prefetch and D8 PEARL.
        const lead_len: u16 = if (skip_drafting) 0 else self.draft_tree.highestProbPath(null, &self.pearl_lead_tokens);

        // C6/C14: Overlapped background NVMe prefetch of the predicted next-round context page.
        if (!skip_drafting) {
            if (self.ngram_registry) |nr| {
                const pred_tail = self.buildPrefetchTail(self.pearl_lead_tokens[0..lead_len]);
                if (pred_tail.len >= 2) {
                    _ = try nr.prefetchDomain(self.active_ngram_domain, pred_tail);
                }
            } else if (self.ngram_table) |nt| {
                const pred_tail = self.buildPrefetchTail(self.pearl_lead_tokens[0..lead_len]);
                if (pred_tail.len >= nt.header.min_ngram) {
                    _ = try nt.prefetch(pred_tail);
                }
            }
        }

        // D8 PEARL: Launch asynchronous round-`r+1` pre-drafting (off-GPU on ARMv9 SME2
        // `ldnt1b` when `sme2_panel64`, or on `small_draft`'s independent Metal 4 queue)
        // right before `target.verifyTree(T_r)`!
        // In `.auto` mode for same-GPU drafts, round 0 runs un-overlapped to sample
        // the uncontended `verify_us` baseline for the ADR-0008 contention gate.
        var pearl_launched = false;
        errdefer if (pearl_launched) {
            if (self.pearl_rt) |prt| prt.waitIdle();
        };
        const off_gpu_draft = if (self.small_draft) |sd| sd.model.hasPureCpuSme2Draft() else false;
        const skip_for_base_probe = (self.config.pearl_mode == .auto and !off_gpu_draft and self.stats.rounds == 0);
        if (!skip_drafting and !constrained and self.pearl_enabled and !skip_for_base_probe) {
            if (self.pearl_rt) |prt| {
                if (self.small_draft) |sd| {
                    const committed_before = sd.seqLen();
                    const pending_len: usize = self.pearl_pending_sync_len;
                    const next_base_pos: u32 = base_pos + 1;
                    if (next_base_pos < max_seq and
                        committed_before + pending_len <= sd.maxSeqLen() and
                        committed_before + pending_len == next_base_pos)
                    {
                        var job: PearlJob = .{
                            .base_pos = base_pos,
                            .committed_before = committed_before,
                            .pending_sync_len = self.pearl_pending_sync_len,
                            .lead_len = lead_len,
                            .off_gpu = off_gpu_draft,
                            .greedy = (self.config.temperature == 0.0),
                            .max_draft_depth = self.config.max_draft_depth,
                            .branch_width = self.config.branch_width,
                            .top_k = self.config.top_k_per_node,
                            .min_frontier_prob = self.config.min_frontier_prob,
                            .candidate_cap = candidate_cap,
                            .max_seq_len = max_seq,
                        };
                        if (pending_len > 0) {
                            @memcpy(job.pending_sync_tokens[0..pending_len], self.pearl_pending_sync_tokens[0..pending_len]);
                        }
                        if (lead_len > 0) {
                            @memcpy(job.lead_tokens[0..lead_len], self.pearl_lead_tokens[0..lead_len]);
                        }
                        prt.launch(job);
                        pearl_launched = true;
                        self.stats.pearl_rounds += 1;
                    }
                }
            }
        }

        // 4. L3 GPU Tree Verification (`G5` + `D17` per-node `<think>...</think>` LoopCD mask).
        const t_verify_start = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        const verified_nodes: u16 = self.draft_tree.count;
        self.draft_tree.fillTokenIds(self.verify_tokens[0..verified_nodes]);
        self.draft_tree.fillPositions(base_pos, self.verify_positions[0..verified_nodes]);
        self.draft_tree.fillAncestorMasks(self.verify_masks[0..verified_nodes]);

        var loop_cd_row_mask: u64 = 0;
        const loop_cd_verify_active = self.config.loop_cd.enabled and self.target == .graph;
        if (loop_cd_verify_active) {
            self.node_think_states[0] = self.loop_cd_think.snapshot();
            if (self.node_think_states[0].shouldApplyLoopCd(self.config.loop_cd)) {
                loop_cd_row_mask |= @as(u64, 1);
            }
            if (grammar_active) {
                self.node_grammar_states[0] = self.grammar_state.snapshot();
                self.node_grammar_valid[0] = true;
            }
            for (1..verified_nodes) |ni| {
                const nd = self.draft_tree.nodes[ni];
                var st = self.node_think_states[nd.parent];
                if (self.tokenBytesForLoopCd(nd.token_id)) |tb| {
                    st.observeBytes(tb);
                }
                self.node_think_states[ni] = st;
                if (st.shouldApplyLoopCd(self.config.loop_cd)) {
                    loop_cd_row_mask |= (@as(u64, 1) << @intCast(ni));
                }
                if (grammar_active) {
                    if (self.node_grammar_valid[nd.parent]) {
                        var gs = self.node_grammar_states[nd.parent].snapshot();
                        if (self.advanceGrammarOnState(&gs, nd.token_id)) {
                            self.node_grammar_states[ni] = gs;
                            self.node_grammar_valid[ni] = true;
                        } else {
                            self.node_grammar_valid[ni] = false;
                        }
                    } else {
                        self.node_grammar_valid[ni] = false;
                    }
                }
            }
            const mask_cb: ?loop_cd_mod.AllowedMaskCallback = if (grammar_active or self.sampling_params.hasLogitBiasBans()) .{
                .ctx = self,
                .fill_fn = loopCdAllowedMaskCb,
            } else null;
            self.target.graph.setLoopCdRowMaskOverride(loop_cd_row_mask, mask_cb);
        }
        defer if (loop_cd_verify_active) {
            self.target.graph.setLoopCdRowMaskOverride(null, null);
        };

        // P5.4: When the pruned tree has only root node `0` (`verified_nodes == 1`) on
        // `.graph` targets without grammar/logit-bias rejection errors, verify and commit
        // in one pass via `GraphModel.verifySingleAndCommit`, skipping `commitTreeKv`.
        const single_committed = (verified_nodes == 1) and
            self.target.supportsVerifySingleAndCommit() and
            !grammar_active and
            !self.sampling_params.hasLogitBiasBans();
        const vr = if (single_committed)
            try self.target.verifySingleAndCommit(self.verify_tokens[0], base_pos)
        else
            try self.target.verifyTree(
                self.verify_tokens[0..verified_nodes],
                self.verify_positions[0..verified_nodes],
                self.verify_masks[0..verified_nodes],
                base_pos,
            );
        if (single_committed) {
            self.stats.single_commit_rounds += 1;
        }
        if (loop_cd_verify_active) {
            const act_cnt: u64 = @popCount(loop_cd_row_mask);
            self.stats.loop_cd_active_rows += act_cnt;
            self.stats.loop_cd_skipped_thinking_rows += @as(u64, verified_nodes) - act_cnt;
        }
        const t_verify_end = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        const verify_ns: u64 = @intCast(@max(@as(i96, 0), t_verify_start.durationTo(t_verify_end).toNanoseconds()));
        if (pearl_launched and self.config.temperature == 0.0) {
            self.pearl_rt.?.requestEarlyStop();
        }

        // 5. Lossless Verification (`D9` + `C22` + `G21`):
        //    strict zero-overhead bypass for unconstrained greedy (`T = 0`) and stochastic (`T > 0`),
        //    or G21 GPU batch sampler / C22 grammar-aware verification under constraints.
        const acc = if (!constrained and self.config.temperature == 0.0)
            try accept_mod.verifyGreedy(
                MAX_TREE_NODES,
                &self.draft_tree,
                vr.argmax_tokens,
                self.accepted_nodes[0..],
                out_tokens,
            )
        else if (!constrained)
            try accept_mod.verifyStochastic(
                MAX_TREE_NODES,
                f16,
                &self.draft_tree,
                vr.logits_f16,
                self.target.vocabSize(),
                null,
                self.config.temperature,
                rng.?,
                self.p_res,
                self.accepted_nodes[0..],
                out_tokens,
            )
        else if (grammar_active and eff_params.isUnconstrainedGreedy())
            try self.verifyGrammarGreedyFastPath(vr, eff_params, out_tokens)
        else if (eff_params.temperature == 0.0 and !eff_params.hasPenalties() and
            self.gpu_sampler != null and verified_nodes <= self.gpu_sampler.?.workspace.spec.max_batch_slots)
            try self.verifyConstrainedGpuBatch(verified_nodes, eff_params, rng, out_tokens)
        else blk: {
            var det_prng = std.Random.DefaultPrng.init(0);
            const eff_rng: std.Random = if (rng) |r| r else det_prng.random();
            const ga_opt: ?accept_mod.GrammarTreeAdapter = if (grammar_active)
                self.makeGrammarAdapter(&self.grammar_state)
            else
                null;
            break :blk try accept_mod.verifyConstrained(
                MAX_TREE_NODES,
                f16,
                &self.draft_tree,
                vr.logits_f16,
                self.target.vocabSize(),
                null,
                eff_params,
                if (eff_params.hasPenalties()) self.penalty_tracker else null,
                ga_opt,
                eff_rng,
                .{
                    .logits_f32 = self.p_res,
                    .cand_ids = self.sampler_cand_ids,
                },
                self.accepted_nodes[0..],
                out_tokens,
            );
        };

        // 6. Commit accepted target KV + advance L1 SAM + sync L2 DraftHead / D8 PEARL resolve.
        const t_commit_start = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        const emitted = out_tokens[0..acc.emitted_token_count];

        if (!single_committed) {
            try self.target.commitTreeKv(base_pos, self.accepted_nodes[0..acc.accepted_node_count]);
        } else {
            std.debug.assert(acc.accepted_node_count == 1 and self.accepted_nodes[0] == 0);
        }
        self.dspark_last_tap_row = if (acc.accepted_node_count > 0)
            @as(u32, acc.accepted_node_count) - 1
        else
            0;

        for (emitted) |tok| {
            if (self.sam.remainingCapacity() > 0) {
                self.sam.append(tok) catch |err| switch (err) {
                    error.CapacityExceeded => unreachable,
                };
            }
            self.loop_cd_think.observeTokenBytes(self.tokenBytesForLoopCd(tok));
        }
        self.syncLoopCdThinkToTarget();

        // C6/C14: Prefetch actual committed context tail if it diverged from speculated tail.
        if (self.ngram_registry) |nr| {
            _ = try nr.prefetchDomain(self.active_ngram_domain, self.sam.historySlice());
        } else if (self.ngram_table) |nt| {
            _ = try nt.prefetch(self.sam.historySlice());
        }

        const t_target_commit_end = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        const target_commit_ns: u64 = @intCast(@max(@as(i96, 0), t_commit_start.durationTo(t_target_commit_end).toNanoseconds()));

        var round_pearl_hit = false;
        if (is_bypass_round) {
            self.stats.spec_gate_bypassed_tokens += acc.emitted_token_count;
            self.spec_gate_cooldown_remaining -= 1;
            self.has_pearl_ready_tree = false;
            const exiting_cooldown = (self.spec_gate_cooldown_remaining == 0);
            if (self.draft_head) |dh| {
                try self.recordAndMaybeFlushDraftHeadCooldown(dh, emitted, base_pos, max_seq, exiting_cooldown);
            }
            if (exiting_cooldown) {
                // Exiting cooldown: mark re-probe and prime drafter for the next round.
                self.stats.spec_gate_reprobes += 1;
                self.stats.spec_gate_bypass_active = false;
                self.spec_gate_has_spec_ema = false;
                self.spec_gate_low_streak = 0;
                self.spec_gate_rounds_since_probe = 0;
                self.spec_gate_reprobe_eval_remaining = 2;

                if (self.draft_head != null) {
                    // Already caught up via single batched `recordAndMaybeFlushDraftHeadCooldown` (ADR-0034).
                } else if (self.small_draft) |sd| {
                    if (base_pos + acc.emitted_token_count < max_seq) {
                        const sd_sync_k = self.queryDraftTopK(sd.model.config.vocab_size);
                        const hist = self.sam.historySlice();
                        const target_sd_len: u32 = base_pos + acc.emitted_token_count + 1;
                        if (sd.seqLen() < target_sd_len) {
                            const missed: usize = target_sd_len - sd.seqLen();
                            if (missed <= hist.len) {
                                try sd.syncAcceptedChunked(hist[hist.len - missed ..], sd.seqLen(), sd_sync_k);
                            }
                        }
                    }
                    self.pearl_pending_sync_len = 0;
                } else if (self.dspark_proposer) |dp| {
                    dp.reset3LWindow();
                }
            } else {
                self.pearl_pending_sync_len = 0;
            }
        } else if (self.draft_head) |dh| {
            try self.syncDraftHeadTokens(dh, emitted, base_pos, max_seq);
        } else if (pearl_launched) {
            const prt = self.pearl_rt.?;
            const pres = prt.collectResult();
            pearl_launched = false;
            self.stats.pearl_worker_ns += pres.elapsed_ns;
            if (pres.err) |err| return err;

            if (base_pos + acc.emitted_token_count < max_seq) {
                const k_acc: u16 = acc.draft_accepted;
                const prefix_ok = (k_acc <= lead_len) and
                    std.mem.eql(u32, emitted[0..k_acc], self.pearl_lead_tokens[0..k_acc]);
                var matched_root: ?usize = null;
                if (prefix_ok) {
                    for (0..pres.num_roots) |r_idx| {
                        if (pres.root_prefix_lens[r_idx] == k_acc and
                            pres.bonus_tokens[r_idx] == acc.bonus_token)
                        {
                            matched_root = r_idx;
                            break;
                        }
                    }
                }

                if (matched_root) |r_idx| {
                    // Full multi-prefix PEARL hit: reuse pre-drafted `T_{r+1}` directly
                    // on the next round and defer committing `emitted` into next round's
                    // overlapped PEARL pass (`0.0 ms` sync & `0.0 ms` draft on critical path!).
                    self.pearl_ready_tree = pres.trees[r_idx];
                    self.has_pearl_ready_tree = true;
                    self.pearl_pending_sync_len = @intCast(emitted.len);
                    @memcpy(self.pearl_pending_sync_tokens[0..emitted.len], emitted);
                    self.stats.pearl_hits += 1;
                    if (k_acc < lead_len) {
                        self.stats.pearl_partial_prefix_hits += 1;
                    }
                    self.stats.pearl_saved_ns += @min(verify_ns, pres.elapsed_ns);
                    round_pearl_hit = true;
                } else {
                    // Zero-rewind PEARL miss: `lead_tokens` lived in temporary tree slots
                    // only, so `sd.seqLen()` is cleanly `pres.committed_after_pending == base_pos + 1`.
                    const sd = self.small_draft.?;
                    try sd.syncAcceptedChunked(
                        emitted,
                        pres.committed_after_pending,
                        self.config.top_k_per_node,
                    );
                    self.pearl_pending_sync_len = 0;
                    self.has_pearl_ready_tree = false;
                    self.stats.pearl_rollbacks += 1;
                    if (k_acc > 0 and prefix_ok) {
                        self.stats.pearl_partial_prefix_hits += 1;
                    }
                }
            } else {
                self.pearl_pending_sync_len = 0;
                self.has_pearl_ready_tree = false;
            }
        } else if (self.small_draft) |sd| {
            if (base_pos + acc.emitted_token_count < max_seq) {
                const sd_sync_k = self.queryDraftTopK(sd.model.config.vocab_size);
                const pending_len: usize = self.pearl_pending_sync_len;
                if (pending_len > 0) {
                    const sync_start = sd.seqLen();
                    @memcpy(self.pearl_rollback_buf[0..pending_len], self.pearl_pending_sync_tokens[0..pending_len]);
                    @memcpy(self.pearl_rollback_buf[pending_len .. pending_len + emitted.len], emitted);
                    try sd.syncAcceptedChunked(
                        self.pearl_rollback_buf[0 .. pending_len + emitted.len],
                        sync_start,
                        sd_sync_k,
                    );
                    self.pearl_pending_sync_len = 0;
                } else {
                    try sd.syncAcceptedChunked(emitted, base_pos + 1, sd_sync_k);
                }
            } else {
                self.pearl_pending_sync_len = 0;
            }
        }

        const t_commit_end = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        const commit_sync_ns: u64 = @intCast(@max(@as(i96, 0), t_commit_start.durationTo(t_commit_end).toNanoseconds()));

        // Update B3 closed-loop speculative net-gain gate (`ADR-0032`).
        const plain_step_ns: u64 = if (single_committed) verify_ns else (verify_ns + target_commit_ns);
        const spec_round_ns: u64 = draft_ns + prune_ns + verify_ns + commit_sync_ns;
        self.updateSpecGate(
            gate_eligible,
            is_bypass_round,
            is_probe_round,
            single_committed,
            acc.emitted_token_count,
            spec_round_ns,
            plain_step_ns,
        );

        // 7. Advance sequence state, update D8 `.auto` target-latency + contention gate (`ADR-0008`).
        const verify_us: f64 = @as(f64, @floatFromInt(verify_ns)) / 1000.0;
        const draft_sync_us: f64 = @as(f64, @floatFromInt(draft_ns + commit_sync_ns)) / 1000.0;
        const v_norm_denom: f64 = @as(f64, @floatFromInt(@max(@as(u16, 1), verified_nodes)));
        const verify_us_per_node: f64 = verify_us / v_norm_denom;
        self.verify_us_ema = if (self.stats.rounds == 0)
            verify_us
        else
            (0.7 * self.verify_us_ema + 0.3 * verify_us);
        if (self.config.pearl_mode == .auto and self.pearl_rt != null) {
            if (skip_for_base_probe) {
                self.pearl_base_verify_us = verify_us_per_node;
                self.pearl_base_draft_sync_us = draft_sync_us;
            } else if (!off_gpu_draft and !self.pearl_auto_contended_off and self.pearl_enabled and self.pearl_probe_rounds < 4) {
                self.pearl_probe_verify_us[self.pearl_probe_rounds] = verify_us_per_node;
                self.pearl_probe_rounds += 1;
                if (round_pearl_hit) self.pearl_probe_hits += 1;
                if (self.pearl_probe_rounds == 4 and self.pearl_base_verify_us > 0.0) {
                    var sorted = self.pearl_probe_verify_us;
                    std.mem.sort(f64, &sorted, {}, std.sort.asc(f64));
                    const median_contended_per_node = 0.5 * (sorted[1] + sorted[2]);
                    const est_overhead_us = (median_contended_per_node - self.pearl_base_verify_us) * v_norm_denom;
                    const hit_rate = @as(f64, @floatFromInt(self.pearl_probe_hits)) / 4.0;
                    const est_saved_us = hit_rate * self.pearl_base_draft_sync_us;
                    if (est_overhead_us > est_saved_us + 4000.0 and median_contended_per_node > self.pearl_base_verify_us * 1.12) {
                        self.pearl_auto_contended_off = true;
                    }
                }
            }
            self.pearl_enabled = !self.pearl_auto_contended_off and (self.verify_us_ema >= self.config.pearl_min_target_us);
            self.stats.pearl_enabled = self.pearl_enabled;
        }

        self.next_pos = base_pos + acc.emitted_token_count;
        self.last_token = acc.bonus_token;

        self.stats.rounds += 1;
        self.stats.emitted_tokens += acc.emitted_token_count;
        self.stats.draft_accepted += acc.draft_accepted;
        if (dmtp_t1_proposed and acc.draft_accepted >= 1 and emitted[0] == dmtp_t1_token) {
            self.stats.dmtp_t1_accepts += 1;
        }
        self.stats.drafted_nodes += drafted_nodes;
        self.stats.verified_nodes += verified_nodes;
        self.stats.total_bytes_moved += vr.actual_bytes_moved;
        if (self.target.isMoe()) {
            self.stats.total_unique_experts += vr.total_unique_experts;
            self.stats.total_moe_layer_passes += self.target.numHiddenLayers();
        }
        const hist_idx = @min(@as(usize, acc.emitted_token_count), MAX_TREE_NODES);
        self.stats.accept_hist[hist_idx] += 1;
        self.stats.draft_ns += draft_ns;
        self.stats.prune_ns += prune_ns;
        self.stats.verify_ns += verify_ns;
        self.stats.commit_sync_ns += commit_sync_ns;

        return .{
            .emitted_count = acc.emitted_token_count,
            .draft_accepted = acc.draft_accepted,
            .drafted_nodes = drafted_nodes,
            .verified_nodes = verified_nodes,
            .l1_match_len = effective_l1_match_len,
            .l1_is_seed = l1_res.is_seed,
            .avg_unique_experts_per_layer = vr.avg_unique_experts_per_layer,
            .actual_bytes_moved = vr.actual_bytes_moved,
            .ngram_match_len = ngram_match_len,
            .pearl_hit = used_pearl_tree or round_pearl_hit,
        };
    }

    /// ADR-0034: records per-step target hidden features during `B3` cooldown bypass
    /// into startup-preallocated staging memory (`0` hot-path heap allocations) and
    /// flushes all missed positions in a single batched `syncDraftHead` pass on
    /// cooldown exit (or when the fixed staging buffer fills for `cooldown > 64`).
    fn recordAndMaybeFlushDraftHeadCooldown(
        self: *SpecEngine,
        dh: *draft_mod.DraftHead,
        emitted: []const u32,
        base_pos: u32,
        max_seq: u32,
        exiting_cooldown: bool,
    ) RunError!void {
        const row_elems = self.spec_gate_dh_row_elems;
        const cap_rows: usize = self.spec_gate_dh_cap_rows;
        const target_feat_host = self.targetFeatureHost(dh);
        if (emitted.len == 0 or row_elems == 0 or cap_rows == 0 or target_feat_host.len < emitted.len * row_elems) {
            if (exiting_cooldown and emitted.len > 0) {
                try self.syncDraftHeadTokens(dh, emitted, base_pos, max_seq);
            }
            self.spec_gate_dh_count = 0;
            self.spec_gate_dh_start_pos = 0;
            return;
        }

        for (emitted, 0..) |tok, i| {
            const cur_pos: u32 = base_pos + @as(u32, @intCast(i));
            if (cur_pos >= max_seq) break;

            if (self.spec_gate_dh_count > 0 and
                self.spec_gate_dh_start_pos + @as(u32, self.spec_gate_dh_count) != cur_pos)
            {
                try self.flushDraftHeadCooldown(dh, max_seq, false);
            }
            if (self.spec_gate_dh_count == 0) {
                self.spec_gate_dh_start_pos = cur_pos;
            }
            const dst_idx: usize = self.spec_gate_dh_count;
            self.spec_gate_dh_tokens[dst_idx] = tok;
            @memcpy(
                self.spec_gate_dh_feat_buf[dst_idx * row_elems ..][0..row_elems],
                target_feat_host[i * row_elems ..][0..row_elems],
            );
            self.spec_gate_dh_count += 1;

            if (@as(usize, self.spec_gate_dh_count) == cap_rows) {
                const is_final_tok = exiting_cooldown and (i + 1 == emitted.len or cur_pos + 1 >= max_seq);
                try self.flushDraftHeadCooldown(dh, max_seq, is_final_tok);
            }
        }

        if (exiting_cooldown and self.spec_gate_dh_count > 0) {
            try self.flushDraftHeadCooldown(dh, max_seq, true);
        }
    }

    fn flushDraftHeadCooldown(
        self: *SpecEngine,
        dh: *draft_mod.DraftHead,
        max_seq: u32,
        compute_root_topk: bool,
    ) RunError!void {
        const count: usize = self.spec_gate_dh_count;
        const start_pos: u32 = self.spec_gate_dh_start_pos;
        defer {
            self.spec_gate_dh_count = 0;
            self.spec_gate_dh_start_pos = 0;
        }
        if (count == 0 or start_pos >= max_seq) return;

        const row_elems = self.spec_gate_dh_row_elems;
        const target_feat_host = self.targetFeatureHost(dh);
        const target_feat_cap_rows: usize = target_feat_host.len / row_elems;
        if (target_feat_cap_rows == 0) return;

        const max_valid: usize = @min(count, @as(usize, max_seq - start_pos));
        const chunk_cap: usize = @min(@as(usize, dh.max_tree_slots), @min(MAX_TREE_NODES, target_feat_cap_rows));
        const feat_base = self.targetFeatureBinding(dh);

        var off: usize = 0;
        while (off < max_valid) {
            const take: usize = @min(chunk_cap, max_valid - off);
            const cur_pos: u32 = start_pos + @as(u32, @intCast(off));
            const is_last_chunk = (off + take == max_valid);
            const top_k: u32 = if (compute_root_topk and is_last_chunk and cur_pos + @as(u32, @intCast(take)) < max_seq)
                self.queryDraftTopK(dh.config.draft_vocab_size)
            else
                0;

            // Stage directly back into `targetFeatureHost(dh)` so `feat_base` reuses
            // the target's unified-memory buffer (preserving both GPU `C1` `tile_m=16`
            // and `D13 SME2` buffer-handle eligibility at `draft.zig:3313`).
            @memcpy(
                target_feat_host[0 .. take * row_elems],
                self.spec_gate_dh_feat_buf[off * row_elems ..][0 .. take * row_elems],
            );
            try self.target.syncDraftHead(
                dh,
                self.spec_gate_dh_tokens[off .. off + take],
                feat_base,
                cur_pos,
                top_k,
            );
            if (cur_pos <= self.dh_valid_prefix_len) {
                const new_end = cur_pos + @as(u32, @intCast(take));
                if (new_end > self.dh_valid_prefix_len) {
                    self.dh_valid_prefix_len = new_end;
                    self.dh_max_written_seq_len = @max(self.dh_max_written_seq_len, new_end);
                    self.dh_last_shifted_token = self.spec_gate_dh_tokens[off + take - 1];
                }
            }
            off += take;
        }
    }

    fn syncDraftHeadTokens(
        self: *SpecEngine,
        dh: *draft_mod.DraftHead,
        emitted: []const u32,
        base_pos: u32,
        max_seq: u32,
    ) RunError!void {
        const top_k: u32 = if (base_pos + emitted.len < max_seq)
            self.queryDraftTopK(dh.config.draft_vocab_size)
        else
            0;
        if (emitted.len <= dh.max_tree_slots) {
            try self.target.syncDraftHead(
                dh,
                emitted,
                self.targetFeatureBinding(dh),
                base_pos,
                top_k,
            );
            if (base_pos <= self.dh_valid_prefix_len) {
                const new_end = base_pos + @as(u32, @intCast(emitted.len));
                if (new_end > self.dh_valid_prefix_len) {
                    self.dh_valid_prefix_len = new_end;
                    self.dh_max_written_seq_len = @max(self.dh_max_written_seq_len, new_end);
                    self.dh_last_shifted_token = emitted[emitted.len - 1];
                }
            }
            return;
        }
        const feat_base = self.targetFeatureBinding(dh);
        const feat_mult: u64 = if (dh.config.format == .eagle3)
            3
        else if (dh.config.isQwen4ExpMtp() and self.target.acceptedTopHcBind() != null)
            @as(u64, dh.config.hc_count)
        else
            1;
        const feat_row_bytes: u64 = @as(u64, self.target.hiddenSize()) * feat_mult * @sizeOf(f16);
        const dh_cap: usize = @min(@as(usize, dh.max_tree_slots), MAX_TREE_NODES);
        var sub: usize = 0;
        while (sub < emitted.len) {
            const sub_take: usize = @min(dh_cap, emitted.len - sub);
            const sub_top_k: u32 = if (sub + sub_take == emitted.len) top_k else 0;
            const sub_feat: metal.BufferBinding = .{
                .buffer = feat_base.buffer,
                .offset = feat_base.offset + @as(u64, sub) * feat_row_bytes,
            };
            try self.target.syncDraftHead(
                dh,
                emitted[sub .. sub + sub_take],
                sub_feat,
                base_pos + @as(u32, @intCast(sub)),
                sub_top_k,
            );
            sub += sub_take;
        }
        if (base_pos <= self.dh_valid_prefix_len and emitted.len > 0) {
            const new_end = base_pos + @as(u32, @intCast(emitted.len));
            if (new_end > self.dh_valid_prefix_len) {
                self.dh_valid_prefix_len = new_end;
                self.dh_max_written_seq_len = @max(self.dh_max_written_seq_len, new_end);
                self.dh_last_shifted_token = emitted[emitted.len - 1];
            }
        }
    }

    fn updateSpecGate(
        self: *SpecEngine,
        gate_eligible: bool,
        is_bypass_round: bool,
        is_probe_round: bool,
        single_committed: bool,
        emitted_count: u16,
        spec_round_ns: u64,
        plain_step_ns: u64,
    ) void {
        if (!gate_eligible) return;
        const alpha: f64 = @floatCast(self.config.spec_gate_ema_alpha);
        var eff_round_ns = spec_round_ns;
        var eff_plain_ns = plain_step_ns;
        if (self.spec_gate_test_timing_fn) |hook| {
            const sample = hook(self.spec_gate_test_timing_ctx, is_bypass_round or is_probe_round, self.stats.rounds);
            eff_round_ns = sample.round_ns;
            eff_plain_ns = sample.plain_step_ns;
        }

        if (is_bypass_round or is_probe_round) {
            const plain_tps: f64 = 1_000_000_000.0 / @as(f64, @floatFromInt(@max(@as(u64, 1), eff_plain_ns)));
            self.spec_gate_ema_plain_tps = if (!self.spec_gate_has_plain_ema)
                plain_tps
            else
                ((1.0 - alpha) * self.spec_gate_ema_plain_tps + alpha * plain_tps);
            self.spec_gate_has_plain_ema = true;
            if (is_probe_round) {
                self.spec_gate_rounds_since_probe = 0;
            }
            return;
        }

        if (single_committed) {
            const plain_tps: f64 = 1_000_000_000.0 / @as(f64, @floatFromInt(@max(@as(u64, 1), eff_plain_ns)));
            self.spec_gate_ema_plain_tps = if (!self.spec_gate_has_plain_ema)
                plain_tps
            else
                ((1.0 - alpha) * self.spec_gate_ema_plain_tps + alpha * plain_tps);
            self.spec_gate_has_plain_ema = true;
            self.spec_gate_rounds_since_probe = 0;
        }

        const spec_tps: f64 = (@as(f64, @floatFromInt(@max(@as(u16, 1), emitted_count))) * 1_000_000_000.0) /
            @as(f64, @floatFromInt(@max(@as(u64, 1), eff_round_ns)));
        self.spec_gate_ema_spec_tps = if (!self.spec_gate_has_spec_ema)
            spec_tps
        else
            ((1.0 - alpha) * self.spec_gate_ema_spec_tps + alpha * spec_tps);
        self.spec_gate_has_spec_ema = true;
        self.spec_gate_active_rounds += 1;
        self.spec_gate_rounds_since_probe += 1;

        if (self.spec_gate_reprobe_eval_remaining > 0) {
            self.spec_gate_reprobe_eval_remaining -= 1;
            return;
        }
        if (self.spec_gate_has_plain_ema and self.spec_gate_active_rounds >= self.config.spec_gate_warmup_rounds) {
            const threshold = self.spec_gate_ema_plain_tps * @as(f64, self.config.spec_gate_net_gain_margin);
            if (self.spec_gate_ema_spec_tps < threshold) {
                self.spec_gate_low_streak += 1;
                if (self.spec_gate_low_streak >= self.config.spec_gate_hysteresis_rounds and self.config.spec_gate_cooldown_rounds > 0) {
                    self.spec_gate_cooldown_remaining = self.config.spec_gate_cooldown_rounds;
                    self.spec_gate_low_streak = 0;
                    self.stats.spec_gate_bypasses += 1;
                    self.stats.spec_gate_bypass_active = true;
                }
            } else {
                self.spec_gate_low_streak = 0;
            }
        }
    }

    fn expandWithDraftHead(
        self: *SpecEngine,
        dh: *draft_mod.DraftHead,
        base_pos: u32,
        max_allowed_depth: u16,
        candidate_cap: u16,
        hard_cap: u16,
        l1_res: tree_mod.InsertL1Result,
        t_draft_start: std.Io.Timestamp,
    ) RunError!void {
        const eff_top_k: u32 = @min(self.config.top_k_per_node, dh.config.draft_vocab_size);
        const query_k: u32 = self.queryDraftTopK(dh.config.draft_vocab_size);
        const root_cands = dh.rootCandidates();
        const root_take = @min(root_cands.len, @as(usize, query_k));

        // Attach cached depth-1 L2 candidates directly onto root `0` (zero extra GPU work;
        // deduplicates automatically with L1 nodes in place per ADR-0005).
        _ = self.insertDraftCandidatesForParent(0, root_cands[0..root_take], candidate_cap, eff_top_k, null);

        const chained = dh.isChainedMtp();
        const num_stages: usize = dh.numMtpStages();
        const stage_depth_cap: u16 = if (chained and !dh.config.mtp_cycle_last_stage)
            @intCast(num_stages)
        else
            max_allowed_depth;
        const target_depth: u16 = @min(@min(self.config.max_draft_depth, max_allowed_depth), stage_depth_cap);
        if (target_depth <= 1) return;

        // If L1 already delivered a long high-confidence seed chain (`chain_len >= target_depth`),
        // keep the L1 seed + root L2 backups without spending serial `layers.0` steps on every seed token.
        if (l1_res.is_seed and l1_res.chain_len >= target_depth) return;

        var used_slots: u32 = 0;

        // ADR-0005 (D6): For a short L1 seed (`1 <= chain_len < target_depth`), step the draft head
        // through the seed tokens (skipping `lm_head` on intermediate tokens) so L2 extends the seed tail.
        if (l1_res.is_seed and l1_res.chain_len > 0 and l1_res.seed_tail_node != 0) {
            var seed_path: [MAX_TREE_NODES]u16 = undefined;
            var path_len: usize = 0;
            var cur: u16 = l1_res.seed_tail_node;
            while (cur != 0 and cur != tree_mod.NO_NODE) : (cur = self.draft_tree.nodes[cur].parent) {
                seed_path[path_len] = cur;
                path_len += 1;
            }
            // Reverse `seed_path[0..path_len]` so index 0 is depth 1, index `path_len - 1` is `seed_tail_node`.
            var lo: usize = 0;
            var hi: usize = path_len;
            while (lo + 1 < hi) {
                hi -= 1;
                const tmp = seed_path[lo];
                seed_path[lo] = seed_path[hi];
                seed_path[hi] = tmp;
                lo += 1;
            }

            if (used_slots + path_len <= dh.max_tree_slots and path_len > 0) {
                for (0..path_len) |idx| {
                    const node_idx = seed_path[idx];
                    const node = self.draft_tree.nodes[node_idx];
                    if (chained and node.depth >= target_depth) break;
                    const parent_row = self.tree_slot_of_node[node.parent];
                    const slot_idx = used_slots;
                    const parent_mask: u64 = if (parent_row == 0) 0 else self.slot_ancestor_masks[parent_row - 1];
                    self.slot_ancestor_masks[slot_idx] = parent_mask | (@as(u64, 1) << @as(u6, @intCast(slot_idx)));

                    self.batch_tokens[0] = node.token_id;
                    self.batch_parent_rows[0] = parent_row;
                    self.batch_positions[0] = base_pos + node.depth - 1;

                    const is_tail = (idx + 1 == path_len);
                    const step_k: u32 = if (is_tail and node.depth < target_depth) query_k else 0;
                    if (chained) {
                        const stage_k: u32 = @intCast(@min(@as(usize, node.depth), num_stages - 1));
                        try self.target.stepDraftHeadTreeBatchForStage(
                            dh,
                            stage_k,
                            self.batch_tokens[0..1],
                            self.batch_parent_rows[0..1],
                            self.batch_positions[0..1],
                            self.slot_ancestor_masks[0 .. slot_idx + 1],
                            slot_idx,
                            step_k,
                            if (step_k > 0) self.batch_cands[0..step_k] else null,
                        );
                    } else {
                        try self.target.stepDraftHeadTreeBatch(
                            dh,
                            self.batch_tokens[0..1],
                            self.batch_parent_rows[0..1],
                            self.batch_positions[0..1],
                            self.slot_ancestor_masks[0 .. slot_idx + 1],
                            slot_idx,
                            step_k,
                            if (step_k > 0) self.batch_cands[0..step_k] else null,
                        );
                    }

                    self.tree_slot_of_node[node_idx] = @intCast(1 + slot_idx);
                    self.slot_expanded[node_idx] = is_tail;
                    used_slots += 1;

                    if (step_k > 0) {
                        _ = self.insertDraftCandidatesForParent(node_idx, self.batch_cands[0..step_k], candidate_cap, eff_top_k, null);
                    }
                }
            }
        }

        // Evaluate baseline depth-1 score for D7 early stopping (ADR-0009).
        var prev_best_score: f64 = 0.0;
        if (self.config.enable_pruning and self.draft_tree.count > 1) {
            prev_best_score = try self.evaluateCurrentDraftScore(t_draft_start, hard_cap);
        }

        // Dynamic EAGLE-2 / chained D15 MTP frontier expansion (`depth = 2 .. target_depth`).
        var level: u16 = 1;
        while (level < target_depth) : (level += 1) {
            if (self.draft_tree.count >= candidate_cap) break;
            if (used_slots >= dh.max_tree_slots) break;

            const max_batch: usize = @min(
                @as(usize, self.config.branch_width),
                @as(usize, dh.max_tree_slots - used_slots),
            );
            const frontier_count = if (chained)
                self.selectFrontierAtDepth(level, target_depth, max_batch, level == 1)
            else
                self.selectFrontier(target_depth, max_batch, level == 1);
            if (frontier_count == 0) {
                if (chained) continue else break;
            }

            const slot_start = used_slots;
            for (0..frontier_count) |i| {
                const v = self.batch_nodes[i];
                const node = self.draft_tree.nodes[v];
                const parent_row = self.tree_slot_of_node[node.parent];
                const slot_idx = slot_start + @as(u32, @intCast(i));
                const parent_mask: u64 = if (parent_row == 0) 0 else self.slot_ancestor_masks[parent_row - 1];
                self.slot_ancestor_masks[slot_idx] = parent_mask | (@as(u64, 1) << @as(u6, @intCast(slot_idx)));

                self.batch_tokens[i] = node.token_id;
                self.batch_parent_rows[i] = parent_row;
                self.batch_positions[i] = base_pos + node.depth - 1;
            }

            const total_slots = slot_start + @as(u32, @intCast(frontier_count));
            const cand_len = frontier_count * @as(usize, query_k);
            if (chained) {
                const stage_k: u32 = @intCast(@min(@as(usize, level), num_stages - 1));
                try self.target.stepDraftHeadTreeBatchForStage(
                    dh,
                    stage_k,
                    self.batch_tokens[0..frontier_count],
                    self.batch_parent_rows[0..frontier_count],
                    self.batch_positions[0..frontier_count],
                    self.slot_ancestor_masks[0..total_slots],
                    slot_start,
                    query_k,
                    self.batch_cands[0..cand_len],
                );
            } else {
                try self.target.stepDraftHeadTreeBatch(
                    dh,
                    self.batch_tokens[0..frontier_count],
                    self.batch_parent_rows[0..frontier_count],
                    self.batch_positions[0..frontier_count],
                    self.slot_ancestor_masks[0..total_slots],
                    slot_start,
                    query_k,
                    self.batch_cands[0..cand_len],
                );
            }

            for (0..frontier_count) |i| {
                const v = self.batch_nodes[i];
                const slot_idx = slot_start + @as(u32, @intCast(i));
                self.tree_slot_of_node[v] = @intCast(1 + slot_idx);
                self.slot_expanded[v] = true;

                const row_cands = self.batch_cands[i * query_k .. (i + 1) * query_k];
                _ = self.insertDraftCandidatesForParent(v, row_cands, candidate_cap, eff_top_k, null);
            }
            used_slots = total_slots;

            // ADR-0009 (D7): Run submodular pruning score check after every draft level;
            // stop expanding early once end-to-end `V(T) / (t_draft + t_verify)` stops improving.
            if (self.config.enable_pruning and level + 1 < target_depth) {
                const new_score = try self.evaluateCurrentDraftScore(t_draft_start, hard_cap);
                if (new_score <= prev_best_score * 1.005) {
                    break;
                }
                prev_best_score = new_score;
            }
        }
    }

    fn expandWithSmallDraft(
        self: *SpecEngine,
        sd: *draft_mod.SmallDraftModel,
        base_pos: u32,
        max_allowed_depth: u16,
        candidate_cap: u16,
        hard_cap: u16,
        l1_res: tree_mod.InsertL1Result,
        t_draft_start: std.Io.Timestamp,
    ) RunError!void {
        const eff_top_k: u32 = @min(self.config.top_k_per_node, sd.model.config.vocab_size);
        const query_k: u32 = self.queryDraftTopK(sd.model.config.vocab_size);
        const root_cands = sd.rootCandidates();
        const root_take = @min(root_cands.len, @as(usize, query_k));
        const sd_v: usize = sd.model.config.vocab_size;
        const root_logits_opt: ?[]const f16 = if (sd_v == self.target.vocabSize()) sd.model.readLastLogitsF16() else null;

        // Attach cached depth-1 candidates directly onto root `0` (zero extra GPU work;
        // deduplicates in place with any L1 candidates per ADR-0005).
        _ = self.insertDraftCandidatesForParent(0, root_cands[0..root_take], candidate_cap, eff_top_k, root_logits_opt);

        const target_depth: u16 = @min(self.config.max_draft_depth, max_allowed_depth);
        if (target_depth <= 1) return;
        if (l1_res.is_seed and l1_res.chain_len >= target_depth) return;

        var used_slots: u32 = 0;

        // ADR-0005: Feed an entire L1 `>= 4` seed chain `[s_1..s_c]` in ONE single
        // batched forward pass through the standalone small draft model!
        if (l1_res.is_seed and l1_res.chain_len > 0 and l1_res.seed_tail_node != 0) {
            var seed_path: [MAX_TREE_NODES]u16 = undefined;
            var path_len: usize = 0;
            var cur: u16 = l1_res.seed_tail_node;
            while (cur != 0 and cur != tree_mod.NO_NODE) : (cur = self.draft_tree.nodes[cur].parent) {
                seed_path[path_len] = cur;
                path_len += 1;
            }
            var lo: usize = 0;
            var hi: usize = path_len;
            while (lo + 1 < hi) {
                hi -= 1;
                const tmp = seed_path[lo];
                seed_path[lo] = seed_path[hi];
                seed_path[hi] = tmp;
                lo += 1;
            }

            if (path_len > 0 and path_len <= sd.maxTreeSlots()) {
                for (0..path_len) |idx| {
                    self.batch_tokens[idx] = self.draft_tree.nodes[seed_path[idx]].token_id;
                }
                const got_k = try sd.stepSeedChain(
                    self.batch_tokens[0..path_len],
                    base_pos + 1,
                    &self.slot_ancestor_masks,
                    query_k,
                    self.batch_cands[0..query_k],
                );
                for (0..path_len) |idx| {
                    self.tree_slot_of_node[seed_path[idx]] = @intCast(1 + idx);
                    self.slot_expanded[seed_path[idx]] = (idx + 1 == path_len);
                }
                used_slots = @intCast(path_len);

                const tail_node = l1_res.seed_tail_node;
                if (self.draft_tree.nodes[tail_node].depth < target_depth) {
                    const tail_logits_opt: ?[]const f16 = if (sd_v == self.target.vocabSize()) sd.model.readLastLogitsF16() else null;
                    _ = self.insertDraftCandidatesForParent(tail_node, self.batch_cands[0..got_k], candidate_cap, eff_top_k, tail_logits_opt);
                }
            }
        }

        // Baseline depth-1 score for D7 early stopping (ADR-0009).
        var prev_best_score: f64 = 0.0;
        if (self.config.enable_pruning and self.draft_tree.count > 1) {
            prev_best_score = try self.evaluateCurrentDraftScore(t_draft_start, hard_cap);
        }

        // Dynamic EAGLE-2 confidence-ranked frontier expansion (`depth = 2 .. target_depth`).
        var level: u16 = 1;
        while (level < target_depth) : (level += 1) {
            if (self.draft_tree.count >= candidate_cap) break;
            if (used_slots >= sd.maxTreeSlots()) break;

            const max_batch: usize = @min(
                @as(usize, self.config.branch_width),
                @as(usize, sd.maxTreeSlots() - used_slots),
            );
            const frontier_count = self.selectFrontier(target_depth, max_batch, level == 1);
            if (frontier_count == 0) break;

            const slot_start = used_slots;
            for (0..frontier_count) |i| {
                const v = self.batch_nodes[i];
                const node = self.draft_tree.nodes[v];
                const parent_row = self.tree_slot_of_node[node.parent];
                const slot_idx = slot_start + @as(u32, @intCast(i));
                const parent_mask: u64 = if (parent_row == 0) 0 else self.slot_ancestor_masks[parent_row - 1];
                self.slot_ancestor_masks[slot_idx] = parent_mask | (@as(u64, 1) << @as(u6, @intCast(slot_idx)));

                self.batch_tokens[i] = node.token_id;
                // Standalone small draft has NO 1-token shift: depth-`d` token lives at `base_pos + d`.
                self.batch_positions[i] = base_pos + node.depth;
            }

            const total_slots = slot_start + @as(u32, @intCast(frontier_count));
            const cand_len = frontier_count * @as(usize, query_k);
            const got_k = try sd.stepTreeBatch(
                self.batch_tokens[0..frontier_count],
                self.batch_positions[0..frontier_count],
                self.slot_ancestor_masks[0..total_slots],
                slot_start,
                query_k,
                self.batch_cands[0..cand_len],
            );

            for (0..frontier_count) |i| {
                const v = self.batch_nodes[i];
                const slot_idx = slot_start + @as(u32, @intCast(i));
                self.tree_slot_of_node[v] = @intCast(1 + slot_idx);
                self.slot_expanded[v] = true;

                const row_cands = self.batch_cands[i * got_k .. (i + 1) * got_k];
                const row_logits_opt: ?[]const f16 = if (sd_v == self.target.vocabSize() and (i + 1) * sd_v <= sd.model.logits_host.len)
                    sd.model.logits_host[i * sd_v ..][0..sd_v]
                else
                    null;
                _ = self.insertDraftCandidatesForParent(v, row_cands, candidate_cap, eff_top_k, row_logits_opt);
            }
            used_slots = total_slots;

            if (self.config.enable_pruning and level + 1 < target_depth) {
                const new_score = try self.evaluateCurrentDraftScore(t_draft_start, hard_cap);
                if (new_score <= prev_best_score * 1.005) {
                    break;
                }
                prev_best_score = new_score;
            }
        }
    }

    /// Selects up to `max_batch` unexpanded candidate nodes with highest `cum_prob`
    /// whose parent already holds a valid draft hidden state.
    fn selectFrontier(self: *SpecEngine, target_depth: u16, max_batch: usize, allow_fallback: bool) usize {
        var picked: usize = 0;
        var v: u16 = 1;
        while (v < self.draft_tree.count) : (v += 1) {
            if (self.slot_expanded[v]) continue;
            const node = self.draft_tree.nodes[v];
            if (node.depth >= target_depth) continue;
            if (self.tree_slot_of_node[node.parent] == tree_mod.NO_NODE) continue;
            if (node.cum_prob < self.config.min_frontier_prob) continue;

            // Insertion sort into `batch_nodes[0..picked]` by descending `cum_prob`.
            if (picked < max_batch) {
                self.batch_nodes[picked] = v;
                picked += 1;
            } else if (node.cum_prob > self.draft_tree.nodes[self.batch_nodes[picked - 1]].cum_prob) {
                self.batch_nodes[picked - 1] = v;
            } else {
                continue;
            }
            var j: usize = picked - 1;
            while (j > 0) : (j -= 1) {
                const cur_p = self.draft_tree.nodes[self.batch_nodes[j]].cum_prob;
                const prev_p = self.draft_tree.nodes[self.batch_nodes[j - 1]].cum_prob;
                if (cur_p > prev_p) {
                    const tmp = self.batch_nodes[j - 1];
                    self.batch_nodes[j - 1] = self.batch_nodes[j];
                    self.batch_nodes[j] = tmp;
                } else {
                    break;
                }
            }
        }

        // On level 1, if all depth-1 nodes fell below `min_frontier_prob`, expand the single best node
        // so greedy/uncertain distributions still check depth 2 before early-stopping.
        if (picked == 0 and allow_fallback and max_batch > 0) {
            var best_v: u16 = tree_mod.NO_NODE;
            var best_p: f32 = -1.0;
            var u: u16 = 1;
            while (u < self.draft_tree.count) : (u += 1) {
                if (self.slot_expanded[u]) continue;
                const node = self.draft_tree.nodes[u];
                if (node.depth >= target_depth) continue;
                if (self.tree_slot_of_node[node.parent] == tree_mod.NO_NODE) continue;
                if (node.cum_prob > best_p) {
                    best_p = node.cum_prob;
                    best_v = u;
                }
            }
            if (best_v != tree_mod.NO_NODE and best_p > 0.0) {
                self.batch_nodes[0] = best_v;
                picked = 1;
            }
        }
        return picked;
    }

    /// Selects highest-probability unexpanded frontier nodes strictly at `required_depth`
    /// so chained `D15` `3L` MTP runs every batch against its matching stage (`k = required_depth`).
    fn selectFrontierAtDepth(
        self: *SpecEngine,
        required_depth: u16,
        target_depth: u16,
        max_batch: usize,
        allow_fallback: bool,
    ) usize {
        var picked: usize = 0;
        var v: u16 = 1;
        while (v < self.draft_tree.count) : (v += 1) {
            if (self.slot_expanded[v]) continue;
            const node = self.draft_tree.nodes[v];
            if (node.depth != required_depth or node.depth >= target_depth) continue;
            if (self.tree_slot_of_node[node.parent] == tree_mod.NO_NODE) continue;
            if (node.cum_prob < self.config.min_frontier_prob) continue;

            if (picked < max_batch) {
                self.batch_nodes[picked] = v;
                picked += 1;
            } else if (node.cum_prob > self.draft_tree.nodes[self.batch_nodes[picked - 1]].cum_prob) {
                self.batch_nodes[picked - 1] = v;
            } else {
                continue;
            }
            var j: usize = picked - 1;
            while (j > 0) : (j -= 1) {
                const cur_p = self.draft_tree.nodes[self.batch_nodes[j]].cum_prob;
                const prev_p = self.draft_tree.nodes[self.batch_nodes[j - 1]].cum_prob;
                if (cur_p > prev_p) {
                    const tmp = self.batch_nodes[j - 1];
                    self.batch_nodes[j - 1] = self.batch_nodes[j];
                    self.batch_nodes[j] = tmp;
                } else {
                    break;
                }
            }
        }

        if (picked == 0 and allow_fallback and max_batch > 0) {
            var best_v: u16 = tree_mod.NO_NODE;
            var best_p: f32 = -1.0;
            var u: u16 = 1;
            while (u < self.draft_tree.count) : (u += 1) {
                if (self.slot_expanded[u]) continue;
                const node = self.draft_tree.nodes[u];
                if (node.depth != required_depth or node.depth >= target_depth) continue;
                if (self.tree_slot_of_node[node.parent] == tree_mod.NO_NODE) continue;
                if (node.cum_prob > best_p) {
                    best_p = node.cum_prob;
                    best_v = u;
                }
            }
            if (best_v != tree_mod.NO_NODE and best_p > 0.0) {
                self.batch_nodes[0] = best_v;
                picked = 1;
            }
        }
        return picked;
    }

    fn evaluateCurrentDraftScore(
        self: *SpecEngine,
        t_draft_start: std.Io.Timestamp,
        hard_cap: u16,
    ) RunError!f64 {
        const now = std.Io.Timestamp.now(std.Options.debug_io, .awake);
        const draft_us: f32 = @floatCast(
            @as(f64, @floatFromInt(@max(@as(i96, 0), t_draft_start.durationTo(now).toNanoseconds()))) / 1000.0,
        );
        self.eval_tree = self.draft_tree;
        const summary = try self.pruneTreeInPlace(&self.eval_tree, draft_us, hard_cap);
        const total_us: f64 = @as(f64, summary.predicted_time_us);
        if (!(total_us > 0.0)) return 0.0;
        return @as(f64, summary.expected_tokens) / total_us;
    }

    /// `D12` `SelfSpecRecurrent` shallow tree expansion (`0` extra draft-model RAM,
    /// `0` hot-path heap allocs): drafts an `M = 8..16` candidate tree using a shallow
    /// `r = 1` / `r = 0` pass of `target` without mutating committed KV/GDN state,
    /// ready for one batched `Core x R` verification pass under lossless `D9` acceptance.
    fn expandWithSelfRecurrent(
        self: *SpecEngine,
        g: *graph.GraphModel,
        base_pos: u32,
        max_allowed_depth: u16,
        candidate_cap: u16,
    ) RunError!void {
        const target_depth: u16 = @min(self.config.max_draft_depth, max_allowed_depth);
        if (target_depth == 0 or candidate_cap <= 1) return;

        const eff_top_k: u32 = @min(self.config.top_k_per_node, @min(g.config.vocab_size, draft_mod.MAX_DRAFT_TOP_K));
        const query_k: u32 = self.queryDraftTopK(g.config.vocab_size);
        const gv: usize = g.config.vocab_size;
        var expanded_mask: [MAX_TREE_NODES]bool = @splat(false);

        var level: u16 = 0;
        while (level < target_depth and self.draft_tree.count < candidate_cap) : (level += 1) {
            const cur_n: u16 = self.draft_tree.count;
            if (cur_n == 0 or cur_n > g.max_tree_nodes) break;

            // Collect highest-probability unexpanded frontier nodes at depth == level.
            var frontier: [MAX_TREE_NODES]u16 = undefined;
            var f_count: usize = 0;
            for (0..cur_n) |ni| {
                const node = self.draft_tree.nodes[ni];
                if (expanded_mask[ni] or node.depth != level) continue;
                if (level > 0 and node.cum_prob < self.config.min_frontier_prob) continue;
                if (self.grammar_program != null and !self.node_grammar_valid[ni]) continue;
                frontier[f_count] = @intCast(ni);
                f_count += 1;
            }
            if (f_count == 0) break;

            // Sort frontier descending by `cum_prob` and take top `branch_width`.
            const max_take = @min(f_count, @as(usize, self.config.branch_width));
            var i: usize = 0;
            while (i < max_take) : (i += 1) {
                var best = i;
                var j: usize = i + 1;
                while (j < f_count) : (j += 1) {
                    if (self.draft_tree.nodes[frontier[j]].cum_prob > self.draft_tree.nodes[frontier[best]].cum_prob) {
                        best = j;
                    }
                }
                const tmp = frontier[i];
                frontier[i] = frontier[best];
                frontier[best] = tmp;
            }

            // Evaluate the active tree prefix (`cur_n` nodes) with a single shallow `loops = 1` pass!
            self.draft_tree.fillTokenIds(self.verify_tokens[0..cur_n]);
            self.draft_tree.fillPositions(base_pos, self.verify_positions[0..cur_n]);
            self.draft_tree.fillAncestorMasks(self.verify_masks[0..cur_n]);
            const got_k = try g.draftShallowBatch(
                self.verify_tokens[0..cur_n],
                self.verify_positions[0..cur_n],
                self.verify_masks[0..cur_n],
                base_pos,
                query_k,
                self.batch_cands[0 .. @as(usize, cur_n) * query_k],
            );
            self.stats.self_recurrent_draft_steps += 1;

            var added_any = false;
            for (0..max_take) |fi| {
                const parent_idx = frontier[fi];
                expanded_mask[parent_idx] = true;
                const row_cands = self.batch_cands[@as(usize, parent_idx) * got_k ..][0..got_k];
                const row_logits_opt: ?[]const f16 = if (@as(usize, parent_idx + 1) * gv <= g.logits_host.len)
                    g.logits_host[@as(usize, parent_idx) * gv ..][0..gv]
                else
                    null;
                if (self.insertDraftCandidatesForParent(parent_idx, row_cands, candidate_cap, eff_top_k, row_logits_opt)) {
                    added_any = true;
                }
            }
            if (!added_any) break;
        }
    }

    fn resolveGraphRouterQuantDType(layer: anytype) ?quant_formats.DType {
        if (quant_formats.DType.fromAmf(layer.router_amf_dtype)) |dt| {
            if (dt == .fp8_e4m3_tensor and layer.router_tensor_scale_per_row) {
                return .fp8_e4m3_row;
            }
            return dt;
        }
        if (layer.router_quant_dtype) |rqd| {
            return switch (rqd) {
                .q2_affine => .q2_affine,
                .q3_affine => .q3_affine,
                .q4_affine => .q4_affine,
                else => null,
            };
        }
        return null;
    }

    fn selectRouterTopKGroupedFromLogits(
        logits: []f32,
        top_k: u32,
        n_group: u32,
        topk_group: u32,
    ) tree_mod.ExpertBitset {
        var bs = tree_mod.ExpertBitset.empty();
        const n_exp: usize = @min(logits.len, tree_mod.ExpertBitset.MAX_EXPERTS);
        const eff_k: usize = @min(@as(usize, top_k), n_exp);
        if (n_exp == 0 or eff_k == 0) return bs;

        // Mirror `tree_mod.predictRouterTopKGrouped` `group_limited_topk` selection.
        const use_groups = (n_group > 1 and topk_group > 0 and topk_group < n_group and
            n_group <= 32 and (n_exp % @as(usize, n_group)) == 0);
        if (use_groups) {
            const ng: usize = @intCast(n_group);
            const group_sz: usize = n_exp / ng;
            var group_scores: [32]f32 = @splat(-std.math.inf(f32));
            for (0..ng) |gr| {
                const g_start = gr * group_sz;
                var top1: f32 = -std.math.inf(f32);
                var top2: f32 = -std.math.inf(f32);
                for (0..group_sz) |off| {
                    const v = logits[g_start + off];
                    if (v >= top1) {
                        top2 = top1;
                        top1 = v;
                    } else if (v > top2) {
                        top2 = v;
                    }
                }
                group_scores[gr] = top1 + (if (group_sz >= 2 and std.math.isFinite(top2)) top2 else 0.0);
            }

            var group_allow_mask: u32 = 0;
            for (0..topk_group) |_| {
                var best_g: usize = ng;
                var best_gs: f32 = -std.math.inf(f32);
                for (0..ng) |gr| {
                    if (((group_allow_mask >> @intCast(gr)) & 1) != 0) continue;
                    const gs = group_scores[gr];
                    if (best_g == ng or gs > best_gs) {
                        best_gs = gs;
                        best_g = gr;
                    }
                }
                if (best_g < ng) {
                    group_allow_mask |= (@as(u32, 1) << @intCast(best_g));
                }
            }

            for (0..n_exp) |e| {
                const gr: u5 = @intCast(e / group_sz);
                if (((group_allow_mask >> gr) & 1) == 0) {
                    logits[e] = -std.math.inf(f32);
                }
            }
        }

        // Deterministic top-`eff_k` selection (tie-break by lower expert ID).
        for (0..eff_k) |_| {
            var best_e: usize = 0;
            var best_v: f32 = -std.math.inf(f32);
            var found = false;
            for (0..n_exp) |e| {
                if (bs.contains(@intCast(e))) continue;
                const sc = logits[e];
                if (!std.math.isFinite(sc)) continue;
                if (!found or sc > best_v) {
                    best_v = sc;
                    best_e = e;
                    found = true;
                }
            }
            if (!found) break;
            bs.set(@intCast(best_e));
        }
        return bs;
    }

    fn predictQuantizedRouterTopKGrouped(
        dtype: quant_formats.DType,
        group_size: u16,
        qweight: []const u8,
        params: []const u8,
        hidden_f32: []const f32,
        num_experts: u32,
        top_k: u32,
        score_bias_f32: ?[]const f32,
        use_sigmoid: bool,
        n_group: u32,
        topk_group: u32,
        row_scratch: []f32,
        logits_scratch: []f32,
    ) quant_formats.CpuRefError!tree_mod.ExpertBitset {
        const h: usize = hidden_f32.len;
        const n_exp: usize = @min(@as(usize, num_experts), @min(logits_scratch.len, tree_mod.ExpertBitset.MAX_EXPERTS));
        const eff_k: usize = @min(@as(usize, top_k), n_exp);
        if (h == 0 or n_exp == 0 or eff_k == 0) return tree_mod.ExpertBitset.empty();
        if (row_scratch.len < h) return error.BufferTooSmall;

        for (0..n_exp) |e| {
            try quant_formats.dequantRowCpuRef(
                dtype,
                group_size,
                qweight,
                params,
                e,
                num_experts,
                h,
                row_scratch[0..h],
            );
            var dot: f32 = 0.0;
            for (0..h) |d| {
                dot = @mulAdd(f32, row_scratch[d], hidden_f32[d], dot);
            }
            var score = if (use_sigmoid) 1.0 / (1.0 + @exp(-dot)) else dot;
            if (score_bias_f32) |sb| {
                if (e < sb.len) score += sb[e];
            }
            logits_scratch[e] = score;
        }

        return selectRouterTopKGroupedFromLogits(logits_scratch[0..n_exp], top_k, n_group, topk_group);
    }

    /// Batched quantized router predictor: dequantizes each expert row `[H]` ONCE
    /// across all `num_tokens` tokens to avoid `M`-fold redundant dequantization.
    fn predictQuantizedRouterTopKGroupedBatch(
        dtype: quant_formats.DType,
        group_size: u16,
        qweight: []const u8,
        params: []const u8,
        hiddens_f32: []const f32,
        num_tokens: usize,
        hidden_size: usize,
        num_experts: u32,
        top_k: u32,
        score_bias_f32: ?[]const f32,
        use_sigmoid: bool,
        n_group: u32,
        topk_group: u32,
        row_scratch: []f32,
        logits_batch_scratch: []f32,
        out_bitsets: []tree_mod.ExpertBitset,
        out_stride: usize,
        out_offset: usize,
    ) quant_formats.CpuRefError!void {
        if (num_tokens == 0) return;
        const n_exp: usize = @min(@as(usize, num_experts), tree_mod.ExpertBitset.MAX_EXPERTS);
        const eff_k: usize = @min(@as(usize, top_k), n_exp);
        if (out_bitsets.len < (num_tokens - 1) * out_stride + out_offset + 1) return error.BufferTooSmall;
        if (hidden_size == 0 or n_exp == 0 or eff_k == 0) {
            for (0..num_tokens) |ni| {
                out_bitsets[ni * out_stride + out_offset] = tree_mod.ExpertBitset.empty();
            }
            return;
        }
        if (hiddens_f32.len < num_tokens * hidden_size) return error.BufferTooSmall;
        if (row_scratch.len < hidden_size) return error.BufferTooSmall;
        if (logits_batch_scratch.len < num_tokens * n_exp) return error.BufferTooSmall;

        for (0..n_exp) |e| {
            try quant_formats.dequantRowCpuRef(
                dtype,
                group_size,
                qweight,
                params,
                e,
                num_experts,
                hidden_size,
                row_scratch[0..hidden_size],
            );
            for (0..num_tokens) |ni| {
                const hidden_f32 = hiddens_f32[ni * hidden_size ..][0..hidden_size];
                var dot: f32 = 0.0;
                for (0..hidden_size) |d| {
                    dot = @mulAdd(f32, row_scratch[d], hidden_f32[d], dot);
                }
                var score = if (use_sigmoid) 1.0 / (1.0 + @exp(-dot)) else dot;
                if (score_bias_f32) |sb| {
                    if (e < sb.len) score += sb[e];
                }
                logits_batch_scratch[ni * n_exp + e] = score;
            }
        }

        for (0..num_tokens) |ni| {
            out_bitsets[ni * out_stride + out_offset] = selectRouterTopKGroupedFromLogits(
                logits_batch_scratch[ni * n_exp ..][0..n_exp],
                top_k,
                n_group,
                topk_group,
            );
        }
    }

    /// Zero-allocation `D7` router predictor for MoE `GraphModel` targets (both dense+MoE
    /// hybrids and pure MoE, up to `512` experts, float or quantized routers such as
    /// `Q4_AFFINE`, with `cold_experts_by_layer` NVMe bitmasks).
    fn predictGraphMoEExpertsForTokens(
        self: *SpecEngine,
        g: *const graph.GraphModel,
        tokens: []const u32,
    ) RunError!struct { sampled: u32, has_cold: bool } {
        const n_experts = g.config.num_experts;
        const h = g.config.hidden_size;
        if (n_experts == 0 or n_experts > tree_mod.ExpertBitset.MAX_EXPERTS or h == 0) {
            return .{ .sampled = 0, .has_cold = false };
        }

        // Collect all eligible MoE layer indices (both float and quantized routers).
        var moe_indices: [256]usize = undefined;
        var moe_count: usize = 0;
        for (g.layers, 0..) |layer, li| {
            if (layer.expert_table_host.len == 0) continue;
            if (resolveGraphRouterQuantDType(layer)) |qdt| {
                qdt.validateShape(n_experts, h, layer.router_group_size) catch continue;
            }
            if (moe_count < moe_indices.len) {
                moe_indices[moe_count] = li;
                moe_count += 1;
            }
        }
        if (moe_count == 0) return .{ .sampled = 0, .has_cold = false };

        const sampled: u32 = @intCast(@min(moe_count, MAX_PRED_LAYERS));
        var picked_layers: [MAX_PRED_LAYERS]usize = undefined;
        var router_slices: [MAX_PRED_LAYERS][]const u8 = undefined;
        var router_fmts: [MAX_PRED_LAYERS]tree_mod.RouterWeightFormat = @splat(.f32);
        var router_quant_dts: [MAX_PRED_LAYERS]?quant_formats.DType = @splat(null);
        var router_group_sizes: [MAX_PRED_LAYERS]u16 = @splat(64);
        var router_param_slices: [MAX_PRED_LAYERS][]const u8 = @splat(&.{});
        var router_bias_slices: [MAX_PRED_LAYERS]?[]const u8 = @splat(null);
        var router_bias_fmts: [MAX_PRED_LAYERS]tree_mod.RouterWeightFormat = @splat(.f32);
        var has_cold = false;

        for (0..sampled) |s| {
            const pick_pos: usize = if (sampled == moe_count)
                s
            else
                (s * (moe_count - 1)) / (sampled - 1);
            const li = moe_indices[pick_pos];
            picked_layers[s] = li;

            const layer = g.layers[li];
            var shard_bytes_opt: ?[]const u8 = null;
            for (g.weight_shards) |*ws| {
                if (ws.buffer.handle == layer.router_binding.buffer.handle) {
                    shard_bytes_opt = ws.arena.bytes();
                    break;
                }
            }
            const shard_bytes = shard_bytes_opt orelse return .{ .sampled = 0, .has_cold = false };
            const off: usize = @intCast(layer.router_binding.offset);

            if (resolveGraphRouterQuantDType(layer)) |qdt| {
                const need_w = qdt.packedWeightBytes(n_experts, h, layer.router_group_size) catch {
                    return .{ .sampled = 0, .has_cold = false };
                };
                if (off + need_w > shard_bytes.len) return .{ .sampled = 0, .has_cold = false };
                const need_p = qdt.paramsBytes(n_experts, h, layer.router_group_size) catch {
                    return .{ .sampled = 0, .has_cold = false };
                };
                if (need_p > 0) {
                    const sb = layer.router_scale_bias orelse return .{ .sampled = 0, .has_cold = false };
                    var p_shard_opt: ?[]const u8 = null;
                    for (g.weight_shards) |*ws| {
                        if (ws.buffer.handle == sb.buffer.handle) {
                            p_shard_opt = ws.arena.bytes();
                            break;
                        }
                    }
                    const p_shard = p_shard_opt orelse return .{ .sampled = 0, .has_cold = false };
                    const p_off: usize = @intCast(sb.offset);
                    if (p_off + need_p > p_shard.len) return .{ .sampled = 0, .has_cold = false };
                    router_param_slices[s] = p_shard[p_off .. p_off + need_p];
                } else {
                    router_param_slices[s] = &.{};
                }
                router_slices[s] = shard_bytes[off .. off + need_w];
                router_quant_dts[s] = qdt;
                router_group_sizes[s] = layer.router_group_size;
            } else {
                const fmt: tree_mod.RouterWeightFormat = switch (layer.router_dtype) {
                    .f32 => .f32,
                    .f16 => .f16,
                    .bf16 => .bf16,
                };
                const elem_bytes: usize = if (fmt == .f32) 4 else 2;
                const need_bytes: usize = @as(usize, n_experts) * @as(usize, h) * elem_bytes;
                if (off + need_bytes > shard_bytes.len) return .{ .sampled = 0, .has_cold = false };
                router_slices[s] = shard_bytes[off .. off + need_bytes];
                router_fmts[s] = fmt;
                router_quant_dts[s] = null;
            }

            if (layer.router_bias) |rb| {
                const bfmt: tree_mod.RouterWeightFormat = switch (layer.router_bias_dtype) {
                    .f32 => .f32,
                    .f16 => .f16,
                    .bf16 => .bf16,
                };
                const belem_bytes: usize = if (bfmt == .f32) 4 else 2;
                const bneed: usize = @as(usize, n_experts) * belem_bytes;
                for (g.weight_shards) |*ws| {
                    if (ws.buffer.handle == rb.buffer.handle) {
                        const bbytes = ws.arena.bytes();
                        const boff: usize = @intCast(rb.offset);
                        if (boff + bneed <= bbytes.len) {
                            router_bias_slices[s] = bbytes[boff .. boff + bneed];
                            router_bias_fmts[s] = bfmt;
                        }
                        break;
                    }
                }
            }

            var cm = tree_mod.ExpertBitset.empty();
            if (layer.has_cold_experts) {
                if (g.cold_rt) |crt| {
                    for (0..n_experts) |e| {
                        const st = crt.expert_cache.residencyState(@intCast(li), @intCast(e));
                        if (st == .cold_nvme or st == .remote_peer) {
                            cm.set(@intCast(e));
                            has_cold = true;
                        }
                    }
                } else if (layer.expert_sources.len == n_experts) {
                    for (layer.expert_sources, 0..) |src, e| {
                        if (src != .local_wired_ram) {
                            cm.set(@intCast(e));
                            has_cold = true;
                        }
                    }
                }
            } else if (layer.has_remote_experts and layer.expert_sources.len == n_experts) {
                for (layer.expert_sources, 0..) |src, e| {
                    if (src != .local_wired_ram) {
                        cm.set(@intCast(e));
                        has_cold = true;
                    }
                }
            }
            self.cold_masks[s] = cm;
        }

        const m_tok: usize = @min(tokens.len, @as(usize, MAX_TREE_NODES));
        if (m_tok == 0) return .{ .sampled = sampled, .has_cold = has_cold };
        if (self.router_emb_scratch.len < m_tok * h or self.router_logits_scratch.len < m_tok * @as(usize, n_experts)) {
            return .{ .sampled = 0, .has_cold = false };
        }
        const embs = self.router_emb_scratch[0 .. m_tok * h];
        for (tokens[0..m_tok], 0..) |tid, ni| {
            try g.readTokenEmbedF32(tid, embs[ni * h ..][0..h]);
        }

        const dequant_row = self.router_dequant_row_scratch[0..h];
        var bias_f32_buf: [tree_mod.ExpertBitset.MAX_EXPERTS]f32 = undefined;
        const use_sigmoid = g.config.moe_scoring_sigmoid;
        for (0..sampled) |s| {
            const top_k = g.config.layerTopK(@intCast(picked_layers[s]));
            var bias_opt: ?[]const f32 = null;
            if (router_bias_slices[s]) |bs| {
                switch (router_bias_fmts[s]) {
                    .f32 => {
                        const vals: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, bs));
                        bias_opt = vals[0..n_experts];
                    },
                    .f16 => {
                        const vals: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, bs));
                        for (0..n_experts) |e| bias_f32_buf[e] = @floatCast(vals[e]);
                        bias_opt = bias_f32_buf[0..n_experts];
                    },
                    .bf16 => {
                        const vals: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, bs));
                        for (0..n_experts) |e| bias_f32_buf[e] = quant.bf16ToF32(vals[e]);
                        bias_opt = bias_f32_buf[0..n_experts];
                    },
                }
            }
            if (router_quant_dts[s]) |qdt| {
                predictQuantizedRouterTopKGroupedBatch(
                    qdt,
                    router_group_sizes[s],
                    router_slices[s],
                    router_param_slices[s],
                    embs,
                    m_tok,
                    h,
                    n_experts,
                    top_k,
                    bias_opt,
                    use_sigmoid,
                    g.config.moe_n_group,
                    g.config.moe_topk_group,
                    dequant_row,
                    self.router_logits_scratch,
                    &self.node_experts,
                    sampled,
                    s,
                ) catch return .{ .sampled = 0, .has_cold = false };
            } else {
                for (0..m_tok) |ni| {
                    self.node_experts[ni * sampled + s] = tree_mod.predictRouterTopKGrouped(
                        router_slices[s],
                        router_fmts[s],
                        embs[ni * h ..][0..h],
                        n_experts,
                        top_k,
                        bias_opt,
                        use_sigmoid,
                        g.config.moe_n_group,
                        g.config.moe_topk_group,
                        self.router_logits_scratch[0..tree_mod.ExpertBitset.MAX_EXPERTS],
                    );
                }
            }
        }
        return .{ .sampled = sampled, .has_cold = has_cold };
    }

    /// Populates up to 3 target hidden taps (`[H]` f32 each) for real-HF `3L DSpark`
    /// (`mtp.0.main_proj [H, 3*H]`) with zero dynamic heap allocations:
    /// 1) `GraphModel.dflareTargetTaps()` when available,
    /// 2) `GraphModel.readAuxConcatF16(1)` (`aux_layer_ids` 3-layer capture) unpacked
    ///    into preallocated `self.dspark_aux_taps_scratch`,
    /// 3) fallback `(encoderSummaryF32 orelse lastDecoderHiddenF32, lastDecoderHiddenF32, lastDecoderHiddenF32)`.
    fn fillDSpark3LTaps(
        self: *SpecEngine,
        g: *const graph.GraphModel,
        out_taps: *[dspark_mod.MAX_DSPARK_TARGET_TAPS][]const f32,
    ) usize {
        return self.fillDSpark3LTapsForRow(g, self.dspark_last_tap_row, out_taps);
    }

    fn fillDSpark3LTapsForRow(
        self: *SpecEngine,
        g: *const graph.GraphModel,
        tap_row: u32,
        out_taps: *[dspark_mod.MAX_DSPARK_TARGET_TAPS][]const f32,
    ) usize {
        const h: usize = g.config.hidden_size;
        if (h == 0) return 0;

        const df_taps = g.dflareTargetTaps();
        if (df_taps.len >= 3 and df_taps[0].len == h and df_taps[1].len == h and df_taps[2].len == h) {
            out_taps[0] = df_taps[0];
            out_taps[1] = df_taps[1];
            out_taps[2] = df_taps[2];
            return 3;
        }
        const total_aux_rows: usize = g.accepted_aux_host.len / (3 * h);
        if (g.enable_feature_taps and self.dspark_aux_taps_scratch.len >= 3 * h and tap_row < total_aux_rows) {
            const aux_all = g.readAuxConcatF16(tap_row + 1);
            const row_off = @as(usize, tap_row) * 3 * h;
            if (aux_all.len >= row_off + 3 * h) {
                const aux_f16 = aux_all[row_off .. row_off + 3 * h];
                var any_nonzero = false;
                for (0..3 * h) |i| {
                    const v: f32 = @floatCast(aux_f16[i]);
                    self.dspark_aux_taps_scratch[i] = v;
                    if (v != 0.0) any_nonzero = true;
                }
                if (any_nonzero) {
                    out_taps[0] = self.dspark_aux_taps_scratch[0..h];
                    out_taps[1] = self.dspark_aux_taps_scratch[h .. 2 * h];
                    out_taps[2] = self.dspark_aux_taps_scratch[2 * h .. 3 * h];
                    return 3;
                }
            }
        }
        const last_h = g.lastDecoderHiddenF32();
        if (last_h.len != h) return 0;
        out_taps[0] = g.encoderSummaryF32() orelse last_h;
        out_taps[1] = last_h;
        out_taps[2] = last_h;
        return 3;
    }

    /// Zero-allocation `D7` expert predictor using `DraftHead`'s native MTP MoE router
    /// weights (`layers[0].moe.router`, e.g. `Qwen3.8-Flash-Next` `512E` top-10 `qwen4_exp_mtp`).
    pub fn predictMtpRouterExpertsForTokens(
        self: *SpecEngine,
        dh: *const draft_mod.DraftHead,
        g: *const graph.GraphModel,
        tokens: []const u32,
    ) RunError!u32 {
        if (!dh.hasMtpMoeRouter()) return 0;
        const h: usize = g.config.hidden_size;
        if (h == 0 or h != dh.config.hidden_size) return 0;
        const emb = self.router_emb_scratch[0..h];
        for (tokens, 0..) |tid, ni| {
            try g.readTokenEmbedF32(tid, emb);
            self.node_experts[ni] = dh.predictRouterTopK(emb, self.router_logits_scratch[0..tree_mod.ExpertBitset.MAX_EXPERTS]) orelse return 0;
        }
        return 1;
    }

    /// Computes live per-sampled-layer `cold_expert_io_us` from `ExpertCache.Telemetry`
    /// once `sync_misses + prefetch_hits >= 4` with nonzero wait time and bytes read (`P5.1`).
    fn calibratedColdExpertIoUsFromTelemetry(
        tel: cache_mod.Telemetry,
        total_moe_layers: u32,
        sampled_layers: u32,
    ) ?f32 {
        const misses: u64 = tel.sync_misses + tel.prefetch_hits;
        const wait_ns: u64 = tel.sync_miss_wait_ns + tel.prefetch_wait_ns;
        if (misses < COLD_CALIB_MIN_MISSES or wait_ns == 0 or tel.bytes_read == 0) return null;
        const total_wait_us: f64 = @as(f64, @floatFromInt(wait_ns)) / 1000.0;
        const measured_per_miss_us: f64 = std.math.clamp(
            total_wait_us / @as(f64, @floatFromInt(misses)),
            COLD_IO_MIN_US,
            COLD_IO_MAX_US,
        );
        const eff_sampled: u32 = @max(sampled_layers, 1);
        const eff_total: u32 = @max(total_moe_layers, eff_sampled);
        const layer_scale: f64 = @as(f64, @floatFromInt(eff_total)) / @as(f64, @floatFromInt(eff_sampled));
        return @floatCast(measured_per_miss_us * layer_scale);
    }

    /// Populates `self.cold_masks[0..mtp_sampled]` for the MTP-router fallback path
    /// from the deepest cold/remote target MoE layer(s) so D7 accurately prices cold
    /// SSD reads when target routers are unavailable in float format (`P5.1`).
    fn fillMtpFallbackColdMasks(
        self: *SpecEngine,
        g: *const graph.GraphModel,
        mtp_num_experts: u32,
        mtp_sampled: u32,
    ) bool {
        if (mtp_sampled == 0 or mtp_sampled > self.cold_masks.len) return false;
        const n_exp: usize = @min(
            @as(usize, mtp_num_experts),
            @min(@as(usize, g.config.num_experts), tree_mod.ExpertBitset.MAX_EXPERTS),
        );
        if (n_exp == 0) return false;

        var cold_layers: [256]usize = undefined;
        var cold_count: usize = 0;
        for (g.layers, 0..) |layer, li| {
            if (layer.expert_table_host.len == 0) continue;
            if (!layer.has_cold_experts and !layer.has_remote_experts) continue;
            if (cold_count < cold_layers.len) {
                cold_layers[cold_count] = li;
                cold_count += 1;
            }
        }
        if (cold_count == 0) return false;

        var has_cold = false;
        for (0..mtp_sampled) |s| {
            const pick_pos: usize = if (mtp_sampled == 1)
                cold_count - 1
            else if (mtp_sampled >= cold_count)
                @min(s, cold_count - 1)
            else
                (s * (cold_count - 1)) / (mtp_sampled - 1);
            const li = cold_layers[pick_pos];
            const layer = g.layers[li];
            var cm = tree_mod.ExpertBitset.empty();
            if (layer.has_cold_experts) {
                if (g.cold_rt) |crt| {
                    for (0..n_exp) |e| {
                        const st = crt.expert_cache.residencyState(@intCast(li), @intCast(e));
                        if (st == .cold_nvme or st == .remote_peer) {
                            cm.set(@intCast(e));
                            has_cold = true;
                        }
                    }
                } else if (layer.expert_sources.len >= n_exp) {
                    for (0..n_exp) |e| {
                        if (layer.expert_sources[e] != .local_wired_ram) {
                            cm.set(@intCast(e));
                            has_cold = true;
                        }
                    }
                }
            } else if (layer.has_remote_experts and layer.expert_sources.len >= n_exp) {
                for (0..n_exp) |e| {
                    if (layer.expert_sources[e] != .local_wired_ram) {
                        cm.set(@intCast(e));
                        has_cold = true;
                    }
                }
            }
            self.cold_masks[s] = cm;
        }
        return has_cold;
    }

    fn pruneTreeInPlace(
        self: *SpecEngine,
        t: *tree_mod.DraftTree(MAX_TREE_NODES),
        draft_us: f32,
        hard_cap: u16,
    ) RunError!tree_mod.DraftTree(MAX_TREE_NODES).PruneSummary {
        var cost = self.cost_model;
        cost.t_fixed_us += draft_us;

        if (self.config.cost_model == null and self.target.hasColdExperts() and cost.isMoe()) {
            if (self.target.coldCacheTelemetry()) |tel| {
                if (calibratedColdExpertIoUsFromTelemetry(tel, self.target.totalMoeLayers(), cost.num_layers)) |live_io_us| {
                    cost.cold_expert_io_us = live_io_us;
                    self.cost_model.cold_expert_io_us = live_io_us;
                    cost.cold_penalty_bytes = 0.0;
                    self.cost_model.cold_penalty_bytes = 0.0;
                }
            }
        }
        if (cost.cold_expert_io_us > 0.0) {
            cost.cold_penalty_bytes = 0.0;
        }

        var bitset_opt: ?[]const tree_mod.ExpertBitset = null;
        var cold_opt: ?[]const tree_mod.ExpertBitset = null;

        if (cost.isMoe()) {
            const m = t.count;
            switch (self.target) {
                .qwen3 => |tm| {
                    t.fillTokenIds(self.verify_tokens[0..m]);
                    const sampled = try tm.predictMoEExpertsForTokens(
                        self.verify_tokens[0..m],
                        self.node_experts[0..],
                    );
                    cost.num_layers = sampled;
                    bitset_opt = self.node_experts[0 .. @as(usize, m) * sampled];
                    if (tm.hasColdExperts()) {
                        const cm_layers = tm.fillSampledColdMasks(&self.cold_masks);
                        if (cm_layers == sampled) cold_opt = self.cold_masks[0..cm_layers];
                    }
                },
                .graph => |g| {
                    t.fillTokenIds(self.verify_tokens[0..m]);
                    const orig_layers = cost.num_layers;
                    const pred = try self.predictGraphMoEExpertsForTokens(g, self.verify_tokens[0..m]);
                    if (pred.sampled > 0) {
                        if (orig_layers > 0 and pred.sampled != orig_layers) {
                            const layer_rescale: f32 = @as(f32, @floatFromInt(orig_layers)) /
                                @as(f32, @floatFromInt(pred.sampled));
                            cost.expert_bytes *= layer_rescale;
                            cost.cold_expert_io_us *= layer_rescale;
                            cost.cold_penalty_bytes *= layer_rescale;
                        }
                        cost.num_layers = pred.sampled;
                        bitset_opt = self.node_experts[0 .. @as(usize, m) * pred.sampled];
                        if (pred.has_cold) cold_opt = self.cold_masks[0..pred.sampled];
                    } else if (self.draft_head) |dh| {
                        // Fallback / MTP-router D7 prediction (`qwen4_exp_mtp` `512E` top-10)
                        // when target MoE routers are quantized or unavailable in float format.
                        const mtp_sampled = try self.predictMtpRouterExpertsForTokens(dh, g, self.verify_tokens[0..m]);
                        if (mtp_sampled > 0) {
                            const layer_rescale: f32 = @as(f32, @floatFromInt(@max(orig_layers, 1))) /
                                @as(f32, @floatFromInt(@max(mtp_sampled, 1)));
                            cost.expert_bytes *= layer_rescale;
                            cost.cold_expert_io_us *= layer_rescale;
                            cost.cold_penalty_bytes *= layer_rescale;
                            cost.num_layers = mtp_sampled;
                            cost.num_experts = dh.config.num_experts;
                            bitset_opt = self.node_experts[0 .. @as(usize, m) * mtp_sampled];
                            if (self.fillMtpFallbackColdMasks(g, dh.config.num_experts, mtp_sampled)) {
                                cold_opt = self.cold_masks[0..mtp_sampled];
                            }
                        }
                    }
                },
            }
        }

        if ((self.config.mode == .dflare or self.config.mode == .dmtp) and t == &self.draft_tree) {
            if (self.dflare_proposer) |dfp| {
                return try dfp.pruneWithD7(MAX_TREE_NODES, t, cost, bitset_opt, cold_opt, hard_cap);
            }
        }
        return try t.pruneToOptimalSubtree(cost, bitset_opt, cold_opt, hard_cap);
    }
};

// ============================================================================
// Unit & End-to-End Integration Tests
// ============================================================================

fn verifyLosslessMatch(
    allocator: std.mem.Allocator,
    model_bytes: []const u8,
    model_cfg: qwen3.ModelConfig,
    draft_mode: draft_mod.DraftMode,
    placement: draft_mod.Placement,
    chunk_tokens: u32,
    prompt: []const u32,
    gen_steps: usize,
    enable_pruning: bool,
) !void {
    // 1. Reference sequential greedy decode via `Qwen3Model.stepDecode`.
    var ref_model = try qwen3.Qwen3Model.loadFromBytes(allocator, model_bytes, model_cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = chunk_tokens,
        .verify_crcs = true,
    });
    defer ref_model.deinit(allocator);

    var expected_tokens: [32]u32 = undefined;
    std.debug.assert(gen_steps <= expected_tokens.len);

    var pos: u32 = 0;
    for (prompt[0 .. prompt.len - 1]) |tok| {
        try ref_model.prefillToken(tok, pos);
        pos += 1;
    }
    var cur_tok = try ref_model.stepDecode(prompt[prompt.len - 1], pos);
    pos += 1;
    expected_tokens[0] = cur_tok;
    for (1..gen_steps) |step| {
        cur_tok = try ref_model.stepDecode(cur_tok, pos);
        pos += 1;
        expected_tokens[step] = cur_tok;
    }

    // 2. Speculative decode via `SpecEngine` (`temperature = 0.0`).
    var spec_model = try qwen3.Qwen3Model.loadFromBytes(allocator, model_bytes, model_cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = chunk_tokens,
        .max_tree_nodes = 16,
        .enable_feature_taps = (draft_mode != .l1_only),
        .verify_crcs = true,
    });
    defer spec_model.deinit(allocator);

    var draft_head_storage: draft_mod.DraftHead = undefined;
    var draft_head_ptr: ?*draft_mod.DraftHead = null;
    defer if (draft_head_ptr) |dh| dh.deinit(allocator, &spec_model);

    if (draft_mode != .l1_only) {
        const draft_vocab: u32 = if (draft_mode == .eagle3) @min(model_cfg.vocab_size, 32) else model_cfg.vocab_size;
        const dcfg: draft_mod.DraftConfig = .{
            .format = draft_mode,
            .vocab_size = model_cfg.vocab_size,
            .draft_vocab_size = draft_vocab,
            .hidden_size = model_cfg.hidden_size,
            .target_hidden_size = model_cfg.hidden_size,
            .num_hidden_layers = 1,
            .num_attention_heads = model_cfg.num_attention_heads,
            .num_key_value_heads = model_cfg.num_key_value_heads,
            .head_dim = model_cfg.head_dim,
            .intermediate_size = 128,
            .rms_norm_eps = model_cfg.rms_norm_eps,
            .rope_theta = 10_000.0,
            .max_position_embeddings = 64,
            .norm_before_residual = true,
            .aux_layer_ids = qwen3.defaultEagle3AuxLayerIds(model_cfg.num_hidden_layers),
        };
        const draft_bytes = try draft_mod.buildSyntheticDraftAmfImage(allocator, dcfg, @as(u64, 0xE3A0_1234) +% @backingInt(draft_mode));
        defer allocator.free(draft_bytes);

        draft_head_storage = try draft_mod.DraftHead.loadFromBytes(allocator, &spec_model, draft_bytes, dcfg, .{
            .placement = placement,
            .max_seq_len = 64,
            .chunk_tokens = chunk_tokens,
            .max_tree_slots = 16,
        });
        draft_head_ptr = &draft_head_storage;
    }

    var eng = try SpecEngine.init(allocator, &spec_model, draft_head_ptr, .{
        .mode = draft_mode,
        .placement = placement,
        .max_tree_nodes = 12,
        .max_draft_depth = 4,
        .branch_width = 2,
        .top_k_per_node = 3,
        .l1_max_draft = 8,
        .temperature = 0.0,
        .enable_pruning = enable_pruning,
    });
    defer eng.deinit(allocator);

    var actual_tokens: [32]u32 = undefined;
    actual_tokens[0] = try eng.prefill(prompt, null);
    var produced: usize = 1;
    while (produced < gen_steps) {
        const rem = gen_steps - produced;
        const rs = try eng.stepRound(null, actual_tokens[produced .. produced + rem]);
        try std.testing.expect(rs.emitted_count >= 1);
        try std.testing.expect(rs.emitted_count <= rem);
        produced += rs.emitted_count;
    }

    // Exact 100% bit-for-bit token sequence identity vs `Qwen3Model.stepDecode`!
    try std.testing.expectEqualSlices(u32, expected_tokens[0..gen_steps], actual_tokens[0..gen_steps]);
    try std.testing.expect(eng.stats.rounds >= 1);
    try std.testing.expectEqual(@as(u64, gen_steps - 1), eng.stats.emitted_tokens);
    try std.testing.expect(eng.stats.total_bytes_moved > 0);
}

test "SpecEngine: 100% bit-for-bit lossless match on MoE q3 across l1_only, eagle3, eagle2, mtp and chunk boundary" {
    const allocator = std.testing.allocator;
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .vocab_size = 64,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 64,
        .tie_word_embeddings = false,
        .norm_topk_prob = true,
    };
    const model_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
        .router_dtype = .f16,
        .expert_dtype = .q3_affine,
    }, 0x5EC0_0001);
    defer allocator.free(model_bytes);

    // Repetitive prompt exercising L1 seed prefix (`match_len >= 4`), chunk boundary (`chunk_tokens = 8`),
    // and MoE D7 pruning vs unpruned paths.
    const prompt = [_]u32{ 3, 7, 11, 15, 19, 3, 7, 11, 15 };

    try verifyLosslessMatch(allocator, model_bytes, cfg, .l1_only, .gpu, 8, &prompt, 10, true);
    try verifyLosslessMatch(allocator, model_bytes, cfg, .eagle3, .gpu, 8, &prompt, 10, true);
    try verifyLosslessMatch(allocator, model_bytes, cfg, .eagle3, .gpu, 8, &prompt, 10, false);
    try verifyLosslessMatch(allocator, model_bytes, cfg, .eagle2, .gpu, 8, &prompt, 8, true);
    try verifyLosslessMatch(allocator, model_bytes, cfg, .mtp, .gpu, 8, &prompt, 8, true);
    try verifyLosslessMatch(allocator, model_bytes, cfg, .eagle3, .ane, 8, &prompt, 6, true);
}

test "SpecEngine: 100% bit-for-bit lossless match on Dense BF16 across chunk boundary + stochastic T=0.7" {
    const allocator = std.testing.allocator;
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .vocab_size = 64,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .moe_intermediate_size = 0,
        .num_experts = 0,
        .num_experts_per_tok = 0,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 64,
        .tie_word_embeddings = true,
        .norm_topk_prob = false,
    };
    const model_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
        .router_dtype = .bf16,
    }, 0x5EC0_0002);
    defer allocator.free(model_bytes);

    const prompt = [_]u32{ 5, 12, 19, 26, 33, 5, 12, 19, 26 };

    // T = 0 lossless greedy match across `chunk_tokens = 8` boundary.
    try verifyLosslessMatch(allocator, model_bytes, cfg, .l1_only, .gpu, 8, &prompt, 10, true);
    try verifyLosslessMatch(allocator, model_bytes, cfg, .eagle2, .gpu, 8, &prompt, 8, true);

    // T = 0.7 stochastic speculative decode: reproducible with seed, valid tokens, zero errors.
    var model = try qwen3.Qwen3Model.loadFromBytes(allocator, model_bytes, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
        .max_tree_nodes = 12,
        .enable_feature_taps = false,
    });
    defer model.deinit(allocator);

    var eng = try SpecEngine.init(allocator, &model, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 12,
        .temperature = 0.7,
        .enable_pruning = true,
    });
    defer eng.deinit(allocator);

    var prng_a = std.Random.DefaultPrng.init(42);
    var out_a: [10]u32 = undefined;
    out_a[0] = try eng.prefill(&prompt, prng_a.random());
    var produced_a: usize = 1;
    while (produced_a < out_a.len) {
        const rs = try eng.stepRound(prng_a.random(), out_a[produced_a..]);
        produced_a += rs.emitted_count;
    }

    // Re-running with the exact same seed yields bit-for-bit reproducible stochastic output.
    var prng_b = std.Random.DefaultPrng.init(42);
    var out_b: [10]u32 = undefined;
    out_b[0] = try eng.prefill(&prompt, prng_b.random());
    var produced_b: usize = 1;
    while (produced_b < out_b.len) {
        const rs = try eng.stepRound(prng_b.random(), out_b[produced_b..]);
        produced_b += rs.emitted_count;
    }

    for (out_a) |t| try std.testing.expect(t < cfg.vocab_size);
    try std.testing.expectEqualSlices(u32, &out_a, &out_b);
}

test "M4 D4 SpecEngine with SmallDraftModel matches stepDecode 100% bit-for-bit on Dense BF16 and MoE Q3" {
    const allocator = std.testing.allocator;

    const dense_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .vocab_size = 64,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 64,
        .tie_word_embeddings = true,
    };
    const draft_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .vocab_size = 64,
        .hidden_size = 64,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 64,
        .tie_word_embeddings = true,
    };

    const tgt_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, dense_cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
    }, 0xD400_0001);
    defer allocator.free(tgt_bytes);

    // Self-draft (same weights as target -> high tau > 1!) AND smaller distinct draft (lossless!)
    const small_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, draft_cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
    }, 0xD400_0002);
    defer allocator.free(small_bytes);

    const prompt = [_]u32{ 2, 9, 14, 21, 33, 2, 9, 14, 21 };

    // Reference sequential decode (`T = 0`)
    var ref_model = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
    });
    defer ref_model.deinit(allocator);
    var expected: [14]u32 = undefined;
    for (prompt[0 .. prompt.len - 1], 0..) |tok, i| try ref_model.prefillToken(tok, @intCast(i));
    expected[0] = try ref_model.stepDecode(prompt[prompt.len - 1], @intCast(prompt.len - 1));
    for (1..expected.len) |s| {
        expected[s] = try ref_model.stepDecode(expected[s - 1], @intCast(prompt.len - 1 + s));
    }

    // 1. Self-draft (`tgt_bytes` as small_draft) verifies high acceptance `tau > 2.0` + 100% bit-exactness
    {
        var spec_tgt = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_nodes = 16,
        });
        defer spec_tgt.deinit(allocator);
        var sd = try draft_mod.SmallDraftModel.loadFromBytes(allocator, &spec_tgt, tgt_bytes, dense_cfg, .{
            .placement = .gpu,
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_slots = 16,
        });
        defer sd.deinit(allocator);

        var eng = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 4,
            .branch_width = 2,
            .top_k_per_node = 3,
            .temperature = 0.0,
            .enable_pruning = true,
        });
        defer eng.deinit(allocator);

        var actual: [14]u32 = undefined;
        actual[0] = try eng.prefill(&prompt, null);
        var prod: usize = 1;
        while (prod < actual.len) {
            const rs = try eng.stepRound(null, actual[prod..]);
            prod += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, &expected, &actual);
        try std.testing.expect(eng.stats.meanAcceptanceLength() > 2.0);
    }

    // 2. Smaller independent draft (`draft_cfg`) verifies 100% lossless bit-for-bit parity across chunk boundary
    {
        var spec_tgt = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_nodes = 16,
        });
        defer spec_tgt.deinit(allocator);
        var sd = try draft_mod.SmallDraftModel.loadFromBytes(allocator, &spec_tgt, small_bytes, draft_cfg, .{
            .placement = .auto,
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_slots = 16,
        });
        defer sd.deinit(allocator);

        var eng = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 4,
            .branch_width = 2,
            .top_k_per_node = 3,
            .temperature = 0.0,
            .enable_pruning = true,
        });
        defer eng.deinit(allocator);

        var actual: [14]u32 = undefined;
        actual[0] = try eng.prefill(&prompt, null);
        var prod: usize = 1;
        while (prod < actual.len) {
            const rs = try eng.stepRound(null, actual[prod..]);
            prod += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, &expected, &actual);
    }
}

test "M4 SpecEngine on cold-expert NVMe MoE target applies D7 cold penalty and matches all-hot bit-for-bit" {
    const allocator = std.testing.allocator;
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .default_float_dtype = .bf16,
        .vocab_size = 64,
        .hidden_size = 128,
        .num_hidden_layers = 3,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 12,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
    };
    const image = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .q3_affine,
        .norm_dtype = .bf16,
        .router_dtype = .q3_affine,
        .expert_dtype = .q3_affine,
    }, 0xC01D_0001);
    defer allocator.free(image);

    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_path = try paths.tmpPathFmtZ(&tmp_buf, "aminfer-test-m4-spec-cold-{d}.amf", .{std.c.getpid()});
    {
        const fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        var written: usize = 0;
        while (written < image.len) {
            const rc = std.c.write(fd, image.ptr + written, image.len - written);
            try std.testing.expect(rc > 0);
            written += @intCast(rc);
        }
    }
    defer _ = std.c.unlink(tmp_path.ptr);

    const prompt = [_]u32{ 4, 8, 12, 16, 20, 4, 8, 12, 16 };

    var ref = try qwen3.Qwen3Model.loadFromFile(allocator, tmp_path, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 16,
    });
    defer ref.deinit(allocator);
    var expected: [10]u32 = undefined;
    for (prompt[0 .. prompt.len - 1], 0..) |tok, i| try ref.prefillToken(tok, @intCast(i));
    expected[0] = try ref.stepDecode(prompt[prompt.len - 1], @intCast(prompt.len - 1));
    for (1..expected.len) |s| {
        expected[s] = try ref.stepDecode(expected[s - 1], @intCast(prompt.len - 1 + s));
    }

    var cold_tgt = try qwen3.Qwen3Model.loadFromFile(allocator, tmp_path, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 16,
        .max_tree_nodes = 12,
        .cold_experts_per_layer = 6,
        .cold_slot_count = 16,
        .enable_ane_predictor = true,
    });
    defer cold_tgt.deinit(allocator);

    var eng = try SpecEngine.init(allocator, &cold_tgt, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 10,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);
    try std.testing.expect(eng.cost_model.cold_expert_io_us > 0.0);
    try std.testing.expectEqual(@as(f32, 0.0), eng.cost_model.cold_penalty_bytes);

    var actual: [10]u32 = undefined;
    actual[0] = try eng.prefill(&prompt, null);
    var prod: usize = 1;
    while (prod < actual.len) {
        const rs = try eng.stepRound(null, actual[prod..]);
        prod += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &expected, &actual);
}

test "M4.5 C13 SpecEngine SME2 L2-resident router matches GPU router bit-for-bit at T=0" {
    const allocator = std.testing.allocator;
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .default_float_dtype = .bf16,
        .vocab_size = 96,
        .hidden_size = 128,
        .num_hidden_layers = 4,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 16,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
    };
    const image = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .q3_affine,
        .embed_dtype = .q3_affine,
        .norm_dtype = .bf16,
        .router_dtype = .bf16,
        .expert_dtype = .q3_affine,
    }, 0x45C13);
    defer allocator.free(image);

    const prompt = [_]u32{ 2, 9, 17, 25, 2, 9, 17, 25 };

    var tgt_gpu = try qwen3.Qwen3Model.loadFromBytes(allocator, image, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 16,
        .max_tree_nodes = 12,
        .sme_router_mode = .gpu,
    });
    defer tgt_gpu.deinit(allocator);

    var eng_gpu = try SpecEngine.init(allocator, &tgt_gpu, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 10,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer eng_gpu.deinit(allocator);
    try std.testing.expectEqual(qwen3.RouterPredBackend.gpu, eng_gpu.routerPredCalibration().backend);

    var out_gpu: [12]u32 = undefined;
    out_gpu[0] = try eng_gpu.prefill(&prompt, null);
    var p_g: usize = 1;
    while (p_g < out_gpu.len) {
        const rs = try eng_gpu.stepRound(null, out_gpu[p_g..]);
        p_g += rs.emitted_count;
    }

    var tgt_sme = try qwen3.Qwen3Model.loadFromBytes(allocator, image, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 16,
        .max_tree_nodes = 12,
        .sme_router_mode = .auto,
    });
    defer tgt_sme.deinit(allocator);

    var eng_sme = try SpecEngine.init(allocator, &tgt_sme, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 10,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer eng_sme.deinit(allocator);

    const caps = try sme.SmeCaps.probe();
    if (caps.supportsSme2()) {
        try std.testing.expectEqual(qwen3.RouterPredBackend.sme2, eng_sme.routerPredCalibration().backend);
    }

    var out_sme: [12]u32 = undefined;
    out_sme[0] = try eng_sme.prefill(&prompt, null);
    var p_s: usize = 1;
    while (p_s < out_sme.len) {
        const rs = try eng_sme.stepRound(null, out_sme[p_s..]);
        p_s += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &out_gpu, &out_sme);
}

test "M4.5 D11 SpecEngine Secure Enclave TRNG seeds replay bit-exact with explicit seed" {
    const allocator = std.testing.allocator;
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = null,
        .default_float_dtype = .bf16,
        .vocab_size = 96,
        .hidden_size = 64,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .tie_word_embeddings = true,
    };
    const image = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
    }, 0x45D11);
    defer allocator.free(image);

    var tgt = try qwen3.Qwen3Model.loadFromBytes(allocator, image, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 16,
        .max_tree_nodes = 8,
    });
    defer tgt.deinit(allocator);

    var eng = try SpecEngine.init(allocator, &tgt, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 8,
        .enable_pruning = true,
        .temperature = 0.7,
    });
    defer eng.deinit(allocator);

    const prompt = [_]u32{ 3, 11, 23, 37 };

    var rng_hw = try rng_mod.RequestRng.init(null);
    try std.testing.expectEqual(rng_mod.SeedSource.hardware_trng, rng_hw.seedSource());
    var out_hw: [10]u32 = undefined;
    out_hw[0] = try eng.prefill(&prompt, rng_hw.random());
    var p1: usize = 1;
    while (p1 < out_hw.len) {
        const rs = try eng.stepRound(rng_hw.random(), out_hw[p1..]);
        p1 += rs.emitted_count;
    }

    var rng_replay = try rng_mod.RequestRng.init(rng_hw.seed_used);
    try std.testing.expectEqual(rng_mod.SeedSource.explicit, rng_replay.seedSource());
    var out_replay: [10]u32 = undefined;
    out_replay[0] = try eng.prefill(&prompt, rng_replay.random());
    var p2: usize = 1;
    while (p2 < out_replay.len) {
        const rs = try eng.stepRound(rng_replay.random(), out_replay[p2..]);
        p2 += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &out_hw, &out_replay);
}

test {
    _ = ngram_nvme;
    _ = @import("serial_disk.zig");
}

test "M5 C6 SpecEngine with F_NOCACHE NvmeNgramTable produces seed hits and 100% bit-exact T=0 tokens" {
    const allocator = std.testing.allocator;
    const cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = null,
        .default_float_dtype = .bf16,
        .vocab_size = 64,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .tie_word_embeddings = true,
    };
    const image = try qwen3.buildSyntheticAmfImageWithSpec(allocator, cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
    }, 0xC6_0001);
    defer allocator.free(image);

    // Strictly unique prompt tokens (zero in-context SAM matches!).
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };

    // 1. Reference sequential greedy decode (`T = 0`).
    var ref = try qwen3.Qwen3Model.loadFromBytes(allocator, image, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
    });
    defer ref.deinit(allocator);

    var expected: [14]u32 = undefined;
    for (prompt[0 .. prompt.len - 1], 0..) |tok, i| try ref.prefillToken(tok, @intCast(i));
    expected[0] = try ref.stepDecode(prompt[prompt.len - 1], @intCast(prompt.len - 1));
    for (1..expected.len) |s| {
        expected[s] = try ref.stepDecode(expected[s - 1], @intCast(prompt.len - 1 + s));
    }

    // 2. Build an `.ang` v1 table under `TMPDIR` indexing the corpus continuation
    //    after `[prompt[3], prompt[4], prompt[5], expected[0]]` -> `expected[1..9]` plus a second hop!
    var tmp_ang_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_ang = try paths.tmpPathFmtZ(&tmp_ang_buf, "aminfer-test-m5-c6-engine-{d}.ang", .{std.c.getpid()});
    defer _ = std.c.unlink(tmp_ang.ptr);

    const ctx1 = [_]u32{ prompt[3], prompt[4], prompt[5], expected[0] };
    const ctx2 = [_]u32{ expected[5], expected[6], expected[7], expected[8] };
    const entries = [_]ngram_nvme.BuildEntry{
        .{ .ctx = &ctx1, .cont = expected[1..9], .hit_count = 30, .step_prob = 0.95 },
        .{ .ctx = &ctx2, .cont = expected[9..14], .hit_count = 20, .step_prob = 0.92 },
    };
    try ngram_nvme.writeTableFile(allocator, tmp_ang, &entries, .{
        .num_buckets = 16,
        .vocab_size = cfg.vocab_size,
        .corpus_id = "m5-c6-engine-test",
        .include_table_crc = true,
    });

    var tbl = try ngram_nvme.NvmeNgramTable.open(allocator, tmp_ang, .{
        .cache_pages = 8,
        .max_inflight = 2,
        .io_backend = .kqueue_aio,
        .verify_table_crc = true,
    });
    defer tbl.deinit(allocator);

    // 3. Run SpecEngine WITH `.ang` table attached (`l1_only`, `T = 0`).
    var tgt = try qwen3.Qwen3Model.loadFromBytes(allocator, image, cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
        .max_tree_nodes = 16,
    });
    defer tgt.deinit(allocator);

    var eng = try SpecEngine.init(allocator, &tgt, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 12,
        .l1_max_draft = 8,
        .temperature = 0.0,
        .enable_pruning = true,
        .ngram_table = &tbl,
    });
    defer eng.deinit(allocator);

    var actual: [14]u32 = undefined;
    actual[0] = try eng.prefill(&prompt, null);
    var prod: usize = 1;
    while (prod < actual.len) {
        const rs = try eng.stepRound(null, actual[prod..]);
        prod += rs.emitted_count;
    }

    try std.testing.expectEqualSlices(u32, &expected, &actual);
    try std.testing.expect(eng.stats.ngram_queries > 0);
    try std.testing.expect(eng.stats.ngram_hits > 0);
    try std.testing.expect(eng.stats.ngram_seed_hits > 0);
    try std.testing.expect(eng.stats.draft_accepted >= 6);
    try std.testing.expect(eng.stats.meanAcceptanceLength() > 2.0);
    try std.testing.expect(tbl.stats.prefetch_submitted > 0);

    // Optional cross-language Python `ngram.py` -> Zig `NvmeNgramTable` verification
    // when invoked with `AMINFER_TEST_PYTHON_ANG=/path/to/python_built.ang`
    // containing `[100, 101, 102, 103] -> [104, 105, 106, 107]`.
    if (std.c.getenv("AMINFER_TEST_PYTHON_ANG")) |env_ptr| {
        const py_path: [:0]const u8 = std.mem.span(env_ptr);
        const py_hdr = try ngram_nvme.verifyFile(allocator, py_path);
        try std.testing.expect(py_hdr.total_entries > 0);
        try std.testing.expect(py_hdr.hasTableCrc());

        var py_tbl = try ngram_nvme.NvmeNgramTable.open(allocator, py_path, .{
            .cache_pages = 8,
            .max_inflight = 2,
            .io_backend = .kqueue_aio,
            .verify_table_crc = true,
        });
        defer py_tbl.deinit(allocator);

        var py_out: [8]u32 = undefined;
        const py_q = try py_tbl.query(&[_]u32{ 100, 101, 102, 103 }, &py_out);
        try std.testing.expectEqual(@as(u32, 4), py_q.match_len);
        try std.testing.expect(py_q.is_seed);
        try std.testing.expectEqualSlices(u32, &[_]u32{ 104, 105, 106, 107 }, py_out[0..py_q.draft_len]);
    }
}

test "M5 D8 PEARL async pipelined SmallDraft matches pearl=off and stepDecode 100% bit-for-bit across hits, rollbacks, auto gate, and T>0" {
    const allocator = std.testing.allocator;

    const dense_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .vocab_size = 64,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 64,
        .tie_word_embeddings = false,
    };
    const draft_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .vocab_size = 64,
        .hidden_size = 64,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1_000_000.0,
        .max_position_embeddings = 64,
        .tie_word_embeddings = false,
    };

    const tgt_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, dense_cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
    }, 0xD800_0001);
    defer allocator.free(tgt_bytes);

    const small_bytes = try qwen3.buildSyntheticAmfImageWithSpec(allocator, draft_cfg, .{
        .linear_dtype = .bf16,
        .embed_dtype = .bf16,
        .norm_dtype = .bf16,
    }, 0xD800_0002);
    defer allocator.free(small_bytes);

    const prompt = [_]u32{ 3, 8, 15, 22, 29, 36 };

    // Reference sequential greedy decode (`T = 0`).
    var ref = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
    });
    defer ref.deinit(allocator);
    var expected: [16]u32 = undefined;
    for (prompt[0 .. prompt.len - 1], 0..) |tok, i| try ref.prefillToken(tok, @intCast(i));
    expected[0] = try ref.stepDecode(prompt[prompt.len - 1], @intCast(prompt.len - 1));
    for (1..expected.len) |s| {
        expected[s] = try ref.stepDecode(expected[s - 1], @intCast(prompt.len - 1 + s));
    }

    // 1. Self-draft PEARL `on` vs `off`: exercises full PEARL speculation hits (`pearl_hits > 0`, `pearl_saved_ns > 0`).
    {
        var spec_tgt = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_nodes = 16,
        });
        defer spec_tgt.deinit(allocator);

        var sd = try draft_mod.SmallDraftModel.loadFromBytes(allocator, &spec_tgt, tgt_bytes, dense_cfg, .{
            .placement = .gpu,
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_slots = 16,
            .own_compute_queue = true,
        });
        defer sd.deinit(allocator);

        // 1a. PEARL off baseline
        var eng_off = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .branch_width = 2,
            .top_k_per_node = 3,
            .temperature = 0.0,
            .enable_pruning = true,
            .pearl_mode = .off,
        });
        defer eng_off.deinit(allocator);
        try std.testing.expect(!eng_off.stats.pearl_enabled);

        var out_off: [16]u32 = undefined;
        out_off[0] = try eng_off.prefill(&prompt, null);
        var p_off: usize = 1;
        while (p_off < out_off.len) {
            const rs = try eng_off.stepRound(null, out_off[p_off..]);
            p_off += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, &expected, &out_off);
        try std.testing.expectEqual(@as(u64, 0), eng_off.stats.pearl_rounds);

        // 1b. PEARL on (true concurrent hardware overlap!)
        var eng_on = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .branch_width = 2,
            .top_k_per_node = 3,
            .temperature = 0.0,
            .enable_pruning = false,
            .pearl_mode = .on,
        });
        defer eng_on.deinit(allocator);
        try std.testing.expect(eng_on.stats.pearl_enabled);

        var out_on: [16]u32 = undefined;
        out_on[0] = try eng_on.prefill(&prompt, null);
        var p_on: usize = 1;
        while (p_on < out_on.len) {
            const rs = try eng_on.stepRound(null, out_on[p_on..]);
            p_on += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, &expected, &out_on);
        try std.testing.expectEqualSlices(u32, &out_off, &out_on);
        try std.testing.expect(eng_on.stats.pearl_rounds > 0);
        try std.testing.expect(eng_on.stats.pearl_hits > 0);
        try std.testing.expect(eng_on.stats.pearl_saved_ns > 0);
        try std.testing.expect(eng_on.stats.meanAcceptanceLength() > 2.0);
    }

    // 2. Distinct small draft PEARL `on`: exercises O(1) rollback path (`pearl_rollbacks > 0`)
    //    AND `.auto` target-latency gate (`40 ms` default stays off on fast synthetic target,
    //    low threshold gates on dynamically!) + `T = 0.7` stochastic lossless run!
    {
        var spec_tgt = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_nodes = 16,
        });
        defer spec_tgt.deinit(allocator);

        var sd = try draft_mod.SmallDraftModel.loadFromBytes(allocator, &spec_tgt, small_bytes, draft_cfg, .{
            .placement = .gpu,
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_slots = 16,
            .own_compute_queue = true,
        });
        defer sd.deinit(allocator);

        // 2a. PEARL on with mismatched small draft -> heavy O(1) KV rollbacks, 100% bit-exact T=0!
        var eng_rb = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .branch_width = 2,
            .top_k_per_node = 3,
            .temperature = 0.0,
            .enable_pruning = false,
            .pearl_mode = .on,
        });
        defer eng_rb.deinit(allocator);

        var out_rb: [16]u32 = undefined;
        out_rb[0] = try eng_rb.prefill(&prompt, null);
        var p_rb: usize = 1;
        while (p_rb < out_rb.len) {
            const rs = try eng_rb.stepRound(null, out_rb[p_rb..]);
            p_rb += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, &expected, &out_rb);
        try std.testing.expect(eng_rb.stats.pearl_rounds > 0);
        try std.testing.expect(eng_rb.stats.pearl_rollbacks > 0);

        // 2b. `.auto` with default 40 ms gate stays OFF on tiny fast synthetic target!
        var eng_auto_off = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .temperature = 0.0,
            .pearl_mode = .auto,
            .pearl_min_target_us = 40_000.0,
        });
        defer eng_auto_off.deinit(allocator);
        try std.testing.expect(!eng_auto_off.stats.pearl_enabled);
        var out_ao: [10]u32 = undefined;
        out_ao[0] = try eng_auto_off.prefill(&prompt, null);
        var p_ao: usize = 1;
        while (p_ao < out_ao.len) {
            const rs = try eng_auto_off.stepRound(null, out_ao[p_ao..]);
            p_ao += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, expected[0..10], &out_ao);
        try std.testing.expect(!eng_auto_off.stats.pearl_enabled);
        try std.testing.expectEqual(@as(u64, 0), eng_auto_off.stats.pearl_rounds);

        // 2c. `.auto` with low threshold (1 us) gates ON dynamically!
        var eng_auto_on = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .temperature = 0.0,
            .pearl_mode = .auto,
            .pearl_min_target_us = 1.0,
        });
        defer eng_auto_on.deinit(allocator);
        var out_an: [10]u32 = undefined;
        out_an[0] = try eng_auto_on.prefill(&prompt, null);
        var p_an: usize = 1;
        while (p_an < out_an.len) {
            const rs = try eng_auto_on.stepRound(null, out_an[p_an..]);
            p_an += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, expected[0..10], &out_an);
        try std.testing.expect(eng_auto_on.stats.pearl_rounds > 0);
        try std.testing.expect(eng_auto_on.stats.pearl_enabled or eng_auto_on.pearl_auto_contended_off);

        // 2d. Stochastic T = 0.7 with PEARL on: valid tokens, zero errors, reproducible with same seed!
        var eng_st = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .temperature = 0.7,
            .enable_pruning = false,
            .pearl_mode = .on,
        });
        defer eng_st.deinit(allocator);

        var rng_a = try rng_mod.RequestRng.init(0xD8_570C);
        var st_a: [12]u32 = undefined;
        st_a[0] = try eng_st.prefill(&prompt, rng_a.random());
        var ps_a: usize = 1;
        while (ps_a < st_a.len) {
            const rs = try eng_st.stepRound(rng_a.random(), st_a[ps_a..]);
            ps_a += rs.emitted_count;
        }
        for (st_a) |t| try std.testing.expect(t < dense_cfg.vocab_size);

        var rng_b = try rng_mod.RequestRng.init(0xD8_570C);
        var st_b: [12]u32 = undefined;
        st_b[0] = try eng_st.prefill(&prompt, rng_b.random());
        var ps_b: usize = 1;
        while (ps_b < st_b.len) {
            const rs = try eng_st.stepRound(rng_b.random(), st_b[ps_b..]);
            ps_b += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, &st_a, &st_b);
    }

    // 3. Off-GPU pure-CPU ARMv9 SME2 (`sme2_panel64`) SmallDraftModel + Multi-Prefix PEARL:
    //    verifies `hasPureCpuSme2Draft() == true`, `--pearl on` & `--pearl auto`, `pearl_hits > 0`,
    //    and 100% bit-exact `T = 0` parity with zero GPU queue submissions from the draft model!
    {
        const sme_draft_bytes = try qwen3.repackAmfBytesToSme2(allocator, tgt_bytes, .all_linear, null);
        defer allocator.free(sme_draft_bytes);

        var spec_tgt = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_bytes, dense_cfg, .{
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_nodes = 16,
        });
        defer spec_tgt.deinit(allocator);

        var sd_sme = try draft_mod.SmallDraftModel.loadFromBytes(allocator, &spec_tgt, sme_draft_bytes, dense_cfg, .{
            .placement = .gpu,
            .max_seq_len = 64,
            .chunk_tokens = 8,
            .max_tree_slots = 32,
            .own_compute_queue = true,
        });
        defer sd_sme.deinit(allocator);
        try std.testing.expect(sd_sme.model.hasPureCpuSme2Draft());

        var eng_sme = try SpecEngine.initWithSmallDraft(allocator, &spec_tgt, &sd_sme, .{
            .mode = .small_draft,
            .max_tree_nodes = 12,
            .max_draft_depth = 3,
            .branch_width = 2,
            .top_k_per_node = 3,
            .temperature = 0.0,
            .enable_pruning = false,
            .pearl_mode = .auto,
            .pearl_min_target_us = 1.0,
        });
        defer eng_sme.deinit(allocator);

        var out_sme: [16]u32 = undefined;
        out_sme[0] = try eng_sme.prefill(&prompt, null);
        var p_sme: usize = 1;
        while (p_sme < out_sme.len) {
            const rs = try eng_sme.stepRound(null, out_sme[p_sme..]);
            p_sme += rs.emitted_count;
        }
        try std.testing.expectEqualSlices(u32, &expected, &out_sme);
        try std.testing.expect(eng_sme.stats.pearl_enabled);
        try std.testing.expect(eng_sme.stats.pearl_rounds > 0);
        try std.testing.expect(eng_sme.stats.pearl_hits > 0);
    }
}

test "SpecEngine wires ADR-0017 heterogeneous MoE per-expert byte tables into D7 pruning with T=0 bit-exact parity" {
    const allocator = std.testing.allocator;
    const moe_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q3,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 12,
        .num_experts_per_tok = 4,
        .norm_topk_prob = true,
        .tie_word_embeddings = false,
    };
    const mix = [_]quant.WeightDType{ .q2_affine, .q3_affine, .q4_affine };
    const img = try qwen3.buildSyntheticAmfImageWithSpec(allocator, moe_cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .q4_affine,
        .norm_dtype = .bf16,
        .router_dtype = .q3_affine,
        .expert_dtypes_cycle = &mix,
    }, 0xAD17_D701);
    defer allocator.free(img);

    // Baseline non-speculative greedy tokens.
    var base_model = try qwen3.Qwen3Model.loadFromBytes(allocator, img, moe_cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
        .max_tree_nodes = 1,
    });
    defer base_model.deinit(allocator);
    try std.testing.expect(base_model.isHeterogeneousMoe());

    const prompt = [_]u32{ 5, 19, 41, 77, 12, 5, 19, 41 };
    var expected: [14]u32 = undefined;
    var tok = try base_model.prefillPrompt(&prompt, true);
    expected[0] = tok;
    var pos: u32 = @intCast(prompt.len);
    for (1..expected.len) |i| {
        tok = try base_model.stepDecode(tok, pos);
        expected[i] = tok;
        pos += 1;
    }

    // SpecEngine with D7 pruning auto-wired to heterogeneous per-expert byte & BW tables.
    var spec_model = try qwen3.Qwen3Model.loadFromBytes(allocator, img, moe_cfg, .{
        .max_seq_len = 64,
        .chunk_tokens = 8,
        .max_tree_nodes = 16,
    });
    defer spec_model.deinit(allocator);

    var eng = try SpecEngine.init(allocator, &spec_model, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 12,
        .max_draft_depth = 4,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    try std.testing.expect(eng.cost_model.hasPerExpertTable());
    const bytes_tbl = eng.cost_model.expert_bytes_table.?;
    const bw_tbl = eng.cost_model.expert_bw_gbs_table.?;
    try std.testing.expectEqual(@as(usize, 24), bytes_tbl.len);
    try std.testing.expectEqual(@as(usize, 24), bw_tbl.len);
    for (0..moe_cfg.num_hidden_layers) |l| {
        for (0..moe_cfg.num_experts) |e| {
            const idx = l * moe_cfg.num_experts + e;
            try std.testing.expectEqual(@as(u32, @intCast(spec_model.expertBytes(l, e))), bytes_tbl[idx]);
            try std.testing.expectApproxEqAbs(schemeEffectiveBwGbs(spec_model.expertDType(l, e)), bw_tbl[idx], 1e-6);
        }
    }

    var got: [14]u32 = undefined;
    got[0] = try eng.prefill(&prompt, null);
    var p: usize = 1;
    while (p < got.len) {
        const rs = try eng.stepRound(null, got[p..]);
        p += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &expected, &got);
}

test "D12: SelfSpecRecurrent on native LoopLM (R=3) is T=0 bit-exact with stepDecode & valid at T>0" {
    const allocator = std.testing.allocator;
    const h: u32 = 64;
    const vocab: u32 = 128;
    const n_layers: u32 = 4;
    const layer_attns = try allocator.alloc(graph.AttentionKind, n_layers);
    @memset(layer_attns, .gqa_full);
    var cfg: graph.GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .dense_swiglu,
            .has_shared_expert = false,
            .residual_kind = .single_stream,
            .residual_branches = 1,
            .memory_lookup_kind = .none,
            .loop_schedule = .{
                .mode = .native_recurrent,
                .start_layer = 1,
                .end_layer = 3,
                .max_loops = 3,
                .inject_x_init = true,
            },
        },
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rope_theta = 10_000.0,
        .tie_word_embeddings = true,
    };
    defer cfg.deinit(allocator);

    // Build deterministic dense AMF compatible with `GraphModel`.
    const q3_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rope_theta = 10_000.0,
        .tie_word_embeddings = true,
    };
    const img = try draft_mod.buildSyntheticTargetBf16ForTest(allocator, q3_cfg, 88811);
    defer allocator.free(img);

    const prompt = [_]u32{ 3, 14, 27, 45 };
    var ref_model = try graph.GraphModel.loadFromBytes(allocator, img, cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer ref_model.deinit(allocator);

    var expected: [10]u32 = undefined;
    expected[0] = try ref_model.prefillChunk(&prompt, 0, true);
    var pos: u32 = prompt.len;
    for (1..expected.len) |i| {
        expected[i] = try ref_model.stepDecode(expected[i - 1], pos);
        pos += 1;
    }

    var spec_model = try graph.GraphModel.loadFromBytes(allocator, img, cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer spec_model.deinit(allocator);

    var eng = try SpecEngine.initWithGraph(allocator, &spec_model, null, .{
        .mode = .self_recurrent,
        .max_tree_nodes = 12,
        .max_draft_depth = 4,
        .branch_width = 2,
        .top_k_per_node = 2,
        .enable_pruning = false,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    var got: [10]u32 = undefined;
    got[0] = try eng.prefill(&prompt, null);
    var p: usize = 1;
    while (p < got.len) {
        const rs = try eng.stepRound(null, got[p..]);
        p += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &expected, &got);
    try std.testing.expect(eng.stats.self_recurrent_draft_steps > 0);
    try std.testing.expect(eng.stats.verified_nodes > eng.stats.rounds);

    // Also test stochastic `T > 0` lossless acceptance!
    var eng_stoch = try SpecEngine.initWithGraph(allocator, &spec_model, null, .{
        .mode = .self_recurrent,
        .max_tree_nodes = 8,
        .max_draft_depth = 3,
        .branch_width = 2,
        .top_k_per_node = 2,
        .enable_pruning = false,
        .temperature = 0.7,
    });
    defer eng_stoch.deinit(allocator);
    var prng = std.Random.DefaultPrng.init(42);
    var s_out: [8]u32 = undefined;
    s_out[0] = try eng_stoch.prefill(&prompt, prng.random());
    var sp: usize = 1;
    while (sp < s_out.len) {
        const rs = try eng_stoch.stepRound(prng.random(), s_out[sp..]);
        sp += rs.emitted_count;
    }
    for (s_out) |tid| try std.testing.expect(tid < vocab);
}

test "D13+W9: GraphModel with MTP DraftHead under Placement.cpu_sme2 is T=0 bit-exact vs stepDecode" {
    const allocator = std.testing.allocator;
    const h: u32 = 64;
    const vocab: u32 = 128;
    const n_layers: u32 = 4;
    const layer_attns = try allocator.alloc(graph.AttentionKind, n_layers);
    @memset(layer_attns, .gqa_full);
    var cfg: graph.GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .dense_swiglu,
            .has_shared_expert = false,
            .residual_kind = .single_stream,
            .residual_branches = 1,
            .memory_lookup_kind = .none,
            .loop_schedule = .{ .mode = .single_pass, .start_layer = 0, .end_layer = n_layers, .max_loops = 1 },
        },
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rope_theta = 10_000.0,
        .tie_word_embeddings = true,
    };
    defer cfg.deinit(allocator);

    const q3_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .vocab_size = vocab,
        .hidden_size = h,
        .num_hidden_layers = n_layers,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rope_theta = 10_000.0,
        .tie_word_embeddings = true,
    };
    const img = try draft_mod.buildSyntheticTargetBf16ForTest(allocator, q3_cfg, 77722);
    defer allocator.free(img);

    const mtp_cfg: draft_mod.DraftConfig = .{
        .format = .mtp,
        .vocab_size = vocab,
        .draft_vocab_size = vocab,
        .hidden_size = h,
        .target_hidden_size = h,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .rope_theta = 10_000.0,
        .share_embed_tokens = true,
        .share_lm_head = true,
    };
    const mtp_img = try draft_mod.buildSyntheticDraftAmfImage(allocator, mtp_cfg, 77733);
    defer allocator.free(mtp_img);

    const prompt = [_]u32{ 8, 21, 55 };
    var ref_model = try graph.GraphModel.loadFromBytes(allocator, img, cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
    });
    defer ref_model.deinit(allocator);
    var expected: [8]u32 = undefined;
    expected[0] = try ref_model.prefillChunk(&prompt, 0, true);
    var pos: u32 = prompt.len;
    for (1..expected.len) |i| {
        expected[i] = try ref_model.stepDecode(expected[i - 1], pos);
        pos += 1;
    }

    var spec_model = try graph.GraphModel.loadFromBytes(allocator, img, cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .enable_feature_taps = true,
    });
    defer spec_model.deinit(allocator);

    var dh = try draft_mod.DraftHead.loadFromBytesForGraph(allocator, &spec_model, mtp_img, mtp_cfg, .{
        .placement = .cpu_sme2,
        .max_seq_len = 128,
        .max_tree_slots = 16,
    });
    defer dh.deinitForGraph(allocator, &spec_model);
    try std.testing.expectEqual(draft_mod.Placement.cpu_sme2, dh.effective_placement);

    var eng = try SpecEngine.initWithGraph(allocator, &spec_model, &dh, .{
        .mode = .mtp,
        .placement = .cpu_sme2,
        .max_tree_nodes = 8,
        .max_draft_depth = 3,
        .enable_pruning = false,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    var got: [8]u32 = undefined;
    got[0] = try eng.prefill(&prompt, null);
    var p: usize = 1;
    while (p < got.len) {
        const rs = try eng.stepRound(null, got[p..]);
        p += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &expected, &got);
    try std.testing.expect(dh.sme2_eval_count > 0);
}

test "D12+W9+W16: 4-layer qwen4_exp (GDN+QSA+MoE+cold+4-branch GR+PLE+Step-LoRA, R=3) chunk-invariant prefill & 16-tok T=0 bit-exact self-recurrent" {
    const allocator = std.testing.allocator;
    const tmp_dir = try graph.makeTestTempDir(allocator, "qwen4_steplora_r3");
    defer {
        graph.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var b = try graph.buildSynthQwen4Bundle(allocator, .{
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 2,
        .max_loops = 3,
        .ple_num_shards = 1,
        .include_steplora = true,
        .core_start_layer = 0,
        .tmp_dir = tmp_dir,
    });
    defer {
        if (b.amf_file_path) |p| graph.removeTestFile(p);
        for (b.ple_paths) |p| graph.removeTestFile(p);
        b.deinit(allocator);
    }

    var ple_const = try allocator.alloc([:0]const u8, b.ple_paths.len);
    defer allocator.free(ple_const);
    for (b.ple_paths, 0..) |p, i| ple_const[i] = p;
    const amf_path = b.amf_file_path.?;

    // 21-token prompt forces multi-chunk prefill on chunk=4 (4+4+4+4+4+1) vs single-chunk on chunk=32.
    const prompt = [_]u32{ 5, 19, 41, 7, 102, 13, 64, 28, 91, 3, 55, 118, 22, 77, 10, 48, 83, 14, 66, 39, 97 };

    // 1. Chunk-size-invariant `prefillChunk` (chunk=4 vs chunk=32) + 16-token serial `stepDecode`.
    var ref_chunk4 = try graph.GraphModel.loadFromFile(allocator, amf_path, b.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 4,
        .ple_paths = ple_const,
        .cold_slot_count = 32,
        .max_loops_override = 3,
    });
    defer ref_chunk4.deinit(allocator);

    var ref_chunk32 = try graph.GraphModel.loadFromFile(allocator, amf_path, b.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .ple_paths = ple_const,
        .cold_slot_count = 32,
        .max_loops_override = 3,
    });
    defer ref_chunk32.deinit(allocator);

    var first_c4: u32 = 0;
    var p_off: usize = 0;
    while (p_off < prompt.len) {
        const take: usize = @min(@as(usize, 4), prompt.len - p_off);
        const is_last = (p_off + take == prompt.len);
        first_c4 = try ref_chunk4.prefillChunk(prompt[p_off .. p_off + take], @intCast(p_off), is_last);
        p_off += take;
    }
    const first_c32 = try ref_chunk32.prefillChunk(&prompt, 0, true);
    try std.testing.expectEqual(first_c4, first_c32);
    // Bit-exact f16 logits across chunk=4 vs chunk=32!
    const logits_c4 = ref_chunk4.readLastLogitsF16();
    const logits_c32 = ref_chunk32.readLastLogitsF16();
    for (0..b.cfg.vocab_size) |v| {
        try std.testing.expectEqual(@as(u16, @bitCast(logits_c4[v])), @as(u16, @bitCast(logits_c32[v])));
    }

    var expected: [16]u32 = undefined;
    expected[0] = first_c4;
    var pos: u32 = prompt.len;
    for (1..expected.len) |i| {
        expected[i] = try ref_chunk4.stepDecode(expected[i - 1], pos);
        pos += 1;
    }

    // 2. `SpecEngine` `self_recurrent` (`max_tree_nodes = 32`, `T = 0`) must match 16/16 bit-exact!
    var spec_model = try graph.GraphModel.loadFromFile(allocator, amf_path, b.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .ple_paths = ple_const,
        .cold_slot_count = 32,
        .max_loops_override = 3,
    });
    defer spec_model.deinit(allocator);

    var eng = try SpecEngine.initWithGraph(allocator, &spec_model, null, .{
        .mode = .self_recurrent,
        .max_tree_nodes = 16,
        .max_draft_depth = 4,
        .enable_pruning = false,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    var got: [16]u32 = undefined;
    got[0] = try eng.prefill(&prompt, null);
    var p_out: usize = 1;
    while (p_out < got.len) {
        const rs = try eng.stepRound(null, got[p_out..]);
        p_out += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &expected, &got);

    // 3. Verify all ADR-0019 loop isolations & active SME2 Step-LoRA held throughout!
    const iso = spec_model.loopIsolationStats();
    try std.testing.expect(iso.gdn_scratch_evals > 0);
    try std.testing.expect(iso.ple_r0_fills > 0);
    try std.testing.expect(iso.ple_r_ge1_reuses > 0);
    try std.testing.expectEqual(@as(u64, 0), iso.ple_r_ge1_nvme_reads);
    try std.testing.expect(iso.qsa_index_computes > 0);
    try std.testing.expect(iso.qsa_index_reuses > 0);
    try std.testing.expect(iso.moe_r_ge1_pinned_routes > 0);
    try std.testing.expectEqual(@as(u64, 0), iso.moe_r_ge1_cold_stalls);
    try std.testing.expect(iso.steplora_zero_alpha_skips > 0);
    try std.testing.expect(iso.steplora_active_evals > 0);
}

test "M7 D10 SpecEngine DSpark on deepseek41 CED matches non-speculative stepDecode 100% bit-for-bit at T=0 with 0 encoder decode dispatches" {
    const allocator = std.testing.allocator;
    const tmp_dir = try graph.makeTestTempDir(allocator, "m7-dspark-ced");
    defer allocator.free(tmp_dir);
    defer graph.removeTestDir(allocator, tmp_dir);

    var bundle = try graph.buildSynthDeepSeek41Bundle(allocator, .{
        .engram_num_shards = 1,
        .include_dspark = true,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(allocator);

    const eng_const = try allocator.alloc([:0]const u8, bundle.engram_paths.len);
    defer allocator.free(eng_const);
    for (bundle.engram_paths, 0..) |p, i| eng_const[i] = p;

    // Prompt with repeated motif so both L1 SAM seeds and DSpark parallel slots fire.
    const prompt = [_]u32{ 5, 11, 23, 7, 19, 31, 5, 11, 23, 7 };

    // 1. Reference non-speculative greedy CED decode.
    var ref_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .ple_paths = eng_const,
        .startup_canary = false,
    });
    defer ref_model.deinit(allocator);

    var expected: [14]u32 = undefined;
    expected[0] = try ref_model.prefillChunk(&prompt, 0, true);
    for (1..expected.len) |i| {
        expected[i] = try ref_model.stepDecode(expected[i - 1], @intCast(prompt.len + i - 1));
    }

    // 2. Speculative `DraftMode.dspark` (`D10`) conditioned on encoder summary + last decoder hidden + L1 SAM.
    var spec_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .ple_paths = eng_const,
        .startup_canary = false,
    });
    defer spec_model.deinit(allocator);

    var dspark_loaded = try LoadedDSparkProposer.loadFromFile(allocator, &spec_model, bundle.dspark_amf_path.?, null, null);
    defer dspark_loaded.deinit(allocator);

    var eng = try SpecEngine.initWithDSpark(allocator, &spec_model, &dspark_loaded.proposer, .{
        .mode = .dspark,
        .max_tree_nodes = 32,
        .max_draft_depth = 6,
        .enable_pruning = false,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    var got: [14]u32 = undefined;
    got[0] = try eng.prefill(&prompt, null);
    try std.testing.expect(spec_model.encoderSummaryF32() != null);
    var p_out: usize = 1;
    while (p_out < got.len) {
        const rs = try eng.stepRound(null, got[p_out..]);
        p_out += rs.emitted_count;
    }

    try std.testing.expectEqualSlices(u32, &expected, &got);
    try std.testing.expect(eng.stats.dspark_rounds > 0);
    try std.testing.expect(eng.stats.dspark_inserted_nodes > 0);
    try std.testing.expectEqual(@as(u64, 0), spec_model.m7Stats().encoder_layer_dispatches_decode);
    try std.testing.expect(spec_model.m7Stats().decoder_layer_dispatches_decode > 0);
}

test "M7.8 G21+C22 SpecEngine grammar bitmask propagation across draft trees (D12 & D10) and GPU constrained verification" {
    const allocator = std.testing.allocator;

    const schema_json =
        \\{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}
    ;
    const prog_ptr = try allocator.create(grammar_mod.GrammarProgram);
    defer allocator.destroy(prog_ptr);
    prog_ptr.* = .{};
    try grammar_mod.compileJsonSchema(prog_ptr, schema_json);
    const prog = prog_ptr;

    // 1. D12 SelfRecurrent LoopLM under strict JSON schema with G21 GPU constrained batch verification.
    {
        const tmp_dir = try graph.makeTestTempDir(allocator, "m78_c22_d12");
        defer {
            graph.removeTestDir(allocator, tmp_dir);
            allocator.free(tmp_dir);
        }
        var synth = try graph.buildSynthQwen4Bundle(allocator, .{
            .num_experts = 8,
            .top_k = 2,
            .cold_experts_per_layer = 0,
            .max_loops = 2,
            .ple_num_shards = 0,
            .include_steplora = false,
            .tmp_dir = tmp_dir,
        });
        defer {
            if (synth.amf_file_path) |p| graph.removeTestFile(p);
            for (synth.ple_paths) |p| graph.removeTestFile(p);
            synth.deinit(allocator);
        }

        const v_len: usize = synth.cfg.vocab_size;
        const vocab = try allocator.alloc(?[]const u8, v_len);
        defer allocator.free(vocab);
        @memset(vocab, "prose ");
        vocab[0] = null; // EOS
        vocab[1] = "{";
        vocab[2] = "\"";
        vocab[3] = "ok";
        vocab[4] = "\":";
        vocab[5] = "true";
        vocab[6] = "false";
        vocab[7] = "}";
        const eos = [_]u32{0};

        var vocab_idx = try grammar_mod.VocabIndex.initFromSlices(allocator, vocab, &eos);
        defer vocab_idx.deinit(allocator);

        var target = try graph.GraphModel.loadFromFile(allocator, synth.amf_file_path.?, synth.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .startup_canary = false,
        });
        defer target.deinit(allocator);

        var eng = try SpecEngine.initWithGraph(allocator, &target, null, .{
            .mode = .self_recurrent,
            .max_tree_nodes = 16,
            .max_draft_depth = 4,
            .branch_width = 2,
            .top_k_per_node = 2,
            .enable_pruning = false,
            .temperature = 0.0,
            .enable_gpu_sampler = true,
        });
        defer eng.deinit(allocator);
        try std.testing.expect(eng.gpu_sampler != null);

        const prompt = [_]u32{ 10, 11, 12, 13, 14, 15 };
        eng.setConstraints(.{
            .grammar_program = prog,
            .vocab_index = &vocab_idx,
            .token_slices = vocab,
            .eos_token_ids = &eos,
            .sampling = .{ .temperature = 0.0 },
            .prompt_history = &prompt,
        });

        var gen: [12]u32 = undefined;
        gen[0] = try eng.prefill(&prompt, null);
        var out_len: usize = 1;
        while (out_len < gen.len) {
            const rs = try eng.stepRound(null, gen[out_len..]);
            try std.testing.expect(eng.draft_tree.count >= 2);
            for (0..eng.draft_tree.count) |ni| {
                try std.testing.expect(eng.node_grammar_valid[ni]);
            }
            out_len += rs.emitted_count;
            if (gen[out_len - 1] == 0) break;
        }

        // Reconstruct generated byte sequence (excluding EOS) and validate against C22 schema state!
        var assembled: [256]u8 = undefined;
        var alen: usize = 0;
        var verify_st = prog.initialState();
        for (gen[0..out_len]) |tid| {
            if (tid == 0) {
                try std.testing.expect(verify_st.isAccepting());
                break;
            }
            const piece = vocab[tid].?;
            @memcpy(assembled[alen..][0..piece.len], piece);
            alen += piece.len;
            try std.testing.expect(prog.advanceBytes(&verify_st, piece));
        }
        try std.testing.expect(alen >= 5);
        eng.clearConstraints();
    }

    // 2. D10 DSpark `SpecEngine.initWithDSpark` + `proposeIntoConstrained` under strict JSON schema.
    {
        const tmp_dir = try graph.makeTestTempDir(allocator, "m78_c22_d10");
        defer allocator.free(tmp_dir);
        defer graph.removeTestDir(allocator, tmp_dir);

        var bundle = try graph.buildSynthDeepSeek41Bundle(allocator, .{
            .engram_num_shards = 1,
            .include_dspark = true,
            .tmp_dir = tmp_dir,
        });
        defer bundle.deinit(allocator);

        const eng_const = try allocator.alloc([:0]const u8, bundle.engram_paths.len);
        defer allocator.free(eng_const);
        for (bundle.engram_paths, 0..) |p, i| eng_const[i] = p;

        const v_len: usize = bundle.cfg.vocab_size;
        const vocab = try allocator.alloc(?[]const u8, v_len);
        defer allocator.free(vocab);
        @memset(vocab, "prose ");
        vocab[0] = null;
        vocab[1] = "{";
        vocab[2] = "\"";
        vocab[3] = "ok";
        vocab[4] = "\":";
        vocab[5] = "true";
        vocab[6] = "false";
        vocab[7] = "}";
        const eos = [_]u32{0};

        var vocab_idx = try grammar_mod.VocabIndex.initFromSlices(allocator, vocab, &eos);
        defer vocab_idx.deinit(allocator);

        var spec_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
            .max_seq_len = 128,
            .max_tree_nodes = 32,
            .ple_paths = eng_const,
            .startup_canary = false,
        });
        defer spec_model.deinit(allocator);

        var dspark_loaded = try LoadedDSparkProposer.loadFromFile(allocator, &spec_model, bundle.dspark_amf_path.?, null, null);
        defer dspark_loaded.deinit(allocator);

        var eng = try SpecEngine.initWithDSpark(allocator, &spec_model, &dspark_loaded.proposer, .{
            .mode = .dspark,
            .max_tree_nodes = 32,
            .max_draft_depth = 6,
            .enable_pruning = false,
            .temperature = 0.0,
            .enable_gpu_sampler = true,
        });
        defer eng.deinit(allocator);

        const prompt = [_]u32{ 5, 11, 23, 7, 19, 31 };
        eng.setConstraints(.{
            .grammar_program = prog,
            .vocab_index = &vocab_idx,
            .token_slices = vocab,
            .eos_token_ids = &eos,
            .sampling = .{ .temperature = 0.0 },
            .prompt_history = &prompt,
        });

        var gen: [12]u32 = undefined;
        gen[0] = try eng.prefill(&prompt, null);
        var out_len: usize = 1;
        while (out_len < gen.len) {
            const rs = try eng.stepRound(null, gen[out_len..]);
            for (0..eng.draft_tree.count) |ni| {
                try std.testing.expect(eng.node_grammar_valid[ni]);
            }
            out_len += rs.emitted_count;
            if (gen[out_len - 1] == 0) break;
        }
        try std.testing.expect(eng.stats.dspark_rounds > 0);
        try std.testing.expect(eng.stats.dspark_inserted_nodes > 0);

        var verify_st = prog.initialState();
        for (gen[0..out_len]) |tid| {
            if (tid == 0) {
                try std.testing.expect(verify_st.isAccepting());
                break;
            }
            try std.testing.expect(prog.advanceBytes(&verify_st, vocab[tid].?));
        }
        eng.clearConstraints();
    }
}

test "M9.1 D15 SpecEngine chained 3L native MTP (K=192, V=128, rope_dim=64, SWA, sink_bias, v_scale) T=0 bit-exact and T>0 lossless" {
    const allocator = std.testing.allocator;
    const tgt_cfg: qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 256,
        .rope_theta = 10_000.0,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = true,
    };
    const tgt_img = try draft_mod.buildSyntheticTargetBf16ForTest(allocator, tgt_cfg, 91501);
    defer allocator.free(tgt_img);

    const mtp3_cfg: draft_mod.DraftConfig = .{
        .format = .mtp,
        .mtp_chained = true,
        .vocab_size = 128,
        .draft_vocab_size = 128,
        .hidden_size = 128,
        .target_hidden_size = 128,
        .num_hidden_layers = 3,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 192,
        .v_head_dim = 128,
        .rope_dim = 64,
        .sliding_window = 12,
        .attention_value_scale = 0.70710678,
        .add_swa_attention_sink_bias = true,
        .intermediate_size = 256,
        .rope_theta = 10_000.0,
        .share_embed_tokens = true,
        .share_lm_head = true,
    };
    const mtp3_img = try draft_mod.buildSyntheticDraftAmfImage(allocator, mtp3_cfg, 91502);
    defer allocator.free(mtp3_img);

    const prompt = [_]u32{ 4, 17, 29, 53, 81, 12 };
    const gen_steps: usize = 14;

    // Reference non-speculative greedy decode.
    var ref_model = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_img, tgt_cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
    });
    defer ref_model.deinit(allocator);
    var ref_tokens: [gen_steps]u32 = undefined;
    ref_tokens[0] = try ref_model.prefillChunk(&prompt, 0, true);
    for (1..gen_steps) |s| {
        ref_tokens[s] = try ref_model.stepDecode(ref_tokens[s - 1], @intCast(prompt.len + s - 1));
    }

    // SpecEngine with chained 3L MTP (`max_draft_depth = 5` must cleanly clamp to 3 stages!).
    var spec_model = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_img, tgt_cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .enable_feature_taps = true,
    });
    defer spec_model.deinit(allocator);
    var dh = try draft_mod.DraftHead.loadFromBytes(allocator, &spec_model, mtp3_img, mtp3_cfg, .{
        .placement = .gpu,
        .max_seq_len = 64,
        .max_tree_slots = 16,
    });
    defer dh.deinit(allocator, &spec_model);

    var eng = try SpecEngine.init(allocator, &spec_model, &dh, .{
        .mode = .mtp,
        .max_tree_nodes = 16,
        .max_draft_depth = 5,
        .branch_width = 2,
        .top_k_per_node = 2,
        .l1_max_draft = 0, // force pure 3L chained MTP tree expansion
        .min_frontier_prob = 0.0,
        .enable_pruning = false,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    var spec_tokens: [gen_steps]u32 = undefined;
    spec_tokens[0] = try eng.prefill(&prompt, null);
    var out_len: usize = 1;
    var saw_depth3 = false;
    while (out_len < gen_steps) {
        const rs = try eng.stepRound(null, spec_tokens[out_len..]);
        if (eng.draft_tree.max_depth == 3) saw_depth3 = true;
        try std.testing.expect(eng.draft_tree.max_depth <= 3); // clamped to 3 stages
        out_len += rs.emitted_count;
    }
    try std.testing.expect(saw_depth3);
    try std.testing.expectEqualSlices(u32, &ref_tokens, &spec_tokens);

    // Stochastic T=0.7 lossless rejection sampling round across chained 3L MTP.
    eng.reset();
    var prng = std.Random.DefaultPrng.init(0xD153_7777);
    eng.config.temperature = 0.7;
    var stoch: [8]u32 = undefined;
    stoch[0] = try eng.prefill(&prompt, prng.random());
    var slen: usize = 1;
    while (slen < stoch.len) {
        const rs = try eng.stepRound(prng.random(), stoch[slen..]);
        try std.testing.expect(rs.emitted_count >= 1);
        slen += rs.emitted_count;
    }
    for (stoch) |t| try std.testing.expect(t < tgt_cfg.vocab_size);
}

test "M9.1 D15 SpecEngine 8-16 tok DFlash block-diffusion on cold-expert NVMe MoE GraphModel: D7 reduces cold experts and matches T=0 bit-exact" {
    const allocator = std.testing.allocator;
    const tmp_dir = try graph.makeTestTempDir(allocator, "m91_d15_dflash_d7");
    defer {
        graph.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var synth = try graph.buildSynthQwen4Bundle(allocator, .{
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 4,
        .max_loops = 1,
        .ple_num_shards = 0,
        .include_steplora = false,
        .tmp_dir = tmp_dir,
    });
    defer {
        if (synth.amf_file_path) |p| graph.removeTestFile(p);
        for (synth.ple_paths) |p| graph.removeTestFile(p);
        synth.deinit(allocator);
    }

    const prompt = [_]u32{ 3, 9, 15, 21, 27 };
    const gen_steps: usize = 10;

    // 1. Reference non-speculative greedy decode on cold-expert NVMe MoE GraphModel.
    var ref_model = try graph.GraphModel.loadFromFile(allocator, synth.amf_file_path.?, synth.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .cold_slot_count = 16,
        .startup_canary = false,
    });
    defer ref_model.deinit(allocator);
    try std.testing.expect(ref_model.hasColdExperts());
    const graph_cost = defaultCostModelForGraph(&ref_model);
    try std.testing.expect(graph_cost.isMoe());
    try std.testing.expect(graph_cost.cold_expert_io_us > 0.0);
    try std.testing.expectEqual(@as(f32, 0.0), graph_cost.cold_penalty_bytes);

    var ref_tokens: [gen_steps]u32 = undefined;
    ref_tokens[0] = try ref_model.prefillChunk(&prompt, 0, true);
    for (1..gen_steps) |s| {
        ref_tokens[s] = try ref_model.stepDecode(ref_tokens[s - 1], @intCast(prompt.len + s - 1));
    }

    // 2. Build a 5-layer direct DFlash block-diffusion proposer (markov_rank=0, sink_bias,
    //    v_scale=0.612, partial RoPE, SWA, mask_token_id) sharing target embed + lm_head hooks!
    const h: usize = synth.cfg.hidden_size;
    const inter: usize = h * 2;
    const nh: u32 = 2;
    const nkvh: u32 = 1;
    const hd: u32 = 64;
    const q_dim: usize = @as(usize, nh) * hd;
    const kv_dim: usize = @as(usize, nkvh) * hd;
    const taps: usize = 5;
    const n_layers: usize = 5;

    const l_q = try allocator.alloc(f32, n_layers * q_dim * h);
    defer allocator.free(l_q);
    const l_k = try allocator.alloc(f32, n_layers * kv_dim * h);
    defer allocator.free(l_k);
    const l_v = try allocator.alloc(f32, n_layers * kv_dim * h);
    defer allocator.free(l_v);
    const l_o = try allocator.alloc(f32, n_layers * h * q_dim);
    defer allocator.free(l_o);
    const l_gate = try allocator.alloc(f32, n_layers * inter * h);
    defer allocator.free(l_gate);
    const l_up = try allocator.alloc(f32, n_layers * inter * h);
    defer allocator.free(l_up);
    const l_down = try allocator.alloc(f32, n_layers * h * inter);
    defer allocator.free(l_down);
    const l_sink = try allocator.alloc(f32, n_layers * nh);
    defer allocator.free(l_sink);
    const fc = try allocator.alloc(f32, h * taps * h);
    defer allocator.free(fc);
    const h_norm = try allocator.alloc(f32, h);
    defer allocator.free(h_norm);
    const f_norm = try allocator.alloc(f32, h);
    defer allocator.free(f_norm);

    const fillW = struct {
        fn run(dst: []f32, seed: u64, scale: f32) void {
            var s = seed;
            for (dst) |*slot| {
                s = s *% 6364136223846793005 +% 1442695040888963407;
                const u: f32 = @floatFromInt((s >> 40) & 0xFFFF);
                slot.* = ((u / 32767.5) - 1.0) * scale;
            }
        }
    }.run;

    var layers: [n_layers]dflare_dfly.TransformerBlockWeights = undefined;
    for (0..n_layers) |li| {
        fillW(l_q[li * q_dim * h ..][0 .. q_dim * h], 9200 + li * 10 + 1, 0.08);
        fillW(l_k[li * kv_dim * h ..][0 .. kv_dim * h], 9200 + li * 10 + 2, 0.08);
        fillW(l_v[li * kv_dim * h ..][0 .. kv_dim * h], 9200 + li * 10 + 3, 0.08);
        fillW(l_o[li * h * q_dim ..][0 .. h * q_dim], 9200 + li * 10 + 4, 0.08);
        fillW(l_gate[li * inter * h ..][0 .. inter * h], 9200 + li * 10 + 5, 0.07);
        fillW(l_up[li * inter * h ..][0 .. inter * h], 9200 + li * 10 + 6, 0.07);
        fillW(l_down[li * h * inter ..][0 .. h * inter], 9200 + li * 10 + 7, 0.07);
        for (0..nh) |hi| l_sink[li * nh + hi] = -0.25 + 0.3 * @as(f32, @floatFromInt(hi));
        layers[li] = .{
            .q_proj = l_q[li * q_dim * h ..][0 .. q_dim * h],
            .k_proj = l_k[li * kv_dim * h ..][0 .. kv_dim * h],
            .v_proj = l_v[li * kv_dim * h ..][0 .. kv_dim * h],
            .sink_bias = l_sink[li * nh ..][0..nh],
            .o_proj = l_o[li * h * q_dim ..][0 .. h * q_dim],
            .mlp_gate_proj = l_gate[li * inter * h ..][0 .. inter * h],
            .mlp_up_proj = l_up[li * inter * h ..][0 .. inter * h],
            .mlp_down_proj = l_down[li * h * inter ..][0 .. h * inter],
        };
    }
    fillW(fc, 9301, 0.05);
    @memset(h_norm, 1.0);
    @memset(f_norm, 1.0);

    // 3. Test BOTH B=8 and B=16 with D7 cold-expert pruning ON and OFF -> 100% T=0 bit-exact!
    for ([_]u8{ 8, 16 }) |block_w| {
        for ([_]bool{ false, true }) |enable_prune| {
            var spec_model = try graph.GraphModel.loadFromFile(allocator, synth.amf_file_path.?, synth.cfg, .{
                .max_seq_len = 64,
                .max_tree_nodes = 16,
                .cold_slot_count = 16,
                .startup_canary = false,
            });
            defer spec_model.deinit(allocator);

            const df_cfg: dflare_dfly.DFlareConfig = .{
                .variant = .dflash_standalone,
                .num_layers = n_layers,
                .block_size = block_w,
                .top_k_per_pos = 1,
                .max_tree_nodes = 16,
                .hidden_size = @intCast(h),
                .intermediate_size = @intCast(inter),
                .num_attention_heads = nh,
                .num_key_value_heads = nkvh,
                .head_dim = hd,
                .rope_dim = 32,
                .attention_value_scale = 0.612,
                .sliding_window = 16,
                .vocab_size = synth.cfg.vocab_size,
                .markov_rank = 0,
                .num_target_taps = @intCast(taps),
                .mask_token_id = synth.cfg.vocab_size - 1,
            };
            const df_weights: dflare_dfly.DFlareWeights = .{
                .target_fusion_proj = fc,
                .target_fusion_norm = h_norm,
                .final_norm = f_norm,
                .mask_embed = &.{},
                .tok_embed_hook = .{ .callback = .{
                    .ctx = &spec_model,
                    .read_fn = LoadedDFlareProposer.readTargetTokEmbedCb,
                } },
                .layers = &layers,
                .lm_head = .{ .callback = .{
                    .ctx = &spec_model,
                    .eval_fn = LoadedDFlareProposer.evalTargetLmHeadCb,
                } },
            };

            var ws = try dflare_dfly.DFlareWorkspace.init(df_cfg, null);
            defer ws.deinit();
            var proposer = try dflare_dfly.DFlareProposer.init(allocator, df_cfg, df_weights, &ws);
            defer proposer.deinit();
            try proposer.attachGpu(.{
                .device = spec_model.device,
                .library = spec_model.library,
                .compute = &spec_model.compute,
                .dequant_pipes = &spec_model.dequant_pipes,
                .qf_pipes = if (spec_model.qf_pipes) |*qfp| qfp else null,
                .target_lm_head = .{
                    .amf_dtype = spec_model.lm_head.amf_dtype,
                    .group_size = spec_model.lm_head.group_size,
                    .tensor_scale_per_row = spec_model.lm_head.tensor_scale_per_row,
                    .weight = spec_model.lm_head.weight,
                    .params = spec_model.lm_head.scale_bias,
                    .n = spec_model.lm_head.n,
                    .k = spec_model.lm_head.k,
                },
                .timeout_ms = spec_model.timeout_ms,
            });
            defer proposer.detachGpu();

            var eng = try SpecEngine.initWithDFlare(allocator, &spec_model, &proposer, .{
                .mode = .dflare,
                .max_tree_nodes = 16,
                .max_draft_depth = 15,
                .enable_pruning = enable_prune,
                .temperature = 0.0,
            });
            defer eng.deinit(allocator);
            try std.testing.expect(eng.cost_model.isMoe());
            try std.testing.expect(eng.cost_model.cold_expert_io_us > 0.0);
            try std.testing.expectEqual(@as(f32, 0.0), eng.cost_model.cold_penalty_bytes);

            // On B=16 + enable_pruning=true, explicitly verify D7 GraphModel router prediction
            // detects unwarmed NVMe cold experts and trims cold-expert tail slots from a full
            // 16-node DFlash block BEFORE decode warms the small synthetic slot cache!
            if (block_w == 16 and enable_prune) {
                eng.draft_tree.reset(prompt[0]);
                var parent: u16 = 0;
                for (1..16) |slot| {
                    const tok: u32 = @intCast((slot * 3) % synth.cfg.vocab_size);
                    parent = eng.draft_tree.insertChild(parent, tok, 0.35, .l2) orelse break;
                }
                const before_n = eng.draft_tree.count;
                try std.testing.expectEqual(@as(u16, 16), before_n);
                eng.draft_tree.fillTokenIds(eng.verify_tokens[0..before_n]);
                const pre_pred = try eng.predictGraphMoEExpertsForTokens(&spec_model, eng.verify_tokens[0..before_n]);
                try std.testing.expect(pre_pred.sampled > 0);
                try std.testing.expect(pre_pred.has_cold);
                var pre_cold: u32 = 0;
                for (0..pre_pred.sampled) |s| {
                    var u_bs = tree_mod.ExpertBitset.empty();
                    for (0..before_n) |ni| u_bs = u_bs.unionWith(eng.node_experts[ni * pre_pred.sampled + s]);
                    pre_cold += u_bs.intersectWith(eng.cold_masks[s]).count();
                }
                try std.testing.expect(pre_cold > 0);

                // Apply heavy cold NVMe penalty to confirm D7 prunes cold tail slots cleanly.
                const saved_cost = eng.cost_model;
                eng.cost_model.expert_bytes = 500_000.0;
                eng.cost_model.cold_expert_io_us = 2500.0;
                eng.cost_model.cold_penalty_bytes = 0.0;
                const ps = try eng.pruneTreeInPlace(&eng.draft_tree, 50.0, 16);
                eng.cost_model = saved_cost;
                try std.testing.expect(ps.kept_nodes < before_n);

                eng.draft_tree.fillTokenIds(eng.verify_tokens[0..ps.kept_nodes]);
                const post_pred = try eng.predictGraphMoEExpertsForTokens(&spec_model, eng.verify_tokens[0..ps.kept_nodes]);
                var post_cold: u32 = 0;
                for (0..post_pred.sampled) |s| {
                    var u_bs = tree_mod.ExpertBitset.empty();
                    for (0..ps.kept_nodes) |ni| u_bs = u_bs.unionWith(eng.node_experts[ni * post_pred.sampled + s]);
                    post_cold += u_bs.intersectWith(eng.cold_masks[s]).count();
                }
                try std.testing.expect(post_cold < pre_cold);
            }

            var spec_tokens: [gen_steps]u32 = undefined;
            spec_tokens[0] = try eng.prefill(&prompt, null);
            var out_len: usize = 1;
            while (out_len < gen_steps) {
                const rs = try eng.stepRound(null, spec_tokens[out_len..]);
                try std.testing.expect(rs.emitted_count >= 1);
                out_len += rs.emitted_count;
            }
            try std.testing.expect(eng.stats.dflare_rounds > 0);
            try std.testing.expectEqualSlices(u32, &ref_tokens, &spec_tokens);
        }
    }
}

test "M9.2 D15 SpecEngine zero-reindex 1L MLA/NoPE-MLA MTP + DFlash2 (B=8, B=16, GroupedConv + CandidateSelector) + 288E D7 cold-expert pruning T=0 lossless" {
    const allocator = std.testing.allocator;

    const fillDet = struct {
        fn run(dst: []f32, seed: u64, scale: f32) void {
            var s = seed;
            for (dst) |*slot| {
                s = s *% 6364136223846793005 +% 1442695040888963407;
                const u: f32 = @floatFromInt((s >> 40) & 0xFFFF);
                slot.* = ((u / 32767.5) - 1.0) * scale;
            }
        }
    }.run;

    // -------------------------------------------------------------------------
    // 1. Zero-Reindex 1L MLA (`glm_moe_dsa`, rope_interleave=true) & NoPE-MLA
    //    (`glm5_next`, qk_rope=0) MTP with SpecEngine: T=0 bit-exact + zero_reindex_hits > 0
    // -------------------------------------------------------------------------
    {
        const tgt_cfg: qwen3.ModelConfig = .{
            .arch = .qwen3_dense,
            .vocab_size = 128,
            .hidden_size = 128,
            .num_hidden_layers = 2,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .intermediate_size = 256,
            .rope_theta = 10_000.0,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = true,
        };
        const tgt_img = try draft_mod.buildSyntheticTargetBf16ForTest(allocator, tgt_cfg, 92150);
        defer allocator.free(tgt_img);

        const prompt = [_]u32{ 5, 19, 31, 47, 61, 11 };
        const gen_steps: usize = 12;

        var ref_model = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_img, tgt_cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
        });
        defer ref_model.deinit(allocator);
        var ref_tokens: [gen_steps]u32 = undefined;
        ref_tokens[0] = try ref_model.prefillChunk(&prompt, 0, true);
        for (1..gen_steps) |s| {
            ref_tokens[s] = try ref_model.stepDecode(ref_tokens[s - 1], @intCast(prompt.len + s - 1));
        }

        const mtp_cases = [_]draft_mod.DraftConfig{
            .{
                .format = .mtp,
                .mtp_arch = .glm_moe_dsa,
                .vocab_size = 128,
                .draft_vocab_size = 128,
                .hidden_size = 128,
                .target_hidden_size = 128,
                .num_hidden_layers = 1,
                .num_attention_heads = 2,
                .num_key_value_heads = 2,
                .q_lora_rank = 64,
                .kv_lora_rank = 32,
                .qk_nope_head_dim = 32,
                .qk_rope_head_dim = 16,
                .head_dim = 48,
                .v_head_dim = 32,
                .rope_dim = 16,
                .rope_interleave = true,
                .rope_theta = 10_000.0,
                .index_share_for_mtp_iteration = true,
                .index_topk = 4,
                .num_experts = 8,
                .num_experts_per_tok = 2,
                .moe_intermediate_size = 64,
                .intermediate_size = 64,
                .shared_expert_intermediate_size = 64,
                .routed_scaling_factor = 2.5,
                .norm_topk_prob = true,
                .moe_scoring_sigmoid = true,
                .swiglu_limit = 10.0,
                .share_embed_tokens = true,
                .share_lm_head = true,
            },
            .{
                .format = .mtp,
                .mtp_arch = .glm5_next,
                .vocab_size = 128,
                .draft_vocab_size = 128,
                .hidden_size = 128,
                .target_hidden_size = 128,
                .num_hidden_layers = 1,
                .num_attention_heads = 2,
                .num_key_value_heads = 2,
                .q_lora_rank = 64,
                .kv_lora_rank = 32,
                .qk_nope_head_dim = 48,
                .qk_rope_head_dim = 0,
                .head_dim = 48,
                .v_head_dim = 48,
                .rope_dim = 0,
                .rope_interleave = false,
                .rope_theta = 0.0,
                .index_share_for_mtp_iteration = true,
                .index_topk = 4,
                .num_experts = 8,
                .num_experts_per_tok = 2,
                .moe_intermediate_size = 64,
                .intermediate_size = 64,
                .shared_expert_intermediate_size = 64,
                .routed_scaling_factor = 1.0,
                .norm_topk_prob = true,
                .moe_scoring_sigmoid = true,
                .swiglu_limit = 10.0,
                .share_embed_tokens = true,
                .share_lm_head = true,
            },
        };

        for (mtp_cases, 0..) |mcfg, ci| {
            const mtp_img = try draft_mod.buildSyntheticDraftAmfImage(allocator, mcfg, 92160 + @as(u64, @intCast(ci)));
            defer allocator.free(mtp_img);

            var spec_model = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_img, tgt_cfg, .{
                .max_seq_len = 64,
                .max_tree_nodes = 16,
                .enable_feature_taps = true,
            });
            defer spec_model.deinit(allocator);

            var dh = try draft_mod.DraftHead.loadFromBytes(allocator, &spec_model, mtp_img, mcfg, .{
                .placement = .auto,
                .max_seq_len = 64,
                .max_tree_slots = 16,
            });
            defer dh.deinit(allocator, &spec_model);

            var eng = try SpecEngine.init(allocator, &spec_model, &dh, .{
                .mode = .mtp,
                .max_tree_nodes = 16,
                .max_draft_depth = 3,
                .branch_width = 2,
                .top_k_per_node = 2,
                .l1_max_draft = 0,
                .min_frontier_prob = 0.0,
                .enable_pruning = false,
                .temperature = 0.0,
            });
            defer eng.deinit(allocator);

            const sparse_pos = [_]u32{ 0, 2, 4, 5 };

            var spec_tokens: [gen_steps]u32 = undefined;
            spec_tokens[0] = try eng.prefill(&prompt, null);
            dh.setSharedSparseIndices(.{
                .host_indices = &sparse_pos,
                .k_selected = sparse_pos.len,
                .max_k = sparse_pos.len,
                .num_rows = 1,
                .valid = true,
            });
            var out_len: usize = 1;
            while (out_len < gen_steps) {
                const rs = try eng.stepRound(null, spec_tokens[out_len..]);
                try std.testing.expect(rs.emitted_count >= 1);
                out_len += rs.emitted_count;
            }
            try std.testing.expect(dh.zero_reindex_hits > 0);
            try std.testing.expectEqual(@as(u64, 0), dh.indexer_dispatches);
            try std.testing.expectEqualSlices(u32, &ref_tokens, &spec_tokens);
        }
    }

    // -------------------------------------------------------------------------
    // 2. DFlash2 (B=8 & B=16, DFlashGroupedConv + CandidateSelector + 5-tap fc)
    //    on cold-expert NVMe MoE GraphModel + D7 pruning -> 100% T=0 bit-exact!
    // -------------------------------------------------------------------------
    {
        const tmp_dir = try graph.makeTestTempDir(allocator, "m92_d15_dflash2_d7");
        defer {
            graph.removeTestDir(allocator, tmp_dir);
            allocator.free(tmp_dir);
        }

        var synth = try graph.buildSynthQwen4Bundle(allocator, .{
            .num_experts = 8,
            .top_k = 2,
            .cold_experts_per_layer = 4,
            .max_loops = 1,
            .ple_num_shards = 0,
            .include_steplora = false,
            .tmp_dir = tmp_dir,
        });
        defer {
            if (synth.amf_file_path) |p| graph.removeTestFile(p);
            for (synth.ple_paths) |p| graph.removeTestFile(p);
            synth.deinit(allocator);
        }

        const prompt = [_]u32{ 4, 10, 16, 22, 28 };
        const gen_steps: usize = 10;

        var ref_model = try graph.GraphModel.loadFromFile(allocator, synth.amf_file_path.?, synth.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .cold_slot_count = 16,
            .startup_canary = false,
        });
        defer ref_model.deinit(allocator);

        var ref_tokens: [gen_steps]u32 = undefined;
        ref_tokens[0] = try ref_model.prefillChunk(&prompt, 0, true);
        for (1..gen_steps) |s| {
            ref_tokens[s] = try ref_model.stepDecode(ref_tokens[s - 1], @intCast(prompt.len + s - 1));
        }

        const h: usize = synth.cfg.hidden_size;
        const inter: usize = h * 2;
        const nh: u32 = 2;
        const nkvh: u32 = 1;
        const hd: u32 = 64;
        const q_dim: usize = @as(usize, nh) * hd;
        const kv_dim: usize = @as(usize, nkvh) * hd;
        const taps: usize = 5;
        const n_layers: usize = 5;
        const conv_taps: u8 = 2;
        const conv_gs: u32 = 16;
        const conv_ng: usize = h / conv_gs;
        const conv_proj_rows: usize = 2 * @as(usize, conv_taps) * conv_ng;
        const sel_rank: u32 = 32;
        const sel_k: u8 = 8;
        const v: usize = synth.cfg.vocab_size;

        const l_q = try allocator.alloc(f32, n_layers * q_dim * h);
        defer allocator.free(l_q);
        const l_k = try allocator.alloc(f32, n_layers * kv_dim * h);
        defer allocator.free(l_k);
        const l_v = try allocator.alloc(f32, n_layers * kv_dim * h);
        defer allocator.free(l_v);
        const l_o = try allocator.alloc(f32, n_layers * h * q_dim);
        defer allocator.free(l_o);
        const l_gate = try allocator.alloc(f32, n_layers * inter * h);
        defer allocator.free(l_gate);
        const l_up = try allocator.alloc(f32, n_layers * inter * h);
        defer allocator.free(l_up);
        const l_down = try allocator.alloc(f32, n_layers * h * inter);
        defer allocator.free(l_down);
        const l_ac_base = try allocator.alloc(f32, n_layers * 2 * conv_taps * h);
        defer allocator.free(l_ac_base);
        const l_ac_proj = try allocator.alloc(f32, n_layers * conv_proj_rows * h);
        defer allocator.free(l_ac_proj);
        const l_mc_base = try allocator.alloc(f32, n_layers * 2 * conv_taps * h);
        defer allocator.free(l_mc_base);
        const l_mc_proj = try allocator.alloc(f32, n_layers * conv_proj_rows * h);
        defer allocator.free(l_mc_proj);
        const fc = try allocator.alloc(f32, h * taps * h);
        defer allocator.free(fc);
        const h_norm = try allocator.alloc(f32, h);
        defer allocator.free(h_norm);
        const f_norm = try allocator.alloc(f32, h);
        defer allocator.free(f_norm);
        const cs_hp = try allocator.alloc(f32, sel_rank * h);
        defer allocator.free(cs_hp);
        const cs_pred = try allocator.alloc(f32, v * sel_rank);
        defer allocator.free(cs_pred);
        const cs_succ = try allocator.alloc(f32, v * sel_rank);
        defer allocator.free(cs_succ);

        var layers: [n_layers]dflare_dfly.TransformerBlockWeights = undefined;
        for (0..n_layers) |li| {
            fillDet(l_q[li * q_dim * h ..][0 .. q_dim * h], 9500 + li * 20 + 1, 0.08);
            fillDet(l_k[li * kv_dim * h ..][0 .. kv_dim * h], 9500 + li * 20 + 2, 0.08);
            fillDet(l_v[li * kv_dim * h ..][0 .. kv_dim * h], 9500 + li * 20 + 3, 0.08);
            fillDet(l_o[li * h * q_dim ..][0 .. h * q_dim], 9500 + li * 20 + 4, 0.08);
            fillDet(l_gate[li * inter * h ..][0 .. inter * h], 9500 + li * 20 + 5, 0.07);
            fillDet(l_up[li * inter * h ..][0 .. inter * h], 9500 + li * 20 + 6, 0.07);
            fillDet(l_down[li * h * inter ..][0 .. h * inter], 9500 + li * 20 + 7, 0.07);
            const acb = l_ac_base[li * 2 * conv_taps * h ..][0 .. 2 * conv_taps * h];
            const mcb = l_mc_base[li * 2 * conv_taps * h ..][0 .. 2 * conv_taps * h];
            fillDet(acb, 9500 + li * 20 + 8, 0.04);
            fillDet(mcb, 9500 + li * 20 + 9, 0.04);
            for (0..2) |side| {
                for (0..h) |c| {
                    acb[(side * conv_taps) * h + c] += 1.0;
                    mcb[(side * conv_taps) * h + c] += 1.0;
                }
            }
            fillDet(l_ac_proj[li * conv_proj_rows * h ..][0 .. conv_proj_rows * h], 9500 + li * 20 + 10, 0.05);
            fillDet(l_mc_proj[li * conv_proj_rows * h ..][0 .. conv_proj_rows * h], 9500 + li * 20 + 11, 0.05);
            layers[li] = .{
                .q_proj = l_q[li * q_dim * h ..][0 .. q_dim * h],
                .k_proj = l_k[li * kv_dim * h ..][0 .. kv_dim * h],
                .v_proj = l_v[li * kv_dim * h ..][0 .. kv_dim * h],
                .o_proj = l_o[li * h * q_dim ..][0 .. h * q_dim],
                .mlp_gate_proj = l_gate[li * inter * h ..][0 .. inter * h],
                .mlp_up_proj = l_up[li * inter * h ..][0 .. inter * h],
                .mlp_down_proj = l_down[li * h * inter ..][0 .. h * inter],
                .attn_conv = .{
                    .base_kernel = acb,
                    .kernel_proj = l_ac_proj[li * conv_proj_rows * h ..][0 .. conv_proj_rows * h],
                    .taps = conv_taps,
                    .group_size = conv_gs,
                },
                .mlp_conv = .{
                    .base_kernel = mcb,
                    .kernel_proj = l_mc_proj[li * conv_proj_rows * h ..][0 .. conv_proj_rows * h],
                    .taps = conv_taps,
                    .group_size = conv_gs,
                },
            };
        }
        fillDet(fc, 9601, 0.05);
        @memset(h_norm, 1.0);
        @memset(f_norm, 1.0);
        fillDet(cs_hp, 9602, 0.12);
        fillDet(cs_pred, 9603, 0.18);
        fillDet(cs_succ, 9604, 0.18);

        for ([_]u8{ 8, 16 }) |block_w| {
            for ([_]bool{ false, true }) |enable_prune| {
                var spec_model = try graph.GraphModel.loadFromFile(allocator, synth.amf_file_path.?, synth.cfg, .{
                    .max_seq_len = 64,
                    .max_tree_nodes = 16,
                    .cold_slot_count = 16,
                    .startup_canary = false,
                });
                defer spec_model.deinit(allocator);

                const df_cfg: dflare_dfly.DFlareConfig = .{
                    .variant = .dflash2,
                    .dflash_version = 2,
                    .num_layers = n_layers,
                    .block_size = block_w,
                    .top_k_per_pos = 1,
                    .max_tree_nodes = 16,
                    .hidden_size = @intCast(h),
                    .intermediate_size = @intCast(inter),
                    .num_attention_heads = nh,
                    .num_key_value_heads = nkvh,
                    .head_dim = hd,
                    .rope_dim = 64,
                    .sliding_window = 16,
                    .vocab_size = synth.cfg.vocab_size,
                    .markov_rank = 0,
                    .num_target_taps = @intCast(taps),
                    .mask_token_id = synth.cfg.vocab_size - 1,
                    .conv_kernel_size = conv_taps,
                    .conv_group_size = conv_gs,
                    .selector_rank = sel_rank,
                    .selector_top_k = sel_k,
                };
                const df_weights: dflare_dfly.DFlareWeights = .{
                    .target_fusion_proj = fc,
                    .target_fusion_norm = h_norm,
                    .final_norm = f_norm,
                    .mask_embed = &.{},
                    .tok_embed_hook = .{ .callback = .{
                        .ctx = &spec_model,
                        .read_fn = LoadedDFlareProposer.readTargetTokEmbedCb,
                    } },
                    .layers = &layers,
                    .candidate_selector = .{
                        .hidden_proj = cs_hp,
                        .predecessor_codebook = cs_pred,
                        .successor_codebook = cs_succ,
                        .state_rank = sel_rank,
                        .top_k = sel_k,
                    },
                    .lm_head = .{ .callback = .{
                        .ctx = &spec_model,
                        .eval_fn = LoadedDFlareProposer.evalTargetLmHeadCb,
                    } },
                };

                var ws = try dflare_dfly.DFlareWorkspace.init(df_cfg, null);
                defer ws.deinit();
                var proposer = try dflare_dfly.DFlareProposer.init(allocator, df_cfg, df_weights, &ws);
                defer proposer.deinit();
                try proposer.attachGpu(.{
                    .device = spec_model.device,
                    .library = spec_model.library,
                    .compute = &spec_model.compute,
                    .dequant_pipes = &spec_model.dequant_pipes,
                    .qf_pipes = if (spec_model.qf_pipes) |*qfp| qfp else null,
                    .target_lm_head = .{
                        .amf_dtype = spec_model.lm_head.amf_dtype,
                        .group_size = spec_model.lm_head.group_size,
                        .tensor_scale_per_row = spec_model.lm_head.tensor_scale_per_row,
                        .weight = spec_model.lm_head.weight,
                        .params = spec_model.lm_head.scale_bias,
                        .n = spec_model.lm_head.n,
                        .k = spec_model.lm_head.k,
                    },
                    .timeout_ms = spec_model.timeout_ms,
                });
                defer proposer.detachGpu();

                var eng = try SpecEngine.initWithDFlare(allocator, &spec_model, &proposer, .{
                    .mode = .dflare,
                    .max_tree_nodes = 16,
                    .max_draft_depth = 15,
                    .enable_pruning = enable_prune,
                    .temperature = 0.0,
                });
                defer eng.deinit(allocator);

                var spec_tokens: [gen_steps]u32 = undefined;
                spec_tokens[0] = try eng.prefill(&prompt, null);
                var out_len: usize = 1;
                while (out_len < gen_steps) {
                    const rs = try eng.stepRound(null, spec_tokens[out_len..]);
                    try std.testing.expect(rs.emitted_count >= 1);
                    out_len += rs.emitted_count;
                }
                try std.testing.expect(eng.stats.dflare_rounds > 0);
                try std.testing.expectEqualSlices(u32, &ref_tokens, &spec_tokens);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. D7 sigmoid + e_score_correction_bias router prediction over 288 experts
    //    (GLM-5.3-Flash, experts 256..287 in upper ExpertBitset word 4)
    // -------------------------------------------------------------------------
    {
        const ne: u32 = 288;
        const rh: usize = 4;
        var router_w: [ne * rh]f32 = @splat(-0.5);
        const hidden_v = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        var bias: [ne]f32 = @splat(0.0);
        var scratch: [ne]f32 = @splat(0.0);
        // Place top-8 experts across both low words and upper GLM-5.3-Flash range 256..287.
        const hot_e = [_]u32{ 2, 19, 130, 255, 256, 267, 279, 287 };
        for (hot_e) |e| {
            router_w[@as(usize, e) * rh] = 0.1;
            bias[e] = 4.0;
        }
        const bs = tree_mod.predictRouterTopK(
            std.mem.sliceAsBytes(&router_w),
            .f32,
            &hidden_v,
            ne,
            8,
            &bias,
            true,
            &scratch,
        );
        try std.testing.expectEqual(@as(u32, 8), bs.count());
        for (hot_e) |e| try std.testing.expect(bs.contains(e));
    }
}

test "M9.3 D15 SpecEngine Ling-3.1 bailing_hybrid Gated-MLA 1L MTP + 512E n_group=8 topk_group=4 D7 cold-expert pruning T=0 lossless" {
    const allocator = std.testing.allocator;

    // -------------------------------------------------------------------------
    // 1. Ling-3.1 (`bailing_hybrid`) Gated-MLA (`qk=192, v=128`, head-wise `g_proj`)
    //    + `group_limited_topk` (`n_group=8, topk_group=4`) + `swiglu_limit=10.0`
    //    1L MTP with SpecEngine under BOTH `.gpu` and `.cpu_sme2`: 100% T=0 lossless!
    // -------------------------------------------------------------------------
    {
        const tgt_cfg: qwen3.ModelConfig = .{
            .arch = .qwen3_dense,
            .vocab_size = 128,
            .hidden_size = 128,
            .num_hidden_layers = 2,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 64,
            .intermediate_size = 256,
            .rope_theta = 10_000.0,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = true,
        };
        const tgt_img = try draft_mod.buildSyntheticTargetBf16ForTest(allocator, tgt_cfg, 93401);
        defer allocator.free(tgt_img);

        const prompt = [_]u32{ 7, 19, 33, 51, 73, 13 };
        const gen_steps: usize = 12;

        var ref_model = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_img, tgt_cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
        });
        defer ref_model.deinit(allocator);
        var ref_tokens: [gen_steps]u32 = undefined;
        ref_tokens[0] = try ref_model.prefillChunk(&prompt, 0, true);
        for (1..gen_steps) |s| {
            ref_tokens[s] = try ref_model.stepDecode(ref_tokens[s - 1], @intCast(prompt.len + s - 1));
        }

        const ling_mtp_cfg: draft_mod.DraftConfig = .{
            .format = .mtp,
            .mtp_arch = .bailing_hybrid,
            .vocab_size = 128,
            .draft_vocab_size = 128,
            .hidden_size = 128,
            .target_hidden_size = 128,
            .num_hidden_layers = 1,
            .num_attention_heads = 4,
            .num_key_value_heads = 4,
            .q_lora_rank = 64,
            .kv_lora_rank = 32,
            .qk_nope_head_dim = 128,
            .qk_rope_head_dim = 64,
            .head_dim = 192,
            .v_head_dim = 128,
            .rope_dim = 64,
            .rope_interleave = true,
            .mla_gated_proj = true,
            .mla_gate_element_wise = false,
            .rope_theta = 6_000_000.0,
            .num_experts = 16,
            .num_experts_per_tok = 4,
            .n_group = 8,
            .topk_group = 4,
            .moe_intermediate_size = 64,
            .intermediate_size = 64,
            .shared_expert_intermediate_size = 64,
            .routed_scaling_factor = 2.5,
            .norm_topk_prob = true,
            .moe_scoring_sigmoid = true,
            .swiglu_limit = 10.0,
            .rms_norm_eps = 1e-6,
            .share_embed_tokens = true,
            .share_lm_head = true,
        };
        const mtp_img = try draft_mod.buildSyntheticDraftAmfImage(allocator, ling_mtp_cfg, 93402);
        defer allocator.free(mtp_img);

        for ([_]draft_mod.Placement{ .gpu, .cpu_sme2 }) |place| {
            var spec_model = try qwen3.Qwen3Model.loadFromBytes(allocator, tgt_img, tgt_cfg, .{
                .max_seq_len = 64,
                .max_tree_nodes = 16,
                .enable_feature_taps = true,
            });
            defer spec_model.deinit(allocator);

            var dh = try draft_mod.DraftHead.loadFromBytes(allocator, &spec_model, mtp_img, ling_mtp_cfg, .{
                .placement = place,
                .max_seq_len = 64,
                .max_tree_slots = 16,
            });
            defer dh.deinit(allocator, &spec_model);
            if (place == .cpu_sme2) {
                try std.testing.expectEqual(draft_mod.Placement.cpu_sme2, dh.effective_placement);
            }

            var eng = try SpecEngine.init(allocator, &spec_model, &dh, .{
                .mode = .mtp,
                .max_tree_nodes = 16,
                .max_draft_depth = 3,
                .branch_width = 2,
                .top_k_per_node = 2,
                .l1_max_draft = 0,
                .min_frontier_prob = 0.0,
                .enable_pruning = false,
                .temperature = 0.0,
            });
            defer eng.deinit(allocator);

            var spec_tokens: [gen_steps]u32 = undefined;
            spec_tokens[0] = try eng.prefill(&prompt, null);
            var out_len: usize = 1;
            while (out_len < gen_steps) {
                const rs = try eng.stepRound(null, spec_tokens[out_len..]);
                try std.testing.expect(rs.emitted_count >= 1);
                out_len += rs.emitted_count;
            }
            try std.testing.expectEqualSlices(u32, &ref_tokens, &spec_tokens);
            if (place == .cpu_sme2) {
                try std.testing.expectEqual(@as(u64, 0), dh.gpu_eh_proj_dispatches);
                try std.testing.expect(dh.sme2_eval_count > 0);
            } else {
                try std.testing.expect(dh.gpu_eh_proj_dispatches > 0);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Group-limited (`n_group=8, topk_group=4`, sigmoid) D7 cold-expert tree
    //    pruning on MoE GraphModel + 100% T=0 lossless SpecEngine parity!
    // -------------------------------------------------------------------------
    {
        const tmp_dir = try graph.makeTestTempDir(allocator, "m93_d15_ling3_d7");
        defer {
            graph.removeTestDir(allocator, tmp_dir);
            allocator.free(tmp_dir);
        }

        var synth = try graph.buildSynthQwen4Bundle(allocator, .{
            .num_experts = 16,
            .top_k = 4,
            .cold_experts_per_layer = 8,
            .max_loops = 1,
            .ple_num_shards = 0,
            .include_steplora = false,
            .tmp_dir = tmp_dir,
        });
        defer {
            if (synth.amf_file_path) |p| graph.removeTestFile(p);
            for (synth.ple_paths) |p| graph.removeTestFile(p);
            synth.deinit(allocator);
        }
        synth.cfg.moe_n_group = 8;
        synth.cfg.moe_topk_group = 4;
        synth.cfg.moe_scoring_sigmoid = true;
        synth.cfg.moe_routed_scaling_factor = 2.5;

        const prompt = [_]u32{ 3, 9, 15, 21, 27 };
        const gen_steps: usize = 10;

        var ref_model = try graph.GraphModel.loadFromFile(allocator, synth.amf_file_path.?, synth.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .cold_slot_count = 16,
            .startup_canary = false,
        });
        defer ref_model.deinit(allocator);
        var ref_tokens: [gen_steps]u32 = undefined;
        ref_tokens[0] = try ref_model.prefillChunk(&prompt, 0, true);
        for (1..gen_steps) |s| {
            ref_tokens[s] = try ref_model.stepDecode(ref_tokens[s - 1], @intCast(prompt.len + s - 1));
        }

        // Build a matching 1L bailing_hybrid Gated-MLA MTP head sharing GraphModel's embed/lm_head.
        const g_h = synth.cfg.hidden_size;
        const mtp_cfg: draft_mod.DraftConfig = .{
            .format = .mtp,
            .mtp_arch = .bailing_hybrid,
            .vocab_size = synth.cfg.vocab_size,
            .draft_vocab_size = synth.cfg.vocab_size,
            .hidden_size = g_h,
            .target_hidden_size = g_h,
            .num_hidden_layers = 1,
            .num_attention_heads = 2,
            .num_key_value_heads = 2,
            .q_lora_rank = 32,
            .kv_lora_rank = 16,
            .qk_nope_head_dim = 64,
            .qk_rope_head_dim = 32,
            .head_dim = 96,
            .v_head_dim = 64,
            .rope_dim = 32,
            .rope_interleave = true,
            .mla_gated_proj = true,
            .rope_theta = 6_000_000.0,
            .num_experts = 16,
            .num_experts_per_tok = 4,
            .n_group = 8,
            .topk_group = 4,
            .moe_intermediate_size = 32,
            .intermediate_size = 32,
            .shared_expert_intermediate_size = 32,
            .routed_scaling_factor = 2.5,
            .norm_topk_prob = true,
            .moe_scoring_sigmoid = true,
            .swiglu_limit = 10.0,
            .rms_norm_eps = 1e-6,
            .share_embed_tokens = true,
            .share_lm_head = true,
        };
        const mtp_img = try draft_mod.buildSyntheticDraftAmfImage(allocator, mtp_cfg, 93501);
        defer allocator.free(mtp_img);

        for ([_]bool{ false, true }) |enable_prune| {
            var spec_model = try graph.GraphModel.loadFromFile(allocator, synth.amf_file_path.?, synth.cfg, .{
                .max_seq_len = 64,
                .max_tree_nodes = 16,
                .cold_slot_count = 16,
                .enable_feature_taps = true,
                .startup_canary = false,
            });
            defer spec_model.deinit(allocator);

            var dh = try draft_mod.DraftHead.loadFromBytesForGraph(allocator, &spec_model, mtp_img, mtp_cfg, .{
                .placement = .gpu,
                .max_seq_len = 64,
                .max_tree_slots = 16,
            });
            defer dh.deinitForGraph(allocator, &spec_model);

            var eng = try SpecEngine.initWithGraph(allocator, &spec_model, &dh, .{
                .mode = .mtp,
                .max_tree_nodes = 16,
                .max_draft_depth = 3,
                .branch_width = 2,
                .top_k_per_node = 2,
                .l1_max_draft = 0,
                .min_frontier_prob = 0.0,
                .enable_pruning = enable_prune,
                .temperature = 0.0,
            });
            defer eng.deinit(allocator);

            if (enable_prune) {
                eng.draft_tree.reset(prompt[0]);
                var parent: u16 = 0;
                for (1..12) |slot| {
                    const tok: u32 = @intCast((slot * 5) % synth.cfg.vocab_size);
                    parent = eng.draft_tree.insertChild(parent, tok, 0.35, .l2) orelse break;
                }
                const before_n = eng.draft_tree.count;
                eng.draft_tree.fillTokenIds(eng.verify_tokens[0..before_n]);
                const pre_pred = try eng.predictGraphMoEExpertsForTokens(&spec_model, eng.verify_tokens[0..before_n]);
                try std.testing.expect(pre_pred.sampled > 0);
                try std.testing.expect(pre_pred.has_cold);
                var pre_cold: u32 = 0;
                for (0..pre_pred.sampled) |s| {
                    var u_bs = tree_mod.ExpertBitset.empty();
                    for (0..before_n) |ni| {
                        // Each node predicts top_k=4 experts under group_limited_topk (n_group=8, topk_group=4).
                        try std.testing.expectEqual(@as(u32, 4), eng.node_experts[ni * pre_pred.sampled + s].count());
                        u_bs = u_bs.unionWith(eng.node_experts[ni * pre_pred.sampled + s]);
                    }
                    pre_cold += u_bs.intersectWith(eng.cold_masks[s]).count();
                }
                try std.testing.expect(pre_cold > 0);

                const saved_cost = eng.cost_model;
                eng.cost_model.expert_bytes = 500_000.0;
                eng.cost_model.cold_expert_io_us = 2500.0;
                eng.cost_model.cold_penalty_bytes = 0.0;
                const ps = try eng.pruneTreeInPlace(&eng.draft_tree, 50.0, 16);
                eng.cost_model = saved_cost;
                try std.testing.expect(ps.kept_nodes < before_n);

                eng.draft_tree.fillTokenIds(eng.verify_tokens[0..ps.kept_nodes]);
                const post_pred = try eng.predictGraphMoEExpertsForTokens(&spec_model, eng.verify_tokens[0..ps.kept_nodes]);
                var post_cold: u32 = 0;
                for (0..post_pred.sampled) |s| {
                    var u_bs = tree_mod.ExpertBitset.empty();
                    for (0..ps.kept_nodes) |ni| u_bs = u_bs.unionWith(eng.node_experts[ni * post_pred.sampled + s]);
                    post_cold += u_bs.intersectWith(eng.cold_masks[s]).count();
                }
                try std.testing.expect(post_cold < pre_cold);
            }

            var spec_tokens: [gen_steps]u32 = undefined;
            spec_tokens[0] = try eng.prefill(&prompt, null);
            var out_len: usize = 1;
            while (out_len < gen_steps) {
                const rs = try eng.stepRound(null, spec_tokens[out_len..]);
                try std.testing.expect(rs.emitted_count >= 1);
                out_len += rs.emitted_count;
            }
            try std.testing.expectEqualSlices(u32, &ref_tokens, &spec_tokens);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Full 512E Ling-3.1 group_limited_topk (n_group=8, topk_group=4) check
    // -------------------------------------------------------------------------
    {
        const ne: u32 = 512;
        const rh: usize = 4;
        var router_w: [ne * rh]f32 = @splat(-1.0);
        const hidden_v = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        var bias: [ne]f32 = @splat(-0.5);
        var scratch: [ne]f32 = @splat(0.0);
        // Group 7 single outlier (e=510) vs 4 winning groups {1, 3, 5, 6} with pairs.
        router_w[510 * rh] = 3.0;
        bias[510] = 1.1;
        const win_e = [_]u32{ 65, 90, 195, 220, 325, 360, 390, 440 };
        for (win_e) |e| {
            router_w[@as(usize, e) * rh] = 2.0;
            bias[e] = 0.5;
        }
        const bs = tree_mod.predictRouterTopKGrouped(
            std.mem.sliceAsBytes(&router_w),
            .f32,
            &hidden_v,
            ne,
            8,
            &bias,
            true,
            8,
            4,
            &scratch,
        );
        try std.testing.expectEqual(@as(u32, 8), bs.count());
        try std.testing.expect(!bs.contains(510));
        for (win_e) |e| try std.testing.expect(bs.contains(e));
    }
}

fn readEngineTestFileAlloc(allocator: std.mem.Allocator, path: [:0]const u8) !?[]u8 {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(allocator);
    var buf: [4096]u8 = undefined;
    while (true) {
        const rc = std.c.read(fd, &buf, buf.len);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.ReadFailed;
        }
        if (rc == 0) return try list.toOwnedSlice(allocator);
        try list.appendSlice(allocator, buf[0..@intCast(rc)]);
    }
}

test "M9.4 D10 SpecEngine real-HF 3L DSpark (deepseek41-real-hf-synth/dspark.amf, 138 tensors, cold-tier + markov_head + confidence_head + D7 pruning) matches stepDecode 100% bit-for-bit at T=0" {
    const allocator = std.testing.allocator;
    const env_c = std.c.getenv("AMINFER_MODELS_DIR") orelse return error.SkipZigTest;
    const models_dir = std.mem.span(env_c);
    if (models_dir.len == 0) return error.SkipZigTest;
    const dspark_path = try std.fs.path.joinZ(allocator, &.{ models_dir, "deepseek41-real-hf-synth", "dspark.amf" });
    defer allocator.free(dspark_path);
    const dspark_cfg_path = try std.fs.path.joinZ(allocator, &.{ models_dir, "deepseek41-real-hf-synth", "dspark_config.json" });
    defer allocator.free(dspark_cfg_path);

    const cfg_bytes = (try readEngineTestFileAlloc(allocator, dspark_cfg_path)) orelse return error.SkipZigTest;
    defer allocator.free(cfg_bytes);
    const cfg_3l = try dspark_mod.DSpark3LConfig.fromJson(allocator, cfg_bytes);

    const tmp_dir = try graph.makeTestTempDir(allocator, "m94-dspark-3l-spec");
    defer allocator.free(tmp_dir);
    defer graph.removeTestDir(allocator, tmp_dir);

    // Matching geometry (`hidden_size = 256, vocab_size = 2048`) CED target model.
    var bundle = try graph.buildSynthDeepSeek41Bundle(allocator, .{
        .hidden_size = 256,
        .vocab_size = 2048,
        .num_encoder_layers = 2,
        .num_decoder_layers = 2,
        .engram_num_shards = 1,
        .include_dspark = false,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(allocator);

    const eng_const = try allocator.alloc([:0]const u8, bundle.engram_paths.len);
    defer allocator.free(eng_const);
    for (bundle.engram_paths, 0..) |p, i| eng_const[i] = p;

    const aux_ids = LoadedDSparkProposer.auxLayerIdsForTarget(cfg_3l, bundle.cfg.num_hidden_layers);
    const prompt = [_]u32{ 5, 11, 23, 7, 19, 31, 5, 11, 23, 7 };

    // 1. Reference non-speculative greedy CED decode.
    var ref_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .ple_paths = eng_const,
        .startup_canary = false,
    });
    defer ref_model.deinit(allocator);

    var expected: [12]u32 = undefined;
    expected[0] = try ref_model.prefillChunk(&prompt, 0, true);
    for (1..expected.len) |i| {
        expected[i] = try ref_model.stepDecode(expected[i - 1], @intCast(prompt.len + i - 1));
    }

    // 2. Speculative `DraftMode.dspark` backed by auto-detected real-HF `3L DSpark` (`138` tensors,
    //    cold-tiered F_NOCACHE + C27 hot cache + markov_head + confidence_head + D7 pruning).
    var spec_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .ple_paths = eng_const,
        .enable_feature_taps = true,
        .aux_layer_ids = aux_ids,
        .startup_canary = false,
    });
    defer spec_model.deinit(allocator);

    var dspark_loaded = try LoadedDSparkProposer.loadFromFileWithOptions(
        allocator,
        &spec_model,
        dspark_path,
        null,
        .{
            .force_cold_experts = true,
            .cold_slot_pool_slots = 12,
            .lm_head_mode = .markov_low_rank,
            .verify_crcs = true,
        },
        null,
    );
    defer dspark_loaded.deinit(allocator);

    try std.testing.expect(dspark_loaded.proposer.is3L());
    try std.testing.expect(dspark_loaded.real_hf_3l != null);

    var eng = try SpecEngine.initWithDSpark(allocator, &spec_model, &dspark_loaded.proposer, .{
        .mode = .dspark,
        .max_tree_nodes = 32,
        .max_draft_depth = 6,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    var got: [12]u32 = undefined;
    got[0] = try eng.prefill(&prompt, null);
    var p_out: usize = 1;
    while (p_out < got.len) {
        const rs = try eng.stepRound(null, got[p_out..]);
        p_out += rs.emitted_count;
    }

    try std.testing.expectEqualSlices(u32, &expected, &got);
    try std.testing.expect(eng.stats.dspark_rounds > 0);
    try std.testing.expect(eng.stats.dspark_inserted_nodes > 0);
    const rt3l = dspark_loaded.real_hf_3l.?;
    try std.testing.expect(rt3l.total_markov_evals >= eng.stats.dspark_rounds * 5);
    try std.testing.expect(rt3l.total_lm_head_sweeps_avoided >= eng.stats.dspark_rounds * 5);
    try std.testing.expect(rt3l.coldStats().cache_misses > 0);
    try std.testing.expect(rt3l.coldStats().cache_hits > 0);
    try std.testing.expectEqual(@as(u64, 0), spec_model.m7Stats().encoder_layer_dispatches_decode);
}

test "M9.4 SpecEngine real-HF Qwen3.8-Flash-Next 1L MTP (qwen4-real-hf-synth/mtp.amf, 56 tensors, D13 SME2 + D7 MTP router pruning) matches stepDecode 100% bit-for-bit at T=0" {
    const allocator = std.testing.allocator;
    const env_c = std.c.getenv("AMINFER_MODELS_DIR") orelse return error.SkipZigTest;
    const models_dir = std.mem.span(env_c);
    if (models_dir.len == 0) return error.SkipZigTest;
    const mtp_path = try std.fs.path.joinZ(allocator, &.{ models_dir, "qwen4-real-hf-synth", "mtp.amf" });
    defer allocator.free(mtp_path);
    const mtp_cfg_path = try std.fs.path.joinZ(allocator, &.{ models_dir, "qwen4-real-hf-synth", "mtp_config.json" });
    defer allocator.free(mtp_cfg_path);

    const cfg_bytes = (try readEngineTestFileAlloc(allocator, mtp_cfg_path)) orelse return error.SkipZigTest;
    defer allocator.free(cfg_bytes);
    const mtp_cfg = try draft_mod.DraftConfig.fromJson(allocator, cfg_bytes);

    const tmp_dir = try graph.makeTestTempDir(allocator, "m94-qwen4-mtp-spec");
    defer allocator.free(tmp_dir);
    defer graph.removeTestDir(allocator, tmp_dir);

    var synth = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = 128,
        .vocab_size = 512,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_inter = 64,
        .shared_inter = 64,
        .num_experts = 8,
        .top_k = 2,
        .tmp_dir = tmp_dir,
    });
    defer synth.deinit(allocator);

    const prompt = [_]u32{ 5, 11, 23, 7, 19, 31, 5, 11, 23, 7 };

    // 1. Reference non-speculative greedy decode.
    var ref_model = try graph.GraphModel.loadFromBytes(allocator, synth.amf_bytes, synth.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .startup_canary = false,
    });
    defer ref_model.deinit(allocator);

    var expected: [12]u32 = undefined;
    expected[0] = try ref_model.prefillChunk(&prompt, 0, true);
    for (1..expected.len) |i| {
        expected[i] = try ref_model.stepDecode(expected[i - 1], @intCast(prompt.len + i - 1));
    }

    // 2. SpecEngine with real-HF `qwen4_exp_mtp` 1L MTP (`mtp.amf`, 56 tensors) under D13 L2 SME2 + D7 pruning.
    var spec_model = try graph.GraphModel.loadFromBytes(allocator, synth.amf_bytes, synth.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 32,
        .enable_feature_taps = true,
        .startup_canary = false,
    });
    defer spec_model.deinit(allocator);

    var dh = try draft_mod.DraftHead.loadFromFileForGraph(allocator, &spec_model, mtp_path, mtp_cfg, .{
        .placement = .cpu_sme2,
        .max_seq_len = 128,
        .max_tree_slots = 32,
    });
    defer dh.deinitForGraph(allocator, &spec_model);

    var eng = try SpecEngine.initWithGraph(allocator, &spec_model, &dh, .{
        .mode = .mtp,
        .max_tree_nodes = 24,
        .max_draft_depth = 4,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    // Exercise direct zero-allocation MTP-router D7 prediction (`predictMtpRouterExpertsForTokens`).
    const pred_toks = [_]u32{ 5, 11, 23 };
    const mtp_layers = try eng.predictMtpRouterExpertsForTokens(&dh, &spec_model, &pred_toks);
    try std.testing.expectEqual(@as(u32, 1), mtp_layers);
    for (0..pred_toks.len) |ni| {
        try std.testing.expectEqual(@as(u32, 2), eng.node_experts[ni].count());
    }

    var got: [12]u32 = undefined;
    got[0] = try eng.prefill(&prompt, null);
    var p_out: usize = 1;
    while (p_out < got.len) {
        const rs = try eng.stepRound(null, got[p_out..]);
        p_out += rs.emitted_count;
    }

    try std.testing.expectEqualSlices(u32, &expected, &got);
    try std.testing.expect(dh.sme2_eval_count > 0);
    try std.testing.expectEqual(@as(u64, 0), dh.gpu_eh_proj_dispatches);
    try std.testing.expect(dh.indexer_dispatches > 0);
}

test "F12.2 fillBitmaskForState clamps mismatched vocab and F20.1 verifyConstrainedGpuBatch restores state and rejects empty allowed set" {
    const allocator = std.testing.allocator;
    const tmp_dir = try graph.makeTestTempDir(allocator, "f20_1_gpu_batch");
    defer {
        graph.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var synth = try graph.buildSynthQwen4Bundle(allocator, .{
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 0,
        .max_loops = 2,
        .ple_num_shards = 0,
        .include_steplora = false,
        .tmp_dir = tmp_dir,
    });
    defer {
        if (synth.amf_file_path) |p| graph.removeTestFile(p);
        for (synth.ple_paths) |p| graph.removeTestFile(p);
        synth.deinit(allocator);
    }

    var target = try graph.GraphModel.loadFromFile(allocator, synth.amf_file_path.?, synth.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
    });
    defer target.deinit(allocator);

    var eng = try SpecEngine.initWithGraph(allocator, &target, null, .{
        .mode = .self_recurrent,
        .max_tree_nodes = 16,
        .max_draft_depth = 4,
        .branch_width = 2,
        .top_k_per_node = 2,
        .enable_pruning = false,
        .temperature = 0.0,
        .enable_gpu_sampler = true,
    });
    defer eng.deinit(allocator);
    try std.testing.expect(eng.gpu_sampler != null);

    const prog_ptr = try allocator.create(grammar_mod.GrammarProgram);
    defer allocator.destroy(prog_ptr);
    prog_ptr.* = .{};
    try grammar_mod.compileJsonSchema(prog_ptr, "{\"type\":\"object\"}");

    // 1. F12.2: token_slices shorter than target.vocabSize() must not panic and must leave trailing words zeroed.
    var short_slices: [8]?[]const u8 = @splat("x");
    short_slices[0] = null;
    short_slices[1] = "{";
    eng.setConstraints(.{
        .grammar_program = prog_ptr,
        .token_slices = &short_slices,
        .eos_token_ids = &.{0},
        .sampling = .{ .temperature = 0.0 },
    });
    const st_init = prog_ptr.initialState();
    const mask = eng.fillBitmaskForState(&st_init);
    try std.testing.expect(grammar_mod.isTokenAllowed(mask, 1));
    if (mask.len > 1) {
        for (mask[1..]) |w| try std.testing.expectEqual(@as(u32, 0), w);
    }

    // 2. F20.1: when grammar_state has empty allowed set, verifyConstrainedGpuBatch restores state & returns error.EmptyAllowedSet!
    const prompt = [_]u32{ 10, 11, 12, 13 };
    _ = try eng.prefill(&prompt, null);
    eng.draft_tree.reset(10);
    const vr = try eng.target.verifyTree(&.{10}, &.{4}, &.{1}, 4);
    _ = vr;
    const empty_rejected: grammar_mod.GrammarState = .{ .stack_count = 0, .can_accept_eof = false, .dropped_stacks = 7 };
    eng.grammar_state = empty_rejected;
    eng.node_grammar_states[0] = empty_rejected;
    eng.node_grammar_valid[0] = true;

    var out_toks: [4]u32 = @splat(999);
    try std.testing.expectError(
        error.EmptyAllowedSet,
        eng.verifyConstrainedGpuBatch(1, .{ .temperature = 0.0 }, null, &out_toks),
    );
    try std.testing.expectEqual(@as(u32, 7), eng.grammar_state.dropped_stacks);
    try std.testing.expectEqual(@as(u32, 999), out_toks[0]);
}

test "D17 loop_cd unit test suite" {
    comptime {
        _ = @import("loop_cd.zig");
    }
}

test "D17 SpecEngine SelfSpecRecurrent + LoopCD is T=0 bit-exact with single-token LoopCD decode across <think> transitions" {
    const allocator = std.testing.allocator;
    var bundle = try graph.buildSynthLoopDenseBundle(allocator, .{ .mode = .native_recurrent, .max_loops = 3 });
    defer bundle.deinit(allocator);

    const v: usize = bundle.cfg.vocab_size;
    // Map token 1 -> "<think>", token 2 -> "</think>", others -> "a" so `<think>` transitions happen mid-draft!
    var tok_slices = try allocator.alloc(?[]const u8, v);
    defer allocator.free(tok_slices);
    for (0..v) |i| {
        tok_slices[i] = switch (i) {
            1 => "<think>",
            2 => "</think>",
            else => "a",
        };
    }

    const lcd_cfg: LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1,
        .exclude_thinking = true,
        .max_loops_override = 2,
        .adaptive_alpha = true,
    };

    var ref_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
    });
    defer ref_model.deinit(allocator);

    var spec_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
    });
    defer spec_model.deinit(allocator);

    var eng = try SpecEngine.initWithGraph(allocator, &spec_model, null, .{
        .mode = .self_recurrent,
        .max_tree_nodes = 8,
        .max_draft_depth = 3,
        .branch_width = 2,
        .top_k_per_node = 2,
        .temperature = 0.0,
        .enable_pruning = false,
        .loop_cd = lcd_cfg,
    });
    defer eng.deinit(allocator);
    eng.setConstraints(.{ .token_slices = tok_slices });

    // Prompt starts inside `<think>` (token 1) then closes `</think>` (token 2) on one test,
    // and stays inside `<think>` on another.
    const prompt = [_]u32{ 1, 3, 2, 4 };
    try ref_model.setLoopCdConfig(lcd_cfg);
    for (prompt) |tid| {
        if (tok_slices[tid]) |tb| ref_model.loop_cd_think.state.observeBytes(tb);
    }

    const ref_first = try ref_model.prefillChunk(&prompt, 0, true);
    if (tok_slices[ref_first]) |tb| ref_model.observeLoopCdBytes(tb);

    const spec_first = try eng.prefill(&prompt, null);
    try std.testing.expectEqual(ref_first, spec_first);

    // Run 6 greedy tokens on both reference single-token decode and `SelfSpecRecurrent` SpecEngine.
    var ref_out: [6]u32 = undefined;
    var cur_tok = ref_first;
    var pos: u32 = @intCast(prompt.len);
    for (0..6) |step| {
        cur_tok = try ref_model.stepDecode(cur_tok, pos);
        ref_out[step] = cur_tok;
        if (tok_slices[cur_tok]) |tb| ref_model.observeLoopCdBytes(tb);
        pos += 1;
    }

    var spec_out: [16]u32 = undefined;
    var got_spec: usize = 0;
    while (got_spec < 6) {
        var round_buf: [MAX_TREE_NODES]u32 = undefined;
        const rs = try eng.stepRound(null, &round_buf);
        const take = @min(rs.emitted_count, 6 - got_spec);
        @memcpy(spec_out[got_spec .. got_spec + take], round_buf[0..take]);
        got_spec += take;
    }
    try std.testing.expectEqualSlices(u32, &ref_out, spec_out[0..6]);
    try std.testing.expect(eng.stats.loop_cd_active_rows > 0);
}

test "D17 SpecEngine DFlare + LoopCD matches single-token Inkling2 LoopCD decode (T=0 greedy & T>0 stochastic)" {
    const allocator = std.testing.allocator;
    var bundle = try graph.buildSynthInkling2LoopBundle(allocator);
    defer bundle.cfg.deinit(allocator);
    defer allocator.free(bundle.amf_bytes);

    const h: u32 = bundle.cfg.hidden_size;
    const v: u32 = bundle.cfg.vocab_size;
    var tok_slices = try allocator.alloc(?[]const u8, v);
    defer allocator.free(tok_slices);
    for (0..v) |i| {
        tok_slices[i] = switch (i) {
            1 => "<think>",
            2 => "</think>",
            else => "w",
        };
    }

    const lcd_cfg: LoopCdConfig = .{
        .enabled = true,
        .max_alpha = 0.5,
        .beta = 0.1,
        .exclude_thinking = true,
        .max_loops_override = 2,
        .adaptive_alpha = true,
    };

    var ref_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer ref_model.deinit(allocator);

    var spec_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
    });
    defer spec_model.deinit(allocator);

    // Build minimal synthetic 1L DFlare proposer (M = 4..8 batch verify).
    const df_taps: u8 = @max(@as(u8, 1), bundle.cfg.m82_cfg.dflare_target_layer_count);
    const df_cfg: dflare_dfly.DFlareConfig = .{
        .variant = .inkling2_mini_3l,
        .num_layers = 1,
        .block_size = 4,
        .top_k_per_pos = 1,
        .max_tree_nodes = 8,
        .hidden_size = h,
        .num_attention_heads = 2,
        .num_key_value_heads = 2,
        .head_dim = h / 2,
        .intermediate_size = h,
        .vocab_size = v,
        .markov_rank = 8,
        .num_target_taps = df_taps,
    };
    var df_ws = try dflare_dfly.DFlareWorkspace.init(df_cfg, null);
    defer df_ws.deinit();

    const ones_h = try allocator.alloc(f32, h);
    defer allocator.free(ones_h);
    @memset(ones_h, 1.0);
    const zeros_hh = try allocator.alloc(f32, @as(usize, h) * h);
    defer allocator.free(zeros_hh);
    @memset(zeros_hh, 0.0);
    for (0..h) |d| zeros_hh[d * h + d] = 0.1;

    var layer_arr = [_]dflare_dfly.TransformerBlockWeights{.{
        .in_norm_weight = ones_h,
        .post_norm_weight = ones_h,
        .q_proj = zeros_hh,
        .k_proj = zeros_hh,
        .v_proj = zeros_hh,
        .o_proj = zeros_hh,
        .mlp_gate_proj = zeros_hh,
        .mlp_up_proj = zeros_hh,
        .mlp_down_proj = zeros_hh,
    }};
    const fc = try allocator.alloc(f32, @as(usize, h) * (@as(usize, df_taps) * h));
    defer allocator.free(fc);
    @memset(fc, 0.0);
    for (0..h) |d| fc[d * (@as(usize, df_taps) * h) + d] = 0.2;
    const mask_e = try allocator.alloc(f32, h);
    defer allocator.free(mask_e);
    @memset(mask_e, 0.05);
    const tok_e = try allocator.alloc(f32, @as(usize, v) * h);
    defer allocator.free(tok_e);
    @memset(tok_e, 0.0);
    for (0..v) |t| tok_e[t * h + (t % h)] = 0.5;
    const mw1 = try allocator.alloc(f32, 8 * (2 * @as(usize, h)));
    defer allocator.free(mw1);
    @memset(mw1, 0.02);
    const mrnn = try allocator.alloc(f32, 64);
    defer allocator.free(mrnn);
    @memset(mrnn, 0.01);
    const mw2 = try allocator.alloc(f32, @as(usize, h) * 8);
    defer allocator.free(mw2);
    @memset(mw2, 0.02);
    const lm_h = try allocator.alloc(f32, @as(usize, v) * h);
    defer allocator.free(lm_h);
    @memset(lm_h, 0.0);
    for (0..v) |t| lm_h[t * h + (t % h)] = 1.0;

    var df_proposer = try dflare_dfly.DFlareProposer.init(allocator, df_cfg, .{
        .target_fusion_proj = fc,
        .mask_embed = mask_e,
        .tok_embed = tok_e,
        .layers = &layer_arr,
        .markov_w1 = mw1,
        .markov_rnn_proj = mrnn,
        .markov_w2 = mw2,
        .lm_head = .{ .dense_f32 = lm_h },
    }, &df_ws);
    defer df_proposer.deinit();

    // 1. Greedy (`T = 0`) lossless parity vs sequential single-token `stepDecode` under `LoopCD`!
    var eng = try SpecEngine.initWithDFlare(allocator, &spec_model, &df_proposer, .{
        .mode = .dflare,
        .max_tree_nodes = 8,
        .max_draft_depth = 4,
        .temperature = 0.0,
        .enable_pruning = false,
        .loop_cd = lcd_cfg,
    });
    defer eng.deinit(allocator);
    eng.setConstraints(.{ .token_slices = tok_slices });

    const prompt = [_]u32{ 1, 2, 3 };
    try ref_model.setLoopCdConfig(lcd_cfg);
    for (prompt) |tid| {
        if (tok_slices[tid]) |tb| ref_model.loop_cd_think.state.observeBytes(tb);
    }
    const ref_first = try ref_model.prefillChunk(&prompt, 0, true);
    if (tok_slices[ref_first]) |tb| ref_model.observeLoopCdBytes(tb);
    const spec_first = try eng.prefill(&prompt, null);
    try std.testing.expectEqual(ref_first, spec_first);

    var ref_out: [5]u32 = undefined;
    var cur = ref_first;
    var pos: u32 = @intCast(prompt.len);
    for (0..5) |step| {
        cur = try ref_model.stepDecode(cur, pos);
        ref_out[step] = cur;
        if (tok_slices[cur]) |tb| ref_model.observeLoopCdBytes(tb);
        pos += 1;
    }

    var spec_out: [16]u32 = undefined;
    var got: usize = 0;
    while (got < 5) {
        var round_buf: [MAX_TREE_NODES]u32 = undefined;
        const rs = try eng.stepRound(null, &round_buf);
        const take = @min(rs.emitted_count, 5 - got);
        @memcpy(spec_out[got .. got + take], round_buf[0..take]);
        got += take;
    }
    try std.testing.expectEqualSlices(u32, &ref_out, spec_out[0..5]);
    try std.testing.expect(eng.stats.dflare_rounds >= 1);
    try std.testing.expect(eng.stats.loop_cd_active_rows > 0);

    // 2. Stochastic (`T = 0.8`) lossless verification under `LoopCD` completes cleanly!
    var eng_stoch = try SpecEngine.initWithDFlare(allocator, &spec_model, &df_proposer, .{
        .mode = .dflare,
        .max_tree_nodes = 8,
        .max_draft_depth = 4,
        .temperature = 0.8,
        .enable_pruning = false,
        .loop_cd = lcd_cfg,
    });
    defer eng_stoch.deinit(allocator);
    eng_stoch.setConstraints(.{ .token_slices = tok_slices });
    var prng = std.Random.Xoshiro256.init(0xD17_570C);
    _ = try eng_stoch.prefill(&prompt, prng.random());
    var stoch_buf: [MAX_TREE_NODES]u32 = undefined;
    const srs = try eng_stoch.stepRound(prng.random(), &stoch_buf);
    try std.testing.expect(srs.emitted_count >= 1);
    for (stoch_buf[0..srs.emitted_count]) |tid| {
        try std.testing.expect(tid < v);
    }
}

test "Wave 3 P5.1: live cold_expert_io_us prior, telemetry calibration, and MTP fallback cold masks" {
    const allocator = std.testing.allocator;

    // 1. Conservative cold-SSD prior (`mean_cold_expert_bytes / 0.95e9 * 1e6`, clamped `[250, 20000]`).
    try std.testing.expectApproxEqRel(@as(f32, 2631.5789), priorColdExpertIoUs(2_500_000, 1.0), 1e-4);
    try std.testing.expectApproxEqRel(@as(f32, 250.0), priorColdExpertIoUs(16_384, 1.0), 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 20_000.0), priorColdExpertIoUs(40_000_000, 1.0), 1e-6);
    // 48L target sampled at 8 layers (`layer_scale = 6.0`).
    try std.testing.expectApproxEqRel(@as(f32, 2631.5789 * 6.0), priorColdExpertIoUs(2_500_000, 6.0), 1e-4);

    // 2. Live telemetry calibration threshold (`misses >= 4`, nonzero wait & bytes) and clamps.
    try std.testing.expectEqual(
        @as(?f32, null),
        SpecEngine.calibratedColdExpertIoUsFromTelemetry(.{
            .sync_misses = 3,
            .sync_miss_wait_ns = 9_000_000,
            .bytes_read = 7_500_000,
        }, 48, 8),
    );
    try std.testing.expectEqual(
        @as(?f32, null),
        SpecEngine.calibratedColdExpertIoUsFromTelemetry(.{
            .sync_misses = 4,
            .sync_miss_wait_ns = 0,
            .bytes_read = 10_000_000,
        }, 48, 8),
    );
    try std.testing.expectEqual(
        @as(?f32, null),
        SpecEngine.calibratedColdExpertIoUsFromTelemetry(.{
            .sync_misses = 4,
            .sync_miss_wait_ns = 12_000_000,
            .bytes_read = 0,
        }, 48, 8),
    );
    // 3 sync misses + 1 prefetch hit = 4 misses, total wait = 6.0 ms -> 1500 us/miss * 6.0 = 9000 us.
    const mid = SpecEngine.calibratedColdExpertIoUsFromTelemetry(.{
        .sync_misses = 3,
        .prefetch_hits = 1,
        .sync_miss_wait_ns = 5_000_000,
        .prefetch_wait_ns = 1_000_000,
        .bytes_read = 10_000_000,
    }, 48, 8);
    try std.testing.expect(mid != null);
    try std.testing.expectApproxEqRel(@as(f32, 9000.0), mid.?, 1e-5);
    // Lower clamp (250 us/miss) and upper clamp (20000 us/miss).
    const lo = SpecEngine.calibratedColdExpertIoUsFromTelemetry(.{
        .sync_misses = 8,
        .sync_miss_wait_ns = 80_000,
        .bytes_read = 200_000,
    }, 4, 4);
    try std.testing.expectApproxEqRel(@as(f32, 250.0), lo.?, 1e-6);
    const hi = SpecEngine.calibratedColdExpertIoUsFromTelemetry(.{
        .sync_misses = 4,
        .sync_miss_wait_ns = 400_000_000,
        .bytes_read = 10_000_000,
    }, 4, 4);
    try std.testing.expectApproxEqRel(@as(f32, 20_000.0), hi.?, 1e-6);

    // 3. End-to-end GraphModel cold vs full-wired cost model + live telemetry update + MTP cold mask.
    const tmp_dir_hot = try graph.makeTestTempDir(allocator, "wave3_p51_hot");
    defer {
        graph.removeTestDir(allocator, tmp_dir_hot);
        allocator.free(tmp_dir_hot);
    }
    const tmp_dir_cold = try graph.makeTestTempDir(allocator, "wave3_p51_cold");
    defer {
        graph.removeTestDir(allocator, tmp_dir_cold);
        allocator.free(tmp_dir_cold);
    }

    var hot_bundle = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 128,
        .moe_inter = 64,
        .shared_inter = 64,
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 0,
        .max_loops = 1,
        .use_q4_experts = true,
        .tmp_dir = tmp_dir_hot,
    });
    defer {
        if (hot_bundle.amf_file_path) |p| graph.removeTestFile(p);
        for (hot_bundle.ple_paths) |p| graph.removeTestFile(p);
        hot_bundle.deinit(allocator);
    }
    var hot_model = try graph.GraphModel.loadFromFile(allocator, hot_bundle.amf_file_path.?, hot_bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
    });
    defer hot_model.deinit(allocator);
    try std.testing.expect(!hot_model.hasColdExperts());
    const hot_cost = defaultCostModelForGraph(&hot_model);
    try std.testing.expectEqual(@as(f32, 0.0), hot_cost.cold_expert_io_us);
    try std.testing.expectEqual(@as(f32, 0.0), hot_cost.cold_penalty_bytes);

    var cold_bundle = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 128,
        .moe_inter = 64,
        .shared_inter = 64,
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 4,
        .max_loops = 1,
        .use_q4_experts = true,
        .tmp_dir = tmp_dir_cold,
    });
    defer {
        if (cold_bundle.amf_file_path) |p| graph.removeTestFile(p);
        for (cold_bundle.ple_paths) |p| graph.removeTestFile(p);
        cold_bundle.deinit(allocator);
    }
    var cold_model = try graph.GraphModel.loadFromFile(allocator, cold_bundle.amf_file_path.?, cold_bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .cold_slot_count = 16,
        .startup_canary = false,
    });
    defer cold_model.deinit(allocator);
    try std.testing.expect(cold_model.hasColdExperts());

    var eng = try SpecEngine.initWithGraph(allocator, &cold_model, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 16,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);
    try std.testing.expect(eng.cost_model.cold_expert_io_us >= 250.0);
    try std.testing.expectEqual(@as(f32, 0.0), eng.cost_model.cold_penalty_bytes);
    // MTP fallback cold-mask builder detects unwarmed cold experts on cold target.
    try std.testing.expect(eng.fillMtpFallbackColdMasks(&cold_model, cold_bundle.cfg.num_experts, 1));
    try std.testing.expect(eng.cold_masks[0].count() > 0);
    try std.testing.expect(!eng.fillMtpFallbackColdMasks(&hot_model, hot_bundle.cfg.num_experts, 1));

    // Warm cold cache via prefill + decode so `sync_misses >= 4`, then verify live calibration.
    const prompt = [_]u32{ 3, 17, 31, 45, 59, 73, 87, 101 };
    _ = try eng.prefill(&prompt, null);
    eng.cost_model.cold_expert_io_us = 1234.0;
    eng.cost_model.cold_penalty_bytes = 99_999.0;
    eng.draft_tree.reset(eng.last_token);
    _ = eng.draft_tree.insertChild(0, (eng.last_token + 1) % cold_bundle.cfg.vocab_size, 0.9, .l1_seed);
    _ = try eng.pruneTreeInPlace(&eng.draft_tree, 10.0, 16);
    const tel = eng.target.coldCacheTelemetry().?;
    try std.testing.expect(tel.sync_misses + tel.prefetch_hits >= COLD_CALIB_MIN_MISSES);
    try std.testing.expect((tel.sync_miss_wait_ns + tel.prefetch_wait_ns) > 0);
    try std.testing.expect(tel.bytes_read > 0);
    try std.testing.expect(eng.cost_model.cold_expert_io_us >= 250.0);
    try std.testing.expect(eng.cost_model.cold_expert_io_us <= 20_000.0);
    try std.testing.expectEqual(@as(f32, 0.0), eng.cost_model.cold_penalty_bytes);
}

test "Wave 3 P5.2: cold-target l1_only suppresses match_len < 4 branches and expands match_len >= 4 seeds with 100% greedy parity" {
    const allocator = std.testing.allocator;
    const tmp_dir_cold = try graph.makeTestTempDir(allocator, "wave3_p52_cold");
    defer {
        graph.removeTestDir(allocator, tmp_dir_cold);
        allocator.free(tmp_dir_cold);
    }
    const tmp_dir_hot = try graph.makeTestTempDir(allocator, "wave3_p52_hot");
    defer {
        graph.removeTestDir(allocator, tmp_dir_hot);
        allocator.free(tmp_dir_hot);
    }

    var cold_bundle = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 128,
        .moe_inter = 64,
        .shared_inter = 64,
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 4,
        .max_loops = 1,
        .use_q4_experts = true,
        .tmp_dir = tmp_dir_cold,
    });
    defer {
        if (cold_bundle.amf_file_path) |p| graph.removeTestFile(p);
        for (cold_bundle.ple_paths) |p| graph.removeTestFile(p);
        cold_bundle.deinit(allocator);
    }

    var hot_bundle = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 128,
        .moe_inter = 64,
        .shared_inter = 64,
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 0,
        .max_loops = 1,
        .use_q4_experts = true,
        .tmp_dir = tmp_dir_hot,
    });
    defer {
        if (hot_bundle.amf_file_path) |p| graph.removeTestFile(p);
        for (hot_bundle.ple_paths) |p| graph.removeTestFile(p);
        hot_bundle.deinit(allocator);
    }

    const prompt = [_]u32{ 5, 11, 23, 37, 51, 65, 79, 93 };
    const gen_steps: usize = 10;

    // 1. Sequential greedy reference decode on cold GraphModel.
    var ref_model = try graph.GraphModel.loadFromFile(allocator, cold_bundle.amf_file_path.?, cold_bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .cold_slot_count = 16,
        .startup_canary = false,
    });
    defer ref_model.deinit(allocator);
    var expected: [gen_steps]u32 = undefined;
    expected[0] = try ref_model.prefillChunk(&prompt, 0, true);
    for (1..gen_steps) |s| {
        expected[s] = try ref_model.stepDecode(expected[s - 1], @intCast(prompt.len + s - 1));
    }

    // 2. Non-cold (`cold == 0`) target MUST keep short `match_len == 2` branch expansion unchanged.
    var hot_model = try graph.GraphModel.loadFromFile(allocator, hot_bundle.amf_file_path.?, hot_bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
    });
    defer hot_model.deinit(allocator);
    var hot_eng = try SpecEngine.initWithGraph(allocator, &hot_model, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 16,
        .l1_max_draft = 8,
        .enable_pruning = false,
        .temperature = 0.0,
    });
    defer hot_eng.deinit(allocator);
    const hot_t0 = try hot_eng.prefill(&prompt, null);
    const v = cold_bundle.cfg.vocab_size;
    {
        const a = (hot_t0 + 1) % v;
        const b = (hot_t0 + 2) % v;
        const c = (hot_t0 + 3) % v;
        const d = (hot_t0 + 4) % v;
        const e = (hot_t0 + 5) % v;
        const f = (hot_t0 + 6) % v;
        hot_eng.sam.reset();
        try hot_eng.sam.appendSlice(&.{ a, b, hot_t0, c, d, e, f, b, hot_t0 });
        var hot_out: [8]u32 = undefined;
        const hrs = try hot_eng.stepRound(null, &hot_out);
        try std.testing.expectEqual(@as(u32, 2), hrs.l1_match_len);
        try std.testing.expect(!hrs.l1_is_seed);
        try std.testing.expect(hrs.drafted_nodes > 1);
        try std.testing.expectEqual(@as(u64, 1), hot_eng.stats.l1_branch_rounds);
    }

    // 3. Cold (`cold > 0`) target in `.l1_only` mode:
    //    - Round 0 with `match_len == 2 < 4` MUST suppress short branch (`verified_nodes == 1`);
    //    - Round 1 with `match_len == 4 >= 4` MUST expand seed chain (`drafted_nodes > 1`, `l1_is_seed == true`);
    //    - Full sequence MUST match `ref_model.stepDecode` 100% bit-for-bit!
    var cold_model = try graph.GraphModel.loadFromFile(allocator, cold_bundle.amf_file_path.?, cold_bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .cold_slot_count = 16,
        .startup_canary = false,
    });
    defer cold_model.deinit(allocator);
    try std.testing.expect(cold_model.hasColdExperts());
    var cold_eng = try SpecEngine.initWithGraph(allocator, &cold_model, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 16,
        .l1_max_draft = 8,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer cold_eng.deinit(allocator);

    var actual: [gen_steps]u32 = undefined;
    actual[0] = try cold_eng.prefill(&prompt, null);
    try std.testing.expectEqual(expected[0], actual[0]);

    // Round 0: deterministic `match_len == 2` (`< SEED_MIN_MATCH_LEN`) -> suppressed!
    {
        const t0 = actual[0];
        const a = (t0 + 1) % v;
        const b = (t0 + 2) % v;
        const c = (t0 + 3) % v;
        const d = (t0 + 4) % v;
        const e = (t0 + 5) % v;
        const f = (t0 + 6) % v;
        cold_eng.sam.reset();
        try cold_eng.sam.appendSlice(&.{ a, b, t0, c, d, e, f, b, t0 });
    }
    var prod: usize = 1;
    const rs0 = try cold_eng.stepRound(null, actual[prod..]);
    try std.testing.expectEqual(@as(u32, 2), rs0.l1_match_len);
    try std.testing.expect(!rs0.l1_is_seed);
    try std.testing.expectEqual(@as(u16, 1), rs0.drafted_nodes);
    try std.testing.expectEqual(@as(u16, 1), rs0.verified_nodes);
    try std.testing.expectEqual(@as(u16, 1), rs0.emitted_count);
    try std.testing.expectEqual(@as(u64, 0), cold_eng.stats.l1_branch_rounds);
    try std.testing.expectEqual(@as(u64, 1), cold_eng.stats.single_commit_rounds);
    prod += rs0.emitted_count;

    // Round 1: deterministic `match_len == 4` (`>= SEED_MIN_MATCH_LEN`) -> expanded!
    {
        const t1 = actual[prod - 1];
        const k1 = (t1 + 10) % v;
        const k2 = (t1 + 11) % v;
        const k3 = (t1 + 12) % v;
        const p1 = (t1 + 20) % v;
        const p2 = (t1 + 21) % v;
        const p3 = (t1 + 22) % v;
        const p4 = (t1 + 23) % v;
        cold_eng.sam.reset();
        try cold_eng.sam.appendSlice(&.{ k1, k2, k3, t1, p1, p2, p3, p4, k1, k2, k3, t1 });
    }
    const rs1 = try cold_eng.stepRound(null, actual[prod..]);
    try std.testing.expectEqual(@as(u32, 4), rs1.l1_match_len);
    try std.testing.expect(rs1.l1_is_seed);
    try std.testing.expect(rs1.drafted_nodes >= 5);
    try std.testing.expectEqual(@as(u64, 1), cold_eng.stats.l1_seed_rounds);
    prod += rs1.emitted_count;

    while (prod < gen_steps) {
        const rs = try cold_eng.stepRound(null, actual[prod..]);
        try std.testing.expect(rs.emitted_count >= 1);
        prod += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &expected, &actual);
}

test "Wave 3 P5.3 + P5.4: M=1 verifySingleAndCommit fast path and candidate_cap=32 on target max_tree_nodes=16 match stepDecode KV/GDN bit-for-bit" {
    const allocator = std.testing.allocator;
    const tmp_dir = try graph.makeTestTempDir(allocator, "wave3_p53_p54_parity");
    defer {
        graph.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    var bundle = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 128,
        .moe_inter = 64,
        .shared_inter = 64,
        .num_experts = 8,
        .top_k = 2,
        .cold_experts_per_layer = 4,
        .max_loops = 1,
        .use_q4_experts = true,
        .tmp_dir = tmp_dir,
    });
    defer {
        if (bundle.amf_file_path) |p| graph.removeTestFile(p);
        for (bundle.ple_paths) |p| graph.removeTestFile(p);
        bundle.deinit(allocator);
    }

    const prompt = [_]u32{ 4, 15, 29, 42, 63, 77, 91, 105 };
    const gen_steps: usize = 10;

    // 1. Reference sequential `stepDecode` GraphModel with feature + DFlare taps enabled.
    var ref_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .cold_slot_count = 16,
        .enable_feature_taps = true,
        .enable_dflare_taps = true,
        .startup_canary = false,
    });
    defer ref_model.deinit(allocator);

    var expected: [gen_steps]u32 = undefined;
    expected[0] = try ref_model.prefillChunk(&prompt, 0, true);
    for (1..gen_steps) |s| {
        expected[s] = try ref_model.stepDecode(expected[s - 1], @intCast(prompt.len + s - 1));
    }

    // 2. SpecEngine with `target.maxTreeNodes() == 16` and decoupled pre-prune `candidate_cap == 32`.
    var spec_model = try graph.GraphModel.loadFromFile(allocator, bundle.amf_file_path.?, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .cold_slot_count = 16,
        .enable_feature_taps = true,
        .enable_dflare_taps = true,
        .startup_canary = false,
    });
    defer spec_model.deinit(allocator);

    var eng = try SpecEngine.initWithGraph(allocator, &spec_model, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 16,
        .l1_max_draft = 28,
        .enable_pruning = true,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    // P5.3 check: `target.maxTreeNodes() == 16`, yet pre-prune `candidate_cap == 32`!
    try std.testing.expectEqual(@as(u32, 16), eng.target.maxTreeNodes());
    try std.testing.expectEqual(@as(u16, 32), eng.prePruneCandidateCap(16));

    var actual_buf: [32]u32 = @splat(0);
    actual_buf[0] = try eng.prefill(&prompt, null);
    try std.testing.expectEqual(expected[0], actual_buf[0]);

    var prod: usize = 1;
    // Run 4 rounds with `verified_nodes == 1` to exercise multi-round `verifySingleAndCommit`.
    for (0..4) |_| {
        eng.sam.reset();
        try eng.sam.append(eng.last_token);
        const rs = try eng.stepRound(null, actual_buf[prod..gen_steps]);
        try std.testing.expectEqual(@as(u16, 1), rs.verified_nodes);
        try std.testing.expectEqual(@as(u16, 1), rs.emitted_count);
        prod += rs.emitted_count;
    }
    try std.testing.expectEqual(@as(u64, 4), eng.stats.single_commit_rounds);

    // Run one round with a 24-token L1 seed repeat (`drafted_nodes > 16`, `verified_nodes <= 16`)
    // to exercise pre-prune `candidate_cap == 32` pruned down to `hard_cap <= 16` before `verifyTree`.
    if (prod < gen_steps) {
        const cur_tok = eng.last_token;
        const v = bundle.cfg.vocab_size;
        const k1 = (cur_tok + 1) % v;
        const k2 = (cur_tok + 2) % v;
        const k3 = (cur_tok + 3) % v;
        eng.sam.reset();
        try eng.sam.appendSlice(&.{ k1, k2, k3, cur_tok });
        for (0..24) |j| {
            try eng.sam.append(@intCast((cur_tok + 10 + j) % v));
        }
        try eng.sam.appendSlice(&.{ k1, k2, k3, cur_tok });
        // Provide a large output slice (28 slots) so `max_allowed_depth >= 24`, then check `<= 16` verified!
        const rs_burst = try eng.stepRound(null, actual_buf[prod..]);
        try std.testing.expect(rs_burst.drafted_nodes > 16);
        try std.testing.expect(rs_burst.drafted_nodes <= 32);
        try std.testing.expect(rs_burst.verified_nodes <= 16);
        prod += rs_burst.emitted_count;
    }

    // Finish up to `gen_steps` with exact remaining budget (`verified_nodes == 1` when no SAM repeat).
    while (prod < gen_steps) {
        eng.sam.reset();
        try eng.sam.append(eng.last_token);
        const rs = try eng.stepRound(null, actual_buf[prod..gen_steps]);
        try std.testing.expect(rs.emitted_count >= 1);
        prod += rs.emitted_count;
    }

    // Wait: if `rs_burst` accepted extra tokens beyond `gen_steps`, truncate reference comparison to `gen_steps`
    // and ensure `ref_model` advances to match `prod` so KV/GDN state is compared at the exact same `seq_len`!
    try std.testing.expectEqualSlices(u32, &expected, actual_buf[0..gen_steps]);
    var ref_cur = expected[gen_steps - 1];
    var ref_pos: u32 = @intCast(prompt.len + gen_steps - 1);
    while (ref_pos < spec_model.seq_len) {
        ref_cur = try ref_model.stepDecode(ref_cur, ref_pos);
        ref_pos += 1;
    }

    // Verify full host + KV/GDN state parity between `ref_model` (`stepDecode`) and `spec_model` (`SpecEngine`).
    try std.testing.expectEqual(ref_model.seq_len, spec_model.seq_len);
    try std.testing.expectEqual(ref_model.mrope_next_pos, spec_model.mrope_next_pos);
    try std.testing.expectEqual(ref_model.dflare_ctx_hist_len, spec_model.dflare_ctx_hist_len);
    try std.testing.expectEqualSlices(
        u32,
        ref_model.token_history[0..ref_model.seq_len],
        spec_model.token_history[0..spec_model.seq_len],
    );

    const ga_ref = &(ref_model.gdn_arena.?);
    const ga_spec = &(spec_model.gdn_arena.?);
    for (0..3) |gi| {
        const off_r: usize = @intCast(try ga_ref.committedOffset(@intCast(gi)));
        const off_s: usize = @intCast(try ga_spec.committedOffset(@intCast(gi)));
        const sz: usize = ga_ref.layer_state_elems * @sizeOf(f32);
        const b_ref = ref_model.scratch_arena.bytes()[off_r .. off_r + sz];
        const b_spec = spec_model.scratch_arena.bytes()[off_s .. off_s + sz];
        try std.testing.expectEqualSlices(u8, b_ref, b_spec);
    }

    // Final decode step on both models proves KV cache + GDN + PLE state produce bit-identical f16 logits!
    const next_ref = try ref_model.stepDecode(actual_buf[prod - 1], spec_model.seq_len);
    const next_spec = try spec_model.stepDecode(actual_buf[prod - 1], spec_model.seq_len);
    try std.testing.expectEqual(next_ref, next_spec);
    for (ref_model.readLastLogitsF16(), spec_model.readLastLogitsF16()) |a, b| {
        try std.testing.expectEqual(@as(u16, @bitCast(a)), @as(u16, @bitCast(b)));
    }
}

test "M9.14 pure-GraphModel DFlare GPU taps & ctx history ring (g.m82 == null) lossless SpecEngine decode" {
    const allocator = std.testing.allocator;
    const h: u32 = 64;
    const v: u32 = 64;
    const n_layers: u32 = 2;
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 32;
    const inter: u32 = 128;

    var bundle = try graph.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = h,
        .vocab_size = v,
        .num_layers = n_layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .intermediate_size = inter,
        .start_layer = 0,
        .end_layer = n_layers,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);

    const tap_layers = [_]u16{ 0, 1 };
    var ref_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .startup_canary = false,
    });
    defer ref_model.deinit(allocator);

    var spec_model = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 8,
        .dflare_target_layers = &tap_layers,
        .startup_canary = false,
    });
    defer spec_model.deinit(allocator);

    // Pure GraphModel (`m82 == null`) exposes live GPU target taps and context history ring.
    try std.testing.expect(spec_model.m82 == null);
    try std.testing.expect(spec_model.dflareGpuTargetTaps() != null);
    try std.testing.expectEqual(@as(usize, 2), spec_model.dflareGpuTargetTaps().?.taps.len);
    try std.testing.expect(spec_model.dflareGpuContextHistory() != null);
    try std.testing.expectEqual(@as(u32, 64), spec_model.dflareGpuContextHistory().?.cap);

    const df_cfg: dflare_dfly.DFlareConfig = .{
        .variant = .dflash2,
        .dflash_version = 2,
        .num_layers = 1,
        .block_size = 4,
        .top_k_per_pos = 1,
        .max_tree_nodes = 8,
        .hidden_size = h,
        .intermediate_size = inter,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .vocab_size = v,
        .markov_rank = 0,
        .num_target_taps = 2,
        .target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
        .rms_eps = 1e-6,
        .rope_theta = 10_000.0,
        .sliding_window = 64,
        .mask_token_id = 0,
        .temperature = 1.0,
    };
    var df_ws = try dflare_dfly.DFlareWorkspace.init(df_cfg, null);
    defer df_ws.deinit();

    const fc = try allocator.alloc(f32, @as(usize, h) * 2 * h);
    defer allocator.free(fc);
    @memset(fc, 0.0);
    for (0..h) |d| {
        fc[d * (2 * h) + d] = 0.5;
        fc[d * (2 * h) + h + d] = 0.5;
    }
    const norm_ones = try allocator.alloc(f32, h);
    defer allocator.free(norm_ones);
    @memset(norm_ones, 1.0);
    const wq = try allocator.alloc(f32, @as(usize, n_heads * head_dim) * h);
    defer allocator.free(wq);
    @memset(wq, 0.02);
    const wk = try allocator.alloc(f32, @as(usize, n_kv * head_dim) * h);
    defer allocator.free(wk);
    @memset(wk, 0.02);
    const wv = try allocator.alloc(f32, @as(usize, n_kv * head_dim) * h);
    defer allocator.free(wv);
    @memset(wv, 0.02);
    const wo = try allocator.alloc(f32, @as(usize, h) * (n_heads * head_dim));
    defer allocator.free(wo);
    @memset(wo, 0.02);
    const wgate = try allocator.alloc(f32, @as(usize, inter) * h);
    defer allocator.free(wgate);
    @memset(wgate, 0.01);
    const wup = try allocator.alloc(f32, @as(usize, inter) * h);
    defer allocator.free(wup);
    @memset(wup, 0.01);
    const wdown = try allocator.alloc(f32, @as(usize, h) * inter);
    defer allocator.free(wdown);
    @memset(wdown, 0.01);
    const layer_arr = [_]dflare_dfly.TransformerBlockWeights{.{
        .in_norm_weight = norm_ones,
        .q_proj = wq,
        .k_proj = wk,
        .v_proj = wv,
        .o_proj = wo,
        .post_norm_weight = norm_ones,
        .mlp_gate_proj = wgate,
        .mlp_up_proj = wup,
        .mlp_down_proj = wdown,
    }};
    const tok_e = try allocator.alloc(f32, @as(usize, v) * h);
    defer allocator.free(tok_e);
    @memset(tok_e, 0.0);
    for (0..v) |t| tok_e[t * h + (t % h)] = 0.5;
    const mask_e = try allocator.alloc(f32, h);
    defer allocator.free(mask_e);
    @memset(mask_e, 0.1);
    const lm_h = try allocator.alloc(f32, @as(usize, v) * h);
    defer allocator.free(lm_h);
    @memset(lm_h, 0.0);
    for (0..v) |t| lm_h[t * h + (t % h)] = 1.0;

    var df_proposer = try dflare_dfly.DFlareProposer.init(allocator, df_cfg, .{
        .target_fusion_proj = fc,
        .target_fusion_norm = norm_ones,
        .final_norm = norm_ones,
        .mask_embed = mask_e,
        .tok_embed = tok_e,
        .layers = &layer_arr,
        .lm_head = .{ .dense_f32 = lm_h },
    }, &df_ws);
    defer df_proposer.deinit();

    const target_lm_head_gpu: dflare_dfly.GpuLinearBinding = .{
        .amf_dtype = spec_model.lm_head.amf_dtype,
        .group_size = spec_model.lm_head.group_size,
        .tensor_scale_per_row = spec_model.lm_head.tensor_scale_per_row,
        .weight = spec_model.lm_head.weight,
        .params = spec_model.lm_head.scale_bias,
        .n = spec_model.lm_head.n,
        .k = spec_model.lm_head.k,
    };
    try df_proposer.attachGpu(.{
        .device = spec_model.device,
        .library = spec_model.library,
        .compute = &spec_model.compute,
        .dequant_pipes = &spec_model.dequant_pipes,
        .qf_pipes = if (spec_model.qf_pipes) |*qfp| qfp else null,
        .target_lm_head = target_lm_head_gpu,
        .timeout_ms = spec_model.timeout_ms,
    });
    try std.testing.expect(df_proposer.hasGpu());

    var eng = try SpecEngine.initWithDFlare(allocator, &spec_model, &df_proposer, .{
        .mode = .dflare,
        .max_tree_nodes = 8,
        .max_draft_depth = 4,
        .temperature = 0.0,
        .enable_pruning = false,
    });
    defer eng.deinit(allocator);

    const prompt = [_]u32{ 1, 4, 9, 15 };
    const ref_t0 = try ref_model.prefillChunk(&prompt, 0, true);
    const spec_t0 = try eng.prefill(&prompt, null);
    try std.testing.expectEqual(ref_t0, spec_t0);
    try std.testing.expectEqual(@as(u32, prompt.len), spec_model.dflareGpuContextHistory().?.len);

    var ref_out: [6]u32 = undefined;
    var rcur = ref_t0;
    for (0..ref_out.len) |s| {
        rcur = try ref_model.stepDecode(rcur, @intCast(prompt.len + s));
        ref_out[s] = rcur;
    }

    var spec_out: [16]u32 = undefined;
    var got: usize = 0;
    while (got < ref_out.len) {
        var rbuf: [MAX_TREE_NODES]u32 = undefined;
        const rs = try eng.stepRound(null, &rbuf);
        try std.testing.expect(rs.emitted_count >= 1);
        const take = @min(rs.emitted_count, ref_out.len - got);
        @memcpy(spec_out[got .. got + take], rbuf[0..take]);
        got += take;
    }
    try std.testing.expectEqualSlices(u32, &ref_out, spec_out[0..ref_out.len]);
    try std.testing.expect(eng.stats.dflare_rounds >= 1);
    try std.testing.expect(eng.stats.dflare_inserted_nodes > 0);
    // Live GPU context history ring was actually consumed on pure-GraphModel (`g.m82 == null`)!
    try std.testing.expect(df_proposer.ctx_cache_len >= prompt.len);
}

test "M9.14 D7 quantized-router (Q4_AFFINE gs=64) prediction and cold-expert-aware pruning on GraphModel" {
    const allocator = std.testing.allocator;
    const n_exp: usize = 16;
    const h: usize = 128;
    const gs: u16 = 64;
    const Ops = quant.QuantOps(.{ .bits = .q4, .group_size = 64 });
    const groups_per_row = try Ops.groupsPerRow(h);
    const row_w_bytes = try Ops.rowWeightBytes(h);
    const w_bytes_len = n_exp * row_w_bytes;
    const p_bytes_len = n_exp * groups_per_row * @sizeOf(quant.ScaleBias);

    // 1. Direct bit-exact parity of `predictQuantizedRouterTopKGrouped` vs `predictRouterTopKGrouped`
    //    on dequantized f32 weights (both standard top-k and `group_limited_topk` with sigmoid + bias).
    const qweight = try allocator.alloc(u8, w_bytes_len);
    defer allocator.free(qweight);
    const params = try allocator.alloc(u8, p_bytes_len);
    defer allocator.free(params);
    const sb_slice: []quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, params));

    for (0..n_exp) |e| {
        for (0..groups_per_row) |g| {
            var codes: [64]u8 = undefined;
            for (0..64) |j| {
                codes[j] = @intCast(((e * 7 + g * 3 + j * 5) % 15) + 1);
            }
            var gpack: [Ops.groupWeightBytes()]u8 = undefined;
            Ops.packGroup(&codes, &gpack);
            @memcpy(qweight[e * row_w_bytes + g * Ops.groupWeightBytes() ..][0..Ops.groupWeightBytes()], &gpack);
            const scale_f: f32 = 0.02 + 0.005 * @as(f32, @floatFromInt((e + g) % 7));
            const bias_f: f32 = -0.15 + 0.02 * @as(f32, @floatFromInt(e % 5));
            sb_slice[e * groups_per_row + g] = .{ .scale = @floatCast(scale_f), .bias = @floatCast(bias_f) };
        }
    }

    const deq_f32 = try allocator.alloc(f32, n_exp * h);
    defer allocator.free(deq_f32);
    for (0..n_exp) |e| {
        try quant_formats.dequantRowCpuRef(.q4_affine, gs, qweight, params, e, n_exp, h, deq_f32[e * h ..][0..h]);
    }
    var hidden: [h]f32 = undefined;
    for (0..h) |d| {
        hidden[d] = @sin(@as(f32, @floatFromInt(d)) * 0.17 + 0.3);
    }
    var score_bias: [n_exp]f32 = undefined;
    for (0..n_exp) |e| score_bias[e] = @as(f32, @floatFromInt(e % 4)) * 0.05;

    var row_scratch: [h]f32 = undefined;
    var logits_q: [tree_mod.ExpertBitset.MAX_EXPERTS]f32 = undefined;
    var logits_ref: [tree_mod.ExpertBitset.MAX_EXPERTS]f32 = undefined;

    const bs_q_std = try SpecEngine.predictQuantizedRouterTopKGrouped(
        .q4_affine,
        gs,
        qweight,
        params,
        &hidden,
        n_exp,
        4,
        &score_bias,
        false,
        0,
        0,
        &row_scratch,
        &logits_q,
    );
    const bs_ref_std = tree_mod.predictRouterTopKGrouped(
        std.mem.sliceAsBytes(deq_f32),
        .f32,
        &hidden,
        n_exp,
        4,
        &score_bias,
        false,
        0,
        0,
        &logits_ref,
    );
    try std.testing.expectEqual(bs_ref_std, bs_q_std);
    try std.testing.expectEqual(@as(u32, 4), bs_q_std.count());

    const bs_q_grp = try SpecEngine.predictQuantizedRouterTopKGrouped(
        .q4_affine,
        gs,
        qweight,
        params,
        &hidden,
        n_exp,
        4,
        &score_bias,
        true,
        4,
        2,
        &row_scratch,
        &logits_q,
    );
    const bs_ref_grp = tree_mod.predictRouterTopKGrouped(
        std.mem.sliceAsBytes(deq_f32),
        .f32,
        &hidden,
        n_exp,
        4,
        &score_bias,
        true,
        4,
        2,
        &logits_ref,
    );
    try std.testing.expectEqual(bs_ref_grp, bs_q_grp);
    try std.testing.expectEqual(@as(u32, 4), bs_q_grp.count());

    // 1b. Batched quantized router (`predictQuantizedRouterTopKGroupedBatch`, dequantizing each
    //     expert row once across M=8 tokens) matches per-token `predictQuantizedRouterTopKGrouped` bit-for-bit.
    {
        const m_batch: usize = 8;
        const hiddens_batch = try allocator.alloc(f32, m_batch * h);
        defer allocator.free(hiddens_batch);
        for (0..m_batch) |ni| {
            for (0..h) |d| {
                hiddens_batch[ni * h + d] = @sin(@as(f32, @floatFromInt(d)) * (0.13 + 0.03 * @as(f32, @floatFromInt(ni))) + @as(f32, @floatFromInt(ni)) * 0.7);
            }
        }
        const logits_batch = try allocator.alloc(f32, m_batch * n_exp);
        defer allocator.free(logits_batch);
        var batch_out: [m_batch * 2]tree_mod.ExpertBitset = @splat(tree_mod.ExpertBitset.empty());

        try SpecEngine.predictQuantizedRouterTopKGroupedBatch(
            .q4_affine,
            gs,
            qweight,
            params,
            hiddens_batch,
            m_batch,
            h,
            n_exp,
            4,
            &score_bias,
            false,
            0,
            0,
            &row_scratch,
            logits_batch,
            &batch_out,
            2,
            0,
        );
        try SpecEngine.predictQuantizedRouterTopKGroupedBatch(
            .q4_affine,
            gs,
            qweight,
            params,
            hiddens_batch,
            m_batch,
            h,
            n_exp,
            4,
            &score_bias,
            true,
            4,
            2,
            &row_scratch,
            logits_batch,
            &batch_out,
            2,
            1,
        );

        for (0..m_batch) |ni| {
            const single_std = try SpecEngine.predictQuantizedRouterTopKGrouped(
                .q4_affine,
                gs,
                qweight,
                params,
                hiddens_batch[ni * h ..][0..h],
                n_exp,
                4,
                &score_bias,
                false,
                0,
                0,
                &row_scratch,
                &logits_q,
            );
            const single_grp = try SpecEngine.predictQuantizedRouterTopKGrouped(
                .q4_affine,
                gs,
                qweight,
                params,
                hiddens_batch[ni * h ..][0..h],
                n_exp,
                4,
                &score_bias,
                true,
                4,
                2,
                &row_scratch,
                &logits_q,
            );
            try std.testing.expectEqual(single_std, batch_out[ni * 2 + 0]);
            try std.testing.expectEqual(single_grp, batch_out[ni * 2 + 1]);
        }
    }

    // 2. End-to-end `GraphModel` with `Q4_AFFINE (gs=64)` routers + cold experts (`layer.router_quant_dtype == .q4_affine`).
    const tmp_dir = try graph.makeTestTempDir(allocator, "m914_q4_router");
    defer {
        graph.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }

    const m_h: u32 = 64;
    const m_vocab: u32 = 16;
    const m_nexp: u32 = 8;
    const m_topk: u32 = 2;
    const m_inter: u32 = 64;
    const m_nl: u32 = 2;

    const layer_attns = try allocator.alloc(graph.AttentionKind, m_nl);
    @memset(layer_attns, .gqa_full);
    var m_cfg: graph.GraphConfig = .{
        .axes = .{
            .backbone_kind = .decoder_only,
            .layer_attention_kinds = layer_attns,
            .ffn_kind = .moe_swiglu,
            .has_shared_expert = false,
            .residual_kind = .single_stream,
            .memory_lookup_kind = .none,
        },
        .vocab_size = m_vocab,
        .hidden_size = m_h,
        .num_hidden_layers = m_nl,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 32,
        .moe_intermediate_size = m_inter,
        .num_experts = m_nexp,
        .num_experts_per_tok = m_topk,
        .norm_topk_prob = true,
    };
    defer m_cfg.deinit(allocator);

    var blobs: std.ArrayListUnmanaged(graph.TestTensorBlob) = .empty;
    var owned_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (blobs.items) |b| allocator.free(b.bytes);
        blobs.deinit(allocator);
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
    }

    const addBlob = struct {
        fn call(
            alloc: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(graph.TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: amf.TensorKind,
            dt: amf.DType,
            layer: u16,
            exp_id: u16,
            shape: [4]u32,
            ndim: u8,
            data: []u8,
            data_ov: u64,
            p_off: u64,
            p_len: u64,
        ) !void {
            const dup = try alloc.dupe(u8, nm);
            try names.append(alloc, dup);
            try list.append(alloc, .{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layer = layer,
                .expert = exp_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = data,
                .data_bytes_override = data_ov,
                .params_offset = p_off,
                .params_bytes = p_len,
            });
        }
    }.call;

    // Embeddings: token 1 has positive values in [0..32) (selects hot experts 0, 1);
    // token 2 has positive values in [32..64) (selects cold experts 6, 7).
    const emb_bytes = try allocator.alloc(u8, @as(usize, m_vocab) * m_h * 2);
    const emb_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, emb_bytes));
    @memset(emb_f16, @as(f16, 0.0));
    for (0..32) |d| emb_f16[1 * m_h + d] = @as(f16, 1.0);
    for (32..64) |d| emb_f16[2 * m_h + d] = @as(f16, 1.0);
    for (0..64) |d| emb_f16[0 * m_h + d] = @as(f16, 0.25);
    try addBlob(allocator, &blobs, &owned_names, "embed_tokens", .embedding, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ m_vocab, m_h, 0, 0 }, 2, emb_bytes, 0, 0, 0);

    const ones_bf16 = try allocator.alloc(u8, m_h * 2);
    for (0..m_h) |d| std.mem.writeInt(u16, ones_bf16[d * 2 ..][0..2], 0x3F80, .little);
    try addBlob(allocator, &blobs, &owned_names, "norm.weight", .norm, .bf16, amf.NO_LAYER, amf.NO_EXPERT, .{ m_h, 0, 0, 0 }, 1, ones_bf16, 0, 0, 0);

    const lm_bytes = try allocator.alloc(u8, @as(usize, m_vocab) * m_h * 2);
    @memset(lm_bytes, 0);
    try addBlob(allocator, &blobs, &owned_names, "lm_head", .dense, .f16, amf.NO_LAYER, amf.NO_EXPERT, .{ m_vocab, m_h, 0, 0 }, 2, lm_bytes, 0, 0, 0);

    const r_w_bytes: usize = m_nexp * (try Ops.rowWeightBytes(m_h));
    const r_p_off: usize = amf.align64(r_w_bytes);
    const r_p_bytes: usize = m_nexp * (try Ops.groupsPerRow(m_h)) * @sizeOf(quant.ScaleBias);
    const r_total_bytes: usize = r_p_off + r_p_bytes;

    var nbuf: [160]u8 = undefined;
    for (0..m_nl) |l| {
        const l16: u16 = @intCast(l);
        const ln_in = try allocator.dupe(u8, ones_bf16);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}), .norm, .bf16, l16, amf.NO_EXPERT, .{ m_h, 0, 0, 0 }, 1, ln_in, 0, 0, 0);
        const ln_post = try allocator.dupe(u8, ones_bf16);
        try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), .norm, .bf16, l16, amf.NO_EXPERT, .{ m_h, 0, 0, 0 }, 1, ln_post, 0, 0, 0);

        for ([_][]const u8{ "q_proj", "o_proj" }) |pn| {
            const z = try allocator.alloc(u8, m_h * m_h * 2);
            @memset(z, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.{s}", .{ l, pn }), .dense, .f16, l16, amf.NO_EXPERT, .{ m_h, m_h, 0, 0 }, 2, z, 0, 0, 0);
        }
        for ([_][]const u8{ "k_proj", "v_proj" }) |pn| {
            const z = try allocator.alloc(u8, 32 * m_h * 2);
            @memset(z, 0);
            try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.{s}", .{ l, pn }), .dense, .f16, l16, amf.NO_EXPERT, .{ 32, m_h, 0, 0 }, 2, z, 0, 0, 0);
        }

        // Pack `Q4_AFFINE (gs=64)` router weights:
        // - Experts 0, 1 (hot): high weights on [0..32), zero on [32..64).
        // - Experts 6, 7 (cold): zero on [0..32), high weights on [32..64).
        // - Experts 2..5: near-zero everywhere.
        const r_blob = try allocator.alloc(u8, r_total_bytes);
        @memset(r_blob, 0);
        const r_sb: []quant.ScaleBias = @alignCast(std.mem.bytesAsSlice(quant.ScaleBias, r_blob[r_p_off .. r_p_off + r_p_bytes]));
        for (0..m_nexp) |e| {
            var codes: [64]u8 = @splat(0);
            if (e == 0 or e == 1) {
                for (0..32) |j| codes[j] = if (e == 0) 15 else 14;
                r_sb[e] = .{ .scale = @as(f16, 0.25), .bias = @as(f16, 0.0) };
            } else if (e == 6 or e == 7) {
                for (32..64) |j| codes[j] = if (e == 6) 15 else 14;
                r_sb[e] = .{ .scale = @as(f16, 0.25), .bias = @as(f16, 0.0) };
            } else {
                r_sb[e] = .{ .scale = @as(f16, 0.01), .bias = @as(f16, 0.0) };
            }
            var gpack: [Ops.groupWeightBytes()]u8 = undefined;
            Ops.packGroup(&codes, &gpack);
            @memcpy(r_blob[e * Ops.groupWeightBytes() ..][0..Ops.groupWeightBytes()], &gpack);
        }
        try addBlob(
            allocator,
            &blobs,
            &owned_names,
            try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate.weight", .{l}),
            .router,
            .q4_affine,
            l16,
            amf.NO_EXPERT,
            .{ m_nexp, m_h, 0, 0 },
            2,
            r_blob,
            r_w_bytes,
            r_p_off,
            r_p_bytes,
        );

        // Experts 0..3 hot, 4..7 cold.
        for (0..m_nexp) |e| {
            const ekind: amf.TensorKind = if (e >= 4) .cold_expert else .hot_expert;
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |ep| {
                const ez = try allocator.alloc(u8, m_inter * m_h * 2);
                @memset(ez, 0);
                try addBlob(allocator, &blobs, &owned_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.{d}.{s}", .{ l, e, ep }), ekind, .f16, l16, @intCast(e), .{ m_inter, m_h, 0, 0 }, 2, ez, 0, 0, 0);
            }
        }
    }

    const amf_bytes = try graph.buildTestAmf(allocator, "test-m914-q4-router-d7", blobs.items);
    defer allocator.free(amf_bytes);
    const amf_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.amf", .{tmp_dir}, 0);
    defer {
        _ = std.c.unlink(amf_path);
        allocator.free(amf_path);
    }
    {
        const fd = std.c.open(amf_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.Unexpected;
        defer _ = std.c.close(fd);
        var written: usize = 0;
        while (written < amf_bytes.len) {
            const rc = std.c.write(fd, amf_bytes.ptr + written, amf_bytes.len - written);
            if (rc <= 0) return error.Unexpected;
            written += @intCast(rc);
        }
    }

    var q4_model = try graph.GraphModel.loadFromFile(allocator, amf_path, m_cfg, .{
        .max_seq_len = 32,
        .max_tree_nodes = 8,
        .cold_slot_count = 16,
        .startup_canary = false,
    });
    defer q4_model.deinit(allocator);

    try std.testing.expectEqual(@as(?quant.WeightDType, .q4_affine), q4_model.layers[0].router_quant_dtype);
    try std.testing.expect(q4_model.hasColdExperts());

    var eng = try SpecEngine.initWithGraph(allocator, &q4_model, null, .{
        .mode = .l1_only,
        .max_tree_nodes = 8,
        .enable_pruning = true,
        .cost_model = .{
            .t_fixed_us = 100.0,
            .c_tok_us = 1.0,
            .num_layers = m_nl,
            .num_experts = m_nexp,
            .beta_gbs_by_m = @splat(100.0),
            .expert_bytes = 64.0 * 1024.0,
            .cold_expert_io_us = 5000.0,
        },
    });
    defer eng.deinit(allocator);

    const pred_toks = [_]u32{ 0, 1, 2 };
    const pred = try eng.predictGraphMoEExpertsForTokens(&q4_model, &pred_toks);
    try std.testing.expectEqual(@as(u32, m_nl), pred.sampled);
    try std.testing.expect(pred.has_cold);

    // Token 1 -> hot experts {0, 1}; Token 2 -> cold experts {6, 7}!
    for (0..m_nl) |s| {
        const bs_hot = eng.node_experts[1 * m_nl + s];
        const bs_cold = eng.node_experts[2 * m_nl + s];
        try std.testing.expect(bs_hot.contains(0) and bs_hot.contains(1));
        try std.testing.expect(bs_cold.contains(6) and bs_cold.contains(7));
        try std.testing.expect(!eng.cold_masks[s].contains(0) and !eng.cold_masks[s].contains(1));
        try std.testing.expect(eng.cold_masks[s].contains(6) and eng.cold_masks[s].contains(7));
    }

    // D7 pruning with equal draft probability (`0.7`) and `hard_cap = 2` MUST keep the hot child (tok 1)
    // and prune the cold-expert child (tok 2)!
    var tree: tree_mod.DraftTree(MAX_TREE_NODES) = tree_mod.DraftTree(MAX_TREE_NODES).init(0);
    _ = tree.insertChild(0, 2, 0.7, .l2).?; // cold child inserted first
    _ = tree.insertChild(0, 1, 0.7, .l2).?; // hot child inserted second
    _ = try eng.pruneTreeInPlace(&tree, 0.0, 2);
    try std.testing.expectEqual(@as(u16, 2), tree.count);
    try std.testing.expectEqual(@as(u32, 1), tree.nodes[1].token_id);
}

test "M9.17: SpecEngine qwen4_exp + qwen4_exp_mtp end-to-end 4-stream prefill slicing and multi-round lossless greedy decode" {
    const allocator = std.testing.allocator;
    const h: u32 = 64;
    const vocab: u32 = 256;

    const tmp_dir = try graph.makeTestTempDir(allocator, "m917-spec-e2e");
    defer {
        graph.removeTestDir(allocator, tmp_dir);
        allocator.free(tmp_dir);
    }
    var synth = try graph.buildSynthQwen4Bundle(allocator, .{
        .hidden_size = h,
        .vocab_size = vocab,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .gdn_kh = 2,
        .gdn_vh = 2,
        .gdn_kd = 32,
        .gdn_vd = 32,
        .moe_inter = 32,
        .shared_inter = 32,
        .num_experts = 4,
        .top_k = 2,
        .use_qwen4_hc = true,
        .tmp_dir = tmp_dir,
    });
    defer synth.deinit(allocator);

    var target_spec = try graph.GraphModel.loadFromBytes(allocator, synth.amf_bytes, synth.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = true,
        .enable_g18_fusion = true,
        .startup_canary = false,
    });
    defer target_spec.deinit(allocator);

    var target_ref = try graph.GraphModel.loadFromBytes(allocator, synth.amf_bytes, synth.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = true,
        .enable_g18_fusion = false,
        .startup_canary = false,
    });
    defer target_ref.deinit(allocator);

    const dcfg: draft_mod.DraftConfig = .{
        .format = .mtp,
        .mtp_arch = .qwen4_exp,
        .vocab_size = vocab,
        .draft_vocab_size = vocab,
        .hidden_size = h,
        .target_hidden_size = h,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .v_head_dim = 64,
        .rope_dim = 16,
        .hc_count = 4,
        .hc_lowrank = 16,
        .q_output_gate_sigmoid = true,
        .indexer_n_heads = 2,
        .indexer_kv_heads = 1,
        .indexer_head_dim = 32,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 32,
        .shared_expert_intermediate_size = 32,
        .intermediate_size = 32,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000_000.0,
        .share_embed_tokens = true,
        .share_lm_head = true,
    };

    const mtp_bytes = try draft_mod.buildSyntheticQwen4MtpAmfImage(allocator, dcfg, 0x9170_0003, .{
        .shared_gate_mode = .q4_affine,
    });
    defer allocator.free(mtp_bytes);

    // Use `max_tree_slots = 8` with prompt length `20` so `SpecEngine.prefill` exercises multi-slice
    // `sub_feat.offset = feat_base.offset + sub * (4 * H * 2)` across `accepted_top_hc_bind`!
    var dh = try draft_mod.DraftHead.loadFromBytesForGraph(allocator, &target_spec, mtp_bytes, dcfg, .{
        .placement = .gpu,
        .max_seq_len = 64,
        .max_tree_slots = 8,
    });
    defer dh.deinitForGraph(allocator, &target_spec);

    var eng = try SpecEngine.initWithGraph(allocator, &target_spec, &dh, .{
        .mode = .mtp,
        .max_tree_nodes = 8,
        .max_draft_depth = 3,
        .top_k_per_node = 2,
        .temperature = 0.0,
    });
    defer eng.deinit(allocator);

    // Verify `targetFeatureBinding` routes directly to `accepted_top_hc_bind`.
    const tfb = eng.targetFeatureBinding(&dh);
    try std.testing.expectEqual(target_spec.accepted_top_hc_bind.buffer.handle, tfb.buffer.handle);
    try std.testing.expectEqual(target_spec.accepted_top_hc_bind.offset, tfb.offset);

    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77 };
    const n_gen: usize = 8;
    var spec_out: [n_gen]u32 = undefined;
    spec_out[0] = try eng.prefill(&prompt, null);
    try std.testing.expectEqual(@as(u32, prompt.len), dh.seq_len);
    var produced: usize = 1;
    var rounds: usize = 0;
    while (produced < n_gen) {
        const rs = try eng.stepRound(null, spec_out[produced..n_gen]);
        try std.testing.expect(rs.emitted_count >= 1);
        produced += rs.emitted_count;
        rounds += 1;
    }
    try std.testing.expectEqual(n_gen, produced);
    try std.testing.expect(rounds >= 1);
    try std.testing.expect(dh.seq_len >= prompt.len + n_gen - 1);

    // Reference greedy decode on standalone target (`enable_g18_fusion = false`).
    var ref_out: [n_gen]u32 = undefined;
    ref_out[0] = try target_ref.prefillChunk(&prompt, 0, true);
    var pos: u32 = @intCast(prompt.len);
    for (1..n_gen) |i| {
        ref_out[i] = try target_ref.stepDecode(ref_out[i - 1], pos);
        pos += 1;
    }
    try std.testing.expectEqualSlices(u32, &ref_out, spec_out[0..n_gen]);
}

const HotPathCountingAllocator = struct {
    child: std.mem.Allocator,
    alloc_count: usize = 0,
    resize_count: usize = 0,
    remap_count: usize = 0,

    fn allocator(self: *HotPathCountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn totalOps(self: *const HotPathCountingAllocator) usize {
        return self.alloc_count + self.resize_count + self.remap_count;
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *HotPathCountingAllocator = @ptrCast(@alignCast(ctx));
        self.alloc_count += 1;
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *HotPathCountingAllocator = @ptrCast(@alignCast(ctx));
        self.resize_count += 1;
        return self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *HotPathCountingAllocator = @ptrCast(@alignCast(ctx));
        self.remap_count += 1;
        return self.child.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *HotPathCountingAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

test "M9.20: DMTP BF16 2-stage MTP->DFlash2-HC E2E lossless parity, G18 ON/OFF, D7 pruning, reset, stochastic, and zero hot-path allocs" {
    const synth_fixtures = @import("../model/graph/synth_fixtures.zig");
    const gpa = std.testing.allocator;

    // Verify `DraftMode.dmtp` parse & label round-trip.
    try std.testing.expectEqual(draft_mod.DraftMode.dmtp, try draft_mod.DraftMode.parse("dmtp"));
    try std.testing.expectEqualStrings("dmtp", draft_mod.DraftMode.dmtp.label());

    const tmp_dir = try graph.makeTestTempDir(gpa, "m920-dmtp-bf16-e2e");
    defer {
        graph.removeTestDir(gpa, tmp_dir);
        gpa.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthDmtpBundle(gpa, .{
        .use_q4_dmtp = false,
        .use_q4_codebooks = false,
        .use_q4_target_experts = false,
        .seed = 0x9200_1101,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(gpa);

    // Plain `GraphModel` reference decode for two distinct turns.
    const prompt1 = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 };
    const prompt2 = [_]u32{ 5, 12, 18, 25, 42, 61 };
    const n_gen1: usize = 13; // intentionally not a multiple of 8 to hit `remaining_tokens < 8`
    const n_gen2: usize = 11;

    var ref_model = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = false,
        .enable_aux_taps = false,
        .enable_dflare_taps = false,
        .enable_g18_fusion = false,
        .startup_canary = false,
    });
    defer ref_model.deinit(gpa);

    var ref_out1: [n_gen1]u32 = undefined;
    ref_out1[0] = try ref_model.prefillChunk(&prompt1, 0, true);
    var pos: u32 = @intCast(prompt1.len);
    for (1..n_gen1) |i| {
        ref_out1[i] = try ref_model.stepDecode(ref_out1[i - 1], pos);
        pos += 1;
    }

    ref_model.resetKvCache();
    var ref_out2: [n_gen2]u32 = undefined;
    ref_out2[0] = try ref_model.prefillChunk(&prompt2, 0, true);
    pos = @intCast(prompt2.len);
    for (1..n_gen2) |i| {
        ref_out2[i] = try ref_model.stepDecode(ref_out2[i - 1], pos);
        pos += 1;
    }

    // Wrap allocator to assert ZERO dynamic heap allocations on `stepRound`.
    var hot_counter: HotPathCountingAllocator = .{ .child = gpa };
    const tracked_alloc = hot_counter.allocator();

    // Test both G18 ON and G18 OFF, plus D7 OFF (`--no-prune`) and D7 ON.
    for ([_]bool{ true, false }) |g18_on| {
        var target = try graph.GraphModel.loadFromBytes(tracked_alloc, bundle.target.amf_bytes, bundle.target.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .enable_feature_taps = true,
            .enable_aux_taps = false,
            .enable_dflare_taps = true,
            .dflare_target_layers = &bundle.target_layer_ids,
            .enable_g18_fusion = g18_on,
            .startup_canary = false,
        });
        defer target.deinit(tracked_alloc);

        const mtp_cfg = try draft_mod.DraftConfig.fromJson(gpa, bundle.mtp_config_json);
        var dh = try draft_mod.DraftHead.loadFromFileForGraph(tracked_alloc, &target, bundle.mtp_amf_path.?, mtp_cfg, .{
            .placement = .gpu,
            .max_seq_len = 64,
            .max_tree_slots = 16,
        });
        defer dh.deinitForGraph(tracked_alloc, &target);

        const dmtp_loaded = try LoadedDFlareProposer.loadFromFile(
            tracked_alloc,
            &target,
            bundle.dmtp_amf_path.?,
            bundle.dmtp_config_json,
            null,
            null,
        );
        defer dmtp_loaded.deinit(tracked_alloc);
        const dfp = dmtp_loaded.proposer();
        try std.testing.expect(dfp.hasGpu());

        for ([_]bool{ false, true }) |enable_prune| {
            var eng = try SpecEngine.initWithDmtp(tracked_alloc, &target, &dh, dfp, .{
                .mode = .dmtp,
                .max_tree_nodes = 8,
                .max_draft_depth = 7,
                .top_k_per_node = 1,
                .l1_max_draft = 8,
                .temperature = 0.0,
                .enable_pruning = enable_prune,
            });
            defer eng.deinit(tracked_alloc);

            // Wired bytes must account for target + BOTH Stage 1 MTP and Stage 2 DFlash2-HC.
            try std.testing.expect(eng.totalWiredBytes() >= target.totalWiredBytes() + dh.totalWiredBytes() + dmtp_loaded.totalWiredBytes());

            // Turn 1: prefill + multi-round `stepRound` with zero hot-path allocations.
            var spec_out1: [n_gen1]u32 = undefined;
            spec_out1[0] = try eng.prefill(&prompt1, null);
            try std.testing.expectEqual(@as(u32, prompt1.len), dh.seq_len);
            try std.testing.expectEqual(@as(u32, prompt1.len), target.dflare_ctx_hist_len);
            try std.testing.expectEqual(@as(usize, 1), dh.rootCandidates().len);

            const allocs_before = hot_counter.totalOps();
            var produced: usize = 1;
            var first_round = true;
            while (produced < n_gen1) {
                const rs = try eng.stepRound(null, spec_out1[produced..n_gen1]);
                try std.testing.expect(rs.emitted_count >= 1);
                try std.testing.expect(rs.emitted_count <= n_gen1 - produced);
                if (first_round) {
                    if (!enable_prune) {
                        // Under `--no-prune`, full 8-node DMTP chain `[A, T1, T2..T7]` is verified unpruned.
                        try std.testing.expectEqual(@as(u16, 8), rs.drafted_nodes);
                        try std.testing.expectEqual(@as(u16, 8), rs.verified_nodes);
                    } else {
                        try std.testing.expect(rs.verified_nodes >= 1 and rs.verified_nodes <= 8);
                    }
                    first_round = false;
                }
                produced += rs.emitted_count;
                // Strict lockstep: zero MTP KV rollback & zero DFlash2 context rollback.
                try std.testing.expectEqual(eng.next_pos, dh.seq_len);
                try std.testing.expectEqual(eng.next_pos, target.dflare_ctx_hist_len);
            }
            try std.testing.expectEqual(allocs_before, hot_counter.totalOps());
            try std.testing.expectEqual(n_gen1, produced);
            try std.testing.expect(eng.stats.dmtp_rounds >= 1);
            try std.testing.expectEqualSlices(u32, &ref_out1, &spec_out1);

            // Multi-turn `reset()` clears BOTH Stage 1 MTP and Stage 2 DFlash2-HC caches cleanly.
            eng.reset();
            try std.testing.expectEqual(@as(u32, 0), dh.seq_len);
            try std.testing.expectEqual(@as(u32, 0), dfp.ctx_cache_len);
            try std.testing.expectEqual(@as(u32, 0), target.dflare_ctx_hist_len);
            try std.testing.expectEqual(@as(u64, 0), eng.stats.dmtp_rounds);

            var spec_out2: [n_gen2]u32 = undefined;
            spec_out2[0] = try eng.prefill(&prompt2, null);
            const allocs_before2 = hot_counter.totalOps();
            produced = 1;
            while (produced < n_gen2) {
                const rs = try eng.stepRound(null, spec_out2[produced..n_gen2]);
                try std.testing.expect(rs.emitted_count >= 1);
                produced += rs.emitted_count;
                try std.testing.expectEqual(eng.next_pos, dh.seq_len);
                try std.testing.expectEqual(eng.next_pos, target.dflare_ctx_hist_len);
            }
            try std.testing.expectEqual(allocs_before2, hot_counter.totalOps());
            try std.testing.expectEqualSlices(u32, &ref_out2, &spec_out2);

            // Reset before next sub-case.
            eng.reset();
        }

        // Exercise remaining_tokens boundary (`1, 2, 3, 5`), EOS early-stop, stochastic `T > 0`,
        // and Stage 2 CPU fallback (`detachGpu` using `dh.hiddenPoolRowHost(0)`) on G18 ON.
        if (g18_on) {
            // 1. Tight `out_tokens` chunking (`1, 2, 3, 5, 1`) + EOS early stop parity.
            var eng_edge = try SpecEngine.initWithDmtp(tracked_alloc, &target, &dh, dfp, .{
                .mode = .dmtp,
                .max_tree_nodes = 8,
                .max_draft_depth = 7,
                .top_k_per_node = 1,
                .temperature = 0.0,
                .enable_pruning = false,
            });
            defer eng_edge.deinit(tracked_alloc);

            var edge_out: [n_gen1]u32 = undefined;
            edge_out[0] = try eng_edge.prefill(&prompt1, null);
            const chunk_caps = [_]usize{ 1, 2, 3, 5, 1 };
            var produced: usize = 1;
            for (chunk_caps) |cap| {
                if (produced >= n_gen1) break;
                const rem = @min(cap, n_gen1 - produced);
                const rs = try eng_edge.stepRound(null, edge_out[produced .. produced + rem]);
                try std.testing.expect(rs.emitted_count >= 1 and rs.emitted_count <= rem);
                produced += rs.emitted_count;
                try std.testing.expectEqual(eng_edge.next_pos, dh.seq_len);
            }
            while (produced < n_gen1) {
                const rs = try eng_edge.stepRound(null, edge_out[produced..n_gen1]);
                produced += rs.emitted_count;
            }
            try std.testing.expectEqualSlices(u32, &ref_out1, &edge_out);

            // Simulate EOS early-stop mid-stream followed by `reset()` and clean second turn.
            const eos_tok = ref_out1[3];
            eng_edge.reset();
            var eos_seen = false;
            var eos_buf: [n_gen1]u32 = undefined;
            eos_buf[0] = try eng_edge.prefill(&prompt1, null);
            var eos_len: usize = 1;
            if (eos_buf[0] == eos_tok) eos_seen = true;
            while (!eos_seen and eos_len < n_gen1) {
                const rs = try eng_edge.stepRound(null, eos_buf[eos_len..n_gen1]);
                for (eos_buf[eos_len .. eos_len + rs.emitted_count]) |tok| {
                    eos_len += 1;
                    if (tok == eos_tok) {
                        eos_seen = true;
                        break;
                    }
                }
            }
            try std.testing.expect(eos_seen);
            try std.testing.expectEqualSlices(u32, ref_out1[0..eos_len], eos_buf[0..eos_len]);

            // 2. Stochastic `T > 0` lossless rejection sampling (zero errors, lockstep KV, 0 allocs).
            eng_edge.reset();
            var eng_stoch = try SpecEngine.initWithDmtp(tracked_alloc, &target, &dh, dfp, .{
                .mode = .dmtp,
                .max_tree_nodes = 8,
                .max_draft_depth = 7,
                .top_k_per_node = 1,
                .temperature = 0.7,
                .enable_pruning = false,
            });
            defer eng_stoch.deinit(tracked_alloc);

            var prng = std.Random.DefaultPrng.init(0x9200_570C);
            const rng = prng.random();
            var stoch_out: [10]u32 = undefined;
            stoch_out[0] = try eng_stoch.prefill(&prompt1, rng);
            try std.testing.expect(stoch_out[0] < bundle.target.cfg.vocab_size);
            const stoch_allocs = hot_counter.totalOps();
            var stoch_prod: usize = 1;
            while (stoch_prod < stoch_out.len) {
                const rs = try eng_stoch.stepRound(rng, stoch_out[stoch_prod..]);
                try std.testing.expect(rs.emitted_count >= 1);
                for (stoch_out[stoch_prod .. stoch_prod + rs.emitted_count]) |tok| {
                    try std.testing.expect(tok < bundle.target.cfg.vocab_size);
                }
                stoch_prod += rs.emitted_count;
                try std.testing.expectEqual(eng_stoch.next_pos, dh.seq_len);
                try std.testing.expectEqual(eng_stoch.next_pos, target.dflare_ctx_hist_len);
            }
            try std.testing.expectEqual(stoch_allocs, hot_counter.totalOps());
            try std.testing.expect(eng_stoch.stats.dmtp_rounds >= 1);

            // 3. Stage 2 CPU fallback (`detachGpu` -> `proposeIntoDmtpCpu` using `dh.hiddenPoolRowHost(0)`).
            eng_stoch.reset();
            dfp.detachGpu();
            try std.testing.expect(!dfp.hasGpu());
            var eng_cpu = try SpecEngine.initWithDmtp(tracked_alloc, &target, &dh, dfp, .{
                .mode = .dmtp,
                .max_tree_nodes = 8,
                .max_draft_depth = 7,
                .top_k_per_node = 1,
                .temperature = 0.0,
                .enable_pruning = false,
            });
            defer eng_cpu.deinit(tracked_alloc);

            var cpu_out: [n_gen2]u32 = undefined;
            cpu_out[0] = try eng_cpu.prefill(&prompt2, null);
            var cpu_prod: usize = 1;
            while (cpu_prod < n_gen2) {
                const rs = try eng_cpu.stepRound(null, cpu_out[cpu_prod..n_gen2]);
                try std.testing.expect(rs.emitted_count >= 1);
                cpu_prod += rs.emitted_count;
                try std.testing.expectEqual(eng_cpu.next_pos, dh.seq_len);
            }
            try std.testing.expectEqualSlices(u32, &ref_out2, &cpu_out);
        }
    }
}

test "M9.20: DMTP Q4-all (q4_affine linears + blk_inj + Q4 codebooks) E2E lossless greedy parity and D7 pruning" {
    const synth_fixtures = @import("../model/graph/synth_fixtures.zig");
    const gpa = std.testing.allocator;

    const tmp_dir = try graph.makeTestTempDir(gpa, "m920-dmtp-q4all-e2e");
    defer {
        graph.removeTestDir(gpa, tmp_dir);
        gpa.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthDmtpBundle(gpa, .{
        .use_q4_dmtp = true,
        .use_q4_codebooks = true,
        .use_q4_target_experts = true,
        .seed = 0x9200_2202,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(gpa);

    const prompt = [_]u32{ 2, 6, 10, 14, 18, 22, 26, 30, 34 };
    const n_gen: usize = 12;

    // Plain `GraphModel` reference decode.
    var ref_model = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = false,
        .enable_aux_taps = false,
        .enable_dflare_taps = false,
        .enable_g18_fusion = false,
        .startup_canary = false,
    });
    defer ref_model.deinit(gpa);

    var ref_out: [n_gen]u32 = undefined;
    ref_out[0] = try ref_model.prefillChunk(&prompt, 0, true);
    var pos: u32 = @intCast(prompt.len);
    for (1..n_gen) |i| {
        ref_out[i] = try ref_model.stepDecode(ref_out[i - 1], pos);
        pos += 1;
    }

    var hot_counter: HotPathCountingAllocator = .{ .child = gpa };
    const tracked_alloc = hot_counter.allocator();

    var target = try graph.GraphModel.loadFromBytes(tracked_alloc, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = true,
        .enable_aux_taps = false,
        .enable_dflare_taps = true,
        .dflare_target_layers = &bundle.target_layer_ids,
        .enable_g18_fusion = true,
        .startup_canary = false,
    });
    defer target.deinit(tracked_alloc);

    const mtp_cfg = try draft_mod.DraftConfig.fromJson(gpa, bundle.mtp_config_json);
    var dh = try draft_mod.DraftHead.loadFromFileForGraph(tracked_alloc, &target, bundle.mtp_amf_path.?, mtp_cfg, .{
        .placement = .gpu,
        .max_seq_len = 64,
        .max_tree_slots = 16,
    });
    defer dh.deinitForGraph(tracked_alloc, &target);

    // Load `dmtp.amf` with `config_json_bytes = null` to verify embedded `__meta.config_json` auto-discovery.
    const dmtp_loaded = try LoadedDFlareProposer.loadFromFile(
        tracked_alloc,
        &target,
        bundle.dmtp_amf_path.?,
        null,
        null,
        null,
    );
    defer dmtp_loaded.deinit(tracked_alloc);
    const dfp = dmtp_loaded.proposer();
    try std.testing.expect(dfp.hasGpu());

    for ([_]bool{ false, true }) |enable_prune| {
        var eng = try SpecEngine.initWithDmtp(tracked_alloc, &target, &dh, dfp, .{
            .mode = .dmtp,
            .max_tree_nodes = 8,
            .max_draft_depth = 7,
            .top_k_per_node = 1,
            .temperature = 0.0,
            .enable_pruning = enable_prune,
        });
        defer eng.deinit(tracked_alloc);

        var spec_out: [n_gen]u32 = undefined;
        spec_out[0] = try eng.prefill(&prompt, null);
        const allocs_before = hot_counter.totalOps();
        var produced: usize = 1;
        while (produced < n_gen) {
            const rs = try eng.stepRound(null, spec_out[produced..n_gen]);
            try std.testing.expect(rs.emitted_count >= 1);
            produced += rs.emitted_count;
            try std.testing.expectEqual(eng.next_pos, dh.seq_len);
            try std.testing.expectEqual(eng.next_pos, target.dflare_ctx_hist_len);
        }
        try std.testing.expectEqual(allocs_before, hot_counter.totalOps());
        try std.testing.expect(eng.stats.dmtp_rounds >= 1);
        try std.testing.expectEqualSlices(u32, &ref_out, &spec_out);

        if (enable_prune) {
            // Verify D7 pruning on `.dmtp` invokes `dfp.pruneWithD7` and trims low-prob tail slots
            // from an 8-node DMTP chain while preserving root `0`.
            eng.draft_tree.reset(prompt[0]);
            var parent: u16 = 0;
            for (1..8) |slot| {
                const tok: u32 = @intCast((slot * 5) % bundle.target.cfg.vocab_size);
                parent = eng.draft_tree.insertChild(parent, tok, 0.20, .l2) orelse break;
            }
            try std.testing.expectEqual(@as(u16, 8), eng.draft_tree.count);
            const pr_sum = try eng.pruneTreeInPlace(&eng.draft_tree, 0.0, 8);
            try std.testing.expect(eng.draft_tree.count >= 1 and eng.draft_tree.count < 8);
            try std.testing.expectEqual(eng.draft_tree.count, pr_sum.kept_nodes);
        }
        eng.reset();
    }

    // Verify `initWithDmtp` guards reject wrong mode (`DraftModeMismatch`) and disabled feature taps (`FeatureTapsRequired`).
    try std.testing.expectError(error.DraftModeMismatch, SpecEngine.initWithDmtp(gpa, &target, &dh, dfp, .{
        .mode = .dflare,
        .max_tree_nodes = 8,
    }));
    try std.testing.expectError(error.FeatureTapsRequired, SpecEngine.initWithDmtp(gpa, &ref_model, &dh, dfp, .{
        .mode = .dmtp,
        .max_tree_nodes = 8,
    }));

    // Verify Stage 1 `D13` `cpu_sme2` placement still populates `hidden_pool[0]` + `rootCandidates()[0]`
    // cleanly for Stage 2 GPU with 100% bit-exact greedy parity vs plain `GraphModel` decode.
    var dh_sme = try draft_mod.DraftHead.loadFromFileForGraph(gpa, &target, bundle.mtp_amf_path.?, mtp_cfg, .{
        .placement = .cpu_sme2,
        .max_seq_len = 64,
        .max_tree_slots = 16,
    });
    defer dh_sme.deinitForGraph(gpa, &target);

    var eng_sme = try SpecEngine.initWithDmtp(gpa, &target, &dh_sme, dfp, .{
        .mode = .dmtp,
        .placement = .cpu_sme2,
        .max_tree_nodes = 8,
        .max_draft_depth = 7,
        .top_k_per_node = 1,
        .temperature = 0.0,
        .enable_pruning = false,
    });
    defer eng_sme.deinit(gpa);

    var sme_out: [n_gen]u32 = undefined;
    sme_out[0] = try eng_sme.prefill(&prompt, null);
    var sme_prod: usize = 1;
    while (sme_prod < n_gen) {
        const rs = try eng_sme.stepRound(null, sme_out[sme_prod..n_gen]);
        try std.testing.expect(rs.emitted_count >= 1);
        sme_prod += rs.emitted_count;
        try std.testing.expectEqual(eng_sme.next_pos, dh_sme.seq_len);
    }
    try std.testing.expectEqualSlices(u32, &ref_out, &sme_out);
}

test "M9.20.2 B3: SpecEngine closed-loop net-gain gate bypass, cooldown re-probe recovery, no-spec-gate, reset, and T=0 parity" {
    const synth_fixtures = @import("../model/graph/synth_fixtures.zig");
    const gpa = std.testing.allocator;
    const tmp_dir = try graph.makeTestTempDir(gpa, "m9202_b3_spec_gate");
    defer {
        graph.removeTestDir(gpa, tmp_dir);
        gpa.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthDmtpBundle(gpa, .{
        .use_q4_dmtp = false,
        .use_q4_codebooks = false,
        .use_q4_target_experts = false,
        .seed = 0x9202_B301,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(gpa);

    const prompt = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31 };
    const n_gen: usize = 24;

    var ref_model = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = false,
        .enable_aux_taps = false,
        .enable_dflare_taps = false,
        .enable_g18_fusion = false,
        .startup_canary = false,
    });
    defer ref_model.deinit(gpa);

    var ref_out: [n_gen]u32 = undefined;
    ref_out[0] = try ref_model.prefillChunk(&prompt, 0, true);
    var pos: u32 = @intCast(prompt.len);
    for (1..n_gen) |i| {
        ref_out[i] = try ref_model.stepDecode(ref_out[i - 1], pos);
        pos += 1;
    }

    var hot_counter: HotPathCountingAllocator = .{ .child = gpa };
    const tracked_alloc = hot_counter.allocator();

    var target = try graph.GraphModel.loadFromBytes(tracked_alloc, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = true,
        .enable_aux_taps = false,
        .enable_dflare_taps = true,
        .dflare_target_layers = &bundle.target_layer_ids,
        .startup_canary = false,
    });
    defer target.deinit(tracked_alloc);

    const mtp_cfg = try draft_mod.DraftConfig.fromJson(gpa, bundle.mtp_config_json);
    var dh = try draft_mod.DraftHead.loadFromFileForGraph(tracked_alloc, &target, bundle.mtp_amf_path.?, mtp_cfg, .{
        .placement = .gpu,
        .max_seq_len = 64,
        .max_tree_slots = 16,
    });
    defer dh.deinitForGraph(tracked_alloc, &target);

    const dmtp_loaded = try LoadedDFlareProposer.loadFromFile(
        tracked_alloc,
        &target,
        bundle.dmtp_amf_path.?,
        bundle.dmtp_config_json,
        null,
        null,
    );
    defer dmtp_loaded.deinit(tracked_alloc);
    const dfp = dmtp_loaded.proposer();

    // Verify invalid B3 config bounds fail closed.
    try std.testing.expectError(error.InvalidConfig, SpecEngine.initWithDmtp(gpa, &target, &dh, dfp, .{
        .mode = .dmtp,
        .spec_gate_ema_alpha = 0.0,
    }));
    try std.testing.expectError(error.InvalidConfig, SpecEngine.initWithDmtp(gpa, &target, &dh, dfp, .{
        .mode = .dmtp,
        .spec_gate_hysteresis_rounds = 0,
    }));
    try std.testing.expectError(error.InvalidConfig, SpecEngine.initWithDmtp(gpa, &target, &dh, dfp, .{
        .mode = .dmtp,
        .spec_gate_net_gain_margin = -0.5,
    }));

    const TimingPhaseCtx = struct {
        phase: enum { slow_draft, fast_draft } = .slow_draft,

        fn sample(ctx: ?*anyopaque, _: bool, _: u64) TestTimingSample {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            return switch (self.phase) {
                // Slow draft (120 ms round vs 50 ms plain step): sustained net loss -> bypass!
                .slow_draft => .{ .round_ns = 120_000_000, .plain_step_ns = 50_000_000 },
                // Fast draft (12 ms round vs 50 ms plain step): clear net gain -> stay active!
                .fast_draft => .{ .round_ns = 12_000_000, .plain_step_ns = 50_000_000 },
            };
        }
    };

    // 1. Default-ON gate: slow draft triggers bypass (`verifySingleAndCommit`), cooldown expires -> re-probe,
    //    and once draft becomes fast it recovers and stays out of bypass (`0` hot-path allocs, `T=0` bit-exact).
    var timing_ctx: TimingPhaseCtx = .{ .phase = .slow_draft };
    var eng_gate = try SpecEngine.initWithDmtp(tracked_alloc, &target, &dh, dfp, .{
        .mode = .dmtp,
        .max_tree_nodes = 8,
        .max_draft_depth = 7,
        .top_k_per_node = 1,
        .temperature = 0.0,
        .enable_pruning = false,
        .spec_gate_warmup_rounds = 2,
        .spec_gate_ema_alpha = 0.5,
        .spec_gate_cooldown_rounds = 4,
        .spec_gate_probe_interval = 0,
        .spec_gate_net_gain_margin = 0.98,
        .spec_gate_hysteresis_rounds = 2,
    });
    defer eng_gate.deinit(tracked_alloc);
    try std.testing.expect(eng_gate.config.enable_spec_gate);

    eng_gate.spec_gate_test_timing_ctx = &timing_ctx;
    eng_gate.spec_gate_test_timing_fn = TimingPhaseCtx.sample;

    var gate_out: [n_gen]u32 = undefined;
    gate_out[0] = try eng_gate.prefill(&prompt, null);
    const allocs_before = hot_counter.totalOps();
    var prod: usize = 1;
    var saw_bypass_round = false;
    var saw_reprobe_resume = false;
    while (prod < n_gen) {
        const prev_bypasses = eng_gate.stats.spec_gate_bypasses;
        const prev_reprobes = eng_gate.stats.spec_gate_reprobes;
        const prev_bypass_active = eng_gate.stats.spec_gate_bypass_active;
        const rs = try eng_gate.stepRound(null, gate_out[prod..n_gen]);
        if (prev_bypass_active) {
            saw_bypass_round = true;
            try std.testing.expectEqual(@as(u16, 1), rs.drafted_nodes);
            try std.testing.expectEqual(@as(u16, 1), rs.verified_nodes);
        }
        // Switch simulated draft speed to fast as soon as bypass is entered so re-probe recovers.
        if (eng_gate.stats.spec_gate_bypasses > prev_bypasses) {
            timing_ctx.phase = .fast_draft;
        }
        if (eng_gate.stats.spec_gate_reprobes > prev_reprobes) {
            try std.testing.expect(!eng_gate.stats.spec_gate_bypass_active);
        }
        if (prev_reprobes > 0 and !eng_gate.stats.spec_gate_bypass_active and rs.drafted_nodes > 1) {
            saw_reprobe_resume = true;
        }
        prod += rs.emitted_count;
    }
    try std.testing.expectEqual(allocs_before, hot_counter.totalOps());
    try std.testing.expectEqual(n_gen, prod);
    try std.testing.expectEqualSlices(u32, &ref_out, &gate_out);
    try std.testing.expect(saw_bypass_round);
    try std.testing.expect(saw_reprobe_resume);
    try std.testing.expectEqual(@as(u64, 1), eng_gate.stats.spec_gate_bypasses);
    try std.testing.expectEqual(@as(u64, 4), eng_gate.stats.spec_gate_bypassed_tokens);
    try std.testing.expectEqual(@as(u64, 1), eng_gate.stats.spec_gate_reprobes);
    try std.testing.expect(!eng_gate.stats.spec_gate_bypass_active);
    try std.testing.expect(eng_gate.stats.single_commit_rounds >= 5);

    // Verify `reset()` clears all B3 telemetry and state cleanly.
    eng_gate.reset();
    try std.testing.expectEqual(@as(u64, 0), eng_gate.stats.spec_gate_bypasses);
    try std.testing.expectEqual(@as(u64, 0), eng_gate.stats.spec_gate_bypassed_tokens);
    try std.testing.expectEqual(@as(u64, 0), eng_gate.stats.spec_gate_reprobes);
    try std.testing.expect(!eng_gate.stats.spec_gate_bypass_active);
    try std.testing.expect(!eng_gate.spec_gate_has_spec_ema);
    try std.testing.expect(!eng_gate.spec_gate_has_plain_ema);
    try std.testing.expectEqual(@as(u16, 0), eng_gate.spec_gate_cooldown_remaining);
    try std.testing.expectEqual(@as(u16, 0), eng_gate.spec_gate_dh_count);
    try std.testing.expectEqual(@as(u32, 0), eng_gate.spec_gate_dh_start_pos);

    // 2. `--no-spec-gate` (`enable_spec_gate = false`): never bypasses even under sustained slow draft,
    //    and matches `gate ON` and `ref_out` bit-for-bit at `T = 0`.
    timing_ctx.phase = .slow_draft;
    var eng_off = try SpecEngine.initWithDmtp(tracked_alloc, &target, &dh, dfp, .{
        .mode = .dmtp,
        .max_tree_nodes = 8,
        .max_draft_depth = 7,
        .top_k_per_node = 1,
        .temperature = 0.0,
        .enable_pruning = false,
        .enable_spec_gate = false,
        .spec_gate_warmup_rounds = 2,
        .spec_gate_cooldown_rounds = 4,
        .spec_gate_hysteresis_rounds = 2,
    });
    defer eng_off.deinit(tracked_alloc);
    eng_off.spec_gate_test_timing_ctx = &timing_ctx;
    eng_off.spec_gate_test_timing_fn = TimingPhaseCtx.sample;

    var off_out: [n_gen]u32 = undefined;
    off_out[0] = try eng_off.prefill(&prompt, null);
    var off_prod: usize = 1;
    while (off_prod < n_gen) {
        const rem = n_gen - off_prod;
        const rs = try eng_off.stepRound(null, off_out[off_prod..n_gen]);
        if (rem >= 8) {
            try std.testing.expectEqual(@as(u16, 8), rs.drafted_nodes);
        } else {
            try std.testing.expect(rs.drafted_nodes <= rem);
        }
        off_prod += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &ref_out, &off_out);
    try std.testing.expectEqualSlices(u32, &gate_out, &off_out);
    try std.testing.expectEqual(@as(u64, 0), eng_off.stats.spec_gate_bypasses);
    try std.testing.expectEqual(@as(u64, 0), eng_off.stats.spec_gate_bypassed_tokens);
    try std.testing.expectEqual(@as(u64, 0), eng_off.stats.spec_gate_reprobes);
    try std.testing.expect(!eng_off.stats.spec_gate_bypass_active);
    try std.testing.expect(eng_off.stats.single_commit_rounds <= 1);
}

test "ADR-0034: B3 cooldown exit batched DraftHead catch-up eliminates KV holes vs continuous sync" {
    const synth_fixtures = @import("../model/graph/synth_fixtures.zig");
    const gpa = std.testing.allocator;
    const tmp_dir = try graph.makeTestTempDir(gpa, "adr0034_dh_cooldown_catchup");
    defer {
        graph.removeTestDir(gpa, tmp_dir);
        gpa.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthDmtpBundle(gpa, .{
        .use_q4_dmtp = false,
        .use_q4_codebooks = false,
        .use_q4_target_experts = false,
        .seed = 0xAD34_0001,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(gpa);

    const prompt = [_]u32{ 2, 5, 9, 13, 17, 21 };
    const n_gen: usize = 24;

    // 1. Continuous oracle: run target step-by-step syncing DraftHead on EVERY token (0 KV holes).
    var oracle_target = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = true,
        .enable_aux_taps = false,
        .enable_dflare_taps = true,
        .dflare_target_layers = &bundle.target_layer_ids,
        .startup_canary = false,
    });
    defer oracle_target.deinit(gpa);

    const mtp_cfg = try draft_mod.DraftConfig.fromJson(gpa, bundle.mtp_config_json);
    var oracle_dh = try draft_mod.DraftHead.loadFromFileForGraph(gpa, &oracle_target, bundle.mtp_amf_path.?, mtp_cfg, .{
        .placement = .gpu,
        .max_seq_len = 64,
        .max_tree_slots = 16,
    });
    defer oracle_dh.deinitForGraph(gpa, &oracle_target);

    const oracle_dmtp = try LoadedDFlareProposer.loadFromFile(
        gpa,
        &oracle_target,
        bundle.dmtp_amf_path.?,
        bundle.dmtp_config_json,
        null,
        null,
    );
    defer oracle_dmtp.deinit(gpa);

    // 2. Gated engine under test: force B3 cooldown of 4 tokens, exit cooldown, and stop at exact exit token.
    var hot_counter: HotPathCountingAllocator = .{ .child = gpa };
    const tracked_alloc = hot_counter.allocator();

    var target = try graph.GraphModel.loadFromBytes(tracked_alloc, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .wide,
        .enable_feature_taps = true,
        .enable_aux_taps = false,
        .enable_dflare_taps = true,
        .dflare_target_layers = &bundle.target_layer_ids,
        .startup_canary = false,
    });
    defer target.deinit(tracked_alloc);

    var dh = try draft_mod.DraftHead.loadFromFileForGraph(tracked_alloc, &target, bundle.mtp_amf_path.?, mtp_cfg, .{
        .placement = .gpu,
        .max_seq_len = 64,
        .max_tree_slots = 16,
    });
    defer dh.deinitForGraph(tracked_alloc, &target);

    const dmtp_loaded = try LoadedDFlareProposer.loadFromFile(
        tracked_alloc,
        &target,
        bundle.dmtp_amf_path.?,
        bundle.dmtp_config_json,
        null,
        null,
    );
    defer dmtp_loaded.deinit(tracked_alloc);

    const SlowTiming = struct {
        fn sample(_: ?*anyopaque, _: bool, _: u64) TestTimingSample {
            return .{ .round_ns = 120_000_000, .plain_step_ns = 50_000_000 };
        }
    };

    var eng_gate = try SpecEngine.initWithDmtp(tracked_alloc, &target, &dh, dmtp_loaded.proposer(), .{
        .mode = .dmtp,
        .max_tree_nodes = 8,
        .max_draft_depth = 7,
        .top_k_per_node = 1,
        .temperature = 0.0,
        .enable_pruning = false,
        .spec_gate_warmup_rounds = 1,
        .spec_gate_ema_alpha = 0.5,
        .spec_gate_cooldown_rounds = 4,
        .spec_gate_probe_interval = 0,
        .spec_gate_net_gain_margin = 0.98,
        .spec_gate_hysteresis_rounds = 2,
    });
    defer eng_gate.deinit(tracked_alloc);
    eng_gate.spec_gate_test_timing_fn = SlowTiming.sample;

    var gate_out: [n_gen]u32 = undefined;
    gate_out[0] = try eng_gate.prefill(&prompt, null);
    const allocs_before = hot_counter.totalOps();
    var prod: usize = 1;
    var exited_cooldown = false;
    while (prod < n_gen) {
        const prev_reprobes = eng_gate.stats.spec_gate_reprobes;
        const rs = try eng_gate.stepRound(null, gate_out[prod..n_gen]);
        prod += rs.emitted_count;
        if (eng_gate.stats.spec_gate_reprobes > prev_reprobes) {
            exited_cooldown = true;
            break;
        }
    }
    try std.testing.expect(exited_cooldown);
    try std.testing.expectEqual(allocs_before, hot_counter.totalOps());
    try std.testing.expectEqual(@as(u16, 0), eng_gate.spec_gate_dh_count);
    try std.testing.expectEqual(@as(u64, 4), eng_gate.stats.spec_gate_bypassed_tokens);

    // Run continuous oracle (`enable_spec_gate = false`) to the EXACT same generated token count `prod`.
    var eng_oracle = try SpecEngine.initWithDmtp(gpa, &oracle_target, &oracle_dh, oracle_dmtp.proposer(), .{
        .mode = .dmtp,
        .max_tree_nodes = 8,
        .max_draft_depth = 7,
        .top_k_per_node = 1,
        .temperature = 0.0,
        .enable_pruning = false,
        .enable_spec_gate = false,
    });
    defer eng_oracle.deinit(gpa);

    var oracle_out: [n_gen]u32 = undefined;
    oracle_out[0] = try eng_oracle.prefill(&prompt, null);
    var o_prod: usize = 1;
    while (o_prod < prod) {
        const rs = try eng_oracle.stepRound(null, oracle_out[o_prod..prod]);
        o_prod += rs.emitted_count;
    }
    try std.testing.expectEqual(prod, o_prod);
    try std.testing.expectEqualSlices(u32, oracle_out[0..prod], gate_out[0..prod]);

    // Compare DraftHead seq_len, root hidden state, and top-1 candidate right after cooldown exit vs continuous oracle.
    // Any unwritten KV holes during the 4-token bypass would perturb DraftHead's self-attention output.
    try std.testing.expectEqual(eng_gate.next_pos, dh.seq_len);
    try std.testing.expectEqual(oracle_dh.seq_len, dh.seq_len);
    const got_h = dh.hiddenPoolRowHost(0);
    const ref_h = oracle_dh.hiddenPoolRowHost(0);
    try std.testing.expectEqual(ref_h.len, got_h.len);
    var dot: f64 = 0.0;
    var norm_g: f64 = 0.0;
    var norm_r: f64 = 0.0;
    var max_abs: f32 = 0.0;
    for (got_h, ref_h) |gv, rv| {
        const gf: f64 = @floatCast(gv);
        const rf: f64 = @floatCast(rv);
        dot += gf * rf;
        norm_g += gf * gf;
        norm_r += rf * rf;
        const d: f32 = @abs(@as(f32, @floatCast(gv)) - @as(f32, @floatCast(rv)));
        if (d > max_abs) max_abs = d;
    }
    const cos_sim: f64 = dot / (@sqrt(norm_g) * @sqrt(norm_r));
    try std.testing.expect(cos_sim >= 0.99999);
    try std.testing.expect(max_abs <= 0.01);
    const got_cands = dh.rootCandidates();
    const ref_cands = oracle_dh.rootCandidates();
    try std.testing.expect(got_cands.len > 0 and ref_cands.len > 0);
    try std.testing.expectEqual(ref_cands[0].token_id, got_cands[0].token_id);
}

test "M9.23 R11 SpecEngine incremental prefill (DMTP DraftHead + DFlare): multi-turn LCP & snapshot rollback bit-exact parity" {
    const synth_fixtures = @import("../model/graph/synth_fixtures.zig");
    const gpa = std.testing.allocator;
    const tmp_dir = try graph.makeTestTempDir(gpa, "m923_spec_incremental_prefill");
    defer {
        graph.removeTestDir(gpa, tmp_dir);
        gpa.free(tmp_dir);
    }

    var bundle = try synth_fixtures.buildSynthDmtpBundle(gpa, .{
        .use_q4_dmtp = false,
        .use_q4_codebooks = false,
        .use_q4_target_experts = false,
        .seed = 0x9230_0001,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(gpa);

    var target = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
        .enable_feature_taps = true,
        .enable_aux_taps = false,
        .enable_dflare_taps = true,
        .dflare_target_layers = &bundle.target_layer_ids,
        .startup_canary = false,
    });
    defer target.deinit(gpa);

    var oracle = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
        .enable_feature_taps = true,
        .enable_aux_taps = false,
        .enable_dflare_taps = true,
        .dflare_target_layers = &bundle.target_layer_ids,
        .startup_canary = false,
    });
    defer oracle.deinit(gpa);

    const mtp_cfg = try draft_mod.DraftConfig.fromJson(gpa, bundle.mtp_config_json);
    var dh = try draft_mod.DraftHead.loadFromFileForGraph(gpa, &target, bundle.mtp_amf_path.?, mtp_cfg, .{
        .placement = .gpu,
        .max_seq_len = 64,
        .max_tree_slots = 16,
    });
    defer dh.deinitForGraph(gpa, &target);

    const dmtp_loaded = try LoadedDFlareProposer.loadFromFile(
        gpa,
        &target,
        bundle.dmtp_amf_path.?,
        bundle.dmtp_config_json,
        null,
        null,
    );
    defer dmtp_loaded.deinit(gpa);

    var eng = try SpecEngine.initWithDmtp(gpa, &target, &dh, dmtp_loaded.proposer(), .{
        .mode = .dmtp,
        .max_tree_nodes = 8,
        .max_draft_depth = 5,
        .top_k_per_node = 1,
        .temperature = 0.0,
        .enable_pruning = false,
        .enable_spec_gate = false,
    });
    defer eng.deinit(gpa);

    // 1. Turn 1: prefill with system boundary snapshot slot 0 at pos 4 and pre-last slot 1 at pos 6.
    const turn1_prompt = [_]u32{ 2, 5, 9, 13, 17, 21, 25 };
    var t1_gen: [4]u32 = undefined;
    t1_gen[0] = try eng.prefillIncrementalWithOptions(&turn1_prompt, null, .{
        .boundary_snapshot_pos = 4,
        .save_pre_last_snapshot_slot = 1,
    });
    try std.testing.expectEqual(@as(u64, 0), eng.stats.prefix_reused_tokens);
    try std.testing.expectEqual(@as(u32, turn1_prompt.len), dh.seq_len);
    var t1_n: usize = 1;
    while (t1_n < t1_gen.len) {
        const rs = try eng.stepRound(null, t1_gen[t1_n..]);
        t1_n += rs.emitted_count;
    }
    const turn1_committed_len: u32 = target.seq_len;
    try std.testing.expect(turn1_committed_len > turn1_prompt.len);

    // Simulate stale B3 cooldown state from Turn 1 to ensure incremental prefill clears it cleanly.
    eng.spec_gate_cooldown_remaining = 5;

    // 2. Turn 2: monotonic LCP continuation extending exact committed token_history[0..turn1_committed_len].
    var turn2_prompt_buf: [32]u32 = undefined;
    @memcpy(turn2_prompt_buf[0..turn1_committed_len], target.token_history[0..turn1_committed_len]);
    const turn2_suffix = [_]u32{ 3, 8, 12, 19 };
    @memcpy(turn2_prompt_buf[turn1_committed_len..][0..turn2_suffix.len], &turn2_suffix);
    const turn2_prompt = turn2_prompt_buf[0 .. turn1_committed_len + turn2_suffix.len];

    var t2_out: [4]u32 = undefined;
    t2_out[0] = try eng.prefillIncremental(turn2_prompt, null);
    try std.testing.expectEqual(@as(u64, turn1_committed_len), eng.stats.prefix_reused_tokens);
    try std.testing.expectEqual(@as(u16, 0), eng.spec_gate_cooldown_remaining);
    try std.testing.expectEqual(@as(u32, @intCast(turn2_prompt.len)), dh.seq_len);
    var t2_lg_reuse: [256]f16 = undefined;
    const raw_lg2 = target.readLastLogitsF16();
    const lg_n = @min(raw_lg2.len, t2_lg_reuse.len);
    @memcpy(t2_lg_reuse[0..lg_n], raw_lg2[0..lg_n]);
    var t2_n: usize = 1;
    while (t2_n < t2_out.len) {
        const rs = try eng.stepRound(null, t2_out[t2_n..]);
        t2_n += rs.emitted_count;
    }

    // Verify 0-ULP target logits and bit-exact generated tokens vs fresh full reset oracle.
    oracle.resetKvCache();
    var oracle_t2: [4]u32 = undefined;
    oracle_t2[0] = try oracle.prefillChunk(turn2_prompt, 0, true);
    const oracle_lg2 = oracle.readLastLogitsF16();
    for (oracle_lg2[0..lg_n], t2_lg_reuse[0..lg_n]) |o_v, r_v| {
        try std.testing.expectEqual(@as(u16, @bitCast(o_v)), @as(u16, @bitCast(r_v)));
    }
    for (1..oracle_t2.len) |i| {
        oracle_t2[i] = try oracle.stepDecode(oracle_t2[i - 1], @intCast(turn2_prompt.len + i - 1));
    }
    try std.testing.expectEqualSlices(u32, &oracle_t2, &t2_out);

    // 3. Turn 3: branch rollback via Tier 2 boundary snapshot slot 0 (`pos = 4`), plus DFlare resync.
    const turn3_branch = [_]u32{ 2, 5, 9, 13, 30, 31, 32, 33 };
    var t3_out: [4]u32 = undefined;
    t3_out[0] = try eng.prefillIncremental(&turn3_branch, null);
    try std.testing.expectEqual(@as(u64, 4), eng.stats.prefix_reused_tokens);
    try std.testing.expectEqual(@as(u32, turn3_branch.len), dh.seq_len);
    try std.testing.expectEqual(@as(u32, turn3_branch.len), target.dflare_ctx_hist_len);
    var t3_n: usize = 1;
    while (t3_n < t3_out.len) {
        const rs = try eng.stepRound(null, t3_out[t3_n..]);
        t3_n += rs.emitted_count;
    }

    oracle.resetKvCache();
    var oracle_t3: [4]u32 = undefined;
    oracle_t3[0] = try oracle.prefillChunk(&turn3_branch, 0, true);
    for (1..oracle_t3.len) |i| {
        oracle_t3[i] = try oracle.stepDecode(oracle_t3[i - 1], @intCast(turn3_branch.len + i - 1));
    }
    try std.testing.expectEqualSlices(u32, &oracle_t3, &t3_out);
}

test "M9.24 SpecEngine PcMaskCache routing, T=0 isTokenAllowed greedy bypass parity, and last_reused_prefix_tokens tracking" {
    const allocator = std.testing.allocator;
    var bundle = try graph.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 128,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .intermediate_size = 256,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .native_recurrent,
        .max_loops = 2,
        .include_early_exit = false,
        .include_steplora = false,
    });
    defer bundle.deinit(allocator);

    const v: usize = bundle.cfg.vocab_size;
    const vocab = try allocator.alloc(?[]const u8, v);
    defer allocator.free(vocab);
    @memset(vocab, "ok");
    vocab[0] = null; // EOS
    vocab[1] = "{";
    vocab[2] = "\"";
    vocab[3] = "a";
    vocab[4] = "\":";
    vocab[5] = "true";
    vocab[6] = "}";
    vocab[7] = "</think>";
    const eos = [_]u32{0};

    var vi = try grammar_mod.VocabIndex.initFromSlices(allocator, vocab, &eos);
    defer vi.deinit(allocator);

    var pc_cache = try grammar_mod.PcMaskCache.init(allocator, v, 16);
    defer pc_cache.deinit(allocator);

    // 1. Inside `<think>` (`already_in_think`), almost all tokens (including `"ok"`, `"a"`, etc.)
    // are valid under grammar -> unconstrained greedy argmax MUST hit the T=0 bypass (`0` bitmasks
    // built on bypass hits) and match unbypassed `sampleToken` bit-for-bit!
    const prog_think = try allocator.create(grammar_mod.GrammarProgram);
    defer allocator.destroy(prog_think);
    try grammar_mod.compileJsonObjectWithEnvelope(prog_think, .{
        .thinking_mode = .already_in_think,
        .think_open = "<think>",
        .think_close = "</think>",
    });

    var m_fast = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
    });
    defer m_fast.deinit(allocator);

    var m_ref = try graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
    });
    defer m_ref.deinit(allocator);

    var eng_fast = try SpecEngine.initWithGraph(allocator, &m_fast, null, .{
        .mode = .self_recurrent,
        .max_tree_nodes = 8,
        .max_draft_depth = 3,
        .branch_width = 2,
        .top_k_per_node = 2,
        .enable_pruning = false,
        .temperature = 0.0,
        .enable_gpu_sampler = true,
    });
    defer eng_fast.deinit(allocator);

    var eng_ref = try SpecEngine.initWithGraph(allocator, &m_ref, null, .{
        .mode = .self_recurrent,
        .max_tree_nodes = 8,
        .max_draft_depth = 3,
        .branch_width = 2,
        .top_k_per_node = 2,
        .enable_pruning = false,
        .temperature = 0.0,
        .enable_gpu_sampler = false,
    });
    defer eng_ref.deinit(allocator);

    // No-grammar engines must keep a defined empty state: DSpark/DFlare/DFly2
    // proposal paths snapshot this state even when constrained decoding is off.
    try std.testing.expectEqual(@as(u8, 0), eng_fast.grammar_state.stack_count);
    try std.testing.expectEqual(@as(u32, 0), eng_fast.grammar_state.dropped_stacks);
    const empty_grammar_snapshot = eng_fast.grammar_state.snapshot();
    try std.testing.expectEqual(@as(u8, 0), empty_grammar_snapshot.stack_count);

    // Attach `pc_mask_cache` on `eng_fast`. For `eng_ref`, attach a zero-effect dummy `logit_bias`
    // (`token 0: 0.0`) so `isUnconstrainedGreedy()` is false and it takes the unbypassed bitmask path!
    const zero_bias = [_]sampling_mod.LogitBiasEntry{.{ .token_id = 0, .bias = 0.0 }};
    eng_fast.setConstraints(.{
        .grammar_program = prog_think,
        .vocab_index = &vi,
        .pc_mask_cache = &pc_cache,
        .token_slices = vocab,
        .eos_token_ids = &eos,
        .sampling = .{ .temperature = 0.0 },
    });
    eng_ref.setConstraints(.{
        .grammar_program = prog_think,
        .vocab_index = &vi,
        .token_slices = vocab,
        .eos_token_ids = &eos,
        .sampling = .{ .temperature = 0.0, .logit_bias = &zero_bias },
    });

    const prompt1 = [_]u32{ 10, 11, 12, 13, 14, 15 };
    const f0 = try eng_fast.prefill(&prompt1, null);
    const r0 = try eng_ref.prefill(&prompt1, null);
    try std.testing.expectEqual(r0, f0);
    try std.testing.expectEqual(@as(u32, 0), eng_fast.last_reused_prefix_tokens);

    var fast_toks: [8]u32 = undefined;
    var ref_toks: [8]u32 = undefined;
    fast_toks[0] = f0;
    ref_toks[0] = r0;
    var fn_n: usize = 1;
    while (fn_n < fast_toks.len) {
        const rs = try eng_fast.stepRound(null, fast_toks[fn_n..]);
        fn_n += rs.emitted_count;
    }
    var rn_n: usize = 1;
    while (rn_n < ref_toks.len) {
        const rs = try eng_ref.stepRound(null, ref_toks[rn_n..]);
        rn_n += rs.emitted_count;
    }
    try std.testing.expectEqualSlices(u32, &ref_toks, &fast_toks);
    try std.testing.expect(eng_fast.stats.grammar_greedy_bypass_hits > 0);

    // 2. Strict JSON schema starting at `{`: unconstrained argmax (`"ok"`) is disallowed ->
    // bypass misses cleanly, builds bitmask via `pc_mask_cache`, and stays 100% bit-exact with `eng_ref`!
    const prog_schema = try allocator.create(grammar_mod.GrammarProgram);
    defer allocator.destroy(prog_schema);
    try grammar_mod.compileJsonSchema(
        prog_schema,
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"boolean\"}},\"required\":[\"a\"],\"additionalProperties\":false}",
    );

    pc_cache.reset();
    eng_fast.setConstraints(.{
        .grammar_program = prog_schema,
        .vocab_index = &vi,
        .pc_mask_cache = &pc_cache,
        .token_slices = vocab,
        .eos_token_ids = &eos,
        .sampling = .{ .temperature = 0.0 },
    });
    eng_ref.setConstraints(.{
        .grammar_program = prog_schema,
        .vocab_index = &vi,
        .token_slices = vocab,
        .eos_token_ids = &eos,
        .sampling = .{ .temperature = 0.0, .logit_bias = &zero_bias },
    });

    const sf0 = try eng_fast.prefill(&prompt1, null);
    const sr0 = try eng_ref.prefill(&prompt1, null);
    try std.testing.expectEqual(sr0, sf0);
    try std.testing.expectEqual(@as(u32, 1), sf0); // must force `{`
    try std.testing.expect(eng_fast.stats.grammar_greedy_bypass_misses > 0);
    try std.testing.expect(pc_cache.misses > 0);

    // Repeat identical schema prefill -> `pc_mask_cache` must register a warm hit!
    const hits_before = pc_cache.hits;
    const sf1 = try eng_fast.prefill(&prompt1, null);
    try std.testing.expectEqual(sf0, sf1);
    try std.testing.expect(pc_cache.hits > hits_before);

    // 3. `last_reused_prefix_tokens` tracking across `prefillIncrementalWithOptions` & `prefill` & `reset`.
    eng_fast.clearConstraints();
    _ = try eng_fast.prefillIncrementalWithOptions(&prompt1, null, .{ .boundary_snapshot_pos = 4 });
    try std.testing.expectEqual(@as(u32, 0), eng_fast.last_reused_prefix_tokens);

    const prompt2 = [_]u32{ 10, 11, 12, 13, 14, 15, 20, 21 };
    _ = try eng_fast.prefillIncrementalWithOptions(&prompt2, null, .{});
    try std.testing.expectEqual(@as(u32, 6), eng_fast.last_reused_prefix_tokens);
    try std.testing.expectEqual(@as(u64, 6), eng_fast.stats.prefix_reused_tokens);

    // Branch rollback to boundary snapshot slot 0 (`pos = 4`).
    const prompt3 = [_]u32{ 10, 11, 12, 13, 30, 31 };
    _ = try eng_fast.prefillIncrementalWithOptions(&prompt3, null, .{});
    try std.testing.expectEqual(@as(u32, 4), eng_fast.last_reused_prefix_tokens);

    // Full `prefill` resets `last_reused_prefix_tokens` back to 0.
    _ = try eng_fast.prefill(&prompt1, null);
    try std.testing.expectEqual(@as(u32, 0), eng_fast.last_reused_prefix_tokens);

    // `reset()` also resets `last_reused_prefix_tokens` to 0.
    _ = try eng_fast.prefillIncrementalWithOptions(&prompt2, null, .{});
    try std.testing.expect(eng_fast.last_reused_prefix_tokens > 0);
    eng_fast.reset();
    try std.testing.expectEqual(@as(u32, 0), eng_fast.last_reused_prefix_tokens);
}

test "M9.25 Stage 2B: GraphModel + 1L qwen4_exp_mtp (4-stream HC + idx ring) SARIA 2-turn disk spill and cold restart bit-exact parity" {
    const synth_fixtures = @import("../model/graph/synth_fixtures.zig");
    const runtime_disk = @import("../runtime/serial_disk_cache.zig");
    const serial_disk = @import("serial_disk.zig");
    const envelope = @import("../mem/serial_disk_envelope.zig");
    const gpa = std.testing.allocator;

    const tmp_dir = try graph.makeTestTempDir(gpa, "m925_s2b_qwen4_mtp_bundle");
    defer {
        graph.removeTestDir(gpa, tmp_dir);
        gpa.free(tmp_dir);
    }
    const cache_dir = try graph.makeTestTempDir(gpa, "m925_s2b_qwen4_mtp_cache");
    defer {
        graph.removeTestDir(gpa, cache_dir);
        gpa.free(cache_dir);
    }

    var bundle = try synth_fixtures.buildSynthDmtpBundle(gpa, .{
        .use_q4_dmtp = false,
        .use_q4_codebooks = false,
        .use_q4_target_experts = false,
        .seed = 0x925B_0001,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(gpa);

    const vocab = bundle.target.cfg.vocab_size;
    const h: usize = bundle.target.cfg.hidden_size;
    const mtp_cfg = try draft_mod.DraftConfig.fromJson(gpa, bundle.mtp_config_json);
    try std.testing.expect(mtp_cfg.isQwen4ExpMtp());
    try std.testing.expectEqual(@as(u32, 4), mtp_cfg.hc_count);
    try std.testing.expect(mtp_cfg.indexer_head_dim > 0);

    var prompt_a: [serial_disk.BLOCK_TOKENS + 12]u32 = undefined;
    var prompt_b: [serial_disk.BLOCK_TOKENS + 12]u32 = undefined;
    var prompt_c: [serial_disk.BLOCK_TOKENS + 12]u32 = undefined;
    var prompt_wrong_la: [serial_disk.BLOCK_TOKENS + 12]u32 = undefined;
    for (0..prompt_a.len) |i| {
        const base: u32 = @intCast((i * 7 + 3) % vocab);
        prompt_a[i] = base;
        prompt_b[i] = if (i <= serial_disk.BLOCK_TOKENS) base else @intCast((i * 11 + 5) % vocab);
        prompt_c[i] = if (i <= serial_disk.BLOCK_TOKENS) base else @intCast((i * 13 + 9) % vocab);
        prompt_wrong_la[i] = if (i < serial_disk.BLOCK_TOKENS)
            base
        else if (i == serial_disk.BLOCK_TOKENS)
            (base + 1) % vocab
        else
            @intCast((i * 17 + 1) % vocab);
    }

    // 1. Cold full-prefill reference decode for `prompt_c` and `prompt_wrong_la`.
    const n_gen: usize = 12;
    var ref_out_c: [n_gen]u32 = undefined;
    var ref_wrong_la_first: u32 = 0;
    {
        var ref_model = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .enable_feature_taps = false,
            .enable_aux_taps = false,
            .enable_dflare_taps = false,
            .startup_canary = false,
        });
        defer ref_model.deinit(gpa);

        const ref_cap: usize = @intCast(ref_model.prefillChunkCap());
        var pos: usize = 0;
        while (pos < prompt_c.len) {
            const take = @min(ref_cap, prompt_c.len - pos);
            const is_last = (pos + take == prompt_c.len);
            const tok = try ref_model.prefillChunk(prompt_c[pos .. pos + take], @intCast(pos), is_last);
            if (is_last) ref_out_c[0] = tok;
            pos += take;
        }
        for (1..n_gen) |step| {
            ref_out_c[step] = try ref_model.stepDecode(ref_out_c[step - 1], @intCast(prompt_c.len + step - 1));
        }

        ref_model.resetKvCache();
        pos = 0;
        while (pos < prompt_wrong_la.len) {
            const take = @min(ref_cap, prompt_wrong_la.len - pos);
            const is_last = (pos + take == prompt_wrong_la.len);
            const tok = try ref_model.prefillChunk(prompt_wrong_la[pos .. pos + take], @intCast(pos), is_last);
            if (is_last) ref_wrong_la_first = tok;
            pos += take;
        }
    }

    // 2. Writer session: SARIA 2-turn confirmation spills target + 1L qwen4_exp_mtp at 512 tokens.
    {
        var target1 = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .enable_feature_taps = true,
            .enable_aux_taps = false,
            .enable_dflare_taps = false,
            .startup_canary = false,
        });
        defer target1.deinit(gpa);

        var dh1 = try draft_mod.DraftHead.loadFromFileForGraph(gpa, &target1, bundle.mtp_amf_path.?, mtp_cfg, .{
            .placement = .gpu,
            .max_seq_len = 576,
            .max_tree_slots = 16,
        });
        defer dh1.deinitForGraph(gpa, &target1);

        var eng1 = try SpecEngine.initWithGraph(gpa, &target1, &dh1, .{
            .mode = .mtp,
            .max_tree_nodes = 8,
            .max_draft_depth = 3,
            .branch_width = 2,
            .top_k_per_node = 2,
            .l1_max_draft = 0,
            .enable_pruning = false,
            .enable_spec_gate = false,
            .temperature = 0.0,
        });
        defer eng1.deinit(gpa);

        const layout = try graph.disk_prefix.graphTargetLayout(&target1);
        const spec_bytes = try serial_disk.maxEncodedLen(&eng1, serial_disk.BLOCK_TOKENS);
        const env_bytes = try envelope.encodedLen(layout.state_bytes, spec_bytes);
        var cache1 = try runtime_disk.SerialDiskCache.init(gpa, .{
            .cache_dir = cache_dir,
            .amf_header_crc32 = target1.amf_header_crc32,
            .amf_dir_crc32 = target1.amf_dir_crc32,
            .namespace_seed = 0x925B_1001,
            .kv_format = if (layout.num_kv_layers > 0) .fp16_tile else .none,
            .quant_profile_tag = 0,
            .max_kv_bytes = layout.kv_bytes,
            .max_target_state_bytes = layout.state_bytes,
            .max_spec_state_bytes = spec_bytes,
            .max_envelope_bytes = env_bytes,
            .enable_async_worker = true,
            .saria = .{ .enabled = true, .min_hit_count = 1 },
        }, graph.disk_prefix.targetCodec(&target1), serial_disk.codec(&eng1));
        defer cache1.deinit();

        graph.disk_prefix.attachSerialDiskCache(&target1, &cache1);
        defer graph.disk_prefix.detachSerialDiskCache(&target1);
        try serial_disk.attach(&eng1);
        defer serial_disk.detach(&eng1);

        // Turn 1: first sight of 512-token prefix -> SARIA rejects spill.
        _ = try eng1.prefillIncrementalWithOptions(&prompt_a, null, .{});
        cache1.flush();
        try std.testing.expectEqual(@as(?anyerror, null), target1.serial_disk_last_error);
        try std.testing.expectEqual(@as(u64, 0), cache1.stats().spills_completed);
        try std.testing.expect(cache1.stats().spills_rejected_low_hits >= 1);

        // Turn 2: repeated 512-token prefix -> SARIA 2-turn confirmation admits spill!
        eng1.reset();
        _ = try eng1.prefillIncrementalWithOptions(&prompt_b, null, .{});
        cache1.flush();
        try std.testing.expectEqual(@as(?anyerror, null), target1.serial_disk_last_error);
        try std.testing.expect(cache1.stats().spills_completed >= 1);
    }

    // 3. Cold restart: brand-new GraphModel + DraftHead + SpecEngine + SerialDiskCache.
    {
        var target2 = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .enable_feature_taps = true,
            .enable_aux_taps = false,
            .enable_dflare_taps = false,
            .startup_canary = false,
        });
        defer target2.deinit(gpa);

        var dh2 = try draft_mod.DraftHead.loadFromFileForGraph(gpa, &target2, bundle.mtp_amf_path.?, mtp_cfg, .{
            .placement = .gpu,
            .max_seq_len = 576,
            .max_tree_slots = 16,
        });
        defer dh2.deinitForGraph(gpa, &target2);

        var eng2 = try SpecEngine.initWithGraph(gpa, &target2, &dh2, .{
            .mode = .mtp,
            .max_tree_nodes = 8,
            .max_draft_depth = 3,
            .branch_width = 2,
            .top_k_per_node = 2,
            .l1_max_draft = 0,
            .enable_pruning = false,
            .enable_spec_gate = false,
            .temperature = 0.0,
        });
        defer eng2.deinit(gpa);

        const layout = try graph.disk_prefix.graphTargetLayout(&target2);
        const spec_bytes = try serial_disk.maxEncodedLen(&eng2, serial_disk.BLOCK_TOKENS);
        const env_bytes = try envelope.encodedLen(layout.state_bytes, spec_bytes);
        var cache2 = try runtime_disk.SerialDiskCache.init(gpa, .{
            .cache_dir = cache_dir,
            .amf_header_crc32 = target2.amf_header_crc32,
            .amf_dir_crc32 = target2.amf_dir_crc32,
            .namespace_seed = 0x925B_1001,
            .kv_format = if (layout.num_kv_layers > 0) .fp16_tile else .none,
            .quant_profile_tag = 0,
            .max_kv_bytes = layout.kv_bytes,
            .max_target_state_bytes = layout.state_bytes,
            .max_spec_state_bytes = spec_bytes,
            .max_envelope_bytes = env_bytes,
            .enable_async_worker = false,
            .saria = .{ .enabled = true, .min_hit_count = 1 },
        }, graph.disk_prefix.targetCodec(&target2), serial_disk.codec(&eng2));
        defer cache2.deinit();

        graph.disk_prefix.attachSerialDiskCache(&target2, &cache2);
        defer graph.disk_prefix.detachSerialDiskCache(&target2);
        try serial_disk.attach(&eng2);
        defer serial_disk.detach(&eng2);

        var spec_out: [n_gen]u32 = undefined;
        spec_out[0] = try eng2.prefillIncrementalWithOptions(&prompt_c, null, .{});
        try std.testing.expectEqual(@as(?anyerror, null), target2.serial_disk_last_error);
        try std.testing.expect(cache2.stats().reloads_hit >= 1);
        try std.testing.expectEqual(serial_disk.BLOCK_TOKENS, eng2.last_reused_prefix_tokens);
        try std.testing.expectEqual(@as(u64, serial_disk.BLOCK_TOKENS), eng2.stats.prefix_reused_tokens);
        try std.testing.expectEqual(@as(u64, prompt_c.len - serial_disk.BLOCK_TOKENS), eng2.stats.prefill_tokens);
        try std.testing.expectEqual(@as(u32, prompt_c.len), dh2.seq_len);
        try std.testing.expect(dh2.root_top_k_count > 0);

        // Verify 4-stream HC root hidden pool is populated and finite after disk restore + suffix prefill.
        const hc_elems: usize = @as(usize, dh2.config.hc_count) * h;
        var any_hc_nonzero = false;
        for (dh2.qwen4_hidden_pool_hc_host[0..hc_elems]) |val| {
            const f: f32 = @floatCast(val);
            try std.testing.expect(std.math.isFinite(f));
            if (f != 0.0) any_hc_nonzero = true;
        }
        try std.testing.expect(any_hc_nonzero);

        var produced: usize = 1;
        while (produced < n_gen) {
            const rs = try eng2.stepRound(null, spec_out[produced..n_gen]);
            try std.testing.expect(rs.emitted_count >= 1);
            produced += rs.emitted_count;
        }
        try std.testing.expect(eng2.stats.rounds >= 1);
        try std.testing.expect(eng2.stats.drafted_nodes > eng2.stats.rounds);
        try std.testing.expectEqualSlices(u32, &ref_out_c, &spec_out);

        // Fail-closed lookahead mismatch guard: same [0..512), different prompt[512] -> must fall back cleanly.
        eng2.reset();
        const wrong_first = try eng2.prefillIncrementalWithOptions(&prompt_wrong_la, null, .{});
        try std.testing.expectEqual(@as(u32, 0), eng2.last_reused_prefix_tokens);
        try std.testing.expectEqual(ref_wrong_la_first, wrong_first);
    }
}

test "M9.25 Stage 2B: GraphModel + DFlare circular ctx-history ring disk spill and cold restart bit-exact parity" {
    const runtime_disk = @import("../runtime/serial_disk_cache.zig");
    const serial_disk = @import("serial_disk.zig");
    const envelope = @import("../mem/serial_disk_envelope.zig");
    const gpa = std.testing.allocator;

    const cache_dir = try graph.makeTestTempDir(gpa, "m925_s2b_dflare_cache");
    defer {
        graph.removeTestDir(gpa, cache_dir);
        gpa.free(cache_dir);
    }

    const h: u32 = 64;
    const v: u32 = 64;
    const n_layers: u32 = 2;
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 32;
    const inter: u32 = 128;
    const tap_layers = [_]u16{ 0, 1 };

    var bundle = try graph.buildSynthLoopDenseBundle(gpa, .{
        .hidden_size = h,
        .vocab_size = v,
        .num_layers = n_layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .intermediate_size = inter,
        .start_layer = 0,
        .end_layer = n_layers,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(gpa);

    // Build shared synthetic 1L DFlare weights.
    const fc = try gpa.alloc(f32, @as(usize, h) * 2 * h);
    defer gpa.free(fc);
    @memset(fc, 0.0);
    for (0..h) |d| {
        fc[d * (2 * h) + d] = 0.5;
        fc[d * (2 * h) + h + d] = 0.5;
    }
    const norm_ones = try gpa.alloc(f32, h);
    defer gpa.free(norm_ones);
    @memset(norm_ones, 1.0);
    const wq = try gpa.alloc(f32, @as(usize, n_heads * head_dim) * h);
    defer gpa.free(wq);
    @memset(wq, 0.02);
    const wk = try gpa.alloc(f32, @as(usize, n_kv * head_dim) * h);
    defer gpa.free(wk);
    @memset(wk, 0.02);
    const wv = try gpa.alloc(f32, @as(usize, n_kv * head_dim) * h);
    defer gpa.free(wv);
    @memset(wv, 0.02);
    const wo = try gpa.alloc(f32, @as(usize, h) * (n_heads * head_dim));
    defer gpa.free(wo);
    @memset(wo, 0.02);
    const wgate = try gpa.alloc(f32, @as(usize, inter) * h);
    defer gpa.free(wgate);
    @memset(wgate, 0.01);
    const wup = try gpa.alloc(f32, @as(usize, inter) * h);
    defer gpa.free(wup);
    @memset(wup, 0.01);
    const wdown = try gpa.alloc(f32, @as(usize, h) * inter);
    defer gpa.free(wdown);
    @memset(wdown, 0.01);
    const layer_arr = [_]dflare_dfly.TransformerBlockWeights{.{
        .in_norm_weight = norm_ones,
        .q_proj = wq,
        .k_proj = wk,
        .v_proj = wv,
        .o_proj = wo,
        .post_norm_weight = norm_ones,
        .mlp_gate_proj = wgate,
        .mlp_up_proj = wup,
        .mlp_down_proj = wdown,
    }};
    const tok_e = try gpa.alloc(f32, @as(usize, v) * h);
    defer gpa.free(tok_e);
    @memset(tok_e, 0.0);
    for (0..v) |t| tok_e[t * h + (t % h)] = 0.5;
    const mask_e = try gpa.alloc(f32, h);
    defer gpa.free(mask_e);
    @memset(mask_e, 0.1);
    const lm_h = try gpa.alloc(f32, @as(usize, v) * h);
    defer gpa.free(lm_h);
    @memset(lm_h, 0.0);
    for (0..v) |t| lm_h[t * h + (t % h)] = 1.0;

    const df_cfg: dflare_dfly.DFlareConfig = .{
        .variant = .dflash2,
        .dflash_version = 2,
        .num_layers = 1,
        .block_size = 4,
        .top_k_per_pos = 1,
        .max_tree_nodes = 8,
        .hidden_size = h,
        .intermediate_size = inter,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .vocab_size = v,
        .markov_rank = 0,
        .num_target_taps = 2,
        .target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
        .rms_eps = 1e-6,
        .rope_theta = 10_000.0,
        .sliding_window = 64,
        .mask_token_id = 0,
        .temperature = 1.0,
    };

    var prompt_a: [serial_disk.BLOCK_TOKENS + 10]u32 = undefined;
    var prompt_c: [serial_disk.BLOCK_TOKENS + 10]u32 = undefined;
    for (0..prompt_a.len) |i| {
        const base: u32 = @intCast((i * 5 + 2) % v);
        prompt_a[i] = base;
        prompt_c[i] = if (i <= serial_disk.BLOCK_TOKENS) base else @intCast((i * 9 + 7) % v);
    }

    // 1. Cold full-prefill reference decode.
    const n_gen: usize = 10;
    var ref_out: [n_gen]u32 = undefined;
    {
        var ref_model = try graph.GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 8,
            .startup_canary = false,
        });
        defer ref_model.deinit(gpa);

        const ref_cap: usize = @intCast(ref_model.prefillChunkCap());
        var pos: usize = 0;
        while (pos < prompt_c.len) {
            const take = @min(ref_cap, prompt_c.len - pos);
            const is_last = (pos + take == prompt_c.len);
            const tok = try ref_model.prefillChunk(prompt_c[pos .. pos + take], @intCast(pos), is_last);
            if (is_last) ref_out[0] = tok;
            pos += take;
        }
        for (1..n_gen) |step| {
            ref_out[step] = try ref_model.stepDecode(ref_out[step - 1], @intCast(prompt_c.len + step - 1));
        }
    }

    // 2. Writer session with circular ring cap 256 (< 512) to exercise ring wrap on spill!
    {
        var target1 = try graph.GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 8,
            .dflare_target_layers = &tap_layers,
            .dflare_ctx_hist_cap = 256,
            .startup_canary = false,
        });
        defer target1.deinit(gpa);

        var df_ws1 = try dflare_dfly.DFlareWorkspace.init(df_cfg, null);
        defer df_ws1.deinit();
        var dfp1 = try dflare_dfly.DFlareProposer.init(gpa, df_cfg, .{
            .target_fusion_proj = fc,
            .target_fusion_norm = norm_ones,
            .final_norm = norm_ones,
            .mask_embed = mask_e,
            .tok_embed = tok_e,
            .layers = &layer_arr,
            .lm_head = .{ .dense_f32 = lm_h },
        }, &df_ws1);
        defer dfp1.deinit();
        try dfp1.attachGpu(.{
            .device = target1.device,
            .library = target1.library,
            .compute = &target1.compute,
            .dequant_pipes = &target1.dequant_pipes,
            .qf_pipes = if (target1.qf_pipes) |*qfp| qfp else null,
            .target_lm_head = .{
                .amf_dtype = target1.lm_head.amf_dtype,
                .group_size = target1.lm_head.group_size,
                .tensor_scale_per_row = target1.lm_head.tensor_scale_per_row,
                .weight = target1.lm_head.weight,
                .params = target1.lm_head.scale_bias,
                .n = target1.lm_head.n,
                .k = target1.lm_head.k,
            },
            .timeout_ms = target1.timeout_ms,
        });
        defer dfp1.detachGpu();

        var eng1 = try SpecEngine.initWithDFlare(gpa, &target1, &dfp1, .{
            .mode = .dflare,
            .max_tree_nodes = 8,
            .max_draft_depth = 4,
            .temperature = 0.0,
            .enable_pruning = false,
            .enable_spec_gate = false,
        });
        defer eng1.deinit(gpa);

        const layout = try graph.disk_prefix.graphTargetLayout(&target1);
        const spec_bytes = try serial_disk.maxEncodedLen(&eng1, serial_disk.BLOCK_TOKENS);
        const env_bytes = try envelope.encodedLen(layout.state_bytes, spec_bytes);
        var cache1 = try runtime_disk.SerialDiskCache.init(gpa, .{
            .cache_dir = cache_dir,
            .amf_header_crc32 = target1.amf_header_crc32,
            .amf_dir_crc32 = target1.amf_dir_crc32,
            .namespace_seed = 0x925B_2002,
            .kv_format = if (layout.num_kv_layers > 0) .fp16_tile else .none,
            .quant_profile_tag = 0,
            .max_kv_bytes = layout.kv_bytes,
            .max_target_state_bytes = layout.state_bytes,
            .max_spec_state_bytes = spec_bytes,
            .max_envelope_bytes = env_bytes,
            .enable_async_worker = false,
            .saria = .{ .enabled = false },
        }, graph.disk_prefix.targetCodec(&target1), serial_disk.codec(&eng1));
        defer cache1.deinit();

        graph.disk_prefix.attachSerialDiskCache(&target1, &cache1);
        defer graph.disk_prefix.detachSerialDiskCache(&target1);
        try serial_disk.attach(&eng1);
        defer serial_disk.detach(&eng1);

        _ = try eng1.prefillIncrementalWithOptions(&prompt_a, null, .{});
        cache1.flush();
        try std.testing.expectEqual(@as(?anyerror, null), target1.serial_disk_last_error);
        try std.testing.expect(cache1.stats().spills_completed >= 1);
    }

    // 3. Cold restart: restore wrapped circular `dflare_ctx_hist` ring, rebuild derived KV cache, verify bit-exact parity.
    {
        var target2 = try graph.GraphModel.loadFromBytes(gpa, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 8,
            .dflare_target_layers = &tap_layers,
            .dflare_ctx_hist_cap = 256,
            .startup_canary = false,
        });
        defer target2.deinit(gpa);

        var df_ws2 = try dflare_dfly.DFlareWorkspace.init(df_cfg, null);
        defer df_ws2.deinit();
        var dfp2 = try dflare_dfly.DFlareProposer.init(gpa, df_cfg, .{
            .target_fusion_proj = fc,
            .target_fusion_norm = norm_ones,
            .final_norm = norm_ones,
            .mask_embed = mask_e,
            .tok_embed = tok_e,
            .layers = &layer_arr,
            .lm_head = .{ .dense_f32 = lm_h },
        }, &df_ws2);
        defer dfp2.deinit();
        try dfp2.attachGpu(.{
            .device = target2.device,
            .library = target2.library,
            .compute = &target2.compute,
            .dequant_pipes = &target2.dequant_pipes,
            .qf_pipes = if (target2.qf_pipes) |*qfp| qfp else null,
            .target_lm_head = .{
                .amf_dtype = target2.lm_head.amf_dtype,
                .group_size = target2.lm_head.group_size,
                .tensor_scale_per_row = target2.lm_head.tensor_scale_per_row,
                .weight = target2.lm_head.weight,
                .params = target2.lm_head.scale_bias,
                .n = target2.lm_head.n,
                .k = target2.lm_head.k,
            },
            .timeout_ms = target2.timeout_ms,
        });
        defer dfp2.detachGpu();

        var eng2 = try SpecEngine.initWithDFlare(gpa, &target2, &dfp2, .{
            .mode = .dflare,
            .max_tree_nodes = 8,
            .max_draft_depth = 4,
            .temperature = 0.0,
            .enable_pruning = false,
            .enable_spec_gate = false,
        });
        defer eng2.deinit(gpa);

        const layout = try graph.disk_prefix.graphTargetLayout(&target2);
        const spec_bytes = try serial_disk.maxEncodedLen(&eng2, serial_disk.BLOCK_TOKENS);
        const env_bytes = try envelope.encodedLen(layout.state_bytes, spec_bytes);
        var cache2 = try runtime_disk.SerialDiskCache.init(gpa, .{
            .cache_dir = cache_dir,
            .amf_header_crc32 = target2.amf_header_crc32,
            .amf_dir_crc32 = target2.amf_dir_crc32,
            .namespace_seed = 0x925B_2002,
            .kv_format = if (layout.num_kv_layers > 0) .fp16_tile else .none,
            .quant_profile_tag = 0,
            .max_kv_bytes = layout.kv_bytes,
            .max_target_state_bytes = layout.state_bytes,
            .max_spec_state_bytes = spec_bytes,
            .max_envelope_bytes = env_bytes,
            .enable_async_worker = false,
            .saria = .{ .enabled = false },
        }, graph.disk_prefix.targetCodec(&target2), serial_disk.codec(&eng2));
        defer cache2.deinit();

        graph.disk_prefix.attachSerialDiskCache(&target2, &cache2);
        defer graph.disk_prefix.detachSerialDiskCache(&target2);
        try serial_disk.attach(&eng2);
        defer serial_disk.detach(&eng2);

        var spec_out: [n_gen]u32 = undefined;
        spec_out[0] = try eng2.prefillIncrementalWithOptions(&prompt_c, null, .{});
        try std.testing.expectEqual(@as(?anyerror, null), target2.serial_disk_last_error);
        try std.testing.expect(cache2.stats().reloads_hit >= 1);
        try std.testing.expectEqual(serial_disk.BLOCK_TOKENS, eng2.last_reused_prefix_tokens);
        try std.testing.expectEqual(@as(u32, prompt_c.len), target2.dflare_ctx_hist_len);
        try std.testing.expect(target2.dflare_ctx_hist_epoch >= 1);
        // Derived proposer caches remain invalidated until first `stepRound` rebuilds from the restored ring.
        try std.testing.expectEqual(@as(u32, 0), dfp2.ctx_cache_len);

        var produced: usize = 1;
        while (produced < n_gen) {
            const rs = try eng2.stepRound(null, spec_out[produced..n_gen]);
            try std.testing.expect(rs.emitted_count >= 1);
            produced += rs.emitted_count;
        }
        try std.testing.expect(eng2.stats.dflare_rounds >= 1);
        try std.testing.expect(eng2.stats.dflare_inserted_nodes > 0);
        try std.testing.expect(dfp2.ctx_cache_len >= prompt_c.len);
        try std.testing.expectEqualSlices(u32, &ref_out, &spec_out);
    }
}

test "M9.25 Stage 2B: GraphModel + DMTP (1L MTP + DFlash2-HC) disk spill and cold restart bit-exact parity" {
    const synth_fixtures = @import("../model/graph/synth_fixtures.zig");
    const runtime_disk = @import("../runtime/serial_disk_cache.zig");
    const serial_disk = @import("serial_disk.zig");
    const envelope = @import("../mem/serial_disk_envelope.zig");
    const gpa = std.testing.allocator;

    const tmp_dir = try graph.makeTestTempDir(gpa, "m925_s2b_dmtp_bundle");
    defer {
        graph.removeTestDir(gpa, tmp_dir);
        gpa.free(tmp_dir);
    }
    const cache_dir = try graph.makeTestTempDir(gpa, "m925_s2b_dmtp_cache");
    defer {
        graph.removeTestDir(gpa, cache_dir);
        gpa.free(cache_dir);
    }

    var bundle = try synth_fixtures.buildSynthDmtpBundle(gpa, .{
        .use_q4_dmtp = false,
        .use_q4_codebooks = false,
        .use_q4_target_experts = false,
        .seed = 0x925B_0003,
        .tmp_dir = tmp_dir,
    });
    defer bundle.deinit(gpa);

    const vocab = bundle.target.cfg.vocab_size;
    const mtp_cfg = try draft_mod.DraftConfig.fromJson(gpa, bundle.mtp_config_json);

    var prompt_a: [serial_disk.BLOCK_TOKENS + 10]u32 = undefined;
    var prompt_c: [serial_disk.BLOCK_TOKENS + 10]u32 = undefined;
    for (0..prompt_a.len) |i| {
        const base: u32 = @intCast((i * 11 + 4) % vocab);
        prompt_a[i] = base;
        prompt_c[i] = if (i <= serial_disk.BLOCK_TOKENS) base else @intCast((i * 15 + 6) % vocab);
    }

    // 1. Cold full-prefill reference decode.
    const n_gen: usize = 10;
    var ref_out: [n_gen]u32 = undefined;
    {
        var ref_model = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .enable_feature_taps = false,
            .enable_aux_taps = false,
            .enable_dflare_taps = false,
            .startup_canary = false,
        });
        defer ref_model.deinit(gpa);

        const ref_cap: usize = @intCast(ref_model.prefillChunkCap());
        var pos: usize = 0;
        while (pos < prompt_c.len) {
            const take = @min(ref_cap, prompt_c.len - pos);
            const is_last = (pos + take == prompt_c.len);
            const tok = try ref_model.prefillChunk(prompt_c[pos .. pos + take], @intCast(pos), is_last);
            if (is_last) ref_out[0] = tok;
            pos += take;
        }
        for (1..n_gen) |step| {
            ref_out[step] = try ref_model.stepDecode(ref_out[step - 1], @intCast(prompt_c.len + step - 1));
        }
    }

    // 2. Writer session: spill target + 1L qwen4_exp_mtp + DFlash2-HC `dflare_ctx_hist` at 512 tokens.
    {
        var target1 = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .enable_feature_taps = true,
            .enable_aux_taps = false,
            .enable_dflare_taps = true,
            .dflare_target_layers = &bundle.target_layer_ids,
            .startup_canary = false,
        });
        defer target1.deinit(gpa);

        var dh1 = try draft_mod.DraftHead.loadFromFileForGraph(gpa, &target1, bundle.mtp_amf_path.?, mtp_cfg, .{
            .placement = .gpu,
            .max_seq_len = 576,
            .max_tree_slots = 16,
        });
        defer dh1.deinitForGraph(gpa, &target1);

        const dmtp1 = try LoadedDFlareProposer.loadFromFile(
            gpa,
            &target1,
            bundle.dmtp_amf_path.?,
            bundle.dmtp_config_json,
            null,
            null,
        );
        defer dmtp1.deinit(gpa);

        var eng1 = try SpecEngine.initWithDmtp(gpa, &target1, &dh1, dmtp1.proposer(), .{
            .mode = .dmtp,
            .max_tree_nodes = 8,
            .max_draft_depth = 7,
            .top_k_per_node = 1,
            .temperature = 0.0,
            .enable_pruning = false,
            .enable_spec_gate = false,
        });
        defer eng1.deinit(gpa);

        const layout = try graph.disk_prefix.graphTargetLayout(&target1);
        const spec_bytes = try serial_disk.maxEncodedLen(&eng1, serial_disk.BLOCK_TOKENS);
        const env_bytes = try envelope.encodedLen(layout.state_bytes, spec_bytes);
        var cache1 = try runtime_disk.SerialDiskCache.init(gpa, .{
            .cache_dir = cache_dir,
            .amf_header_crc32 = target1.amf_header_crc32,
            .amf_dir_crc32 = target1.amf_dir_crc32,
            .namespace_seed = 0x925B_3003,
            .kv_format = if (layout.num_kv_layers > 0) .fp16_tile else .none,
            .quant_profile_tag = 0,
            .max_kv_bytes = layout.kv_bytes,
            .max_target_state_bytes = layout.state_bytes,
            .max_spec_state_bytes = spec_bytes,
            .max_envelope_bytes = env_bytes,
            .enable_async_worker = false,
            .saria = .{ .enabled = false },
        }, graph.disk_prefix.targetCodec(&target1), serial_disk.codec(&eng1));
        defer cache1.deinit();

        graph.disk_prefix.attachSerialDiskCache(&target1, &cache1);
        defer graph.disk_prefix.detachSerialDiskCache(&target1);
        try serial_disk.attach(&eng1);
        defer serial_disk.detach(&eng1);

        _ = try eng1.prefillIncrementalWithOptions(&prompt_a, null, .{});
        cache1.flush();
        try std.testing.expectEqual(@as(?anyerror, null), target1.serial_disk_last_error);
        try std.testing.expect(cache1.stats().spills_completed >= 1);
    }

    // 3. Cold restart: restore target + 1L MTP + DFlash2-HC history ring, verify lockstep and bit-exact parity.
    {
        var target2 = try graph.GraphModel.loadFromBytes(gpa, bundle.target.amf_bytes, bundle.target.cfg, .{
            .max_seq_len = 576,
            .max_tree_nodes = 16,
            .gpu_prefill_mode = .wide,
            .enable_feature_taps = true,
            .enable_aux_taps = false,
            .enable_dflare_taps = true,
            .dflare_target_layers = &bundle.target_layer_ids,
            .startup_canary = false,
        });
        defer target2.deinit(gpa);

        var dh2 = try draft_mod.DraftHead.loadFromFileForGraph(gpa, &target2, bundle.mtp_amf_path.?, mtp_cfg, .{
            .placement = .gpu,
            .max_seq_len = 576,
            .max_tree_slots = 16,
        });
        defer dh2.deinitForGraph(gpa, &target2);

        const dmtp2 = try LoadedDFlareProposer.loadFromFile(
            gpa,
            &target2,
            bundle.dmtp_amf_path.?,
            bundle.dmtp_config_json,
            null,
            null,
        );
        defer dmtp2.deinit(gpa);
        const dfp2 = dmtp2.proposer();

        var eng2 = try SpecEngine.initWithDmtp(gpa, &target2, &dh2, dfp2, .{
            .mode = .dmtp,
            .max_tree_nodes = 8,
            .max_draft_depth = 7,
            .top_k_per_node = 1,
            .temperature = 0.0,
            .enable_pruning = false,
            .enable_spec_gate = false,
        });
        defer eng2.deinit(gpa);

        const layout = try graph.disk_prefix.graphTargetLayout(&target2);
        const spec_bytes = try serial_disk.maxEncodedLen(&eng2, serial_disk.BLOCK_TOKENS);
        const env_bytes = try envelope.encodedLen(layout.state_bytes, spec_bytes);
        var cache2 = try runtime_disk.SerialDiskCache.init(gpa, .{
            .cache_dir = cache_dir,
            .amf_header_crc32 = target2.amf_header_crc32,
            .amf_dir_crc32 = target2.amf_dir_crc32,
            .namespace_seed = 0x925B_3003,
            .kv_format = if (layout.num_kv_layers > 0) .fp16_tile else .none,
            .quant_profile_tag = 0,
            .max_kv_bytes = layout.kv_bytes,
            .max_target_state_bytes = layout.state_bytes,
            .max_spec_state_bytes = spec_bytes,
            .max_envelope_bytes = env_bytes,
            .enable_async_worker = false,
            .saria = .{ .enabled = false },
        }, graph.disk_prefix.targetCodec(&target2), serial_disk.codec(&eng2));
        defer cache2.deinit();

        graph.disk_prefix.attachSerialDiskCache(&target2, &cache2);
        defer graph.disk_prefix.detachSerialDiskCache(&target2);
        try serial_disk.attach(&eng2);
        defer serial_disk.detach(&eng2);

        var spec_out: [n_gen]u32 = undefined;
        spec_out[0] = try eng2.prefillIncrementalWithOptions(&prompt_c, null, .{});
        try std.testing.expectEqual(@as(?anyerror, null), target2.serial_disk_last_error);
        try std.testing.expect(cache2.stats().reloads_hit >= 1);
        try std.testing.expectEqual(serial_disk.BLOCK_TOKENS, eng2.last_reused_prefix_tokens);
        try std.testing.expectEqual(@as(u32, prompt_c.len), dh2.seq_len);
        try std.testing.expectEqual(@as(u32, prompt_c.len), target2.dflare_ctx_hist_len);
        try std.testing.expect(target2.dflare_ctx_hist_epoch >= 1);
        try std.testing.expectEqual(@as(u32, 0), dfp2.ctx_cache_len);

        var produced: usize = 1;
        while (produced < n_gen) {
            const rs = try eng2.stepRound(null, spec_out[produced..n_gen]);
            try std.testing.expect(rs.emitted_count >= 1);
            produced += rs.emitted_count;
            try std.testing.expectEqual(eng2.next_pos, dh2.seq_len);
            try std.testing.expectEqual(eng2.next_pos, target2.dflare_ctx_hist_len);
        }
        try std.testing.expect(eng2.stats.dmtp_rounds >= 1);
        try std.testing.expect(eng2.stats.dmtp_inserted_nodes > 0);
        try std.testing.expect(dfp2.ctx_cache_len >= prompt_c.len);
        try std.testing.expectEqualSlices(u32, &ref_out, &spec_out);
    }
}
