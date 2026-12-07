//! Architecture operator enums, `LoopSchedule`, `OperatorAxes`, and `GraphConfig` JSON parsing/validation.

const std = @import("std");
const amf = @import("../../format/amf.zig");
const moe = @import("../../gpu/moe.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const ple_mod = @import("../../storage/ple.zig");
const sme = @import("../../cpu/sme.zig");
const ink_gpu = @import("../../gpu/inkling2_hy4.zig");
const m82_rt = @import("../m82_runtime.zig");
// ===========================================================================
// Section 1: Composable Operator Registry (`W9`, ADR-0015 & ADR-0019)
// ===========================================================================

pub const BackboneKind = enum {
    decoder_only,
    /// Reserved for M7 Tier 3 (`DeepSeek-V4.1-Flash-1017`).
    causal_enc_dec,

    pub fn label(self: BackboneKind) []const u8 {
        return switch (self) {
            .decoder_only => "decoder_only",
            .causal_enc_dec => "causal_enc_dec",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!BackboneKind {
        if (std.mem.eql(u8, s, "decoder_only")) return .decoder_only;
        if (std.mem.eql(u8, s, "causal_enc_dec")) return .causal_enc_dec;
        return error.InvalidOperatorAxis;
    }
};

pub const DsaIndexerMode = enum {
    full,
    shared,
    none,

    pub fn label(self: DsaIndexerMode) []const u8 {
        return switch (self) {
            .full => "full",
            .shared => "shared",
            .none => "none",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!DsaIndexerMode {
        if (std.mem.eql(u8, s, "full")) return .full;
        if (std.mem.eql(u8, s, "shared")) return .shared;
        if (std.mem.eql(u8, s, "none")) return .none;
        return error.InvalidOperatorAxis;
    }
};

pub const AttentionKind = enum {
    gqa_full,
    gated_deltanet,
    qsa_sparse,
    /// `G26` constant-memory circular sliding-window attention (`128 + sink`,
    /// asymmetric `K/V` e.g. `192/128` on `MiMo-V2.6-Flash`/`Pro`).
    swa_ring,
    /// Reserved for M7 Tier 3 (`CSA2`).
    mla_csa2,
    /// `G27` Kimi Delta Attention (`GLM-5.3-Flash` `34L` linear attention & `Ling-3.1`).
    kda_linear,
    /// `G27` DeepSeek Sparse Attention + MLA (`GLM-5.2`/`GLM-5.3` `index_topk_freq=4`,
    /// `GLM-5.3-Flash` `NoPE MLA` `qk_rope=0`, `index_kpool=4`).
    mla_dsa,

    pub fn label(self: AttentionKind) []const u8 {
        return switch (self) {
            .gqa_full => "gqa_full",
            .gated_deltanet => "gated_deltanet",
            .qsa_sparse => "qsa_sparse",
            .swa_ring => "swa_ring",
            .mla_csa2 => "mla_csa2",
            .kda_linear => "kda_linear",
            .mla_dsa => "mla_dsa",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!AttentionKind {
        if (std.mem.eql(u8, s, "gqa_full") or std.mem.eql(u8, s, "full_attention")) return .gqa_full;
        if (std.mem.eql(u8, s, "gated_deltanet") or std.mem.eql(u8, s, "linear_attention")) return .gated_deltanet;
        if (std.mem.eql(u8, s, "qsa_sparse") or std.mem.eql(u8, s, "qsa") or std.mem.eql(u8, s, "qwen_sparse_attention")) return .qsa_sparse;
        if (std.mem.eql(u8, s, "swa_ring") or std.mem.eql(u8, s, "sliding_attention") or std.mem.eql(u8, s, "sliding_window_attention")) return .swa_ring;
        if (std.mem.eql(u8, s, "mla_csa2") or std.mem.eql(u8, s, "csa2")) return .mla_csa2;
        if (std.mem.eql(u8, s, "kda_linear") or std.mem.eql(u8, s, "kda")) return .kda_linear;
        if (std.mem.eql(u8, s, "mla_dsa") or std.mem.eql(u8, s, "deepseek_sparse_attention") or std.mem.eql(u8, s, "mla_attention") or std.mem.eql(u8, s, "indexed_attention")) return .mla_dsa;
        return error.InvalidOperatorAxis;
    }
};

pub const FfnKind = enum {
    dense_swiglu,
    moe_swiglu,

    pub fn label(self: FfnKind) []const u8 {
        return switch (self) {
            .dense_swiglu => "dense_swiglu",
            .moe_swiglu => "moe_swiglu",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!FfnKind {
        if (std.mem.eql(u8, s, "dense_swiglu")) return .dense_swiglu;
        if (std.mem.eql(u8, s, "moe_swiglu")) return .moe_swiglu;
        return error.InvalidOperatorAxis;
    }
};

pub const ResidualKind = enum {
    single_stream,
    gated_4branch,
    /// Reserved for M7 Tier 3 (`Single-Pass mHC`).
    mhc_single_pass,
    /// `G27` single-kernel register-fused 20-step `hc_mult=4` `mHC` Sinkhorn (`GLM-5.3-Flash`).
    mhc_sinkhorn20,

    pub fn usesMhcStreams(self: ResidualKind) bool {
        return self == .mhc_single_pass or self == .mhc_sinkhorn20;
    }

    pub fn label(self: ResidualKind) []const u8 {
        return switch (self) {
            .single_stream => "single_stream",
            .gated_4branch => "gated_4branch",
            .mhc_single_pass => "mhc_single_pass",
            .mhc_sinkhorn20 => "mhc_sinkhorn20",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!ResidualKind {
        if (std.mem.eql(u8, s, "single_stream")) return .single_stream;
        if (std.mem.eql(u8, s, "gated_4branch")) return .gated_4branch;
        if (std.mem.eql(u8, s, "mhc_single_pass")) return .mhc_single_pass;
        if (std.mem.eql(u8, s, "mhc_sinkhorn20") or std.mem.eql(u8, s, "mhc_sinkhorn") or std.mem.eql(u8, s, "mhc")) return .mhc_sinkhorn20;
        return error.InvalidOperatorAxis;
    }
};

pub const MemoryLookupKind = enum {
    none,
    ple_ngram,
    /// Reserved for M7 Tier 3 (`196B Engram`).
    engram,

    pub fn label(self: MemoryLookupKind) []const u8 {
        return switch (self) {
            .none => "none",
            .ple_ngram => "ple_ngram",
            .engram => "engram",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!MemoryLookupKind {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "ple_ngram")) return .ple_ngram;
        if (std.mem.eql(u8, s, "engram")) return .engram;
        return error.InvalidOperatorAxis;
    }
};

pub const LoopMode = enum {
    single_pass,
    native_recurrent,
    gated_loop_adapter,

    pub fn label(self: LoopMode) []const u8 {
        return switch (self) {
            .single_pass => "single_pass",
            .native_recurrent => "native_recurrent",
            .gated_loop_adapter => "gated_loop_adapter",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!LoopMode {
        if (std.mem.eql(u8, s, "single_pass")) return .single_pass;
        if (std.mem.eql(u8, s, "native_recurrent")) return .native_recurrent;
        if (std.mem.eql(u8, s, "gated_loop_adapter")) return .gated_loop_adapter;
        return error.InvalidOperatorAxis;
    }
};

pub const LoopAdapterKind = enum {
    none,
    sme2_step_lora,

    pub fn label(self: LoopAdapterKind) []const u8 {
        return switch (self) {
            .none => "none",
            .sme2_step_lora => "sme2_step_lora",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!LoopAdapterKind {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "sme2_step_lora")) return .sme2_step_lora;
        return error.InvalidOperatorAxis;
    }
};

pub const EarlyExitGateKind = enum {
    none,
    sigmoid_linear,

    pub fn label(self: EarlyExitGateKind) []const u8 {
        return switch (self) {
            .none => "none",
            .sigmoid_linear => "sigmoid_linear",
        };
    }

    pub fn parse(s: []const u8) error{InvalidOperatorAxis}!EarlyExitGateKind {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "sigmoid_linear")) return .sigmoid_linear;
        return error.InvalidOperatorAxis;
    }
};

pub const AdapterProjKind = enum(u8) {
    q_proj = 0,
    k_proj = 1,
    v_proj = 2,
    o_proj = 3,
    gate_proj = 4,
    up_proj = 5,
    down_proj = 6,

    pub fn parse(s: []const u8) ?AdapterProjKind {
        if (std.mem.eql(u8, s, "q_proj")) return .q_proj;
        if (std.mem.eql(u8, s, "k_proj")) return .k_proj;
        if (std.mem.eql(u8, s, "v_proj")) return .v_proj;
        if (std.mem.eql(u8, s, "o_proj")) return .o_proj;
        if (std.mem.eql(u8, s, "gate_proj")) return .gate_proj;
        if (std.mem.eql(u8, s, "up_proj")) return .up_proj;
        if (std.mem.eql(u8, s, "down_proj")) return .down_proj;
        return null;
    }
};

/// Canonical recurrent-depth descriptor (`ADR-0019`, `W9`/`W16`).
pub const LoopSchedule = struct {
    mode: LoopMode = .single_pass,
    start_layer: u32 = 0,
    end_layer: u32 = 0,
    max_loops: u32 = 1,
    inject_x_init: bool = false,
    adapter_kind: LoopAdapterKind = .none,
    adapter_rank: u32 = 0,
    adapter_packed_rank: u32 = 0,
    enforce_zero_alpha_r0: bool = true,
    early_exit_gate: EarlyExitGateKind = .none,
    early_exit_threshold: f32 = 0.5,

    pub fn isRecurrent(self: LoopSchedule) bool {
        return self.mode != .single_pass and self.max_loops > 1;
    }

    pub fn validate(self: LoopSchedule, num_layers: u32) GraphConfig.ConfigError!void {
        if (self.max_loops == 0) return error.InvalidConfig;
        if (num_layers == 0) return error.InvalidConfig;
        const end_l = if (self.end_layer == 0) num_layers else self.end_layer;
        if (self.start_layer >= end_l or end_l > num_layers) return error.InvalidConfig;
        if (self.adapter_kind == .sme2_step_lora) {
            if (self.adapter_rank == 0 or self.adapter_rank > sme.MAX_STEP_LORA_RANK) return error.InvalidConfig;
            if (self.adapter_packed_rank == 0 or (self.adapter_packed_rank % sme.GROUP_SIZE) != 0) return error.InvalidConfig;
            if (self.adapter_packed_rank < self.adapter_rank) return error.InvalidConfig;
            if (!self.enforce_zero_alpha_r0) return error.InvalidConfig;
        }
    }
};

/// Composable model graph operator axes (`W9`, ADR-0015).
pub const OperatorAxes = struct {
    backbone_kind: BackboneKind = .decoder_only,
    layer_attention_kinds: []AttentionKind = &.{},
    ffn_kind: FfnKind = .dense_swiglu,
    has_shared_expert: bool = false,
    residual_kind: ResidualKind = .single_stream,
    residual_branches: u32 = 1,
    memory_lookup_kind: MemoryLookupKind = .none,
    loop_schedule: LoopSchedule = .{},

    pub fn hasGdn(self: OperatorAxes) bool {
        for (self.layer_attention_kinds) |k| if (k == .gated_deltanet) return true;
        return false;
    }

    pub fn hasQsa(self: OperatorAxes) bool {
        for (self.layer_attention_kinds) |k| if (k == .qsa_sparse) return true;
        return false;
    }

    pub fn hasGqa(self: OperatorAxes) bool {
        for (self.layer_attention_kinds) |k| if (k == .gqa_full) return true;
        return false;
    }

    pub fn hasSwa(self: OperatorAxes) bool {
        for (self.layer_attention_kinds) |k| if (k == .swa_ring) return true;
        return false;
    }

    pub fn hasMlaCsa2(self: OperatorAxes) bool {
        for (self.layer_attention_kinds) |k| if (k == .mla_csa2) return true;
        return false;
    }

    pub fn hasKda(self: OperatorAxes) bool {
        for (self.layer_attention_kinds) |k| if (k == .kda_linear) return true;
        return false;
    }

    pub fn hasMlaDsa(self: OperatorAxes) bool {
        for (self.layer_attention_kinds) |k| if (k == .mla_dsa) return true;
        return false;
    }

    pub fn attentionSummaryLabel(self: OperatorAxes) []const u8 {
        if (self.layer_attention_kinds.len == 0) return "gqa_full";
        const first = self.layer_attention_kinds[0];
        for (self.layer_attention_kinds[1..]) |k| {
            if (k != first) {
                if (self.hasKda() and self.hasMlaDsa()) return "hybrid_kda_mla_dsa";
                return "hybrid_gdn_qsa";
            }
        }
        return first.label();
    }
};

// ===========================================================================
// Section 2: `GraphConfig` & JSON Parsing (`qwen4_exp`, `deepseek41`, `LoopLM`, `Step-LoRA`)
// ===========================================================================

pub const GraphConfig = struct {
    axes: OperatorAxes,
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    intermediate_size: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_expert_intermediate_size: u32 = 0,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    norm_topk_prob: bool = true,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1_000_000.0,
    max_position_embeddings: u32 = 32768,
    tie_word_embeddings: bool = false,
    bos_token_id: u32 = 151643,
    eos_token_id: u32 = 151645,
    image_token_id: u32 = 0,
    quant_bits: u8 = 3,
    group_size: u16 = 64,

    // Causal Encoder-Decoder (`W11` `deepseek41`) geometry
    num_encoder_layers: u32 = 0,
    num_decoder_layers: u32 = 0,
    encoder_moe_top_k: u32 = 0,
    decoder_moe_top_k: u32 = 0,

    // MLA + CSA2 + FP4 KV (`R7`/`G11`) geometry
    kv_lora_rank: u32 = 0,
    q_lora_rank: u32 = 0,
    qk_nope_head_dim: u32 = 0,
    qk_rope_head_dim: u32 = 0,
    v_head_dim: u32 = 0,
    csa2_modes: []hybrid.Csa2Mode = &.{},
    csa2_block_tokens: u32 = hybrid.CSA2_DEFAULT_BLOCK_TOKENS,
    csa2_top_k_blocks: u32 = 16,
    fp4_kv: bool = true,
    fp4_rope_tail_format: hybrid.MlaRopeTailFormat = .f16,
    swa_window: u32 = 0,

    // Single-Pass Mega-mHC (`G10`) geometry
    mhc_num_streams: u32 = hybrid.DEFAULT_MHC_STREAMS,

    // Gated DeltaNet (`R6`/`G8`) geometry
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_key_head_dim: u32 = 0,
    linear_value_head_dim: u32 = 0,
    linear_conv_kernel_dim: u32 = 4,

    // QSA (`G9`/`R5`) geometry + YaRN + interleaved MRoPE
    qsa_block_size: u32 = hybrid.QSA_DEFAULT_BLOCK_TOKENS,
    qsa_top_k_blocks: u32 = 8,
    qsa_window_size: u32 = 0,
    qsa_index_dim: u32 = 64,
    yarn: hybrid.YarnConfig = .{},
    mrope_section: hybrid.MropeSection = hybrid.MropeSection.QWEN38_DEFAULT,
    mrope_interleaved: bool = true,

    // PLE / Engram (`C10`) metadata
    ple_num_rows: u64 = 0,
    ple_embed_dim: u32 = 0,
    ple_ngram_order: u8 = 2,
    ple_num_shards: u32 = 0,
    ple_shard_files: [][]u8 = &.{},
    engram_num_heads: u8 = 0,
    engram_orders: [ple_mod.ENGRAM_MAX_HEADS]u8 = @splat(0),

    // MTP / DSpark metadata (optional file name relative to config directory)
    mtp_amf_file: ?[]u8 = null,
    mtp_config_file: ?[]u8 = null,
    dspark_amf_file: ?[]u8 = null,
    dspark_config_file: ?[]u8 = null,
    dspark_block_width: u8 = 4,
    dspark_top_k_per_pos: u8 = 2,
    dspark_max_tree_nodes: u8 = 32,

    // M8.2 (`Inkling 2` & `Hy4`) architecture family & operator config
    m82_family: m82_rt.M82Family = .none,
    m82_cfg: m82_rt.M82Config = .{},

    // M9.1 (`G26`): `mimo_v2` (`Flash`/`Pro` asymmetric `192/128` `128+sink` SWA +
    // dense L0 / sigmoid+bias MoE L1..N-1) and `qwen3_5` (`(1+w)` RMSNorm +
    // `attn_output_gate` `q_gate_proj` + GDN + partial-RoPE 256-dim GQA).
    is_mimo_v2: bool = false,
    is_qwen3_5: bool = false,
    /// Optional per-layer FFN override (e.g., dense L0 + MoE L1..N-1 on `mimo_v2`).
    layer_ffn_kinds: []FfnKind = &.{},
    swa_num_attention_heads: u32 = 0,
    swa_num_key_value_heads: u32 = 0,
    swa_head_dim: u32 = 0,
    swa_v_head_dim: u32 = 0,
    swa_rope_theta: f32 = 0.0,
    sliding_window: u32 = 0,
    partial_rotary_factor: f32 = 1.0,
    attention_value_scale: f32 = 1.0,
    add_swa_attention_sink_bias: bool = false,
    add_full_attention_sink_bias: bool = false,
    moe_scoring_sigmoid: bool = false,
    moe_routed_scaling_factor: f32 = 1.0,
    moe_n_group: u32 = 1,
    moe_topk_group: u32 = 1,
    rmsnorm_unit_offset: bool = false,
    attn_output_gate: bool = false,

    // M9.2 (`G27`): `glm_moe_dsa` (`GLM-5.2`/`GLM-5.3`: `index_topk_freq=4` 3/4 shared DSA
    // + `index_share_for_mtp_iteration=true`) and `glm5_next` (`GLM-5.3-Flash`: 20-step
    // `hc_mult=4` `mHC` Sinkhorn + `34L` KDA + `11L` NoPE MLA `index_kpool=4` + `swiglu_limit=10.0`).
    is_glm_moe_dsa: bool = false,
    is_glm5_next: bool = false,
    swiglu_limit: f32 = 0.0,
    mhc_sinkhorn_iters: u32 = 20,
    mhc_hc_eps: f32 = 1e-6,
    index_n_heads: u32 = 0,
    index_head_dim: u32 = 0,
    index_topk: u32 = 2048,
    index_topk_freq: u32 = 1,
    index_skip_topk_offset: u32 = 0,
    indexer_types: []DsaIndexerMode = &.{},
    index_share_for_mtp_iteration: bool = false,
    rope_interleave: bool = false,
    indexer_rope_interleave: bool = false,
    index_kpool: u32 = 1,
    index_kpool_always_select_tail: bool = false,
    kda_num_heads: u32 = 0,
    kda_head_dim: u32 = 0,
    kda_lora_rank: u32 = 0,
    kda_lower_bound: f32 = -5.0,

    // M9.3 (`G28`): `Ling-3.1-flash-1019` (`bailing_hybrid`: `63L` `no_kda_lora=true`
    // dense `{f,g}_proj` KDA + `9L` full-causal `head_wise` `g_proj` Gated MLA +
    // `512E` `BailingMoeV3Gate` top-2-sum group-limited top-k + per-layer `swiglu_limit_list`).
    is_bailing_hybrid: bool = false,
    no_kda_lora: bool = false,
    mla_gated_proj: bool = false,
    mla_gate_head_wise: bool = true,
    moe_group_score_topk: u32 = 2,
    expert_swiglu_limit_list: []f32 = &.{},
    share_expert_swiglu_limit_list: []f32 = &.{},

    // M9.4: `Qwen3.8-Flash-Next` (`qwen4_exp`) & `DeepSeek-V4.1-Flash-1017` (`deepseek_v41`) real-HF parity
    is_qwen4_exp: bool = false,
    hc_count: u32 = 4,
    hc_lowrank: u32 = 0,
    gdn_output_gate_sigmoid: bool = false,
    qsa_idx_n_heads: u32 = 0,
    qsa_idx_kv_heads: u32 = 1,
    qsa_idx_head_dim: u32 = 0,
    qsa_idx_compress_ratio: u32 = 4,
    qsa_idx_budget: u32 = 0,
    ple_layer_ids: []u32 = &.{},
    ple_conv_kernel_size: u32 = 4,
    ple_ngram_size: u32 = 3,
    ple_heads_per_ngram: u32 = 0,
    ple_number_of_conv_states: u32 = 3,

    is_deepseek_v41: bool = false,
    moe_scoring_sqrtsoftplus: bool = false,
    o_lora_rank: u32 = 0,
    o_groups: u32 = 1,
    compress_ratios: []u32 = &.{},
    kv_source_layer_ids: []u32 = &.{},
    index_source_layer_ids: []u32 = &.{},
    candidate_source_layer_id: ?u32 = null,
    candidate_topk_blocks: u32 = 32,
    candidate_block_size: u32 = 32,
    compress_rope_theta: f32 = 160_000.0,
    engram_layer_ids: []u32 = &.{},
    engram_head_dim: u32 = 0,
    engram_max_ngram_size: u8 = 3,
    engram_vocab_size: u64 = 0,
    engram_pad_id: u32 = 0,
    dspark_target_layer_ids: []u32 = &.{},

    pub const ConfigError = error{
        InvalidJson,
        InvalidConfig,
        UnsupportedOperatorAxis,
        UnsupportedRopeScaling,
        OutOfMemory,
    };

    pub fn deinit(self: *GraphConfig, allocator: std.mem.Allocator) void {
        if (self.axes.layer_attention_kinds.len > 0) {
            allocator.free(self.axes.layer_attention_kinds);
            self.axes.layer_attention_kinds = &.{};
        }
        if (self.layer_ffn_kinds.len > 0) {
            allocator.free(self.layer_ffn_kinds);
            self.layer_ffn_kinds = &.{};
        }
        if (self.csa2_modes.len > 0) {
            allocator.free(self.csa2_modes);
            self.csa2_modes = &.{};
        }
        if (self.indexer_types.len > 0) {
            allocator.free(self.indexer_types);
            self.indexer_types = &.{};
        }
        if (self.expert_swiglu_limit_list.len > 0) {
            allocator.free(self.expert_swiglu_limit_list);
            self.expert_swiglu_limit_list = &.{};
        }
        if (self.share_expert_swiglu_limit_list.len > 0) {
            allocator.free(self.share_expert_swiglu_limit_list);
            self.share_expert_swiglu_limit_list = &.{};
        }
        if (self.ple_layer_ids.len > 0) {
            allocator.free(self.ple_layer_ids);
            self.ple_layer_ids = &.{};
        }
        if (self.compress_ratios.len > 0) {
            allocator.free(self.compress_ratios);
            self.compress_ratios = &.{};
        }
        if (self.kv_source_layer_ids.len > 0) {
            allocator.free(self.kv_source_layer_ids);
            self.kv_source_layer_ids = &.{};
        }
        if (self.index_source_layer_ids.len > 0) {
            allocator.free(self.index_source_layer_ids);
            self.index_source_layer_ids = &.{};
        }
        if (self.engram_layer_ids.len > 0) {
            allocator.free(self.engram_layer_ids);
            self.engram_layer_ids = &.{};
        }
        if (self.dspark_target_layer_ids.len > 0) {
            allocator.free(self.dspark_target_layer_ids);
            self.dspark_target_layer_ids = &.{};
        }
        for (self.ple_shard_files) |s| allocator.free(s);
        if (self.ple_shard_files.len > 0) {
            allocator.free(self.ple_shard_files);
            self.ple_shard_files = &.{};
        }
        if (self.mtp_amf_file) |s| {
            allocator.free(s);
            self.mtp_amf_file = null;
        }
        if (self.mtp_config_file) |s| {
            allocator.free(s);
            self.mtp_config_file = null;
        }
        if (self.dspark_amf_file) |s| {
            allocator.free(s);
            self.dspark_amf_file = null;
        }
        if (self.dspark_config_file) |s| {
            allocator.free(s);
            self.dspark_config_file = null;
        }
        self.m82_cfg.deinit(allocator);
    }

    pub fn layerFfnKind(self: GraphConfig, layer_idx: usize) FfnKind {
        if (layer_idx < self.layer_ffn_kinds.len) return self.layer_ffn_kinds[layer_idx];
        return self.axes.ffn_kind;
    }

    pub fn hasDenseFfn(self: GraphConfig) bool {
        if (self.layer_ffn_kinds.len > 0) {
            for (self.layer_ffn_kinds) |fk| if (fk == .dense_swiglu) return true;
            return false;
        }
        return self.axes.ffn_kind == .dense_swiglu;
    }

    pub fn hasMoeFfn(self: GraphConfig) bool {
        if (self.layer_ffn_kinds.len > 0) {
            for (self.layer_ffn_kinds) |fk| if (fk == .moe_swiglu) return true;
            return false;
        }
        return self.axes.ffn_kind == .moe_swiglu;
    }

    pub fn globalVHeadDim(self: GraphConfig) u32 {
        return if (self.v_head_dim > 0) self.v_head_dim else self.head_dim;
    }

    pub fn globalVDim(self: GraphConfig) u32 {
        return self.num_key_value_heads * self.globalVHeadDim();
    }

    pub fn globalAttnOutDim(self: GraphConfig) u32 {
        return self.num_attention_heads * self.globalVHeadDim();
    }

    pub fn swaQHeads(self: GraphConfig) u32 {
        return if (self.swa_num_attention_heads > 0) self.swa_num_attention_heads else self.num_attention_heads;
    }

    pub fn swaKvHeads(self: GraphConfig) u32 {
        return if (self.swa_num_key_value_heads > 0) self.swa_num_key_value_heads else self.num_key_value_heads;
    }

    pub fn swaKHeadDim(self: GraphConfig) u32 {
        return if (self.swa_head_dim > 0) self.swa_head_dim else self.head_dim;
    }

    pub fn swaVHeadDim(self: GraphConfig) u32 {
        return if (self.swa_v_head_dim > 0) self.swa_v_head_dim else self.globalVHeadDim();
    }

    pub fn swaQDim(self: GraphConfig) u32 {
        return self.swaQHeads() * self.swaKHeadDim();
    }

    pub fn swaKDim(self: GraphConfig) u32 {
        return self.swaKvHeads() * self.swaKHeadDim();
    }

    pub fn swaVDim(self: GraphConfig) u32 {
        return self.swaKvHeads() * self.swaVHeadDim();
    }

    pub fn swaAttnOutDim(self: GraphConfig) u32 {
        return self.swaQHeads() * self.swaVHeadDim();
    }

    pub fn swaRopeTheta(self: GraphConfig) f32 {
        return if (self.swa_rope_theta > 0.0) self.swa_rope_theta else self.rope_theta;
    }

    pub fn effectiveSlidingWindow(self: GraphConfig) u32 {
        if (self.sliding_window > 0) return self.sliding_window;
        if (self.swa_window > 0) return self.swa_window;
        return hybrid.QSA_SWA_WINDOW_TOKENS;
    }

    pub fn effectiveRotaryDim(self: GraphConfig, k_head_dim: u32) u32 {
        if (self.partial_rotary_factor > 0.0 and self.partial_rotary_factor < 0.9999) {
            const raw: u32 = @intFromFloat(@floor(@as(f64, @floatFromInt(k_head_dim)) * @as(f64, self.partial_rotary_factor)));
            const even = raw & ~@as(u32, 1);
            if (even > 0 and even <= k_head_dim) return even;
        }
        return k_head_dim;
    }

    pub fn usesG26GlobalGqa(self: GraphConfig) bool {
        const vd = self.globalVHeadDim();
        return self.head_dim != vd or
            (self.head_dim != 64 and self.head_dim != 128) or
            self.partial_rotary_factor < 0.9999 or
            self.attention_value_scale != 1.0 or
            self.add_full_attention_sink_bias or
            self.rmsnorm_unit_offset or
            self.is_mimo_v2 or
            self.is_qwen3_5;
    }

    pub fn isCausalEncDec(self: GraphConfig) bool {
        return self.axes.backbone_kind == .causal_enc_dec;
    }

    pub fn layerTopK(self: GraphConfig, layer_idx: usize) u32 {
        if (self.axes.backbone_kind == .causal_enc_dec) {
            if (layer_idx < self.num_encoder_layers) {
                return if (self.encoder_moe_top_k > 0) self.encoder_moe_top_k else self.num_experts_per_tok;
            }
            return if (self.decoder_moe_top_k > 0) self.decoder_moe_top_k else self.num_experts_per_tok;
        }
        return self.num_experts_per_tok;
    }

    pub fn maxLayerTopK(self: GraphConfig) u32 {
        return @max(self.num_experts_per_tok, @max(self.encoder_moe_top_k, self.decoder_moe_top_k));
    }

    pub fn engramOrdersSlice(self: *const GraphConfig) []const u8 {
        return self.engram_orders[0..self.engram_num_heads];
    }

    pub fn mlaQDim(self: GraphConfig) u32 {
        return self.num_attention_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim);
    }

    pub fn mlaKvADim(self: GraphConfig) u32 {
        return self.kv_lora_rank + self.qk_rope_head_dim;
    }

    pub fn mlaKvBDim(self: GraphConfig) u32 {
        return self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim);
    }

    pub fn mlaVDim(self: GraphConfig) u32 {
        return self.num_attention_heads * self.v_head_dim;
    }

    pub fn qDim(self: GraphConfig) u32 {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: GraphConfig) u32 {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn gdnQkDim(self: GraphConfig) u32 {
        return self.linear_num_key_heads * self.linear_key_head_dim;
    }

    pub fn gdnVDim(self: GraphConfig) u32 {
        return self.linear_num_value_heads * self.linear_value_head_dim;
    }

    pub fn kdaQkvDim(self: GraphConfig) u32 {
        return self.kda_num_heads * self.kda_head_dim;
    }

    pub fn effectiveKdaLoraRank(self: GraphConfig) u32 {
        return if (self.kda_lora_rank > 0) self.kda_lora_rank else self.kda_head_dim;
    }

    pub fn mlaGateDim(self: GraphConfig) u32 {
        return if (self.mla_gate_head_wise) self.num_attention_heads else self.mlaVDim();
    }

    pub fn layerExpertSwigluLimit(self: GraphConfig, layer_idx: usize) f32 {
        if (layer_idx < self.expert_swiglu_limit_list.len) return self.expert_swiglu_limit_list[layer_idx];
        return self.swiglu_limit;
    }

    pub fn layerSharedSwigluLimit(self: GraphConfig, layer_idx: usize) f32 {
        if (layer_idx < self.share_expert_swiglu_limit_list.len) return self.share_expert_swiglu_limit_list[layer_idx];
        return self.layerExpertSwigluLimit(layer_idx);
    }

    pub fn dsaIndexerMode(self: GraphConfig, layer_idx: usize) DsaIndexerMode {
        if (layer_idx < self.indexer_types.len) return self.indexer_types[layer_idx];
        if (self.index_n_heads == 0 or self.index_head_dim == 0) return .none;
        if (self.index_topk_freq <= 1) return .full;
        const shifted: i64 = @max(@as(i64, @intCast(layer_idx)) - @as(i64, @intCast(self.index_skip_topk_offset)) + 1, 0);
        return if (@mod(shifted, @as(i64, @intCast(self.index_topk_freq))) == 0) .full else .shared;
    }

    pub fn validate(self: GraphConfig) ConfigError!void {
        if (self.vocab_size == 0 or self.hidden_size == 0 or self.num_hidden_layers == 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0 or
            !std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0 or
            !std.math.isFinite(self.yarn.factor) or self.yarn.factor <= 0.0 or
            !std.math.isFinite(self.yarn.beta_fast) or self.yarn.beta_fast <= 0.0 or
            !std.math.isFinite(self.yarn.beta_slow) or self.yarn.beta_slow <= 0.0)
        {
            return error.InvalidConfig;
        }
        if (self.yarn.mscale) |m| {
            if (!std.math.isFinite(m) or m <= 0.0) return error.InvalidConfig;
        }
        if (self.m82_family != .none) {
            if (self.m82_family.isInkling2()) {
                if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or self.head_dim == 0) return error.InvalidConfig;
                if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidConfig;
                if ((self.head_dim % 4) != 0 or self.head_dim > ink_gpu.MAX_INKLING2_HEAD_DIM) return error.InvalidConfig;
                if (self.num_experts == 0 or self.num_experts > moe.MAX_EXPERTS) return error.InvalidConfig;
                if (self.num_experts_per_tok == 0 or self.num_experts_per_tok > moe.MAX_TOP_K or self.num_experts_per_tok > self.num_experts) return error.InvalidConfig;
                if (self.intermediate_size == 0) return error.InvalidConfig;
            } else if (self.m82_family.isHy4()) {
                if (self.num_attention_heads == 0 or self.kv_lora_rank == 0 or self.q_lora_rank == 0 or
                    self.qk_nope_head_dim == 0 or self.v_head_dim == 0)
                {
                    return error.InvalidConfig;
                }
                if ((self.kv_lora_rank % 2) != 0 or self.kv_lora_rank > ink_gpu.MAX_HY4_KV_LORA_RANK) return error.InvalidConfig;
                if ((self.qk_rope_head_dim % 2) != 0 or self.qk_rope_head_dim > 256) return error.InvalidConfig;
            }
            try self.axes.loop_schedule.validate(self.num_hidden_layers);
            return;
        }
        if (self.axes.layer_attention_kinds.len != self.num_hidden_layers) return error.InvalidConfig;
        if (self.axes.backbone_kind == .causal_enc_dec) {
            if (self.num_encoder_layers == 0 or self.num_decoder_layers == 0) return error.InvalidConfig;
            if (self.num_encoder_layers + self.num_decoder_layers != self.num_hidden_layers) return error.InvalidConfig;
        }
        if (self.axes.hasQsa() or self.axes.hasGqa()) {
            if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or self.head_dim == 0) return error.InvalidConfig;
            if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidConfig;
            if ((self.head_dim % 4) != 0 or self.head_dim > hybrid.MAX_QSA_HEAD_DIM) return error.InvalidConfig;
            const gvd = self.globalVHeadDim();
            if (gvd == 0 or (gvd % 4) != 0 or gvd > hybrid.MAX_QSA_HEAD_DIM) return error.InvalidConfig;
        }
        if (self.axes.hasSwa()) {
            const sq = self.swaQHeads();
            const skv = self.swaKvHeads();
            const skd = self.swaKHeadDim();
            const svd = self.swaVHeadDim();
            if (sq == 0 or skv == 0 or skd == 0 or svd == 0) return error.InvalidConfig;
            if ((sq % skv) != 0) return error.InvalidConfig;
            if ((skd % 4) != 0 or skd > hybrid.MAX_QSA_HEAD_DIM) return error.InvalidConfig;
            if ((svd % 4) != 0 or svd > hybrid.MAX_QSA_HEAD_DIM) return error.InvalidConfig;
        }
        if (self.axes.hasMlaCsa2()) {
            if (self.num_attention_heads == 0 or self.kv_lora_rank == 0 or self.q_lora_rank == 0 or
                self.qk_nope_head_dim == 0 or self.v_head_dim == 0)
            {
                return error.InvalidConfig;
            }
            if ((self.kv_lora_rank % 32) != 0 or self.kv_lora_rank > hybrid.MAX_MLA_LATENT_DIM) return error.InvalidConfig;
            if ((self.qk_rope_head_dim % 2) != 0 or self.qk_rope_head_dim > hybrid.MAX_MLA_ROPE_DIM) return error.InvalidConfig;
            if (self.csa2_modes.len != self.num_hidden_layers) return error.InvalidConfig;
            if (self.csa2_block_tokens == 0 or self.csa2_top_k_blocks == 0 or self.csa2_top_k_blocks > hybrid.CSA2_MAX_TOP_K_BLOCKS) {
                return error.InvalidConfig;
            }
            // Verify every MLA layer has a preceding `Full` KV owner within its own phase.
            var has_phase_full = false;
            var has_phase_idx = false;
            for (0..self.num_hidden_layers) |l| {
                if (self.axes.backbone_kind == .causal_enc_dec and l == self.num_encoder_layers) {
                    has_phase_full = false;
                    has_phase_idx = false;
                }
                if (self.axes.layer_attention_kinds[l] != .mla_csa2) continue;
                switch (self.csa2_modes[l]) {
                    .full => {
                        has_phase_full = true;
                        has_phase_idx = true;
                    },
                    .reindex => {
                        if (!has_phase_full) return error.InvalidConfig;
                        has_phase_idx = true;
                    },
                    .reuse => {
                        if (!has_phase_full or !has_phase_idx) return error.InvalidConfig;
                    },
                }
            }
        }
        if (self.axes.hasGdn()) {
            if (self.linear_num_key_heads == 0 or self.linear_num_value_heads == 0 or
                self.linear_key_head_dim == 0 or self.linear_value_head_dim == 0) return error.InvalidConfig;
            if ((self.linear_num_value_heads % self.linear_num_key_heads) != 0) return error.InvalidConfig;
            if (self.linear_key_head_dim > hybrid.MAX_GDN_HEAD_DIM or self.linear_value_head_dim > hybrid.MAX_GDN_HEAD_DIM) {
                return error.InvalidConfig;
            }
            if (self.linear_conv_kernel_dim > 8) return error.InvalidConfig;
        }
        if (self.axes.hasKda()) {
            if (self.kda_num_heads == 0 or self.kda_head_dim == 0) return error.InvalidConfig;
            if (self.kda_head_dim > hybrid.MAX_GDN_HEAD_DIM) return error.InvalidConfig;
            if (self.linear_conv_kernel_dim > 8) return error.InvalidConfig;
        }
        if (self.axes.hasMlaDsa()) {
            if (self.num_attention_heads == 0 or self.kv_lora_rank == 0 or self.q_lora_rank == 0 or
                self.qk_nope_head_dim == 0 or self.v_head_dim == 0)
            {
                return error.InvalidConfig;
            }
            if (self.kv_lora_rank > hybrid.MAX_MLA_LATENT_DIM) return error.InvalidConfig;
            if ((self.qk_rope_head_dim % 2) != 0 or self.qk_rope_head_dim > hybrid.MAX_MLA_ROPE_DIM) return error.InvalidConfig;
            if (self.indexer_types.len > 0 and self.indexer_types.len != self.num_hidden_layers) return error.InvalidConfig;
            var has_any_indexer = false;
            var has_prev_full_dsa = false;
            for (0..self.num_hidden_layers) |l| {
                if (self.axes.layer_attention_kinds[l] != .mla_dsa) continue;
                switch (self.dsaIndexerMode(l)) {
                    .full => {
                        has_any_indexer = true;
                        has_prev_full_dsa = true;
                    },
                    .shared => {
                        has_any_indexer = true;
                        if (!has_prev_full_dsa) return error.InvalidConfig;
                    },
                    .none => {},
                }
            }
            if (has_any_indexer) {
                if (self.index_n_heads == 0 or self.index_head_dim == 0) return error.InvalidConfig;
                if (self.index_kpool == 0 or self.index_kpool > 8) return error.InvalidConfig;
            }
        }
        if (self.layer_ffn_kinds.len > 0 and self.layer_ffn_kinds.len != self.num_hidden_layers) {
            return error.InvalidConfig;
        }
        if (self.hasDenseFfn()) {
            if (self.intermediate_size == 0) return error.InvalidConfig;
        }
        if (self.hasMoeFfn()) {
            if (self.num_experts == 0 or self.num_experts > moe.MAX_EXPERTS) return error.InvalidConfig;
            const max_tk = self.maxLayerTopK();
            if (max_tk == 0 or max_tk > moe.MAX_TOP_K or max_tk > self.num_experts) return error.InvalidConfig;
            if (self.axes.backbone_kind == .causal_enc_dec) {
                const enc_tk = self.layerTopK(0);
                const dec_tk = self.layerTopK(self.num_encoder_layers);
                if (enc_tk == 0 or enc_tk > moe.MAX_TOP_K or enc_tk > self.num_experts) return error.InvalidConfig;
                if (dec_tk == 0 or dec_tk > moe.MAX_TOP_K or dec_tk > self.num_experts) return error.InvalidConfig;
            }
            if (self.moe_intermediate_size == 0) return error.InvalidConfig;
            if (self.axes.has_shared_expert and self.shared_expert_intermediate_size == 0) return error.InvalidConfig;
        }
        if (self.axes.residual_kind == .gated_4branch and self.axes.residual_branches != hybrid.GR_NUM_BRANCHES) {
            return error.InvalidConfig;
        }
        if (self.axes.residual_kind == .mhc_single_pass) {
            if (self.mhc_num_streams < hybrid.MIN_MHC_STREAMS or self.mhc_num_streams > hybrid.MAX_MHC_STREAMS) {
                return error.InvalidConfig;
            }
        }
        if (self.axes.residual_kind == .mhc_sinkhorn20) {
            if (self.mhc_num_streams != 4) return error.InvalidConfig;
        }
        if (self.axes.memory_lookup_kind == .ple_ngram) {
            if (!self.is_qwen4_exp and self.ple_embed_dim != 0 and self.ple_embed_dim != self.hidden_size) return error.InvalidConfig;
        } else if (self.axes.memory_lookup_kind == .engram) {
            const min_eng_heads: u8 = if (self.engram_max_ngram_size > 0 or self.engram_layer_ids.len > 0) 1 else ple_mod.ENGRAM_MIN_HEADS;
            if (self.engram_num_heads < min_eng_heads or self.engram_num_heads > ple_mod.ENGRAM_MAX_HEADS) {
                return error.InvalidConfig;
            }
            for (self.engram_orders[0..self.engram_num_heads]) |ord| {
                if (ord < ple_mod.ENGRAM_MIN_ORDER or ord > ple_mod.ENGRAM_MAX_ORDER) return error.InvalidConfig;
            }
        }
        try self.axes.loop_schedule.validate(self.num_hidden_layers);
    }

    /// Lightweight detector telling CLI / server whether a `config.json` requires
    /// the composable `GraphModel` executor (`qwen4_exp`, `deepseek41`, `LoopLM`,
    /// `Step-LoRA`, hybrid GDN/QSA/MLA-CSA2, 4-branch GR, Mega-mHC, PLE/Engram,
    /// or `max_loops > 1`).
    pub fn isGraphConfigJson(json_bytes: []const u8) bool {
        if (m82_rt.M82Config.isM82ConfigJson(json_bytes)) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mimo_v2\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mimo_v2_flash\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mimo2\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"qwen3_5\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"qwen3_5_text\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"glm_moe_dsa\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"glm5_next\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"glm5_next_text\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"bailing_hybrid\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"bailing_moe_v3\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mla_attention\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"no_kda_lora\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mla_gated_proj\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"deepseek_sparse_attention\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"kda_linear\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mla_dsa\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mhc_sinkhorn20\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"index_topk_freq\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"index_kpool\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"sliding_attention\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"sliding_window_attention\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"linear_attention\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"rmsnorm_unit_offset\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"attn_output_gate\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"add_swa_attention_sink_bias\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"qwen4_exp\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"qwen4_exp_text\"") != null) return true;
        // M9.11 (`W32`): `Qwen4-35B-A3B` ships `model_type = "qwen4_moe"`.
        if (std.mem.indexOf(u8, json_bytes, "\"qwen4_moe\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"qwen4_moe_text\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"qwen_sparse_attention\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"deepseek41\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"deepseek_v41\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"deepseek_v41_text\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"sqrtsoftplus\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"o_lora_rank\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"compress_ratios\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"hc_lowrank\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"causal_enc_dec\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mla_csa2\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"mhc_single_pass\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"engram\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"looplm\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"gated_deltanet\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"qsa_sparse\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"gated_4branch\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"ple_ngram\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"native_recurrent\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"gated_loop_adapter\"") != null) return true;
        if (std.mem.indexOf(u8, json_bytes, "\"sme2_step_lora\"") != null) return true;
        return false;
    }

    pub fn fromJson(allocator: std.mem.Allocator, json_bytes: []const u8) ConfigError!GraphConfig {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch {
            return error.InvalidJson;
        };
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const root = parsed.value.object;
        const obj = if (root.get("text_config")) |tc|
            if (tc == .object) tc.object else root
        else
            root;

        const num_layers = jsonU32(obj, "num_hidden_layers") orelse jsonU32(obj, "n_layers") orelse return error.InvalidConfig;
        const vocab_size = jsonU32(obj, "vocab_size") orelse return error.InvalidConfig;
        const hidden_size = jsonU32(obj, "hidden_size") orelse jsonU32(obj, "dim") orelse return error.InvalidConfig;
        const num_attn_heads = jsonU32(obj, "num_attention_heads") orelse jsonU32(obj, "n_heads") orelse 0;
        const num_kv_heads = jsonU32(obj, "num_key_value_heads") orelse num_attn_heads;
        const head_dim = jsonU32(obj, "head_dim") orelse
            if (num_attn_heads > 0) (hidden_size / num_attn_heads) else 0;

        const model_type = jsonStr(obj, "model_type") orelse jsonStr(root, "model_type") orelse "";
        const root_model_type = jsonStr(root, "model_type") orelse "";
        const m82_family = m82_rt.M82Config.detectFamily(root, obj);
        const is_qwen4 = std.mem.eql(u8, model_type, "qwen4_exp") or
            std.mem.eql(u8, model_type, "qwen4_exp_text") or
            std.mem.eql(u8, root_model_type, "qwen4_exp") or
            std.mem.eql(u8, root_model_type, "qwen4_exp_text") or
            // M9.11 (`W32`): `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`) shares the
            // `qwen4_exp` hybrid GDN/QSA + 4-branch GR + PLE backbone at 35B scale.
            std.mem.eql(u8, model_type, "qwen4_moe") or
            std.mem.eql(u8, model_type, "qwen4_moe_text") or
            std.mem.eql(u8, root_model_type, "qwen4_moe") or
            std.mem.eql(u8, root_model_type, "qwen4_moe_text");
        const is_deepseek41 = std.mem.eql(u8, model_type, "deepseek41") or
            std.mem.eql(u8, model_type, "deepseek_v41") or
            std.mem.eql(u8, model_type, "deepseek_v41_text") or
            std.mem.eql(u8, root_model_type, "deepseek41") or
            std.mem.eql(u8, root_model_type, "deepseek_v41") or
            std.mem.eql(u8, root_model_type, "deepseek_v41_text");
        const is_mimo_v2 = std.mem.eql(u8, model_type, "mimo_v2") or
            std.mem.eql(u8, model_type, "mimo_v2_flash") or
            std.mem.eql(u8, model_type, "mimo2") or
            std.mem.eql(u8, root_model_type, "mimo_v2") or
            std.mem.eql(u8, root_model_type, "mimo_v2_flash") or
            std.mem.eql(u8, root_model_type, "mimo2");
        const is_qwen3_5 = std.mem.eql(u8, model_type, "qwen3_5") or
            std.mem.eql(u8, model_type, "qwen3_5_text") or
            std.mem.eql(u8, root_model_type, "qwen3_5") or
            std.mem.eql(u8, root_model_type, "qwen3_5_text");
        const is_glm_moe_dsa = std.mem.eql(u8, model_type, "glm_moe_dsa") or
            std.mem.eql(u8, root_model_type, "glm_moe_dsa");
        const is_glm5_next = std.mem.eql(u8, model_type, "glm5_next") or
            std.mem.eql(u8, model_type, "glm5_next_text") or
            std.mem.eql(u8, root_model_type, "glm5_next") or
            std.mem.eql(u8, root_model_type, "glm5_next_text");
        const is_bailing_hybrid = std.mem.eql(u8, model_type, "bailing_hybrid") or
            std.mem.eql(u8, root_model_type, "bailing_hybrid") or
            std.mem.eql(u8, model_type, "bailing_moe_v3") or
            std.mem.eql(u8, root_model_type, "bailing_moe_v3");
        const linear_attn_kind = jsonStr(obj, "linear_attn_kind") orelse jsonStr(root, "linear_attn_kind") orelse "";
        const is_kda_family = is_glm5_next or is_bailing_hybrid or std.mem.eql(u8, linear_attn_kind, "kda");
        const is_looplm = std.mem.eql(u8, model_type, "looplm") or
            std.mem.eql(u8, model_type, "huginn") or
            std.mem.eql(u8, model_type, "ouro");
        const raw_num_experts: u32 = jsonU32(obj, "num_experts") orelse
            jsonU32(obj, "n_routed_experts") orelse
            jsonU32(obj, "num_local_experts") orelse 0;
        var m82_cfg = if (m82_family != .none)
            try m82_rt.M82Config.parseFromJson(allocator, m82_family, root, obj, num_layers, raw_num_experts)
        else
            m82_rt.M82Config{};
        errdefer m82_cfg.deinit(allocator);

        var backbone_kind: BackboneKind = if (is_deepseek41) .causal_enc_dec else .decoder_only;
        if (jsonStr(obj, "backbone_kind") orelse jsonStr(root, "backbone_kind")) |s| {
            backbone_kind = BackboneKind.parse(s) catch return error.UnsupportedOperatorAxis;
        }
        var ffn_kind: FfnKind = if (raw_num_experts > 0) .moe_swiglu else .dense_swiglu;
        var layer_ffn_kinds: []FfnKind = &.{};
        errdefer if (layer_ffn_kinds.len > 0) allocator.free(layer_ffn_kinds);
        if (raw_num_experts > 0) {
            if (obj.get("mlp_layer_types") orelse root.get("mlp_layer_types")) |mlt_val| {
                if (mlt_val == .array and mlt_val.array.items.len == num_layers) {
                    layer_ffn_kinds = try allocator.alloc(FfnKind, num_layers);
                    for (mlt_val.array.items, 0..) |item, l| {
                        if (item == .string and (std.mem.eql(u8, item.string, "dense") or std.mem.eql(u8, item.string, "dense_swiglu"))) {
                            layer_ffn_kinds[l] = .dense_swiglu;
                        } else {
                            layer_ffn_kinds[l] = .moe_swiglu;
                        }
                    }
                }
            } else if (obj.get("moe_layer_freq") orelse root.get("moe_layer_freq")) |mlf_val| {
                if (mlf_val == .array and mlf_val.array.items.len == num_layers) {
                    layer_ffn_kinds = try allocator.alloc(FfnKind, num_layers);
                    for (mlf_val.array.items, 0..) |item, l| {
                        const freq = jsonItemU32(item) orelse 1;
                        layer_ffn_kinds[l] = if (freq > 0) .moe_swiglu else .dense_swiglu;
                    }
                }
            } else if (obj.get("mlp_only_layers") orelse root.get("mlp_only_layers")) |mol_val| {
                if (mol_val == .array and mol_val.array.items.len > 0) {
                    layer_ffn_kinds = try allocator.alloc(FfnKind, num_layers);
                    @memset(layer_ffn_kinds, .moe_swiglu);
                    for (mol_val.array.items) |item| {
                        if (jsonItemU32(item)) |dl| {
                            if (dl < num_layers) layer_ffn_kinds[dl] = .dense_swiglu;
                        }
                    }
                }
            }
            if (layer_ffn_kinds.len == 0) {
                if (jsonU32(obj, "first_k_dense_replace") orelse jsonU32(root, "first_k_dense_replace")) |fkd| {
                    if (fkd > 0) {
                        layer_ffn_kinds = try allocator.alloc(FfnKind, num_layers);
                        for (0..num_layers) |l| {
                            layer_ffn_kinds[l] = if (l < fkd) .dense_swiglu else .moe_swiglu;
                        }
                    }
                } else if (is_mimo_v2 and num_layers > 1 and (jsonU32(obj, "intermediate_size") orelse 0) > 0) {
                    // Canonical MiMo-V2.6 layout when `moe_layer_freq` is omitted: dense L0 + MoE L1..N-1.
                    layer_ffn_kinds = try allocator.alloc(FfnKind, num_layers);
                    @memset(layer_ffn_kinds, .moe_swiglu);
                    layer_ffn_kinds[0] = .dense_swiglu;
                }
            }
        }
        const n_shared_experts: u32 = jsonU32(obj, "n_shared_experts") orelse jsonU32(obj, "num_shared_experts") orelse 0;
        const raw_shared_inter_direct: u32 = jsonU32(obj, "shared_expert_intermediate_size") orelse 0;
        const raw_shared_inter_per_expert: u32 = jsonU32(obj, "moe_shared_expert_intermediate_size") orelse 0;
        var has_shared_expert: bool = jsonBool(obj, "has_shared_expert") orelse
            ((raw_shared_inter_direct > 0) or (raw_shared_inter_per_expert > 0) or (n_shared_experts > 0));
        const has_mhc_s20_flag: bool = (jsonBool(obj, "mhc") orelse false) or
            ((jsonU32(obj, "hc_mult") orelse 0) > 1) or is_glm5_next;
        const mhc_num_streams: u32 = jsonU32(obj, "hc_mult") orelse
            jsonU32(obj, "mhc_num_streams") orelse hybrid.DEFAULT_MHC_STREAMS;
        var residual_branches: u32 = jsonU32(obj, "hc_count") orelse jsonU32(obj, "residual_branches") orelse
            (if (is_deepseek41 or has_mhc_s20_flag) mhc_num_streams else if (is_qwen4) @as(u32, 4) else 1);
        var residual_kind: ResidualKind = if (has_mhc_s20_flag)
            .mhc_sinkhorn20
        else if (is_deepseek41)
            .mhc_single_pass
        else if (residual_branches == 4)
            .gated_4branch
        else
            .single_stream;
        if (jsonStr(obj, "residual_kind") orelse jsonStr(root, "residual_kind")) |s| {
            residual_kind = ResidualKind.parse(s) catch return error.UnsupportedOperatorAxis;
        }
        var mem_kind: MemoryLookupKind = if (is_deepseek41)
            .engram
        else if (obj.get("ple") != null or root.get("ple") != null or obj.get("ple_layer_ids") != null or root.get("ple_layer_ids") != null)
            .ple_ngram
        else
            .none;
        if (jsonStr(obj, "memory_lookup_kind") orelse jsonStr(root, "memory_lookup_kind")) |s| {
            mem_kind = MemoryLookupKind.parse(s) catch return error.UnsupportedOperatorAxis;
        }

        const layer_attns = try allocator.alloc(AttentionKind, num_layers);
        errdefer allocator.free(layer_attns);
        const full_interval = jsonU32(obj, "full_attention_interval") orelse 4;
        const bailing_group_size = @max(@as(u32, 1), jsonU32(obj, "layer_group_size") orelse 8);
        const bailing_full_tail_start = (num_layers / bailing_group_size) * bailing_group_size;
        for (0..num_layers) |l| {
            layer_attns[l] = if (is_deepseek41)
                .mla_csa2
            else if (is_glm_moe_dsa)
                .mla_dsa
            else if (is_bailing_hybrid)
                (if (((l + 1) % bailing_group_size) == 0 or l >= bailing_full_tail_start) .mla_dsa else .kda_linear)
            else if (is_glm5_next)
                (if (((l + 1) % full_interval) == 0) .mla_dsa else .kda_linear)
            else if (is_qwen4)
                (if (((l + 1) % full_interval) == 0) .qsa_sparse else .gated_deltanet)
            else if (is_qwen3_5)
                (if (((l + 1) % full_interval) == 0) .gqa_full else .gated_deltanet)
            else
                .gqa_full;
        }

        // Override from `linear_attn_config.{kda_layers,full_attn_layers}` if present on `glm5_next`.
        var kda_num_heads: u32 = jsonU32(obj, "kda_num_heads") orelse jsonU32(obj, "linear_num_heads") orelse 0;
        var kda_head_dim: u32 = jsonU32(obj, "kda_head_dim") orelse jsonU32(obj, "linear_head_dim") orelse 0;
        var kda_lora_rank: u32 = jsonU32(obj, "kda_lora_rank") orelse jsonU32(obj, "linear_lora_rank") orelse 0;
        var kda_lower_bound: f32 = jsonF32(obj, "kda_lower_bound") orelse jsonF32(obj, "linear_lower_bound") orelse jsonF32(obj, "gate_lower_bound") orelse -5.0;
        var linear_conv_kernel_dim: u32 = jsonU32(obj, "linear_conv_kernel_dim") orelse
            jsonU32(obj, "short_conv_kernel_size") orelse 4;
        if (obj.get("linear_attn_config") orelse root.get("linear_attn_config")) |lac_val| {
            if (lac_val == .object) {
                const lac = lac_val.object;
                if (jsonU32(lac, "num_heads")) |nh| kda_num_heads = nh;
                if (jsonU32(lac, "head_dim")) |hd| kda_head_dim = hd;
                if (jsonU32(lac, "lora_rank")) |lr| kda_lora_rank = lr;
                if (jsonF32(lac, "gate_lower_bound")) |lb| kda_lower_bound = lb;
                if (jsonU32(lac, "short_conv_kernel_size")) |ck| linear_conv_kernel_dim = ck;
                if (lac.get("kda_layers")) |kl_val| {
                    if (kl_val == .array) {
                        for (kl_val.array.items) |item| {
                            if (jsonItemU32(item)) |li| {
                                if (li < num_layers) layer_attns[li] = .kda_linear;
                            }
                        }
                    }
                }
                if (lac.get("full_attn_layers")) |fl_val| {
                    if (fl_val == .array) {
                        for (fl_val.array.items) |item| {
                            if (jsonItemU32(item)) |li| {
                                if (li < num_layers) layer_attns[li] = .mla_dsa;
                            }
                        }
                    }
                }
            }
        }

        // Override from `hybrid_layer_pattern` (raw HF `MiMo-V2.6`: 0 = full_attention, 1 = sliding_attention).
        if (m82_family == .none) {
            if (obj.get("hybrid_layer_pattern") orelse root.get("hybrid_layer_pattern")) |hlp_val| {
                if (hlp_val == .array and hlp_val.array.items.len == num_layers) {
                    for (hlp_val.array.items, 0..) |item, l| {
                        const pat = jsonItemU32(item) orelse 0;
                        layer_attns[l] = if (pat == 1) .swa_ring else .gqa_full;
                    }
                }
            }
        }

        // Override from `layer_types` if provided (skip M8.2 custom strings handled by `M82Config`).
        if (m82_family == .none) {
            if (obj.get("layer_types") orelse root.get("layer_types")) |lt_val| {
                if (lt_val == .array and lt_val.array.items.len == num_layers) {
                    for (lt_val.array.items, 0..) |item, l| {
                        if (item == .string) {
                            if (is_kda_family and std.mem.eql(u8, item.string, "linear_attention")) {
                                layer_attns[l] = .kda_linear;
                            } else if ((is_glm5_next or is_bailing_hybrid) and std.mem.eql(u8, item.string, "full_attention")) {
                                layer_attns[l] = .mla_dsa;
                            } else if (is_qwen4 and (std.mem.eql(u8, item.string, "full_attention") or std.mem.eql(u8, item.string, "qwen_sparse_attention"))) {
                                layer_attns[l] = .qsa_sparse;
                            } else {
                                layer_attns[l] = AttentionKind.parse(item.string) catch return error.UnsupportedOperatorAxis;
                            }
                        }
                    }
                }
            }
        }
        if (is_kda_family) {
            if (kda_num_heads == 0) kda_num_heads = num_attn_heads;
            if (kda_head_dim == 0) kda_head_dim = head_dim;
        }

        // Override from canonical `operator_axes` if present (non-M8.2).
        if (m82_family == .none) {
            if (obj.get("operator_axes") orelse root.get("operator_axes")) |oa_val| {
                if (oa_val == .object) {
                    const oa = oa_val.object;
                    if (jsonStr(oa, "backbone_kind")) |s| {
                        backbone_kind = BackboneKind.parse(s) catch return error.UnsupportedOperatorAxis;
                    }
                    if (jsonStr(oa, "ffn_kind")) |s| {
                        ffn_kind = FfnKind.parse(s) catch return error.UnsupportedOperatorAxis;
                    }
                    if (jsonBool(oa, "has_shared_expert")) |b| has_shared_expert = b;
                    if (jsonStr(oa, "residual_kind")) |s| {
                        residual_kind = ResidualKind.parse(s) catch return error.UnsupportedOperatorAxis;
                    }
                    if (jsonU32(oa, "residual_branches")) |rb| residual_branches = rb;
                    if (jsonStr(oa, "memory_lookup_kind")) |s| {
                        mem_kind = MemoryLookupKind.parse(s) catch return error.UnsupportedOperatorAxis;
                    }
                    if (oa.get("layer_attention_kinds")) |lak| {
                        if (lak == .array and lak.array.items.len == num_layers) {
                            for (lak.array.items, 0..) |item, l| {
                                if (item == .string) {
                                    layer_attns[l] = AttentionKind.parse(item.string) catch return error.UnsupportedOperatorAxis;
                                }
                            }
                        }
                    }
                }
            }
        }
        const eff_mhc_streams: u32 = if (residual_kind.usesMhcStreams())
            (jsonU32(obj, "hc_mult") orelse jsonU32(obj, "mhc_num_streams") orelse residual_branches)
        else
            mhc_num_streams;

        // Parse CED (`causal_enc_dec`) encoder/decoder split & MoE top-k.
        const num_encoder_layers: u32 = jsonU32(obj, "num_encoder_layers") orelse
            (if (backbone_kind == .causal_enc_dec) (num_layers / 2) else 0);
        const num_decoder_layers: u32 = jsonU32(obj, "num_decoder_layers") orelse
            (if (backbone_kind == .causal_enc_dec) (num_layers -| num_encoder_layers) else 0);
        const enc_top_k: u32 = jsonU32(obj, "encoder_moe_top_k") orelse 0;
        const dec_top_k: u32 = jsonU32(obj, "decoder_moe_top_k") orelse 0;
        const raw_top_k: u32 = jsonU32(obj, "num_experts_per_tok") orelse jsonU32(obj, "n_activated_experts") orelse @max(enc_top_k, dec_top_k);

        // Parse MLA + CSA2 geometry and per-layer `csa2_modes`.
        const raw_kv_lora_rank: u32 = jsonU32(obj, "kv_lora_rank") orelse 0;
        const q_lora_rank: u32 = jsonU32(obj, "q_lora_rank") orelse 0;
        const raw_qk_rope: u32 = jsonU32(obj, "qk_rope_head_dim") orelse jsonU32(obj, "rope_head_dim") orelse 0;
        const kv_lora_rank: u32 = if (raw_kv_lora_rank > 0)
            raw_kv_lora_rank
        else if (is_deepseek41 and head_dim > 0)
            head_dim
        else
            0;
        const qk_rope_head_dim: u32 = raw_qk_rope;
        const qk_nope_head_dim: u32 = jsonU32(obj, "qk_nope_head_dim") orelse
            (if (is_deepseek41 and head_dim > qk_rope_head_dim) (head_dim - qk_rope_head_dim) else 0);
        const v_head_dim: u32 = jsonU32(obj, "v_head_dim") orelse
            (if (is_deepseek41 and head_dim > 0) head_dim else 0);
        const swa_window: u32 = jsonU32(obj, "swa_window") orelse 0;
        const fp4_kv: bool = jsonBool(obj, "fp4_kv") orelse true;
        const fp4_rope_tail_bytes: u32 = jsonU32(obj, "fp4_rope_tail_bytes") orelse 0;
        const fp4_rope_tail_fmt: hybrid.MlaRopeTailFormat = if (fp4_rope_tail_bytes > 0 and fp4_rope_tail_bytes == qk_rope_head_dim)
            .e4m3
        else
            .f16;

        var has_mla = false;
        for (layer_attns) |ak| {
            if (ak == .mla_csa2) {
                has_mla = true;
                break;
            }
        }
        var csa2_modes: []hybrid.Csa2Mode = &.{};
        errdefer if (csa2_modes.len > 0) allocator.free(csa2_modes);
        if (has_mla or obj.get("csa2_modes") != null or root.get("csa2_modes") != null) {
            csa2_modes = try allocator.alloc(hybrid.Csa2Mode, num_layers);
            for (0..num_layers) |l| {
                const phase_local = if (backbone_kind == .causal_enc_dec and l >= num_encoder_layers)
                    (l - num_encoder_layers)
                else
                    l;
                csa2_modes[l] = if (phase_local == 0)
                    .full
                else if ((phase_local % 3) == 1)
                    .reindex
                else if ((phase_local % 3) == 2)
                    .reuse
                else
                    .full;
            }
            if (obj.get("csa2_modes") orelse root.get("csa2_modes")) |cm_val| {
                if (cm_val != .array or cm_val.array.items.len != num_layers) return error.InvalidConfig;
                for (cm_val.array.items, 0..) |item, l| {
                    if (item != .string) return error.InvalidConfig;
                    if (std.mem.eql(u8, item.string, "full")) {
                        csa2_modes[l] = .full;
                    } else if (std.mem.eql(u8, item.string, "reindex")) {
                        csa2_modes[l] = .reindex;
                    } else if (std.mem.eql(u8, item.string, "reuse")) {
                        csa2_modes[l] = .reuse;
                    } else {
                        return error.InvalidConfig;
                    }
                }
            }
        }

        var has_mla_dsa = false;
        for (layer_attns) |ak| {
            if (ak == .mla_dsa) {
                has_mla_dsa = true;
                break;
            }
        }
        const index_n_heads_parsed: u32 = jsonU32(obj, "index_n_heads") orelse 0;
        const index_head_dim_parsed: u32 = jsonU32(obj, "index_head_dim") orelse 0;
        const index_topk_freq: u32 = jsonU32(obj, "index_topk_freq") orelse 1;
        const index_skip_topk_offset: u32 = jsonU32(obj, "index_skip_topk_offset") orelse 0;
        var indexer_types: []DsaIndexerMode = &.{};
        errdefer if (indexer_types.len > 0) allocator.free(indexer_types);
        if (has_mla_dsa or obj.get("indexer_types") != null or root.get("indexer_types") != null) {
            indexer_types = try allocator.alloc(DsaIndexerMode, num_layers);
            const has_dsa_indexer_dims = (index_n_heads_parsed > 0 and index_head_dim_parsed > 0);
            for (0..num_layers) |l| {
                if (layer_attns[l] != .mla_dsa or !has_dsa_indexer_dims) {
                    indexer_types[l] = .none;
                } else if (index_topk_freq <= 1) {
                    indexer_types[l] = .full;
                } else {
                    const shifted: i64 = @max(@as(i64, @intCast(l)) - @as(i64, @intCast(index_skip_topk_offset)) + 1, 0);
                    indexer_types[l] = if (@mod(shifted, @as(i64, @intCast(index_topk_freq))) == 0) .full else .shared;
                }
            }
            if (obj.get("indexer_types") orelse root.get("indexer_types")) |it_val| {
                if (it_val != .array or it_val.array.items.len != num_layers) return error.InvalidConfig;
                for (it_val.array.items, 0..) |item, l| {
                    if (item != .string) return error.InvalidConfig;
                    indexer_types[l] = DsaIndexerMode.parse(item.string) catch return error.InvalidConfig;
                }
            }
        }

        // Parse `loop_schedule` (or infer from `looplm` / `recurrent_depth`).
        var ls: LoopSchedule = .{
            .mode = .single_pass,
            .start_layer = 0,
            .end_layer = num_layers,
            .max_loops = 1,
        };
        if (obj.get("loop_schedule") orelse root.get("loop_schedule") orelse obj.get("loop_config")) |ls_val| {
            if (ls_val == .object) {
                const lo = ls_val.object;
                if (jsonStr(lo, "mode")) |s| {
                    ls.mode = LoopMode.parse(s) catch return error.InvalidConfig;
                }
                ls.start_layer = jsonU32(lo, "start_layer") orelse jsonU32(lo, "core_start") orelse 0;
                ls.end_layer = jsonU32(lo, "end_layer") orelse jsonU32(lo, "core_end") orelse num_layers;
                ls.max_loops = jsonU32(lo, "max_loops") orelse jsonU32(lo, "num_passes") orelse 1;
                if (ls.max_loops > 1 and ls.mode == .single_pass) {
                    ls.mode = .native_recurrent;
                }
                ls.inject_x_init = jsonBool(lo, "inject_x_init") orelse false;
                if (jsonStr(lo, "adapter_kind")) |s| {
                    ls.adapter_kind = LoopAdapterKind.parse(s) catch return error.InvalidConfig;
                }
                ls.adapter_rank = jsonU32(lo, "adapter_rank") orelse 0;
                ls.adapter_packed_rank = jsonU32(lo, "adapter_packed_rank") orelse
                    if (ls.adapter_rank > 0) @intCast(amf.align64(ls.adapter_rank)) else 0;
                ls.enforce_zero_alpha_r0 = jsonBool(lo, "enforce_zero_alpha_r0") orelse true;
                if (jsonStr(lo, "early_exit_gate")) |s| {
                    ls.early_exit_gate = EarlyExitGateKind.parse(s) catch return error.InvalidConfig;
                }
                if (jsonF32(lo, "early_exit_threshold")) |th| ls.early_exit_threshold = th;
            }
        } else if (is_looplm or (jsonU32(obj, "recurrent_depth") orelse 1) > 1) {
            const prelude = jsonU32(obj, "num_prelude_layers") orelse (if (num_layers >= 3) @as(u32, 1) else 0);
            const coda = jsonU32(obj, "num_coda_layers") orelse (if (num_layers >= 3) @as(u32, 1) else 0);
            ls = .{
                .mode = .native_recurrent,
                .start_layer = @min(prelude, num_layers - 1),
                .end_layer = @max(@min(prelude, num_layers - 1) + 1, num_layers -| coda),
                .max_loops = @max(2, jsonU32(obj, "recurrent_depth") orelse 3),
                .inject_x_init = jsonBool(obj, "inject_x_init") orelse true,
                .adapter_kind = .none,
                .early_exit_gate = .none,
            };
        }

        // Parse YaRN + MRoPE `rope_scaling` / `rope_parameters` (transformers v5).
        var yarn: hybrid.YarnConfig = .{};
        var rope_params_theta: ?f32 = null;
        var partial_rotary_factor: f32 = jsonF32(obj, "partial_rotary_factor") orelse
            jsonF32(root, "partial_rotary_factor") orelse 1.0;
        var mrope_sec: hybrid.MropeSection = if (head_dim == 64)
            hybrid.MropeSection.QWEN38_DEFAULT
        else if (head_dim > 0)
            hybrid.MropeSection.text1d(head_dim)
        else
            hybrid.MropeSection.QWEN38_DEFAULT;
        var mrope_interleaved: bool = true;
        var has_explicit_mrope_sec: bool = false;
        const has_text_config = if (root.get("text_config")) |tc| tc == .object else false;
        var rope_scopes: [2]std.json.ObjectMap = .{ obj, undefined };
        var rope_scope_count: usize = 1;
        if (has_text_config) {
            rope_scopes[0] = root;
            rope_scopes[1] = obj;
            rope_scope_count = 2;
        }
        var seen_yarn_state: ?bool = null;
        for (rope_scopes[0..rope_scope_count]) |scope_obj| {
            const rope_objs = [_]?std.json.Value{ scope_obj.get("rope_parameters"), scope_obj.get("rope_scaling") };
            for (rope_objs) |rs_opt| {
                if (rs_opt) |rs_val| {
                    if (rs_val == .null) continue;
                    if (rs_val != .object) return error.InvalidJson;
                    const rs = rs_val.object;

                    // Fail closed on transformers v5 per-layer-type nested `rope_parameters`
                    // dicts (e.g. `{"full_attention": {...}, "sliding_attention": {...}}`).
                    {
                        var it = rs.iterator();
                        while (it.next()) |entry| {
                            if (entry.value_ptr.* == .object) return error.UnsupportedRopeScaling;
                        }
                    }

                    // Validate `rope_type` (transformers v5) and legacy `type` (v4).
                    // GraphModel supports standard unscaled RoPE (`default`, `mrope`)
                    // and YaRN (`yarn`); fail closed on `linear`, `dynamic`, `llama3`, etc.
                    var rope_type_str: ?[]const u8 = null;
                    if (rs.get("rope_type")) |rv| {
                        if (rv != .null) {
                            if (rv != .string) return error.InvalidJson;
                            rope_type_str = rv.string;
                        }
                    }
                    var legacy_type_str: ?[]const u8 = null;
                    if (rs.get("type")) |tv| {
                        if (tv != .null) {
                            if (tv != .string) return error.InvalidJson;
                            legacy_type_str = tv.string;
                        }
                    }
                    for ([_]?[]const u8{ rope_type_str, legacy_type_str }) |rt_opt| {
                        if (rt_opt) |rt| {
                            if (!std.mem.eql(u8, rt, "default") and
                                !std.mem.eql(u8, rt, "mrope") and
                                !std.mem.eql(u8, rt, "yarn"))
                            {
                                return error.UnsupportedRopeScaling;
                            }
                        }
                    }
                    if (rope_type_str != null and legacy_type_str != null) {
                        const rt_yarn = std.mem.eql(u8, rope_type_str.?, "yarn");
                        const lt_yarn = std.mem.eql(u8, legacy_type_str.?, "yarn");
                        if (rt_yarn != lt_yarn) return error.InvalidConfig;
                    }
                    const explicit_type = rope_type_str orelse legacy_type_str;
                    const is_yarn = if (explicit_type) |rt| blk_yt: {
                        const yt = std.mem.eql(u8, rt, "yarn");
                        if (seen_yarn_state) |prev| {
                            if (prev != yt) return error.InvalidConfig;
                        }
                        seen_yarn_state = yt;
                        break :blk_yt yt;
                    } else false;

                    if (rs.get("rope_theta")) |rtv| {
                        if (rtv != .null) {
                            const rt = jsonItemF32(rtv) orelse return error.InvalidJson;
                            if (!std.math.isFinite(rt) or rt <= 0.0) return error.InvalidConfig;
                            rope_params_theta = rt;
                        }
                    }
                    if (jsonF32(rs, "partial_rotary_factor")) |prf| partial_rotary_factor = prf;
                    if (is_yarn) {
                        if (rs.get("factor")) |fv| {
                            if (fv != .null) {
                                const f = jsonItemF32(fv) orelse return error.InvalidJson;
                                if (!std.math.isFinite(f) or f <= 0.0) return error.InvalidConfig;
                                yarn.factor = f;
                            }
                        }
                        if (rs.get("mscale")) |mv| {
                            if (mv != .null) {
                                const m = jsonItemF32(mv) orelse return error.InvalidJson;
                                if (!std.math.isFinite(m) or m <= 0.0) return error.InvalidConfig;
                                yarn.mscale = m;
                            }
                        }
                        if (rs.get("beta_fast")) |bfv| {
                            if (bfv != .null) {
                                const bf = jsonItemF32(bfv) orelse return error.InvalidJson;
                                if (!std.math.isFinite(bf) or bf <= 0.0) return error.InvalidConfig;
                                yarn.beta_fast = bf;
                            }
                        }
                        if (rs.get("beta_slow")) |bsv| {
                            if (bsv != .null) {
                                const bs = jsonItemF32(bsv) orelse return error.InvalidJson;
                                if (!std.math.isFinite(bs) or bs <= 0.0) return error.InvalidConfig;
                                yarn.beta_slow = bs;
                            }
                        }
                        if (rs.get("original_max_position_embeddings")) |ompv| {
                            if (ompv != .null) {
                                const omp = jsonItemU32(ompv) orelse return error.InvalidJson;
                                if (omp == 0) return error.InvalidConfig;
                                yarn.original_max_pos = omp;
                            }
                        }
                    } else if (rs.get("factor")) |fv| {
                        if (fv != .null) {
                            const f = jsonItemF32(fv) orelse return error.InvalidJson;
                            if (!std.math.isFinite(f) or f <= 0.0) return error.InvalidConfig;
                            if (@abs(f - 1.0) > 1e-6) return error.UnsupportedRopeScaling;
                        }
                    }
                    if (jsonBool(rs, "mrope_interleaved")) |mi| mrope_interleaved = mi;
                    if (rs.get("mrope_section")) |ms_val| {
                        if (ms_val == .array and ms_val.array.items.len == 3) {
                            mrope_sec = .{ .section = .{
                                jsonItemU32(ms_val.array.items[0]) orelse 11,
                                jsonItemU32(ms_val.array.items[1]) orelse 11,
                                jsonItemU32(ms_val.array.items[2]) orelse 10,
                            } };
                            has_explicit_mrope_sec = true;
                        }
                    }
                }
            }
        }
        if (!has_explicit_mrope_sec and partial_rotary_factor < 0.9999 and head_dim > 0) {
            const eff_rot: u32 = @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(head_dim)) * @as(f64, partial_rotary_factor)))) & ~@as(u32, 1);
            if (eff_rot > 0 and eff_rot <= head_dim) {
                mrope_sec = hybrid.MropeSection.text1d(eff_rot);
            }
        }

        // Parse PLE / Engram metadata.
        var ple_num_rows: u64 = 0;
        var ple_embed_dim: u32 = jsonU32(obj, "ple_embed_dim") orelse hidden_size;
        var ple_ngram_order: u8 = 2;
        var ple_num_shards: u32 = 0;
        var ple_shard_files: [][]u8 = &.{};
        errdefer {
            for (ple_shard_files) |s| allocator.free(s);
            if (ple_shard_files.len > 0) allocator.free(ple_shard_files);
        }
        if (obj.get("ple") orelse root.get("ple")) |ple_val| {
            if (ple_val == .object) {
                const po = ple_val.object;
                ple_num_rows = jsonU64(po, "num_rows") orelse 0;
                if (jsonU32(obj, "ple_embed_dim") == null) {
                    ple_embed_dim = jsonU32(po, "embed_dim") orelse hidden_size;
                }
                ple_ngram_order = @intCast(@min(8, @max(1, jsonU32(po, "ngram_order") orelse 2)));
                ple_num_shards = jsonU32(po, "num_shards") orelse 0;
                if (po.get("shard_files")) |sf_val| {
                    if (sf_val == .array and sf_val.array.items.len > 0) {
                        const files = try allocator.alloc([]u8, sf_val.array.items.len);
                        var built: usize = 0;
                        errdefer {
                            for (0..built) |i| allocator.free(files[i]);
                            allocator.free(files);
                        }
                        for (sf_val.array.items, 0..) |item, i| {
                            if (item != .string) return error.InvalidConfig;
                            files[i] = try allocator.dupe(u8, item.string);
                            built += 1;
                        }
                        ple_shard_files = files;
                        if (ple_num_shards == 0) ple_num_shards = @intCast(files.len);
                    }
                }
            }
        }

        var engram_num_heads: u8 = 0;
        var engram_orders: [ple_mod.ENGRAM_MAX_HEADS]u8 = @splat(0);
        if (mem_kind == .engram or obj.get("engram_num_heads") != null or obj.get("engram_n_heads") != null or obj.get("engram_files") != null or root.get("engram_files") != null) {
            const raw_heads = jsonU32(obj, "engram_num_heads") orelse
                jsonU32(obj, "engram_n_heads") orelse
                (if (is_deepseek41) @as(u32, 4) else 3);
            const min_eng_heads: u32 = if (is_deepseek41) 1 else ple_mod.ENGRAM_MIN_HEADS;
            if (raw_heads < min_eng_heads or raw_heads > ple_mod.ENGRAM_MAX_HEADS) return error.InvalidConfig;
            engram_num_heads = @intCast(raw_heads);
            if (obj.get("engram_orders") orelse root.get("engram_orders")) |eo_val| {
                if (eo_val != .array or eo_val.array.items.len != engram_num_heads) return error.InvalidConfig;
                for (eo_val.array.items, 0..) |item, hi| {
                    const ov = jsonItemU32(item) orelse return error.InvalidConfig;
                    if (ov < ple_mod.ENGRAM_MIN_ORDER or ov > ple_mod.ENGRAM_MAX_ORDER) return error.InvalidConfig;
                    engram_orders[hi] = @intCast(ov);
                }
            } else {
                for (0..engram_num_heads) |hi| {
                    engram_orders[hi] = @intCast(@min(ple_mod.ENGRAM_MAX_ORDER, ple_mod.ENGRAM_MIN_ORDER + hi));
                }
            }
            if (ple_num_rows == 0) ple_num_rows = jsonU64(obj, "engram_num_rows") orelse 0;
            if (ple_num_shards == 0) ple_num_shards = jsonU32(obj, "engram_shards") orelse 0;
            if (ple_shard_files.len == 0) {
                if (obj.get("engram_files") orelse root.get("engram_files")) |ef_val| {
                    if (ef_val == .array and ef_val.array.items.len > 0) {
                        const files = try allocator.alloc([]u8, ef_val.array.items.len);
                        var built: usize = 0;
                        errdefer {
                            for (0..built) |i| allocator.free(files[i]);
                            allocator.free(files);
                        }
                        for (ef_val.array.items, 0..) |item, i| {
                            if (item != .string) return error.InvalidConfig;
                            files[i] = try allocator.dupe(u8, item.string);
                            built += 1;
                        }
                        ple_shard_files = files;
                        if (ple_num_shards == 0) ple_num_shards = @intCast(files.len);
                    }
                }
            }
        }

        // Parse optional MTP & DSpark filenames.
        var mtp_amf_file: ?[]u8 = null;
        errdefer if (mtp_amf_file) |s| allocator.free(s);
        var mtp_config_file: ?[]u8 = null;
        errdefer if (mtp_config_file) |s| allocator.free(s);
        if (obj.get("mtp") orelse root.get("mtp")) |mtp_val| {
            if (mtp_val == .object) {
                if (jsonStr(mtp_val.object, "amf_file")) |s| mtp_amf_file = try allocator.dupe(u8, s);
                if (jsonStr(mtp_val.object, "config_file")) |s| mtp_config_file = try allocator.dupe(u8, s);
            }
        }

        var dspark_amf_file: ?[]u8 = null;
        errdefer if (dspark_amf_file) |s| allocator.free(s);
        var dspark_config_file: ?[]u8 = null;
        errdefer if (dspark_config_file) |s| allocator.free(s);
        var dspark_block_width: u8 = 4;
        var dspark_top_k_per_pos: u8 = 2;
        var dspark_max_tree_nodes: u8 = 32;
        if (obj.get("dspark") orelse root.get("dspark")) |ds_val| {
            if (ds_val == .object) {
                const dso = ds_val.object;
                if (jsonStr(dso, "amf_file")) |s| dspark_amf_file = try allocator.dupe(u8, s);
                if (jsonStr(dso, "config_file")) |s| dspark_config_file = try allocator.dupe(u8, s);
                if (jsonU32(dso, "block_width")) |v| dspark_block_width = @intCast(@min(16, @max(1, v)));
                if (jsonU32(dso, "top_k_per_pos")) |v| dspark_top_k_per_pos = @intCast(@min(8, @max(1, v)));
                if (jsonU32(dso, "max_tree_nodes")) |v| dspark_max_tree_nodes = @intCast(@min(64, @max(2, v)));
            }
        }

        // Quantization hints.
        var qbits: u8 = 3;
        var gsize: u16 = 64;
        if (root.get("quantization") orelse obj.get("quantization")) |qv| {
            if (qv == .object) {
                if (jsonU32(qv.object, "bits")) |b| {
                    if (b == 0 or b > std.math.maxInt(u8)) return error.InvalidConfig;
                    qbits = @intCast(b);
                }
                if (jsonU32(qv.object, "group_size")) |g| {
                    if (g == 0 or g > std.math.maxInt(u16)) return error.InvalidConfig;
                    gsize = @intCast(g);
                }
            }
        }

        const sliding_window: u32 = jsonU32(obj, "sliding_window") orelse
            jsonU32(obj, "sliding_window_size") orelse
            jsonU32(obj, "window_size") orelse swa_window;
        const scoring_func = jsonStr(obj, "scoring_func") orelse
            jsonStr(root, "scoring_func") orelse
            jsonStr(obj, "score_func") orelse
            jsonStr(root, "score_func") orelse
            jsonStr(obj, "score_function") orelse
            jsonStr(root, "score_function") orelse "";
        const moe_scoring_sigmoid: bool = std.mem.eql(u8, scoring_func, "sigmoid") or
            (jsonBool(obj, "moe_router_use_sigmoid") orelse false);
        const moe_scoring_sqrtsoftplus: bool = std.mem.eql(u8, scoring_func, "sqrtsoftplus");
        const output_gate_type = jsonStr(obj, "output_gate_type") orelse jsonStr(root, "output_gate_type") orelse "";
        const gdn_output_gate_sigmoid: bool = std.mem.eql(u8, output_gate_type, "sigmoid");
        const hc_count: u32 = jsonU32(obj, "hc_count") orelse jsonU32(root, "hc_count") orelse (if (is_qwen4) @as(u32, 4) else 1);
        const hc_lowrank: u32 = jsonU32(obj, "hc_lowrank") orelse jsonU32(root, "hc_lowrank") orelse 0;
        const is_qwen4_real_hf = is_qwen4 and (hc_lowrank > 0 or gdn_output_gate_sigmoid);
        const rmsnorm_unit_offset: bool = jsonBool(obj, "rmsnorm_unit_offset") orelse
            jsonBool(root, "rmsnorm_unit_offset") orelse (is_qwen3_5 or is_qwen4_real_hf);
        const attn_output_gate: bool = jsonBool(obj, "attn_output_gate") orelse
            jsonBool(root, "attn_output_gate") orelse is_qwen3_5;

        const moe_inter_size: u32 = jsonU32(obj, "moe_intermediate_size") orelse
            jsonU32(obj, "moe_inter_dim") orelse
            (if (m82_family.isInkling2()) (jsonU32(obj, "intermediate_size") orelse 0) else 0);
        const shared_inter_size: u32 = if (raw_shared_inter_direct > 0)
            raw_shared_inter_direct
        else if (raw_shared_inter_per_expert > 0)
            raw_shared_inter_per_expert * @max(@as(u32, 1), n_shared_experts)
        else if (n_shared_experts > 0)
            n_shared_experts * moe_inter_size
        else
            0;
        const swiglu_limit: f32 = jsonF32(obj, "swiglu_limit") orelse jsonF32(root, "swiglu_limit") orelse 0.0;
        const mhc_sinkhorn_iters: u32 = jsonU32(obj, "hc_sinkhorn_iters") orelse jsonU32(obj, "sinkhorn_iters") orelse 20;
        const mhc_hc_eps: f32 = jsonF32(obj, "hc_eps") orelse 1e-6;
        const rope_interleave: bool = jsonBool(obj, "rope_interleave") orelse (is_glm_moe_dsa or is_bailing_hybrid);
        const indexer_rope_interleave: bool = jsonBool(obj, "indexer_rope_interleave") orelse (is_glm_moe_dsa or is_glm5_next);
        const no_kda_lora: bool = jsonBool(obj, "no_kda_lora") orelse
            jsonBool(root, "no_kda_lora") orelse
            (if (jsonBool(obj, "use_kda_lora")) |ukl| !ukl else is_bailing_hybrid);
        const gated_gran = jsonStr(obj, "gated_attention_proj_granularity_type") orelse
            jsonStr(root, "gated_attention_proj_granularity_type");
        const mla_gated_proj: bool = jsonBool(obj, "mla_gated_proj") orelse
            jsonBool(root, "mla_gated_proj") orelse
            ((gated_gran != null) or is_bailing_hybrid);
        const mla_gate_head_wise: bool = if (gated_gran) |gg|
            !std.mem.eql(u8, gg, "element_wise")
        else
            true;
        const moe_group_score_topk: u32 = jsonU32(obj, "group_score_topk") orelse
            jsonU32(root, "group_score_topk") orelse 2;

        var expert_swiglu_limit_list: []f32 = &.{};
        errdefer if (expert_swiglu_limit_list.len > 0) allocator.free(expert_swiglu_limit_list);
        if (obj.get("expert_swiglu_limit_list") orelse root.get("expert_swiglu_limit_list")) |esl_val| {
            if (esl_val == .array and esl_val.array.items.len > 0) {
                const take_n = @min(esl_val.array.items.len, num_layers);
                expert_swiglu_limit_list = try allocator.alloc(f32, take_n);
                for (0..take_n) |i| {
                    expert_swiglu_limit_list[i] = jsonItemF32(esl_val.array.items[i]) orelse 0.0;
                }
            }
        }
        var share_expert_swiglu_limit_list: []f32 = &.{};
        errdefer if (share_expert_swiglu_limit_list.len > 0) allocator.free(share_expert_swiglu_limit_list);
        if (obj.get("share_expert_swiglu_limit_list") orelse root.get("share_expert_swiglu_limit_list")) |ssl_val| {
            if (ssl_val == .array and ssl_val.array.items.len > 0) {
                const take_n = @min(ssl_val.array.items.len, num_layers);
                share_expert_swiglu_limit_list = try allocator.alloc(f32, take_n);
                for (0..take_n) |i| {
                    share_expert_swiglu_limit_list[i] = jsonItemF32(ssl_val.array.items[i]) orelse 0.0;
                }
            }
        }

        // M9.4 array parsers (`ple_layer_ids`, `compress_ratios`, `kv_source_layer_ids`,
        // `index_source_layer_ids`, `engram_layer_ids`, `dspark_target_layer_ids`).
        const parseU32Array = struct {
            fn call(alloc: std.mem.Allocator, a: std.json.ObjectMap, b: std.json.ObjectMap, key: []const u8) ConfigError![]u32 {
                const v = a.get(key) orelse b.get(key) orelse return &.{};
                if (v != .array or v.array.items.len == 0) return &.{};
                const out = try alloc.alloc(u32, v.array.items.len);
                for (v.array.items, 0..) |item, i| {
                    out[i] = jsonItemU32(item) orelse 0;
                }
                return out;
            }
        }.call;
        const ple_layer_ids = try parseU32Array(allocator, obj, root, "ple_layer_ids");
        errdefer if (ple_layer_ids.len > 0) allocator.free(ple_layer_ids);
        const compress_ratios = try parseU32Array(allocator, obj, root, "compress_ratios");
        errdefer if (compress_ratios.len > 0) allocator.free(compress_ratios);
        const kv_source_layer_ids = try parseU32Array(allocator, obj, root, "kv_source_layer_ids");
        errdefer if (kv_source_layer_ids.len > 0) allocator.free(kv_source_layer_ids);
        const index_source_layer_ids = try parseU32Array(allocator, obj, root, "index_source_layer_ids");
        errdefer if (index_source_layer_ids.len > 0) allocator.free(index_source_layer_ids);
        const engram_layer_ids = try parseU32Array(allocator, obj, root, "engram_layer_ids");
        errdefer if (engram_layer_ids.len > 0) allocator.free(engram_layer_ids);
        const dspark_target_layer_ids = try parseU32Array(allocator, obj, root, "dspark_target_layer_ids");
        errdefer if (dspark_target_layer_ids.len > 0) allocator.free(dspark_target_layer_ids);

        const qsa_idx_n_heads: u32 = jsonU32(obj, "indexer_n_heads") orelse jsonU32(root, "indexer_n_heads") orelse 0;
        const qsa_idx_kv_heads: u32 = jsonU32(obj, "indexer_kv_heads") orelse jsonU32(root, "indexer_kv_heads") orelse 1;
        const qsa_idx_head_dim: u32 = jsonU32(obj, "indexer_head_dim") orelse jsonU32(root, "indexer_head_dim") orelse 0;
        const qsa_idx_compress_ratio: u32 = jsonU32(obj, "indexer_compress_ratio") orelse jsonU32(root, "indexer_compress_ratio") orelse 4;
        const qsa_idx_budget: u32 = jsonU32(obj, "indexer_budget") orelse jsonU32(root, "indexer_budget") orelse 0;
        const ple_conv_kernel_size: u32 = jsonU32(obj, "ple_conv_kernel_size") orelse 4;
        const ple_ngram_size: u32 = jsonU32(obj, "ngram_size") orelse 3;
        const ple_heads_per_ngram: u32 = jsonU32(obj, "heads_per_ngram") orelse 0;
        const ple_number_of_conv_states: u32 = jsonU32(obj, "number_of_conv_states") orelse 3;

        const o_lora_rank: u32 = jsonU32(obj, "o_lora_rank") orelse jsonU32(root, "o_lora_rank") orelse 0;
        const o_groups: u32 = @max(@as(u32, 1), jsonU32(obj, "o_groups") orelse jsonU32(root, "o_groups") orelse 1);
        const candidate_source_layer_id: ?u32 = jsonU32(obj, "candidate_source_layer_id") orelse jsonU32(root, "candidate_source_layer_id");
        const candidate_topk_blocks: u32 = jsonU32(obj, "candidate_topk_blocks") orelse jsonU32(root, "candidate_topk_blocks") orelse 32;
        const candidate_block_size: u32 = jsonU32(obj, "candidate_block_size") orelse jsonU32(root, "candidate_block_size") orelse 32;
        const compress_rope_theta: f32 = jsonF32(obj, "compress_rope_theta") orelse jsonF32(root, "compress_rope_theta") orelse 160_000.0;
        const engram_head_dim: u32 = jsonU32(obj, "engram_head_dim") orelse jsonU32(root, "engram_head_dim") orelse 0;
        const engram_max_ngram_size: u8 = @intCast(@min(8, @max(2, jsonU32(obj, "engram_max_ngram_size") orelse 3)));
        const engram_vocab_size: u64 = jsonU64(obj, "engram_vocab_size") orelse jsonU64(root, "engram_vocab_size") orelse 0;
        const engram_pad_id: u32 = jsonU32(obj, "engram_pad_id") orelse jsonU32(obj, "pad_token_id") orelse 0;

        const cfg: GraphConfig = .{
            .axes = .{
                .backbone_kind = backbone_kind,
                .layer_attention_kinds = layer_attns,
                .ffn_kind = ffn_kind,
                .has_shared_expert = has_shared_expert,
                .residual_kind = residual_kind,
                .residual_branches = if (residual_kind.usesMhcStreams()) eff_mhc_streams else residual_branches,
                .memory_lookup_kind = mem_kind,
                .loop_schedule = ls,
            },
            .vocab_size = vocab_size,
            .hidden_size = hidden_size,
            .num_hidden_layers = num_layers,
            .num_attention_heads = num_attn_heads,
            .num_key_value_heads = num_kv_heads,
            .head_dim = head_dim,
            .intermediate_size = jsonU32(obj, "intermediate_size") orelse 0,
            .moe_intermediate_size = moe_inter_size,
            .shared_expert_intermediate_size = shared_inter_size,
            .num_experts = raw_num_experts,
            .num_experts_per_tok = raw_top_k,
            .norm_topk_prob = jsonBool(obj, "norm_topk_prob") orelse true,
            .rms_norm_eps = jsonF32(obj, "rms_norm_eps") orelse jsonF32(obj, "norm_eps") orelse jsonF32(obj, "layernorm_epsilon") orelse 1e-6,
            .rope_theta = jsonF32(obj, "rope_theta") orelse rope_params_theta orelse 1_000_000.0,
            .max_position_embeddings = jsonU32(obj, "max_position_embeddings") orelse jsonU32(obj, "model_max_length") orelse 32768,
            .tie_word_embeddings = jsonBool(obj, "tie_word_embeddings") orelse false,
            .bos_token_id = jsonU32OrFirst(obj, "bos_token_id") orelse jsonU32OrFirst(root, "bos_token_id") orelse 151643,
            .eos_token_id = jsonU32OrFirst(obj, "eos_token_id") orelse jsonU32OrFirst(root, "eos_token_id") orelse 151645,
            .image_token_id = jsonU32OrFirst(obj, "image_token_id") orelse jsonU32OrFirst(root, "image_token_id") orelse 0,
            .quant_bits = qbits,
            .group_size = gsize,
            .num_encoder_layers = num_encoder_layers,
            .num_decoder_layers = num_decoder_layers,
            .encoder_moe_top_k = enc_top_k,
            .decoder_moe_top_k = dec_top_k,
            .kv_lora_rank = kv_lora_rank,
            .q_lora_rank = q_lora_rank,
            .qk_nope_head_dim = qk_nope_head_dim,
            .qk_rope_head_dim = qk_rope_head_dim,
            .v_head_dim = v_head_dim,
            .csa2_modes = csa2_modes,
            .csa2_block_tokens = jsonU32(obj, "csa2_block_tokens") orelse hybrid.CSA2_DEFAULT_BLOCK_TOKENS,
            .csa2_top_k_blocks = jsonU32(obj, "csa2_top_k_blocks") orelse 16,
            .fp4_kv = fp4_kv,
            .fp4_rope_tail_format = fp4_rope_tail_fmt,
            .swa_window = swa_window,
            .mhc_num_streams = eff_mhc_streams,
            .linear_num_key_heads = jsonU32(obj, "linear_num_key_heads") orelse 0,
            .linear_num_value_heads = jsonU32(obj, "linear_num_value_heads") orelse 0,
            .linear_key_head_dim = jsonU32(obj, "linear_key_head_dim") orelse 0,
            .linear_value_head_dim = jsonU32(obj, "linear_value_head_dim") orelse 0,
            .linear_conv_kernel_dim = linear_conv_kernel_dim,
            .qsa_block_size = jsonU32(obj, "qsa_block_size") orelse hybrid.QSA_DEFAULT_BLOCK_TOKENS,
            .qsa_top_k_blocks = jsonU32(obj, "qsa_top_k_blocks") orelse 8,
            .qsa_window_size = jsonU32(obj, "qsa_window_size") orelse 0,
            .qsa_index_dim = jsonU32(obj, "qsa_index_dim") orelse 64,
            .yarn = yarn,
            .mrope_section = mrope_sec,
            .mrope_interleaved = mrope_interleaved,
            .ple_num_rows = ple_num_rows,
            .ple_embed_dim = ple_embed_dim,
            .ple_ngram_order = ple_ngram_order,
            .ple_num_shards = ple_num_shards,
            .ple_shard_files = ple_shard_files,
            .engram_num_heads = engram_num_heads,
            .engram_orders = engram_orders,
            .mtp_amf_file = mtp_amf_file,
            .mtp_config_file = mtp_config_file,
            .dspark_amf_file = dspark_amf_file,
            .dspark_config_file = dspark_config_file,
            .dspark_block_width = dspark_block_width,
            .dspark_top_k_per_pos = dspark_top_k_per_pos,
            .dspark_max_tree_nodes = dspark_max_tree_nodes,
            .m82_family = m82_family,
            .m82_cfg = m82_cfg,
            .is_mimo_v2 = is_mimo_v2,
            .is_qwen3_5 = is_qwen3_5,
            .layer_ffn_kinds = layer_ffn_kinds,
            .swa_num_attention_heads = jsonU32(obj, "swa_num_attention_heads") orelse 0,
            .swa_num_key_value_heads = jsonU32(obj, "swa_num_key_value_heads") orelse 0,
            .swa_head_dim = jsonU32(obj, "swa_head_dim") orelse 0,
            .swa_v_head_dim = jsonU32(obj, "swa_v_head_dim") orelse 0,
            .swa_rope_theta = jsonF32(obj, "swa_rope_theta") orelse 0.0,
            .sliding_window = sliding_window,
            .partial_rotary_factor = partial_rotary_factor,
            .attention_value_scale = jsonF32(obj, "attention_value_scale") orelse 1.0,
            .add_swa_attention_sink_bias = jsonBool(obj, "add_swa_attention_sink_bias") orelse false,
            .add_full_attention_sink_bias = jsonBool(obj, "add_full_attention_sink_bias") orelse false,
            .moe_scoring_sigmoid = moe_scoring_sigmoid,
            .moe_routed_scaling_factor = jsonF32(obj, "routed_scaling_factor") orelse jsonF32(obj, "route_scale") orelse 1.0,
            .moe_n_group = jsonU32(obj, "n_group") orelse 1,
            .moe_topk_group = jsonU32(obj, "topk_group") orelse 1,
            .rmsnorm_unit_offset = rmsnorm_unit_offset,
            .attn_output_gate = attn_output_gate,
            .is_glm_moe_dsa = is_glm_moe_dsa,
            .is_glm5_next = is_glm5_next,
            .swiglu_limit = swiglu_limit,
            .mhc_sinkhorn_iters = mhc_sinkhorn_iters,
            .mhc_hc_eps = mhc_hc_eps,
            .index_n_heads = index_n_heads_parsed,
            .index_head_dim = index_head_dim_parsed,
            .index_topk = jsonU32(obj, "index_topk") orelse 2048,
            .index_topk_freq = index_topk_freq,
            .index_skip_topk_offset = index_skip_topk_offset,
            .indexer_types = indexer_types,
            .index_share_for_mtp_iteration = jsonBool(obj, "index_share_for_mtp_iteration") orelse false,
            .rope_interleave = rope_interleave,
            .indexer_rope_interleave = indexer_rope_interleave,
            .index_kpool = jsonU32(obj, "index_kpool") orelse 1,
            .index_kpool_always_select_tail = jsonBool(obj, "index_kpool_always_select_tail") orelse false,
            .kda_num_heads = kda_num_heads,
            .kda_head_dim = kda_head_dim,
            .kda_lora_rank = kda_lora_rank,
            .kda_lower_bound = kda_lower_bound,
            .is_bailing_hybrid = is_bailing_hybrid,
            .no_kda_lora = no_kda_lora,
            .mla_gated_proj = mla_gated_proj,
            .mla_gate_head_wise = mla_gate_head_wise,
            .moe_group_score_topk = moe_group_score_topk,
            .expert_swiglu_limit_list = expert_swiglu_limit_list,
            .share_expert_swiglu_limit_list = share_expert_swiglu_limit_list,
            .is_qwen4_exp = is_qwen4,
            .hc_count = hc_count,
            .hc_lowrank = hc_lowrank,
            .gdn_output_gate_sigmoid = gdn_output_gate_sigmoid,
            .qsa_idx_n_heads = qsa_idx_n_heads,
            .qsa_idx_kv_heads = qsa_idx_kv_heads,
            .qsa_idx_head_dim = qsa_idx_head_dim,
            .qsa_idx_compress_ratio = qsa_idx_compress_ratio,
            .qsa_idx_budget = qsa_idx_budget,
            .ple_layer_ids = ple_layer_ids,
            .ple_conv_kernel_size = ple_conv_kernel_size,
            .ple_ngram_size = ple_ngram_size,
            .ple_heads_per_ngram = ple_heads_per_ngram,
            .ple_number_of_conv_states = ple_number_of_conv_states,
            .is_deepseek_v41 = is_deepseek41,
            .moe_scoring_sqrtsoftplus = moe_scoring_sqrtsoftplus,
            .o_lora_rank = o_lora_rank,
            .o_groups = o_groups,
            .compress_ratios = compress_ratios,
            .kv_source_layer_ids = kv_source_layer_ids,
            .index_source_layer_ids = index_source_layer_ids,
            .candidate_source_layer_id = candidate_source_layer_id,
            .candidate_topk_blocks = candidate_topk_blocks,
            .candidate_block_size = candidate_block_size,
            .compress_rope_theta = compress_rope_theta,
            .engram_layer_ids = engram_layer_ids,
            .engram_head_dim = engram_head_dim,
            .engram_max_ngram_size = engram_max_ngram_size,
            .engram_vocab_size = engram_vocab_size,
            .engram_pad_id = engram_pad_id,
            .dspark_target_layer_ids = dspark_target_layer_ids,
        };
        try cfg.validate();
        return cfg;
    }
};

fn jsonU32OrFirst(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    if (v == .array and v.array.items.len > 0) return jsonItemU32(v.array.items[0]);
    return jsonItemU32(v);
}

fn jsonStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

fn jsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return jsonItemU32(v);
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

fn jsonItemU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return jsonItemF32(v);
}

fn jsonItemF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}
