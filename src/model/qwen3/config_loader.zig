//! Qwen3 configuration, tensor bindings, `Qwen3Model` state layout, KV
//! cache lifecycle, and `.amf` wired weight loader.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const arena_mod = @import("../../mem/arena.zig");
const quant = @import("../../quant/spec.zig");
const imatrix_mod = @import("../../quant/imatrix.zig");
const amf = @import("../../format/amf.zig");
const dequant = @import("../../gpu/dequant.zig");
const quant_formats = @import("../../gpu/quant_formats.zig");
const attention = @import("../../gpu/attention.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const moe = @import("../../gpu/moe.zig");
const chat_template_mod = @import("../chat_template.zig");
const sysinfo = @import("../../platform/sysinfo.zig");
const chip_profile_mod = @import("../../platform/chip_profile.zig");
const vmstat = @import("../../platform/vmstat.zig");
const tree_mod = @import("../../spec/tree.zig");
const expert_mod = @import("../../expert/source.zig");
const aio = @import("../../storage/aio.zig");
const cache_mod = @import("../../storage/cache.zig");
const wavefront = @import("../../ane/wavefront.zig");
const predictor_mod = @import("../../ane/predictor.zig");
const sme = @import("../../cpu/sme.zig");
const accept_mod = @import("../../spec/accept.zig");
const lora = @import("../lora.zig");
const gpu_ane_exec = @import("gpu_ane_exec.zig");
const sme2_lora = @import("sme2_lora.zig");

/// Execution backend selection for D7 speculative MoE tree router prediction (`C13`, `ADR-0018`).
pub const SmeRouterMode = enum {
    auto,
    sme2,
    gpu,

    pub fn label(self: SmeRouterMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .sme2 => "sme2",
            .gpu => "gpu",
        };
    }

    pub fn parse(str: []const u8) error{InvalidSmeRouterMode}!SmeRouterMode {
        if (std.mem.eql(u8, str, "auto")) return .auto;
        if (std.mem.eql(u8, str, "sme2")) return .sme2;
        if (std.mem.eql(u8, str, "gpu")) return .gpu;
        return error.InvalidSmeRouterMode;
    }
};

/// Active backend chosen by startup `C13` router calibration.
pub const RouterPredBackend = enum {
    gpu,
    sme2,
    sme2_single_owner,

    pub fn label(self: RouterPredBackend) []const u8 {
        return switch (self) {
            .gpu => "gpu",
            .sme2 => "sme2",
            .sme2_single_owner => "sme2_single_owner",
        };
    }
};

pub const SmeRouterCalibration = struct {
    backend: RouterPredBackend = .gpu,
    sme2_us: f64 = 0.0,
    gpu_us: f64 = 0.0,
    bank_bytes: u64 = 0,
    sampled_layers: u32 = 0,
};

/// Prompt prefill execution mode (`ADR-0010`, `A1`, `G6`).
pub const PrefillMode = enum {
    auto,
    gpu,
    hybrid,

    pub fn label(self: PrefillMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .gpu => "gpu",
            .hybrid => "hybrid",
        };
    }

    pub fn parse(str: []const u8) error{InvalidPrefillMode}!PrefillMode {
        if (std.mem.eql(u8, str, "auto")) return .auto;
        if (std.mem.eql(u8, str, "gpu")) return .gpu;
        if (std.mem.eql(u8, str, "hybrid")) return .hybrid;
        return error.InvalidPrefillMode;
    }
};

/// Pure-GPU prefill execution mode (`G15`, ADR-0020):
/// - `.wide` (default): `512–1024`-token block-tiled FlashAttention + `64x64` wide
///   GEMM writing K/V directly into bindless `KvTile`s with `P0-B1` tail pruning.
/// - `.tree64`: legacy `<= 64`-token `verifyTree` (`wide_tile = false`) +
///   `commitTreeKv` loop retained as an exact runtime A/B baseline.
pub const GpuPrefillMode = enum(u8) {
    wide = 0,
    tree64 = 1,

    pub fn label(self: GpuPrefillMode) []const u8 {
        return switch (self) {
            .wide => "wide",
            .tree64 => "tree64",
        };
    }

    pub fn parse(str: []const u8) error{InvalidGpuPrefillMode}!GpuPrefillMode {
        if (std.mem.eql(u8, str, "wide")) return .wide;
        if (std.mem.eql(u8, str, "tree64")) return .tree64;
        return error.InvalidGpuPrefillMode;
    }
};

pub const PrefillChunkOptions = struct {
    /// Emit next-token logits and argmax for the final token of this chunk.
    compute_logits: bool = false,
    /// When `true`, skip `P0-B1` final-layer `L - 1` pruning so all tokens' top-layer
    /// hidden states are materialized (e.g. for EAGLE-2 / MTP feature taps).
    preserve_all_top_hidden: bool = false,
};

pub const ModelArch = enum {
    qwen3_moe,
    qwen3_dense,

    pub fn label(self: ModelArch) []const u8 {
        return switch (self) {
            .qwen3_moe => "qwen3_moe",
            .qwen3_dense => "qwen3",
        };
    }
};

pub const ModelConfig = struct {
    arch: ModelArch,
    /// Affine quantization width when configured in `config.json`; `null` for
    /// unquantized FP16 / BF16 checkpoints (ADR-0016).
    quant_bits: ?quant.QuantBits = null,
    /// Preferred unquantized 16-bit floating-point dtype parsed from
    /// `"torch_dtype"` (`"bfloat16"` or `"float16"`, default `.bf16`).
    default_float_dtype: quant.FloatDType = .bf16,
    group_size: u16 = 64,
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    intermediate_size: u32 = 0,
    moe_intermediate_size: u32 = 0,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    norm_topk_prob: bool = true,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1_000_000.0,
    max_position_embeddings: u32 = 32768,
    tie_word_embeddings: bool = false,
    bos_token_id: ?u32 = null,
    eos_token_id: ?u32 = null,
    mrope_section: ?hybrid.MropeSection = null,

    pub const ConfigError = error{
        InvalidJson,
        UnsupportedArchitecture,
        UnsupportedRopeScaling,
        InvalidConfig,
        OutOfMemory,
    };

    pub fn precisionLabel(self: ModelConfig) []const u8 {
        if (self.quant_bits) |qb| {
            return switch (qb) {
                .q2 => "q2",
                .q3 => "q3",
                .q4 => "q4",
            };
        }
        return switch (self.default_float_dtype) {
            .f16 => "f16",
            .bf16 => "bf16",
        };
    }

    pub fn qDim(self: ModelConfig) u32 {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: ModelConfig) u32 {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn effectiveMropeSection(self: ModelConfig) hybrid.MropeSection {
        if (self.mrope_section) |sec| return sec;
        if (self.head_dim == 64) return hybrid.MropeSection.QWEN38_DEFAULT;
        if (self.head_dim == 128) return .{ .section = .{ 16, 24, 24 } };
        const half_rot = self.head_dim / 2;
        const third = half_rot / 3;
        return .{ .section = .{ half_rot - 2 * third, third, third } };
    }

    pub fn validate(self: ModelConfig) ConfigError!void {
        const align_req: u32 = if (self.quant_bits != null) blk: {
            if (self.group_size != 64) return error.InvalidConfig;
            break :blk self.group_size;
        } else 4;

        if (self.vocab_size == 0 or self.hidden_size == 0 or self.num_hidden_layers == 0 or
            self.num_attention_heads == 0 or self.num_key_value_heads == 0 or
            self.max_position_embeddings == 0)
        {
            return error.InvalidConfig;
        }
        if (self.head_dim != 64 and self.head_dim != 128) return error.InvalidConfig;
        if ((self.hidden_size % align_req) != 0) return error.InvalidConfig;
        if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidConfig;
        if ((self.qDim() % align_req) != 0) return error.InvalidConfig;
        if ((self.kvDim() % align_req) != 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0 or
            !std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0)
        {
            return error.InvalidConfig;
        }

        switch (self.arch) {
            .qwen3_moe => {
                if (self.num_experts == 0 or self.num_experts > moe.MAX_EXPERTS) return error.InvalidConfig;
                if (self.num_experts_per_tok == 0 or self.num_experts_per_tok > self.num_experts or
                    self.num_experts_per_tok > moe.MAX_TOP_K)
                {
                    return error.InvalidConfig;
                }
                if (self.moe_intermediate_size == 0 or (self.moe_intermediate_size % align_req) != 0) {
                    return error.InvalidConfig;
                }
            },
            .qwen3_dense => {
                if (self.intermediate_size == 0 or (self.intermediate_size % align_req) != 0) {
                    return error.InvalidConfig;
                }
            },
        }
    }

    /// Parses a HuggingFace / MLX Qwen3 `config.json` document at startup.
    pub fn fromJson(allocator: std.mem.Allocator, json_bytes: []const u8) ConfigError!ModelConfig {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidJson,
        };
        defer parsed.deinit();

        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidJson,
        };

        const model_type = jsonReqString(obj, "model_type") orelse return error.InvalidJson;
        const arch: ModelArch = if (std.mem.eql(u8, model_type, "qwen3_moe"))
            .qwen3_moe
        else if (std.mem.eql(u8, model_type, "qwen3"))
            .qwen3_dense
        else
            return error.UnsupportedArchitecture;

        const vocab_size = jsonReqU32(obj, "vocab_size") orelse return error.InvalidJson;
        const hidden_size = jsonReqU32(obj, "hidden_size") orelse return error.InvalidJson;
        const num_layers = jsonReqU32(obj, "num_hidden_layers") orelse return error.InvalidJson;
        const num_q_heads = jsonReqU32(obj, "num_attention_heads") orelse return error.InvalidJson;
        const num_kv_heads = jsonOptU32(obj, "num_key_value_heads") orelse num_q_heads;
        const head_dim = jsonOptU32(obj, "head_dim") orelse blk: {
            if (num_q_heads == 0) return error.InvalidConfig;
            break :blk hidden_size / num_q_heads;
        };

        const default_float_dtype: quant.FloatDType = blk: {
            if (jsonReqString(obj, "torch_dtype")) |dt| {
                if (std.mem.eql(u8, dt, "float16")) break :blk .f16;
                if (std.mem.eql(u8, dt, "bfloat16")) break :blk .bf16;
            }
            break :blk .bf16;
        };

        var quant_bits: ?quant.QuantBits = null;
        var group_size: u16 = 64;
        const q_val: ?std.json.Value = blk: {
            if (obj.get("quantization")) |v| {
                if (v != .null) break :blk v;
            }
            if (obj.get("quantization_config")) |v| {
                if (v != .null) break :blk v;
            }
            break :blk null;
        };
        if (q_val) |qval| {
            if (qval != .object) return error.InvalidJson;
            if (jsonOptU32(qval.object, "bits")) |b| {
                quant_bits = switch (b) {
                    2 => .q2,
                    3 => .q3,
                    4 => .q4,
                    else => return error.InvalidConfig,
                };
            }
            if (jsonOptU32(qval.object, "group_size")) |gs| {
                if (gs > std.math.maxInt(u16)) return error.InvalidConfig;
                group_size = @intCast(gs);
            }
        }

        var mrope_section: ?hybrid.MropeSection = null;
        var rope_params_theta: ?f32 = null;
        const rope_objs = [_]?std.json.Value{ obj.get("rope_parameters"), obj.get("rope_scaling") };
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
                // Qwen3Model only implements standard unscaled RoPE (with optional
                // 3D `mrope_section`); fail closed on YaRN, linear, dynamic, llama3, etc.
                for ([_][]const u8{ "rope_type", "type" }) |key| {
                    if (rs.get(key)) |rv| {
                        if (rv == .null) continue;
                        if (rv != .string) return error.InvalidJson;
                        if (!std.mem.eql(u8, rv.string, "default") and !std.mem.eql(u8, rv.string, "mrope")) {
                            return error.UnsupportedRopeScaling;
                        }
                    }
                }
                if (rs.get("factor")) |fv| {
                    if (fv != .null) {
                        const f = jsonOptF32(rs, "factor") orelse return error.InvalidJson;
                        if (!std.math.isFinite(f) or f <= 0.0) return error.InvalidConfig;
                        if (@abs(f - 1.0) > 1e-6) return error.UnsupportedRopeScaling;
                    }
                }
                if (rs.get("rope_theta")) |rtv| {
                    if (rtv != .null) {
                        const rt = jsonOptF32(rs, "rope_theta") orelse return error.InvalidJson;
                        rope_params_theta = rt;
                    }
                }
                if (rs.get("mrope_section")) |ms_val| {
                    if (ms_val == .array and ms_val.array.items.len == 3) {
                        var sec: [3]u32 = undefined;
                        var ok = true;
                        for (0..3) |si| {
                            switch (ms_val.array.items[si]) {
                                .integer => |iv| {
                                    if (iv >= 0 and iv <= std.math.maxInt(u32)) {
                                        sec[si] = @intCast(iv);
                                    } else ok = false;
                                },
                                else => ok = false,
                            }
                        }
                        if (ok and (sec[0] + sec[1] + sec[2]) * 2 == head_dim) {
                            mrope_section = .{ .section = sec };
                        }
                    }
                }
            }
        }

        const cfg: ModelConfig = .{
            .arch = arch,
            .quant_bits = quant_bits,
            .default_float_dtype = default_float_dtype,
            .group_size = group_size,
            .vocab_size = vocab_size,
            .hidden_size = hidden_size,
            .num_hidden_layers = num_layers,
            .num_attention_heads = num_q_heads,
            .num_key_value_heads = num_kv_heads,
            .head_dim = head_dim,
            .intermediate_size = jsonOptU32(obj, "intermediate_size") orelse 0,
            .moe_intermediate_size = jsonOptU32(obj, "moe_intermediate_size") orelse 0,
            .num_experts = jsonOptU32(obj, "num_experts") orelse 0,
            .num_experts_per_tok = jsonOptU32(obj, "num_experts_per_tok") orelse 0,
            .norm_topk_prob = jsonOptBool(obj, "norm_topk_prob") orelse true,
            .rms_norm_eps = jsonOptF32(obj, "rms_norm_eps") orelse 1e-6,
            .rope_theta = jsonOptF32(obj, "rope_theta") orelse rope_params_theta orelse 1_000_000.0,
            .max_position_embeddings = jsonOptU32(obj, "max_position_embeddings") orelse 32768,
            .tie_word_embeddings = jsonOptBool(obj, "tie_word_embeddings") orelse false,
            .bos_token_id = jsonOptTokenId(obj, "bos_token_id"),
            .eos_token_id = jsonOptTokenId(obj, "eos_token_id"),
            .mrope_section = mrope_section,
        };
        try cfg.validate();
        return cfg;
    }
};

fn jsonReqString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .string => |s| s,
        else => null,
    };
}

fn jsonOptU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn jsonReqU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    return jsonOptU32(obj, key);
}

fn jsonOptTokenId(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .array => |arr| if (arr.items.len > 0) switch (arr.items[0]) {
            .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
            else => null,
        } else null,
        else => null,
    };
}

fn jsonOptBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| b,
        else => null,
    };
}

fn jsonOptF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

/// Maximum number of target layers sampled during fast GPU router expert prediction (D7).
pub const MAX_EXPERT_PRED_LAYERS: u32 = 8;

/// Returns the default 0-indexed transformer layer outputs tapped for EAGLE-3
/// (`[1, N/2 - 1, N - 4]` for `N >= 5`, matching vLLM/speculators `[2, N//2, N - 3]`
/// in HF 1-based `hidden_states` indexing, e.g. `[1, 23, 44]` for 48-layer Qwen3-30B-A3B).
pub fn defaultEagle3AuxLayerIds(num_layers: u32) [3]u32 {
    if (num_layers <= 1) return .{ 0, 0, 0 };
    if (num_layers == 2) return .{ 0, 0, 1 };
    if (num_layers == 3) return .{ 0, 1, 2 };
    if (num_layers == 4) return .{ 0, 1, 3 };
    return .{ 1, num_layers / 2 - 1, num_layers - 4 };
}

pub const LoadOptions = struct {
    max_seq_len: u32 = 2048,
    chunk_tokens: u32 = attention.DEFAULT_CHUNK_TOKENS,
    /// Maximum speculative tree nodes verified in one `verifyTree` pass
    /// (`1` = decode-only; up to `attention.MAX_TREE_NODES = 64`).
    max_tree_nodes: u32 = 1,
    /// Captures 3 EAGLE-3 auxiliary layer outputs (`[max_tree_nodes, 3*H]`) and
    /// top-layer unnormalized hidden states (`[max_tree_nodes, H]`) for L2 drafting.
    enable_feature_taps: bool = false,
    /// Optional explicit 0-indexed transformer layer IDs for EAGLE-3 aux feature taps.
    /// Defaults to `defaultEagle3AuxLayerIds(config.num_hidden_layers)`.
    aux_layer_ids: ?[3]u32 = null,
    /// Optional per-shard `WiredArena` ceiling (defaults to `MTLDevice.maxBufferLength`).
    max_shard_bytes: ?usize = null,
    /// Optional explicit wired budget override (defaults to `Budget.fromHost`).
    budget_override: ?budget_mod.Budget = null,
    verify_crcs: bool = true,
    timeout_ms: u64 = 30_000,

    // M4 Cold-Expert NVMe Streaming + ANE Cross-Layer Prediction (C3-C5, A2, W8)
    /// Number of cold experts per layer kept on NVMe instead of wired RAM (`0` = all hot,
    /// unless `.amf` entries are already tagged `TensorKind.cold_expert` or `heat_profile_json` specifies cold experts).
    cold_experts_per_layer: u32 = 0,
    /// Optional W8 `schema_version = 1` expert heat profile JSON bytes (`aminfer-tools expert-heat`).
    heat_profile_json: ?[]const u8 = null,
    /// Preallocated 16 KiB-aligned cold-expert slot count in `ExpertSlotPool`.
    cold_slot_count: u32 = 64,
    /// Opt-in `C27` approximate cold-tail skipping threshold (`0.0` default = `100%` lossless;
    /// when `> 0.0`, skips only uncached NVMe-miss cold experts with normalized routing weight `< threshold`).
    cold_expert_min_weight: f32 = 0.0,
    /// Async direct I/O backend (`auto`, `kqueue_aio`, `ecore_pread`).
    io_backend: aio.IoBackend = .auto,
    /// Enables ANE cross-layer MoE expert prediction driving async NVMe cold-expert prefetch (`A2`).
    enable_ane_predictor: bool = true,
    /// Optional offline W7 `.mlpackage`/`.mlmodelc` path for all-layers ANE expert predictor.
    ane_predictor_path: ?[:0]const u8 = null,
    /// Carves per-layer `scratch_topk_experts` capture slots (`num_layers * 64 B`) so
    /// single-frame `stepDecode` exposes exact multi-layer GPU router top-K selections
    /// via `lastStepRouterTopK(layer)` for `W8` `--dump-router-trace`.
    enable_router_trace: bool = false,

    // M4 Hybrid ANE/GPU Wavefront Prefill (A1, A3, G6, ADR-0010)
    /// Prompt prefill mode (`auto`, `gpu`, `hybrid`).
    prefill_mode: PrefillMode = .auto,
    /// Pre-compiles ANE attention blocks and 512-token GPU FFN chunk scratch at load time.
    enable_hybrid_prefill: bool = false,
    /// Static KV bucket strategy (`bucketed_full_ane` settled by Spike S6 / A3).
    hybrid_strategy: wavefront.StaticShapeStrategy = .bucketed_full_ane,
    /// Maximum static KV bucket length compiled for ANE hybrid prefill.
    hybrid_max_bucket: u32 = 4096,

    // M4.5 Bare-Metal ARMv9 SME2 Engine & L2-Resident Tree Router Prediction (W15, C11-C13, ADR-0018)
    /// Backend policy for D7 speculative MoE tree router prediction (`auto`, `sme2`, `gpu`).
    sme_router_mode: SmeRouterMode = .auto,

    // M6.5 R5 32K+ GPU Group-64 `q8` Retired KV Tier (ADR-0004, ADR-0019)
    /// When `> 0`, keep at most `N` active `RGBA16Float` IOSurface KV chunks per layer
    /// and compress older completed `chunk_tokens` (`512`-token) chunks on GPU into
    /// group-64 `q8` (`RetiredKvQ8Pool`, `-46.875%` retired KV RAM), recycling active
    /// IOSurface tiles back to the active window. `0` disables retirement (default).
    kv_retire_q8_after_chunks: u32 = 0,

    // M6.8 Wide GPU Prefill, Tail Pruning, Scratch Aliasing, Canary & Live RAM (`ADR-0020`)
    /// GPU prefill backend (`wide` = 512–1024 tok FlashAttention + 64x64 GEMM, default;
    /// `tree64` = legacy `<= 64` `verifyTree` + `commitTreeKv` A/B baseline).
    gpu_prefill_mode: GpuPrefillMode = .wide,
    /// Wide GPU prefill chunk capacity (`512` default; up to `attention.MAX_WIDE_PREFILL_TOKENS = 1024`).
    wide_prefill_chunk_tokens: u32 = 512,
    /// Run startup `.metallib` numerical canary once during load (`G16`).
    startup_canary: bool = true,
    /// When `true` (used by continuous-batching `aminfer serve`), keep `max_seq_len`
    /// intact for `Qwen3BatchRuntime` validation while allocating only `1` minimal
    /// single-request `KvTile` chunk on the base model (saving unused IOSurfaces
    /// and wired RAM when all serving traffic executes through `Qwen3BatchRuntime`).
    continuous_batch_only: bool = false,
    /// Alias single-request wide-prefill rolling activation scratch with `verifyTree`
    /// activation scratch via `WiredArena.allocAliasedPair` (`P0-B2`, never unloading `lm_head`).
    alias_prefill_tree_scratch: bool = true,
    /// Opt-in strict live non-anonymous RAM admission (`--strict-live-ram`, `P1-B`).
    strict_live_ram: bool = false,
    /// Safety margin held back from live zero-swap reclaimable RAM (`P1-B`, default 512 MiB).
    live_safety_margin_bytes: u64 = budget_mod.DEFAULT_LIVE_SAFETY_MARGIN_BYTES,
    /// Optional synthetic live zero-swap RAM override for deterministic tests (`null` reads Mach `HOST_VM_INFO64`).
    live_reclaimable_override: ?u64 = null,
    /// Disable `P0-B1` final-layer `prompt_tail` compute pruning when full-prompt logits are requested.
    compute_all_logits: bool = false,
    /// Enable lossless `P0-B1` final-layer `prompt_tail` compute pruning (default `true`).
    enable_prompt_tail_pruning: bool = true,

    // M6.9 Multi-Generation Apple Silicon & NAX TensorOps (`C16`, `G17`, ADR-0021)
    /// Prefill matmul backend policy (`auto`, `simdgroup`, `nax`).
    prefill_backend_mode: dequant.PrefillBackendMode = .auto,
    /// Turn `NAX` unavailability or startup canary failure into a hard load error (`--strict-nax`).
    strict_nax: bool = false,
    /// Optional explicit memory-bus bandwidth override in GB/s (`--bus-bandwidth-gbs`).
    bus_bandwidth_gbs_override: ?f64 = null,

    // M7.8 Native Kernel Barrier Fusion (`G18`, ADR-0023 §1)
    /// Enable G18 kernel & barrier fusions (`has_residual_epilogue`, `ami_fused_residual_rmsnorm`,
    /// homogeneous `ami_fused_qkv_*`, and `ami_dense_gate_up_swiglu`). Set to `false` for A/B gating.
    enable_g18_fusion: bool = true,
    /// Minimum batched `M` for `ami_fused_qkv_gemm` (calibrated on M4 for zero regression).
    g18_qkv_gemm_min_m: u32 = 64,
    /// Minimum batched `M` for `ami_dense_gate_up_swiglu` GEMM (`32x32` tile).
    g18_swiglu_gemm_min_m: u32 = 32,

    // M8.1 Multi-format Quantization (`G23`), Activation Quantization (`G24`), and ChatTemplate (`W24`)
    /// Opt-in `G24` activation-quantization emulation policy (`.none` default = `0` extra dispatches).
    act_quant_policy: quant_formats.ActQuantPolicy = .none,
    /// Optional explicit `chat_template.json` / `chat_template_spec` path overriding embedded `__meta.chat_template_json`.
    chat_template_json_path: ?[]const u8 = null,
};

pub const LoadError = error{
    MissingTensor,
    UnexpectedTensorShape,
    UnexpectedTensorDType,
    TensorExceedsShardLimit,
    TooManyDispatchesForFrame,
    ColdExpertsRequireFile,
    InvalidHeatProfile,
    HybridPrefillUnsupported,
    SmeCalibrationFailed,
    OutOfMemory,
} || ModelConfig.ConfigError || amf.AmfFile.OpenError || quant.ShapeError ||
    quant_formats.InitError || quant_formats.ShapeError ||
    sysinfo.Error || vmstat.Error || metal.WrapError || budget_mod.PlanError ||
    dequant.InitError || dequant.CanaryError ||
    arena_mod.WiredArena.InitError || arena_mod.WiredArena.AllocError ||
    attention.RetiredKvQ8PoolError ||
    moe.WorkspaceError || aio.EcorePoolError || cache_mod.PoolError ||
    cache_mod.CacheError || expert_mod.NvmeExpert.InitError || page.ShareError ||
    predictor_mod.AneExpertPredictor.Error || wavefront.WavefrontPrefill.InitError ||
    wavefront.AneAttentionBucket.InitError || sme.Error || std.Thread.SpawnError;

pub const StepError = error{
    TokenOutOfRange,
    PositionOutOfRange,
    TreeNotEnabled,
    TreeTooLarge,
    HybridPrefillNotEnabled,
    WavefrontFailed,
    BusContentionDeferred,
} || metal.Error || dequant.EncodeError || moe.EncodeError || hybrid.EncodeError ||
    attention.RetiredKvQ8PoolError ||
    cache_mod.CacheError || predictor_mod.AneExpertPredictor.Error ||
    sme.Error || accept_mod.VerifyError;

pub const CustomStepMropeOverride = struct {
    pipes: *const hybrid.HybridPipelines,
    pos3d_bind: metal.BufferBinding,
    section: hybrid.MropeSection,
};

pub const VerifyTreeResult = struct {
    num_nodes: u32,
    /// `[num_nodes]` greedy argmax token IDs computed on GPU (`encodeArgmaxRows`).
    argmax_tokens: []const u32,
    /// Flat `[num_nodes * vocab_size]` `f16` target logits in wired shared RAM.
    logits_f16: []const f16,
    /// Sum of measured unique active experts across all MoE layers (`0` for dense).
    total_unique_experts: u64,
    /// Mean measured unique active experts per layer (`0.0` for dense).
    avg_unique_experts_per_layer: f64,
    /// Algorithmic bytes moved during this verification pass (using measured unique experts).
    actual_bytes_moved: u64,
};

/// Cold-expert streaming & ANE cross-layer prefetch statistics (`C3`-`C5`, `A2`).
pub const ColdExpertStats = struct {
    total_cold_experts: u32,
    slot_count: u32,
    io_backend: aio.IoBackend,
    ane_predictor_active: bool,
    ane_predictor_uses_ne: bool,
    ane_predictor_compile_ms: f64,
    cache_telemetry: cache_mod.Telemetry,
};

/// Configuration for `Qwen3Model.initHybridPrefill` (`A1`, `A3`, `G6`).
pub const HybridPrefillOptions = struct {
    strategy: wavefront.StaticShapeStrategy = .bucketed_full_ane,
    max_bucket: u32 = 4096,
};

/// Telemetry returned by `Qwen3Model.prefillHybridWavefront` (`A1`, `G6`).
pub const HybridPrefillResult = struct {
    tokens_prefilled: u32,
    argmax_token: u32,
    wavefront_stats: wavefront.WavefrontStats,
    all_outputs_zero_copy: bool,
    all_buckets_use_ane: bool,
};

/// Optional ANE override for `layers[0].o_proj` during `stepDraftTreeBatch` (`D4`/`D5`).
pub const AneOProjHook = struct {
    model: metal.AneModel,
    plan: metal.AnePlan,
    in_bind: metal.BufferBinding,
    out_bind: metal.BufferBinding,
    max_batch_rows: u32,
    c_in: u32,
    c_out: u32,
    last_zero_copy_ok: *bool,
};

pub const LinearBinding = struct {
    weight: metal.BufferBinding,
    scale_bias: ?metal.BufferBinding,
    n: u32,
    k: u32,
    dtype: quant.WeightDType,
    /// Exact canonical `.amf` `DType` (`0..37`, M8.1 `W21`/`W22`/`G23`).
    amf_dtype: amf.DType = .bf16,
    /// Quantization group size (`32`/`64`/`128` for affine; `0` or native block width otherwise).
    group_size: u16 = 64,
    /// True when `amf_dtype == .fp8_e4m3_tensor` carries per-row `f32[N]` scales.
    tensor_scale_per_row: bool = false,
    alg_bytes: u64,
    layout: amf.TensorLayout = .row_major,
    param_kind: amf.QuantParamKind = .affine_scale_bias,
    /// Zero-copy slice into the owning `WiredArena` shard when `layout == .sme2_panel64`
    /// (single-owner invariant, ADR-0018 Safeguard B.2).
    sme_packed: ?[]const u8 = null,
    /// Zero-copy CPU slices into the owning `WiredArena` shard for pure-CPU SME2 draft execution.
    weight_host: []const u8 = &.{},
    scale_bias_host: ?[]const u8 = null,

    pub inline fn effectiveAmfDType(self: LinearBinding) amf.DType {
        // Backward-compatible for synthetic tests that construct `LinearBinding`
        // setting only `.dtype` while leaving `.amf_dtype` at its default `.bf16`.
        if (self.amf_dtype == .bf16 and self.dtype != .bf16) {
            return dequant.weightDTypeToAmf(self.dtype);
        }
        return self.amf_dtype;
    }

    pub inline fn panelDType(self: LinearBinding) sme.PanelDType {
        return sme.panelDTypeFromAmf(self.effectiveAmfDType()) catch sme2_lora.weightDTypeToPanelDType(self.dtype);
    }
};

pub const NormBinding = struct {
    binding: metal.BufferBinding,
    dtype: quant.FloatDType,
    host_bytes: []const u8 = &.{},
};

pub const WeightShard = struct {
    arena: arena_mod.WiredArena,
    buffer: metal.Buffer,
};

pub const SmeExpertTriple = struct {
    gate: []const u8,
    up: []const u8,
    down: []const u8,
    dtype: quant.WeightDType = .q3_affine,
    amf_dtype: amf.DType = .q3_affine,
    param_kind: amf.QuantParamKind = .affine_scale_bias,
    is_cold: bool = false,
};

pub const LayerWeights = struct {
    shard_idx: u16,
    input_layernorm: NormBinding,
    q_proj: LinearBinding,
    k_proj: LinearBinding,
    v_proj: LinearBinding,
    o_proj: LinearBinding,
    q_norm: ?metal.BufferBinding,
    k_norm: ?metal.BufferBinding,
    q_norm_host: ?[]const u8 = null,
    k_norm_host: ?[]const u8 = null,
    qk_norm_dtype: quant.FloatDType,
    post_attention_layernorm: NormBinding,

    // MoE-specific (valid when config.arch == .qwen3_moe)
    router: moe.RouterSource,
    router_amf_dtype: amf.DType = .f16,
    router_group_size: u16 = 64,
    router_tensor_scale_per_row: bool = false,
    router_weight: ?metal.BufferBinding = null,
    router_params: ?metal.BufferBinding = null,
    router_layout: amf.TensorLayout = .row_major,
    router_param_kind: amf.QuantParamKind = .affine_scale_bias,
    router_panel_dtype: ?sme.PanelDType = null,
    /// Zero-copy slice into the owning `WiredArena` shard when `router_layout == .sme2_panel64`.
    router_sme_packed: ?[]const u8 = null,
    /// Uniform expert dtype when `is_heterogeneous_moe == false`; expert 0's dtype otherwise.
    expert_dtype: quant.WeightDType,
    expert_amf_dtype: amf.DType = .q3_affine,
    expert_layout: amf.TensorLayout = .row_major,
    expert_param_kind: amf.QuantParamKind = .affine_scale_bias,
    /// True iff experts inside this layer span > 1 scheme bucket (G13/G23, ADR-0017, ADR-0024).
    is_heterogeneous_moe: bool = false,
    /// True iff any routed expert in this layer requires `QuantFormatPipelines` (`G23`).
    uses_quant_formats_moe: bool = false,
    /// Static expert count per scheme bucket in this layer (`sum == num_experts`).
    expert_scheme_counts: [moe.NUM_SCHEME_BUCKETS]u32 = @splat(0),
    /// Per-bucket `MoeSchemeDesc` (`expert_scheme_descs[0]` used when uniform).
    expert_scheme_descs: [moe.NUM_SCHEME_BUCKETS]moe.MoeSchemeDesc = .{
        .{}, .{}, .{}, .{}, .{},
    },
    /// Device-resident `[num_experts]u8` mapping `expert_id -> @backingInt(WeightDType)`.
    expert_schemes_bind: metal.BufferBinding,
    expert_weights_buf: metal.Buffer,
    expert_table: metal.BufferBinding,
    expert_table_host: []moe.ExpertWeights,
    /// Allocated only when `expert_layout == .sme2_panel64` (slices point zero-copy into shard arena).
    expert_sme_blobs: ?[]SmeExpertTriple = null,

    // Dense-specific (valid when config.arch == .qwen3_dense)
    dense_gate: LinearBinding,
    dense_up: LinearBinding,
    dense_down: LinearBinding,

    // Bindless KV chunk table for this layer (`[active_kv_chunks]KvTilePair` in scratch buffer)
    kv_tiles_binding: metal.BufferBinding,
    kv_tiles_host: []attention.KvTilePair,
    // R5 retired group-64 `q8` chunk IDs (`[max_retired_per_layer]u32`, empty when disabled)
    retired_ids_binding: metal.BufferBinding,
    retired_ids_host: []u32,
};

pub const LM_HEAD_MAX_TILES: usize = 64;

pub const LmHeadTileState = struct {
    max_val: f32 = -std.math.inf(f32),
    sum_exp: f32 = 0.0,
    count: u32 = 0,
    top_ids: [moe.MAX_TOP_K]u32 = @splat(0),
    top_vals: [moe.MAX_TOP_K]f32 = @splat(-std.math.inf(f32)),
};

/// Heap-pinned ARMv9 SME2 runtime state for single-owner `sme2_panel64` execution,
/// L2-resident speculative tree router prediction (`C13`), and non-temporal `ldnt1b`
/// cold-expert / off-GPU small-draft evaluation (`C12`, `D8`). Preallocated once at startup.
pub const SmeRuntime = struct {
    dispatcher: sme.SmeDispatcher,
    x_f32_scratch: []f32,
    x_act_u16_scratch: []align(sme.SVL_BYTES) u16,
    router_logits_f32: []align(sme.SVL_BYTES) f32,
    expert_up_f32: []align(sme.SVL_BYTES) f32,
    expert_inter_u16: []align(sme.SVL_BYTES) u16,
    expert_down_f32: []align(sme.SVL_BYTES) f32,
    expert_acc_f32: []align(sme.SVL_BYTES) f32,
    dense_up_f32: []align(sme.SVL_BYTES) f32,
    x_res_f32: []align(sme.SVL_BYTES) f32,
    rope_inv_freq: []f32,
    lm_tile_stats: []LmHeadTileState,

    // L2-resident D7 router predictor bank (`null` arena when using single-owner `sme2_panel64` routers).
    router_bank_arena: ?arena_mod.WiredArena,
    router_bank_packed: []const u8,
    router_bank_dtype: sme.PanelDType,
    router_bank_sampled: u32,
    router_bank_single_owner: bool,
    router_pred_backend: RouterPredBackend,
    router_pred_sme2_us: f64,
    router_pred_gpu_us: f64,

    fn deinit(self: *SmeRuntime, allocator: std.mem.Allocator) void {
        if (self.router_bank_arena) |*a| a.deinit();
        if (self.lm_tile_stats.len > 0) allocator.free(self.lm_tile_stats);
        if (self.rope_inv_freq.len > 0) allocator.free(self.rope_inv_freq);
        if (self.x_res_f32.len > 0) allocator.free(self.x_res_f32);
        if (self.dense_up_f32.len > 0) allocator.free(self.dense_up_f32);
        if (self.expert_acc_f32.len > 0) allocator.free(self.expert_acc_f32);
        if (self.expert_down_f32.len > 0) allocator.free(self.expert_down_f32);
        if (self.expert_inter_u16.len > 0) allocator.free(self.expert_inter_u16);
        if (self.expert_up_f32.len > 0) allocator.free(self.expert_up_f32);
        if (self.router_logits_f32.len > 0) allocator.free(self.router_logits_f32);
        if (self.x_act_u16_scratch.len > 0) allocator.free(self.x_act_u16_scratch);
        if (self.x_f32_scratch.len > 0) allocator.free(self.x_f32_scratch);
        self.dispatcher.deinit();
        allocator.destroy(self);
    }
};

/// Heap-pinned cold-expert NVMe streaming + ANE predictor state (allocated once
/// at startup so `ExpertCache`'s internal pointers to `pool` and `reader` stay
/// stable when `Qwen3Model` moves by value).
pub const ColdRuntime = struct {
    file: aio.DirectFile,
    pool: cache_mod.ExpertSlotPool,
    reader: aio.AsyncExpertReader,
    expert_cache: cache_mod.ExpertCache,
    ane_predictor: ?*predictor_mod.AneExpertPredictor,
    cold_masks_by_layer: []tree_mod.ExpertBitset,
    layer_has_cold: []bool,
    total_cold_experts: u32,
    pred_bitsets: [predictor_mod.MAX_LOOKAHEAD]tree_mod.ExpertBitset,
    pred_cands: [predictor_mod.MAX_LOOKAHEAD * predictor_mod.MAX_EXPERTS]predictor_mod.PrefetchCandidate,
    cold_bool_scratch: [moe.MAX_EXPERTS]bool,
    csr_orig_tok: [attention.MAX_WIDE_PREFILL_TOKENS * moe.MAX_TOP_K]u32,
    csr_orig_rw: [attention.MAX_WIDE_PREFILL_TOKENS * moe.MAX_TOP_K]f32,
    csr_orig_sk: [attention.MAX_WIDE_PREFILL_TOKENS * moe.MAX_TOP_K]u32,
    ane_req_seq: u64,
    ane_inflight: bool,

    fn deinit(self: *ColdRuntime, allocator: std.mem.Allocator) void {
        if (self.ane_predictor) |pred| {
            if (self.ane_inflight) {
                _ = pred.waitAsync(0, null, &self.pred_bitsets, &self.pred_cands) catch |err| {
                    std.debug.panic("ColdRuntime.deinit waitAsync failed: {}", .{err});
                };
                self.ane_inflight = false;
            }
            pred.deinit(allocator);
            self.ane_predictor = null;
        }
        self.expert_cache.deinit(allocator);
        self.reader.deinit(allocator);
        self.pool.deinit();
        self.file.close();
        allocator.free(self.layer_has_cold);
        allocator.free(self.cold_masks_by_layer);
        allocator.destroy(self);
    }
};

/// Heap-pinned hybrid ANE/GPU wavefront prefill runtime (`A1`, `A3`, `G6`, `ADR-0010`).
pub const HybridPrefillRuntime = struct {
    strategy: wavefront.StaticShapeStrategy,
    chunk_tokens: u32,
    num_layers: u32,
    num_chunks: u32,
    num_buckets: usize,
    buckets: [wavefront.MAX_STATIC_BUCKETS]u32,

    wavefront_sched: *wavefront.WavefrontPrefill,
    ane_buckets: []wavefront.AneAttentionBucket, // [num_layers * num_buckets]
    bound_plans: []wavefront.AneAttentionBucket.BoundPlan, // [num_layers * num_chunks]
    bound_bucket_idx: []usize, // [num_chunks]
    bound_uses_direct_past: []bool, // [num_chunks]

    // Double-buffered zero-copy IOSurface activation tiles (`slot = chunk & 1`)
    x_tiles: [2]metal.KvTile,
    x_norm_tiles: [2]metal.KvTile,
    attn_out_tiles: [2]metal.KvTile,
    mask_tiles: [2][wavefront.MAX_STATIC_BUCKETS]metal.KvTile,
    k_past_tiles: [2][wavefront.MAX_STATIC_BUCKETS]?metal.KvTile,
    v_past_tiles: [2][wavefront.MAX_STATIC_BUCKETS]?metal.KvTile,

    // Preallocated 512-token GPU FFN chunk arena (`G6`)
    ffn_arena: arena_mod.WiredArena,
    ffn_buf: metal.Buffer,
    chunk_token_ids_host: []u32,
    chunk_token_ids_bind: metal.BufferBinding,
    x_norm_chunk_bind: metal.BufferBinding,
    proj_out_chunk_bind: metal.BufferBinding,
    moe_ws_chunk: ?moe.MoeWorkspace,
    dense_gate_chunk_bind: metal.BufferBinding,
    dense_up_chunk_bind: metal.BufferBinding,
    dense_act_chunk_bind: metal.BufferBinding,
    total_wired_bytes: u64,

    fn deinit(self: *HybridPrefillRuntime, allocator: std.mem.Allocator) void {
        self.wavefront_sched.deinit(allocator);
        for (self.bound_plans) |bp| bp.close();
        allocator.free(self.bound_plans);
        allocator.free(self.bound_bucket_idx);
        allocator.free(self.bound_uses_direct_past);
        for (self.ane_buckets) |ab| ab.close();
        allocator.free(self.ane_buckets);
        for (0..2) |s| {
            for (0..self.num_buckets) |bi| {
                if (self.v_past_tiles[s][bi]) |t| t.close();
                if (self.k_past_tiles[s][bi]) |t| t.close();
                self.mask_tiles[s][bi].close();
            }
            self.attn_out_tiles[s].close();
            self.x_norm_tiles[s].close();
            self.x_tiles[s].close();
        }
        self.ffn_buf.close();
        self.ffn_arena.deinit();
        allocator.destroy(self);
    }
};

pub const AmfSource = union(enum) {
    bytes: struct {
        parsed: *const amf.Parsed,
        raw: []const u8,
    },
    file: struct {
        handle: *const amf.AmfFile,
        path: [:0]const u8,
    },

    fn parsed(self: AmfSource) *const amf.Parsed {
        return switch (self) {
            .bytes => |b| b.parsed,
            .file => |f| &f.handle.parsed,
        };
    }

    fn filePath(self: AmfSource) ?[:0]const u8 {
        return switch (self) {
            .bytes => null,
            .file => |f| f.path,
        };
    }

    fn loadBlob(
        self: AmfSource,
        entry: *const amf.TensorEntry,
        arena: *arena_mod.WiredArena,
        verify_crc: bool,
    ) LoadError![]align(page.APPLE_PAGE_SIZE) u8 {
        switch (self) {
            .bytes => |b| {
                if (verify_crc) {
                    return b.parsed.loadBlobFromBytes(b.raw, entry, arena);
                }
                const start: usize = @intCast(entry.blob_offset);
                const len: usize = @intCast(entry.blob_bytes);
                if (start + len > b.raw.len) return error.BlobOutOfBounds;
                const dst = try arena.allocPages(len);
                @memcpy(dst, b.raw[start .. start + len]);
                return dst;
            },
            .file => |f| {
                if (verify_crc) {
                    return f.handle.loadBlob(entry, arena);
                }
                const len: usize = @intCast(entry.blob_bytes);
                const dst = try arena.allocPages(len);
                var done: usize = 0;
                while (done < dst.len) {
                    const rc = std.c.pread(f.handle.fd, dst.ptr + done, dst.len - done, @intCast(entry.blob_offset + done));
                    if (rc < 0) {
                        if (std.c.errno(rc) == .INTR) continue;
                        return error.ReadFailed;
                    }
                    if (rc == 0) return error.ShortRead;
                    done += @intCast(rc);
                }
                return dst;
            },
        }
    }
};

pub const Qwen3Model = struct {
    config: ModelConfig,
    max_seq_len: u32,
    chunk_tokens: u32,
    num_chunks: u32,
    max_tree_nodes: u32,
    enable_feature_taps: bool,
    aux_layer_ids: [3]u32,
    timeout_ms: u64,
    wired_budget_bytes: u64,
    total_wired_bytes: u64,
    seq_len: u32,
    prefill_mode: PrefillMode,

    device: metal.Device,
    library: metal.Library,
    dequant_pipes: dequant.DequantPipelines,
    attn_pipes: attention.AttentionPipelines,
    moe_pipes: moe.MoePipelines,
    compute: metal.Compute,

    shards: []WeightShard,
    scratch_arena: arena_mod.WiredArena,
    scratch_buf: metal.Buffer,

    /// Flat `[num_layers * num_chunks * 2]` IOSurface KV tiles (K then V per chunk).
    kv_tiles: []metal.KvTile,
    layers: []LayerWeights,

    // Global weights (`lm_head` aliases `embed` directly when `tie_word_embeddings` is true)
    embed_shard_idx: u16,
    embed: LinearBinding,
    final_norm: NormBinding,
    lm_head: LinearBinding,

    // Preallocated hot-path activation slices & bindings inside `scratch_arena`/`scratch_buf`
    x_host: []f16,
    x_norm_host: []f16,
    q_host: []f16,
    k_host: []f16,
    v_host: []f16,
    attn_out_host: []f16,
    proj_out_host: []f16,
    logits_mut_host: []f16,
    logits_host: []const f16,
    out_token_ids_host: []u32,
    out_token_id_host: *u32,
    last_logits_row: usize,

    x_bind: metal.BufferBinding,
    x_norm_bind: metal.BufferBinding,
    q_bind: metal.BufferBinding,
    k_bind: metal.BufferBinding,
    v_bind: metal.BufferBinding,
    attn_out_bind: metal.BufferBinding,
    proj_out_bind: metal.BufferBinding,
    logits_bind: metal.BufferBinding,
    out_token_id_bind: metal.BufferBinding,
    gqa_scratch_bind: metal.BufferBinding,

    // Preallocated M3 tree-verification & feature-tap scratch (zero hot-path heap alloc)
    tree_token_ids_host: []u32,
    tree_positions_host: []u32,
    tree_ancestor_masks_host: []u64,
    tree_accepted_nodes_host: []u32,
    topk_host: []moe.TopKCandidate,
    tree_token_ids_bind: metal.BufferBinding,
    tree_positions_bind: metal.BufferBinding,
    tree_ancestor_masks_bind: metal.BufferBinding,
    tree_accepted_nodes_bind: metal.BufferBinding,
    topk_bind: metal.BufferBinding,
    tree_k_base_off: u64,
    tree_v_base_off: u64,
    tree_kv_layer_stride: u64,
    gqa_tree_scratch_bind: metal.BufferBinding,

    aux_concat_host: []f16,
    aux_concat_bind: metal.BufferBinding,
    accepted_aux_host: []f16,
    accepted_aux_bind: metal.BufferBinding,
    accepted_top_host: []f16,
    accepted_top_bind: metal.BufferBinding,

    // Arch-specific FFN scratch
    moe_ws: ?moe.MoeWorkspace,
    layer_sched_hdr_base_off: u64,
    layer_sched_hdr_raw: []u8,
    router_trace_enabled: bool = false,
    router_trace_base_off: u64 = 0,
    router_trace_host: []u32 = &.{},
    pred_topk_base_off: u64,
    pred_topk_layer_stride: u64,
    pred_topk_host: []u32,
    dense_gate_host: []f16,
    dense_up_host: []f16,
    dense_act_host: []f16,
    dense_gate_bind: metal.BufferBinding,
    dense_up_bind: metal.BufferBinding,
    dense_act_bind: metal.BufferBinding,

    // Precomputed algorithmic traffic constants
    total_layers_static_bytes: u64,
    total_layers_non_expert_bytes: u64,
    single_expert_bytes: u64,
    embed_row_alg_bytes: u64,
    global_head_bytes: u64,

    // M5 G13 Static Per-Expert Quantization Scheme & Exact Byte Tables (ADR-0017)
    is_heterogeneous_moe: bool,
    /// Flat `[num_hidden_layers * num_experts]` static per-expert `WeightDType` (empty for dense).
    expert_dtypes: []quant.WeightDType,
    /// Flat `[num_hidden_layers * num_experts]` exact algorithmic bytes per expert (empty for dense).
    expert_bytes: []u64,
    /// Flat `[num_hidden_layers * num_experts]` `u32` byte table for `D7` pruning (`PruneCostModel`).
    expert_bytes_u32: []u32,

    // M4 Cold-Expert NVMe Streaming + ANE Predictor & Hybrid Wavefront Prefill runtimes
    cold_rt: ?*ColdRuntime,
    cold_expert_min_weight: f32 = 0.0,
    hybrid_rt: ?*HybridPrefillRuntime,

    // M4.5 Single-Owner SME2 Weight Ownership & L2-Resident Tree Router Runtime (`W15`, `C11`-`C13`)
    has_sme2_weights: bool,
    has_pure_cpu_sme2_dense: bool,
    sme_router_mode: SmeRouterMode,
    sme_rt: ?*SmeRuntime,

    // M6.5 R5 Tiered Group-64 `q8` Retired KV Cache (`ADR-0004`, `ADR-0019`)
    kv_retire_after_chunks: u32,
    active_kv_chunks: u32,
    num_retired_chunks: u32,
    max_retired_per_layer: u32,
    kv_retire_events: u64,
    active_kv_wired_bytes: u64,
    retired_kv_wired_bytes: u64,
    retired_kv_pool: ?attention.RetiredKvQ8Pool,
    active_tile_phys_ring: []u32,

    // M6.8 Wide GPU Prefill (`G15`), Tail Pruning (`P0-B1`), Aliased Scratch (`P0-B2`),
    // Live RAM Admission (`P1-B`) & Startup `.metallib` Canary (`G16`)
    gpu_prefill_mode: GpuPrefillMode,
    wide_prefill_max_tokens: u32,
    supports_wide_flash_attn: bool,
    compute_all_logits: bool,
    enable_prompt_tail_pruning: bool,
    canary_result: ?dequant.CanaryResult,
    live_admission: budget_mod.LiveAdmissionPlan,
    aliased_scratch_saved_bytes: usize,
    wp_token_ids_host: []u32,
    wp_token_ids_bind: metal.BufferBinding,
    wp_x_host: []f16,
    wp_x_norm_host: []f16,
    wp_q_host: []f16,
    wp_k_host: []f16,
    wp_v_host: []f16,
    wp_attn_out_host: []f16,
    wp_proj_out_host: []f16,
    wp_dense_gate_host: []f16,
    wp_dense_up_host: []f16,
    wp_dense_act_host: []f16,
    wp_x_bind: metal.BufferBinding,
    wp_x_norm_bind: metal.BufferBinding,
    wp_q_bind: metal.BufferBinding,
    wp_k_bind: metal.BufferBinding,
    wp_v_bind: metal.BufferBinding,
    wp_attn_out_bind: metal.BufferBinding,
    wp_proj_out_bind: metal.BufferBinding,
    wp_moe_ws: ?moe.MoeWorkspace,
    wp_dense_gate_bind: metal.BufferBinding,
    wp_dense_up_bind: metal.BufferBinding,
    wp_dense_act_bind: metal.BufferBinding,

    // M6.9 Multi-Generation Apple Silicon & NAX TensorOps (`C16`, `G17`, ADR-0021)
    chip_profile: chip_profile_mod.ChipProfile,

    // M7.5 Runtime Multi-LoRA (`W19`) & Final-RMSNorm Embedding Tap (`C21`)
    lora_registry: ?*lora.LoraRegistry = null,
    active_lora_slot: u32 = lora.NO_ADAPTER,
    last_final_norm_hidden_rows: u32 = 0,
    last_final_norm_uses_wide: bool = false,

    // M7.8 Native Kernel Barrier Fusion (`G18`, ADR-0023 §1)
    enable_g18_fusion: bool = true,
    g18_qkv_gemm_min_m: u32 = 64,
    g18_swiglu_gemm_min_m: u32 = 32,

    // M8.1 Multi-format Quantization (`G23`), Activation Quantization (`G24`), and ChatTemplate (`W24`)
    qf_pipes: ?quant_formats.QuantFormatPipelines = null,
    act_quant_policy: quant_formats.ActQuantPolicy = .none,
    qf_tile_region: ?page.WiredRegion = null,
    qf_tile_buf: ?metal.Buffer = null,
    qf_tile_bytes: u64 = 0,
    act_quant_region: ?page.WiredRegion = null,
    act_quant_buf: ?metal.Buffer = null,
    act_quant_bytes: u64 = 0,
    embed_dequant_f32: ?[]f32 = null,
    chat_template: ?chat_template_mod.ChatTemplate = null,
    custom_step_embed_override: ?metal.BufferBinding = null,
    custom_step_mrope_override: ?CustomStepMropeOverride = null,

    // M9.22 (`R10`): Loaded `.amf` checkpoint header + directory CRC-32 identity.
    amf_header_crc32: u32 = 0,
    amf_dir_crc32: u32 = 0,

    // M9.26 (`W35`, ADR-0035 Stage 3A-0): Optional offline imatrix activation-norm collector
    // (`null` on all serving/decode hot paths -> zero allocation, single pointer check).
    imatrix_collector: ?*imatrix_mod.ImatrixCollector = null,

    pub fn loadFromBytes(
        allocator: std.mem.Allocator,
        amf_bytes: []const u8,
        config: ModelConfig,
        options: LoadOptions,
    ) LoadError!Qwen3Model {
        var parsed = try amf.Parsed.parseBytes(allocator, amf_bytes);
        defer parsed.deinit(allocator);
        return loadInternal(allocator, .{ .bytes = .{ .parsed = &parsed, .raw = amf_bytes } }, config, options);
    }

    pub fn loadFromFile(
        allocator: std.mem.Allocator,
        amf_path: [:0]const u8,
        config: ModelConfig,
        options: LoadOptions,
    ) LoadError!Qwen3Model {
        var file = try amf.AmfFile.open(allocator, amf_path);
        defer file.close(allocator);
        return loadInternal(allocator, .{ .file = .{ .handle = &file, .path = amf_path } }, config, options);
    }

    /// Loads a `.amf` model resolving `config.json` with `W18` precedence:
    ///   1. `explicit_config_path` (`--config` override)
    ///   2. Embedded `__meta.config_json` inside `amf_path`
    ///   3. Sidecar `config.json` next to `amf_path`
    pub fn loadFromFileAutoConfig(
        allocator: std.mem.Allocator,
        amf_path: [:0]const u8,
        explicit_config_path: ?[]const u8,
        options: LoadOptions,
    ) (LoadError || amf.ResolveMetadataError)!Qwen3Model {
        var file = try amf.AmfFile.open(allocator, amf_path);
        defer file.close(allocator);
        var resolved_cfg = try amf.resolveConfigJsonAlloc(allocator, &file, amf_path, explicit_config_path);
        defer resolved_cfg.deinit(allocator);
        const cfg = try ModelConfig.fromJson(allocator, resolved_cfg.bytes);
        return loadInternal(allocator, .{ .file = .{ .handle = &file, .path = amf_path } }, cfg, options);
    }

    /// Returns this model's projection geometry for initializing a `lora.LoraRegistry` (`W19`).
    pub fn baseLoraShape(self: *const Qwen3Model) lora.BaseModelShape {
        return .{
            .num_layers = self.config.num_hidden_layers,
            .hidden_size = self.config.hidden_size,
            .q_dim = self.config.qDim(),
            .kv_dim = self.config.kvDim(),
            .intermediate_size = self.config.intermediate_size,
        };
    }

    /// Attaches a non-owning preallocated `LoraRegistry` (`W19`). Detaching (`null`)
    /// immediately restores the untouched zero-overhead base hot path.
    pub fn attachLoraRegistry(self: *Qwen3Model, registry: ?*lora.LoraRegistry) void {
        self.lora_registry = registry;
        if (registry == null) self.active_lora_slot = lora.NO_ADAPTER;
    }

    pub fn setActiveLoraSlot(self: *Qwen3Model, slot_id: u32) void {
        self.active_lora_slot = slot_id;
    }

    /// Parses `"<base>:<adapter>"` and sets the active LoRA slot (`NO_ADAPTER` for plain `"<base>"`).
    pub fn selectModelAdapter(self: *Qwen3Model, model_selector: []const u8) lora.LoraError!void {
        const sel = lora.parseModelSelector(model_selector);
        if (sel.adapter == null) {
            self.active_lora_slot = lora.NO_ADAPTER;
            return;
        }
        const reg = self.lora_registry orelse return error.AdapterNotFound;
        self.active_lora_slot = (try reg.resolveModelSelector(model_selector)) orelse lora.NO_ADAPTER;
    }

    /// Single-branch gate checked strictly OUTSIDE transformer layer loops (`0` instructions
    /// added to the base forward pass when `active_adapters == 0`).
    pub inline fn hasActiveLora(self: *const Qwen3Model) bool {
        const reg = self.lora_registry orelse return false;
        return reg.activeAdapterCount() > 0 and self.active_lora_slot != lora.NO_ADAPTER;
    }

    pub fn deinit(self: *Qwen3Model, allocator: std.mem.Allocator) void {
        self.compute.close();
        if (self.sme_rt) |srt| {
            srt.deinit(allocator);
            self.sme_rt = null;
        }
        if (self.hybrid_rt) |hrt| {
            hrt.deinit(allocator);
            self.hybrid_rt = null;
        }
        if (self.cold_rt) |crt| {
            crt.deinit(allocator);
            self.cold_rt = null;
        }
        if (self.expert_bytes_u32.len > 0) allocator.free(self.expert_bytes_u32);
        if (self.expert_bytes.len > 0) allocator.free(self.expert_bytes);
        if (self.expert_dtypes.len > 0) allocator.free(self.expert_dtypes);
        for (self.layers) |layer| {
            if (layer.expert_sme_blobs) |esb| allocator.free(esb);
        }
        if (self.embed_dequant_f32) |ed| allocator.free(ed);
        if (self.qf_pipes) |*qfp| qfp.close();
        if (self.qf_tile_buf) |tb| tb.close();
        if (self.qf_tile_region) |tr| tr.deinit();
        if (self.act_quant_buf) |ab| ab.close();
        if (self.act_quant_region) |ar| ar.deinit();
        self.moe_pipes.close();
        self.attn_pipes.close();
        self.dequant_pipes.close();
        self.library.close();
        for (self.kv_tiles) |tile| tile.close();
        allocator.free(self.kv_tiles);
        allocator.free(self.active_tile_phys_ring);
        self.scratch_buf.close();
        for (self.shards) |shard| shard.buffer.close();
        self.device.close();
        self.scratch_arena.deinit();
        for (self.shards) |*shard| shard.arena.deinit();
        allocator.free(self.shards);
        allocator.free(self.layers);
    }

    pub fn resetKvCache(self: *Qwen3Model) void {
        self.seq_len = 0;
        self.num_retired_chunks = 0;
        self.kv_retire_events = 0;
        if (self.retired_kv_pool) |*pool| {
            pool.reset();
        }
        for (0..self.active_kv_chunks) |i| {
            self.active_tile_phys_ring[i] = @intCast(i);
        }
        syncActiveKvTileTables(self);
    }

    pub fn kvRetireEnabled(self: *const Qwen3Model) bool {
        return self.retired_kv_pool != null;
    }

    pub fn retiredKvChunks(self: *const Qwen3Model) u32 {
        return self.num_retired_chunks;
    }

    pub fn kvRetireEvents(self: *const Qwen3Model) u64 {
        return self.kv_retire_events;
    }

    pub fn activeKvWiredBytes(self: *const Qwen3Model) u64 {
        return self.active_kv_wired_bytes;
    }

    pub fn retiredKvWiredBytes(self: *const Qwen3Model) u64 {
        return self.retired_kv_wired_bytes;
    }

    pub fn shardCount(self: *const Qwen3Model) usize {
        return self.shards.len;
    }

    pub fn totalWiredBytes(self: *const Qwen3Model) u64 {
        return self.total_wired_bytes;
    }

    pub fn singleExpertBytes(self: *const Qwen3Model) u64 {
        return self.single_expert_bytes;
    }

    /// True iff any MoE layer in this checkpoint stores mixed per-expert
    /// quantization schemes (G13 / ADR-0017). False for dense and uniform MoE models.
    pub fn isHeterogeneousMoe(self: *const Qwen3Model) bool {
        return self.is_heterogeneous_moe;
    }

    /// Exact algorithmic weight + scale_bias bytes read for expert `(layer, expert)`
    /// (`gate_proj + up_proj + down_proj`), exposed for `SpecEngine` `D7` pruning.
    pub fn expertBytes(self: *const Qwen3Model, layer: usize, expert: usize) u64 {
        std.debug.assert(self.config.arch == .qwen3_moe);
        const idx = layer * @as(usize, self.config.num_experts) + expert;
        return self.expert_bytes[idx];
    }

    /// Static `WeightDType` scheme of expert `(layer, expert)` (`ADR-0017`).
    pub fn expertDType(self: *const Qwen3Model, layer: usize, expert: usize) quant.WeightDType {
        std.debug.assert(self.config.arch == .qwen3_moe);
        const idx = layer * @as(usize, self.config.num_experts) + expert;
        return self.expert_dtypes[idx];
    }

    /// Flat `[num_hidden_layers * num_experts]` `u32` expert byte table for `D7` pruning.
    pub fn expertBytesFlatU32(self: *const Qwen3Model) []const u32 {
        return self.expert_bytes_u32;
    }

    /// Flat `[num_hidden_layers * num_experts]` static per-expert `WeightDType` table.
    pub fn expertDTypesFlat(self: *const Qwen3Model) []const quant.WeightDType {
        return self.expert_dtypes;
    }

    pub fn totalLayersNonExpertBytes(self: *const Qwen3Model) u64 {
        return self.total_layers_non_expert_bytes;
    }

    /// Mean algorithmic bytes transferred by one transformer layer at `seq_len`
    /// (dense attention weights + active FFN weights + norms + KV read/write).
    pub fn bytesPerLayerToken(self: *const Qwen3Model, seq_len: u32) u64 {
        const retired_toks: u64 = @min(@as(u64, seq_len), @as(u64, self.num_retired_chunks) * @as(u64, self.chunk_tokens));
        const active_toks: u64 = @as(u64, seq_len) - retired_toks;
        const q8_row_bytes: u64 = (@as(u64, self.config.head_dim) / attention.KV_Q8_GROUP_SIZE) * attention.KV_Q8_GROUP_BYTES;
        const kv_read_active: u64 = 2 * @as(u64, self.config.num_key_value_heads) * active_toks * self.config.head_dim * @sizeOf(f16);
        const kv_read_retired: u64 = 2 * @as(u64, self.config.num_key_value_heads) * retired_toks * q8_row_bytes;
        const kv_write: u64 = 2 * @as(u64, self.config.num_key_value_heads) * self.config.head_dim * @sizeOf(f16);
        return (self.total_layers_static_bytes / self.config.num_hidden_layers) + kv_read_active + kv_read_retired + kv_write;
    }

    /// Algorithmic bytes transferred by global embedding row + final norm + `lm_head`.
    pub fn bytesGlobalHead(self: *const Qwen3Model) u64 {
        return self.global_head_bytes;
    }

    /// Algorithmic bytes transferred by one complete `stepDecode` at `seq_len`.
    pub fn bytesPerDecodeToken(self: *const Qwen3Model, seq_len: u32) u64 {
        const retired_toks: u64 = @min(@as(u64, seq_len), @as(u64, self.num_retired_chunks) * @as(u64, self.chunk_tokens));
        const active_toks: u64 = @as(u64, seq_len) - retired_toks;
        const q8_row_bytes: u64 = (@as(u64, self.config.head_dim) / attention.KV_Q8_GROUP_SIZE) * attention.KV_Q8_GROUP_BYTES;
        const kv_per_layer: u64 =
            2 * @as(u64, self.config.num_key_value_heads) * (active_toks + 1) * self.config.head_dim * @sizeOf(f16) +
            2 * @as(u64, self.config.num_key_value_heads) * retired_toks * q8_row_bytes;
        return self.total_layers_static_bytes + @as(u64, self.config.num_hidden_layers) * kv_per_layer + self.global_head_bytes;
    }

    pub fn readLogitsF16(self: *const Qwen3Model) []const f16 {
        return self.logits_host[0..self.config.vocab_size];
    }

    /// Returns the most recently computed token's logits row (`[vocab_size]f16`),
    /// tracking `last_logits_row` across single-token `stepDecode`, `prefillChunk`,
    /// `verifyTree`, and `prefillHybridWavefront`.
    pub fn readLastLogitsF16(self: *const Qwen3Model) []const f16 {
        const v: usize = self.config.vocab_size;
        return self.logits_host[self.last_logits_row * v .. (self.last_logits_row + 1) * v];
    }

    /// Base device `BufferBinding` backing `logits_host` (`[max_rows, vocab_size]f16`).
    pub fn logitsBaseBinding(self: *const Qwen3Model) metal.BufferBinding {
        return self.logits_bind;
    }

    /// Device `BufferBinding` for the row returned by `readLastLogitsF16()` (`G21`).
    pub fn lastLogitsBinding(self: *const Qwen3Model) metal.BufferBinding {
        const byte_off = @as(u64, self.last_logits_row) * @as(u64, self.config.vocab_size) * @sizeOf(f16);
        return .{
            .buffer = self.logits_bind.buffer,
            .offset = self.logits_bind.offset + byte_off,
        };
    }

    /// Samples a token from `readLastLogitsF16()` at `temperature > 0` using
    /// caller-preallocated `p_res` scratch (`len >= vocab_size`) and `rng` (`D11`).
    /// Zero dynamic heap allocation.
    pub fn sampleFromLastLogits(
        self: *const Qwen3Model,
        temperature: f32,
        rng: std.Random,
        p_res: []f32,
    ) accept_mod.VerifyError!u32 {
        try accept_mod.softmaxRow(f16, self.readLastLogitsF16(), temperature, p_res);
        return accept_mod.sampleCategorical(p_res[0..self.config.vocab_size], rng);
    }

    pub fn hasSme2Weights(self: *const Qwen3Model) bool {
        return self.has_sme2_weights;
    }

    /// True when every transformer layer projection is `sme2_panel64` on a dense
    /// model with tree drafting enabled, allowing `stepDraftTreeBatch` and
    /// `prefillChunk` to execute 100% off-GPU on ARMv9 SME2 (`ldnt1b`) with zero
    /// Metal GPU queue contention (`C12`, `C13`, `D8`).
    pub fn hasPureCpuSme2Draft(self: *const Qwen3Model) bool {
        return self.has_pure_cpu_sme2_dense;
    }

    pub fn routerPredCalibration(self: *const Qwen3Model) SmeRouterCalibration {
        const srt = self.sme_rt orelse return .{};
        return .{
            .backend = srt.router_pred_backend,
            .sme2_us = srt.router_pred_sme2_us,
            .gpu_us = srt.router_pred_gpu_us,
            .bank_bytes = if (srt.router_bank_arena) |*a| a.bytes().len else 0,
            .sampled_layers = srt.router_bank_sampled,
        };
    }

    /// Returns the unnormalized top-layer hidden state `[num_nodes * hidden_size]`
    /// written by the most recent `stepDecode`, `prefillToken`, or `verifyTree`.
    pub fn readTopHiddenF16(self: *const Qwen3Model, num_nodes: u32) []const f16 {
        const count = @as(usize, @min(num_nodes, self.max_tree_nodes)) * self.config.hidden_size;
        return self.x_host[0..count];
    }

    /// Returns the concatenated 3-layer EAGLE-3 auxiliary features
    /// `[num_nodes * 3 * hidden_size]` when `enable_feature_taps == true`.
    pub fn readAuxConcatF16(self: *const Qwen3Model, num_nodes: u32) []const f16 {
        if (!self.enable_feature_taps) return &.{};
        const count = @as(usize, @min(num_nodes, self.max_tree_nodes)) * 3 * self.config.hidden_size;
        return self.aux_concat_host[0..count];
    }

    /// Returns the exact `top_k` expert IDs routed on `layer_idx` during the most
    /// recent `stepDecode` when `LoadOptions.enable_router_trace == true`.
    pub fn lastStepRouterTopK(self: *const Qwen3Model, layer_idx: usize) ?[]const u32 {
        if (!self.router_trace_enabled or self.config.arch != .qwen3_moe) return null;
        if (layer_idx >= self.layers.len) return null;
        const top_k: usize = self.config.num_experts_per_tok;
        const base = layer_idx * moe.MAX_TOP_K;
        if (base + top_k > self.router_trace_host.len) return null;
        return self.router_trace_host[base .. base + top_k];
    }

    pub fn hasColdExperts(self: *const Qwen3Model) bool {
        return self.cold_rt != null;
    }

    pub fn hasHybridPrefill(self: *const Qwen3Model) bool {
        return self.hybrid_rt != null;
    }

    pub fn coldStats(self: *const Qwen3Model) ?ColdExpertStats {
        const crt = self.cold_rt orelse return null;
        return .{
            .total_cold_experts = crt.total_cold_experts,
            .slot_count = crt.pool.numSlots(),
            .io_backend = crt.reader.activeBackend(),
            .ane_predictor_active = crt.ane_predictor != null,
            .ane_predictor_uses_ne = if (crt.ane_predictor) |p| p.usesNeuralEngine() else false,
            .ane_predictor_compile_ms = if (crt.ane_predictor) |p| p.totalCompileMs() else 0.0,
            .cache_telemetry = crt.expert_cache.telemetry(),
        };
    }

    pub fn resetColdTelemetry(self: *Qwen3Model) void {
        if (self.cold_rt) |crt| crt.expert_cache.resetTelemetry();
    }

    pub fn setColdExpertMinWeight(self: *Qwen3Model, min_weight: f32) void {
        self.cold_expert_min_weight = @max(@as(f32, 0.0), min_weight);
    }

    pub fn coldExpertMinWeight(self: *const Qwen3Model) f32 {
        return self.cold_expert_min_weight;
    }

    /// Populates `out_cold_masks[0..sampled]` with bitsets of currently non-resident
    /// cold experts at the exact `sampled` layers probed by `predictMoEExperts*` (`D7`).
    /// Returns the number of sampled layers populated (`0` when no cold experts exist).
    pub fn fillSampledColdMasks(self: *const Qwen3Model, out_cold_masks: []tree_mod.ExpertBitset) u32 {
        const crt = self.cold_rt orelse return 0;
        if (self.config.arch != .qwen3_moe) return 0;
        const n_layers = self.config.num_hidden_layers;
        const sampled: u32 = @min(n_layers, MAX_EXPERT_PRED_LAYERS);
        if (out_cold_masks.len < sampled) return 0;
        const n_exp = self.config.num_experts;
        for (0..sampled) |s| {
            const l_idx: u16 = @intCast(if (sampled == n_layers) s else (s * (n_layers - 1)) / (sampled - 1));
            var mask = tree_mod.ExpertBitset.empty();
            for (0..n_exp) |e| {
                if (crt.cold_masks_by_layer[l_idx].contains(@intCast(e)) and
                    !crt.expert_cache.isResident(l_idx, @intCast(e)))
                {
                    mask.set(@intCast(e));
                }
            }
            out_cold_masks[s] = mask;
        }
        return sampled;
    }

    /// True when wide-chunk (`512–1024`-token) GPU FlashAttention + `64x64` GEMM
    /// prefill (`G15`, ADR-0020) is active on this model.
    pub fn usesWideGpuPrefill(self: *const Qwen3Model) bool {
        return self.gpu_prefill_mode == .wide and
            self.wide_prefill_max_tokens > 0 and
            self.supports_wide_flash_attn and
            !self.has_sme2_weights and
            !self.has_pure_cpu_sme2_dense;
    }

    /// Maximum single-pass GPU prefill chunk length (`512–1024` in `.wide` mode,
    /// `max_tree_nodes` in `.tree64` mode).
    pub fn prefillChunkCap(self: *const Qwen3Model) u32 {
        if (self.usesWideGpuPrefill()) {
            return if (self.retired_kv_pool != null)
                @min(self.wide_prefill_max_tokens, self.chunk_tokens)
            else
                self.wide_prefill_max_tokens;
        }
        return self.max_tree_nodes;
    }

    // Metal 4 GPU, cold-expert NVMe, and hybrid ANE/GPU execution methods.
    pub const prefillToken = gpu_ane_exec.prefillToken;
    pub const stepDecode = gpu_ane_exec.stepDecode;
    pub const initImatrixCollector = gpu_ane_exec.initImatrixCollector;
    pub const initImatrixCollectorWithOptions = gpu_ane_exec.initImatrixCollectorWithOptions;
    pub const collectImatrixPrompt = gpu_ane_exec.collectImatrixPrompt;
    pub const stepDecodeVision = gpu_ane_exec.stepDecodeVision;
    pub const encodeLinearGemv = gpu_ane_exec.encodeLinearGemv;
    pub const encodeLinearGemvResidual = gpu_ane_exec.encodeLinearGemvResidual;
    pub const encodeLinearBatched = gpu_ane_exec.encodeLinearBatched;
    pub const encodeLinearBatchedResidual = gpu_ane_exec.encodeLinearBatchedResidual;
    pub const encodeLinearGemm = gpu_ane_exec.encodeLinearGemm;
    pub const encodeLinearGemmWithTile = gpu_ane_exec.encodeLinearGemmWithTile;
    pub const encodeLinearGemmWithTileResidual = gpu_ane_exec.encodeLinearGemmWithTileResidual;
    pub const LinearDispatchMode = gpu_ane_exec.LinearDispatchMode;
    pub const encodeQkvProj = gpu_ane_exec.encodeQkvProj;
    pub const encodeMoELayerDispatch = gpu_ane_exec.encodeMoELayerDispatch;
    pub const encodeEmbedLookupUnified = gpu_ane_exec.encodeEmbedLookupUnified;
    pub const verifyTree = gpu_ane_exec.verifyTree;
    pub const commitTreeKv = gpu_ane_exec.commitTreeKv;
    pub const FinalNormTapMode = gpu_ane_exec.FinalNormTapMode;
    pub const readFinalNormHiddenF16 = gpu_ane_exec.readFinalNormHiddenF16;
    pub const prefillFinalNormHidden = gpu_ane_exec.prefillFinalNormHidden;
    pub const prefillEmbeddings = gpu_ane_exec.prefillEmbeddings;
    pub const scoreRerankSequence = gpu_ane_exec.scoreRerankSequence;
    pub const rerankSequences = gpu_ane_exec.rerankSequences;
    pub const prefillChunk = gpu_ane_exec.prefillChunk;
    pub const prefillChunkWithOptions = gpu_ane_exec.prefillChunkWithOptions;
    pub const stepDraftTreeBatch = gpu_ane_exec.stepDraftTreeBatch;
    pub const runLayerFfnChunk = gpu_ane_exec.runLayerFfnChunk;
    pub const initHybridPrefill = gpu_ane_exec.initHybridPrefill;
    pub const prefillHybridWavefront = gpu_ane_exec.prefillHybridWavefront;
    pub const shouldUseHybridWavefront = gpu_ane_exec.shouldUseHybridWavefront;
    pub const prefillPrompt = gpu_ane_exec.prefillPrompt;
    pub const extractLinearWeightsF16 = gpu_ane_exec.extractLinearWeightsF16;
    pub const extractRouterWeightsF16 = gpu_ane_exec.extractRouterWeightsF16;
    pub const buildAnePredictor = gpu_ane_exec.buildAnePredictor;
    pub const stepDecodeCaptureLayerRouting = gpu_ane_exec.stepDecodeCaptureLayerRouting;
    pub const evalGpuRouterLookahead = gpu_ane_exec.evalGpuRouterLookahead;

    // ARMv9.2 SME2, MoE router prediction, and W19 multi-LoRA execution methods.
    pub const evalSwiGluExpertSme2 = sme2_lora.evalSwiGluExpertSme2;
    pub const predictMoEExperts = sme2_lora.predictMoEExperts;
    pub const predictMoEExpertsForTokens = sme2_lora.predictMoEExpertsForTokens;
    pub const predictMoEExpertsForTokensGpu = sme2_lora.predictMoEExpertsForTokensGpu;
    pub const predictMoEExpertsForTokensSme2 = sme2_lora.predictMoEExpertsForTokensSme2;
};

pub fn syncActiveKvTileTables(self: *Qwen3Model) void {
    const active_n: usize = self.active_kv_chunks;
    for (self.layers, 0..) |layer, l| {
        for (0..active_n) |slot| {
            const phys: usize = self.active_tile_phys_ring[slot];
            const tbase = (l * active_n + phys) * 2;
            layer.kv_tiles_host[slot] = attention.KvTilePair.fromTiles(
                self.kv_tiles[tbase],
                self.kv_tiles[tbase + 1],
                .rgba16f,
            );
        }
    }
}

/// Compresses the oldest active `chunk_tokens` (`512`-token) KV chunk across
/// all layers on GPU into `retired_kv_pool` (`group-64 q8`), rotates its
/// `IOSurface` `KvTilePair` back to the tail of the active window, and
/// updates every layer's bindless tile table (`0` dynamic heap allocs).
pub fn retireOldestActiveChunk(self: *Qwen3Model) StepError!void {
    var pool = &(self.retired_kv_pool.?);
    std.debug.assert(self.num_retired_chunks < self.max_retired_per_layer);
    const retired_idx: usize = self.num_retired_chunks;
    const phys_oldest: usize = self.active_tile_phys_ring[0];
    const active_n: usize = self.active_kv_chunks;

    var frame = try self.compute.beginFrame(self.timeout_ms);
    errdefer frame.abort();

    for (self.layers, 0..) |layer, l| {
        const dst_slot = try pool.acquireSlot();
        layer.retired_ids_host[retired_idx] = dst_slot;
        const tbase = (l * active_n + phys_oldest) * 2;
        try self.attn_pipes.encodeKvRetireTileToQ8(&frame, .{
            .k_tile = self.kv_tiles[tbase],
            .v_tile = self.kv_tiles[tbase + 1],
            .pool = pool,
            .pool_buf = self.scratch_buf,
            .dst_slot = dst_slot,
        }, false);
    }

    const sig = try frame.commit();
    try self.compute.wait(sig, self.timeout_ms);

    // Rotate the recycled physical IOSurface tile to the back of the active window.
    if (active_n > 1) {
        for (0..active_n - 1) |i| {
            self.active_tile_phys_ring[i] = self.active_tile_phys_ring[i + 1];
        }
        self.active_tile_phys_ring[active_n - 1] = @intCast(phys_oldest);
    }
    self.num_retired_chunks += 1;
    self.kv_retire_events += 1;
    syncActiveKvTileTables(self);
}

pub fn retireBeforeWritePos(self: *Qwen3Model, pos: u32) StepError!void {
    if (self.retired_kv_pool == null) return;
    const chunk_idx: u32 = pos / self.chunk_tokens;
    while (chunk_idx >= self.num_retired_chunks + self.kv_retire_after_chunks and
        self.num_retired_chunks < self.max_retired_per_layer and
        self.seq_len >= (self.num_retired_chunks + 1) * self.chunk_tokens)
    {
        try retireOldestActiveChunk(self);
    }
}

pub fn retireBeforeCommitRange(self: *Qwen3Model, base_pos: u32, count: u32) StepError!void {
    if (self.retired_kv_pool == null or count == 0) return;
    const last_chunk: u32 = (base_pos + count - 1) / self.chunk_tokens;
    while (last_chunk >= self.num_retired_chunks + self.active_kv_chunks and
        self.num_retired_chunks < self.max_retired_per_layer and
        base_pos >= (self.num_retired_chunks + 1) * self.chunk_tokens)
    {
        try retireOldestActiveChunk(self);
    }
}

pub fn retireExcessCompletedChunks(self: *Qwen3Model) StepError!void {
    if (self.retired_kv_pool == null or self.seq_len == 0) return;
    const total_live_chunks: u32 = (self.seq_len + self.chunk_tokens - 1) / self.chunk_tokens;
    while (total_live_chunks > self.num_retired_chunks + self.kv_retire_after_chunks and
        self.num_retired_chunks < self.max_retired_per_layer and
        self.seq_len >= (self.num_retired_chunks + 1) * self.chunk_tokens)
    {
        try retireOldestActiveChunk(self);
    }
}

fn findRequired(parsed: *const amf.Parsed, name: []const u8) LoadError!*const amf.TensorEntry {
    const e = parsed.find(name) orelse return error.MissingTensor;
    if (amf.isMetaEntry(e)) return error.MissingTensor;
    return e;
}

pub fn findLinear(parsed: *const amf.Parsed, base: []const u8) LoadError!*const amf.TensorEntry {
    if (parsed.find(base)) |e| {
        if (!amf.isMetaEntry(e)) return e;
    }
    var alt_buf: [64]u8 = undefined;
    const with_weight = std.fmt.bufPrint(&alt_buf, "{s}.weight", .{base}) catch return error.MissingTensor;
    const e = parsed.find(with_weight) orelse return error.MissingTensor;
    if (amf.isMetaEntry(e)) return error.MissingTensor;
    return e;
}

fn validateNorm1D(entry: *const amf.TensorEntry, dim: u32) LoadError!quant.FloatDType {
    const dt = try entry.dataType();
    if (entry.rank != 1 or entry.shape[0] != dim) return error.UnexpectedTensorShape;
    if ((try entry.tensorLayout()) != .row_major) return error.InvalidTensorLayout;
    return switch (dt) {
        .f16 => .f16,
        .bf16 => .bf16,
        else => error.UnexpectedTensorDType,
    };
}

fn validateLinear2D(entry: *const amf.TensorEntry, n: u32, k: u32) LoadError!quant.WeightDType {
    const dt = try entry.dataType();
    if (entry.rank != 2 or entry.shape[0] != n or entry.shape[1] != k) return error.UnexpectedTensorShape;
    const layout = try entry.tensorLayout();
    _ = try entry.quantParamKind();
    if (layout == .sme2_panel64) {
        if ((k % sme.GROUP_SIZE) != 0) return error.UnalignedK;
        _ = try sme2_lora.amfDTypeToPanelDType(dt);
        return dequant.legacyWeightDTypeForAmf(dt);
    }
    try dequant.validateLinearAmfShape(dt, n, k, entry.group_size);
    return dequant.legacyWeightDTypeForAmf(dt);
}

fn validateRouter2D(entry: *const amf.TensorEntry, num_experts: u32, hidden_size: u32) LoadError!amf.DType {
    const dt = try entry.dataType();
    if (entry.rank != 2 or entry.shape[0] != num_experts or entry.shape[1] != hidden_size) {
        return error.UnexpectedTensorShape;
    }
    const layout = try entry.tensorLayout();
    _ = try entry.quantParamKind();
    if (layout == .sme2_panel64) {
        if ((hidden_size % sme.GROUP_SIZE) != 0) return error.UnalignedK;
        _ = try sme2_lora.amfDTypeToPanelDType(dt);
        return dt;
    }
    if (dt == .f32) return dt;
    try dequant.validateLinearAmfShape(dt, num_experts, hidden_size, entry.group_size);
    return dt;
}

const LoadedBlob = struct {
    entry: *const amf.TensorEntry,
    slice: []align(page.APPLE_PAGE_SIZE) u8,
    offset: u64,
    buffer: metal.Buffer,

    fn asBinding(self: LoadedBlob) metal.BufferBinding {
        return .{ .buffer = self.buffer, .offset = self.offset };
    }

    fn asNormBinding(self: LoadedBlob, dtype: quant.FloatDType) NormBinding {
        return .{
            .binding = self.asBinding(),
            .dtype = dtype,
            .host_bytes = self.slice[0..@intCast(self.entry.data_bytes)],
        };
    }

    fn asLinearBinding(self: LoadedBlob, dtype: quant.WeightDType) LoadError!LinearBinding {
        const layout = try self.entry.tensorLayout();
        const param_kind = try self.entry.quantParamKind();
        const amf_dt = try self.entry.dataType();
        const has_params = (layout != .sme2_panel64 and self.entry.params_bytes > 0);
        const sb: ?metal.BufferBinding = if (has_params)
            .{ .buffer = self.buffer, .offset = self.offset + self.entry.params_offset }
        else
            null;
        const sb_host: ?[]const u8 = if (has_params)
            self.slice[@intCast(self.entry.params_offset)..][0..@intCast(self.entry.params_bytes)]
        else
            null;
        return .{
            .weight = .{ .buffer = self.buffer, .offset = self.offset },
            .scale_bias = sb,
            .n = self.entry.shape[0],
            .k = self.entry.shape[1],
            .dtype = dtype,
            .amf_dtype = amf_dt,
            .group_size = self.entry.group_size,
            .tensor_scale_per_row = dequant.isTensorScalePerRow(amf_dt, self.entry.shape[0], self.entry.params_bytes),
            .alg_bytes = self.entry.data_bytes + self.entry.params_bytes,
            .layout = layout,
            .param_kind = param_kind,
            .sme_packed = if (layout == .sme2_panel64) self.slice[0..@intCast(self.entry.data_bytes)] else null,
            .weight_host = self.slice[0..@intCast(self.entry.data_bytes)],
            .scale_bias_host = sb_host,
        };
    }
};

fn loadBlobIntoShard(
    source: AmfSource,
    entry: *const amf.TensorEntry,
    shard: *WeightShard,
    verify_crc: bool,
) LoadError!LoadedBlob {
    const slice = try source.loadBlob(entry, &shard.arena, verify_crc);
    return .{
        .entry = entry,
        .slice = slice,
        .offset = shard.arena.offsetOf(slice.ptr),
        .buffer = shard.buffer,
    };
}

/// Parses a W8 `schema_version = 1` expert heat profile JSON (`aminfer-tools expert-heat`)
/// into per-layer cold-expert bitsets (`cold_masks[l]`). When `override_cold_per_layer > 0`
/// and `ranked_hot_to_cold` is present, selects the coldest `override_cold_per_layer` experts
/// per layer; otherwise uses the profile's precomputed `cold_experts` array.
pub fn parseHeatProfileColdMask(
    allocator: std.mem.Allocator,
    json_bytes: []const u8,
    num_layers: usize,
    num_experts: u32,
    override_cold_per_layer: u32,
    cold_masks: []tree_mod.ExpertBitset,
) LoadError!void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHeatProfile,
    };
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidHeatProfile,
    };
    const ver = jsonOptU32(root, "schema_version") orelse return error.InvalidHeatProfile;
    if (ver != 1) return error.InvalidHeatProfile;

    const layers_val = root.get("layers") orelse return error.InvalidHeatProfile;
    const layers_arr = switch (layers_val) {
        .array => |a| a,
        else => return error.InvalidHeatProfile,
    };

    for (layers_arr.items) |item| {
        const lobj = switch (item) {
            .object => |o| o,
            else => return error.InvalidHeatProfile,
        };
        const l_u32 = jsonOptU32(lobj, "layer") orelse return error.InvalidHeatProfile;
        if (l_u32 >= num_layers) continue;
        const l_idx: usize = @intCast(l_u32);

        if (override_cold_per_layer > 0) {
            if (lobj.get("ranked_hot_to_cold")) |rv| {
                const rarr = switch (rv) {
                    .array => |a| a,
                    else => return error.InvalidHeatProfile,
                };
                const cold_n: usize = @min(@as(usize, override_cold_per_layer), rarr.items.len);
                const start = rarr.items.len - cold_n;
                for (rarr.items[start..]) |ev| {
                    const eid: u32 = switch (ev) {
                        .integer => |i| if (i >= 0 and i < num_experts) @intCast(i) else return error.InvalidHeatProfile,
                        else => return error.InvalidHeatProfile,
                    };
                    cold_masks[l_idx].set(eid);
                }
                continue;
            }
        }
        if (lobj.get("cold_experts")) |cv| {
            const carr = switch (cv) {
                .array => |a| a,
                else => return error.InvalidHeatProfile,
            };
            for (carr.items) |ev| {
                const eid: u32 = switch (ev) {
                    .integer => |i| if (i >= 0 and i < num_experts) @intCast(i) else return error.InvalidHeatProfile,
                    else => return error.InvalidHeatProfile,
                };
                cold_masks[l_idx].set(eid);
            }
        }
    }
}

fn loadInternal(
    allocator: std.mem.Allocator,
    source: AmfSource,
    config: ModelConfig,
    options: LoadOptions,
) LoadError!Qwen3Model {
    var model = try loadCore(allocator, source, config, options);
    errdefer model.deinit(allocator);

    if (model.cold_rt) |crt| {
        if (options.enable_ane_predictor and config.num_hidden_layers >= 2) {
            const pred_max_tok: u32 = if (options.ane_predictor_path != null)
                32
            else if (model.max_tree_nodes > 1)
                @min(model.max_tree_nodes, 32)
            else
                1;
            const lookahead: u32 = @min(@as(u32, 3), config.num_hidden_layers - 1);
            crt.ane_predictor = try model.buildAnePredictor(
                allocator,
                lookahead,
                pred_max_tok,
                true,
                true,
                options.ane_predictor_path,
            );
        }
    }

    if (options.enable_hybrid_prefill or options.prefill_mode == .hybrid) {
        try model.initHybridPrefill(allocator, .{
            .strategy = options.hybrid_strategy,
            .max_bucket = options.hybrid_max_bucket,
        });
    }

    try sme2_lora.initSmeRuntime(&model, allocator);

    return model;
}

fn loadCore(
    allocator: std.mem.Allocator,
    source: AmfSource,
    config: ModelConfig,
    options: LoadOptions,
) LoadError!Qwen3Model {
    try config.validate();
    if (options.max_seq_len == 0 or options.chunk_tokens == 0) return error.InvalidConfig;
    if (options.max_tree_nodes == 0 or options.max_tree_nodes > attention.MAX_TREE_NODES) {
        return error.InvalidConfig;
    }
    const max_tree_nodes: u32 = options.max_tree_nodes;
    const aux_layer_ids: [3]u32 = options.aux_layer_ids orelse defaultEagle3AuxLayerIds(config.num_hidden_layers);
    if (options.enable_feature_taps) {
        for (aux_layer_ids) |tap_l| {
            if (tap_l >= config.num_hidden_layers) return error.InvalidConfig;
        }
    }

    const max_seq_len = @min(options.max_seq_len, config.max_position_embeddings);
    const num_chunks: u32 = (max_seq_len + options.chunk_tokens - 1) / options.chunk_tokens;

    // Worst-case dispatches in one stepDecode / verifyTree command buffer:
    // 1 embed + 15 per uniform layer (+ up to 2*(NUM_SCHEME_BUCKETS-1) for hetero MoE) + 3 aux taps + 3 global.
    const per_layer_max_dispatches: u64 = if (config.arch == .qwen3_moe)
        16 + 2 * (moe.NUM_SCHEME_BUCKETS - 1)
    else
        16;
    const max_dispatches: u64 = 1 + @as(u64, config.num_hidden_layers) * per_layer_max_dispatches + 6;
    if (max_dispatches > metal.UNIFORM_SLOTS_PER_FRAME) {
        return error.TooManyDispatchesForFrame;
    }

    const parsed = source.parsed();
    const num_layers: usize = config.num_hidden_layers;
    const h = config.hidden_size;
    const q_dim = config.qDim();
    const kv_dim = config.kvDim();

    // --- 0. Resolve MoE cold-expert placement (W8 heat profile / CLI count / AMF tags) ---
    var cold_masks = try allocator.alloc(tree_mod.ExpertBitset, num_layers);
    var cold_masks_owned = true;
    defer if (cold_masks_owned) allocator.free(cold_masks);
    for (cold_masks) |*m| m.* = tree_mod.ExpertBitset.empty();

    var layer_has_cold = try allocator.alloc(bool, num_layers);
    var layer_has_cold_owned = true;
    defer if (layer_has_cold_owned) allocator.free(layer_has_cold);
    @memset(layer_has_cold, false);

    if (config.arch == .qwen3_moe) {
        if (options.heat_profile_json) |hp_json| {
            try parseHeatProfileColdMask(
                allocator,
                hp_json,
                num_layers,
                config.num_experts,
                options.cold_experts_per_layer,
                cold_masks,
            );
        } else if (options.cold_experts_per_layer > 0) {
            const cold_n: u32 = @min(options.cold_experts_per_layer, config.num_experts);
            const first_cold: u32 = config.num_experts - cold_n;
            for (0..num_layers) |l| {
                for (first_cold..config.num_experts) |e_idx| {
                    cold_masks[l].set(@intCast(e_idx));
                }
            }
        }
    }

    // --- 1. Resolve & validate all required directory entries up front ---
    const embed_entry = try findLinear(parsed, "embed_tokens");
    const embed_wdt = try validateLinear2D(embed_entry, config.vocab_size, h);
    if ((try embed_entry.tensorLayout()) != .row_major) return error.InvalidTensorLayout;

    const final_norm_entry = try findRequired(parsed, "norm.weight");
    const final_norm_dt = try validateNorm1D(final_norm_entry, h);

    const lm_head_entry = if (config.tie_word_embeddings)
        embed_entry
    else
        try findLinear(parsed, "lm_head");
    const lm_head_wdt = try validateLinear2D(lm_head_entry, config.vocab_size, h);

    const group_count = 1 + num_layers;
    const group_bytes = try allocator.alloc(u64, group_count);
    defer allocator.free(group_bytes);
    @memset(group_bytes, 0);

    group_bytes[0] = embed_entry.blob_bytes + final_norm_entry.blob_bytes +
        if (config.tie_word_embeddings) @as(u64, 0) else lm_head_entry.blob_bytes;

    var total_cold_experts: u32 = 0;
    var max_cold_gate_bytes: usize = 0;
    var max_cold_up_bytes: usize = 0;
    var max_cold_down_bytes: usize = 0;

    var name_buf: [64]u8 = undefined;
    for (0..num_layers) |l| {
        var bytes_l: u64 = 0;

        const in_ln = try findRequired(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable);
        _ = try validateNorm1D(in_ln, h);
        bytes_l += in_ln.blob_bytes;

        const q_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj", .{l}) catch unreachable);
        _ = try validateLinear2D(q_e, q_dim, h);
        bytes_l += q_e.blob_bytes;

        const k_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj", .{l}) catch unreachable);
        _ = try validateLinear2D(k_e, kv_dim, h);
        bytes_l += k_e.blob_bytes;

        const v_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj", .{l}) catch unreachable);
        _ = try validateLinear2D(v_e, kv_dim, h);
        bytes_l += v_e.blob_bytes;

        const o_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable);
        _ = try validateLinear2D(o_e, h, q_dim);
        bytes_l += o_e.blob_bytes;

        const qn_opt = parsed.find(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable);
        const kn_opt = parsed.find(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable);
        if ((qn_opt != null) != (kn_opt != null)) return error.MissingTensor;
        if (qn_opt) |qn| {
            const qn_dt = try validateNorm1D(qn, config.head_dim);
            const kn_dt = try validateNorm1D(kn_opt.?, config.head_dim);
            if (qn_dt != kn_dt) return error.UnexpectedTensorDType;
            bytes_l += qn.blob_bytes + kn_opt.?.blob_bytes;
        }

        const post_ln = try findRequired(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable);
        _ = try validateNorm1D(post_ln, h);
        bytes_l += post_ln.blob_bytes;

        switch (config.arch) {
            .qwen3_moe => {
                const router_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate", .{l}) catch unreachable);
                _ = try validateRouter2D(router_e, config.num_experts, h);
                bytes_l += router_e.blob_bytes;

                var layer_exp_layout: ?amf.TensorLayout = null;
                for (0..config.num_experts) |e_idx| {
                    const gp = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e_idx }) catch unreachable);
                    const gp_dt = try validateLinear2D(gp, config.moe_intermediate_size, h);
                    const gp_layout = try gp.tensorLayout();
                    const gp_pk = try gp.quantParamKind();
                    if (gp_dt == .f16 or gp_dt == .bf16) {
                        if ((h % 4) != 0 or (config.moe_intermediate_size % 4) != 0) return error.UnalignedK;
                    }
                    if (layer_exp_layout) |exp_lay| {
                        if (gp_layout != exp_lay) return error.InvalidTensorLayout;
                    } else {
                        layer_exp_layout = gp_layout;
                    }

                    // gate_proj and up_proj within expert (l, e) must share one format & layout;
                    // down_proj may use a distinct row_major G23 format (e.g. dynamic GGUFs where
                    // `moe_intermediate_size % 256 != 0` switches down_proj to Q2_0/NVFP4/MXFP4).
                    const gp_amf_dt = try gp.dataType();
                    const up = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e_idx }) catch unreachable);
                    _ = try validateLinear2D(up, config.moe_intermediate_size, h);
                    if ((try up.dataType()) != gp_amf_dt or up.group_size != gp.group_size) return error.UnexpectedTensorDType;
                    if ((try up.tensorLayout()) != gp_layout) return error.InvalidTensorLayout;
                    if ((try up.quantParamKind()) != gp_pk) return error.InvalidQuantParamKind;

                    const dp = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e_idx }) catch unreachable);
                    _ = try validateLinear2D(dp, h, config.moe_intermediate_size);
                    if ((try dp.tensorLayout()) != gp_layout) return error.InvalidTensorLayout;
                    if ((try dp.quantParamKind()) != gp_pk) return error.InvalidQuantParamKind;
                    if (gp_layout == .sme2_panel64 and (try dp.dataType()) != gp_amf_dt) return error.UnexpectedTensorDType;

                    if (layer_exp_layout.? == .sme2_panel64) {
                        // Single-owner SME2 experts live in wired shard RAM; cold-tagged ones
                        // stream via `ldnt1b` (`CacheHint.non_temporal`) in `runMoeExpertsSme2`.
                        bytes_l += gp.blob_bytes + up.blob_bytes + dp.blob_bytes;
                    } else {
                        // Also honor experts explicitly tagged `TensorKind.cold_expert` in `.amf`.
                        if ((try gp.tensorKind()) == .cold_expert or
                            (try up.tensorKind()) == .cold_expert or
                            (try dp.tensorKind()) == .cold_expert)
                        {
                            cold_masks[l].set(@intCast(e_idx));
                        }

                        if (cold_masks[l].contains(@intCast(e_idx))) {
                            layer_has_cold[l] = true;
                            total_cold_experts += 1;
                            max_cold_gate_bytes = @max(max_cold_gate_bytes, @as(usize, @intCast(gp.blob_bytes)));
                            max_cold_up_bytes = @max(max_cold_up_bytes, @as(usize, @intCast(up.blob_bytes)));
                            max_cold_down_bytes = @max(max_cold_down_bytes, @as(usize, @intCast(dp.blob_bytes)));
                        } else {
                            bytes_l += gp.blob_bytes + up.blob_bytes + dp.blob_bytes;
                        }
                    }
                }
            },
            .qwen3_dense => {
                const gp = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj", .{l}) catch unreachable);
                _ = try validateLinear2D(gp, config.intermediate_size, h);
                bytes_l += gp.blob_bytes;

                const up = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj", .{l}) catch unreachable);
                _ = try validateLinear2D(up, config.intermediate_size, h);
                bytes_l += up.blob_bytes;

                const dp = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj", .{l}) catch unreachable);
                _ = try validateLinear2D(dp, h, config.intermediate_size);
                bytes_l += dp.blob_bytes;
            },
        }
        group_bytes[1 + l] = bytes_l;
    }

    const has_cold = total_cold_experts > 0;
    var cold_pool_spec: cache_mod.PoolSpec = .{
        .num_slots = 0,
        .gate_blob_bytes = 0,
        .up_blob_bytes = 0,
        .down_blob_bytes = 0,
    };
    var cold_pool_bytes: u64 = 0;
    var cold_min_slots: u32 = 0;
    var cold_req_slots: u32 = 0;
    var cold_min_pool_bytes: u64 = 0;
    var cold_slot_stride_bytes: usize = 0;
    if (has_cold) {
        if (source.filePath() == null) return error.ColdExpertsRequireFile;
        cold_min_slots = @max(config.num_experts_per_tok, @min(config.num_experts, max_tree_nodes * config.num_experts_per_tok));
        cold_req_slots = @max(options.cold_slot_count, cold_min_slots);
        cold_pool_spec = .{
            .num_slots = cold_req_slots,
            .gate_blob_bytes = max_cold_gate_bytes,
            .up_blob_bytes = max_cold_up_bytes,
            .down_blob_bytes = max_cold_down_bytes,
        };
        try cold_pool_spec.validate();
        cold_pool_bytes = try cold_pool_spec.totalBytes();
        const min_spec: cache_mod.PoolSpec = .{
            .num_slots = cold_min_slots,
            .gate_blob_bytes = max_cold_gate_bytes,
            .up_blob_bytes = max_cold_up_bytes,
            .down_blob_bytes = max_cold_down_bytes,
        };
        cold_min_pool_bytes = try min_spec.totalBytes();
        cold_slot_stride_bytes = try cold_pool_spec.slotBytes();
    }

    // --- 2. Query Metal device, compute scratch & live-RAM admission plan ---
    const facts = try sysinfo.Facts.read();
    const device = try metal.Device.open();
    errdefer device.close();
    const dev_info = try device.info();
    if (!dev_info.supportsNaxTensorOps() and options.prefill_backend_mode == .nax and options.strict_nax) {
        return error.NaxRequiresApple10Gpu;
    }
    const resolved_chip_profile = chip_profile_mod.ChipProfile.resolve(
        facts,
        dev_info.name(),
        dev_info.appleGpuFamily(),
        options.bus_bandwidth_gbs_override,
    );
    const wired_budget = options.budget_override orelse budget_mod.Budget.fromHost(facts, dev_info, .{});

    const raw_shard_cap: u64 = if (options.max_shard_bytes) |cap|
        @min(@as(u64, cap), dev_info.maxBufferLength())
    else
        dev_info.maxBufferLength();
    const shard_cap: u64 = (raw_shard_cap / page.APPLE_PAGE_SIZE) * page.APPLE_PAGE_SIZE;
    if (shard_cap == 0) return error.TensorExceedsShardLimit;

    // Compute scratch arena footprint: wide-prefill rolling activation scratch (Region A)
    // aliased with `verifyTree`/decode activation scratch (Region B) via `allocAliasedPair`
    // (`P0-B2`, ADR-0020) so `lm_head` weights are NEVER unloaded!
    const m_cap: usize = max_tree_nodes;
    const tree_enabled = max_tree_nodes > 1;
    const supports_wide_flash_attn = (config.head_dim == 64 or config.head_dim == 128);
    const req_wide_cap: u32 = @min(attention.MAX_WIDE_PREFILL_TOKENS, @max(@as(u32, 1), options.wide_prefill_chunk_tokens));
    const wide_prefill_max_tokens: u32 = if (options.gpu_prefill_mode == .wide and supports_wide_flash_attn)
        @min(req_wide_cap, options.max_seq_len)
    else
        0;
    const wide_enabled = (wide_prefill_max_tokens > 0);
    const w_cap: usize = wide_prefill_max_tokens;

    const retire_after: u32 = if (options.continuous_batch_only) 0 else options.kv_retire_q8_after_chunks;
    const use_retired_q8 = (retire_after > 0 and num_chunks > retire_after);
    if (use_retired_q8 and (config.head_dim % attention.KV_Q8_GROUP_SIZE) != 0) {
        return error.InvalidConfig;
    }
    const active_kv_chunks: u32 = if (options.continuous_batch_only)
        1
    else if (use_retired_q8)
        @min(num_chunks, if (tree_enabled or wide_enabled) @max(retire_after, 2) else retire_after)
    else
        num_chunks;
    const max_retired_per_layer: u32 = if (use_retired_q8) num_chunks - retire_after else 0;
    const retired_pool_spec: attention.RetiredKvQ8PoolSpec = .{
        .num_kv_heads = config.num_key_value_heads,
        .head_dim = config.head_dim,
        .chunk_tokens = options.chunk_tokens,
        .max_chunks = if (use_retired_q8) @as(u32, @intCast(num_layers)) * max_retired_per_layer else 1,
    };
    const retired_pool_bytes: usize = if (use_retired_q8)
        try attention.RetiredKvQ8Pool.requiredArenaBytes(retired_pool_spec)
    else
        0;
    const retired_ids_per_layer: usize = if (use_retired_q8)
        amf.align64(@as(usize, max_retired_per_layer) * @sizeOf(u32))
    else
        0;
    const gqa_layout = attention.gqaScratchLayout(config.num_attention_heads, config.head_dim, attention.MAX_SPLITS);
    const gqa_tree_bytes: usize = if (tree_enabled)
        amf.align64(attention.gqaTreeScratchLayout(max_tree_nodes, config.num_attention_heads, config.head_dim, attention.MAX_SPLITS).total_bytes)
    else
        0;
    const kv_tbl_per_layer = amf.align64(@as(usize, active_kv_chunks) * @sizeOf(attention.KvTilePair));
    const expert_tbl_per_layer: usize = if (config.arch == .qwen3_moe)
        amf.align64(@as(usize, config.num_experts) * @sizeOf(moe.ExpertWeights))
    else
        0;
    const expert_schemes_per_layer: usize = if (config.arch == .qwen3_moe)
        amf.align64(@as(usize, config.num_experts))
    else
        0;
    const moe_ws_bytes: usize = if (config.arch == .qwen3_moe)
        try moe.MoeWorkspace.requiredBytes(.{
            .max_tokens = max_tree_nodes,
            .num_experts = config.num_experts,
            .top_k = config.num_experts_per_tok,
            .hidden_size = h,
            .intermediate_size = config.moe_intermediate_size,
        })
    else
        0;
    const wp_moe_ws_bytes: usize = if (wide_enabled and config.arch == .qwen3_moe)
        try moe.MoeWorkspace.requiredBytes(.{
            .max_tokens = wide_prefill_max_tokens,
            .num_experts = config.num_experts,
            .top_k = config.num_experts_per_tok,
            .hidden_size = h,
            .intermediate_size = config.moe_intermediate_size,
        })
    else
        0;
    const layer_sched_hdr_bytes: usize = if (config.arch == .qwen3_moe and tree_enabled)
        num_layers * 64
    else
        0;
    comptime {
        std.debug.assert(moe.MAX_TOP_K * @sizeOf(u32) == 64);
    }
    const router_trace_bytes: usize = if (config.arch == .qwen3_moe and options.enable_router_trace)
        num_layers * 64
    else
        0;
    const pred_sampled_layers: usize = if (config.arch == .qwen3_moe and tree_enabled)
        @min(num_layers, MAX_EXPERT_PRED_LAYERS)
    else
        0;
    const pred_topk_layer_stride: usize = if (pred_sampled_layers > 0)
        amf.align64(m_cap * @as(usize, config.num_experts_per_tok) * @sizeOf(u32))
    else
        0;
    const pred_topk_total_bytes: usize = pred_sampled_layers * pred_topk_layer_stride;
    const dense_ffn_scratch: usize = if (config.arch == .qwen3_dense)
        3 * amf.align64(m_cap * @as(usize, config.intermediate_size) * @sizeOf(f16))
    else
        0;
    const wp_dense_ffn_scratch: usize = if (wide_enabled and config.arch == .qwen3_dense)
        3 * amf.align64(w_cap * @as(usize, config.intermediate_size) * @sizeOf(f16))
    else
        0;
    const tree_kv_layer_stride: usize = if (tree_enabled)
        amf.align64(m_cap * @as(usize, kv_dim) * @sizeOf(f16))
    else
        0;
    const topk_scratch_bytes: usize = if (tree_enabled)
        amf.align64(m_cap * moe.MAX_TOP_K * @sizeOf(moe.TopKCandidate))
    else
        0;
    const tree_only_scratch_bytes: usize = if (tree_enabled)
        amf.align64(m_cap * @sizeOf(u32)) * 3 + // token_ids, positions, accepted_nodes
            amf.align64(m_cap * @sizeOf(u64)) + // ancestor_masks
            2 * num_layers * tree_kv_layer_stride // per-layer tree K & V
    else
        0;
    const aux_concat_bytes: usize = if (options.enable_feature_taps)
        amf.align64(m_cap * 3 * @as(usize, h) * @sizeOf(f16))
    else
        0;
    const feat_cap: usize = if (wide_enabled) @max(m_cap, w_cap) else m_cap;
    const accepted_feat_bytes: usize = if (options.enable_feature_taps)
        amf.align64(feat_cap * 3 * @as(usize, h) * @sizeOf(f16)) + // accepted_aux
            amf.align64(feat_cap * @as(usize, h) * @sizeOf(f16)) // accepted_top
    else
        0;
    const logits_cap: usize = if (options.compute_all_logits and wide_enabled) @max(m_cap, w_cap) else m_cap;

    const tree_scratch_raw: usize =
        2 * amf.align64(m_cap * @as(usize, h) * @sizeOf(f16)) + // x, x_norm
        2 * amf.align64(m_cap * @as(usize, q_dim) * @sizeOf(f16)) + // q, attn_out
        2 * amf.align64(m_cap * @as(usize, kv_dim) * @sizeOf(f16)) + // k, v
        amf.align64(m_cap * @as(usize, h) * @sizeOf(f16)) + // proj_out
        gqa_tree_bytes +
        tree_only_scratch_bytes +
        aux_concat_bytes +
        moe_ws_bytes +
        pred_topk_total_bytes +
        dense_ffn_scratch +
        16 * 64;
    const wide_scratch_raw: usize = if (wide_enabled)
        amf.align64(w_cap * @sizeOf(u32)) + // wp_token_ids
            2 * amf.align64(w_cap * @as(usize, h) * @sizeOf(f16)) + // wp_x, wp_x_norm
            2 * amf.align64(w_cap * @as(usize, q_dim) * @sizeOf(f16)) + // wp_q, wp_attn_out
            2 * amf.align64(w_cap * @as(usize, kv_dim) * @sizeOf(f16)) + // wp_k, wp_v
            amf.align64(w_cap * @as(usize, h) * @sizeOf(f16)) + // wp_proj_out
            wp_moe_ws_bytes +
            wp_dense_ffn_scratch +
            16 * 64
    else
        0;
    const use_aliased_scratch = wide_enabled and options.alias_prefill_tree_scratch;
    const aliased_block_bytes: usize = if (use_aliased_scratch)
        @max(try page.alignUp(wide_scratch_raw), try page.alignUp(tree_scratch_raw))
    else if (wide_enabled)
        (try page.alignUp(wide_scratch_raw)) + (try page.alignUp(tree_scratch_raw))
    else
        try page.alignUp(tree_scratch_raw);

    const non_aliased_raw: usize =
        amf.align64(logits_cap * @as(usize, config.vocab_size) * @sizeOf(f16)) + // logits
        amf.align64(logits_cap * @sizeOf(u32)) + // out_token_ids
        amf.align64(gqa_layout.total_bytes) +
        topk_scratch_bytes +
        accepted_feat_bytes +
        num_layers * kv_tbl_per_layer +
        num_layers * retired_ids_per_layer +
        retired_pool_bytes +
        num_layers * expert_tbl_per_layer +
        num_layers * expert_schemes_per_layer +
        layer_sched_hdr_bytes +
        router_trace_bytes +
        8 * page.APPLE_PAGE_SIZE;
    const scratch_arena_bytes = try page.alignUp(aliased_block_bytes + non_aliased_raw);

    // Compute total KV tile bytes (exact 16 KiB multiple per tile).
    const kv_tile_rows: u32 = config.num_key_value_heads * options.chunk_tokens;
    const kv_tile_alloc_bytes: u64 = try page.alignUp(@as(usize, kv_tile_rows) * config.head_dim * @sizeOf(f16));
    const total_kv_tiles: usize = num_layers * @as(usize, active_kv_chunks) * 2;
    const total_kv_bytes: u64 = @as(u64, total_kv_tiles) * kv_tile_alloc_bytes;
    const retired_kv_wired_bytes: u64 = if (use_retired_q8)
        @as(u64, try attention.RetiredKvQ8Pool.dataRequiredBytes(retired_pool_spec))
    else
        0;

    var all_groups_sum: u64 = 0;
    for (group_bytes) |gb| all_groups_sum += gb;

    // P1-B (`R9`, ADR-0020): Evaluate required wired bytes against static ADR-0012
    // budget and live non-anonymous Mach RAM, softly auto-scaling optional extra
    // cold-expert slots above single-pass minimum when live headroom is tighter.
    const required_wired_bytes: u64 = all_groups_sum + cold_min_pool_bytes + scratch_arena_bytes + total_kv_bytes;
    const optional_cold_bytes: u64 = cold_pool_bytes -| cold_min_pool_bytes;
    const live_reclaimable_bytes: u64 = options.live_reclaimable_override orelse
        (try vmstat.Snapshot.capture()).liveZeroSwapReclaimableBytes();
    const live_admission = try wired_budget.planWithLiveRam(
        required_wired_bytes,
        optional_cold_bytes,
        live_reclaimable_bytes,
        .{
            .live_safety_margin_bytes = options.live_safety_margin_bytes,
            .strict_live_ram = options.strict_live_ram,
        },
    );
    if (has_cold and cold_req_slots > cold_min_slots and live_admission.cache_scaled_down) {
        const extra_req: usize = cold_req_slots - cold_min_slots;
        const granted_extra: usize = budget_mod.scaleOptionalCount(
            extra_req,
            cold_slot_stride_bytes,
            live_admission.granted_optional_cache_bytes,
            0,
        );
        cold_pool_spec.num_slots = cold_min_slots + @as(u32, @intCast(granted_extra));
        try cold_pool_spec.validate();
        cold_pool_bytes = try cold_pool_spec.totalBytes();
    }

    // Bin-pack atomic groups (global + per-layer) into `MTLBuffer`-sized shards.
    // When cold experts are active and all hot weights + `ExpertSlotPool` fit in
    // ONE shard, place them together in shard 0 so hot experts and pinned cold
    // slots share one `MTLBuffer` and execute in a single zero-copy GPU dispatch!
    const group_shard = try allocator.alloc(usize, group_count);
    defer allocator.free(group_shard);
    var shard_sizes: std.ArrayList(u64) = .empty;
    defer shard_sizes.deinit(allocator);

    const pool_in_shard0 = has_cold and (all_groups_sum + cold_pool_bytes <= shard_cap);

    if (pool_in_shard0) {
        try shard_sizes.append(allocator, all_groups_sum + cold_pool_bytes);
        @memset(group_shard, 0);
    } else {
        for (group_bytes, 0..) |gb, g_idx| {
            if (gb > shard_cap) return error.TensorExceedsShardLimit;
            if (shard_sizes.items.len == 0 or shard_sizes.items[shard_sizes.items.len - 1] + gb > shard_cap) {
                try shard_sizes.append(allocator, gb);
            } else {
                shard_sizes.items[shard_sizes.items.len - 1] += gb;
            }
            group_shard[g_idx] = shard_sizes.items.len - 1;
        }
    }

    var total_weight_bytes: u64 = 0;
    for (shard_sizes.items) |sb| total_weight_bytes += sb;
    const owned_pool_bytes: u64 = if (has_cold and !pool_in_shard0) cold_pool_bytes else 0;
    const total_wired_bytes: u64 = total_weight_bytes + owned_pool_bytes + scratch_arena_bytes + total_kv_bytes;

    // Enforce ADR-0012 wired memory budget BEFORE allocating a single page.
    try wired_budget.checkPlan(total_wired_bytes);

    // --- 3. Allocate wired weight shards and wrap zero-copy MTLBuffers ---
    const shards = try allocator.alloc(WeightShard, shard_sizes.items.len);
    var shards_inited: usize = 0;
    errdefer {
        for (0..shards_inited) |i| {
            shards[i].buffer.close();
            shards[i].arena.deinit();
        }
        allocator.free(shards);
    }
    for (shard_sizes.items, 0..) |sb, i| {
        var arena = try arena_mod.WiredArena.init(@intCast(sb), wired_budget);
        errdefer arena.deinit();
        const buf = try metal.Buffer.wrap(device, arena.bytes());
        shards[i] = .{ .arena = arena, .buffer = buf };
        shards_inited += 1;
    }

    // --- 4. Allocate scratch arena and zero-copy MTLBuffer ---
    var scratch_arena = try arena_mod.WiredArena.init(scratch_arena_bytes, wired_budget);
    errdefer scratch_arena.deinit();
    const scratch_buf = try metal.Buffer.wrap(device, scratch_arena.bytes());
    errdefer scratch_buf.close();

    // --- 5. Allocate IOSurface RGBA16Float KV tiles per layer & active chunk ---
    const kv_tiles = try allocator.alloc(metal.KvTile, total_kv_tiles);
    var tiles_inited: usize = 0;
    errdefer {
        for (0..tiles_inited) |i| kv_tiles[i].close();
        allocator.free(kv_tiles);
    }
    for (0..total_kv_tiles) |i| {
        kv_tiles[i] = try metal.KvTile.init(device, config.head_dim, kv_tile_rows, .{});
        tiles_inited += 1;
    }
    const active_tile_phys_ring = try allocator.alloc(u32, active_kv_chunks);
    errdefer allocator.free(active_tile_phys_ring);
    for (0..active_kv_chunks) |i| active_tile_phys_ring[i] = @intCast(i);

    // --- 6. Compile pipelines and create Metal 4 compute context + residency ---
    const library = try metal.Library.openEmbedded(device);
    errdefer library.close();
    var dequant_pipes = try dequant.DequantPipelines.initWithOptions(device, library, .{
        .backend_mode = options.prefill_backend_mode,
        .strict_nax = options.strict_nax,
    });
    errdefer dequant_pipes.close();
    const attn_pipes = try attention.AttentionPipelines.init(device, library);
    errdefer attn_pipes.close();
    const moe_pipes = try moe.MoePipelines.init(device, library);
    errdefer moe_pipes.close();

    // M8.1 (`G23`/`G24`): collect unique non-legacy quantized specs present in `.amf`
    // and compile `QuantFormatPipelines` + preallocated 16 KiB-aligned staging buffers
    // strictly at startup (`0` extra cost when unused and `act_quant_policy == .none`).
    var qf_specs_buf: [quant_formats.ALL_FORMAT_SPECS.len]quant_formats.FormatSpec = undefined;
    var qf_specs_len: usize = 0;
    var need_qf_moe: bool = false;
    var max_qf_tile_elems: u64 = 0;
    for (parsed.entries) |*e| {
        if (amf.isMetaEntry(e)) continue;
        const e_layout = try e.tensorLayout();
        if (e_layout != .row_major) continue;
        const e_dt = try e.dataType();
        if (!dequant.usesQuantFormats(e_dt, e.group_size)) continue;
        const qf_dt = quant_formats.DType.fromAmf(e_dt) orelse continue;
        const spec = quant_formats.FormatSpec.normalized(qf_dt, e.group_size);
        var exists = false;
        for (qf_specs_buf[0..qf_specs_len]) |s| {
            if (s.dtype == spec.dtype and s.group_size == spec.group_size) {
                exists = true;
                break;
            }
        }
        if (!exists and qf_specs_len < qf_specs_buf.len) {
            qf_specs_buf[qf_specs_len] = spec;
            qf_specs_len += 1;
        }
        const e_kind = try e.tensorKind();
        if (e_kind == .hot_expert or e_kind == .cold_expert or e_kind == .shared_expert) {
            need_qf_moe = true;
        } else if (e.rank == 2 and e_kind != .embedding) {
            const elems = @as(u64, e.shape[0]) * @as(u64, e.shape[1]);
            if (elems <= 16 * 1024 * 1024) {
                max_qf_tile_elems = @max(max_qf_tile_elems, elems);
            }
        }
    }

    var qf_pipes: ?quant_formats.QuantFormatPipelines = null;
    errdefer if (qf_pipes) |*qfp| qfp.close();
    if (qf_specs_len > 0 or options.act_quant_policy.isEnabled()) {
        qf_pipes = try quant_formats.QuantFormatPipelines.initWithOptions(device, library, .{
            .specs = qf_specs_buf[0..qf_specs_len],
            .include_moe = need_qf_moe,
            .include_act_quant = options.act_quant_policy.isEnabled(),
        });
    }

    var qf_tile_region: ?page.WiredRegion = null;
    errdefer if (qf_tile_region) |tr| tr.deinit();
    var qf_tile_buf: ?metal.Buffer = null;
    errdefer if (qf_tile_buf) |tb| tb.close();
    var qf_tile_bytes: u64 = 0;
    if (qf_specs_len > 0 and wide_enabled and max_qf_tile_elems > 0) {
        const want_tile = @min(max_qf_tile_elems * @sizeOf(f16), 32 * 1024 * 1024);
        const tr = try page.WiredRegion.init(@intCast(want_tile));
        qf_tile_region = tr;
        qf_tile_buf = try metal.Buffer.wrap(device, tr.bytes);
        qf_tile_bytes = tr.bytes.len;
    }

    var act_quant_region: ?page.WiredRegion = null;
    errdefer if (act_quant_region) |ar| ar.deinit();
    var act_quant_buf: ?metal.Buffer = null;
    errdefer if (act_quant_buf) |ab| ab.close();
    var act_quant_bytes: u64 = 0;
    if (options.act_quant_policy.isEnabled()) {
        const max_rows: u64 = @max(@as(u64, m_cap), @as(u64, w_cap));
        const max_act_k: u64 = @max(
            @as(u64, h),
            @max(@as(u64, q_dim), @max(@as(u64, config.intermediate_size), @as(u64, config.moe_intermediate_size))),
        );
        const max_moe_inter_rows: u64 = if (config.arch == .qwen3_moe) max_rows * config.num_experts_per_tok else max_rows;
        const need_act = @max(max_rows * max_act_k, max_moe_inter_rows * config.moe_intermediate_size) * @sizeOf(f16);
        if (need_act > 0) {
            const ar = try page.WiredRegion.init(@intCast(need_act));
            act_quant_region = ar;
            act_quant_buf = try metal.Buffer.wrap(device, ar.bytes);
            act_quant_bytes = ar.bytes.len;
        }
    }

    const embed_amf_dt = try embed_entry.dataType();
    var embed_dequant_f32: ?[]f32 = null;
    errdefer if (embed_dequant_f32) |ed| allocator.free(ed);
    if (dequant.usesQuantFormats(embed_amf_dt, embed_entry.group_size)) {
        embed_dequant_f32 = try allocator.alloc(f32, h);
    }

    // W24: Auto-load embedded `__meta.chat_template_json` (`+ __aminfer_chat_template__`)
    // or explicit/sidecar `chat_template.json` when present.
    var loaded_chat_template: ?chat_template_mod.ChatTemplate = null;
    switch (source) {
        .file => |f| {
            const resolved_ct_opt: ?amf.ResolvedMetadata = amf.resolveChatTemplateJsonAlloc(
                allocator,
                f.handle,
                f.path,
                options.chat_template_json_path,
            ) catch |err| switch (err) {
                error.MetadataNotFound, error.OpenFailed => null,
                else => null,
            };
            if (resolved_ct_opt) |resolved_ct_val| {
                var rct = resolved_ct_val;
                defer rct.deinit(allocator);
                loaded_chat_template = chat_template_mod.ChatTemplate.detectFromConfigJson(rct.bytes) catch null;
            }
        },
        .bytes => |b| {
            const embedded_opt = (b.parsed.extractMetadataFromBytes(b.raw, amf.META_CHAT_TEMPLATE_JSON) catch null) orelse
                (b.parsed.extractMetadataFromBytes(b.raw, amf.LEGACY_CHAT_TEMPLATE_METADATA_NAME) catch null);
            if (embedded_opt) |ct_bytes| {
                loaded_chat_template = chat_template_mod.ChatTemplate.detectFromConfigJson(ct_bytes) catch null;
            }
        },
    }

    var compute = try metal.Compute.initWithFrames(device, 2);
    errdefer compute.close();

    // Register every weight shard buffer, scratch buffer, KV tile, and M8.1 G23/G24 buffer in MTLResidencySet.
    for (shards) |shard| try compute.makeResident(&.{shard.buffer});
    try compute.makeResident(&.{scratch_buf});
    if (qf_pipes) |*qfp| try qfp.makeResident(compute);
    if (qf_tile_buf) |tb| try compute.makeResident(&.{tb});
    if (act_quant_buf) |ab| try compute.makeResident(&.{ab});
    try compute.makeTilesResident(kv_tiles);

    // G16 + G17 (`P2`, ADR-0020, ADR-0021): startup `.metallib` numerical canary
    // over the already-resident `scratch_buf` BEFORE carving persistent scratch state,
    // atomically demoting `nax -> simdgroup_apple9` on canary failure unless `strict_nax`.
    var canary_result: ?dequant.CanaryResult = null;
    if (options.startup_canary) {
        const comb = try attn_pipes.runCombinedStartupCanaryInBufferMut(&dequant_pipes, &compute, scratch_buf, scratch_arena.bytes());
        canary_result = comb.dequant;
        @memset(scratch_arena.bytes()[0..page.APPLE_PAGE_SIZE], 0);
    }

    // --- 6b. Initialize heap-pinned ColdRuntime (`C3`-`C5`) when cold experts exist ---
    var cold_rt: ?*ColdRuntime = null;
    errdefer if (cold_rt) |crt| crt.deinit(allocator);
    if (has_cold) {
        const crt = try allocator.create(ColdRuntime);
        errdefer allocator.destroy(crt);

        var dfile = try aio.DirectFile.openReadOnly(source.filePath().?);
        errdefer dfile.close();

        var pool = if (pool_in_shard0)
            try cache_mod.ExpertSlotPool.initFromArena(&shards[0].arena, shards[0].buffer, cold_pool_spec)
        else
            try cache_mod.ExpertSlotPool.initOwned(wired_budget, device, cold_pool_spec);
        errdefer pool.deinit();

        if (!pool_in_shard0) {
            try compute.makeResident(&.{pool.metal_buffer.?});
        }

        const reader_inflight: usize = @min(aio.MAX_INFLIGHT, @max(@as(usize, 32), @as(usize, cold_pool_spec.num_slots) * 3));
        var reader = try aio.AsyncExpertReader.init(allocator, .{
            .backend = options.io_backend,
            .max_inflight = reader_inflight,
            .worker_count = 4,
            .worker_qos = .utility,
            .io_policy = .important,
        });
        errdefer reader.deinit(allocator);

        crt.* = .{
            .file = dfile,
            .pool = pool,
            .reader = reader,
            .expert_cache = undefined,
            .ane_predictor = null,
            .cold_masks_by_layer = cold_masks,
            .layer_has_cold = layer_has_cold,
            .total_cold_experts = total_cold_experts,
            .pred_bitsets = @splat(tree_mod.ExpertBitset.empty()),
            .pred_cands = undefined,
            .cold_bool_scratch = @splat(false),
            .csr_orig_tok = undefined,
            .csr_orig_rw = undefined,
            .csr_orig_sk = undefined,
            .ane_req_seq = 1,
            .ane_inflight = false,
        };
        crt.expert_cache = try cache_mod.ExpertCache.init(allocator, &crt.pool, &crt.reader, .{
            .num_layers = @intCast(num_layers),
            .num_experts = @intCast(config.num_experts),
            .io_timeout_ms = options.timeout_ms,
            .min_probation_slots = config.num_experts_per_tok,
        });
        cold_masks_owned = false;
        layer_has_cold_owned = false;
        cold_rt = crt;
    }

    // --- 7. Carve aliased wide-prefill / tree-verify scratch at offset 0 (`P0-B2`) ---
    // Placing `allocAliasedPair` first (offset 0) guarantees `arena_a.offsetOf(p) ==
    // arena_b.offsetOf(p) == scratch_arena.offsetOf(p)` for `MoeWorkspace` and all
    // Metal buffer bindings, while keeping `lm_head` and `embed_tokens` 100% wired.
    var aliased_scratch_saved_bytes: usize = 0;
    var aliased_pair: ?arena_mod.AliasedScratchPair = null;
    if (use_aliased_scratch) {
        const pair = try scratch_arena.allocAliasedPair(wide_scratch_raw, tree_scratch_raw);
        std.debug.assert(scratch_arena.offsetOf(pair.backing.ptr) == 0);
        aliased_scratch_saved_bytes = pair.saved_bytes;
        aliased_pair = pair;
    }
    const wp_arena: *arena_mod.WiredArena = if (aliased_pair != null) &aliased_pair.?.arena_a else &scratch_arena;
    const tr_arena: *arena_mod.WiredArena = if (aliased_pair != null) &aliased_pair.?.arena_b else &scratch_arena;

    // Region A: wide-prefill rolling activation scratch + wide MoeWorkspace / Dense FFN.
    var wp_token_ids_host: []u32 = &.{};
    var wp_token_ids_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_x_host: []f16 = &.{};
    var wp_x_norm_host: []f16 = &.{};
    var wp_q_host: []f16 = &.{};
    var wp_k_host: []f16 = &.{};
    var wp_v_host: []f16 = &.{};
    var wp_attn_out_host: []f16 = &.{};
    var wp_proj_out_host: []f16 = &.{};
    var wp_dense_gate_host: []f16 = &.{};
    var wp_dense_up_host: []f16 = &.{};
    var wp_dense_act_host: []f16 = &.{};
    var wp_x_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_x_norm_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_q_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_k_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_v_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_attn_out_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_proj_out_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_moe_ws: ?moe.MoeWorkspace = null;
    var wp_dense_gate_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_dense_up_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var wp_dense_act_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (wide_enabled) {
        const wp_tok_raw = try wp_arena.allocAligned(w_cap * @sizeOf(u32), 64);
        const wp_x_raw = try wp_arena.allocAligned(w_cap * @as(usize, h) * @sizeOf(f16), 64);
        const wp_xn_raw = try wp_arena.allocAligned(w_cap * @as(usize, h) * @sizeOf(f16), 64);
        const wp_q_raw = try wp_arena.allocAligned(w_cap * @as(usize, q_dim) * @sizeOf(f16), 64);
        const wp_k_raw = try wp_arena.allocAligned(w_cap * @as(usize, kv_dim) * @sizeOf(f16), 64);
        const wp_v_raw = try wp_arena.allocAligned(w_cap * @as(usize, kv_dim) * @sizeOf(f16), 64);
        const wp_ao_raw = try wp_arena.allocAligned(w_cap * @as(usize, q_dim) * @sizeOf(f16), 64);
        const wp_po_raw = try wp_arena.allocAligned(w_cap * @as(usize, h) * @sizeOf(f16), 64);
        @memset(wp_tok_raw, 0);
        wp_token_ids_host = @alignCast(std.mem.bytesAsSlice(u32, wp_tok_raw));
        wp_token_ids_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_tok_raw.ptr) };
        wp_x_host = @alignCast(std.mem.bytesAsSlice(f16, wp_x_raw));
        wp_x_norm_host = @alignCast(std.mem.bytesAsSlice(f16, wp_xn_raw));
        wp_q_host = @alignCast(std.mem.bytesAsSlice(f16, wp_q_raw));
        wp_k_host = @alignCast(std.mem.bytesAsSlice(f16, wp_k_raw));
        wp_v_host = @alignCast(std.mem.bytesAsSlice(f16, wp_v_raw));
        wp_attn_out_host = @alignCast(std.mem.bytesAsSlice(f16, wp_ao_raw));
        wp_proj_out_host = @alignCast(std.mem.bytesAsSlice(f16, wp_po_raw));
        wp_x_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_x_raw.ptr) };
        wp_x_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_xn_raw.ptr) };
        wp_q_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_q_raw.ptr) };
        wp_k_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_k_raw.ptr) };
        wp_v_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_v_raw.ptr) };
        wp_attn_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_ao_raw.ptr) };
        wp_proj_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_po_raw.ptr) };
        if (config.arch == .qwen3_moe) {
            wp_moe_ws = try moe.MoeWorkspace.init(wp_arena, .{
                .max_tokens = wide_prefill_max_tokens,
                .num_experts = config.num_experts,
                .top_k = config.num_experts_per_tok,
                .hidden_size = h,
                .intermediate_size = config.moe_intermediate_size,
            });
        } else {
            const wp_inter_bytes = w_cap * @as(usize, config.intermediate_size) * @sizeOf(f16);
            const wp_dg = try wp_arena.allocAligned(wp_inter_bytes, 64);
            const wp_du = try wp_arena.allocAligned(wp_inter_bytes, 64);
            const wp_da = try wp_arena.allocAligned(wp_inter_bytes, 64);
            wp_dense_gate_host = @alignCast(std.mem.bytesAsSlice(f16, wp_dg));
            wp_dense_up_host = @alignCast(std.mem.bytesAsSlice(f16, wp_du));
            wp_dense_act_host = @alignCast(std.mem.bytesAsSlice(f16, wp_da));
            wp_dense_gate_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_dg.ptr) };
            wp_dense_up_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_du.ptr) };
            wp_dense_act_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(wp_da.ptr) };
        }
    }

    // Region B: single-step decode + `verifyTree` activation scratch & MoeWorkspace / Dense FFN.
    const x_raw = try tr_arena.allocAligned(m_cap * @as(usize, h) * @sizeOf(f16), 64);
    const x_norm_raw = try tr_arena.allocAligned(m_cap * @as(usize, h) * @sizeOf(f16), 64);
    const q_raw = try tr_arena.allocAligned(m_cap * @as(usize, q_dim) * @sizeOf(f16), 64);
    const k_raw = try tr_arena.allocAligned(m_cap * @as(usize, kv_dim) * @sizeOf(f16), 64);
    const v_raw = try tr_arena.allocAligned(m_cap * @as(usize, kv_dim) * @sizeOf(f16), 64);
    const attn_out_raw = try tr_arena.allocAligned(m_cap * @as(usize, q_dim) * @sizeOf(f16), 64);
    const proj_out_raw = try tr_arena.allocAligned(m_cap * @as(usize, h) * @sizeOf(f16), 64);
    @memset(q_raw, 0);

    var tree_token_ids_host: []u32 = &.{};
    var tree_positions_host: []u32 = &.{};
    var tree_ancestor_masks_host: []u64 = &.{};
    var tree_accepted_nodes_host: []u32 = &.{};
    var tree_token_ids_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var tree_positions_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var tree_ancestor_masks_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var tree_accepted_nodes_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var tree_k_base_off: u64 = 0;
    var tree_v_base_off: u64 = 0;
    var gqa_tree_scratch_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (tree_enabled) {
        const tt_raw = try tr_arena.allocAligned(m_cap * @sizeOf(u32), 64);
        const tp_raw = try tr_arena.allocAligned(m_cap * @sizeOf(u32), 64);
        const tm_raw = try tr_arena.allocAligned(m_cap * @sizeOf(u64), 64);
        const ta_raw = try tr_arena.allocAligned(m_cap * @sizeOf(u32), 64);
        const tk_raw = try tr_arena.allocAligned(num_layers * tree_kv_layer_stride, 64);
        const tv_raw = try tr_arena.allocAligned(num_layers * tree_kv_layer_stride, 64);
        const gt_raw = try tr_arena.allocAligned(gqa_tree_bytes, 64);
        @memset(tt_raw, 0);
        @memset(tp_raw, 0);
        @memset(tm_raw, 0);
        @memset(ta_raw, 0);
        tree_token_ids_host = @alignCast(std.mem.bytesAsSlice(u32, tt_raw));
        tree_positions_host = @alignCast(std.mem.bytesAsSlice(u32, tp_raw));
        tree_ancestor_masks_host = @alignCast(std.mem.bytesAsSlice(u64, tm_raw));
        tree_accepted_nodes_host = @alignCast(std.mem.bytesAsSlice(u32, ta_raw));
        tree_token_ids_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tt_raw.ptr) };
        tree_positions_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tp_raw.ptr) };
        tree_ancestor_masks_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(tm_raw.ptr) };
        tree_accepted_nodes_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(ta_raw.ptr) };
        tree_k_base_off = scratch_arena.offsetOf(tk_raw.ptr);
        tree_v_base_off = scratch_arena.offsetOf(tv_raw.ptr);
        gqa_tree_scratch_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gt_raw.ptr) };
    }

    var aux_concat_host: []f16 = &.{};
    var aux_concat_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (options.enable_feature_taps) {
        const ac_raw = try tr_arena.allocAligned(m_cap * 3 * @as(usize, h) * @sizeOf(f16), 64);
        @memset(ac_raw, 0);
        aux_concat_host = @alignCast(std.mem.bytesAsSlice(f16, ac_raw));
        aux_concat_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(ac_raw.ptr) };
    }

    const moe_ws: ?moe.MoeWorkspace = if (config.arch == .qwen3_moe)
        try moe.MoeWorkspace.init(tr_arena, .{
            .max_tokens = max_tree_nodes,
            .num_experts = config.num_experts,
            .top_k = config.num_experts_per_tok,
            .hidden_size = h,
            .intermediate_size = config.moe_intermediate_size,
        })
    else
        null;

    var pred_topk_base_off: u64 = 0;
    var pred_topk_host: []u32 = &.{};
    if (config.arch == .qwen3_moe and tree_enabled) {
        const pt_raw = try tr_arena.allocAligned(pred_topk_total_bytes, 64);
        @memset(pt_raw, 0);
        pred_topk_base_off = scratch_arena.offsetOf(pt_raw.ptr);
        pred_topk_host = @alignCast(std.mem.bytesAsSlice(u32, pt_raw));
    }

    var dense_gate_host: []f16 = &.{};
    var dense_up_host: []f16 = &.{};
    var dense_act_host: []f16 = &.{};
    var dense_gate_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var dense_up_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var dense_act_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (config.arch == .qwen3_dense) {
        const inter_bytes = m_cap * @as(usize, config.intermediate_size) * @sizeOf(f16);
        const dg = try tr_arena.allocAligned(inter_bytes, 64);
        const du = try tr_arena.allocAligned(inter_bytes, 64);
        const da = try tr_arena.allocAligned(inter_bytes, 64);
        dense_gate_host = @alignCast(std.mem.bytesAsSlice(f16, dg));
        dense_up_host = @alignCast(std.mem.bytesAsSlice(f16, du));
        dense_act_host = @alignCast(std.mem.bytesAsSlice(f16, da));
        dense_gate_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(dg.ptr) };
        dense_up_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(du.ptr) };
        dense_act_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(da.ptr) };
    }

    // Non-aliased persistent & cross-step scratch carved from `scratch_arena`:
    // R5 retired `q8` KV pool (16 KiB page aligned), logits, out_token_ids, accepted taps,
    // gqa_scratch, topk, and layer_sched_hdr.
    const retired_kv_pool: ?attention.RetiredKvQ8Pool = if (use_retired_q8)
        try attention.RetiredKvQ8Pool.init(&scratch_arena, retired_pool_spec)
    else
        null;

    const logits_raw = try scratch_arena.allocAligned(logits_cap * @as(usize, config.vocab_size) * @sizeOf(f16), 64);
    const out_tok_raw = try scratch_arena.allocAligned(logits_cap * @sizeOf(u32), 64);
    const gqa_scratch_raw = try scratch_arena.allocAligned(gqa_layout.total_bytes, 64);
    @memset(out_tok_raw, 0);

    var topk_host: []moe.TopKCandidate = &.{};
    var topk_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (tree_enabled) {
        const topk_raw = try scratch_arena.allocAligned(m_cap * moe.MAX_TOP_K * @sizeOf(moe.TopKCandidate), 64);
        @memset(topk_raw, 0);
        topk_host = @alignCast(std.mem.bytesAsSlice(moe.TopKCandidate, topk_raw));
        topk_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(topk_raw.ptr) };
    }

    var accepted_aux_host: []f16 = &.{};
    var accepted_aux_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    var accepted_top_host: []f16 = &.{};
    var accepted_top_bind: metal.BufferBinding = .{ .buffer = scratch_buf, .offset = 0 };
    if (options.enable_feature_taps) {
        const aa_raw = try scratch_arena.allocAligned(feat_cap * 3 * @as(usize, h) * @sizeOf(f16), 64);
        const at_raw = try scratch_arena.allocAligned(feat_cap * @as(usize, h) * @sizeOf(f16), 64);
        @memset(aa_raw, 0);
        @memset(at_raw, 0);
        accepted_aux_host = @alignCast(std.mem.bytesAsSlice(f16, aa_raw));
        accepted_aux_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(aa_raw.ptr) };
        accepted_top_host = @alignCast(std.mem.bytesAsSlice(f16, at_raw));
        accepted_top_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(at_raw.ptr) };
    }

    var layer_sched_hdr_base_off: u64 = 0;
    var layer_sched_hdr_raw: []u8 = &.{};
    if (config.arch == .qwen3_moe and tree_enabled) {
        layer_sched_hdr_raw = try scratch_arena.allocAligned(layer_sched_hdr_bytes, 64);
        @memset(layer_sched_hdr_raw, 0);
        layer_sched_hdr_base_off = scratch_arena.offsetOf(layer_sched_hdr_raw.ptr);
    }

    var router_trace_base_off: u64 = 0;
    var router_trace_host: []u32 = &.{};
    if (router_trace_bytes > 0) {
        const rt_raw = try scratch_arena.allocAligned(router_trace_bytes, 64);
        @memset(rt_raw, 0);
        router_trace_base_off = scratch_arena.offsetOf(rt_raw.ptr);
        router_trace_host = @alignCast(std.mem.bytesAsSlice(u32, rt_raw));
    }

    // --- 8. Load global weight blobs into shard 0 (zero-duplicate tied lm_head) ---
    const embed_shard_idx: u16 = @intCast(group_shard[0]);
    const g_shard = &shards[embed_shard_idx];
    const embed_blob = try loadBlobIntoShard(source, embed_entry, g_shard, options.verify_crcs);
    const final_norm_blob = try loadBlobIntoShard(source, final_norm_entry, g_shard, options.verify_crcs);
    const lm_head_blob = if (config.tie_word_embeddings)
        embed_blob
    else
        try loadBlobIntoShard(source, lm_head_entry, g_shard, options.verify_crcs);

    const embed_lin = try embed_blob.asLinearBinding(embed_wdt);
    const lm_head_lin = try lm_head_blob.asLinearBinding(lm_head_wdt);
    var has_sme2_weights: bool = (lm_head_lin.layout == .sme2_panel64);

    const embed_row_alg_bytes: u64 = switch (embed_wdt) {
        .f16, .bf16 => @as(u64, h) * 2,
        .q2_affine => (try quant.QuantOps(.{ .bits = .q2, .group_size = 64 }).rowWeightBytes(h)) +
            @as(u64, h / 64) * @sizeOf(quant.ScaleBias),
        .q3_affine => (try quant.QuantOps(.{ .bits = .q3, .group_size = 64 }).rowWeightBytes(h)) +
            @as(u64, h / 64) * @sizeOf(quant.ScaleBias),
        .q4_affine => (try quant.QuantOps(.{ .bits = .q4, .group_size = 64 }).rowWeightBytes(h)) +
            @as(u64, h / 64) * @sizeOf(quant.ScaleBias),
    };
    const global_head_bytes: u64 = embed_row_alg_bytes + final_norm_entry.data_bytes + lm_head_lin.alg_bytes;

    // --- 9. Load per-layer weights into assigned shards & build device tables ---
    const total_expert_slots: usize = if (config.arch == .qwen3_moe)
        num_layers * @as(usize, config.num_experts)
    else
        0;
    const expert_dtypes: []quant.WeightDType = if (total_expert_slots > 0)
        try allocator.alloc(quant.WeightDType, total_expert_slots)
    else
        &.{};
    errdefer if (expert_dtypes.len > 0) allocator.free(expert_dtypes);
    const expert_bytes: []u64 = if (total_expert_slots > 0)
        try allocator.alloc(u64, total_expert_slots)
    else
        &.{};
    errdefer if (expert_bytes.len > 0) allocator.free(expert_bytes);
    const expert_bytes_u32: []u32 = if (total_expert_slots > 0)
        try allocator.alloc(u32, total_expert_slots)
    else
        &.{};
    errdefer if (expert_bytes_u32.len > 0) allocator.free(expert_bytes_u32);

    const layers = try allocator.alloc(LayerWeights, num_layers);
    var layers_built: usize = 0;
    errdefer {
        for (0..layers_built) |li| {
            if (layers[li].expert_sme_blobs) |esb| allocator.free(esb);
        }
        allocator.free(layers);
    }

    var total_layers_static_bytes: u64 = 0;
    var total_layers_non_expert_bytes: u64 = 0;
    var total_expert_bytes_sum: u64 = 0;
    var single_expert_bytes: u64 = 0;
    var model_is_heterogeneous_moe: bool = false;
    const dummy_linear: LinearBinding = .{
        .weight = .{ .buffer = scratch_buf, .offset = 0 },
        .scale_bias = null,
        .n = 0,
        .k = 0,
        .dtype = .bf16,
        .alg_bytes = 0,
    };

    for (0..num_layers) |l| {
        const shard_idx: u16 = @intCast(group_shard[1 + l]);
        const l_shard = &shards[shard_idx];

        // Bindless KV chunk table for layer `l`.
        const kv_tbl_raw = try scratch_arena.allocAligned(@as(usize, active_kv_chunks) * @sizeOf(attention.KvTilePair), 64);
        const kv_tbl: []attention.KvTilePair = @alignCast(std.mem.bytesAsSlice(attention.KvTilePair, kv_tbl_raw));
        for (0..active_kv_chunks) |c_idx| {
            const tbase = (l * @as(usize, active_kv_chunks) + c_idx) * 2;
            kv_tbl[c_idx] = attention.KvTilePair.fromTiles(kv_tiles[tbase], kv_tiles[tbase + 1], .rgba16f);
        }
        const retired_ids_bind: metal.BufferBinding, const retired_ids_host: []u32 = if (use_retired_q8) blk: {
            const r_raw = try scratch_arena.allocAligned(@as(usize, max_retired_per_layer) * @sizeOf(u32), 64);
            @memset(r_raw, 0);
            break :blk .{
                .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(r_raw.ptr) },
                @alignCast(std.mem.bytesAsSlice(u32, r_raw)),
            };
        } else .{ .{ .buffer = scratch_buf, .offset = 0 }, &.{} };

        const in_ln_e = try findRequired(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable);
        const in_ln_dt = try validateNorm1D(in_ln_e, h);
        const in_ln_b = (try loadBlobIntoShard(source, in_ln_e, l_shard, options.verify_crcs)).asNormBinding(in_ln_dt);

        const q_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj", .{l}) catch unreachable);
        const q_b = try (try loadBlobIntoShard(source, q_e, l_shard, options.verify_crcs)).asLinearBinding(try validateLinear2D(q_e, q_dim, h));

        const k_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj", .{l}) catch unreachable);
        const k_b = try (try loadBlobIntoShard(source, k_e, l_shard, options.verify_crcs)).asLinearBinding(try validateLinear2D(k_e, kv_dim, h));

        const v_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj", .{l}) catch unreachable);
        const v_b = try (try loadBlobIntoShard(source, v_e, l_shard, options.verify_crcs)).asLinearBinding(try validateLinear2D(v_e, kv_dim, h));

        const o_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable);
        const o_b = try (try loadBlobIntoShard(source, o_e, l_shard, options.verify_crcs)).asLinearBinding(try validateLinear2D(o_e, h, q_dim));

        if (q_b.layout == .sme2_panel64 or k_b.layout == .sme2_panel64 or v_b.layout == .sme2_panel64 or o_b.layout == .sme2_panel64) {
            has_sme2_weights = true;
        }

        var q_norm_bind: ?metal.BufferBinding = null;
        var k_norm_bind: ?metal.BufferBinding = null;
        var q_norm_host: ?[]const u8 = null;
        var k_norm_host: ?[]const u8 = null;
        var qk_norm_dtype: quant.FloatDType = .f16;
        var qk_norm_bytes: u64 = 0;
        if (parsed.find(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable)) |qn_e| {
            qk_norm_dtype = try validateNorm1D(qn_e, config.head_dim);
            const qn_blob = try loadBlobIntoShard(source, qn_e, l_shard, options.verify_crcs);
            q_norm_bind = qn_blob.asBinding();
            q_norm_host = qn_blob.slice[0..@intCast(qn_e.data_bytes)];
            qk_norm_bytes += qn_e.data_bytes;
        }
        if (parsed.find(std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable)) |kn_e| {
            const kn_blob = try loadBlobIntoShard(source, kn_e, l_shard, options.verify_crcs);
            k_norm_bind = kn_blob.asBinding();
            k_norm_host = kn_blob.slice[0..@intCast(kn_e.data_bytes)];
            qk_norm_bytes += kn_e.data_bytes;
        }

        const post_ln_e = try findRequired(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable);
        const post_ln_dt = try validateNorm1D(post_ln_e, h);
        const post_ln_b = (try loadBlobIntoShard(source, post_ln_e, l_shard, options.verify_crcs)).asNormBinding(post_ln_dt);

        var layer_w: LayerWeights = .{
            .shard_idx = shard_idx,
            .input_layernorm = in_ln_b,
            .q_proj = q_b,
            .k_proj = k_b,
            .v_proj = v_b,
            .o_proj = o_b,
            .q_norm = q_norm_bind,
            .k_norm = k_norm_bind,
            .q_norm_host = q_norm_host,
            .k_norm_host = k_norm_host,
            .qk_norm_dtype = qk_norm_dtype,
            .post_attention_layernorm = post_ln_b,
            .router = .{ .weights = .{ .binding = .{ .buffer = scratch_buf, .offset = 0 }, .dtype = .f16 } },
            .expert_dtype = .q3_affine,
            .expert_schemes_bind = .{ .buffer = scratch_buf, .offset = 0 },
            .expert_weights_buf = l_shard.buffer,
            .expert_table = .{ .buffer = scratch_buf, .offset = 0 },
            .expert_table_host = &.{},
            .dense_gate = dummy_linear,
            .dense_up = dummy_linear,
            .dense_down = dummy_linear,
            .kv_tiles_binding = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(kv_tbl_raw.ptr) },
            .kv_tiles_host = kv_tbl,
            .retired_ids_binding = retired_ids_bind,
            .retired_ids_host = retired_ids_host,
        };
        errdefer if (layer_w.expert_sme_blobs) |esb| allocator.free(esb);

        const attn_static_bytes: u64 =
            in_ln_e.data_bytes + post_ln_e.data_bytes + qk_norm_bytes +
            q_b.alg_bytes + k_b.alg_bytes + v_b.alg_bytes + o_b.alg_bytes;
        var ffn_active_bytes: u64 = 0;
        var layer_non_expert_bytes: u64 = attn_static_bytes;
        switch (config.arch) {
            .qwen3_moe => {
                const router_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate", .{l}) catch unreachable);
                const router_dt = try validateRouter2D(router_e, config.num_experts, h);
                const router_layout = try router_e.tensorLayout();
                const router_pk = try router_e.quantParamKind();
                const router_b = try loadBlobIntoShard(source, router_e, l_shard, options.verify_crcs);
                layer_w.router_layout = router_layout;
                layer_w.router_param_kind = router_pk;
                layer_w.router_amf_dtype = router_dt;
                layer_w.router_group_size = router_e.group_size;
                layer_w.router_tensor_scale_per_row = dequant.isTensorScalePerRow(router_dt, config.num_experts, router_e.params_bytes);
                if (router_layout == .sme2_panel64) {
                    has_sme2_weights = true;
                    layer_w.router_panel_dtype = try sme2_lora.amfDTypeToPanelDType(router_dt);
                    layer_w.router_sme_packed = router_b.slice[0..@intCast(router_e.data_bytes)];
                    layer_w.router = .{ .logits = .{ .binding = .{ .buffer = scratch_buf, .offset = 0 }, .dtype = .f32 } };
                } else if (dequant.usesQuantFormats(router_dt, router_e.group_size)) {
                    layer_w.router_weight = router_b.asBinding();
                    layer_w.router_params = if (router_e.params_bytes > 0)
                        .{ .buffer = router_b.buffer, .offset = router_b.offset + router_e.params_offset }
                    else
                        null;
                    layer_w.router = .{ .weights = .{ .binding = router_b.asBinding(), .dtype = .f16 } };
                } else {
                    layer_w.router = switch (router_dt) {
                        .f16 => .{ .weights = .{ .binding = router_b.asBinding(), .dtype = .f16 } },
                        .bf16 => .{ .weights = .{ .binding = router_b.asBinding(), .dtype = .bf16 } },
                        .f32 => .{ .weights = .{ .binding = router_b.asBinding(), .dtype = .f32 } },
                        .q4_affine => .{ .quant_weights = .{
                            .qweight = router_b.asBinding(),
                            .scale_bias = .{ .buffer = router_b.buffer, .offset = router_b.offset + router_e.params_offset },
                            .bits = .q4,
                        } },
                        .q3_affine => .{ .quant_weights = .{
                            .qweight = router_b.asBinding(),
                            .scale_bias = .{ .buffer = router_b.buffer, .offset = router_b.offset + router_e.params_offset },
                            .bits = .q3,
                        } },
                        .q2_affine => .{ .quant_weights = .{
                            .qweight = router_b.asBinding(),
                            .scale_bias = .{ .buffer = router_b.buffer, .offset = router_b.offset + router_e.params_offset },
                            .bits = .q2,
                        } },
                        else => return error.UnexpectedTensorDType,
                    };
                }

                const exp_tbl_raw = try scratch_arena.allocAligned(@as(usize, config.num_experts) * @sizeOf(moe.ExpertWeights), 64);
                const exp_tbl: []moe.ExpertWeights = @alignCast(std.mem.bytesAsSlice(moe.ExpertWeights, exp_tbl_raw));
                layer_w.expert_table = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(exp_tbl_raw.ptr) };
                layer_w.expert_table_host = exp_tbl;

                const schemes_raw = try scratch_arena.allocAligned(amf.align64(config.num_experts), 64);
                @memset(schemes_raw, 0);
                layer_w.expert_schemes_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(schemes_raw.ptr) };

                var exp_dt: quant.WeightDType = .q3_affine;
                var exp_amf_dt: amf.DType = .q3_affine;
                var exp_layout: amf.TensorLayout = .row_major;
                var exp_pk: amf.QuantParamKind = .affine_scale_bias;
                var layer_exp_bytes_sum: u64 = 0;
                const n_exp_usize: usize = config.num_experts;

                // Determine whether this layer uses any G23 multi-format / asymmetric expert scheme.
                var layer_uses_qf_moe = false;
                var custom_desc_count: usize = 0;
                for (0..n_exp_usize) |e_idx| {
                    const gp_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e_idx }) catch unreachable);
                    const dp_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e_idx }) catch unreachable);
                    const gp_amf = try gp_e.dataType();
                    const dp_amf = try dp_e.dataType();
                    if (dequant.usesQuantFormats(gp_amf, gp_e.group_size) or
                        dequant.usesQuantFormats(dp_amf, dp_e.group_size) or
                        gp_amf != dp_amf or gp_e.group_size != dp_e.group_size)
                    {
                        layer_uses_qf_moe = true;
                        break;
                    }
                }
                layer_w.uses_quant_formats_moe = layer_uses_qf_moe;

                for (0..n_exp_usize) |e_idx| {
                    const gp_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e_idx }) catch unreachable);
                    const gp_dt = try validateLinear2D(gp_e, config.moe_intermediate_size, h);
                    const gp_amf = try gp_e.dataType();
                    const gp_pk = try gp_e.quantParamKind();
                    const up_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e_idx }) catch unreachable);
                    const dp_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e_idx }) catch unreachable);
                    const dp_amf = try dp_e.dataType();

                    if (e_idx == 0) {
                        exp_dt = gp_dt;
                        exp_amf_dt = gp_amf;
                        exp_layout = try gp_e.tensorLayout();
                        exp_pk = gp_pk;
                        if (exp_layout == .sme2_panel64) {
                            has_sme2_weights = true;
                            layer_w.expert_sme_blobs = try allocator.alloc(SmeExpertTriple, config.num_experts);
                        }
                    }
                    const one_exp_e: u64 = gp_e.data_bytes + gp_e.params_bytes +
                        up_e.data_bytes + up_e.params_bytes +
                        dp_e.data_bytes + dp_e.params_bytes;
                    const flat_idx = l * n_exp_usize + e_idx;
                    expert_dtypes[flat_idx] = gp_dt;
                    expert_bytes[flat_idx] = one_exp_e;
                    expert_bytes_u32[flat_idx] = @intCast(@min(one_exp_e, std.math.maxInt(u32)));
                    layer_exp_bytes_sum += one_exp_e;
                    total_expert_bytes_sum += one_exp_e;

                    if (layer_uses_qf_moe) {
                        const desc: moe.MoeSchemeDesc = .{
                            .gate_up_dtype = gp_amf,
                            .gate_up_group_size = gp_e.group_size,
                            .gate_up_tensor_scale_per_row = dequant.isTensorScalePerRow(gp_amf, config.moe_intermediate_size, gp_e.params_bytes),
                            .down_dtype = dp_amf,
                            .down_group_size = dp_e.group_size,
                            .down_tensor_scale_per_row = dequant.isTensorScalePerRow(dp_amf, h, dp_e.params_bytes),
                        };
                        var bucket_idx: ?usize = null;
                        for (0..custom_desc_count) |bi| {
                            if (layer_w.expert_scheme_descs[bi].eql(desc)) {
                                bucket_idx = bi;
                                break;
                            }
                        }
                        if (bucket_idx == null) {
                            if (custom_desc_count >= moe.NUM_SCHEME_BUCKETS) return error.UnexpectedTensorDType;
                            bucket_idx = custom_desc_count;
                            layer_w.expert_scheme_descs[custom_desc_count] = desc;
                            custom_desc_count += 1;
                        }
                        const bi = bucket_idx.?;
                        schemes_raw[e_idx] = @intCast(bi);
                        layer_w.expert_scheme_counts[bi] += 1;
                    } else {
                        const bi = @backingInt(gp_dt);
                        schemes_raw[e_idx] = bi;
                        layer_w.expert_scheme_counts[bi] += 1;
                        layer_w.expert_scheme_descs[bi] = moe.MoeSchemeDesc.uniform(gp_amf, gp_e.group_size, false);
                    }

                    if (exp_layout == .sme2_panel64) {
                        const gp_b = try loadBlobIntoShard(source, gp_e, l_shard, options.verify_crcs);
                        const up_b = try loadBlobIntoShard(source, up_e, l_shard, options.verify_crcs);
                        const dp_b = try loadBlobIntoShard(source, dp_e, l_shard, options.verify_crcs);
                        const is_cold = ((try gp_e.tensorKind()) == .cold_expert or
                            (try up_e.tensorKind()) == .cold_expert or
                            (try dp_e.tensorKind()) == .cold_expert);
                        layer_w.expert_sme_blobs.?[e_idx] = .{
                            .gate = gp_b.slice[0..@intCast(gp_e.data_bytes)],
                            .up = up_b.slice[0..@intCast(up_e.data_bytes)],
                            .down = dp_b.slice[0..@intCast(dp_e.data_bytes)],
                            .dtype = gp_dt,
                            .amf_dtype = gp_amf,
                            .param_kind = gp_pk,
                            .is_cold = is_cold,
                        };
                        exp_tbl[e_idx] = std.mem.zeroes(moe.ExpertWeights);
                        continue;
                    }

                    if (cold_rt) |crt| {
                        if (crt.cold_masks_by_layer[l].contains(@intCast(e_idx))) {
                            exp_tbl[e_idx] = std.mem.zeroes(moe.ExpertWeights);
                            const cold_triple = try cache_mod.ColdExpertTriple.fromAmfEntries(crt.file.fd, 0, gp_e, up_e, dp_e);
                            try crt.expert_cache.registerCold(@intCast(l), @intCast(e_idx), cold_triple);
                            continue;
                        }
                    }

                    const gp_b = try loadBlobIntoShard(source, gp_e, l_shard, options.verify_crcs);
                    const up_b = try loadBlobIntoShard(source, up_e, l_shard, options.verify_crcs);
                    const dp_b = try loadBlobIntoShard(source, dp_e, l_shard, options.verify_crcs);

                    const ew: moe.ExpertWeights = .{
                        .gate_qweight_offset = gp_b.offset,
                        .gate_sb_offset = if (gp_e.params_bytes > 0) gp_b.offset + gp_e.params_offset else 0,
                        .up_qweight_offset = up_b.offset,
                        .up_sb_offset = if (up_e.params_bytes > 0) up_b.offset + up_e.params_offset else 0,
                        .down_qweight_offset = dp_b.offset,
                        .down_sb_offset = if (dp_e.params_bytes > 0) dp_b.offset + dp_e.params_offset else 0,
                    };
                    exp_tbl[e_idx] = ew;

                    if (cold_rt) |crt| {
                        try crt.expert_cache.registerHot(@intCast(l), @intCast(e_idx), .{
                            .gate = try expert_mod.WiredExpert.init(gp_b.slice),
                            .up = try expert_mod.WiredExpert.init(up_b.slice),
                            .down = try expert_mod.WiredExpert.init(dp_b.slice),
                            .weights = ew,
                            .metal_buffer = l_shard.buffer,
                        });
                    }
                }
                var active_schemes: u32 = 0;
                for (layer_w.expert_scheme_counts) |cnt| {
                    if (cnt > 0) active_schemes += 1;
                }
                layer_w.is_heterogeneous_moe = (active_schemes > 1);
                if (layer_w.is_heterogeneous_moe) model_is_heterogeneous_moe = true;
                if (!layer_uses_qf_moe and !layer_w.is_heterogeneous_moe) {
                    layer_w.expert_scheme_descs[0] = moe.MoeSchemeDesc.uniform(exp_amf_dt, 64, false);
                }
                layer_w.expert_dtype = exp_dt;
                layer_w.expert_amf_dtype = exp_amf_dt;
                layer_w.expert_layout = exp_layout;
                layer_w.expert_param_kind = exp_pk;

                const router_bytes: u64 = router_e.data_bytes + router_e.params_bytes;
                const mean_exp_l: u64 = layer_exp_bytes_sum / config.num_experts;
                const experts_bytes: u64 = mean_exp_l * config.num_experts_per_tok;
                ffn_active_bytes = router_bytes + experts_bytes;
                layer_non_expert_bytes += router_bytes;
            },
            .qwen3_dense => {
                const gp_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj", .{l}) catch unreachable);
                const gp_b = try (try loadBlobIntoShard(source, gp_e, l_shard, options.verify_crcs)).asLinearBinding(try validateLinear2D(gp_e, config.intermediate_size, h));

                const up_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj", .{l}) catch unreachable);
                const up_b = try (try loadBlobIntoShard(source, up_e, l_shard, options.verify_crcs)).asLinearBinding(try validateLinear2D(up_e, config.intermediate_size, h));

                const dp_e = try findLinear(parsed, std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj", .{l}) catch unreachable);
                const dp_b = try (try loadBlobIntoShard(source, dp_e, l_shard, options.verify_crcs)).asLinearBinding(try validateLinear2D(dp_e, h, config.intermediate_size));

                if (gp_b.layout == .sme2_panel64 or up_b.layout == .sme2_panel64 or dp_b.layout == .sme2_panel64) {
                    has_sme2_weights = true;
                }

                layer_w.dense_gate = gp_b;
                layer_w.dense_up = up_b;
                layer_w.dense_down = dp_b;
                ffn_active_bytes = gp_b.alg_bytes + up_b.alg_bytes + dp_b.alg_bytes;
                layer_non_expert_bytes += ffn_active_bytes;
            },
        }

        total_layers_static_bytes += attn_static_bytes + ffn_active_bytes;
        total_layers_non_expert_bytes += layer_non_expert_bytes;
        layers[l] = layer_w;
        layers_built += 1;
    }

    if (total_expert_slots > 0) {
        single_expert_bytes = total_expert_bytes_sum / total_expert_slots;
    }

    const out_tok_ids_slice: []u32 = @alignCast(std.mem.bytesAsSlice(u32, out_tok_raw));
    const logits_mut_slice: []f16 = @alignCast(std.mem.bytesAsSlice(f16, logits_raw));

    return .{
        .config = config,
        .max_seq_len = max_seq_len,
        .chunk_tokens = options.chunk_tokens,
        .num_chunks = num_chunks,
        .max_tree_nodes = max_tree_nodes,
        .enable_feature_taps = options.enable_feature_taps,
        .aux_layer_ids = aux_layer_ids,
        .timeout_ms = options.timeout_ms,
        .wired_budget_bytes = wired_budget.limit_bytes,
        .total_wired_bytes = total_wired_bytes,
        .seq_len = 0,
        .prefill_mode = options.prefill_mode,
        .device = device,
        .library = library,
        .dequant_pipes = dequant_pipes,
        .attn_pipes = attn_pipes,
        .moe_pipes = moe_pipes,
        .compute = compute,
        .shards = shards,
        .scratch_arena = scratch_arena,
        .scratch_buf = scratch_buf,
        .kv_tiles = kv_tiles,
        .layers = layers,
        .embed_shard_idx = embed_shard_idx,
        .embed = embed_lin,
        .final_norm = final_norm_blob.asNormBinding(final_norm_dt),
        .lm_head = lm_head_lin,
        .x_host = @alignCast(std.mem.bytesAsSlice(f16, x_raw)),
        .x_norm_host = @alignCast(std.mem.bytesAsSlice(f16, x_norm_raw)),
        .q_host = @alignCast(std.mem.bytesAsSlice(f16, q_raw)),
        .k_host = @alignCast(std.mem.bytesAsSlice(f16, k_raw)),
        .v_host = @alignCast(std.mem.bytesAsSlice(f16, v_raw)),
        .attn_out_host = @alignCast(std.mem.bytesAsSlice(f16, attn_out_raw)),
        .proj_out_host = @alignCast(std.mem.bytesAsSlice(f16, proj_out_raw)),
        .logits_mut_host = logits_mut_slice,
        .logits_host = logits_mut_slice,
        .out_token_ids_host = out_tok_ids_slice,
        .out_token_id_host = &out_tok_ids_slice[0],
        .last_logits_row = 0,
        .x_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(x_raw.ptr) },
        .x_norm_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(x_norm_raw.ptr) },
        .q_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(q_raw.ptr) },
        .k_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(k_raw.ptr) },
        .v_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(v_raw.ptr) },
        .attn_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(attn_out_raw.ptr) },
        .proj_out_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(proj_out_raw.ptr) },
        .logits_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(logits_raw.ptr) },
        .out_token_id_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(out_tok_raw.ptr) },
        .gqa_scratch_bind = .{ .buffer = scratch_buf, .offset = scratch_arena.offsetOf(gqa_scratch_raw.ptr) },
        .tree_token_ids_host = tree_token_ids_host,
        .tree_positions_host = tree_positions_host,
        .tree_ancestor_masks_host = tree_ancestor_masks_host,
        .tree_accepted_nodes_host = tree_accepted_nodes_host,
        .topk_host = topk_host,
        .tree_token_ids_bind = tree_token_ids_bind,
        .tree_positions_bind = tree_positions_bind,
        .tree_ancestor_masks_bind = tree_ancestor_masks_bind,
        .tree_accepted_nodes_bind = tree_accepted_nodes_bind,
        .topk_bind = topk_bind,
        .tree_k_base_off = tree_k_base_off,
        .tree_v_base_off = tree_v_base_off,
        .tree_kv_layer_stride = tree_kv_layer_stride,
        .gqa_tree_scratch_bind = gqa_tree_scratch_bind,
        .aux_concat_host = aux_concat_host,
        .aux_concat_bind = aux_concat_bind,
        .accepted_aux_host = accepted_aux_host,
        .accepted_aux_bind = accepted_aux_bind,
        .accepted_top_host = accepted_top_host,
        .accepted_top_bind = accepted_top_bind,
        .moe_ws = moe_ws,
        .layer_sched_hdr_base_off = layer_sched_hdr_base_off,
        .layer_sched_hdr_raw = layer_sched_hdr_raw,
        .router_trace_enabled = (router_trace_bytes > 0),
        .router_trace_base_off = router_trace_base_off,
        .router_trace_host = router_trace_host,
        .pred_topk_base_off = pred_topk_base_off,
        .pred_topk_layer_stride = pred_topk_layer_stride,
        .pred_topk_host = pred_topk_host,
        .dense_gate_host = dense_gate_host,
        .dense_up_host = dense_up_host,
        .dense_act_host = dense_act_host,
        .dense_gate_bind = dense_gate_bind,
        .dense_up_bind = dense_up_bind,
        .dense_act_bind = dense_act_bind,
        .total_layers_static_bytes = total_layers_static_bytes,
        .total_layers_non_expert_bytes = total_layers_non_expert_bytes,
        .single_expert_bytes = single_expert_bytes,
        .embed_row_alg_bytes = embed_row_alg_bytes,
        .global_head_bytes = global_head_bytes,
        .is_heterogeneous_moe = model_is_heterogeneous_moe,
        .expert_dtypes = expert_dtypes,
        .expert_bytes = expert_bytes,
        .expert_bytes_u32 = expert_bytes_u32,
        .cold_rt = cold_rt,
        .cold_expert_min_weight = @max(@as(f32, 0.0), options.cold_expert_min_weight),
        .hybrid_rt = null,
        .has_sme2_weights = has_sme2_weights,
        .has_pure_cpu_sme2_dense = false,
        .sme_router_mode = options.sme_router_mode,
        .sme_rt = null,
        .kv_retire_after_chunks = retire_after,
        .active_kv_chunks = active_kv_chunks,
        .num_retired_chunks = 0,
        .max_retired_per_layer = max_retired_per_layer,
        .kv_retire_events = 0,
        .active_kv_wired_bytes = total_kv_bytes,
        .retired_kv_wired_bytes = retired_kv_wired_bytes,
        .retired_kv_pool = retired_kv_pool,
        .active_tile_phys_ring = active_tile_phys_ring,
        .gpu_prefill_mode = options.gpu_prefill_mode,
        .wide_prefill_max_tokens = wide_prefill_max_tokens,
        .supports_wide_flash_attn = supports_wide_flash_attn,
        .compute_all_logits = options.compute_all_logits,
        .enable_prompt_tail_pruning = options.enable_prompt_tail_pruning,
        .canary_result = canary_result,
        .live_admission = live_admission,
        .aliased_scratch_saved_bytes = aliased_scratch_saved_bytes,
        .wp_token_ids_host = wp_token_ids_host,
        .wp_token_ids_bind = wp_token_ids_bind,
        .wp_x_host = wp_x_host,
        .wp_x_norm_host = wp_x_norm_host,
        .wp_q_host = wp_q_host,
        .wp_k_host = wp_k_host,
        .wp_v_host = wp_v_host,
        .wp_attn_out_host = wp_attn_out_host,
        .wp_proj_out_host = wp_proj_out_host,
        .wp_dense_gate_host = wp_dense_gate_host,
        .wp_dense_up_host = wp_dense_up_host,
        .wp_dense_act_host = wp_dense_act_host,
        .wp_x_bind = wp_x_bind,
        .wp_x_norm_bind = wp_x_norm_bind,
        .wp_q_bind = wp_q_bind,
        .wp_k_bind = wp_k_bind,
        .wp_v_bind = wp_v_bind,
        .wp_attn_out_bind = wp_attn_out_bind,
        .wp_proj_out_bind = wp_proj_out_bind,
        .wp_moe_ws = wp_moe_ws,
        .wp_dense_gate_bind = wp_dense_gate_bind,
        .wp_dense_up_bind = wp_dense_up_bind,
        .wp_dense_act_bind = wp_dense_act_bind,
        .chip_profile = resolved_chip_profile,
        .enable_g18_fusion = options.enable_g18_fusion,
        .g18_qkv_gemm_min_m = options.g18_qkv_gemm_min_m,
        .g18_swiglu_gemm_min_m = options.g18_swiglu_gemm_min_m,
        .qf_pipes = qf_pipes,
        .act_quant_policy = options.act_quant_policy,
        .qf_tile_region = qf_tile_region,
        .qf_tile_buf = qf_tile_buf,
        .qf_tile_bytes = qf_tile_bytes,
        .act_quant_region = act_quant_region,
        .act_quant_buf = act_quant_buf,
        .act_quant_bytes = act_quant_bytes,
        .embed_dequant_f32 = embed_dequant_f32,
        .chat_template = loaded_chat_template,
        .amf_header_crc32 = source.parsed().header.header_crc32,
        .amf_dir_crc32 = source.parsed().header.directory_crc32,
    };
}

// ---------------------------------------------------------------------------
// M6.5 C14 + R8 + R5: Multi-Slot Continuous Batching & PrefixCache Runtime
// ---------------------------------------------------------------------------
