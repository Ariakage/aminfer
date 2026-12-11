//! Core `GraphModel` struct, load options, telemetry stats, error sets, layer-weight structs, and `LoadedCpuMoeStore`.

const std = @import("std");
const metal = @import("../../bridge/metal.zig");
const expert = @import("../../expert/source.zig");
const page = @import("../../mem/page.zig");
const budget_mod = @import("../../mem/budget.zig");
const arena_mod = @import("../../mem/arena.zig");
const vision_cache_mod = @import("../../mem/vision_cache.zig");
const quant = @import("../../quant/spec.zig");
const imatrix_mod = @import("../../quant/imatrix.zig");
const amf = @import("../../format/amf.zig");
const dequant = @import("../../gpu/dequant.zig");
const quant_formats = @import("../../gpu/quant_formats.zig");
const attention = @import("../../gpu/attention.zig");
const moe = @import("../../gpu/moe.zig");
const hybrid = @import("../../gpu/hybrid.zig");
const lora_gpu = @import("../../gpu/lora_gpu.zig");
const chat_template_mod = @import("../chat_template.zig");
const sysinfo = @import("../../platform/sysinfo.zig");
const chip_profile_mod = @import("../../platform/chip_profile.zig");
const aio = @import("../../storage/aio.zig");
const cache_mod = @import("../../storage/cache.zig");
const ple_mod = @import("../../storage/ple.zig");
const sme = @import("../../cpu/sme.zig");
const accept_mod = @import("../../spec/accept.zig");
const qwen3 = @import("../qwen3.zig");
const lora = @import("../lora.zig");
const vision_mod = @import("../../gpu/vision.zig");
const vmstat = @import("../../platform/vmstat.zig");
const transport = @import("../../cluster/transport.zig");
const expert_parallel = @import("../../cluster/expert_parallel.zig");
const ink_gpu = @import("../../gpu/inkling2_hy4.zig");
const ink_ctrl = @import("../../cpu/inkling2_ctrl.zig");
const dflare_dfly = @import("../../spec/dflare_dfly.zig");
const loop_cd_mod = @import("../../spec/loop_cd.zig");
const tree_mod = @import("../../spec/tree.zig");
const predictor_mod = @import("../../ane/predictor.zig");
const xlp_mod = @import("xlp.zig");
const m82_rt = @import("../m82_runtime.zig");
const runtime_disk = @import("../../runtime/serial_disk_cache.zig");

const config_mod = @import("config.zig");
const loader_mod = @import("loader.zig");
const multimodal_lora_mod = @import("multimodal_lora.zig");
const exec_wide_mod = @import("exec_wide.zig");
const exec_core_mod = @import("exec_core.zig");
const hybrid_families_mod = @import("hybrid_families.zig");
const graph_predictor_mod = @import("predictor.zig");

pub const AnePolicy = graph_predictor_mod.AnePolicy;
pub const AneAutoGate = graph_predictor_mod.AneAutoGate;

const DsaIndexerMode = config_mod.DsaIndexerMode;
const AdapterProjKind = config_mod.AdapterProjKind;
const GraphConfig = config_mod.GraphConfig;
const amfToWeightDType = loader_mod.amfToWeightDType;
/// Maximum wired bytes per GPU weight shard (matches `qwen3.zig` to stay below
/// macOS single-`MTLBuffer` maxBufferLength on 24 GiB–512 GiB Apple Silicon).
pub const MAX_SHARD_BYTES: usize = 12 * 1024 * 1024 * 1024;
pub const MAX_ADAPTER_PROJS_PER_LAYER: usize = 7;

// ===========================================================================
// Section 3: Load Options, Errors & ADR-0019 Loop Isolation Telemetry
// ===========================================================================

pub const GraphLoadOptions = struct {
    max_seq_len: u32 = 2048,
    max_tree_nodes: u32 = 64,
    chunk_tokens: u32 = attention.DEFAULT_CHUNK_TOKENS,
    timeout_ms: u64 = 30_000,
    wired_budget_override: ?budget_mod.Budget = null,
    enable_feature_taps: bool = false,
    /// Capture EAGLE-3 3-layer `aux_layer_ids` hidden taps when `enable_feature_taps == true`
    /// (default `true` for EAGLE-3 parity). Set `false` for `MTP` / `DMTP` (`M9.20`) to skip
    /// 3 redundant `hc_mixer` dispatches and preserve `G18` deferred `HcPost` fusion on those
    /// boundaries while keeping `accepted_top_hc_bind` and `dflare_taps` / `dflare_ctx_hist`.
    enable_aux_taps: bool = true,
    aux_layer_ids: ?[3]u32 = null,
    /// Optional explicit PLE shard `.amf` paths (`C10`, `F_NOCACHE`).
    ple_paths: []const [:0]const u8 = &.{},
    /// Optional external `Step-LoRA` adapter `.amf` file (`W16`).
    loop_adapter_amf_path: ?[:0]const u8 = null,
    /// Optional runtime override for `LoopSchedule.max_loops` (`--max-loops`).
    max_loops_override: ?u32 = null,
    /// Opt-in approximate token-adaptive early exit (`--loop-early-exit`).
    enable_loop_early_exit: bool = false,
    early_exit_threshold: ?f32 = null,
    /// Cold-expert `ExpertSlotPool` slot count (`0` auto-sizes when cold experts exist).
    cold_slot_count: u32 = 0,
    /// M9.12 cold-expert media separation (ADR-0030): optional path to a
    /// dense-packed `.cold.amf` sidecar on fast media. When set, the loader
    /// validates its derived `coldmap-v1` manifest against the base file's
    /// identity (fail-closed on mismatch) and remaps each cold expert triple
    /// present in the sidecar onto its fd; absent triples fall back to the
    /// base file per-triple (graceful across `retag-cold` changes).
    cold_media_path: ?[:0]const u8 = null,
    /// Opt-in `C27` approximate cold-tail skipping threshold (`0.0` default = `100%` lossless;
    /// when `> 0.0`, skips only uncached NVMe-miss cold experts with normalized routing weight `< threshold`).
    cold_expert_min_weight: f32 = 0.0,
    /// Enable the `A2` ANE cross-layer expert predictor (ADR-0030): in-memory
    /// compiles the model's raw router gate weights at load time and feeds
    /// async NVMe cold-expert prefetch inside `execMoeFfn`'s cold path.
    /// `--no-ane-predictor` disables for A/B measurement.
    enable_ane_predictor: bool = true,
    /// Number of top-ranked delta-1 predicted cold experts admitted per layer by
    /// the `A2` ANE cross-layer predictor (`M9.13`, valid range `1..3`, default `2`).
    ane_admit_ranks: u32 = 2,
    /// `M9.13.1` (`A4`): runtime policy for `A2` ANE cross-layer prefetch (`auto`
    /// default = post-`commit()` async drain + deterministic hit-rate auto-bypass;
    /// `always` = force async ANE without auto-bypass; `off` = skip ANE compile).
    ane_policy: AnePolicy = .auto,
    /// Learned cross-layer expert predictor (ADR-0030 item 2 continuation):
    /// optional path to a trained `.xlp` artifact (per-layer-pair bottleneck
    /// MLPs). When present and valid, prefetch admission is driven by
    /// synchronous CPU inference at the post-RouteTopK rendezvous instead of
    /// the raw-linear ANE router bank, whose in-memory compilation is skipped
    /// (saving several hundred ms of load time). Invalid or dimension-
    /// mismatched artifacts fail the load — no silent fallback.
    xlp_path: ?[:0]const u8 = null,
    /// Async direct-I/O backend for cold-expert and PLE NVMe reads (`P1.2`).
    io_backend: aio.IoBackend = .auto,
    /// External wired RAM reserved for companion models (e.g. draft model) during
    /// full-ledger zero-swap auto-sizing (`P2.3`).
    external_wired_reserve_bytes: u64 = 0,
    ple_cache_pages: usize = ple_mod.DEFAULT_CACHE_PAGES,
    /// M6.5 R5: When `> 0`, keep at most `N` active `RGBA16Float` IOSurface KV chunks
    /// per full-context `GQA` / `QSA` layer and retire older completed chunks on GPU
    /// into group-64 `q8` (`RetiredKvQ8Pool`, `-46.875%` retired KV RAM). `0` disables retirement.
    kv_retire_q8_after_chunks: u32 = 0,

    // M6.8 Wide GPU Prefill, Tail Pruning, Scratch Aliasing, Canary & Live RAM (`ADR-0020`)
    /// GPU prefill backend (`wide` = 512–1024 tok wide prefill, default; `tree64` = legacy `<= 64` A/B baseline).
    gpu_prefill_mode: qwen3.GpuPrefillMode = .wide,
    /// Wide GPU prefill chunk capacity (`512` default; up to `attention.MAX_WIDE_PREFILL_TOKENS = 1024`).
    wide_prefill_chunk_tokens: u32 = 512,
    /// Run startup `.metallib` numerical canary once during load (`G16`).
    startup_canary: bool = true,
    /// When `true` (used by continuous-batching `aminfer serve`), keep `max_seq_len`
    /// intact for `GraphBatchRuntime` validation while allocating only `1` minimal
    /// single-request KV chunk per layer on the base model (saving unused IOSurfaces
    /// and wired RAM when all serving traffic executes through `GraphBatchRuntime`).
    continuous_batch_only: bool = false,
    /// Alias single-request wide-prefill scratch with `verifyTree` scratch via `WiredArena.allocAliasedPair` (`P0-B2`).
    alias_prefill_tree_scratch: bool = true,
    /// Opt-in strict live non-anonymous RAM admission (`--strict-live-ram`, `P1-B`).
    strict_live_ram: bool = false,
    /// Safety margin subtracted from live reclaimable RAM (`P1-B`, default 512 MiB).
    live_safety_margin_bytes: u64 = budget_mod.DEFAULT_LIVE_SAFETY_MARGIN_BYTES,
    /// Optional synthetic live zero-swap RAM override for deterministic tests.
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

    // M7 Multi-Mac Expert-Parallel Cluster (`X2`/`X3`, ADR-0003, ADR-0015)
    /// Optional connected `ExpertParallelCoordinator` for layers containing
    /// `.thunderbolt_peer` remote MoE experts (overlaps remote RPC with local eval).
    cluster_coordinator: ?*expert_parallel.ExpertParallelCoordinator = null,
    /// Optional explicit expert partition plan (defaults to `cluster_coordinator.config.plan` when non-null).
    cluster_plan: ?expert_parallel.ExpertPartitionPlan = null,

    // M7.8 Native Kernel Barrier Fusion (`G18`, ADR-0023 §1)
    /// Enable G18 kernel & barrier fusions (`has_residual_epilogue`, `ami_fused_residual_rmsnorm`,
    /// homogeneous `ami_fused_qkv_*`, and `ami_dense_gate_up_swiglu`). Set to `false` for A/B gating.
    enable_g18_fusion: bool = true,
    g18_qkv_gemm_min_m: u32 = 64,
    g18_swiglu_gemm_min_m: u32 = 32,

    // M7.8 Native Full Vision Tower (`W20`, `G22`, `C16`/`D5`, ADR-0023 §5)
    /// Explicit ViT + PatchMerger configuration override (`null` auto-detects embedded or sidecar `.amf`
    /// vision weights; if absent, defaults to the zero-overhead `initTextOnly` fast path).
    vision_config: ?vision_mod.VisionTowerConfig = null,
    /// Optional standalone `vision.amf` sidecar path packed by `--vision-sidecar` / `pack-vision` (`W20`).
    vision_amf_path: ?[:0]const u8 = null,
    /// Optional CoreML `.mlpackage` (`export-coreml --component vision-tower`) for `C16`/`D5` ANE offload.
    vision_coreml_path: ?[:0]const u8 = null,
    /// Placement policy (`auto`, `gpu`, `ane`) for `C16`/`D5` vision-tower execution.
    vision_placement: vision_mod.VisionPlacement = .auto,
    /// Default max unmerged patch budget when inferring `VisionTowerConfig` from `.amf`.
    vision_max_patches: u32 = 1024,
    /// Force the zero-overhead `VisionTowerRuntime.initTextOnly()` fast path even on multimodal `.amf` files.
    disable_vision_tower: bool = false,

    // M8.1 Multi-format Quantization (`G23`), Activation Quantization (`G24`), and ChatTemplate (`W24`)
    act_quant_policy: quant_formats.ActQuantPolicy = .none,
    amf_header_crc32: u32 = 0,
    amf_dir_crc32: u32 = 0,
    chat_template_json_path: ?[]const u8 = null,

    // M8.25 Zero-flush `Inkling 2` GPU controllers (`G29`) & loop-folded router trace (`W8`)
    /// Opt-in CPU SME2 controller path (`--sme2-controllers`) for parity testing; defaults to `false` (GPU zero-flush).
    use_sme2_controllers: bool = false,
    /// Enable zero-alloc per-step top-k router trace capture for `inkling2_loop` / `inkling2` (`--dump-router-trace`).
    enable_router_trace: bool = false,
    /// Enable zero-alloc per-step per-layer MoE router-input (`x_norm` row 0) capture
    /// for `qwen4`/non-`M82` hybrids (`bench-a2` cross-layer predictor validation).
    /// Offline harness feature only — adds one small GPU copy per MoE layer per step.
    enable_hidden_capture: bool = false,

    // M9.1 (`D15` `DFlash` target taps on pure `GraphModel`, e.g., `mimo_v2` 5-tap `[0,11,23,35,47]`)
    /// Optional explicit 0-indexed target layer IDs (up to `dflare_dfly.MAX_TARGET_TAPS = 8`)
    /// captured into a wired `GpuContextHistory` ring for `DFlareProposer` (`arch = dflash`).
    /// When `null` on `mimo_v2`, automatically selects canonical 5-tap indices.
    dflare_target_layers: ?[]const u16 = null,
    /// Force-enable `DFlash` target tap capture on non-`mimo_v2` `GraphModel` runs.
    enable_dflare_taps: bool = false,
    /// Circular `GpuContextHistory` ring capacity in tokens (clamped to `max_seq_len`).
    dflare_ctx_hist_cap: u32 = 2048,

    // M9.20.1 (`B5` / `C34`): `.amf` payload CRC-32 control & parallel `F_NOCACHE` load tuning
    /// Verify per-blob `.amf` CRC-32 IEEE checksums during startup weight loading.
    /// Defaults to `true` (fail-closed on payload corruption); `-V` / `--no-verify-crc`
    /// sets `false` while keeping header/directory CRCs enforced in `AmfFile.open`.
    verify_crcs: bool = true,
    /// Optional reader thread count override for parallel `F_NOCACHE` blob loading (`0` = auto).
    load_workers: u32 = 0,
    /// Optional contiguous `F_NOCACHE` `pread` coalescing cap in bytes (`0` = default).
    load_coalesce_bytes: usize = 0,

    // M9.23 (`R11` Part B, ADR-0033): Startup-preallocated visual embedding LRU cache
    /// Target wired slab size in MiB for `VisionEmbedCache` (`32` default; non-zero clamps to
    /// `16..64 MiB` and remaining wired/live-RAM headroom; `0` disables cleanly with zero RAM).
    vision_embed_cache_mib: u32 = 32,
};

pub const M7Stats = struct {
    encoder_layer_dispatches_prefill: u64 = 0,
    encoder_layer_dispatches_decode: u64 = 0,
    decoder_layer_dispatches_prefill: u64 = 0,
    decoder_layer_dispatches_decode: u64 = 0,
    csa2_kv_writes: u64 = 0,
    csa2_summary_updates: u64 = 0,
    csa2_index_dispatches: u64 = 0,
    csa2_attn_dispatches: u64 = 0,
    engram_lookups: u64 = 0,
    cluster_dispatches: u64 = 0,
    cluster_local_assignments: u64 = 0,
    cluster_remote_assignments: u64 = 0,
    cluster_bytes_transferred: u64 = 0,
    cluster_remote_rpc_ns: u64 = 0,
};

/// Zero-allocation per-phase decode timing counters stored directly on
/// `GraphModel` (`M9.13`). Reset explicitly via `GraphModel.resetDecodePhaseTimings`.
pub const DecodePhaseTimings = struct {
    flush_frame_ns: u64 = 0,
    flush_frame_count: u64 = 0,
    prepare_ple_ns: u64 = 0,
    prepare_ple_count: u64 = 0,
    acquire_cold_ns: u64 = 0,
    acquire_cold_count: u64 = 0,
    drain_ane_ns: u64 = 0,
    drain_ane_count: u64 = 0,
    /// `M9.13.1`: subset of `drain_ane_count` executed overlapped after `f.commit()`
    /// (while GPU runs concurrently) or via non-blocking `tryPollAsync`.
    drain_ane_overlapped_count: u64 = 0,
    /// `M9.13.1`: drains completed immediately via non-blocking `tryPollAsync` (0 futex wait).
    drain_ane_poll_hits: u64 = 0,
    /// `M9.13.1`: decode cold-MoE layers where ANE prediction was submitted vs skipped by auto-bypass.
    ane_active_layers: u64 = 0,
    ane_bypass_layers: u64 = 0,
    ane_bypass_transitions: u64 = 0,
    early_ple_frame_commits: u64 = 0,
    /// `M9.15` (`G31`/`C5`): cold-MoE layers executed via two-stage async overlap
    /// (Stage-1 resident GPU work concurrent with Stage-2 NVMe miss/inflight wait).
    two_stage_moe_overlaps: u64 = 0,
    /// `M9.15`: cumulative CPU wait time inside `finishAcquireLayerBatch` during
    /// two-stage overlap (overlapped with in-flight Stage-1 GPU execution).
    two_stage_moe_wait_ns: u64 = 0,

    pub fn flushFrameUs(self: DecodePhaseTimings) f64 {
        return @as(f64, @floatFromInt(self.flush_frame_ns)) / 1000.0;
    }

    pub fn preparePleUs(self: DecodePhaseTimings) f64 {
        return @as(f64, @floatFromInt(self.prepare_ple_ns)) / 1000.0;
    }

    pub fn acquireColdUs(self: DecodePhaseTimings) f64 {
        return @as(f64, @floatFromInt(self.acquire_cold_ns)) / 1000.0;
    }

    pub fn drainAneUs(self: DecodePhaseTimings) f64 {
        return @as(f64, @floatFromInt(self.drain_ane_ns)) / 1000.0;
    }

    pub fn twoStageMoeWaitUs(self: DecodePhaseTimings) f64 {
        return @as(f64, @floatFromInt(self.two_stage_moe_wait_ns)) / 1000.0;
    }
};

pub const LoopIsolationStats = struct {
    total_loop_steps: u64 = 0,
    early_exit_tokens: u64 = 0,
    /// Isolation #1 (GDN R6/G8): scratch evaluations on `r < R-1` and final commits on `r == R-1`.
    gdn_scratch_evals: u64 = 0,
    gdn_final_commits: u64 = 0,
    /// Isolation #2 (PLE C10): `r = 0` fills vs `r >= 1` zero-NVMe-read scratch reuses.
    ple_r0_fills: u64 = 0,
    ple_r_ge1_reuses: u64 = 0,
    ple_r_ge1_nvme_reads: u64 = 0,
    /// Isolation #3 (QSA G9): `r = 0` block-index dispatches vs `r >= 1` index reuses.
    qsa_index_computes: u64 = 0,
    qsa_index_reuses: u64 = 0,
    /// Isolation #4 (MoE G7/C5): `r >= 1` pinned-only routing masks & cold stalls on `r >= 1`.
    moe_r_ge1_pinned_routes: u64 = 0,
    moe_r_ge1_cold_stalls: u64 = 0,
    /// W16 Step-LoRA: `r = 0` zero-alpha skips vs active SME2 evaluations & C13 bus deferrals.
    steplora_zero_alpha_skips: u64 = 0,
    steplora_active_evals: u64 = 0,
    steplora_c13_defers: u64 = 0,
};

pub const GraphLoadError = error{
    MissingTensor,
    TensorShapeMismatch,
    UnsupportedDType,
    UnsupportedOperatorAxis,
    UnsupportedRopeScaling,
    InvalidJson,
    InvalidConfig,
    NonZeroLoopZeroAlpha,
    BudgetExceeded,
    TooManyWeightShards,
    Overflow,
    OutOfMemory,
    // M9.12 cold-media sidecar validation failures (ADR-0030), fail-closed.
    ColdmapOpenFailed,
    ColdmapTooLarge,
    ColdmapInvalid,
    ColdMediaMismatch,
} || amf.ParseError || amf.IoError || metal.Error || sysinfo.Error || vmstat.Error ||
    budget_mod.PlanError || dequant.InitError || dequant.CanaryError ||
    quant_formats.InitError || quant_formats.ShapeError ||
    page.ShareError || expert.NvmeExpert.InitError || expert.PeerExpert.InitError ||
    expert_parallel.PlanError || expert_parallel.ClusterError ||
    arena_mod.WiredArena.InitError || arena_mod.WiredArena.AllocError || hybrid.ArenaError || hybrid.HybridKvRing.InitError ||
    attention.RetiredKvQ8PoolError ||
    moe.WorkspaceError || ple_mod.Error || sme.WiredScratchError || vision_mod.Error ||
    cache_mod.PoolError || cache_mod.CacheError || aio.EcorePoolError ||
    predictor_mod.AneExpertPredictor.Error || xlp_mod.XlpError ||
    ink_gpu.EncodeError || ink_gpu.ArenaError || ink_gpu.DeinterleaveError || ink_ctrl.Error ||
    vision_cache_mod.Error;

pub const GraphStepError = error{
    SequenceFull,
    TokenOutOfRange,
    TreeNotEnabled,
    TreeTooLarge,
    InvalidTree,
    NodeOutOfRange,
    InvalidBatchSize,
    InvalidLoopStep,
    Overflow,
    InvalidArgument,
    IoFailed,
} || metal.Error || dequant.EncodeError || moe.EncodeError ||
    hybrid.EncodeError || hybrid.ArenaError || ple_mod.Error ||
    attention.RetiredKvQ8PoolError || expert_parallel.ClusterError ||
    sme.Error || cache_mod.CacheError || accept_mod.VerifyError ||
    predictor_mod.AneExpertPredictor.Error ||
    ink_gpu.EncodeError || ink_gpu.ArenaError || quant_formats.ShapeError || lora_gpu.EncodeError;

// ===========================================================================
// Section 4: Internal Layer & Runtime Structures
// ===========================================================================

pub const WeightShard = struct {
    arena: arena_mod.WiredArena,
    buffer: metal.Buffer,
};

pub const VisionPatchEmbedWeights = struct {
    weight: metal.BufferBinding,
    dtype: quant.FloatDType,
    bias: ?metal.BufferBinding = null,
    pos_embed: ?metal.BufferBinding = null,
    class_embed: ?metal.BufferBinding = null,
    cls_pos_embed: ?metal.BufferBinding = null,
    pre_norm: ?vision_mod.VisionNormWeight = null,
    in_dim: u32,
};

pub const GraphVisionState = struct {
    runtime: vision_mod.VisionTowerRuntime = vision_mod.VisionTowerRuntime.initTextOnly(),
    blocks: []vision_mod.VisionBlockWeights = &.{},
    merger: ?vision_mod.VisionMergerWeights = null,
    patch_embed: ?VisionPatchEmbedWeights = null,
    sidecar_arena: ?arena_mod.WiredArena = null,
    sidecar_buf: ?metal.Buffer = null,
    /// Preallocated aliased-embedding stage buffer (`M4`, allocated at vision init time
    /// so steady-state `prefillMultimodal` performs zero request-path `mmap`/`mlock`).
    stage_arena: ?arena_mod.WiredArena = null,
    stage_buf: ?metal.Buffer = null,
    stage_bytes: usize = 0,
    ane_offload: ?vision_mod.VisionAneOffload = null,
    ane_calibration: ?vision_mod.VisionAneCalibration = null,
    aliased_saved_bytes: usize = 0,
    scratch_bytes: usize = 0,
    tr_scratch_bytes: usize = 0,
    is_sidecar: bool = false,

    pub fn hasLoadedWeights(self: *const GraphVisionState) bool {
        return self.runtime.isActive() and
            self.patch_embed != null and
            self.merger != null and
            self.blocks.len == self.runtime.config.num_layers;
    }

    pub fn deinit(self: *GraphVisionState, allocator: std.mem.Allocator, compute: metal.Compute) void {
        if (self.stage_buf != null or self.sidecar_buf != null) {
            compute.waitIdleBestEffort();
        }
        if (self.ane_offload) |*offload| {
            offload.deinit();
            self.ane_offload = null;
        }
        self.ane_calibration = null;
        self.runtime.deinit();
        if (self.blocks.len > 0) {
            allocator.free(self.blocks);
            self.blocks = &.{};
        }
        self.merger = null;
        self.patch_embed = null;
        if (self.stage_buf) |buf| {
            compute.removeResident(&.{buf}) catch |err| {
                std.debug.panic("removeResident(vision_stage) failed in GraphModel.deinit: {}", .{err});
            };
            buf.close();
            self.stage_buf = null;
        }
        if (self.stage_arena) |*sa| {
            sa.deinit();
            self.stage_arena = null;
        }
        self.stage_bytes = 0;
        if (self.sidecar_buf) |buf| {
            compute.removeResident(&.{buf}) catch |err| {
                std.debug.panic("removeResident(vision_sidecar) failed in GraphModel.deinit: {}", .{err});
            };
            buf.close();
            self.sidecar_buf = null;
        }
        if (self.sidecar_arena) |*sa| {
            sa.deinit();
            self.sidecar_arena = null;
        }
    }
};

pub const GrLayerWeights = struct {
    read_gate: metal.BufferBinding,
    write_gate: metal.BufferBinding,
    decay_gate: metal.BufferBinding,
    dtype: quant.FloatDType,
};

pub const MhcLayerWeights = struct {
    h_pre_bind: metal.BufferBinding,
    h_post_bind: metal.BufferBinding,
    h_res_bind: metal.BufferBinding,
};

pub const MhcSinkhornSublayerWeights = struct {
    fn_w: metal.BufferBinding,
    fn_dtype: hybrid.ScalarDType,
    base_f32: metal.BufferBinding,
    scale_f32: metal.BufferBinding,
};

pub const MhcSinkhornLayerWeights = struct {
    attn: MhcSinkhornSublayerWeights,
    ffn: MhcSinkhornSublayerWeights,
};

pub const G27DsaScratchBindings = struct {
    q_idx_bind: metal.BufferBinding = undefined,
    k_idx_raw_bind: metal.BufferBinding = undefined,
    k_idx_bind: metal.BufferBinding = undefined,
    idx_weights_bind: metal.BufferBinding = undefined,
    idx_gate_bind: metal.BufferBinding = undefined,
};

pub const G27KdaScratchBindings = struct {
    b_raw_bind: metal.BufferBinding = undefined,
    f_mid_bind: metal.BufferBinding = undefined,
    f_raw_bind: metal.BufferBinding = undefined,
    g_mid_bind: metal.BufferBinding = undefined,
    g_out_bind: metal.BufferBinding = undefined,
    beta_out_bind: metal.BufferBinding = undefined,
    fused_qkvbfg_out_bind: metal.BufferBinding = undefined,
};

pub const KdaLayerWeights = struct {
    kda_idx: u32,
    lora_rank: u32,
    no_kda_lora: bool = false,
    q_proj: qwen3.LinearBinding,
    k_proj: qwen3.LinearBinding,
    v_proj: qwen3.LinearBinding,
    b_proj: qwen3.LinearBinding,
    f_a_proj: qwen3.LinearBinding,
    f_b_proj: qwen3.LinearBinding,
    g_a_proj: qwen3.LinearBinding,
    g_b_proj: qwen3.LinearBinding,
    /// Present when `no_kda_lora == true` (`Ling-3.1` `bailing_hybrid` dense `f_proj` & `g_proj`).
    f_proj: ?qwen3.LinearBinding = null,
    g_proj: ?qwen3.LinearBinding = null,
    o_proj: qwen3.LinearBinding,
    fused_qkvbfg_a_proj: ?qwen3.LinearBinding = null,
    q_conv_w: ?metal.BufferBinding = null,
    k_conv_w: ?metal.BufferBinding = null,
    v_conv_w: ?metal.BufferBinding = null,
    conv_w_dtype: hybrid.ScalarDType = .f32,
    conv_k: u32 = 0,
    a_log: metal.BufferBinding,
    a_log_dtype: hybrid.ScalarDType = .f32,
    dt_bias: metal.BufferBinding,
    dt_bias_dtype: hybrid.ScalarDType = .f32,
    o_norm: ?qwen3.NormBinding = null,
    // Per-layer scratch offsets for tree commit (`k_tree`, `v_tree`, `g_tree` [M,qkv_dim] f32, `beta_tree` [M,H] f32, raw QKV).
    tree_k_off: u64 = 0,
    tree_v_off: u64 = 0,
    tree_g_off: u64 = 0,
    tree_beta_off: u64 = 0,
    tree_q_raw_off: u64 = 0,
    tree_k_raw_off: u64 = 0,
    tree_v_raw_off: u64 = 0,
    conv_state_off: u64 = 0,
    conv_state_tmp_off: u64 = 0,
};

pub const MlaDsaLayerWeights = struct {
    mla_idx: u32,
    indexer_mode: DsaIndexerMode,
    full_idx_slot: u32,
    q_a_proj: qwen3.LinearBinding,
    q_a_norm: qwen3.NormBinding,
    q_b_proj: qwen3.LinearBinding,
    kv_a_proj: qwen3.LinearBinding,
    kv_a_norm: qwen3.NormBinding,
    kv_b_proj: qwen3.LinearBinding,
    /// Optional `BailingMoeV3MultiLatentAttention` output gate (`layers.{L}.self_attn.g_proj`).
    g_proj: ?qwen3.LinearBinding = null,
    g_proj_head_wise: bool = true,
    o_proj: qwen3.LinearBinding,
    w_uk_t_heads: []qwen3.LinearBinding = &.{},
    w_uv_heads: []qwen3.LinearBinding = &.{},
    // Present ONLY when `indexer_mode == .full`; strictly `null` on `"shared"` layers (0 indexer dispatches!).
    idx_wq_b: ?qwen3.LinearBinding = null,
    idx_wk: ?qwen3.LinearBinding = null,
    idx_k_norm_w: ?metal.BufferBinding = null,
    idx_k_norm_w_dtype: hybrid.ScalarDType = .bf16,
    idx_k_norm_b: ?metal.BufferBinding = null,
    idx_k_norm_b_dtype: hybrid.ScalarDType = .bf16,
    idx_weights_proj: ?qwen3.LinearBinding = null,
    idx_kpool_gate: ?qwen3.LinearBinding = null,
    idx_kpool_ape: ?metal.BufferBinding = null,
    idx_kpool_ape_dtype: hybrid.ScalarDType = .bf16,
    // Uncommitted tree-verification KV + indexer K/gate staging offsets.
    tree_latent_off: u64 = 0,
    tree_rope_off: u64 = 0,
    tree_idx_k_off: u64 = 0,
    tree_idx_gate_off: u64 = 0,
};

pub const CedBridgeWeights = struct {
    norm: qwen3.NormBinding,
    global_kv_a_proj: qwen3.LinearBinding,
    global_kv_norm: qwen3.NormBinding,
};

pub const MlaScratchBindings = struct {
    q_a_bind: metal.BufferBinding = undefined,
    q_a_norm_bind: metal.BufferBinding = undefined,
    q_full_bind: metal.BufferBinding = undefined,
    q_nope_bind: metal.BufferBinding = undefined,
    q_pe_bind: metal.BufferBinding = undefined,
    q_pe_host: []f16 = &.{},
    kv_a_bind: metal.BufferBinding = undefined,
    latent_raw_bind: metal.BufferBinding = undefined,
    latent_norm_bind: metal.BufferBinding = undefined,
    rope_raw_bind: metal.BufferBinding = undefined,
    rope_rot_bind: metal.BufferBinding = undefined,
    rope_rot_host: []f16 = &.{},
    head_in_bind: metal.BufferBinding = undefined,
    head_out_bind: metal.BufferBinding = undefined,
    attn_latent_bind: metal.BufferBinding = undefined,
    mla_gate_bind: metal.BufferBinding = undefined,
};

pub const MlaCsa2LayerWeights = struct {
    mode: hybrid.Csa2Mode,
    mla_idx: u32,
    shared_kv_owner: u32,
    kv_owner_layer: usize,
    index_owner_layer: usize,
    q_a_proj: qwen3.LinearBinding,
    q_a_norm: qwen3.NormBinding,
    q_b_proj: qwen3.LinearBinding,
    kv_a_proj: qwen3.LinearBinding,
    kv_a_norm: qwen3.NormBinding,
    o_proj: qwen3.LinearBinding,
    csa2_idx_proj: ?qwen3.LinearBinding = null,
    /// Per-head absorbed K projection `W_UK^T` (`[n_heads]`, each `[kv_lora_rank, qk_nope_head_dim]` `f16`).
    w_uk_t_heads: []qwen3.LinearBinding = &.{},
    /// Per-head absorbed V projection `W_UV` (`[n_heads]`, each `[v_head_dim, kv_lora_rank]` `f16`).
    w_uv_heads: []qwen3.LinearBinding = &.{},
    /// Per-layer CSA2 index buffer (non-null for `Full` and `Reindex`; `Reuse` aliases `index_owner_layer`).
    index_buf: ?hybrid.Csa2IndexBuffer = null,
    wp_index_buf: ?hybrid.Csa2IndexBuffer = null,
    /// Tree-verification uncommitted KV scratch offsets (`Full` layers only).
    tree_latent_off: u64 = 0,
    tree_rope_off: u64 = 0,
};

pub const GdnLayerWeights = struct {
    gdn_idx: u32,
    q_proj: qwen3.LinearBinding,
    k_proj: qwen3.LinearBinding,
    v_proj: qwen3.LinearBinding,
    g_proj: qwen3.LinearBinding,
    o_proj: qwen3.LinearBinding,
    a_proj: metal.BufferBinding,
    b_proj: metal.BufferBinding,
    ab_dtype: quant.FloatDType,
    a_log: metal.BufferBinding,
    dt_bias: metal.BufferBinding,
    conv1d_w: ?metal.BufferBinding,
    conv_k: u32,
    out_norm: ?qwen3.NormBinding,
    // Per-layer scratch offsets for tree commit (`k_tree`, `v_tree`, `g_tree`, `beta_tree`, raw QKV).
    tree_k_off: u64,
    tree_v_off: u64,
    tree_g_off: u64,
    tree_beta_off: u64,
    tree_q_raw_off: u64,
    tree_q_raw_host: []f16,
    tree_k_raw_off: u64,
    tree_v_raw_off: u64,
    conv_state_off: u64,
    conv_state_tmp_off: u64,
    // M6.8 wide-prefill per-layer `r = 0` loop-isolation scratch offsets (active when `wide_enabled and R > 1`).
    wp_k_off: u64 = 0,
    wp_v_off: u64 = 0,
    wp_g_off: u64 = 0,
    wp_beta_off: u64 = 0,
    wp_q_raw_off: u64 = 0,
};

pub const Qwen4HcSublayerWeights = struct {
    hc_norm: qwen3.NormBinding,
    in_mix_dn: qwen3.LinearBinding,
    in_mix_up: qwen3.LinearBinding,
    blk_inj: ?qwen3.LinearBinding = null,
};

pub const Qwen4HcLayerWeights = struct {
    attn: Qwen4HcSublayerWeights,
    mlp: Qwen4HcSublayerWeights,
};

pub const Qwen4HcScratchBindings = struct {
    stream_bind: metal.BufferBinding = undefined,
    stream_host: []f16 = &.{},
    stream_alt_bind: metal.BufferBinding = undefined,
    stream_alt_host: []f16 = &.{},
    normed_bind: metal.BufferBinding = undefined,
    lowrank_u_bind: metal.BufferBinding = undefined,
    wmix_bind: metal.BufferBinding = undefined,
    inj_raw_bind: metal.BufferBinding = undefined,
    inj_f32_bind: metal.BufferBinding = undefined,
    inj_f32_alt_bind: metal.BufferBinding = undefined,
    /// `M9.15` (`G31`) ping-pong parity (`0` = primary, `1` = alt) and deferred
    /// post-sublayer injection state so `HcPost` fuses race-free into the next `HcPre`.
    stream_parity: u1 = 0,
    inj_parity: u1 = 0,
    pending_post: bool = false,
    pending_sub_out: metal.BufferBinding = undefined,

    pub inline fn activeStreamBind(self: *const Qwen4HcScratchBindings) metal.BufferBinding {
        return if (self.stream_parity == 0) self.stream_bind else self.stream_alt_bind;
    }

    pub inline fn altStreamBind(self: *const Qwen4HcScratchBindings) metal.BufferBinding {
        return if (self.stream_parity == 0) self.stream_alt_bind else self.stream_bind;
    }

    pub inline fn activeStreamHost(self: *const Qwen4HcScratchBindings) []f16 {
        return if (self.stream_parity == 0) self.stream_host else self.stream_alt_host;
    }

    pub inline fn activeInjBind(self: *const Qwen4HcScratchBindings) metal.BufferBinding {
        return if (self.inj_parity == 0) self.inj_f32_bind else self.inj_f32_alt_bind;
    }

    pub inline fn altInjBind(self: *const Qwen4HcScratchBindings) metal.BufferBinding {
        return if (self.inj_parity == 0) self.inj_f32_alt_bind else self.inj_f32_bind;
    }
};

pub const Qwen4PleLayerWeights = struct {
    key_proj: qwen3.LinearBinding,
    value_proj: qwen3.LinearBinding,
    norm_key: qwen3.NormBinding,
    norm_query: qwen3.NormBinding,
    norm_conv: qwen3.NormBinding,
    conv1d_w: metal.BufferBinding,
    conv1d_dtype: hybrid.ScalarDType,
    conv_k: u32,
    dilation: u32,
    state_len: u32,
    layer_mult: [ple_mod.PLE_MAX_NGRAM_SIZE]u64 = @splat(0),
    mult_len: usize = 0,
    ngram_offsets: [ple_mod.PLE_MAX_NGRAM_HEADS]u64 = @splat(0),
    ngram_vocabs: [ple_mod.PLE_MAX_NGRAM_HEADS]u64 = @splat(0),
    num_heads: usize = 0,
    ple_in_dim: u32 = 0,
    conv_state_off: u64 = 0,
    tree_gv_norm_off: u64 = 0,
};

pub const Qwen4PleScratchBindings = struct {
    emb_bind: metal.BufferBinding = undefined,
    emb_host: []f16 = &.{},
    k_raw_bind: metal.BufferBinding = undefined,
    val_bind: metal.BufferBinding = undefined,
    gv_bind: metal.BufferBinding = undefined,
    gv_norm_bind: metal.BufferBinding = undefined,
};

pub const DsV41CompressorWeights = struct {
    norm: qwen3.NormBinding,
    wgate: qwen3.LinearBinding,
    wkv: qwen3.LinearBinding,
    /// True when `wkv.k == kv_dim` (synth compact), false when `wkv.k == H` (real-HF).
    input_is_kv: bool,
    kv_state_off: u64 = 0,
    score_state_off: u64 = 0,
    tree_kv_in_off: u64 = 0,
    tree_gate_in_off: u64 = 0,
};

pub const DsV41IndexerWeights = struct {
    wk: qwen3.LinearBinding,
    wq_b: qwen3.LinearBinding,
    k_norm: qwen3.NormBinding,
    weights_proj: qwen3.LinearBinding,
    idx_n_heads: u32,
    idx_head_dim: u32,
};

pub const DsV41AttnLayerWeights = struct {
    ds_idx: u32,
    kv_owner_layer: usize,
    index_owner_layer: usize,
    owns_kv: bool,
    wq_a: qwen3.LinearBinding,
    q_norm: qwen3.NormBinding,
    wq_b: qwen3.LinearBinding,
    wkv: ?qwen3.LinearBinding = null,
    kv_norm: ?qwen3.NormBinding = null,
    wo_a: qwen3.LinearBinding,
    /// When real-HF grouped layout (`wo_a.n == o_groups * o_lora_rank` and
    /// `wo_a.k == (n_heads / o_groups) * v_head_dim` and `wo_b.k == o_groups * o_lora_rank`),
    /// holds `o_groups` zero-copy row-sliced linear bindings into `wo_a`.
    wo_a_groups: []qwen3.LinearBinding = &.{},
    wo_b: qwen3.LinearBinding,
    attn_sink: ?metal.BufferBinding = null,
    compressor: ?DsV41CompressorWeights = null,
    indexer: ?DsV41IndexerWeights = null,
    compress_ratio: u32 = 0,
    kv_dim: u32,
    kv_norm_dim: u32,
    q_head_dim: u32,
    v_head_dim: u32,
    nope_dim: u32,
    rope_dim: u32,
    window_size: u32,
    o_groups: u32,
    o_lora_rank: u32,
    apply_inv_rope: bool,
    window_kv_cache_off: u64 = 0,
    compress_kv_cache_off: u64 = 0,
    max_comp_len: u32 = 0,
    index_k_cache_off: u64 = 0,
    tree_kv_off: u64 = 0,
    tree_comp_out_off: u64 = 0,
    tree_idx_k_off: u64 = 0,
};

pub const DsV41AttnScratchBindings = struct {
    q_a_bind: metal.BufferBinding = undefined,
    q_a_norm_bind: metal.BufferBinding = undefined,
    q_full_bind: metal.BufferBinding = undefined,
    kv_raw_bind: metal.BufferBinding = undefined,
    kv_norm_bind: metal.BufferBinding = undefined,
    comp_kv_in_bind: metal.BufferBinding = undefined,
    comp_gate_in_bind: metal.BufferBinding = undefined,
    comp_out_bind: metal.BufferBinding = undefined,
    idx_q_bind: metal.BufferBinding = undefined,
    idx_k_bind: metal.BufferBinding = undefined,
    idx_weights_bind: metal.BufferBinding = undefined,
    idx_topk_bind: metal.BufferBinding = undefined,
    idx_scores_bind: metal.BufferBinding = undefined,
    idx_cand_mask_bind: metal.BufferBinding = undefined,
    attn_out_bind: metal.BufferBinding = undefined,
    wo_mid_bind: metal.BufferBinding = undefined,
    wo_group_in_bind: metal.BufferBinding = undefined,
    wo_group_out_bind: metal.BufferBinding = undefined,
};

pub const DsV41EngramLayerWeights = struct {
    wkv: qwen3.LinearBinding,
    q_weight: metal.BufferBinding,
    k_weight: metal.BufferBinding,
    qk_dtype: hybrid.ScalarDType,
    k_dim: u32,
    emb_dim: u32,
    wkv_out_dim: u32,
};

pub const QsaLayerWeights = struct {
    qsa_idx: u32,
    q_proj: qwen3.LinearBinding,
    k_proj: qwen3.LinearBinding,
    v_proj: qwen3.LinearBinding,
    o_proj: qwen3.LinearBinding,
    /// Optional `Qwen3.8-Flash-Next` (`qwen4_exp`) QSA sigmoid output gate (`q_gate_proj`).
    q_gate_proj: ?qwen3.LinearBinding = null,
    /// Optional `Qwen3.8-Flash-Next` real-HF QSA indexer (`layers.{L}.attn.idx.*`).
    real_idx_qk_proj: ?qwen3.LinearBinding = null,
    real_idx_q_norm: ?qwen3.NormBinding = null,
    real_idx_k_norm: ?qwen3.NormBinding = null,
    idx_n_heads: u32 = 0,
    idx_head_dim: u32 = 0,
    idx_compress_ratio: u32 = 4,
    idx_block_topk: u32 = 8,
    idx_raw_k_cache_off: u64 = 0,
    idx_pooled_k_cache_off: u64 = 0,
    idx_tree_raw_k_off: u64 = 0,
    q_norm: ?metal.BufferBinding,
    k_norm: ?metal.BufferBinding,
    qk_norm_dtype: quant.FloatDType,
    kv_ring: hybrid.HybridKvRing,
    index_buf: hybrid.QsaIndexBuffer,
    wp_index_buf: ?hybrid.QsaIndexBuffer = null,
    block_keys_off: u64,
    max_blocks: u32,
    tree_k_off: u64,
    tree_v_off: u64,
    // M6.8 wide-prefill circular-SWA `r = 0` K/V staging (active when `wide_enabled and ring_capacity > 0 and R > 1`).
    wp_k_off: u64 = 0,
    wp_v_off: u64 = 0,
    // M6.5 R5 retired q8 KV tier (active when `supports_retire_q8 == true`)
    supports_retire_q8: bool = false,
    full_tile_table_off: u64 = 0,
    full_tile_table_host: []attention.KvTilePair = &.{},
    retired_ids_binding: metal.BufferBinding = undefined,
    retired_ids_host: []u32 = &.{},
};

pub const GqaLayerWeights = struct {
    gqa_idx: u32,
    q_proj: qwen3.LinearBinding,
    k_proj: qwen3.LinearBinding,
    v_proj: qwen3.LinearBinding,
    o_proj: qwen3.LinearBinding,
    /// Optional `qwen3_5` `attn_output_gate` (`layers.{L}.self_attn.q_gate_proj`).
    q_gate_proj: ?qwen3.LinearBinding = null,
    q_norm: ?metal.BufferBinding,
    k_norm: ?metal.BufferBinding,
    qk_norm_dtype: quant.FloatDType,
    /// Optional `layers.{L}.self_attn.sink_bias` (`[num_q_heads]`).
    sink_bias: ?metal.BufferBinding = null,
    sink_bias_dtype: hybrid.ScalarDType = .bf16,
    k_head_dim: u32,
    v_head_dim: u32,
    rotary_dim: u32,
    kv_tiles_binding: metal.BufferBinding,
    kv_tiles_host: []attention.KvTilePair = &.{},
    retired_ids_binding: metal.BufferBinding = undefined,
    retired_ids_host: []u32 = &.{},
    kv_tile_start: usize,
    tree_k_off: u64,
    tree_v_off: u64,
};

pub const SwaLayerWeights = struct {
    swa_idx: u32,
    q_proj: qwen3.LinearBinding,
    k_proj: qwen3.LinearBinding,
    v_proj: qwen3.LinearBinding,
    o_proj: qwen3.LinearBinding,
    q_norm: ?metal.BufferBinding,
    k_norm: ?metal.BufferBinding,
    qk_norm_dtype: quant.FloatDType,
    sink_bias: ?metal.BufferBinding = null,
    sink_bias_dtype: hybrid.ScalarDType = .bf16,
    num_q_heads: u32,
    num_kv_heads: u32,
    k_head_dim: u32,
    v_head_dim: u32,
    rotary_dim: u32,
    rope_theta: f32,
    kv_ring: hybrid.HybridKvRing,
    tree_k_off: u64,
    tree_v_off: u64,
    wp_k_off: u64 = 0,
    wp_v_off: u64 = 0,
};

pub const LayerAttention = union(enum) {
    gqa: GqaLayerWeights,
    gdn: GdnLayerWeights,
    qsa: QsaLayerWeights,
    swa: SwaLayerWeights,
    mla_csa2: MlaCsa2LayerWeights,
    kda: KdaLayerWeights,
    mla_dsa: MlaDsaLayerWeights,
    ds_v41_mla: DsV41AttnLayerWeights,
};

pub const GraphLayerWeights = struct {
    shard_idx: u16,
    input_layernorm: qwen3.NormBinding,
    post_attention_layernorm: qwen3.NormBinding,
    has_input_layernorm: bool = true,
    has_post_attention_layernorm: bool = true,
    gr: ?GrLayerWeights = null,
    qwen4_hc: ?Qwen4HcLayerWeights = null,
    qwen4_ple: ?Qwen4PleLayerWeights = null,
    ds_engram: ?DsV41EngramLayerWeights = null,
    mhc: ?MhcLayerWeights = null,
    mhc_s20: ?MhcSinkhornLayerWeights = null,
    attn: LayerAttention,

    // Dense SwiGLU (when `config.layerFfnKind(l) == .dense_swiglu`)
    dense_gate: qwen3.LinearBinding = undefined,
    dense_up: qwen3.LinearBinding = undefined,
    dense_down: qwen3.LinearBinding = undefined,

    // MoE SwiGLU (when `config.layerFfnKind(l) == .moe_swiglu`)
    router_binding: metal.BufferBinding = undefined,
    router_dtype: moe.RouterWeightDType = .bf16,
    router_quant_dtype: ?quant.WeightDType = null,
    router_amf_dtype: amf.DType = .bf16,
    router_group_size: u16 = 64,
    router_tensor_scale_per_row: bool = false,
    router_scale_bias: ?metal.BufferBinding = null,
    /// Optional `e_score_correction_bias` (`layers.{L}.mlp.gate.bias` / `ffn.gate.bias`).
    router_bias: ?metal.BufferBinding = null,
    router_bias_dtype: hybrid.ScalarDType = .f32,
    /// Optional multimodal router bias (`layers.{L}.ffn.gate.bias_vl`).
    router_bias_vl: ?metal.BufferBinding = null,
    router_bias_vl_dtype: hybrid.ScalarDType = .f32,
    expert_weights_buf: metal.Buffer = undefined,
    expert_table: metal.BufferBinding = undefined,
    expert_table_host: []moe.ExpertWeights = &.{},
    expert_weight_dtype: quant.WeightDType = .q3_affine,
    expert_dtypes_binding: ?metal.BufferBinding = null,
    expert_dtypes_host: []const quant.WeightDType = &.{},
    expert_scheme_counts: [moe.NUM_SCHEME_BUCKETS]u32 = @splat(0),
    expert_scheme_descs: [moe.NUM_SCHEME_BUCKETS]moe.MoeSchemeDesc = .{
        .{}, .{}, .{}, .{}, .{},
    },
    uses_quant_formats_moe: bool = false,
    is_hetero_moe: bool = false,
    has_cold_experts: bool = false,
    cold_expert_count: u32 = 0,
    has_remote_experts: bool = false,
    expert_sources: []expert.ExpertSource = &.{},
    shared_expert: ?moe.ExpertWeights = null,
    shared_expert_buf: ?metal.Buffer = null,
    shared_expert_dtype: ?quant.WeightDType = null,
    shared_expert_amf_dtype: ?amf.DType = null,
    shared_expert_group_size: u16 = 64,
    shared_expert_tensor_scale_per_row: bool = false,
    shared_expert_up_amf_dtype: ?amf.DType = null,
    shared_expert_up_group_size: u16 = 0,
    shared_expert_up_tensor_scale_per_row: bool = false,
    shared_expert_down_amf_dtype: ?amf.DType = null,
    shared_expert_down_group_size: u16 = 0,
    shared_expert_down_tensor_scale_per_row: bool = false,
    shared_gate_weight: ?metal.BufferBinding = null,
    shared_gate_dtype: moe.RouterWeightDType = .bf16,
};

pub const PleRuntime = struct {
    store: ple_mod.PleStore,
    scratch: ple_mod.LoopPleScratch,
    f32_tmp: []f32,
    engram_windows: [ple_mod.MAX_BATCH_TOKENS][]const u32 = undefined,
    engram_win_storage: [ple_mod.MAX_BATCH_TOKENS][ple_mod.ENGRAM_MAX_ORDER]u32 = undefined,
};

pub const ColdRuntime = struct {
    pool: cache_mod.ExpertSlotPool,
    reader: aio.AsyncExpertReader,
    expert_cache: cache_mod.ExpertCache,
    amf_file: ?amf.AmfFile,
    /// Optional M9.12 fast-media sidecar (ADR-0030): dense-packed `.cold.amf`
    /// whose per-tensor blobs shadow the base file's cold experts. Opened only
    /// when `GraphLoadOptions.cold_media_path` is set and cold experts exist.
    sidecar_file: ?amf.AmfFile = null,
    /// Number of expert triples remapped to the sidecar at load time.
    sidecar_remapped_count: u32 = 0,
    /// Number of expert triples falling back to the base file (miss in sidecar).
    sidecar_fallback_count: u32 = 0,
    slot_count: u32,
    /// True while cold-expert cache slots remain pinned for the currently open
    /// Metal 4 `Frame` (`P3.1` single-flush deferred pin release).
    pending_frame_pins: bool = false,
    /// Per-layer, per-node `r = 0` selected top-k expert IDs:
    /// flat `[num_layers * max_tree_nodes * top_k]`, preallocated at load time
    /// so `r >= 1` routing never sees speculative sibling cold-cache entries.
    r0_selected: []u16,

    // `A2` ANE cross-layer expert predictor (ADR-0030 pending item 2): in-memory
    // compiled from the model's own raw router gate weights at load time;
    // `cold_masks_by_layer` holds the static cold-identity bitsets captured at
    // expert registration (prefetch candidates are intersected against these).
    ane_predictor: ?*predictor_mod.AneExpertPredictor = null,
    /// Trained `.xlp` artifact (when loaded, replaces raw-linear ANE-driven
    /// admission; see `GraphLoadOptions.xlp_path`).
    xlp: ?*xlp_mod.XlpPredictor = null,
    cold_masks_by_layer: []tree_mod.ExpertBitset = &.{},
    pred_bitsets: [predictor_mod.MAX_LOOKAHEAD]tree_mod.ExpertBitset = undefined,
    pred_cands: [predictor_mod.MAX_LOOKAHEAD * predictor_mod.MAX_EXPERTS]predictor_mod.PrefetchCandidate = undefined,
    ane_req_seq: u64 = 0,
    ane_inflight: bool = false,
    /// Layer whose router input the in-flight prediction was submitted from.
    /// Drains only consume the result when step ID matches and target layer
    /// `ane_inflight_layer + 1 >= current_layer` — stale predictions are discarded.
    ane_inflight_layer: u32 = 0,
    /// Monotonic `GraphModel.decode_step_gen` stamp of the in-flight ANE request (`M9.13.1`).
    ane_inflight_step_id: u64 = 0,
    /// Configured ANE delta-1 prefetch admission rank depth (`1..3`, default `2`).
    ane_admit_ranks: u32 = 2,
    /// `M9.13.1` (`A4`): deterministic rolling-window auto-bypass controller.
    ane_gate: AneAutoGate = .{},
};

pub const LoopAdapterRuntime = struct {
    external_arena: ?arena_mod.WiredArena = null,
    dispatcher: sme.SmeDispatcher,
    scratch: sme.StepLoraScratch,
    delta_f32: []f32,
    max_steps: u32,
    num_layers: u32,
    /// Flat `[max_steps * num_layers * MAX_ADAPTER_PROJS_PER_LAYER]` table.
    entries: []?sme.SmeStepLoraAdapter,

    pub fn get(self: *const LoopAdapterRuntime, step: u32, layer: u32, proj: AdapterProjKind) ?sme.SmeStepLoraAdapter {
        if (step >= self.max_steps or layer >= self.num_layers) return null;
        const idx = (@as(usize, step) * self.num_layers + layer) * MAX_ADAPTER_PROJS_PER_LAYER + @backingInt(proj);
        return self.entries[idx];
    }

    pub fn set(self: *LoopAdapterRuntime, step: u32, layer: u32, proj: AdapterProjKind, adapter: sme.SmeStepLoraAdapter) void {
        const idx = (@as(usize, step) * self.num_layers + layer) * MAX_ADAPTER_PROJS_PER_LAYER + @backingInt(proj);
        self.entries[idx] = adapter;
    }

    pub fn deinit(self: *LoopAdapterRuntime, allocator: std.mem.Allocator) void {
        allocator.free(self.entries);
        allocator.free(self.delta_f32);
        self.scratch.deinit();
        self.dispatcher.deinit();
        if (self.external_arena) |*ea| ea.deinit();
    }
};

// ===========================================================================
// Section 5: `GraphModel` Composable Executor
// ===========================================================================

pub const GraphModel = struct {
    config: GraphConfig,
    configured_max_loops: u32,
    effective_max_loops: u32,
    enable_loop_early_exit: bool,
    early_exit_threshold: f32,
    max_seq_len: u32,
    max_tree_nodes: u32,
    chunk_tokens: u32,
    num_chunks: u32,
    seq_len: u32,
    timeout_ms: u64,
    wired_budget_bytes: u64,
    total_wired_bytes: u64,
    enable_feature_taps: bool,
    enable_aux_taps: bool = true,
    aux_layer_ids: [3]u32,

    // Hardware handles (public for `DraftHead` & `SpecEngine` interop)
    device: metal.Device,
    library: metal.Library,
    compute: metal.Compute,
    dequant_pipes: dequant.DequantPipelines,
    attn_pipes: attention.AttentionPipelines,
    moe_pipes: moe.MoePipelines,
    hybrid_pipes: hybrid.HybridPipelines,

    // Multi-shard wired weight arenas + scratch arena
    weight_shards: []WeightShard,
    scratch_arena: arena_mod.WiredArena,
    scratch_buf: metal.Buffer,

    // Optional hybrid state arenas
    gdn_arena: ?hybrid.GdnStateArena,
    gr_arena: ?hybrid.GrStreamArena,
    gqa_kv_tiles: []metal.KvTile,

    // Global weights
    embed: qwen3.LinearBinding,
    final_norm: qwen3.NormBinding,
    lm_head: qwen3.LinearBinding,
    early_exit_gate_host: ?[]const u8,
    early_exit_gate_dtype: quant.FloatDType,
    layers: []GraphLayerWeights,

    // Optional subsystems (heap-pinned where internal pointers exist)
    ple_rt: ?*PleRuntime,
    cold_rt: ?*ColdRuntime,
    cold_expert_min_weight: f32 = 0.0,
    adapter_rt: ?*LoopAdapterRuntime,

    // Preallocated hot-path scratch host slices & GPU bindings (zero alloc on decode/verify)
    token_history: []u32,
    token_ids_host: []u32,
    positions_host: []u32,
    pos3d_host: []hybrid.Pos3D,
    ancestor_masks_host: []u64,
    out_token_ids_host: []u32,
    logits_host: []const f16,
    logits_host_mut: []f16 = &.{},
    topk_host: []moe.TopKCandidate,
    ple_row_indices_host: []u64,
    ple_f16_host: []f16,
    x_host: []f16,
    x_norm_host: []f16,
    q_host: []f16,
    k_host: []f16,
    v_host: []f16,
    attn_out_host: []f16,
    proj_out_host: []f16,
    dense_gate_host: []f16,
    dense_up_host: []f16,
    dense_act_host: []f16,
    accepted_top_host: []f16,
    accepted_top_hc_host: []f16 = &.{},
    accepted_aux_host: []f16,

    token_ids_bind: metal.BufferBinding,
    positions_bind: metal.BufferBinding,
    pos3d_bind: metal.BufferBinding,
    ancestor_masks_bind: metal.BufferBinding,
    out_token_id_bind: metal.BufferBinding,
    logits_bind: metal.BufferBinding,
    topk_bind: metal.BufferBinding,
    ple_f16_base_off: u64,
    x_bind: metal.BufferBinding,
    x_init_bind: metal.BufferBinding,
    x_norm_bind: metal.BufferBinding,
    q_bind: metal.BufferBinding,
    k_bind: metal.BufferBinding,
    v_bind: metal.BufferBinding,
    q_conv_bind: metal.BufferBinding,
    k_conv_bind: metal.BufferBinding,
    v_conv_bind: metal.BufferBinding,
    gdn_z_bind: metal.BufferBinding,
    gdn_g_bind: metal.BufferBinding,
    gdn_beta_bind: metal.BufferBinding,
    gr_g_read_bind: metal.BufferBinding,
    gr_g_write_bind: metal.BufferBinding,
    gr_decay_bind: metal.BufferBinding,
    attn_out_bind: metal.BufferBinding,
    proj_out_bind: metal.BufferBinding,
    dense_gate_bind: metal.BufferBinding,
    dense_up_bind: metal.BufferBinding,
    dense_act_bind: metal.BufferBinding,
    gqa_scratch_bind: metal.BufferBinding,
    moe_ws: ?moe.MoeWorkspace,
    layer_sched_hdr_raw: []u8,
    layer_sched_hdr_off: u64,
    // `--dump-router-trace` per-layer capture (`qwen4`/non-`M82` extension):
    // when enabled, `execMoeFfn` redirects the router kernel's top-k output
    // into a per-layer `64 B` slot inside this GPU-visible wired buffer
    // (`m == 1` only), so the last decode step's routing survives across
    // layers until frame completion. `num_hidden_layers * 16` u32 lanes,
    // stride `moe.MAX_TOP_K` per layer.
    router_trace_enabled: bool = false,
    router_trace_raw: []u8 = &.{},
    router_trace_off: u64 = 0,
    router_trace_host: []u32 = &.{},
    router_trace_valid: []bool = &.{},
    hidden_capture_enabled: bool = false,
    hidden_capture_off: u64 = 0,
    hidden_capture_host: []f16 = &.{},
    hidden_capture_valid: []bool = &.{},
    accepted_top_bind: metal.BufferBinding,
    accepted_top_hc_bind: metal.BufferBinding = undefined,
    accepted_aux_bind: metal.BufferBinding,
    aux_tree_base_off: u64,

    // Accounting for `SpecEngine` & `bench-m6`
    single_expert_bytes: u64,
    total_layers_non_expert_bytes: u64,
    total_layers_static_bytes: u64,
    global_head_bytes: u64,
    embed_row_alg_bytes: u64,
    last_logits_row: usize,
    last_verified_nodes: u32,
    last_verified_tokens: [hybrid.MAX_TREE_NODES]u32,
    last_verified_masks: [hybrid.MAX_TREE_NODES]u64,
    loop_stats: LoopIsolationStats,

    // M6.5 R5 retired group-64 `q8` KV tier + G14 3D MRoPE next text position
    kv_retire_after_chunks: u32 = 0,
    retire_chunk_tokens: u32 = attention.DEFAULT_CHUNK_TOKENS,
    active_kv_chunks: u32 = 0,
    num_retired_chunks: u32 = 0,
    max_retired_per_layer: u32 = 0,
    kv_retire_events: u64 = 0,
    active_kv_wired_bytes: u64 = 0,
    retired_kv_wired_bytes: u64 = 0,
    retired_kv_pool: ?attention.RetiredKvQ8Pool = null,
    active_tile_phys_ring: []u32 = &.{},
    mrope_next_pos: u32 = 0,

    // M6.8 Wide GPU Prefill (`G15`), Tail Pruning (`P0-B1`), Aliased Scratch (`P0-B2`),
    // Live RAM Admission (`P1-B`) & Startup `.metallib` Canary (`G16`)
    gpu_prefill_mode: qwen3.GpuPrefillMode = .wide,
    wide_prefill_max_tokens: u32 = 0,
    supports_wide_prefill: bool = false,
    compute_all_logits: bool = false,
    enable_prompt_tail_pruning: bool = true,
    post_begin_bench_hook: ?*const fn (?*anyopaque) void = null,
    pre_commit_bench_hook: ?*const fn (?*anyopaque) void = null,
    pre_commit_bench_ctx: ?*anyopaque = null,
    /// `M9.13`: runtime-configured ANE delta-1 prefetch admission rank depth (`1..3`, default `2`).
    ane_admit_ranks: u32 = 2,
    /// `M9.13.1`: effective ANE predictor policy (`auto` | `always` | `off`).
    ane_policy: AnePolicy = .auto,
    /// `M9.13.1`: monotonic forward-step generation stamp for cross-step ANE staleness checks.
    decode_step_gen: u64 = 0,
    /// `M9.13.1`: active layer index and admission eligibility for post-`commit()` ANE drain.
    active_ane_drain_layer: u32 = 0,
    active_ane_drain_allow_admit: bool = false,
    /// `M9.13`: zero-alloc microsecond per-phase decode timing counters.
    decode_phase_timings: DecodePhaseTimings = .{},
    /// `M9.20.1` (`B5` / `C34`): zero-alloc per-phase startup load telemetry.
    load_timings: amf.LoadTimings = .{},
    /// `M9.13`: signal of an asynchronously committed frame whose GPU completion
    /// has not yet been awaited (and whose `pending_frame_pins` remain held).
    pending_async_frame_sig: u64 = 0,
    /// `M9.13`: true while the currently open frame encodes `execQwen4PleLayer`
    /// reading `qwen4_ple_scratch.emb_bind` (prevents unsafe async `emb_host` overwrite).
    frame_has_qwen4_ple_read: bool = false,
    /// `M9.13`: enables early non-blocking frame commit before `prepareQwen4PleLayer`
    /// storage waits (default `true`; toggleable for A/B parity tests).
    enable_early_ple_frame_commit: bool = true,
    /// `M9.15` (`G31`/`C5`): enables two-stage async MoE overlap (Stage-1 resident
    /// GPU work committed asynchronously while CPU/NVMe awaits Stage-2 cold experts;
    /// default `true`, toggleable for bit-exact A/B parity tests and CLI).
    enable_two_stage_moe_overlap: bool = true,
    /// `M9.15` Hazard #3 guard: true while the currently open `frame_opt` references
    /// pinned cold experts (Stage-2 or single-stage cold MoE). Prevents
    /// `commitEarlyFrameBeforePle` from releasing pins when awaiting an earlier
    /// `pending_async_frame_sig` (e.g., Stage 1) before the open frame executes.
    open_frame_has_cold_pins: bool = false,
    canary_result: ?dequant.CanaryResult = null,
    live_admission: budget_mod.LiveAdmissionPlan = std.mem.zeroes(budget_mod.LiveAdmissionPlan),
    aliased_scratch_saved_bytes: usize = 0,
    wp_token_ids_host: []u32 = &.{},
    wp_pos3d_host: []hybrid.Pos3D = &.{},
    wp_ple_f16_host: []f16 = &.{},
    wp_token_ids_bind: metal.BufferBinding = undefined,
    wp_pos3d_bind: metal.BufferBinding = undefined,
    wp_ple_f16_base_off: u64 = 0,
    wp_gr_arena: ?hybrid.GrStreamArena = null,
    wp_gr_g_read_bind: metal.BufferBinding = undefined,
    wp_gr_g_write_bind: metal.BufferBinding = undefined,
    wp_gr_decay_bind: metal.BufferBinding = undefined,
    wp_x_bind: metal.BufferBinding = undefined,
    wp_x_init_bind: metal.BufferBinding = undefined,
    wp_x_norm_bind: metal.BufferBinding = undefined,
    wp_q_bind: metal.BufferBinding = undefined,
    wp_k_bind: metal.BufferBinding = undefined,
    wp_v_bind: metal.BufferBinding = undefined,
    wp_q_conv_bind: metal.BufferBinding = undefined,
    wp_k_conv_bind: metal.BufferBinding = undefined,
    wp_v_conv_bind: metal.BufferBinding = undefined,
    wp_gdn_z_bind: metal.BufferBinding = undefined,
    wp_gdn_g_bind: metal.BufferBinding = undefined,
    wp_gdn_beta_bind: metal.BufferBinding = undefined,
    wp_attn_out_bind: metal.BufferBinding = undefined,
    wp_proj_out_bind: metal.BufferBinding = undefined,
    wp_dense_gate_bind: metal.BufferBinding = undefined,
    wp_dense_up_bind: metal.BufferBinding = undefined,
    wp_dense_act_bind: metal.BufferBinding = undefined,
    wp_moe_ws: ?moe.MoeWorkspace = null,

    // M6.9 Multi-Generation Apple Silicon & NAX TensorOps (`C16`, `G17`, ADR-0021)
    chip_profile: chip_profile_mod.ChipProfile = undefined,

    // M7 DeepSeek-V4.1 CED (`W11`), MLA+CSA2 FP4 KV (`R7`/`G11`), Mega-mHC (`G10`),
    // Engram (`C10`), DSpark Conditioning (`D10`) & Expert-Parallel Cluster (`X2`/`X3`)
    mla_kv_buf: metal.Buffer = undefined,
    mla_kv_arena: ?hybrid.MlaFp4KvArena = null,
    mla_swa_arena: ?hybrid.MlaSwaRingArena = null,
    csa2_summary_arena: ?hybrid.Csa2SummaryArena = null,
    mhc_arena: ?hybrid.MhcStreamArena = null,
    wp_mhc_arena: ?hybrid.MhcStreamArena = null,
    mhc_uniform_pre_bind: metal.BufferBinding = undefined,
    ced_bridge: ?CedBridgeWeights = null,
    ced_encoder_prefix_len: u32 = 0,
    ced_encoder_sum_host: []f32 = &.{},
    ced_encoder_summary_host: []f32 = &.{},
    ced_last_decoder_hidden_host: []f32 = &.{},
    ced_tree_top_hidden_host: []f16 = &.{},
    mla_scratch: MlaScratchBindings = .{},
    wp_mla_scratch: MlaScratchBindings = .{},
    mla_commit_latent_bind: metal.BufferBinding = undefined,
    mla_commit_rope_bind: metal.BufferBinding = undefined,
    mla_commit_latent_host: []f16 = &.{},
    mla_commit_rope_host: []f16 = &.{},
    wp_x_host: []f16 = &.{},
    wp_x_norm_host: []f16 = &.{},
    wp_proj_out_host: []f16 = &.{},
    cluster_coordinator: ?*expert_parallel.ExpertParallelCoordinator = null,
    cluster_plan: ?expert_parallel.ExpertPartitionPlan = null,
    cluster_assignments: []transport.Assignment = &.{},
    cluster_accum_f32: []f32 = &.{},
    m7_stats: M7Stats = .{},

    // M7.8 Native Kernel Barrier Fusion (`G18`, ADR-0023 §1)
    enable_g18_fusion: bool = true,
    g18_qkv_gemm_min_m: u32 = 64,
    g18_swiglu_gemm_min_m: u32 = 32,

    // M7.8 Native Full Vision Tower (`W20`, `G22`, `C16`/`D5`, ADR-0023 §5)
    vision_state: GraphVisionState = .{},
    /// Startup-preallocated `16 KiB`-aligned wired LRU cache for post-merger `f16` ViT embeddings (`R11`, ADR-0033).
    vision_embed_cache: ?vision_cache_mod.VisionEmbedCache = null,
    /// Reusable multimodal prefill scratch cache (`F21.2`, `F15.4`, `M4`: zero steady-state alloc/mlock).
    mm_scratch: MultimodalScratchCache = .{},
    /// Test-only opt-in allowing deterministic synthetic vision projection when no vision
    /// weights are loaded (`M4`). Defaults to `false` so production calls without vision
    /// weights fail closed with `error.VisionWeightsMissing`.
    allow_synthetic_vision_for_test: bool = false,
    gpu_timeout_drain_failures: u64 = 0,
    last_gpu_drain_error: ?anyerror = null,

    // M8.1 Multi-format Quantization (`G23`), Activation Quantization (`G24`), and ChatTemplate (`W24`)
    qf_pipes: ?quant_formats.QuantFormatPipelines = null,
    act_quant_policy: quant_formats.ActQuantPolicy = .none,
    amf_header_crc32: u32 = 0,
    amf_dir_crc32: u32 = 0,
    qf_tile_region: ?page.WiredRegion = null,
    qf_tile_buf: ?metal.Buffer = null,
    qf_tile_bytes: u64 = 0,
    act_quant_region: ?page.WiredRegion = null,
    act_quant_buf: ?metal.Buffer = null,
    act_quant_bytes: u64 = 0,
    embed_dequant_f32: ?[]f32 = null,
    chat_template: ?chat_template_mod.ChatTemplate = null,

    // M8.2 (`Inkling 2` & `Hy4`) unified runtime (`G25`, `C26`, `D14`)
    m82: ?*m82_rt.M82Runtime = null,
    enable_short_suffix_mma: bool = true,
    global_split_kv_min_len: u32 = ink_gpu.INKLING2_SPLIT_KV_DEFAULT_MIN_LEN,

    // M9.8 (`D17`) LoopCD runtime config, zero-alloc think tracker & pure-GraphModel scratch
    loop_cd: loop_cd_mod.LoopCdConfig = .{},
    loop_cd_think: loop_cd_mod.LoopCdThinkTracker = .{},
    loop_cd_row_mask_override: ?u64 = null,
    loop_cd_allowed_mask_cb: ?loop_cd_mod.AllowedMaskCallback = null,
    loop_cd_row_configs_override: ?[]const loop_cd_mod.LoopCdConfig = null,
    loop_cd_active_steps: u64 = 0,
    loop_cd_skipped_thinking_steps: u64 = 0,
    loop_cd_max_m: u32 = 0,
    loop_cd_pass0_x_bind: metal.BufferBinding = undefined,
    loop_cd_weak_logits_bind: metal.BufferBinding = undefined,
    loop_cd_weak_logits_host: []f16 = &.{},
    loop_cd_strong_f32: []f32 = &.{},
    loop_cd_weak_f32: []f32 = &.{},

    // M9.5 (`W30`) Zero-Flush GPU LoRA + DoRA Runtime
    lora_registry: ?*lora.LoraRegistry = null,
    active_lora_slot: u32 = lora.NO_ADAPTER,
    lora_pipes: ?lora_gpu.GpuLoraPipelines = null,
    lora_ws: ?lora_gpu.GpuLoraWorkspace = null,

    // M9.1 (`D15` `DFlash`) Pure-GraphModel Target Hidden Taps & `GpuContextHistory` Ring
    // Active when `m82 == null` and `dflare_tap_count > 0` (e.g., `mimo_v2` 5-tap `[0,11,23,35,47]`).
    dflare_target_layers: [dflare_dfly.MAX_TARGET_TAPS]u16 = @splat(0),
    dflare_tap_count: usize = 0,
    /// Wired `[dflare_tap_count, max_tree_nodes, H]` `f16` scratch for decode / `verifyTree`.
    dflare_taps_gpu_off: u64 = 0,
    dflare_tap_gpu_binds: [dflare_dfly.MAX_TARGET_TAPS]metal.BufferBinding = undefined,
    dflare_tap_storage: []f32 = &.{},
    dflare_tap_slices: [dflare_dfly.MAX_TARGET_TAPS][]const f32 = @splat(&.{}),
    /// Wired `[dflare_ctx_hist_cap, dflare_tap_count, H]` `f16` circular history ring.
    dflare_ctx_hist_off: u64 = 0,
    dflare_ctx_hist_cap: u32 = 0,
    dflare_ctx_hist_len: u32 = 0,
    dflare_ctx_hist_epoch: u64 = 0,

    // M9.2 (`G27`) `GLM-5.2`/`GLM-5.3` (`glm_moe_dsa`) & `GLM-5.3-Flash` (`glm5_next`) runtime state
    kda_arena: ?hybrid.GdnStateArena = null,
    g27_mla_kv_arena: ?hybrid.G27MlaKvArena = null,
    g27_dsa_idx_kv_arena: ?hybrid.G27DsaIdxKvArena = null,
    g27_dsa_idx_buf: ?hybrid.G27DsaIndexBuffer = null,
    wp_g27_dsa_idx_buf: ?hybrid.G27DsaIndexBuffer = null,
    g27_mhc_coeffs_bind: metal.BufferBinding = undefined,
    wp_g27_mhc_coeffs_bind: metal.BufferBinding = undefined,
    g27_dsa_scratch: G27DsaScratchBindings = .{},
    wp_g27_dsa_scratch: G27DsaScratchBindings = .{},
    g27_kda_scratch: G27KdaScratchBindings = .{},
    wp_g27_kda_scratch: G27KdaScratchBindings = .{},
    last_dsa_valid: bool = false,
    last_dsa_num_rows: u32 = 0,
    last_dsa_selected_row: u32 = 0,
    last_dsa_is_wide: bool = false,
    dsa_full_index_dispatches: u64 = 0,
    dsa_shared_reuse_hits: u64 = 0,

    // M9.4 (`Qwen3.8-Flash-Next` & `DeepSeek-V4.1` real-HF runtime state)
    has_final_norm: bool = true,
    has_qwen4_hc: bool = false,
    qwen4_hc_lowrank: u32 = 0,
    qwen4_hc_mixer: ?Qwen4HcSublayerWeights = null,
    qwen4_hc_scratch: Qwen4HcScratchBindings = .{},
    wp_qwen4_hc_scratch: Qwen4HcScratchBindings = .{},
    last_four_stream_hidden_host: []f32 = &.{},
    has_qwen4_ple: bool = false,
    qwen4_ple_scratch: Qwen4PleScratchBindings = .{},
    wp_qwen4_ple_scratch: Qwen4PleScratchBindings = .{},
    qwen4_ple_row_ids_host: []u64 = &.{},
    has_qsa_real_idx: bool = false,
    qsa_idx_qk_raw_bind: metal.BufferBinding = undefined,
    qsa_idx_q_bind: metal.BufferBinding = undefined,
    wp_qsa_idx_qk_raw_bind: metal.BufferBinding = undefined,
    wp_qsa_idx_q_bind: metal.BufferBinding = undefined,

    is_ds_v41_attn: bool = false,
    ds_attn_scratch: DsV41AttnScratchBindings = .{},
    wp_ds_attn_scratch: DsV41AttnScratchBindings = .{},
    uses_ds_mhc_handoff: bool = false,
    ds_mhc_pre_mix_a: metal.BufferBinding = undefined,
    ds_mhc_pre_mix_b: metal.BufferBinding = undefined,
    wp_ds_mhc_pre_mix_a: metal.BufferBinding = undefined,
    wp_ds_mhc_pre_mix_b: metal.BufferBinding = undefined,
    ds_mhc_pre_mix_parity: bool = false,
    has_ds_engram: bool = false,
    ds_engram_emb_bind: metal.BufferBinding = undefined,
    ds_engram_emb_host: []f16 = &.{},
    ds_engram_wkv_out_bind: metal.BufferBinding = undefined,
    wp_ds_engram_emb_bind: metal.BufferBinding = undefined,
    wp_ds_engram_emb_host: []f16 = &.{},
    wp_ds_engram_wkv_out_bind: metal.BufferBinding = undefined,
    ds_active_multimodal: bool = false,

    // M9.23 (`R11`, ADR-0033) Serial `GraphModel` Multi-Turn Prefix Reuse & Boundary Snapshots
    serial_prefix_stats: SerialPrefixStats = .{},
    serial_prefix_media_digest: u64 = 0,
    serial_prefix_lora_slot: u32 = lora.NO_ADAPTER,
    serial_prefix_lora_dirty: bool = false,
    serial_prefix_max_written_seq_len: u32 = 0,
    serial_prefix_snapshots: [SERIAL_PREFIX_MAX_SNAPSHOTS]SerialPrefixSnapshot = @splat(.{}),
    serial_prefix_snapshot_slots: u8 = 0,
    gdn_conv_base_off: u64 = 0,
    gdn_conv_f16_per_layer: u32 = 0,
    gdn_conv_layer_stride_f16: u32 = 0,
    kda_conv_base_off: u64 = 0,
    kda_conv_f16_per_layer: u32 = 0,
    kda_conv_layer_stride_f16: u32 = 0,
    serial_gdn_snapshot_pool: ?hybrid.GdnSnapshotPool = null,
    serial_kda_snapshot_pool: ?hybrid.GdnSnapshotPool = null,
    serial_qwen4_ple_snap_off: u64 = 0,
    serial_qwen4_ple_snap_slot_bytes: usize = 0,
    serial_qwen4_ple_snap_slots: u8 = 0,

    // M9.25 (`R10`/`R11`, ADR-0035 Stage 2A) Optional persistent serial disk prefix cache hook
    serial_disk_cache: ?*runtime_disk.SerialDiskCache = null,
    serial_disk_last_error: ?anyerror = null,

    // M9.26 (`W35`, ADR-0035 Stage 3A-0) Optional offline imatrix activation-norm collector
    // (`null` on all serving/decode hot paths -> zero allocation, single pointer check).
    imatrix_collector: ?*imatrix_mod.ImatrixCollector = null,

    pub const SERIAL_PREFIX_MAX_SNAPSHOTS: usize = 2;

    /// Zero-alloc telemetry counters for `M9.23` (`R11`, ADR-0033) serial multi-turn
    /// prefix reuse, boundary snapshot checkpointing, and `M9.25` (`R10`) disk restore.
    pub const SerialPrefixStats = struct {
        hits: u64 = 0,
        misses: u64 = 0,
        reused_tokens: u64 = 0,
        snapshot_saves: u64 = 0,
        snapshot_restores: u64 = 0,
        disk_restores: u64 = 0,
        disk_restore_failures: u64 = 0,
    };

    /// Startup-preallocated metadata for a single Tier 2 boundary state snapshot
    /// (`R11`, ADR-0033). Full-attention KV tiles at `[0 .. seq_len)` stay intact
    /// in-place while recurrent / conv / cursor states are snapshotted in wired slabs.
    pub const SerialPrefixSnapshot = struct {
        valid: bool = false,
        seq_len: u32 = 0,
        mrope_next_pos: u32 = 0,
        retired_chunks: u32 = 0,
        media_digest: u64 = 0,
        lora_slot: u32 = lora.NO_ADAPTER,
        token_hash: u64 = 0,
        has_dflare_ctx_hist: bool = false,
        dflare_ctx_hist_len: u32 = 0,
        m82_slot_valid: bool = false,
    };

    pub const SerialPrefixPrepareMode = enum {
        /// Tier 1: exact monotonic continuation (`lcp == seq_len`, `0` reset, `0` restore).
        lcp_continuation,
        /// Tier 2: restored a deeper valid boundary state snapshot (`0` KV tile recompute).
        snapshot_restore,
        /// Tier 3 (`M9.25`): restored contiguous 512-token boundary chain from persistent disk cache.
        disk_restore,
        /// Full reset (`resetKvCache()`); caller prefills from `start_pos = 0`.
        full_reset,
    };

    pub const SerialPrefixPrepareResult = struct {
        start_pos: u32,
        mode: SerialPrefixPrepareMode,
    };

    /// Zero-reindex sparse Top-K index handle exposed to `1L` `MTP` (`D15`) when
    /// `index_share_for_mtp_iteration = true` (`GLM-5.2`/`GLM-5.3`/`GLM-5.3-Flash`).
    pub const SharedMtpSparseIndices = struct {
        gpu_buf: metal.BufferBinding,
        host_indices: []const u32,
        k_selected: u32,
        max_k: u32,
        num_rows: u32,
        valid: bool,
    };

    // -----------------------------------------------------------------------
    // Loading & Teardown
    // -----------------------------------------------------------------------

    pub const AmfSource = union(enum) {
        bytes: struct { parsed: *const amf.Parsed, raw: []const u8 },
        file: struct { file: *amf.AmfFile, path: [:0]const u8 },

        pub fn entries(self: AmfSource) []const amf.TensorEntry {
            return switch (self) {
                .bytes => |b| b.parsed.entries,
                .file => |f| f.file.parsed.entries,
            };
        }

        pub fn header(self: AmfSource) amf.Header {
            return switch (self) {
                .bytes => |b| b.parsed.header,
                .file => |f| f.file.parsed.header,
            };
        }

        pub fn find(self: AmfSource, name: []const u8) ?*const amf.TensorEntry {
            return switch (self) {
                .bytes => |b| b.parsed.find(name),
                .file => |f| f.file.parsed.find(name),
            };
        }

        pub fn findWithWeight(self: AmfSource, stem: []const u8) ?*const amf.TensorEntry {
            if (self.find(stem)) |e| return e;
            var alt_buf: [128]u8 = undefined;
            const alt = std.fmt.bufPrint(&alt_buf, "{s}.weight", .{stem}) catch return null;
            return self.find(alt);
        }

        pub fn loadIntoArena(self: AmfSource, entry: *const amf.TensorEntry, arena: *arena_mod.WiredArena) (amf.ParseError || amf.IoError || arena_mod.WiredArena.AllocError)![]align(page.APPLE_PAGE_SIZE) u8 {
            return self.loadIntoArenaOpt(entry, arena, true);
        }

        pub fn loadIntoArenaOpt(
            self: AmfSource,
            entry: *const amf.TensorEntry,
            arena: *arena_mod.WiredArena,
            verify_crc: bool,
        ) (amf.ParseError || amf.IoError || arena_mod.WiredArena.AllocError)![]align(page.APPLE_PAGE_SIZE) u8 {
            return switch (self) {
                .bytes => |b| b.parsed.loadBlobFromBytesOpt(b.raw, entry, arena, verify_crc),
                .file => |f| f.file.loadBlobOpt(entry, arena, verify_crc),
            };
        }
    };

    /// M6.5 G14 / M7.8 G22 / M9.7 / M9.23 multimodal prefill options for zero-copy `IOSurface` vision/video ingress.
    pub const MultimodalPrefillOptions = struct {
        patch_size: u32 = 16,
        t_patch: u32 = 1,
        spatial_merge: u32 = 2,
        /// Optional RGB normalization override; `null` selects `SIGLIP_DEFAULT` for
        /// `inkling2_vision` and `QWEN_VL_DEFAULT` otherwise.
        norm: ?vision_mod.NormParams = null,
        compute_logits: bool = true,
        budget_override: ?budget_mod.Budget = null,
        anyres_mode: vision_mod.AnyResMode = .smart_resize,
        anyres_tile_size: u32 = 0,
        anyres_max_tiles: u32 = 6,
        anyres_include_thumbnail: bool = true,
        anyres_min_pixels: u32 = 16 * 16,
        /// Optional raw encoded media SHA-256 (`R11` `VisionEmbedCache` key + non-zero `media_digest` source).
        media_sha256: ?[32]u8 = null,
        /// Optional explicit non-zero serial-prefix media digest (`0` derives from `media_sha256` or embeddings).
        media_digest: u64 = 0,
        /// Enables `R11` serial multi-turn prefix reuse (`prepareSerialPrefix` + `runMultimodalPrefillChunksFromOffset`).
        enable_serial_prefix_reuse: bool = true,
        /// Optional token boundary inside `prefix_tokens` (`< prefix_tokens.len`) for Tier 2 `slot 0` checkpointing.
        boundary_in_prefix_tokens: ?u32 = null,
        /// Optional token boundary inside `suffix_tokens` (`< suffix_tokens.len`) for Tier 2 `slot 0` checkpointing.
        boundary_in_suffix_tokens: ?u32 = null,
        /// Saves Tier 2 boundary checkpoints when `serial_prefix_snapshot_slots > 0`.
        save_serial_prefix_snapshots: bool = true,
        /// When `true`, splits and checkpoints `slot 1` at `total_tokens - 1` so `/retry` on Turn 1 restores `total_tokens - 1`.
        save_pre_last_snapshot: bool = false,
        /// Optional token boundary inside `suffix_tokens` right before a trailing `<think>` open tag so thinking-model Turn 2 restores Turn 1 cleanly.
        pre_turn_end_in_suffix_tokens: ?u32 = null,
        /// Internal toggle when caller already called `tryPrefillMultimodalCached` and missed (avoids double-counting misses).
        skip_vision_cache_lookup: bool = false,
    };

    pub const MultimodalPrefillResult = struct {
        first_token: u32,
        prefix_tokens: u32,
        vision_tokens: u32,
        suffix_tokens: u32,
        total_prompt_tokens: u32,
        next_mrope_pos: u32,
        grid: vision_mod.VisionGridSpec,
        frame_width: u32,
        frame_height: u32,
        frame_count: u32,
        all_frames_zero_copy: bool,
        all_frames_page_aligned: bool,
        vision_encode_us: f64,
        vision_tower_active: bool = false,
        vision_placement: vision_mod.VisionPlacement = .gpu,
        vision_cache_hit: bool = false,
        reused_prefix_tokens: u32 = 0,
    };

    pub const MultimodalPreallocOptions = struct {
        /// Host token/MRoPE buffer capacity (`0` defaults to `self.max_seq_len`).
        max_tokens: u32 = 0,
        /// Optional stage-buffer visual token capacity (`0` derives from loaded vision tower).
        max_vision_tokens: u32 = 0,
        /// Optional wired budget override (`null` queries host budget).
        budget_override: ?budget_mod.Budget = null,
    };

    pub const MultimodalPrefillError = GraphStepError || vision_mod.VisionIngress.InitError ||
        vision_mod.EncodeError || vision_mod.MropeError || sysinfo.Error || vmstat.Error ||
        budget_mod.PlanError || arena_mod.WiredArena.InitError ||
        arena_mod.WiredArena.AllocError || metal.WrapError || vision_cache_mod.Error || error{
        EmptyFrames,
        FrameGeometryMismatch,
        UnsupportedVisionFormat,
        VisionWeightsMissing,
        OutOfMemory,
    };

    /// Zero-copy multimodal prefill (`G14` & `G22`): reads `IOSurface`-backed `VisionFrame`s
    pub const WIDE_FRAME_DISPATCH_FLUSH_LIMIT: u32 = metal.UNIFORM_SLOTS_PER_FRAME - 128;

    pub const MultimodalScratchCache = struct {
        host_allocator: ?std.mem.Allocator = null,
        full_toks: []u32 = &.{},
        mrope_planar: []u32 = &.{},
        all_pos3d: []hybrid.Pos3D = &.{},

        stage_arena: ?arena_mod.WiredArena = null,
        stage_buf: ?metal.Buffer = null,
        stage_bytes: usize = 0,

        fallback_ingress: ?vision_mod.VisionIngress = null,
        fallback_ingress_resident: bool = false,
        fallback_max_tokens: u32 = 0,
        fallback_max_patch_dim: u32 = 0,
        fallback_max_mrope_tokens: u32 = 0,

        proj_arena: ?arena_mod.WiredArena = null,
        proj_buf: ?metal.Buffer = null,
        proj_token_in_dim: u32 = 0,
        proj_bytes: usize = 0,
        host_alloc_count: u64 = 0,
        stage_alloc_count: u64 = 0,
        fallback_alloc_count: u64 = 0,
        teardown_errors: u64 = 0,
        last_teardown_error: ?anyerror = null,

        pub fn ensureHostBuffers(
            self: *MultimodalScratchCache,
            allocator: std.mem.Allocator,
            capacity_tokens: u32,
        ) error{ OutOfMemory, Overflow }!void {
            const cap: usize = capacity_tokens;
            if (self.full_toks.len >= cap and self.all_pos3d.len >= cap and self.mrope_planar.len >= cap * 3) {
                return;
            }
            const planar_cap = std.math.mul(usize, cap, 3) catch return error.Overflow;
            const new_toks = try allocator.alloc(u32, cap);
            errdefer allocator.free(new_toks);
            const new_planar = try allocator.alloc(u32, planar_cap);
            errdefer allocator.free(new_planar);
            const new_pos3d = try allocator.alloc(hybrid.Pos3D, cap);
            errdefer allocator.free(new_pos3d);

            if (self.host_allocator) |old_alloc| {
                if (self.full_toks.len > 0) old_alloc.free(self.full_toks);
                if (self.mrope_planar.len > 0) old_alloc.free(self.mrope_planar);
                if (self.all_pos3d.len > 0) old_alloc.free(self.all_pos3d);
            }
            self.host_allocator = allocator;
            self.full_toks = new_toks;
            self.mrope_planar = new_planar;
            self.all_pos3d = new_pos3d;
            self.host_alloc_count += 1;
        }

        pub const FallbackHandles = struct {
            ingress: *vision_mod.VisionIngress,
            proj_buf: metal.Buffer,
        };

        pub fn ensureStageBuffer(
            self: *MultimodalScratchCache,
            device: metal.Device,
            compute: metal.Compute,
            needed_bytes: usize,
            wired_budget: budget_mod.Budget,
        ) (arena_mod.WiredArena.InitError || metal.Error || error{ MisalignedAddress, MisalignedLength, Overflow })!metal.BufferBinding {
            const aligned_bytes = try page.alignUp(needed_bytes);
            if (self.stage_buf != null and self.stage_bytes >= aligned_bytes) {
                return .{ .buffer = self.stage_buf.?, .offset = 0 };
            }
            var sa = try arena_mod.WiredArena.init(aligned_bytes, wired_budget);
            errdefer sa.deinit();
            const sb = try metal.Buffer.wrap(device, sa.bytes());
            errdefer sb.close();
            try compute.makeResident(&.{sb});

            if (self.stage_buf != null or self.stage_arena != null) {
                compute.waitIdleBestEffort();
            }
            if (self.stage_buf) |old_b| {
                compute.removeResident(&.{old_b}) catch |err| {
                    self.teardown_errors += 1;
                    self.last_teardown_error = err;
                };
                old_b.close();
            }
            if (self.stage_arena) |*old_a| old_a.deinit();
            self.stage_arena = sa;
            self.stage_buf = sb;
            self.stage_bytes = aligned_bytes;
            self.stage_alloc_count += 1;
            return .{ .buffer = sb, .offset = 0 };
        }

        pub fn ensureFallbackIngressAndProj(
            self: *MultimodalScratchCache,
            device: metal.Device,
            library: metal.Library,
            compute: metal.Compute,
            hidden_size: u32,
            total_vis_tokens: u32,
            token_in_dim: u32,
            total_tokens: u32,
            wired_budget: budget_mod.Budget,
        ) (vision_mod.VisionIngress.InitError || arena_mod.WiredArena.InitError || metal.Error || error{ MisalignedAddress, MisalignedLength, Overflow })!FallbackHandles {
            const need_ingress = self.fallback_ingress == null or
                self.fallback_max_tokens < total_vis_tokens or
                self.fallback_max_patch_dim < token_in_dim or
                self.fallback_max_mrope_tokens < total_tokens;
            if (need_ingress) {
                const new_max_toks = @max(self.fallback_max_tokens, total_vis_tokens);
                const new_max_patch = @max(self.fallback_max_patch_dim, token_in_dim);
                const new_max_mrope = @max(self.fallback_max_mrope_tokens, total_tokens);
                var ing = try vision_mod.VisionIngress.init(device, library, wired_budget, .{
                    .max_tokens = new_max_toks,
                    .max_patch_dim = new_max_patch,
                    .max_hidden_size = hidden_size,
                    .max_mrope_tokens = new_max_mrope,
                });
                errdefer ing.deinit();
                try compute.makeResident(&.{ing.buffer()});

                if (self.fallback_ingress) |*old_ing| {
                    compute.waitIdleBestEffort();
                    if (self.fallback_ingress_resident) {
                        compute.removeResident(&.{old_ing.buffer()}) catch |err| {
                            self.teardown_errors += 1;
                            self.last_teardown_error = err;
                        };
                    }
                    old_ing.deinit();
                }
                self.fallback_ingress = ing;
                self.fallback_ingress_resident = true;
                self.fallback_max_tokens = new_max_toks;
                self.fallback_max_patch_dim = new_max_patch;
                self.fallback_max_mrope_tokens = new_max_mrope;
                self.fallback_alloc_count += 1;
            }

            const proj_elems = std.math.mul(usize, hidden_size, token_in_dim) catch return error.Overflow;
            const proj_bytes = try page.alignUp(proj_elems * @sizeOf(f16));
            const need_proj_alloc = self.proj_buf == null or self.proj_bytes < proj_bytes;
            const need_proj_fill = need_proj_alloc or self.proj_token_in_dim != token_in_dim;
            if (need_proj_alloc) {
                var pa = try arena_mod.WiredArena.init(proj_bytes, wired_budget);
                errdefer pa.deinit();
                const pb = try metal.Buffer.wrap(device, pa.bytes());
                errdefer pb.close();
                try compute.makeResident(&.{pb});

                if (self.proj_buf != null or self.proj_arena != null) {
                    compute.waitIdleBestEffort();
                }
                if (self.proj_buf) |old_pb| {
                    compute.removeResident(&.{old_pb}) catch |err| {
                        self.teardown_errors += 1;
                        self.last_teardown_error = err;
                    };
                    old_pb.close();
                }
                if (self.proj_arena) |*old_pa| old_pa.deinit();
                self.proj_arena = pa;
                self.proj_buf = pb;
                self.proj_bytes = proj_bytes;
                self.fallback_alloc_count += 1;
            }
            if (need_proj_fill) {
                const proj_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, self.proj_arena.?.bytes()[0 .. proj_elems * @sizeOf(f16)]));
                const inv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(token_in_dim)));
                for (proj_f16, 0..) |*w, idx| {
                    const h_mix = (@as(u64, idx) *% 0x9e3779b97f4a7c15) ^ 0x517cc1b727220a95;
                    const unit: f32 = (@as(f32, @floatFromInt(h_mix & 0xFFFF)) / 32767.5) - 1.0;
                    w.* = @floatCast(unit * inv_scale * 0.25);
                }
                self.proj_token_in_dim = token_in_dim;
            }
            return .{
                .ingress = &(self.fallback_ingress.?),
                .proj_buf = self.proj_buf.?,
            };
        }

        pub fn deinit(self: *MultimodalScratchCache, compute: metal.Compute) void {
            if (self.stage_buf != null or self.proj_buf != null or self.fallback_ingress != null) {
                compute.waitIdleBestEffort();
            }
            if (self.host_allocator) |alloc| {
                if (self.full_toks.len > 0) alloc.free(self.full_toks);
                if (self.mrope_planar.len > 0) alloc.free(self.mrope_planar);
                if (self.all_pos3d.len > 0) alloc.free(self.all_pos3d);
            }
            self.host_allocator = null;
            self.full_toks = &.{};
            self.mrope_planar = &.{};
            self.all_pos3d = &.{};

            if (self.stage_buf) |b| {
                compute.removeResident(&.{b}) catch |err| {
                    self.teardown_errors += 1;
                    self.last_teardown_error = err;
                };
                b.close();
                self.stage_buf = null;
            }
            if (self.stage_arena) |*a| {
                a.deinit();
                self.stage_arena = null;
            }
            self.stage_bytes = 0;

            if (self.proj_buf) |b| {
                compute.removeResident(&.{b}) catch |err| {
                    self.teardown_errors += 1;
                    self.last_teardown_error = err;
                };
                b.close();
                self.proj_buf = null;
            }
            if (self.proj_arena) |*a| {
                a.deinit();
                self.proj_arena = null;
            }
            self.proj_bytes = 0;
            self.proj_token_in_dim = 0;

            if (self.fallback_ingress) |*ing| {
                if (self.fallback_ingress_resident) {
                    compute.removeResident(&.{ing.buffer()}) catch |err| {
                        self.teardown_errors += 1;
                        self.last_teardown_error = err;
                    };
                }
                ing.deinit();
                self.fallback_ingress = null;
                self.fallback_ingress_resident = false;
            }
            self.fallback_max_tokens = 0;
            self.fallback_max_patch_dim = 0;
            self.fallback_max_mrope_tokens = 0;
        }
    };

    pub const VisualEmbedOverride = struct {
        local_start: u32,
        count: u32,
        src_bind: metal.BufferBinding,
        src_row_offset: u32,
    };

    // -----------------------------------------------------------------------
    // Core Forward Execution with All 4 ADR-0019 Loop Isolations
    // -----------------------------------------------------------------------

    pub const ForwardPhase = enum {
        auto,
        ced_encoder_only,
        ced_decoder_only,
    };

    // --- Loading & teardown (loader.zig) ---
    pub const loadFromBytes = loader_mod.loadFromBytes;
    pub const loadFromFile = loader_mod.loadFromFile;
    pub const deinit = loader_mod.deinit;
    pub const loadInternal = loader_mod.loadInternal;

    // --- Multimodal ViT & W30 LoRA/DoRA (multimodal_lora.zig) ---
    pub const baseModelShape = multimodal_lora_mod.baseModelShape;
    pub const baseLoraShape = multimodal_lora_mod.baseLoraShape;
    pub const attachLoraRegistry = multimodal_lora_mod.attachLoraRegistry;
    pub const setActiveLoraSlot = multimodal_lora_mod.setActiveLoraSlot;
    pub const setActiveLoraAdapter = multimodal_lora_mod.setActiveLoraAdapter;
    pub const selectModelAdapter = multimodal_lora_mod.selectModelAdapter;
    pub const hasActiveLora = multimodal_lora_mod.hasActiveLora;
    pub const hasActiveLoraFor = multimodal_lora_mod.hasActiveLoraFor;
    pub const hasActiveLoraMask = multimodal_lora_mod.hasActiveLoraMask;
    pub const hasActiveDoraFor = multimodal_lora_mod.hasActiveDoraFor;
    pub const beginLoraFrame = multimodal_lora_mod.beginLoraFrame;
    pub const encodeLoraSingle = multimodal_lora_mod.encodeLoraSingle;
    pub const encodeLoraBatch = multimodal_lora_mod.encodeLoraBatch;
    pub const findBaseLinearBinding = multimodal_lora_mod.findBaseLinearBinding;
    pub const validateLoraAdapters = multimodal_lora_mod.validateLoraAdapters;
    pub const calibrateLoraDora = multimodal_lora_mod.calibrateLoraDora;
    pub const hasVisionTower = multimodal_lora_mod.hasVisionTower;
    pub const visionTowerConfig = multimodal_lora_mod.visionTowerConfig;
    pub const visionOwnedWiredBytes = multimodal_lora_mod.visionOwnedWiredBytes;
    pub const visionAliasedSavedBytes = multimodal_lora_mod.visionAliasedSavedBytes;
    pub const visionPlacement = multimodal_lora_mod.visionPlacement;
    pub const visionAneCalibration = multimodal_lora_mod.visionAneCalibration;
    pub const visionEmbedCacheStats = multimodal_lora_mod.visionEmbedCacheStats;
    pub const resetVisionEmbedCacheStats = multimodal_lora_mod.resetVisionEmbedCacheStats;
    pub const computeVisionCacheKey = multimodal_lora_mod.computeVisionCacheKey;
    pub const preallocateMultimodalScratch = multimodal_lora_mod.preallocateMultimodalScratch;
    pub const tryPrefillMultimodalCached = multimodal_lora_mod.tryPrefillMultimodalCached;
    pub const prefillMultimodal = multimodal_lora_mod.prefillMultimodal;
    pub const runMultimodalPrefillChunks = multimodal_lora_mod.runMultimodalPrefillChunks;
    pub const runMultimodalPrefillChunksFromOffset = multimodal_lora_mod.runMultimodalPrefillChunksFromOffset;
    pub const prefillMultimodalVisionTower = multimodal_lora_mod.prefillMultimodalVisionTower;

    // --- Wide GPU prefill (exec_wide.zig) ---
    pub const usesWideGpuPrefill = exec_wide_mod.usesWideGpuPrefill;
    pub const prefillChunkCap = exec_wide_mod.prefillChunkCap;
    pub const prefillChunk = exec_wide_mod.prefillChunk;
    pub const waitWithTimeoutDrain = exec_wide_mod.waitWithTimeoutDrain;
    pub const estimateWideLayerDispatches = exec_wide_mod.estimateWideLayerDispatches;
    pub const maybeFlushWideFrame = exec_wide_mod.maybeFlushWideFrame;
    pub const prefillChunkWithOptions = exec_wide_mod.prefillChunkWithOptions;
    pub const preparePleLayerWide = exec_wide_mod.preparePleLayerWide;
    pub const wpPleLayerBinding = exec_wide_mod.wpPleLayerBinding;
    pub const prefillWideChunk = exec_wide_mod.prefillWideChunk;
    pub const execLayerWide = exec_wide_mod.execLayerWide;
    pub const execWideColdMoeFfn = exec_wide_mod.execWideColdMoeFfn;

    // --- Single-request execution, stats, LoopCD & commits (exec_core.zig) ---
    pub const sharedMtpSparseIndices = exec_core_mod.sharedMtpSparseIndices;
    pub const m82Runtime = exec_core_mod.m82Runtime;
    pub const m82Stats = exec_core_mod.m82Stats;
    pub const resetM82Stats = exec_core_mod.resetM82Stats;
    pub const m82EffectiveSteps = exec_core_mod.m82EffectiveSteps;
    pub const m82PhysicalLayerForStep = exec_core_mod.m82PhysicalLayerForStep;
    pub const lastStepRouterTopKForStep = exec_core_mod.lastStepRouterTopKForStep;
    pub const lastStepHiddenCaptureForLayer = exec_core_mod.lastStepHiddenCaptureForLayer;
    pub const logitsHostMut = exec_core_mod.logitsHostMut;
    pub const setLoopCdConfig = exec_core_mod.setLoopCdConfig;
    pub const getLoopCdConfig = exec_core_mod.getLoopCdConfig;
    pub const seedLoopCdPromptBytes = exec_core_mod.seedLoopCdPromptBytes;
    pub const seedLoopCdAssistantPrefixBytes = exec_core_mod.seedLoopCdAssistantPrefixBytes;
    pub const seedLoopCdStartInThink = exec_core_mod.seedLoopCdStartInThink;
    pub const observeLoopCdBytes = exec_core_mod.observeLoopCdBytes;
    pub const setLoopCdRowMaskOverride = exec_core_mod.setLoopCdRowMaskOverride;
    pub const setLoopCdRowConfigsOverride = exec_core_mod.setLoopCdRowConfigsOverride;
    pub const loopCdActiveSteps = exec_core_mod.loopCdActiveSteps;
    pub const loopCdSkippedThinkingSteps = exec_core_mod.loopCdSkippedThinkingSteps;
    pub const setShortSuffixMmaEnabled = exec_core_mod.setShortSuffixMmaEnabled;
    pub const shortSuffixMmaEnabled = exec_core_mod.shortSuffixMmaEnabled;
    pub const shortSuffixMmaDispatches = exec_core_mod.shortSuffixMmaDispatches;
    pub const setGlobalSplitKvMinLen = exec_core_mod.setGlobalSplitKvMinLen;
    pub const globalSplitKvMinLen = exec_core_mod.globalSplitKvMinLen;
    pub const globalSplitKvDispatches = exec_core_mod.globalSplitKvDispatches;
    pub const loopCdGpuContrastDispatches = exec_core_mod.loopCdGpuContrastDispatches;
    pub const contrastLoopCdLogits = exec_core_mod.contrastLoopCdLogits;
    pub const resetKvCache = exec_core_mod.resetKvCache;
    pub const serialPrefixStats = exec_core_mod.serialPrefixStats;
    pub const resetSerialPrefixStats = exec_core_mod.resetSerialPrefixStats;
    pub const serialPrefixMediaDigest = exec_core_mod.serialPrefixMediaDigest;
    pub const setSerialPrefixMediaDigest = exec_core_mod.setSerialPrefixMediaDigest;
    pub const serialPrefixSnapshotCapacity = exec_core_mod.serialPrefixSnapshotCapacity;
    pub const matchSerialPrefixLcp = exec_core_mod.matchSerialPrefixLcp;
    pub const saveSerialPrefixSnapshot = exec_core_mod.saveSerialPrefixSnapshot;
    pub const restoreSerialPrefixSnapshot = exec_core_mod.restoreSerialPrefixSnapshot;
    pub const invalidateSerialPrefixSnapshots = exec_core_mod.invalidateSerialPrefixSnapshots;
    pub const invalidateSerialPrefixSnapshotsFrom = exec_core_mod.invalidateSerialPrefixSnapshotsFrom;
    pub const recordSerialPrefixCommitRange = exec_core_mod.recordSerialPrefixCommitRange;
    pub const serialPrefixAdapterIdentity = exec_core_mod.serialPrefixAdapterIdentity;
    pub const prepareSerialPrefix = exec_core_mod.prepareSerialPrefix;
    pub const prepareSerialPrefixEx = exec_core_mod.prepareSerialPrefixEx;
    pub const prefillWithSerialDiskBoundaries = exec_core_mod.prefillWithSerialDiskBoundaries;
    pub const hashSerialPrefixTokens = exec_core_mod.hashSerialPrefixTokens;
    pub const kvRetireEnabled = exec_core_mod.kvRetireEnabled;
    pub const retiredKvChunks = exec_core_mod.retiredKvChunks;
    pub const kvRetireEvents = exec_core_mod.kvRetireEvents;
    pub const activeKvWiredBytes = exec_core_mod.activeKvWiredBytes;
    pub const retiredKvWiredBytes = exec_core_mod.retiredKvWiredBytes;
    pub const syncActiveKvTileTables = exec_core_mod.syncActiveKvTileTables;
    pub const retireOldestActiveChunk = exec_core_mod.retireOldestActiveChunk;
    pub const retireBeforeCommitRange = exec_core_mod.retireBeforeCommitRange;
    pub const retireExcessCompletedChunks = exec_core_mod.retireExcessCompletedChunks;
    pub const resetLoopIsolationStats = exec_core_mod.resetLoopIsolationStats;
    pub const loopIsolationStats = exec_core_mod.loopIsolationStats;
    pub const pleStats = exec_core_mod.pleStats;
    pub const resetPleStats = exec_core_mod.resetPleStats;
    pub const decodePhaseTimings = exec_core_mod.decodePhaseTimings;
    pub const resetDecodePhaseTimings = exec_core_mod.resetDecodePhaseTimings;

    pub fn loadTimings(self: *const GraphModel) amf.LoadTimings {
        return self.load_timings;
    }
    pub const aneAdmitRanks = exec_core_mod.aneAdmitRanks;
    pub const anePolicy = exec_core_mod.anePolicy;
    pub const aneAutoBypassed = exec_core_mod.aneAutoBypassed;
    pub const hasColdExperts = exec_core_mod.hasColdExperts;
    pub const setColdExpertMinWeight = exec_core_mod.setColdExpertMinWeight;
    pub const coldExpertMinWeight = exec_core_mod.coldExpertMinWeight;
    pub const coldExpertStats = exec_core_mod.coldExpertStats;
    pub const totalWiredBytes = exec_core_mod.totalWiredBytes;
    pub const shardCount = exec_core_mod.shardCount;
    pub const resetColdTelemetry = exec_core_mod.resetColdTelemetry;
    pub const singleExpertBytes = exec_core_mod.singleExpertBytes;
    pub const totalLayersNonExpertBytes = exec_core_mod.totalLayersNonExpertBytes;
    pub const m7Stats = exec_core_mod.m7Stats;
    pub const resetM7Stats = exec_core_mod.resetM7Stats;
    pub const encoderSummaryF32 = exec_core_mod.encoderSummaryF32;
    pub const lastDecoderHiddenF32 = exec_core_mod.lastDecoderHiddenF32;
    pub const lastFourStreamHiddenF32 = exec_core_mod.lastFourStreamHiddenF32;
    pub const evalLmHeadBatchF32 = exec_core_mod.evalLmHeadBatchF32;
    pub const readTokenEmbedF32 = exec_core_mod.readTokenEmbedF32;
    pub const hasDFlareCtxHistory = exec_core_mod.hasDFlareCtxHistory;
    pub const dflareTapCount = exec_core_mod.dflareTapCount;
    pub const dflareTargetLayerIds = exec_core_mod.dflareTargetLayerIds;
    pub const dflareTargetTaps = exec_core_mod.dflareTargetTaps;
    pub const dflareGpuTargetTaps = exec_core_mod.dflareGpuTargetTaps;
    pub const dflareGpuContextHistory = exec_core_mod.dflareGpuContextHistory;
    pub const readDFlareCtxTapF32 = exec_core_mod.readDFlareCtxTapF32;
    pub const syncDFlareTapsFromTreeNode = exec_core_mod.syncDFlareTapsFromTreeNode;
    pub const syncDFlareTapsFromRingPos = exec_core_mod.syncDFlareTapsFromRingPos;
    pub const graphDFlareContextHistoryCb = exec_core_mod.graphDFlareContextHistoryCb;
    pub const bytesPerDecodeToken = exec_core_mod.bytesPerDecodeToken;
    pub const readLogitsF16 = exec_core_mod.readLogitsF16;
    pub const readLastLogitsF16 = exec_core_mod.readLastLogitsF16;
    pub const logitsBaseBinding = exec_core_mod.logitsBaseBinding;
    pub const lastLogitsBinding = exec_core_mod.lastLogitsBinding;
    pub const readTopHiddenF16 = exec_core_mod.readTopHiddenF16;
    pub const readAuxConcatF16 = exec_core_mod.readAuxConcatF16;
    pub const sampleFromLastLogits = exec_core_mod.sampleFromLastLogits;
    pub const encodeLinearGemv = exec_core_mod.encodeLinearGemv;
    pub const encodeLinearGemvResidual = exec_core_mod.encodeLinearGemvResidual;
    pub const encodeLinearBatched = exec_core_mod.encodeLinearBatched;
    pub const encodeLinearBatchedResidual = exec_core_mod.encodeLinearBatchedResidual;
    pub const encodeLinearGemmWithTile = exec_core_mod.encodeLinearGemmWithTile;
    pub const encodeLinearGemmWithTileResidual = exec_core_mod.encodeLinearGemmWithTileResidual;
    pub const encodeLinearByModeResidual = exec_core_mod.encodeLinearByModeResidual;
    pub const qkvProjBinding = exec_core_mod.qkvProjBinding;
    pub const encodeQkvProj = exec_core_mod.encodeQkvProj;
    pub const quadProjBinding = exec_core_mod.quadProjBinding;
    pub const encodeQuadProj = exec_core_mod.encodeQuadProj;
    pub const encodeDenseGateUpAct = exec_core_mod.encodeDenseGateUpAct;
    pub const encodeResidualThenRmsNorm = exec_core_mod.encodeResidualThenRmsNorm;
    pub const prefillToken = exec_core_mod.prefillToken;
    pub const stepDecode = exec_core_mod.stepDecode;
    pub const initImatrixCollector = exec_core_mod.initImatrixCollector;
    pub const initImatrixCollectorWithOptions = exec_core_mod.initImatrixCollectorWithOptions;
    pub const collectImatrixPrompt = exec_core_mod.collectImatrixPrompt;
    pub const verifySingleAndCommit = exec_core_mod.verifySingleAndCommit;
    pub const verifyTree = exec_core_mod.verifyTree;
    pub const verifyTreeWithLoops = exec_core_mod.verifyTreeWithLoops;
    pub const commitTree = exec_core_mod.commitTree;
    pub const commitTreeKv = exec_core_mod.commitTreeKv;
    pub const draftShallowBatch = exec_core_mod.draftShallowBatch;
    pub const runForwardInternal = exec_core_mod.runForwardInternal;
    pub const runForwardInternalEx = exec_core_mod.runForwardInternalEx;
    pub const execLayerEx = exec_core_mod.execLayerEx;
    pub const applyFfnResidual = exec_core_mod.applyFfnResidual;
    pub const execGdnAttention = exec_core_mod.execGdnAttention;
    pub const execQsaAttention = exec_core_mod.execQsaAttention;
    pub const execGqaAttention = exec_core_mod.execGqaAttention;
    pub const execSwaAttention = exec_core_mod.execSwaAttention;
    pub const execMoeFfn = exec_core_mod.execMoeFfn;
    pub const encodeMoELayerDispatch = exec_core_mod.encodeMoELayerDispatch;
    pub const encodeEmbedLookupUnified = exec_core_mod.encodeEmbedLookupUnified;
    pub const encodeMoESigmoidDispatch = exec_core_mod.encodeMoESigmoidDispatch;
    pub const encodeOneBucketGateUpAfterRoute = exec_core_mod.encodeOneBucketGateUpAfterRoute;
    pub const encodeMoERoutedDownOnlyDispatch = exec_core_mod.encodeMoERoutedDownOnlyDispatch;
    pub const mapQuantOrHybridErr = exec_core_mod.mapQuantOrHybridErr;
    pub const encodeMoEFfnOnlyDispatch = exec_core_mod.encodeMoEFfnOnlyDispatch;
    pub const hasActiveStepLora = exec_core_mod.hasActiveStepLora;
    pub const execLinearWithOptionalStepLora = exec_core_mod.execLinearWithOptionalStepLora;
    pub const fillPleNgramRowIds = exec_core_mod.fillPleNgramRowIds;
    pub const prefetchInitialPleLayers = exec_core_mod.prefetchInitialPleLayers;
    pub const preparePleLayer = exec_core_mod.preparePleLayer;
    pub const pleLayerBinding = exec_core_mod.pleLayerBinding;
    pub const flushAndReopenWideFrame = exec_core_mod.flushAndReopenWideFrame;
    pub const shouldEarlyExitCpu = exec_core_mod.shouldEarlyExitCpu;
    pub const commitCoreLayersAfterEarlyExit = exec_core_mod.commitCoreLayersAfterEarlyExit;
    pub const encodeQsaCommitAccepted = exec_core_mod.encodeQsaCommitAccepted;
    pub const qsaTilePair = exec_core_mod.qsaTilePair;
    pub const encodeGqaCommitAccepted = exec_core_mod.encodeGqaCommitAccepted;
    pub const encodeSwaCommitAccepted = exec_core_mod.encodeSwaCommitAccepted;
    pub const gqaTilePair = exec_core_mod.gqaTilePair;
    pub const commitFeatureTaps = exec_core_mod.commitFeatureTaps;
    pub const encodeCommitFeatureTaps = exec_core_mod.encodeCommitFeatureTaps;
    pub const releasePendingColdPins = exec_core_mod.releasePendingColdPins;
    pub const ensureFrame = exec_core_mod.ensureFrame;
    pub const commitEarlyFrameBeforePle = exec_core_mod.commitEarlyFrameBeforePle;
    pub const flushFrame = exec_core_mod.flushFrame;

    // --- Family-specific hybrid attention/mHC/CED/Cluster paths (hybrid_families.zig) ---
    pub const encodeMhcInitStreams = hybrid_families_mod.encodeMhcInitStreams;
    pub const encodeMhcCollapseStreams = hybrid_families_mod.encodeMhcCollapseStreams;
    pub const encodeMhcPre = hybrid_families_mod.encodeMhcPre;
    pub const encodeMhcPost = hybrid_families_mod.encodeMhcPost;
    pub const encodeLayerMhcPre = hybrid_families_mod.encodeLayerMhcPre;
    pub const encodeLayerMhcPost = hybrid_families_mod.encodeLayerMhcPost;
    pub const encodeLinearByWide = hybrid_families_mod.encodeLinearByWide;
    pub const encodeDsMhcInitIfNeeded = hybrid_families_mod.encodeDsMhcInitIfNeeded;
    pub const encodeMhcCollapseAny = hybrid_families_mod.encodeMhcCollapseAny;
    pub const encodeQwen4HcInitStreams = hybrid_families_mod.encodeQwen4HcInitStreams;
    pub const encodeQwen4HcPre = hybrid_families_mod.encodeQwen4HcPre;
    pub const encodeQwen4HcPost = hybrid_families_mod.encodeQwen4HcPost;
    pub const flushPendingQwen4HcPost = hybrid_families_mod.flushPendingQwen4HcPost;
    pub const resolvePleStoreLayer = hybrid_families_mod.resolvePleStoreLayer;
    pub const buildNodeCausalContext = hybrid_families_mod.buildNodeCausalContext;
    pub const fillQwen4PleRowIds = hybrid_families_mod.fillQwen4PleRowIds;
    pub const prepareQwen4PleLayer = hybrid_families_mod.prepareQwen4PleLayer;
    pub const execQwen4PleLayer = hybrid_families_mod.execQwen4PleLayer;
    pub const qsaIdxMrope = hybrid_families_mod.qsaIdxMrope;
    pub const execQsaRealIdxPrepAndSelect = hybrid_families_mod.execQsaRealIdxPrepAndSelect;
    pub const commitQsaRealIdxAccepted = hybrid_families_mod.commitQsaRealIdxAccepted;
    pub const prepareDsV41EngramLayer = hybrid_families_mod.prepareDsV41EngramLayer;
    pub const execDsV41EngramLayer = hybrid_families_mod.execDsV41EngramLayer;
    pub const encodeDsV41WindowKvWriteLinear = hybrid_families_mod.encodeDsV41WindowKvWriteLinear;
    pub const execDsV41AttnForward = hybrid_families_mod.execDsV41AttnForward;
    pub const commitDsV41AttnAccepted = hybrid_families_mod.commitDsV41AttnAccepted;
    pub const updateCedEncoderSummaryNoBridge = hybrid_families_mod.updateCedEncoderSummaryNoBridge;
    pub const execKdaLayerForward = hybrid_families_mod.execKdaLayerForward;
    pub const execMlaDsaLayerForward = hybrid_families_mod.execMlaDsaLayerForward;
    pub const encodeMhcAddResidual = hybrid_families_mod.encodeMhcAddResidual;
    pub const prepareEngramLayer = hybrid_families_mod.prepareEngramLayer;
    pub const applyRopeHostF16 = hybrid_families_mod.applyRopeHostF16;
    pub const execMlaCsa2LayerForward = hybrid_families_mod.execMlaCsa2LayerForward;
    pub const projectCedEncoderToDecoderKv = hybrid_families_mod.projectCedEncoderToDecoderKv;
    pub const runCedDecoderInitialStep = hybrid_families_mod.runCedDecoderInitialStep;
    pub const execClusterMoeFfn = hybrid_families_mod.execClusterMoeFfn;
};

pub fn readFloatElem(raw: []const u8, dt: amf.DType, idx: usize) f32 {
    return switch (dt) {
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)))),
        .bf16 => quant.bf16ToF32(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)),
        .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
        else => 0.0,
    };
}

pub fn decodeMatrixRowF32(
    entry: *const amf.TensorEntry,
    dt: amf.DType,
    raw: []const u8,
    row_idx: usize,
    cols: usize,
    out_row: []f32,
) GraphLoadError!void {
    switch (dt) {
        .f16 => {
            const base = row_idx * cols * 2;
            for (0..cols) |c| {
                const bits = std.mem.readInt(u16, raw[base + c * 2 ..][0..2], .little);
                out_row[c] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            const base = row_idx * cols * 2;
            for (0..cols) |c| {
                const bits = std.mem.readInt(u16, raw[base + c * 2 ..][0..2], .little);
                out_row[c] = quant.bf16ToF32(bits);
            }
        },
        .f32 => {
            const base = row_idx * cols * 4;
            for (0..cols) |c| {
                out_row[c] = @bitCast(std.mem.readInt(u32, raw[base + c * 4 ..][0..4], .little));
            }
        },
        .q4_affine, .q3_affine, .q2_affine => {
            const gs: usize = if (entry.group_size > 0) entry.group_size else 64;
            if (gs != 64 or (cols % 64) != 0) return error.UnsupportedDType;
            const groups = cols / 64;
            const grp_code_bytes: usize = switch (dt) {
                .q4_affine => 32,
                .q3_affine => 24,
                .q2_affine => 16,
                else => unreachable,
            };
            const row_code_base = row_idx * groups * grp_code_bytes;
            const row_param_base: usize = @as(usize, @intCast(entry.params_offset)) + row_idx * groups * 4;
            for (0..groups) |g| {
                const sb_off = row_param_base + g * 4;
                const sb: quant.ScaleBias = .{
                    .scale = @bitCast(std.mem.readInt(u16, raw[sb_off + 0 ..][0..2], .little)),
                    .bias = @bitCast(std.mem.readInt(u16, raw[sb_off + 2 ..][0..2], .little)),
                };
                const dst: *[64]f32 = out_row[g * 64 ..][0..64];
                const src = raw[row_code_base + g * grp_code_bytes ..];
                switch (dt) {
                    .q4_affine => quant.QuantOps(.{ .bits = .q4, .group_size = 64 }).dequantizeGroup(src[0..32], sb, dst),
                    .q3_affine => quant.QuantOps(.{ .bits = .q3, .group_size = 64 }).dequantizeGroup(src[0..24], sb, dst),
                    .q2_affine => quant.QuantOps(.{ .bits = .q2, .group_size = 64 }).dequantizeGroup(src[0..16], sb, dst),
                    else => unreachable,
                }
            }
        },
        else => return error.UnsupportedDType,
    }
}

/// Self-contained 16 KiB-aligned wired `CpuMoeExpertStore` loader over an `.amf`
/// file or memory buffer for a specific rank's owned experts (`X2`/`X3` `peer-worker`
/// and rank-0 local expert evaluation). Zero dynamic heap allocations during eval!
pub const LoadedCpuMoeStore = struct {
    arena: arena_mod.WiredArena,
    entries: []expert_parallel.CpuExpertEntry,
    scratch_act_f32: []f32,
    store: expert_parallel.CpuMoeExpertStore,

    pub fn loadFromFile(
        allocator: std.mem.Allocator,
        amf_path: [:0]const u8,
        config: GraphConfig,
        plan: expert_parallel.ExpertPartitionPlan,
        budget_override: ?budget_mod.Budget,
    ) GraphLoadError!LoadedCpuMoeStore {
        return loadFromFileWithVerifyCrc(allocator, amf_path, config, plan, budget_override, true);
    }

    pub fn loadFromFileWithVerifyCrc(
        allocator: std.mem.Allocator,
        amf_path: [:0]const u8,
        config: GraphConfig,
        plan: expert_parallel.ExpertPartitionPlan,
        budget_override: ?budget_mod.Budget,
        verify_crcs: bool,
    ) GraphLoadError!LoadedCpuMoeStore {
        var amf_file = try amf.AmfFile.open(allocator, amf_path);
        defer amf_file.close(allocator);
        return loadFromSource(allocator, .{ .file = .{ .file = &amf_file, .path = amf_path } }, config, plan, budget_override, verify_crcs);
    }

    pub fn loadFromBytes(
        allocator: std.mem.Allocator,
        amf_bytes: []const u8,
        config: GraphConfig,
        plan: expert_parallel.ExpertPartitionPlan,
        budget_override: ?budget_mod.Budget,
    ) GraphLoadError!LoadedCpuMoeStore {
        var parsed = try amf.parse(allocator, amf_bytes);
        defer parsed.deinit(allocator);
        return loadFromSource(allocator, .{ .bytes = .{ .parsed = &parsed, .raw = amf_bytes } }, config, plan, budget_override, true);
    }

    fn loadFromSource(
        allocator: std.mem.Allocator,
        source: GraphModel.AmfSource,
        config: GraphConfig,
        plan: expert_parallel.ExpertPartitionPlan,
        budget_override: ?budget_mod.Budget,
        verify_crcs: bool,
    ) GraphLoadError!LoadedCpuMoeStore {
        if (!config.hasMoeFfn()) return error.InvalidConfig;
        const num_layers: usize = config.num_hidden_layers;
        const num_experts: usize = config.num_experts;
        var name_buf: [160]u8 = undefined;

        var total_bytes: usize = 0;
        var local_blob_count: usize = 0;
        for (0..num_layers) |l| {
            if (config.layerFfnKind(l) != .moe_swiglu) continue;
            for (0..num_experts) |e| {
                if (!plan.isLocal(@intCast(e))) continue;
                const gn = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }) catch unreachable;
                const ge = source.findWithWeight(gn) orelse return error.MissingTensor;
                const un = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }) catch unreachable;
                const ue = source.findWithWeight(un) orelse return error.MissingTensor;
                const dn = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }) catch unreachable;
                const de = source.findWithWeight(dn) orelse return error.MissingTensor;
                total_bytes += try page.alignUp(@intCast(ge.blob_bytes));
                total_bytes += try page.alignUp(@intCast(ue.blob_bytes));
                total_bytes += try page.alignUp(@intCast(de.blob_bytes));
                local_blob_count += 3;
            }
        }
        const arena_bytes = try page.alignUp(@max(total_bytes, page.APPLE_PAGE_SIZE));
        const wired_budget = budget_override orelse blk: {
            const facts = try sysinfo.Facts.read();
            break :blk budget_mod.Budget.compute(.{
                .memory_bytes = facts.memory_bytes,
                .user_wire_limit = facts.user_wire_limit,
                .global_user_wire_limit = facts.global_user_wire_limit,
                .gpu_working_set_bytes = facts.memory_bytes,
                .configured_cap = null,
                .headroom_bytes = budget_mod.DEFAULT_HEADROOM_BYTES,
            });
        };
        var w_arena = try arena_mod.WiredArena.init(arena_bytes, wired_budget);
        errdefer w_arena.deinit();

        const entries = try allocator.alloc(expert_parallel.CpuExpertEntry, num_layers * num_experts);
        errdefer allocator.free(entries);
        @memset(entries, .{
            .present = false,
            .dtype = .q4_affine,
            .weights = std.mem.zeroes(expert_parallel.CpuExpertWeights),
        });

        const file_specs: ?[]amf.BlobLoadSpec = if (source == .file and local_blob_count > 0)
            try allocator.alloc(amf.BlobLoadSpec, local_blob_count)
        else
            null;
        defer if (file_specs) |fs| allocator.free(fs);
        var spec_i: usize = 0;

        for (0..num_layers) |l| {
            if (config.layerFfnKind(l) != .moe_swiglu) continue;
            for (0..num_experts) |e| {
                if (!plan.isLocal(@intCast(e))) continue;
                const gn = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.gate_proj", .{ l, e }) catch unreachable;
                const ge = source.findWithWeight(gn) orelse return error.MissingTensor;
                const un = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.up_proj", .{ l, e }) catch unreachable;
                const ue = source.findWithWeight(un) orelse return error.MissingTensor;
                const dn = std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.{d}.down_proj", .{ l, e }) catch unreachable;
                const de = source.findWithWeight(dn) orelse return error.MissingTensor;
                const wdt = amfToWeightDType(try ge.dataType()) orelse return error.UnsupportedDType;
                const g_raw = if (file_specs) |fs| blk: {
                    const dst = try w_arena.allocPages(@intCast(ge.blob_bytes));
                    fs[spec_i] = .{ .file_offset = ge.blob_offset, .dst = dst, .expected_crc32 = ge.blob_crc32 };
                    spec_i += 1;
                    break :blk dst;
                } else try source.loadIntoArenaOpt(ge, &w_arena, verify_crcs);
                const u_raw = if (file_specs) |fs| blk: {
                    const dst = try w_arena.allocPages(@intCast(ue.blob_bytes));
                    fs[spec_i] = .{ .file_offset = ue.blob_offset, .dst = dst, .expected_crc32 = ue.blob_crc32 };
                    spec_i += 1;
                    break :blk dst;
                } else try source.loadIntoArenaOpt(ue, &w_arena, verify_crcs);
                const d_raw = if (file_specs) |fs| blk: {
                    const dst = try w_arena.allocPages(@intCast(de.blob_bytes));
                    fs[spec_i] = .{ .file_offset = de.blob_offset, .dst = dst, .expected_crc32 = de.blob_crc32 };
                    spec_i += 1;
                    break :blk dst;
                } else try source.loadIntoArenaOpt(de, &w_arena, verify_crcs);
                const g_off = w_arena.offsetOf(g_raw.ptr);
                const u_off = w_arena.offsetOf(u_raw.ptr);
                const d_off = w_arena.offsetOf(d_raw.ptr);
                entries[l * num_experts + e] = .{
                    .present = true,
                    .dtype = wdt,
                    .weights = .{
                        .gate_weight_offset = g_off,
                        .gate_sb_offset = if (wdt.isQuantized()) g_off + ge.params_offset else 0,
                        .up_weight_offset = u_off,
                        .up_sb_offset = if (wdt.isQuantized()) u_off + ue.params_offset else 0,
                        .down_weight_offset = d_off,
                        .down_sb_offset = if (wdt.isQuantized()) d_off + de.params_offset else 0,
                    },
                };
            }
        }
        if (file_specs) |fs| {
            try source.file.file.loadBlobSpecs(allocator, fs[0..spec_i], .{ .verify_crcs = verify_crcs });
        }
        const scratch_act_f32 = try allocator.alloc(f32, config.moe_intermediate_size);
        errdefer allocator.free(scratch_act_f32);
        @memset(scratch_act_f32, 0.0);
        const store = try expert_parallel.CpuMoeExpertStore.init(
            @intCast(num_layers),
            @intCast(num_experts),
            config.hidden_size,
            config.moe_intermediate_size,
            w_arena.bytes(),
            entries,
            scratch_act_f32,
        );
        return .{
            .arena = w_arena,
            .entries = entries,
            .scratch_act_f32 = scratch_act_f32,
            .store = store,
        };
    }

    pub fn backend(self: *LoadedCpuMoeStore) expert_parallel.ExpertEvalBackend {
        return self.store.backend();
    }

    pub fn deinit(self: *LoadedCpuMoeStore, allocator: std.mem.Allocator) void {
        allocator.free(self.scratch_act_f32);
        allocator.free(self.entries);
        self.arena.deinit();
    }
};
