//! End-to-end Qwen3-MoE and Qwen3-Dense inference engine facade.
//!
//! Preserves 100% of the public `src/model/qwen3.zig` API while decomposing the
//! implementation into single-responsibility sub-modules (`ADR-0028` `M9.10`):
//!
//! - `qwen3/config_loader.zig`: `ModelArch`, `ModelConfig`, `LoadOptions`,
//!   tensor bindings, `Qwen3Model` state layout, KV cache lifecycle, and `.amf`
//!   wired weight loader.
//! - `qwen3/gpu_ane_exec.zig`: Metal 4 GPU single-token decode, wide prefill,
//!   speculative tree verification, cold-expert NVMe streaming, embeddings &
//!   reranking, and hybrid ANE/GPU wavefront execution.
//! - `qwen3/sme2_lora.zig`: ARMv9.2 `SME2` dense/MoE execution, pure-CPU draft
//!   batching, L2-resident router prediction & calibration, `W19` multi-LoRA
//!   single-request paths, and `.amf` `sme2_panel64` repacking.
//! - `qwen3/batch_runtime.zig`: `Qwen3BatchRuntime` continuous batching,
//!   `PrefixCache` CoW, ChatML boundary checkpoints, and multi-LoRA batching
//!   (backed by `src/model/batch_slot_common.zig`).
//! - `qwen3/synth_tests.zig`: `SynthDTypeSpec`, `buildSyntheticAmfImageWithSpec`,
//!   FP32 CPU reference transformer, and `qwen3` unit tests.

pub const lora = @import("lora.zig");
pub const embed_rerank = @import("embed_rerank.zig");

const config_loader = @import("qwen3/config_loader.zig");
const gpu_ane_exec = @import("qwen3/gpu_ane_exec.zig");
const sme2_lora = @import("qwen3/sme2_lora.zig");
const batch_runtime = @import("qwen3/batch_runtime.zig");
const synth_tests = @import("qwen3/synth_tests.zig");
const batch_slot_common = @import("batch_slot_common.zig");

// Configuration, options, errors, and tensor bindings
pub const SmeRouterMode = config_loader.SmeRouterMode;
pub const RouterPredBackend = config_loader.RouterPredBackend;
pub const SmeRouterCalibration = config_loader.SmeRouterCalibration;
pub const PrefillMode = config_loader.PrefillMode;
pub const GpuPrefillMode = config_loader.GpuPrefillMode;
pub const PrefillChunkOptions = config_loader.PrefillChunkOptions;
pub const ModelArch = config_loader.ModelArch;
pub const ModelConfig = config_loader.ModelConfig;
pub const MAX_EXPERT_PRED_LAYERS = config_loader.MAX_EXPERT_PRED_LAYERS;
pub const defaultEagle3AuxLayerIds = config_loader.defaultEagle3AuxLayerIds;
pub const LoadOptions = config_loader.LoadOptions;
pub const LoadError = config_loader.LoadError;
pub const StepError = config_loader.StepError;
pub const VerifyTreeResult = config_loader.VerifyTreeResult;
pub const ColdExpertStats = config_loader.ColdExpertStats;
pub const HybridPrefillOptions = config_loader.HybridPrefillOptions;
pub const HybridPrefillResult = config_loader.HybridPrefillResult;
pub const AneOProjHook = config_loader.AneOProjHook;
pub const LinearBinding = config_loader.LinearBinding;
pub const NormBinding = config_loader.NormBinding;

// Core Qwen3 model runtime
pub const Qwen3Model = config_loader.Qwen3Model;

// Continuous-batching runtime
pub const BatchRuntimeConfig = batch_runtime.BatchRuntimeConfig;
pub const BatchRuntimeStats = batch_runtime.BatchRuntimeStats;
pub const BatchRuntimeError = batch_runtime.BatchRuntimeError;
pub const Qwen3BatchRuntime = batch_runtime.Qwen3BatchRuntime;

// SME2 repacking utilities
pub const RepackTargets = sme2_lora.RepackTargets;
pub const repackAmfBytesToSme2 = sme2_lora.repackAmfBytesToSme2;

// Synthetic `.amf` test fixture builder
pub const SynthDTypeSpec = synth_tests.SynthDTypeSpec;
pub const buildSyntheticAmfImageWithSpec = synth_tests.buildSyntheticAmfImageWithSpec;

test {
    comptime {
        _ = lora;
        _ = embed_rerank;
        _ = batch_slot_common;
        _ = config_loader;
        _ = gpu_ane_exec;
        _ = sme2_lora;
        _ = batch_runtime;
        _ = synth_tests;
    }
}
