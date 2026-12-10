//! Composable Architecture Graph Engine (`W9`/`W10`/`W11`/`G10`-`G30`, ADR-0015..0028).
//!
//! Thin public facade re-exporting all responsibility-scoped submodules under
//! `src/model/graph/` with zero behavior or ABI change.

const config = @import("graph/config.zig");
const model_types = @import("graph/model_types.zig");
const loader = @import("graph/loader.zig");
const multimodal_lora = @import("graph/multimodal_lora.zig");
const exec_wide = @import("graph/exec_wide.zig");
const exec_core = @import("graph/exec_core.zig");
const hybrid_families = @import("graph/hybrid_families.zig");
const batch_runtime = @import("graph/batch_runtime.zig");
const synth_fixtures = @import("graph/synth_fixtures.zig");
pub const disk_prefix = @import("graph/disk_prefix.zig");

// Architecture operator enums & config (`graph/config.zig`)
pub const BackboneKind = config.BackboneKind;
pub const DsaIndexerMode = config.DsaIndexerMode;
pub const AttentionKind = config.AttentionKind;
pub const FfnKind = config.FfnKind;
pub const ResidualKind = config.ResidualKind;
pub const MemoryLookupKind = config.MemoryLookupKind;
pub const LoopMode = config.LoopMode;
pub const LoopAdapterKind = config.LoopAdapterKind;
pub const EarlyExitGateKind = config.EarlyExitGateKind;
pub const AdapterProjKind = config.AdapterProjKind;
pub const LoopSchedule = config.LoopSchedule;
pub const OperatorAxes = config.OperatorAxes;
pub const GraphConfig = config.GraphConfig;

// Model types, options, stats, errors & executor (`graph/model_types.zig`)
pub const GraphLoadOptions = model_types.GraphLoadOptions;
pub const AnePolicy = model_types.AnePolicy;
pub const AneAutoGate = model_types.AneAutoGate;
pub const M7Stats = model_types.M7Stats;
pub const DecodePhaseTimings = model_types.DecodePhaseTimings;
pub const LoopIsolationStats = model_types.LoopIsolationStats;
pub const GraphLoadError = model_types.GraphLoadError;
pub const GraphStepError = model_types.GraphStepError;
pub const WeightShard = model_types.WeightShard;
pub const PleRuntime = model_types.PleRuntime;
pub const GraphModel = model_types.GraphModel;
pub const LoadedCpuMoeStore = model_types.LoadedCpuMoeStore;

// Continuous batching runtime (`graph/batch_runtime.zig`)
pub const GraphBatchConfig = batch_runtime.GraphBatchConfig;
pub const GraphBatchStats = batch_runtime.GraphBatchStats;
pub const GraphBatchError = batch_runtime.GraphBatchError;
pub const GraphBatchRuntime = batch_runtime.GraphBatchRuntime;

// Synthetic `.amf` fixture builders & temp-dir helpers (`graph/synth_fixtures.zig`)
pub const TestTensorBlob = synth_fixtures.TestTensorBlob;
pub const buildTestAmf = synth_fixtures.buildTestAmf;
pub const SynthQwen4BenchSpec = synth_fixtures.SynthQwen4BenchSpec;
pub const SynthQwen4Bundle = synth_fixtures.SynthQwen4Bundle;
pub const buildSynthQwen4Bundle = synth_fixtures.buildSynthQwen4Bundle;
pub const SynthLoopDenseBenchSpec = synth_fixtures.SynthLoopDenseBenchSpec;
pub const SynthLoopDenseBundle = synth_fixtures.SynthLoopDenseBundle;
pub const buildSynthLoopDenseBundle = synth_fixtures.buildSynthLoopDenseBundle;
pub const makeTestTempDir = synth_fixtures.makeTestTempDir;
pub const removeTestFile = synth_fixtures.removeTestFile;
pub const removeTestDir = synth_fixtures.removeTestDir;
pub const SynthDeepSeek41Spec = synth_fixtures.SynthDeepSeek41Spec;
pub const SynthDeepSeek41Bundle = synth_fixtures.SynthDeepSeek41Bundle;
pub const buildSynthDeepSeek41Bundle = synth_fixtures.buildSynthDeepSeek41Bundle;
pub const SynthVisionTowerSpec = synth_fixtures.SynthVisionTowerSpec;
pub const buildSynthVisionTowerAmfBytes = synth_fixtures.buildSynthVisionTowerAmfBytes;
pub const SynthInkling2LoopBundle = synth_fixtures.SynthInkling2LoopBundle;
pub const buildSynthInkling2LoopBundle = synth_fixtures.buildSynthInkling2LoopBundle;
pub const buildSynthGlm5VisionSidecarAmfBytes = synth_fixtures.buildSynthGlm5VisionSidecarAmfBytes;

test {
    comptime {
        _ = config;
        _ = model_types;
        _ = loader;
        _ = multimodal_lora;
        _ = exec_wide;
        _ = exec_core;
        _ = hybrid_families;
        _ = batch_runtime;
        _ = synth_fixtures;
        _ = disk_prefix;
        _ = @import("graph/predictor.zig");
        _ = @import("graph/tests_core.zig");
        _ = @import("graph/tests_families.zig");
    }
}
