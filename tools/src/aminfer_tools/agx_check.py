"""Offline Metal AGX (`applegpu_g16g` / `applegpu_g13g`) register & spill regression checker (M9.18, G32).

Pure standard-library Python implementation (ADR-0001). Compiles target
`src/kernels/*.metal` sources with `xcrun -sdk macosx metal` matching `build.zig`,
lowers specialized pipelines via `xcrun metal-tt` using `.mtl4-json` scripts inside
a temporary directory, parses the inner Apple GPU Mach-O `__GPU_METADATA,__compute`
FlatBuffer (`AGCCodeGenerator.CompileReply`), and fails closed on stack spills or
missing/unparseable metadata.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass

SCHEMA_VERSION = "agx-check-v1"
DEFAULT_ARCH = "applegpu_g16g"
DEFAULT_MAX_SPILL_BYTES = 0
MACOS_MIN_VERSION = "26.0"

_MH_MAGIC_64 = 0xFEEDFACF
_FAT_MAGIC = 0xCAFEBABE
_FAT_CIGAM = 0xBEBAFECA
_LC_SEGMENT_64 = 0x19
_MACHO_HEADER_64_STRUCT = struct.Struct("<IIIIIIII")
_LOAD_CMD_HEADER_STRUCT = struct.Struct("<II")
_SEGMENT_CMD_64_STRUCT = struct.Struct("<16sQQQQIIII")
_SECTION_64_STRUCT = struct.Struct("<16s16sQQIIIIIIII")

# AGCCodeGenerator.CompileReply / ShaderInfo / ComputeKernelInfo FlatBuffers slots
# verified against MetalToolchain libapplegpu-nt.dylib BFBS reflection schema.
_REPLY_SLOT_COMMON_INFO = 0
_REPLY_SLOT_COMPUTE_INFO = 3
_COMPUTE_SLOT_NAME = 1
_SHADER_SLOT_TEMPORARY_REGISTER_COUNT = 0
_SHADER_SLOT_SHARED_REGISTER_COUNT = 1
_SHADER_SLOT_SPILL_BUFFER_BYTES = 14
_SHADER_SLOT_USER_LOCAL_MEMORY_BYTES = 28
_SHADER_SLOT_TI_SPILL_BUFFER_BYTES = 31

_FC_TYPE_ALIASES: dict[str, str] = {
    "u32": "ConstantUInt",
    "uint": "ConstantUInt",
    "constantuint": "ConstantUInt",
    "i32": "ConstantInt",
    "int": "ConstantInt",
    "constantint": "ConstantInt",
    "bool": "ConstantBool",
    "constantbool": "ConstantBool",
    "f16": "ConstantHalf",
    "half": "ConstantHalf",
    "constanthalf": "ConstantHalf",
    "f32": "ConstantFloat",
    "float": "ConstantFloat",
    "constantfloat": "ConstantFloat",
    "u16": "ConstantUShort",
    "ushort": "ConstantUShort",
    "constantushort": "ConstantUShort",
    "i16": "ConstantShort",
    "short": "ConstantShort",
    "constantshort": "ConstantShort",
    "u64": "ConstantULong",
    "ulong": "ConstantULong",
    "constantulong": "ConstantULong",
    "i64": "ConstantLong",
    "long": "ConstantLong",
    "constantlong": "ConstantLong",
}


class AgxCheckError(RuntimeError):
    """Raised when toolchain execution, input resolution, or Mach-O parsing fails."""


class AgxMetadataError(AgxCheckError):
    """Raised when Mach-O or AGX `__GPU_METADATA` cannot be parsed fail-closed."""


@dataclass(frozen=True)
class FunctionConstant:
    """Metal `[[function_constant(index)]]` specialization value."""

    index: int
    kind: str
    value: int | float | bool

    def to_mtl4_constant(self) -> dict[str, object]:
        """Serialize as an `Mtl4.FunctionConstantValue` JSON entry."""
        if self.index < 0:
            raise ValueError(
                f"function_constant index must be non-negative, got {self.index}"
            )
        value_type = _FC_TYPE_ALIASES.get(self.kind.strip().lower())
        if value_type is None:
            raise ValueError(f"unsupported function_constant type {self.kind!r}")
        if value_type == "ConstantBool":
            payload: int | float | bool = bool(self.value)
        elif value_type in ("ConstantHalf", "ConstantFloat"):
            payload = float(self.value)
        else:
            payload = int(self.value)
        return {
            "id_type": "FunctionConstantIndex",
            "id": {"data": self.index},
            "value_type": value_type,
            "value": {"data": payload},
        }


@dataclass(frozen=True)
class KernelSpec:
    """Declarative specification for one specialized Metal compute pipeline."""

    label: str
    metal_file: str
    kernel_name: str
    function_constants: tuple[FunctionConstant, ...] = ()
    max_spill_bytes: int = 0
    max_gpr: int | None = None


@dataclass(frozen=True)
class AgxKernelMetrics:
    """Per-kernel AGX register, spill, local memory, and code-size metrics."""

    gpr: int
    uniform_gpr: int
    stack_spill_bytes: int
    ti_spill_bytes: int
    threadgroup_mem_bytes: int
    text_bytes: int
    entry_symbol: str = "agc.main"

    def to_dict(self) -> dict[str, object]:
        """Convert metrics to a JSON-serializable dictionary."""
        return {
            "gpr": self.gpr,
            "uniform_gpr": self.uniform_gpr,
            "stack_spill_bytes": self.stack_spill_bytes,
            "ti_spill_bytes": self.ti_spill_bytes,
            "threadgroup_mem_bytes": self.threadgroup_mem_bytes,
            "text_bytes": self.text_bytes,
            "entry_symbol": self.entry_symbol,
        }


@dataclass(frozen=True)
class KernelCheckResult:
    """Verification outcome for one `(arch, KernelSpec)` target."""

    arch: str
    spec: KernelSpec
    metrics: AgxKernelMetrics
    max_spill_limit: int
    passed: bool
    failure_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Convert result to a JSON-serializable dictionary."""
        return {
            "arch": self.arch,
            "label": self.spec.label,
            "metal_file": self.spec.metal_file,
            "kernel_name": self.spec.kernel_name,
            "function_constants": [
                {"index": fc.index, "kind": fc.kind, "value": fc.value}
                for fc in self.spec.function_constants
            ],
            "max_spill_limit": self.max_spill_limit,
            "max_gpr_limit": self.spec.max_gpr,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            **self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class AgxCheckReport:
    """Aggregated offline `metal-tt` register/spill check report."""

    schema_version: str
    arches: tuple[str, ...]
    repo_root: str
    max_spill_override: int | None
    report_only: bool
    all_passed: bool
    exit_code: int
    results: tuple[KernelCheckResult, ...]

    def to_dict(self) -> dict[str, object]:
        """Convert report to a JSON-serializable dictionary."""
        failing = [r for r in self.results if not r.passed]
        return {
            "schema_version": self.schema_version,
            "arches": list(self.arches),
            "repo_root": self.repo_root,
            "max_spill_override": self.max_spill_override,
            "report_only": self.report_only,
            "all_passed": self.all_passed,
            "exit_code": self.exit_code,
            "checked_count": len(self.results),
            "passed_count": len(self.results) - len(failing),
            "failed_count": len(failing),
            "results": [r.to_dict() for r in self.results],
        }


_FC_HC_Q4: tuple[FunctionConstant, ...] = (
    FunctionConstant(8, "u32", 4),
    FunctionConstant(9, "u32", 64),
    FunctionConstant(10, "bool", False),
)
_FC_HC_STAGE1_Q4: tuple[FunctionConstant, ...] = (
    *_FC_HC_Q4,
    FunctionConstant(11, "uint", 1),
)
_FC_Q4_G64: tuple[FunctionConstant, ...] = (
    FunctionConstant(0, "u32", 4),
    FunctionConstant(1, "u32", 64),
)
_FC_Q3_G64: tuple[FunctionConstant, ...] = (
    FunctionConstant(0, "u32", 3),
    FunctionConstant(1, "u32", 64),
)
_FC_Q2_G64: tuple[FunctionConstant, ...] = (
    FunctionConstant(0, "u32", 2),
    FunctionConstant(1, "u32", 64),
)
_FC_QUAD_Q4: tuple[FunctionConstant, ...] = (
    FunctionConstant(0, "u32", 4),
    FunctionConstant(1, "u32", 64),
    FunctionConstant(2, "bool", False),
)
_FC_QUAD_Q3: tuple[FunctionConstant, ...] = (
    FunctionConstant(0, "u32", 3),
    FunctionConstant(1, "u32", 64),
    FunctionConstant(2, "bool", False),
)
_FC_QUAD_Q2: tuple[FunctionConstant, ...] = (
    FunctionConstant(0, "u32", 2),
    FunctionConstant(1, "u32", 64),
    FunctionConstant(2, "bool", False),
)
_FC_SS_Q4: tuple[FunctionConstant, ...] = (FunctionConstant(8, "u32", 0),)
_FC_SS_Q3: tuple[FunctionConstant, ...] = (FunctionConstant(8, "u32", 1),)
_FC_SS_Q2: tuple[FunctionConstant, ...] = (FunctionConstant(8, "u32", 2),)
_FC_SS_IQ3: tuple[FunctionConstant, ...] = (FunctionConstant(8, "u32", 3),)

# 19 hot kernels from the 2026-12-07 AGX audit (`docs/benchmarks/results.md:8789-8818`).
DEFAULT_KERNEL_MANIFEST: tuple[KernelSpec, ...] = (
    KernelSpec(
        label="ami_qwen4_hc_stage1_batch",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_qwen4_hc_stage1_batch",
        function_constants=_FC_HC_STAGE1_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="ami_moe_gate_up_swiglu",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_gate_up_swiglu",
        function_constants=_FC_Q4_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="ami_qwen4_hc_stage2_batch",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_qwen4_hc_stage2_batch",
        function_constants=_FC_HC_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="ami_qwen4_hc_stage1_gemv",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_qwen4_hc_stage1_gemv",
        function_constants=_FC_HC_STAGE1_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="ami_moe_down_proj",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_down_proj",
        function_constants=_FC_Q4_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_shared_gate_up_q4",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_shared_gate_up_swiglu",
        function_constants=_FC_Q4_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_shared_down_accum_q4",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_shared_down_accum",
        function_constants=_FC_Q4_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dequant_gemv_q4_ref",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemv",
        function_constants=_FC_Q4_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dequant_gemv_batch_q4_ref",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemv_batch",
        function_constants=_FC_Q4_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="fused_quad_gemv_q4",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_fused_quad_gemv",
        function_constants=_FC_QUAD_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="fused_quad_gemv_batch_q4",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_fused_quad_gemv_batch",
        function_constants=_FC_QUAD_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="qwen4_hc_stage2_gemv_q4",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_qwen4_hc_stage2_gemv",
        function_constants=_FC_HC_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="gdn_decode_d128_bf16",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_gdn_decode",
        function_constants=(
            FunctionConstant(0, "u32", 128),
            FunctionConstant(1, "bool", True),
        ),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="gdn_decode_d128_f16",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_gdn_decode",
        function_constants=(
            FunctionConstant(0, "u32", 128),
            FunctionConstant(1, "bool", False),
        ),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="gdn_tree_verify_d128",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_gdn_tree_verify",
        function_constants=(FunctionConstant(0, "u32", 128),),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="gdn_prefill_d128",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_gdn_prefill",
        function_constants=(FunctionConstant(0, "u32", 128),),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="gdn_conv1d_silu",
        metal_file="src/kernels/hybrid_ops.metal",
        kernel_name="ami_gdn_conv1d_silu",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflare_block_gqa_attn",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflare_block_gqa_attn",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflash2_grouped_conv",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflash2_grouped_conv",
        function_constants=(),
        max_spill_bytes=0,
    ),
)

VALID_AGX_SUITES: tuple[str, ...] = ("baseline", "dmtp", "g30", "g34", "all")

# M9.20 DMTP / DFlash2-HC GPU kernels in `src/kernels/dflare_gpu.metal` (kept separate
# from `DEFAULT_KERNEL_MANIFEST` so the 19-kernel / 38/38 baseline gate remains unchanged).
DMTP_KERNEL_MANIFEST: tuple[KernelSpec, ...] = (
    KernelSpec(
        label="dflare_mix_taps_rmsnorm",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflare_mix_taps_rmsnorm",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflare_seed_block",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflare_seed_block",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflare_rmsnorm_rows",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflare_rmsnorm_rows",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflare_qk_norm_rope",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflare_qk_norm_rope",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflare_ctx_kv_norm_rope_store",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflare_ctx_kv_norm_rope_store",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflare_block_gqa_attn",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflare_block_gqa_attn",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflash2_grouped_conv",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflash2_grouped_conv",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflash2_topk_unary_logits",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflash2_topk_unary_logits",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflash2_selector_score_edges",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflash2_selector_score_edges",
        function_constants=(),
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dflash2_selector_walk_path",
        metal_file="src/kernels/dflare_gpu.metal",
        kernel_name="dflash2_selector_walk_path",
        function_constants=(),
        max_spill_bytes=0,
    ),
)

# G30 short-suffix SRAM-MMA MoE prefill kernels (`src/kernels/moe_ffn.metal`,
# `function_constant(8)` in `{0: q4_affine, 1: q3_affine, 2: q2_affine, 3: iq3_xxs}`).
# Kept in a dedicated manifest alongside `DMTP_KERNEL_MANIFEST` so the 19-kernel
# baseline suite stays unchanged while `--suite g30` and `--suite all` gate all 8
# specializations permanently at 0 B spill across `applegpu_g16g` & `applegpu_g13g`.
G30_KERNEL_MANIFEST: tuple[KernelSpec, ...] = (
    KernelSpec(
        label="moe_ss_gu_q4",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_short_suffix_gate_up_mma",
        function_constants=_FC_SS_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_ss_gu_q3",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_short_suffix_gate_up_mma",
        function_constants=_FC_SS_Q3,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_ss_gu_q2",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_short_suffix_gate_up_mma",
        function_constants=_FC_SS_Q2,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_ss_gu_iq3",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_short_suffix_gate_up_mma",
        function_constants=_FC_SS_IQ3,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_ss_dn_q4",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_short_suffix_down_mma",
        function_constants=_FC_SS_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_ss_dn_q3",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_short_suffix_down_mma",
        function_constants=_FC_SS_Q3,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_ss_dn_q2",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_short_suffix_down_mma",
        function_constants=_FC_SS_Q2,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="moe_ss_dn_iq3",
        metal_file="src/kernels/moe_ffn.metal",
        kernel_name="ami_moe_short_suffix_down_mma",
        function_constants=_FC_SS_IQ3,
        max_spill_bytes=0,
    ),
)

# M9.20.2 (G34, ADR-0032) dequant kernels: C3 aligned-u32 Q3 loads (`ami_dequant_gemv`,
# `ami_fused_quad_gemv`, `ami_dequant_gemv_batch`, `ami_fused_quad_gemv_batch`),
# C1 zero-spill `ROWS_PER_SG=1, tile_m=16` batched GEMV (`q4`/`q3`/`q2`), and
# D1-lite vectorized `half4` `Bs` wide GEMM (`q4`/`q3`). Kept outside the
# 19-kernel `DEFAULT_KERNEL_MANIFEST` baseline while gated by `--suite g34` and `--suite all`.
G34_KERNEL_MANIFEST: tuple[KernelSpec, ...] = (
    KernelSpec(
        label="dequant_gemv_q3",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemv",
        function_constants=_FC_Q3_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="fused_quad_gemv_q3",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_fused_quad_gemv",
        function_constants=_FC_QUAD_Q3,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dequant_gemv_batch_q3",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemv_batch",
        function_constants=_FC_Q3_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="fused_quad_gemv_batch_q3",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_fused_quad_gemv_batch",
        function_constants=_FC_QUAD_Q3,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dequant_gemv_batch16_q4",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemv_batch16",
        function_constants=_FC_Q4_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dequant_gemv_batch16_q3",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemv_batch16",
        function_constants=_FC_Q3_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dequant_gemv_batch16_q2",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemv_batch16",
        function_constants=_FC_Q2_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="fused_quad_gemv_batch16_q4",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_fused_quad_gemv_batch16",
        function_constants=_FC_QUAD_Q4,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="fused_quad_gemv_batch16_q3",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_fused_quad_gemv_batch16",
        function_constants=_FC_QUAD_Q3,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="fused_quad_gemv_batch16_q2",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_fused_quad_gemv_batch16",
        function_constants=_FC_QUAD_Q2,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dequant_gemm_wide_q4",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemm_wide",
        function_constants=_FC_Q4_G64,
        max_spill_bytes=0,
    ),
    KernelSpec(
        label="dequant_gemm_wide_q3",
        metal_file="src/kernels/dequant_gemm.metal",
        kernel_name="ami_dequant_gemm_wide",
        function_constants=_FC_Q3_G64,
        max_spill_bytes=0,
    ),
)


def resolve_kernel_manifest(suite: str = "baseline") -> tuple[KernelSpec, ...]:
    """Return kernel manifest for `baseline` (19), `dmtp` (10), `g30` (8), `g34` (12), or `all`."""
    key = suite.strip().lower()
    if key == "baseline":
        return DEFAULT_KERNEL_MANIFEST
    if key == "dmtp":
        return DMTP_KERNEL_MANIFEST
    if key == "g30":
        return G30_KERNEL_MANIFEST
    if key == "g34":
        return G34_KERNEL_MANIFEST
    if key == "all":
        seen = {spec.label for spec in DEFAULT_KERNEL_MANIFEST}
        extra: list[KernelSpec] = []
        for spec in (*DMTP_KERNEL_MANIFEST, *G30_KERNEL_MANIFEST, *G34_KERNEL_MANIFEST):
            if spec.label not in seen:
                seen.add(spec.label)
                extra.append(spec)
        return DEFAULT_KERNEL_MANIFEST + tuple(extra)
    raise ValueError(f"unsupported AGX kernel suite {suite!r}; expected one of {VALID_AGX_SUITES}")


def parse_arches(raw_arches: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize repeatable or comma-separated `--arch` arguments preserving order."""
    if not raw_arches:
        return (DEFAULT_ARCH,)
    seen: set[str] = set()
    parsed: list[str] = []
    for entry in raw_arches:
        for item in entry.split(","):
            arch = item.strip()
            if not arch:
                continue
            if arch not in seen:
                seen.add(arch)
                parsed.append(arch)
    if not parsed:
        raise ValueError("--arch produced an empty architecture list")
    return tuple(parsed)


def detect_repo_root(start: pathlib.Path | None = None) -> pathlib.Path:
    """Locate the repository root containing `build.zig` and `src/kernels`."""
    candidates: list[pathlib.Path] = []
    if start is not None:
        resolved = start.resolve()
        candidates.extend([resolved, *resolved.parents])
    else:
        cwd = pathlib.Path.cwd().resolve()
        candidates.extend([cwd, *cwd.parents])
        pkg_root = pathlib.Path(__file__).resolve().parents[3]
        candidates.extend([pkg_root, *pkg_root.parents])

    for cand in candidates:
        if (cand / "build.zig").is_file() and (cand / "src" / "kernels").is_dir():
            return cand
    raise AgxCheckError(
        "could not locate repository root (expected build.zig and src/kernels); pass --repo-root"
    )


def build_mtl4_pipeline_script(
    metallib_path: pathlib.Path,
    kernel_name: str,
    function_constants: Sequence[FunctionConstant] = (),
) -> dict[str, object]:
    """Build an `Mtl4.PipelinesScript` JSON payload for `metal-tt`."""
    if not kernel_name:
        raise ValueError("kernel_name must be non-empty")
    func_descs: dict[str, object] = {
        "library_function_descriptors": [
            {"label": "fn0", "library": "lib0", "name": kernel_name},
        ],
    }
    target_ref = "fn0"
    if function_constants:
        func_descs["specialized_function_descriptors"] = [
            {
                "label": "fn_spec",
                "function_descriptor": "fn0",
                "constant_values": [fc.to_mtl4_constant() for fc in function_constants],
            }
        ]
        target_ref = "fn_spec"
    return {
        "libraries": [{"label": "lib0", "path": str(metallib_path)}],
        "function_descriptors": func_descs,
        "pipeline_descriptors": {
            "compute_pipeline_descriptors": [
                {"compute_function_descriptor": target_ref},
            ]
        },
    }


def parse_macho64_sections(buf: bytes) -> dict[tuple[str, str], bytes]:
    """Parse 64-bit little-endian Mach-O `LC_SEGMENT_64` sections with strict bounds checks."""
    if len(buf) < _MACHO_HEADER_64_STRUCT.size:
        raise AgxMetadataError(f"Mach-O buffer truncated ({len(buf)} bytes)")
    magic, _cputype, _cpusubtype, _filetype, ncmds, sizeofcmds, _flags, _reserved = (
        _MACHO_HEADER_64_STRUCT.unpack_from(buf, 0)
    )
    if magic in (_FAT_MAGIC, _FAT_CIGAM):
        raise AgxMetadataError(
            "unexpected universal/fat Mach-O binary; pass one -arch per metal-tt call"
        )
    if magic != _MH_MAGIC_64:
        raise AgxMetadataError(f"invalid Mach-O 64-bit magic {magic:#010x}")

    cmds_end = _MACHO_HEADER_64_STRUCT.size + sizeofcmds
    if cmds_end > len(buf):
        raise AgxMetadataError(
            f"Mach-O load commands overflow buffer ({cmds_end} > {len(buf)})"
        )

    sections: dict[tuple[str, str], bytes] = {}
    off = _MACHO_HEADER_64_STRUCT.size
    for cmd_idx in range(ncmds):
        if off + _LOAD_CMD_HEADER_STRUCT.size > cmds_end:
            raise AgxMetadataError(f"Mach-O load command {cmd_idx} truncated")
        cmd, cmdsize = _LOAD_CMD_HEADER_STRUCT.unpack_from(buf, off)
        if cmdsize < _LOAD_CMD_HEADER_STRUCT.size or off + cmdsize > cmds_end:
            raise AgxMetadataError(
                f"invalid Mach-O load command {cmd_idx} size {cmdsize}"
            )

        if cmd == _LC_SEGMENT_64:
            seg_end = off + 8 + _SEGMENT_CMD_64_STRUCT.size
            if seg_end > off + cmdsize:
                raise AgxMetadataError(f"LC_SEGMENT_64 command {cmd_idx} truncated")
            (
                _segname,
                _vmaddr,
                _vmsize,
                _fileoff,
                _filesize,
                _maxprot,
                _initprot,
                nsects,
                _sflags,
            ) = _SEGMENT_CMD_64_STRUCT.unpack_from(buf, off + 8)
            expected_end = seg_end + nsects * _SECTION_64_STRUCT.size
            if expected_end > off + cmdsize:
                raise AgxMetadataError(
                    f"LC_SEGMENT_64 sections overflow command {cmd_idx}"
                )
            soff = seg_end
            for _ in range(nsects):
                sectname_b, segname_b, _addr, size, offset = (
                    _SECTION_64_STRUCT.unpack_from(buf, soff)[:5]
                )
                if offset + size > len(buf):
                    raise AgxMetadataError(
                        f"Mach-O section bytes out of bounds ({offset}+{size} > {len(buf)})"
                    )
                seg_str = segname_b.split(b"\x00", 1)[0].decode(
                    "ascii", errors="replace"
                )
                sect_str = sectname_b.split(b"\x00", 1)[0].decode(
                    "ascii", errors="replace"
                )
                sections[(seg_str, sect_str)] = buf[offset : offset + size]
                soff += _SECTION_64_STRUCT.size

        off += cmdsize
    return sections


def _read_u32(buf: bytes, offset: int, context: str) -> int:
    if offset < 0 or offset + 4 > len(buf):
        raise AgxMetadataError(f"out-of-bounds u32 read at {offset} ({context})")
    return struct.unpack_from("<I", buf, offset)[0]


def _read_i32(buf: bytes, offset: int, context: str) -> int:
    if offset < 0 or offset + 4 > len(buf):
        raise AgxMetadataError(f"out-of-bounds i32 read at {offset} ({context})")
    return struct.unpack_from("<i", buf, offset)[0]


def _read_u16(buf: bytes, offset: int, context: str) -> int:
    if offset < 0 or offset + 2 > len(buf):
        raise AgxMetadataError(f"out-of-bounds u16 read at {offset} ({context})")
    return struct.unpack_from("<H", buf, offset)[0]


def _fb_table_vtable(buf: bytes, table_off: int, context: str) -> tuple[int, list[int]]:
    vt_rel = _read_i32(buf, table_off, f"{context}.vtable_rel")
    vt_off = table_off - vt_rel
    if vt_off < 0 or vt_off + 4 > len(buf):
        raise AgxMetadataError(
            f"FlatBuffer vtable out of bounds at {vt_off} ({context})"
        )
    vt_len = _read_u16(buf, vt_off, f"{context}.vtable_len")
    obj_len = _read_u16(buf, vt_off + 2, f"{context}.obj_len")
    if vt_len < 4 or (vt_len % 2) != 0 or vt_off + vt_len > len(buf):
        raise AgxMetadataError(f"invalid FlatBuffer vtable length {vt_len} ({context})")
    if obj_len < 4 or table_off + obj_len > len(buf):
        raise AgxMetadataError(
            f"invalid FlatBuffer object length {obj_len} ({context})"
        )
    slots = [
        _read_u16(buf, vt_off + 4 + 2 * i, f"{context}.slot[{i}]")
        for i in range((vt_len - 4) // 2)
    ]
    return obj_len, slots


def _fb_slot_u32(
    buf: bytes,
    table_off: int,
    obj_len: int,
    slots: Sequence[int],
    slot_idx: int,
    *,
    required: bool,
    default: int = 0,
    context: str,
) -> int:
    if slot_idx >= len(slots) or slots[slot_idx] == 0:
        if required:
            raise AgxMetadataError(
                f"missing required FlatBuffer slot {slot_idx} in {context}"
            )
        return default
    foff = slots[slot_idx]
    if foff + 4 > obj_len:
        raise AgxMetadataError(f"FlatBuffer u32 slot {slot_idx} overflows {context}")
    return _read_u32(buf, table_off + foff, f"{context}[{slot_idx}]")


def _fb_slot_table(
    buf: bytes,
    table_off: int,
    obj_len: int,
    slots: Sequence[int],
    slot_idx: int,
    *,
    required: bool,
    context: str,
) -> int | None:
    if slot_idx >= len(slots) or slots[slot_idx] == 0:
        if required:
            raise AgxMetadataError(
                f"missing required FlatBuffer table slot {slot_idx} in {context}"
            )
        return None
    foff = slots[slot_idx]
    if foff + 4 > obj_len:
        raise AgxMetadataError(f"FlatBuffer offset slot {slot_idx} overflows {context}")
    field_pos = table_off + foff
    rel = _read_u32(buf, field_pos, f"{context}[{slot_idx}]")
    target = field_pos + rel
    if target >= len(buf):
        raise AgxMetadataError(
            f"FlatBuffer target out of bounds in {context}[{slot_idx}]"
        )
    return target


def _fb_slot_str(
    buf: bytes,
    table_off: int,
    obj_len: int,
    slots: Sequence[int],
    slot_idx: int,
    *,
    context: str,
) -> str | None:
    str_off = _fb_slot_table(
        buf, table_off, obj_len, slots, slot_idx, required=False, context=context
    )
    if str_off is None:
        return None
    slen = _read_u32(buf, str_off, f"{context}.strlen")
    if str_off + 4 + slen > len(buf):
        raise AgxMetadataError(f"FlatBuffer string out of bounds in {context}")
    return buf[str_off + 4 : str_off + 4 + slen].decode("utf-8", errors="replace")


def parse_agx_gpu_metadata(metadata_bytes: bytes, text_bytes: int) -> AgxKernelMetrics:
    """Parse `__GPU_METADATA,__compute` FlatBuffer (`AGCCodeGenerator.CompileReply`)."""
    if text_bytes <= 0:
        raise AgxMetadataError(f"invalid __TEXT,__text size {text_bytes}; expected > 0")
    if len(metadata_bytes) < 8:
        raise AgxMetadataError(
            f"__GPU_METADATA,__compute too small ({len(metadata_bytes)} bytes)"
        )

    root_off = _read_u32(metadata_bytes, 0, "CompileReply.root")
    if root_off < 4 or root_off >= len(metadata_bytes):
        raise AgxMetadataError(f"invalid CompileReply root offset {root_off}")

    root_len, root_slots = _fb_table_vtable(metadata_bytes, root_off, "CompileReply")
    common_off = _fb_slot_table(
        metadata_bytes,
        root_off,
        root_len,
        root_slots,
        _REPLY_SLOT_COMMON_INFO,
        required=True,
        context="CompileReply.common_info",
    )
    assert common_off is not None
    compute_off = _fb_slot_table(
        metadata_bytes,
        root_off,
        root_len,
        root_slots,
        _REPLY_SLOT_COMPUTE_INFO,
        required=True,
        context="CompileReply.compute_info",
    )
    assert compute_off is not None

    comp_len, comp_slots = _fb_table_vtable(
        metadata_bytes, compute_off, "ComputeKernelInfo"
    )
    entry_symbol = _fb_slot_str(
        metadata_bytes,
        compute_off,
        comp_len,
        comp_slots,
        _COMPUTE_SLOT_NAME,
        context="ComputeKernelInfo.name",
    )
    if not entry_symbol:
        raise AgxMetadataError(
            "missing ComputeKernelInfo.name in __GPU_METADATA,__compute"
        )

    common_len, common_slots = _fb_table_vtable(
        metadata_bytes, common_off, "ShaderInfo"
    )
    gpr = _fb_slot_u32(
        metadata_bytes,
        common_off,
        common_len,
        common_slots,
        _SHADER_SLOT_TEMPORARY_REGISTER_COUNT,
        required=True,
        context="ShaderInfo.temporary_register_count",
    )
    if gpr <= 0:
        raise AgxMetadataError(
            f"invalid temporary_register_count (gpr={gpr}); expected > 0"
        )
    uniform_gpr = _fb_slot_u32(
        metadata_bytes,
        common_off,
        common_len,
        common_slots,
        _SHADER_SLOT_SHARED_REGISTER_COUNT,
        required=True,
        context="ShaderInfo.shared_register_count",
    )
    stack_spill_bytes = _fb_slot_u32(
        metadata_bytes,
        common_off,
        common_len,
        common_slots,
        _SHADER_SLOT_SPILL_BUFFER_BYTES,
        required=False,
        default=0,
        context="ShaderInfo.spill_buffer_bytes",
    )
    ti_spill_bytes = _fb_slot_u32(
        metadata_bytes,
        common_off,
        common_len,
        common_slots,
        _SHADER_SLOT_TI_SPILL_BUFFER_BYTES,
        required=False,
        default=0,
        context="ShaderInfo.thread_invariant_spill_buffer_bytes",
    )
    threadgroup_mem_bytes = _fb_slot_u32(
        metadata_bytes,
        common_off,
        common_len,
        common_slots,
        _SHADER_SLOT_USER_LOCAL_MEMORY_BYTES,
        required=False,
        default=0,
        context="ShaderInfo.user_local_memory_bytes",
    )
    return AgxKernelMetrics(
        gpr=gpr,
        uniform_gpr=uniform_gpr,
        stack_spill_bytes=stack_spill_bytes,
        ti_spill_bytes=ti_spill_bytes,
        threadgroup_mem_bytes=threadgroup_mem_bytes,
        text_bytes=text_bytes,
        entry_symbol=entry_symbol,
    )


def parse_metal_tt_macho(macho_bytes: bytes) -> AgxKernelMetrics:
    """Extract and parse AGX kernel metrics from a `metal-tt` Mach-O binary."""
    outer_sections = parse_macho64_sections(macho_bytes)
    inner_bytes = outer_sections.get(("__TEXT", "__compute"))
    if not inner_bytes:
        raise AgxMetadataError(
            "missing or empty __TEXT,__compute section in metal-tt Mach-O"
        )

    inner_sections = parse_macho64_sections(inner_bytes)
    text_bytes_buf = inner_sections.get(("__TEXT", "__text"))
    if not text_bytes_buf:
        raise AgxMetadataError(
            "missing or empty __TEXT,__text section in inner AGX Mach-O"
        )
    md_bytes = inner_sections.get(("__GPU_METADATA", "__compute"))
    if not md_bytes:
        raise AgxMetadataError(
            "missing or empty __GPU_METADATA,__compute section in inner AGX Mach-O"
        )
    return parse_agx_gpu_metadata(md_bytes, len(text_bytes_buf))


def has_metal_toolchain() -> bool:
    """Return True when `xcrun` can locate both `metal` and `metal-tt`."""
    if shutil.which("xcrun") is None:
        return False
    for tool in ("metal", "metal-tt"):
        res = subprocess.run(
            ["xcrun", "--find", tool],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return False
    return True


def _resolve_macos_sdk_path() -> pathlib.Path:
    res = subprocess.run(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        detail = (
            res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
        )
        raise AgxCheckError(f"failed to resolve macOS SDK via xcrun: {detail}")
    sdk = pathlib.Path(res.stdout.strip())
    if not sdk.is_dir():
        raise AgxCheckError(f"resolved macOS SDK path does not exist: {sdk}")
    return sdk


def _compile_metal_to_metallib(
    source_path: pathlib.Path,
    output_path: pathlib.Path,
    sdk_path: pathlib.Path,
) -> pathlib.Path:
    if not source_path.is_file():
        raise AgxCheckError(f"Metal kernel source not found: {source_path}")
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-std=metal4.0",
        "-Wall",
        "-Werror",
        f"-mmacosx-version-min={MACOS_MIN_VERSION}",
        "-F",
        str(sdk_path / "System" / "Library" / "Frameworks"),
        str(source_path),
        "-o",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not output_path.is_file():
        detail = (
            res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
        )
        raise AgxCheckError(f"xcrun metal failed for {source_path}: {detail}")
    return output_path


def _lower_pipeline_with_metal_tt(
    metallib_path: pathlib.Path,
    spec: KernelSpec,
    arch: str,
    workdir: pathlib.Path,
) -> AgxKernelMetrics:
    script = build_mtl4_pipeline_script(
        metallib_path=metallib_path,
        kernel_name=spec.kernel_name,
        function_constants=spec.function_constants,
    )
    safe_tag = f"{arch}__{spec.label}"
    script_path = workdir / f"{safe_tag}.mtl4-json"
    macho_path = workdir / f"{safe_tag}.macho"
    script_path.write_text(json.dumps(script), encoding="utf-8")

    cmd = ["xcrun", "metal-tt", "-arch", arch, str(script_path), "-o", str(macho_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not macho_path.is_file():
        detail = (
            res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
        )
        raise AgxCheckError(
            f"xcrun metal-tt failed for {spec.label} ({spec.kernel_name}, arch={arch}): {detail}"
        )
    if "warning:" in res.stderr and "unresolved" in res.stderr:
        raise AgxCheckError(
            f"metal-tt reported unresolved function constant for {spec.label}: {res.stderr.strip()}"
        )
    return parse_metal_tt_macho(macho_path.read_bytes())


def evaluate_kernel_result(
    arch: str,
    spec: KernelSpec,
    metrics: AgxKernelMetrics,
    max_spill_override: int | None,
) -> KernelCheckResult:
    """Evaluate a compiled kernel against spill and optional GPR thresholds."""
    max_spill_limit = (
        spec.max_spill_bytes if max_spill_override is None else max_spill_override
    )
    reasons: list[str] = []
    if metrics.stack_spill_bytes > max_spill_limit:
        reasons.append(
            f"stack_spill_bytes={metrics.stack_spill_bytes} > max_spill={max_spill_limit}"
        )
    if spec.max_gpr is not None and metrics.gpr > spec.max_gpr:
        reasons.append(f"gpr={metrics.gpr} > max_gpr={spec.max_gpr}")
    return KernelCheckResult(
        arch=arch,
        spec=spec,
        metrics=metrics,
        max_spill_limit=max_spill_limit,
        passed=len(reasons) == 0,
        failure_reasons=tuple(reasons),
    )


def select_kernels(
    manifest: Sequence[KernelSpec],
    kernel_filter: str | None = None,
) -> tuple[KernelSpec, ...]:
    """Filter `manifest` by case-sensitive/insensitive substring on label or kernel_name."""
    if not kernel_filter:
        return tuple(manifest)
    needle = kernel_filter.strip()
    if not needle:
        return tuple(manifest)
    needle_lower = needle.lower()
    selected = tuple(
        spec
        for spec in manifest
        if needle_lower in spec.label.lower()
        or needle_lower in spec.kernel_name.lower()
    )
    if not selected:
        raise ValueError(f"--kernel filter {kernel_filter!r} matched 0 kernels")
    return selected


def run_agx_register_check(
    *,
    arches: Sequence[str] | None = None,
    kernel_filter: str | None = None,
    max_spill: int | None = DEFAULT_MAX_SPILL_BYTES,
    report_only: bool = False,
    repo_root: pathlib.Path | None = None,
    manifest: Sequence[KernelSpec] | None = None,
    suite: str = "baseline",
    max_workers: int | None = None,
) -> AgxCheckReport:
    """Compile selected `.metal` kernels and verify AGX register/spill limits."""
    parsed_arches = parse_arches(arches)
    if max_spill is not None and max_spill < 0:
        raise ValueError(f"--max-spill must be >= 0, got {max_spill}")
    effective_manifest = resolve_kernel_manifest(suite) if manifest is None else manifest
    selected_specs = select_kernels(effective_manifest, kernel_filter)
    resolved_root = detect_repo_root(repo_root)
    if not has_metal_toolchain():
        raise AgxCheckError(
            "Apple Metal toolchain (`xcrun metal` / `xcrun metal-tt`) is not available"
        )
    sdk_path = _resolve_macos_sdk_path()

    unique_sources = sorted({spec.metal_file for spec in selected_specs})
    worker_count = max_workers or min(8, os.cpu_count() or 4)

    with tempfile.TemporaryDirectory(prefix="aminfer_agx_check_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        metallibs: dict[str, pathlib.Path] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(worker_count, len(unique_sources))
        ) as pool:
            futs = {
                pool.submit(
                    _compile_metal_to_metallib,
                    resolved_root / rel_src,
                    tmp / f"{idx}_{pathlib.Path(rel_src).stem}.metallib",
                    sdk_path,
                ): rel_src
                for idx, rel_src in enumerate(unique_sources)
            }
            for fut, rel_src in futs.items():
                metallibs[rel_src] = fut.result()

        tasks = [(arch, spec) for arch in parsed_arches for spec in selected_specs]
        metrics_by_key: dict[tuple[str, str], AgxKernelMetrics] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(worker_count, len(tasks))
        ) as pool:
            futs2 = {
                pool.submit(
                    _lower_pipeline_with_metal_tt,
                    metallibs[spec.metal_file],
                    spec,
                    arch,
                    tmp,
                ): (arch, spec.label)
                for arch, spec in tasks
            }
            for fut, key in futs2.items():
                metrics_by_key[key] = fut.result()

    results = tuple(
        evaluate_kernel_result(
            arch=arch,
            spec=spec,
            metrics=metrics_by_key[(arch, spec.label)],
            max_spill_override=max_spill,
        )
        for arch in parsed_arches
        for spec in selected_specs
    )
    all_passed = all(r.passed for r in results)
    exit_code = 0 if (all_passed or report_only) else 1
    return AgxCheckReport(
        schema_version=SCHEMA_VERSION,
        arches=parsed_arches,
        repo_root=str(resolved_root),
        max_spill_override=max_spill,
        report_only=report_only,
        all_passed=all_passed,
        exit_code=exit_code,
        results=results,
    )


def format_report_table(report: AgxCheckReport) -> str:
    """Render a deterministic human-readable AGX register/spill summary table."""
    lines: list[str] = []
    limit_desc = (
        f"max_spill={report.max_spill_override} B"
        if report.max_spill_override is not None
        else "per-kernel manifest limits"
    )
    mode_tag = " [report-only]" if report.report_only else ""
    lines.append(
        f"AGX Register/Spill Check ({', '.join(report.arches)}; {limit_desc}{mode_tag}):"
    )
    header = (
        f"{'Arch':14s} {'Kernel':28s} {'GPR':>4s} {'Uni':>4s} "
        f"{'Spill':>7s} {'TI':>5s} {'TG':>7s} {'Text':>8s} {'Status':8s}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in report.results:
        m = r.metrics
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{r.arch:14s} {r.spec.label:28s} {m.gpr:4d} {m.uniform_gpr:4d} "
            f"{m.stack_spill_bytes:5d} B {m.ti_spill_bytes:3d} B "
            f"{m.threadgroup_mem_bytes:5d} B {m.text_bytes:6d} B {status:8s}"
        )
        for reason in r.failure_reasons:
            lines.append(f"  ! {r.arch}/{r.spec.label}: {reason}")
    passed_count = sum(1 for r in report.results if r.passed)
    lines.append(
        f"Summary: {passed_count}/{len(report.results)} passed"
        + (" (ALL PASS)" if report.all_passed else " (SPILL/GPR GATE FAILED)")
    )
    return "\n".join(lines)
