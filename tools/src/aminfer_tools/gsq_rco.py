"""Offline GSQ + RCO per-tensor / per-expert hybrid quantization for `.amf` v0 (ADR-0017, W14).

Pure Python standard-library implementation (zero PyTorch/numpy runtime or offline
dependencies). Implements:

- **RCO (Residual Compensation Optimization)**: group-64 affine quantization for
  `q2_affine`, `q3_affine`, and `q4_affine` combining clipped range exploration,
  alternating closed-form ridge-stabilized OLS `(scale, bias)` refinement, and
  exact IEEE-754 float16 parameter compensation. Provably guarantees
  `mse_rco <= mse_minmax` on every group.
- **GSQ (Sensitivity-Guided Quantization)**: bounded-RAM streaming sensitivity
  scoring combining layer-norm Hessian proxies, sampled weight outlier/kurtosis
  statistics, empirical RCO distortion curves, architectural role weights,
  layer U-curve weighting, and optional `W8` `heat.json` MoE routing frequencies,
  followed by a lower-convex-hull discrete knapsack allocator across
  `{q2_affine, q3_affine, q4_affine, f16/bf16}`.
- **Strict per-tensor / per-expert granularity (ADR-0017)**: zero intra-tensor bit
  mixing; every MoE expert triple `(gate_proj, up_proj, down_proj)` is treated as
  one atomic quantization unit so runtime `G13` CSR bucketing dispatches one
  uniform `WeightDType` per expert.
"""

from __future__ import annotations

import array
import bisect
import concurrent.futures
import ctypes
import ctypes.util
import heapq
import itertools
import json
import math
import os
import pathlib
import re
import struct
from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aminfer_tools import APPLE_PAGE_SIZE
from aminfer_tools.amf import (
    _AFFINE_BITS_DTYPE,
    _AFFINE_DEQUANT_SPEC,
    AFFINE_GROUP_SIZES,
    DTYPE_MODES,
    ENTRY_STRUCT,
    FLAG_EMBEDDED_METADATA,
    META_CONFIG_JSON,
    NO_EXPERT,
    NO_LAYER,
    SME2_GROUP_K,
    SME2_PACK_MODES,
    SME2_PANEL_COLS,
    SME2_Q2_GROUP_BYTES,
    SME2_Q3_GROUP_BYTES,
    SME2_Q4_GROUP_BYTES,
    VISION_BLOCK_DTYPES,
    AmfReader,
    DType,
    PackedTensorMeta,
    QuantParamKind,
    TensorKind,
    TensorLayout,
    _align_up,
    _BlobWriter,
    _collect_tensors,
    _crc32,
    _decode_scalar_f32_at,
    _load_tie_flag,
    _pack_directory,
    _pack_header,
    _PlannedEntry,
    _read_exact,
    _set_nocache,
    _ShardReaders,
    _ShardTensor,
    _should_sme2_pack,
    _stream_entry,
    bf16_bytes_to_f32_list,
    dequantize_fp8_block_row_f32,
    dequantize_fp8_row_f32,
    dequantize_fp8_tensor_f32,
    dequantize_mxfp8_row_f32,
    dequantize_nvfp4_row_f32,
    dequantize_q2_row_f32,
    dequantize_q3_row_f32,
    dequantize_q4_row_f32,
    dequantize_sme2_panel64_q2_panel_f32,
    dequantize_sme2_panel64_q3_panel_f32,
    dequantize_sme2_panel64_q4_panel_f32,
    f16_bytes_to_bf16_bytes,
    f16_bytes_to_f32_list,
    f32_bytes_to_f32_list,
    is_inkling2_controller_tensor,
    is_vision_pinned_float,
    is_vision_tensor,
    load_cold_experts_from_heat_profile,
    pack_mlx_affine_3bit,
    pack_mlx_affine_4bit,
    pack_mlx_affine_5bit,
    pack_mlx_affine_6bit,
    pack_mlx_affine_8bit,
    pack_sme2_lut16_header,
    pack_sme2_panel64_f16_panel,
    pack_sme2_panel64_q2_from_mlx_panel,
    pack_sme2_panel64_q2_panel,
    pack_sme2_panel64_q3_panel,
    pack_sme2_panel64_q4_panel,
    plan_amf_entries,
    resolve_checkpoint,
    sme2_panel64_data_bytes,
)
from aminfer_tools.dual_awq import (
    DUAL_AWQ_CLAMP_MAX,
    DUAL_AWQ_CLAMP_MIN,
    adjust_down_imatrix_for_awq,
    compute_dual_awq_scales,
    discover_dual_awq_pairs,
    is_dual_awq_excluded_tensor,
    scale_down_rows_f32,
    scale_up_rows_f32,
)
from aminfer_tools.spike_s11_rounding import (
    ROUNDING_MODES,
    HessianEntry,
    compute_gptq_hinv_cholesky,
    compute_mean_squared_error,
    dequantize_qp_to_f32,
    expand_upper_to_sym_f32,
    parse_hessian_file,
    quantize_matrix_gptq,
    quantize_matrix_signround,
    resolve_hessian_entry,
)

_F16_STRUCT = struct.Struct("<e")
_F16_PAIR_STRUCT = struct.Struct("<2e")
_F16_16_STRUCT = struct.Struct("<16e")
_F16_32_STRUCT = struct.Struct("<32e")
_F16_MAX = 65504.0
_QUANT_DTYPES = (
    DType.Q2_AFFINE,
    DType.Q3_AFFINE,
    DType.Q4_AFFINE,
    DType.Q5_AFFINE,
    DType.Q6_AFFINE,
    DType.Q8_AFFINE,
)
_SME2_QUANT_DTYPES = (DType.Q2_AFFINE, DType.Q3_AFFINE, DType.Q4_AFFINE)
_HESSIAN_CACHE_MAX = 8  # bounded LRU cap (unscaled entries only) for the Hessian cache in gsq_convert
_LOWBIT_AFFINE_DTYPES = (DType.Q2_AFFINE, DType.Q3_AFFINE, DType.Q4_AFFINE)
_SUPPORTED_AFFINE_BITS = (2, 3, 4, 5, 6, 8)
_DTYPE_BITS_RANK = {
    DType.Q2_AFFINE: 2,
    DType.Q3_AFFINE: 3,
    DType.Q4_AFFINE: 4,
    DType.NVFP4_G16: 4,
    DType.GGUF_MXFP4: 4,
    DType.Q5_AFFINE: 5,
    DType.Q6_AFFINE: 6,
    DType.Q8_AFFINE: 8,
    DType.FP8_E4M3_BLOCK: 8,
    DType.FP8_E4M3_ROW: 8,
    DType.FP8_E4M3_TENSOR: 8,
    DType.MXFP8_G32: 8,
    DType.F16: 16,
    DType.BF16: 16,
    DType.F32: 32,
    DType.U32: 32,
}
_ROW_BATCH_SIZE = 128  # multiple of SME2_PANEL_COLS (16); bounds streaming RAM
_NATIVE_ROW_BATCH_MAX = 1024  # multiple of SME2_PANEL_COLS (16)
_NATIVE_BATCH_MAX_BYTES = 16 * 1024 * 1024  # <= 16 MiB raw input keeps host RSS < 32 MiB
_NATIVE_DTYPE_F32 = 0

# W28 GSQ-RCO hardware-tier profile presets for `qwen4_exp` & `deepseek41` (`24gb-m4` / `128gb-max` / `512gb-ultra`).
GSQ_ARCH_TIER_PROFILES: dict[tuple[str, str], dict[str, object]] = {
    ("qwen4_exp", "24gb-m4"): {"target_bits": 3.25, "fine_rungs": True, "wired_budget_gib": 18.186, "all_experts_cold_hint": False},
    ("qwen4_exp", "128gb-max"): {"target_bits": 3.50, "fine_rungs": True, "wired_budget_gib": 96.0, "all_experts_cold_hint": False},
    ("qwen4_exp", "512gb-ultra"): {"target_bits": 4.25, "fine_rungs": True, "wired_budget_gib": 400.0, "all_experts_cold_hint": False},
    ("deepseek41", "24gb-m4"): {"target_bits": 3.25, "fine_rungs": True, "wired_budget_gib": 18.186, "encoder_cold_decoder_hot": True},
    ("deepseek41", "128gb-max"): {"target_bits": 3.50, "fine_rungs": True, "wired_budget_gib": 96.0, "encoder_cold_decoder_hot": False},
    ("deepseek41", "512gb-ultra"): {"target_bits": 4.25, "fine_rungs": True, "wired_budget_gib": 400.0, "encoder_cold_decoder_hot": False},
}


def resolve_gsq_arch_tier_profile(arch: str, target_tier: str) -> dict[str, object] | None:
    """Return preset GSQ-RCO target bits & tier hints for `(arch, target_tier)` when defined."""
    return GSQ_ARCH_TIER_PROFILES.get((arch.lower(), target_tier.lower()))
_NATIVE_DTYPE_F16 = 1
_NATIVE_DTYPE_BF16 = 2
_NATIVE_FLOAT_DTYPES = {
    DType.F32: _NATIVE_DTYPE_F32,
    DType.F16: _NATIVE_DTYPE_F16,
    DType.BF16: _NATIVE_DTYPE_BF16,
}
_SF_FLOAT_DTYPE_CODES = {
    "F32": _NATIVE_DTYPE_F32,
    "F16": _NATIVE_DTYPE_F16,
    "BF16": _NATIVE_DTYPE_BF16,
}


def _clamp_f16(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    if val > _F16_MAX:
        return _F16_MAX
    if val < -_F16_MAX:
        return -_F16_MAX
    return _F16_STRUCT.unpack(_F16_STRUCT.pack(val))[0]


def _round_pair_f16(s: float, b: float) -> tuple[float, float]:
    if not math.isfinite(s) or s < 0.0:
        s = 0.0
    elif s > _F16_MAX:
        s = _F16_MAX
    if not math.isfinite(b):
        b = 0.0
    elif b > _F16_MAX:
        b = _F16_MAX
    elif b < -_F16_MAX:
        b = -_F16_MAX
    return _F16_PAIR_STRUCT.unpack(_F16_PAIR_STRUCT.pack(s, b))


def _eval_group_with_sb(
    values: Sequence[float],
    sum_w: float,
    sum_w2: float,
    s_h: float,
    b_h: float,
    qmax: int,
) -> tuple[list[int], float, int, int, float]:
    """Quantize `values` under exact IEEE-f16 `(s_h, b_h)` and compute exact MSE."""
    n = len(values)
    if s_h <= 0.0:
        codes = [0] * n
        mse = max(0.0, (sum_w2 - 2.0 * b_h * sum_w + n * b_h * b_h) / n)
        return codes, mse, 0, 0, 0.0

    inv_s = 1.0 / s_h
    codes = [0] * n
    sum_q = 0
    sum_q2 = 0
    for i, x in enumerate(values):
        v = (x - b_h) * inv_s
        if v <= 0.0:
            q = 0
        else:
            q = int(v + 0.5)
            q = min(q, qmax)
        codes[i] = q
        sum_q += q
        sum_q2 += q * q

    sum_wq = math.sumprod(values, codes)
    # Exact sum of squared errors via residual formula (immune to catastrophic cancellation).
    err2 = 0.0
    for x, q in zip(values, codes):
        d = x - (b_h + q * s_h)
        err2 += d * d
    return codes, err2 / n, sum_q, sum_q2, sum_wq


def _eval_group_with_sb_weighted(
    values: Sequence[float],
    w_norm: Sequence[float],
    s_h: float,
    b_h: float,
    qmax: int,
) -> tuple[list[int], float, float, float, float]:
    """Quantize `values` under exact IEEE-f16 `(s_h, b_h)` and compute weighted MSE (`sum(w_norm) == n`)."""
    n = len(values)
    inv_n = 1.0 / n
    if s_h <= 0.0:
        codes = [0] * n
        w_err2 = 0.0
        for x, wi in zip(values, w_norm):
            d = x - b_h
            w_err2 += wi * d * d
        return codes, w_err2 * inv_n, 0.0, 0.0, 0.0

    inv_s = 1.0 / s_h
    codes = [0] * n
    sum_wq = 0.0
    sum_wq2 = 0.0
    sum_wxq = 0.0
    w_err2 = 0.0
    for i, (x, wi) in enumerate(zip(values, w_norm)):
        v = (x - b_h) * inv_s
        if v <= 0.0:
            q = 0
        else:
            q = int(v + 0.5)
            q = min(q, qmax)
        codes[i] = q
        wq = wi * q
        sum_wq += wq
        sum_wq2 += wq * q
        sum_wxq += wq * x
        d = x - (b_h + q * s_h)
        w_err2 += wi * d * d
    return codes, w_err2 * inv_n, sum_wq, sum_wq2, sum_wxq


def _normalize_group_weights(weights: Sequence[float], n: int) -> list[float] | None:
    """Return `w_norm` summing to `n` when weights are non-uniform, else `None`."""
    if len(weights) != n:
        raise ValueError(f"group weights length {len(weights)} != values length {n}")
    w_raw = [float(w) if (math.isfinite(w) and float(w) > 1e-12) else 1e-12 for w in weights]
    w_min = min(w_raw)
    w_max = max(w_raw)
    if w_max <= w_min * (1.0 + 1e-12):
        return None
    w_scaled = [w / w_max for w in w_raw]
    scale = n / math.fsum(w_scaled)
    return [w * scale for w in w_scaled]


def _clipped_initializers(
    bits: int,
    qmax: int,
    lo: float,
    hi: float,
    mean: float,
    std: float,
    s_mm: float,
    b_mm: float,
) -> list[tuple[float, float]]:
    """Build clipped `(scale_f16, bias_f16)` initializers targeting outlier shrinkage."""
    out: list[tuple[float, float]] = []
    if std <= 0.0 or hi <= lo:
        return out
    span = hi - lo
    if bits == 2:
        for mult in (1.75, 2.25):
            c_lo = max(lo, mean - mult * std)
            c_hi = min(hi, mean + mult * std)
            if c_hi > c_lo:
                s0, b0 = _round_pair_f16((c_hi - c_lo) / qmax, c_lo)
                if s0 > 0.0 and (s0 != s_mm or b0 != b_mm):
                    out.append((s0, b0))
    elif bits == 3:
        if span > 4.2 * std:
            for mult in (2.35, 2.85):
                c_lo = max(lo, mean - mult * std)
                c_hi = min(hi, mean + mult * std)
                if c_hi > c_lo:
                    s0, b0 = _round_pair_f16((c_hi - c_lo) / qmax, c_lo)
                    if s0 > 0.0 and (s0 != s_mm or b0 != b_mm):
                        out.append((s0, b0))
    elif bits == 4:
        if span > 4.8 * std:
            mid = 0.5 * (lo + hi)
            for alpha in (0.84, 0.92):
                half = 0.5 * span * alpha
                s0, b0 = _round_pair_f16((2.0 * half) / qmax, mid - half)
                if s0 > 0.0 and (s0 != s_mm or b0 != b_mm):
                    out.append((s0, b0))
    elif bits in (5, 6):
        if span > 5.5 * std:
            mid = 0.5 * (lo + hi)
            for alpha in (0.90, 0.96):
                half = 0.5 * span * alpha
                s0, b0 = _round_pair_f16((2.0 * half) / qmax, mid - half)
                if s0 > 0.0 and (s0 != s_mm or b0 != b_mm):
                    out.append((s0, b0))
    return out


def quantize_group_minmax(
    values: Sequence[float],
    bits: int,
) -> tuple[float, float, list[int], float]:
    """Naive group affine min-max quantization (`w ~= bias_f16 + q * scale_f16`).

    Returns `(scale_f16, bias_f16, codes, mse)`.
    """
    if bits not in _SUPPORTED_AFFINE_BITS:
        raise ValueError(f"unsupported quant bits {bits} (expected one of {_SUPPORTED_AFFINE_BITS})")
    n = len(values)
    if n == 0:
        raise ValueError("group values must be non-empty")

    qmax = (1 << bits) - 1
    lo = min(values)
    hi = max(values)
    sum_w = math.fsum(values)
    sum_w2 = math.sumprod(values, values)

    if hi <= lo:
        b_h = _clamp_f16(lo)
        codes, mse, _, _, _ = _eval_group_with_sb(values, sum_w, sum_w2, 0.0, b_h, qmax)
        return 0.0, b_h, codes, mse

    s_h, b_h = _round_pair_f16((hi - lo) / qmax, lo)
    if s_h <= 0.0:
        # Sub-f16 dynamic range: represent by constant group mean.
        b_h = _clamp_f16(sum_w / n)
        codes, mse, _, _, _ = _eval_group_with_sb(values, sum_w, sum_w2, 0.0, b_h, qmax)
        return 0.0, b_h, codes, mse

    codes, mse, _, _, _ = _eval_group_with_sb(values, sum_w, sum_w2, s_h, b_h, qmax)
    return s_h, b_h, codes, mse


def quantize_group_rco(
    values: Sequence[float],
    bits: int,
    *,
    iters: int = 3,
    weights: Sequence[float] | None = None,
) -> tuple[float, float, list[int], float]:
    """Residual Compensation Optimization (RCO) for group affine quantization (ADR-0017).

    Refines `(scale_f16, bias_f16, codes)` over clipped initializers using
    alternating ridge-stabilized closed-form OLS residual compensation and exact
    IEEE-754 float16 rounding verification. When `weights` is supplied (`w_i = max(E[x_i^2], 1e-12)`),
    minimizes weighted squared error `sum_i w_i * (x_hat_i - x_i)^2` and returns normalized
    weighted MSE while guaranteeing `mse_rco <= mse_minmax`.
    """
    if bits not in _SUPPORTED_AFFINE_BITS:
        raise ValueError(f"unsupported quant bits {bits} (expected one of {_SUPPORTED_AFFINE_BITS})")
    n = len(values)
    if n == 0:
        raise ValueError("group values must be non-empty")

    w_norm = _normalize_group_weights(weights, n) if weights is not None else None
    qmax = (1 << bits) - 1
    lo = min(values)
    hi = max(values)
    sum_w = math.fsum(values)
    sum_w2 = math.sumprod(values, values)
    inv_n = 1.0 / n

    if w_norm is not None:
        sum_wx = math.sumprod(w_norm, values)
        sum_wx2 = math.fsum(wi * x * x for wi, x in zip(w_norm, values))
        if hi <= lo:
            b_h = _clamp_f16(lo)
            codes, wmse, _, _, _ = _eval_group_with_sb_weighted(values, w_norm, 0.0, b_h, qmax)
            return 0.0, b_h, codes, wmse

        s_mm, b_mm = _round_pair_f16((hi - lo) / qmax, lo)
        if s_mm <= 0.0:
            b_mean = _clamp_f16(sum_wx * inv_n)
            codes, wmse, _, _, _ = _eval_group_with_sb_weighted(values, w_norm, 0.0, b_mean, qmax)
            return 0.0, b_mean, codes, wmse

        best_codes, best_wmse, mm_swq, mm_swq2, mm_swxq = _eval_group_with_sb_weighted(
            values, w_norm, s_mm, b_mm, qmax
        )
        minmax_wmse = best_wmse
        best_s = s_mm
        best_b = b_mm
        if best_wmse == 0.0 or iters <= 0:
            return best_s, best_b, best_codes, best_wmse

        seen_sb: set[tuple[float, float]] = {(s_mm, b_mm)}
        starts_w: list[tuple[float, float, list[int] | None, float, float, float]] = [
            (s_mm, b_mm, best_codes, mm_swq, mm_swq2, mm_swxq),
        ]

        def _add_start(s0: float, b0: float) -> None:
            if s0 > 0.0 and (s0, b0) not in seen_sb:
                seen_sb.add((s0, b0))
                starts_w.append((s0, b0, None, 0.0, 0.0, 0.0))

        # Tight bounding box over high-activation channels so low-weight outliers never hijack range.
        w_thresh = 0.05 * max(w_norm)
        imp_vals = [x for x, wi in zip(values, w_norm) if wi >= w_thresh]
        if imp_vals:
            lo_imp = min(imp_vals)
            hi_imp = max(imp_vals)
            if hi_imp > lo_imp:
                s0, b0 = _round_pair_f16((hi_imp - lo_imp) / qmax, lo_imp)
                _add_start(s0, b0)

        w_mean = sum_wx * inv_n
        w_std = math.sqrt(max(0.0, sum_wx2 * inv_n - w_mean * w_mean))
        if w_std > 0.0:
            mults = (1.5, 2.0, 2.5) if bits == 2 else ((2.0, 2.6) if bits == 3 else (2.5, 3.2))
            for mult in mults:
                c_lo = max(lo, w_mean - mult * w_std)
                c_hi = min(hi, w_mean + mult * w_std)
                if c_hi > c_lo:
                    s0, b0 = _round_pair_f16((c_hi - c_lo) / qmax, c_lo)
                    _add_start(s0, b0)

        u_mean = sum_w * inv_n
        u_std = math.sqrt(max(0.0, sum_w2 * inv_n - u_mean * u_mean))
        for s0, b0 in _clipped_initializers(bits, qmax, lo, hi, u_mean, u_std, s_mm, b_mm):
            _add_start(s0, b0)

        for s_cur, b_cur, pre_codes, sum_wq, sum_wq2, sum_wxq in starts_w:
            if pre_codes is None:
                codes, wmse, sum_wq, sum_wq2, sum_wxq = _eval_group_with_sb_weighted(
                    values, w_norm, s_cur, b_cur, qmax
                )
                if wmse < best_wmse:
                    best_wmse = wmse
                    best_s = s_cur
                    best_b = b_cur
                    best_codes = codes
            else:
                codes = pre_codes

            for _ in range(iters):
                denom = n * sum_wq2 - sum_wq * sum_wq
                if denom <= 0.0:
                    break
                lam = 1e-12 * max(1.0, sum_wq2)
                s_new = (n * sum_wxq - sum_wq * sum_wx + lam * s_cur) / (denom + lam)
                if s_new <= 0.0:
                    break
                b_new = (sum_wx - s_new * sum_wq) * inv_n
                s_h, b_h = _round_pair_f16(s_new, b_new)
                if s_h <= 0.0 or (s_h == s_cur and b_h == b_cur):
                    break
                new_codes, new_wmse, sum_wq, sum_wq2, sum_wxq = _eval_group_with_sb_weighted(
                    values, w_norm, s_h, b_h, qmax
                )
                if new_wmse < best_wmse:
                    best_wmse = new_wmse
                    best_s = s_h
                    best_b = b_h
                    best_codes = new_codes
                same_codes = new_codes == codes
                s_cur = s_h
                b_cur = b_h
                codes = new_codes
                if same_codes:
                    break

        if best_s > 0.0:
            sum_wq_best = math.fsum(wi * q for wi, q in zip(w_norm, best_codes))
            b_opt = _clamp_f16((sum_wx - best_s * sum_wq_best) * inv_n)
            if b_opt != best_b:
                opt_codes, opt_wmse, _, _, _ = _eval_group_with_sb_weighted(
                    values, w_norm, best_s, b_opt, qmax
                )
                if opt_wmse < best_wmse:
                    best_wmse = opt_wmse
                    best_b = b_opt
                    best_codes = opt_codes

        # Fallback check against unweighted RCO if weighted OLS failed to improve over min-max.
        if best_wmse >= minmax_wmse:
            s_uw, b_uw, _, _ = quantize_group_rco(values, bits, iters=iters, weights=None)
            uw_codes, uw_wmse, _, _, _ = _eval_group_with_sb_weighted(values, w_norm, s_uw, b_uw, qmax)
            if uw_wmse < best_wmse:
                return s_uw, b_uw, uw_codes, uw_wmse

        return best_s, best_b, best_codes, best_wmse

    # Always initialize `best` with exact min-max so `mse_rco <= mse_minmax` is invariant.
    if hi <= lo:
        b_h = _clamp_f16(lo)
        codes, mse, _, _, _ = _eval_group_with_sb(values, sum_w, sum_w2, 0.0, b_h, qmax)
        return 0.0, b_h, codes, mse

    s_mm, b_mm = _round_pair_f16((hi - lo) / qmax, lo)
    if s_mm <= 0.0:
        b_mean = _clamp_f16(sum_w / n)
        codes, mse, _, _, _ = _eval_group_with_sb(values, sum_w, sum_w2, 0.0, b_mean, qmax)
        return 0.0, b_mean, codes, mse

    best_codes, best_mse, mm_sq, mm_sq2, mm_swq = _eval_group_with_sb(values, sum_w, sum_w2, s_mm, b_mm, qmax)
    best_s = s_mm
    best_b = b_mm
    if best_mse == 0.0 or iters <= 0:
        return best_s, best_b, best_codes, best_mse

    mean = sum_w * inv_n
    std = math.sqrt(max(0.0, sum_w2 * inv_n - mean * mean))

    starts: list[tuple[float, float, list[int] | None, int, int, float]] = [
        (s_mm, b_mm, best_codes, mm_sq, mm_sq2, mm_swq),
    ]
    for s0, b0 in _clipped_initializers(bits, qmax, lo, hi, mean, std, s_mm, b_mm):
        starts.append((s0, b0, None, 0, 0, 0.0))

    for s_cur, b_cur, pre_codes, sum_q, sum_q2, sum_wq in starts:
        if pre_codes is None:
            codes, mse, sum_q, sum_q2, sum_wq = _eval_group_with_sb(values, sum_w, sum_w2, s_cur, b_cur, qmax)
            if mse < best_mse:
                best_mse = mse
                best_s = s_cur
                best_b = b_cur
                best_codes = codes
        else:
            codes = pre_codes

        for _ in range(iters):
            denom = n * sum_q2 - sum_q * sum_q
            if denom <= 0:
                break
            # Closed-form ridge-stabilized OLS residual compensation:
            # minimize sum_i (w_i - (b' + s' * q_i))^2 + lam * (s' - s_cur)^2
            lam = 1e-12 * max(1.0, float(sum_q2))
            s_new = (n * sum_wq - sum_q * sum_w + lam * s_cur) / (denom + lam)
            if s_new <= 0.0:
                break
            b_new = (sum_w - s_new * sum_q) * inv_n
            s_h, b_h = _round_pair_f16(s_new, b_new)
            if s_h <= 0.0:
                break
            if s_h == s_cur and b_h == b_cur:
                break
            new_codes, new_mse, sum_q, sum_q2, sum_wq = _eval_group_with_sb(values, sum_w, sum_w2, s_h, b_h, qmax)
            if new_mse < best_mse:
                best_mse = new_mse
                best_s = s_h
                best_b = b_h
                best_codes = new_codes
            same_codes = new_codes == codes
            s_cur = s_h
            b_cur = b_h
            codes = new_codes
            if same_codes:
                break

    # Final exact bias-residual compensation check under the chosen f16 scale.
    if best_s > 0.0:
        sum_q_best = sum(best_codes)
        b_opt = _clamp_f16((sum_w - best_s * sum_q_best) * inv_n)
        if b_opt != best_b:
            opt_codes, opt_mse, _, _, _ = _eval_group_with_sb(values, sum_w, sum_w2, best_s, b_opt, qmax)
            if opt_mse < best_mse:
                best_mse = opt_mse
                best_b = b_opt
                best_codes = opt_codes

    return best_s, best_b, best_codes, best_mse


def _pack_group_codes(codes: Sequence[int], bits: int, dst: bytearray, dst_off: int) -> None:
    """Pack one group's unsigned codes LSB-first straight into `dst[dst_off..]`."""
    n = len(codes)
    if bits == 4:
        for i in range(0, n, 2):
            dst[dst_off] = (codes[i] & 0x0F) | ((codes[i + 1] & 0x0F) << 4)
            dst_off += 1
    elif bits == 3:
        for i in range(0, n, 8):
            word = (
                (codes[i] & 0x07)
                | ((codes[i + 1] & 0x07) << 3)
                | ((codes[i + 2] & 0x07) << 6)
                | ((codes[i + 3] & 0x07) << 9)
                | ((codes[i + 4] & 0x07) << 12)
                | ((codes[i + 5] & 0x07) << 15)
                | ((codes[i + 6] & 0x07) << 18)
                | ((codes[i + 7] & 0x07) << 21)
            )
            dst[dst_off] = word & 0xFF
            dst[dst_off + 1] = (word >> 8) & 0xFF
            dst[dst_off + 2] = (word >> 16) & 0xFF
            dst_off += 3
    elif bits == 2:
        for i in range(0, n, 4):
            dst[dst_off] = (
                (codes[i] & 0x03)
                | ((codes[i + 1] & 0x03) << 2)
                | ((codes[i + 2] & 0x03) << 4)
                | ((codes[i + 3] & 0x03) << 6)
            )
            dst_off += 1
    elif bits == 5:
        packed = pack_mlx_affine_5bit(codes)
        dst[dst_off : dst_off + len(packed)] = packed
    elif bits == 6:
        packed = pack_mlx_affine_6bit(codes)
        dst[dst_off : dst_off + len(packed)] = packed
    elif bits == 8:
        packed = pack_mlx_affine_8bit(codes)
        dst[dst_off : dst_off + len(packed)] = packed
    else:
        raise ValueError(f"unsupported quant bits {bits}")


def quantize_rows_affine(
    rows: Sequence[Sequence[float]],
    bits: int,
    *,
    group_size: int = 64,
    use_rco: bool = True,
    rco_iters: int = 3,
    compute_minmax_mse: bool = False,
    col_weights: Sequence[float] | None = None,
) -> tuple[bytes, bytes, float, float]:
    """Quantize a batch of 2D rows `[n_rows, k]` into row-major MLX affine bytes.

    Returns `(qweight_bytes, scale_bias_f16_bytes, mean_mse, mean_minmax_mse)`.
    When `compute_minmax_mse` is False and `use_rco` is True, `mean_minmax_mse`
    equals `mean_mse` (avoiding redundant baseline passes on large checkpoints).
    """
    if bits not in _SUPPORTED_AFFINE_BITS:
        raise ValueError(f"unsupported quant bits {bits}")
    if group_size not in AFFINE_GROUP_SIZES:
        raise ValueError(f"unsupported quant group_size {group_size} (expected {AFFINE_GROUP_SIZES})")
    if not rows:
        return b"", b"", 0.0, 0.0
    k = len(rows[0])
    if k <= 0 or k % group_size != 0:
        raise ValueError(f"quantized row width k={k} must be a positive multiple of {group_size}")
    if col_weights is not None and len(col_weights) != k:
        raise ValueError(f"col_weights length {len(col_weights)} != row width k={k}")
    n_rows = len(rows)
    groups = k // group_size
    grp_data_bytes = (group_size * bits) // 8
    row_data_bytes = groups * grp_data_bytes
    row_param_bytes = groups * 4

    q_out = bytearray(n_rows * row_data_bytes)
    p_out = bytearray(n_rows * row_param_bytes)
    pack_sb = _F16_PAIR_STRUCT.pack_into

    grp_w_norms: list[list[float] | None] | None = None
    grp_weights_raw: list[Sequence[float]] | None = None
    if col_weights is not None:
        grp_weights_raw = [col_weights[g * group_size : (g + 1) * group_size] for g in range(groups)]
        if compute_minmax_mse or not use_rco:
            grp_w_norms = [_normalize_group_weights(gw, group_size) for gw in grp_weights_raw]

    mse_sum = 0.0
    mm_mse_sum = 0.0
    total_groups = n_rows * groups
    qmax = (1 << bits) - 1

    for r_idx, row in enumerate(rows):
        if len(row) != k:
            raise ValueError(f"row {r_idx} has length {len(row)}, expected {k}")
        d_base = r_idx * row_data_bytes
        p_base = r_idx * row_param_bytes
        for g in range(groups):
            grp = row[g * group_size : (g + 1) * group_size]
            gw = grp_weights_raw[g] if grp_weights_raw is not None else None
            if use_rco:
                s_h, b_h, codes, mse = quantize_group_rco(grp, bits, iters=rco_iters, weights=gw)
                mse_sum += mse
                if compute_minmax_mse:
                    s_mm, b_mm, _, mm_mse = quantize_group_minmax(grp, bits)
                    if grp_w_norms is not None and grp_w_norms[g] is not None:
                        _, mm_mse, _, _, _ = _eval_group_with_sb_weighted(
                            grp, grp_w_norms[g], s_mm, b_mm, qmax  # type: ignore[arg-type]
                        )
                    mm_mse_sum += mm_mse
            else:
                s_h, b_h, codes, mse = quantize_group_minmax(grp, bits)
                if grp_w_norms is not None and grp_w_norms[g] is not None:
                    _, mse, _, _, _ = _eval_group_with_sb_weighted(
                        grp, grp_w_norms[g], s_h, b_h, qmax  # type: ignore[arg-type]
                    )
                mse_sum += mse
                mm_mse_sum += mse
            _pack_group_codes(codes, bits, q_out, d_base + g * grp_data_bytes)
            pack_sb(p_out, p_base + g * 4, s_h, b_h)

    mean_mse = mse_sum / total_groups
    mean_mm = (mm_mse_sum / total_groups) if (compute_minmax_mse or not use_rco) else mean_mse
    return bytes(q_out), bytes(p_out), mean_mse, mean_mm


def _quantize_worker_task(
    args: tuple[list[list[float]], int, int, bool, int, Sequence[float] | None],
) -> tuple[bytes, bytes, float]:
    rows, bits, group_size, use_rco, rco_iters, col_weights = args
    q_bytes, p_bytes, mse, _ = quantize_rows_affine(
        rows,
        bits,
        group_size=group_size,
        use_rco=use_rco,
        rco_iters=rco_iters,
        col_weights=col_weights,
    )
    return q_bytes, p_bytes, mse


# ---------------------------------------------------------------------------
# Optional Zero-Dependency `ctypes` Bridge to `libaminfer.dylib` Native RCO
# ---------------------------------------------------------------------------

_NATIVE_RCO_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}
_ACCELERATE_LIB_CACHE: list[ctypes.CDLL | None] = []
_STATS_SCRATCH: dict[str, object] = {}


class _VImageBuffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("height", ctypes.c_ulong),
        ("width", ctypes.c_ulong),
        ("rowBytes", ctypes.c_size_t),
    ]


def _is_native_rco_disabled() -> bool:
    flag = os.environ.get("AMINFER_DISABLE_NATIVE_RCO", "")
    return flag.strip().lower() in ("1", "true", "yes", "on")


def _reset_native_rco_lib_cache() -> None:
    _NATIVE_RCO_LIB_CACHE.clear()


def _load_native_rco_lib() -> ctypes.CDLL | None:
    """Locate and cache `libaminfer.dylib` exposing `ami_sdk_quantize_rows_affine_raw`.

    Returns `None` gracefully when `AMINFER_DISABLE_NATIVE_RCO=1`, `libaminfer.dylib`
    has not been built, or an older library lacks `ami_sdk_quantize_rows_affine_raw`.
    """
    if _is_native_rco_disabled():
        return None

    env_path = os.environ.get("AMINFER_LIB_PATH", "").strip()
    repo_cand = pathlib.Path(__file__).resolve().parents[3] / "zig-out" / "lib" / "libaminfer.dylib"
    cache_key = env_path
    if cache_key in _NATIVE_RCO_LIB_CACHE:
        cached = _NATIVE_RCO_LIB_CACHE[cache_key]
        if cached is not None or env_path or not repo_cand.is_file():
            return cached

    candidates: list[str] = []
    if env_path:
        candidates.append(str(pathlib.Path(env_path).expanduser()))
    else:
        if repo_cand.is_file():
            candidates.append(str(repo_cand))
        candidates.append("libaminfer.dylib")
        found = ctypes.util.find_library("aminfer")
        if found:
            candidates.append(found)

    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        fn = getattr(lib, "ami_sdk_quantize_rows_affine_raw", None)
        if fn is None:
            continue
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int32
        deq_nvfp4 = getattr(lib, "ami_sdk_dequant_nvfp4_rows_f32", None)
        if deq_nvfp4 is not None:
            deq_nvfp4.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_float,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            deq_nvfp4.restype = ctypes.c_int32
        deq_fp8b = getattr(lib, "ami_sdk_dequant_fp8_block_rows_f32", None)
        if deq_fp8b is not None:
            deq_fp8b.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            deq_fp8b.restype = ctypes.c_int32
        _NATIVE_RCO_LIB_CACHE[cache_key] = lib
        return lib

    _NATIVE_RCO_LIB_CACHE[cache_key] = None
    return None


def _load_accelerate_lib() -> ctypes.CDLL | None:
    """Load macOS `Accelerate.framework` (`vDSP` / `vImage`) for raw float row statistics."""
    if _is_native_rco_disabled():
        return None
    if _ACCELERATE_LIB_CACHE:
        return _ACCELERATE_LIB_CACHE[0]
    try:
        accel = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        accel.vDSP_vspdp.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_ulong,
        ]
        accel.vDSP_sveD.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_ulong,
        ]
        accel.vDSP_svesqD.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_ulong,
        ]
        accel.vDSP_maxmgvD.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_ulong,
        ]
        accel.vImageConvert_Planar16FtoPlanarF.argtypes = [
            ctypes.POINTER(_VImageBuffer),
            ctypes.POINTER(_VImageBuffer),
            ctypes.c_uint32,
        ]
        accel.vImageConvert_Planar16FtoPlanarF.restype = ctypes.c_long
    except (OSError, AttributeError):
        accel = None
    if accel is not None:
        # Optional vDSP scalers used by the Dual-AWQ fast paths; absence must
        # not disable the statistics helpers above, so register separately.
        try:
            accel.vDSP_vmul.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_ulong,
            ]
            accel.vDSP_vmul.restype = None
            accel.vDSP_vsmul.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_ulong,
            ]
            accel.vDSP_vsmul.restype = None
        except AttributeError:
            pass
    _ACCELERATE_LIB_CACHE.append(accel)
    return accel


def _raw_float_stats_fast(
    raw_bytes: bytes,
    src_dtype_code: int,
    n_vals: int,
) -> tuple[float, float, float]:
    """Compute `(sum_w, sum_w2, max_abs)` in float64 directly from raw float bytes."""
    if n_vals <= 0:
        return 0.0, 0.0, 0.0
    accel = _load_accelerate_lib()
    if accel is not None:
        f32_ref: object
        f32_ok = True
        if src_dtype_code == _NATIVE_DTYPE_F32:
            f32_ref = ctypes.c_char_p(raw_bytes)
        elif src_dtype_code == _NATIVE_DTYPE_BF16:
            prev_ba = _STATS_SCRATCH.get("bf16_f32")
            if not isinstance(prev_ba, bytearray) or len(prev_ba) < n_vals * 4:
                prev_ba = bytearray(n_vals * 4)
                _STATS_SCRATCH["bf16_f32"] = prev_ba
            prev_ba[2 : n_vals * 4 : 4] = raw_bytes[0::2]
            prev_ba[3 : n_vals * 4 : 4] = raw_bytes[1::2]
            f32_ref = (ctypes.c_char * (n_vals * 4)).from_buffer(prev_ba)
        else:
            f32_arr = (ctypes.c_float * n_vals)()
            src_vb = _VImageBuffer(
                ctypes.cast(ctypes.c_char_p(raw_bytes), ctypes.c_void_p),
                1,
                n_vals,
                n_vals * 2,
            )
            dst_vb = _VImageBuffer(
                ctypes.cast(f32_arr, ctypes.c_void_p),
                1,
                n_vals,
                n_vals * 4,
            )
            if accel.vImageConvert_Planar16FtoPlanarF(ctypes.byref(src_vb), ctypes.byref(dst_vb), 0) != 0:
                f32_ok = False
            f32_ref = f32_arr

        if f32_ok:
            prev_f64 = _STATS_SCRATCH.get("f64")
            if not isinstance(prev_f64, ctypes.Array) or len(prev_f64) < n_vals:
                prev_f64 = (ctypes.c_double * n_vals)()
                _STATS_SCRATCH["f64"] = prev_f64
            accel.vDSP_vspdp(f32_ref, 1, prev_f64, 1, n_vals)
            out_sum = ctypes.c_double(0.0)
            out_sq = ctypes.c_double(0.0)
            out_max = ctypes.c_double(0.0)
            accel.vDSP_sveD(prev_f64, 1, ctypes.byref(out_sum), n_vals)
            accel.vDSP_svesqD(prev_f64, 1, ctypes.byref(out_sq), n_vals)
            accel.vDSP_maxmgvD(prev_f64, 1, ctypes.byref(out_max), n_vals)
            s_v = float(out_sum.value)
            sq_v = float(out_sq.value)
            mx_v = float(out_max.value)
            if math.isfinite(s_v) and math.isfinite(sq_v) and math.isfinite(mx_v):
                return s_v, sq_v, mx_v

    vals = (
        f32_bytes_to_f32_list(raw_bytes)
        if src_dtype_code == _NATIVE_DTYPE_F32
        else (f16_bytes_to_f32_list(raw_bytes) if src_dtype_code == _NATIVE_DTYPE_F16 else bf16_bytes_to_f32_list(raw_bytes))
    )
    sum_w = math.fsum(vals)
    sum_w2 = math.sumprod(vals, vals)
    max_abs = max(abs(min(vals)), abs(max(vals))) if vals else 0.0
    return sum_w, sum_w2, max_abs


def _pack_col_weights_c_f32(
    col_weights: Sequence[float] | ctypes.Array[ctypes.c_float] | None,
    k: int,
) -> ctypes.Array[ctypes.c_float] | None:
    if col_weights is None:
        return None
    if isinstance(col_weights, ctypes.Array):
        if len(col_weights) != k:
            raise ValueError(f"col_weights length {len(col_weights)} != row width k={k}")
        return col_weights
    if len(col_weights) != k:
        raise ValueError(f"col_weights length {len(col_weights)} != row width k={k}")
    try:
        arr = array.array("f", col_weights)
    except OverflowError:
        clamped = [
            float(x) if (not math.isfinite(float(x)) or abs(float(x)) <= 3.4e38) else math.copysign(3.4e38, float(x))
            for x in col_weights
        ]
        arr = array.array("f", clamped)
    return (ctypes.c_float * k).from_buffer(arr)


def _accel_has_vdsp_scalers(accel: ctypes.CDLL | None) -> bool:
    return (
        accel is not None
        and getattr(accel, "vDSP_vmul", None) is not None
        and getattr(accel, "vDSP_vsmul", None) is not None
    )


def _widen_raw_float_batch_to_f32(
    raw_bytes: bytes | bytearray | memoryview,
    src_dtype_code: int,
    n_vals: int,
    accel: ctypes.CDLL | None,
) -> bytearray:
    """Widen one raw F32/F16/BF16 batch to a contiguous mutable f32 bytearray.

    BF16 widening is pure C slice interleave (`f32[2::4]=bf[0::2]`,
    `f32[3::4]=bf[1::2]`, zeroed low bytes); F16 uses
    `vImageConvert_Planar16FtoPlanarF` when Accelerate is available. No
    per-element Python float objects are created.
    """
    if n_vals < 0:
        raise ValueError(f"n_vals must be non-negative, got {n_vals}")
    if src_dtype_code == _NATIVE_DTYPE_F32:
        if len(raw_bytes) != n_vals * 4:
            raise ValueError(f"raw F32 batch length {len(raw_bytes)} != {n_vals * 4}")
        return bytearray(raw_bytes)
    if src_dtype_code == _NATIVE_DTYPE_BF16:
        if len(raw_bytes) != n_vals * 2:
            raise ValueError(f"raw BF16 batch length {len(raw_bytes)} != {n_vals * 2}")
        out = bytearray(n_vals * 4)
        raw_mv = memoryview(raw_bytes)
        out[2::4] = raw_mv[0::2]
        out[3::4] = raw_mv[1::2]
        return out
    if src_dtype_code == _NATIVE_DTYPE_F16:
        if len(raw_bytes) != n_vals * 2:
            raise ValueError(f"raw F16 batch length {len(raw_bytes)} != {n_vals * 2}")
        src_keepalive = raw_bytes if isinstance(raw_bytes, bytes) else bytes(raw_bytes)
        if accel is None or getattr(accel, "vImageConvert_Planar16FtoPlanarF", None) is None:
            return bytearray(array.array("f", struct.unpack(f"<{n_vals}e", src_keepalive)).tobytes())
        out = bytearray(n_vals * 4)
        src_c = ctypes.create_string_buffer(src_keepalive, len(src_keepalive)) if src_keepalive else None
        dst_c = (ctypes.c_char * len(out)).from_buffer(out) if out else None
        src_vb = _VImageBuffer(
            ctypes.cast(src_c, ctypes.c_void_p) if src_c is not None else None,
            1,
            n_vals,
            n_vals * 2,
        )
        dst_vb = _VImageBuffer(
            ctypes.cast(dst_c, ctypes.c_void_p) if dst_c is not None else None,
            1,
            n_vals,
            n_vals * 4,
        )
        if n_vals > 0 and accel.vImageConvert_Planar16FtoPlanarF(ctypes.byref(src_vb), ctypes.byref(dst_vb), 0) != 0:
            raise RuntimeError("vImageConvert_Planar16FtoPlanarF failed while widening F16 batch")
        _ = src_c  # keep source buffer alive across Accelerate call
        return out
    raise ValueError(f"unsupported src_dtype_code {src_dtype_code} (expected 0=F32, 1=F16, 2=BF16)")


def _apply_col_scale_vdsp(
    buf_base_addr: int,
    cnt: int,
    k: int,
    seg_addr: int,
    accel: ctypes.CDLL,
) -> None:
    """Scale every row of a flat f32 buffer by the same column vector (`vDSP_vmul`)."""
    vmul = accel.vDSP_vmul
    for r in range(cnt):
        row_addr = buf_base_addr + r * k * 4
        vmul(ctypes.c_void_p(row_addr), 1, ctypes.c_void_p(seg_addr), 1, ctypes.c_void_p(row_addr), 1, k)


def _apply_row_scale_vdsp(
    buf_base_addr: int,
    cnt: int,
    k: int,
    row_off: int,
    scales: Sequence[float],
    *,
    is_fused_gate_up: bool,
    intermediate_size: int,
    accel: ctypes.CDLL,
) -> None:
    """Scale row `r` by `1/s_j` in place (`vDSP_vsmul`); fused gate rows untouched."""
    vsmul = accel.vDSP_vsmul
    scalar = ctypes.c_float(1.0)
    scalar_ref = ctypes.byref(scalar)
    for r_idx in range(cnt):
        r_global = row_off + r_idx
        if is_fused_gate_up:
            if r_global < intermediate_size:
                continue
            j = r_global - intermediate_size
        else:
            j = r_global
        if j < 0 or j >= len(scales):
            raise ValueError(f"up row {r_global} (channel {j}) outside scales length {len(scales)}")
        s = float(scales[j])
        if s == 1.0:
            continue
        scalar.value = 1.0 / s
        row_addr = buf_base_addr + r_idx * k * 4
        vsmul(ctypes.c_void_p(row_addr), 1, scalar_ref, ctypes.c_void_p(row_addr), 1, k)


def quantize_raw_rows_affine_native(
    raw_bytes: bytes | bytearray | memoryview,
    src_dtype_code: int,
    n_rows: int,
    k: int,
    bits: int,
    group_size: int = 64,
    use_rco: bool = True,
    rco_iters: int = 3,
    col_weights: Sequence[float] | ctypes.Array[ctypes.c_float] | None = None,
    num_threads: int = 0,
) -> tuple[bytes, bytes, float]:
    """Quantize raw contiguous `[n_rows, k]` F32/F16/BF16 bytes via `libaminfer.dylib`.

    `src_dtype_code`: `0 = F32`, `1 = F16`, `2 = BF16`.
    Returns `(qweight_bytes, scale_bias_f16_bytes, mean_mse)` with zero `PyFloatObject`
    allocations on the weight matrix.
    """
    if src_dtype_code not in (_NATIVE_DTYPE_F32, _NATIVE_DTYPE_F16, _NATIVE_DTYPE_BF16):
        raise ValueError(f"unsupported native src_dtype_code {src_dtype_code} (expected 0=F32, 1=F16, 2=BF16)")
    if bits not in _SUPPORTED_AFFINE_BITS:
        raise ValueError(f"unsupported quant bits {bits}")
    if group_size not in AFFINE_GROUP_SIZES:
        raise ValueError(f"unsupported quant group_size {group_size} (expected {AFFINE_GROUP_SIZES})")
    if k <= 0 or k % group_size != 0:
        raise ValueError(f"quantized row width k={k} must be a positive multiple of {group_size}")
    if n_rows < 0:
        raise ValueError(f"n_rows must be non-negative, got {n_rows}")

    elem_bytes = 4 if src_dtype_code == _NATIVE_DTYPE_F32 else 2
    expected_bytes = n_rows * k * elem_bytes
    raw_mv = memoryview(raw_bytes)
    if raw_mv.nbytes != expected_bytes:
        raise ValueError(
            f"raw_bytes length {raw_mv.nbytes} != expected {expected_bytes} for [{n_rows}, {k}] (dtype_code={src_dtype_code})"
        )
    cw_c = _pack_col_weights_c_f32(col_weights, k)
    if n_rows == 0:
        return b"", b"", 0.0

    lib = _load_native_rco_lib()
    if lib is None:
        raise RuntimeError("libaminfer native RCO helper (ami_sdk_quantize_rows_affine_raw) is not available")

    src_keepalive: object
    if isinstance(raw_bytes, bytes):
        src_keepalive = raw_bytes
        src_arg: object = ctypes.c_char_p(raw_bytes)
    elif not raw_mv.readonly and raw_mv.contiguous:
        src_keepalive = raw_mv
        src_arg = (ctypes.c_char * expected_bytes).from_buffer(raw_mv)
    else:
        raw_copy = raw_mv.tobytes()
        src_keepalive = raw_copy
        src_arg = ctypes.c_char_p(raw_copy)

    q_len = n_rows * ((k * bits) // 8)
    p_len = n_rows * (k // group_size) * 4
    q_buf = ctypes.create_string_buffer(q_len)
    p_buf = ctypes.create_string_buffer(p_len)
    mse_out = ctypes.c_double(0.0)
    eff_threads = max(0, int(num_threads))

    rc = lib.ami_sdk_quantize_rows_affine_raw(
        src_arg,
        src_dtype_code,
        n_rows,
        k,
        bits,
        group_size,
        1 if use_rco else 0,
        max(0, int(rco_iters)),
        cw_c,
        eff_threads,
        q_buf,
        p_buf,
        ctypes.byref(mse_out),
    )
    _ = src_keepalive
    if rc != 0:
        raise RuntimeError(f"ami_sdk_quantize_rows_affine_raw failed with status {rc}")
    return q_buf.raw, p_buf.raw, float(mse_out.value)


def dequant_nvfp4_rows_f32_native(
    data_raw: bytes | bytearray | memoryview,
    scales_raw: bytes | bytearray | memoryview,
    outer_scale: float,
    n_rows: int,
    k: int,
) -> bytearray:
    """Batch-dequantize row-major NVFP4_G16 bytes into contiguous float32 bytearray via `libaminfer.dylib`."""
    if n_rows == 0:
        return bytearray()
    lib = _load_native_rco_lib()
    fn = getattr(lib, "ami_sdk_dequant_nvfp4_rows_f32", None) if lib is not None else None
    if fn is None:
        raise RuntimeError("libaminfer native NVFP4 dequant helper is not available")
    out_buf = bytearray(n_rows * k * 4)
    out_c = (ctypes.c_char * len(out_buf)).from_buffer(out_buf)
    d_keep = data_raw if isinstance(data_raw, bytes) else bytes(data_raw)
    s_keep = scales_raw if isinstance(scales_raw, bytes) else bytes(scales_raw)
    rc = fn(
        ctypes.c_char_p(d_keep),
        ctypes.c_char_p(s_keep),
        ctypes.c_float(outer_scale),
        ctypes.c_uint32(n_rows),
        ctypes.c_uint32(k),
        out_c,
    )
    if rc != 0:
        raise RuntimeError(f"ami_sdk_dequant_nvfp4_rows_f32 failed with status {rc}")
    return out_buf


def dequant_fp8_block_rows_f32_native(
    data_raw: bytes | bytearray | memoryview,
    scales_c: ctypes.Array[ctypes.c_float],
    *,
    row_start: int = 0,
    row_indices: Sequence[int] | None = None,
    n_rows: int,
    total_rows: int,
    k: int,
) -> bytes:
    """Batch-dequantize row-major FP8_E4M3_BLOCK (128x128) bytes into contiguous float32 bytes via `libaminfer.dylib`."""
    if n_rows == 0:
        return b""
    lib = _load_native_rco_lib()
    fn = getattr(lib, "ami_sdk_dequant_fp8_block_rows_f32", None) if lib is not None else None
    if fn is None:
        raise RuntimeError("libaminfer native FP8_E4M3_BLOCK dequant helper is not available")
    out_c = ctypes.create_string_buffer(n_rows * k * 4)
    d_keep = data_raw if isinstance(data_raw, bytes) else bytes(data_raw)
    idx_c = (ctypes.c_uint32 * n_rows)(*row_indices) if row_indices is not None else None
    rc = fn(
        ctypes.c_char_p(d_keep),
        scales_c,
        idx_c,
        ctypes.c_uint32(row_start),
        ctypes.c_uint32(n_rows),
        ctypes.c_uint32(total_rows),
        ctypes.c_uint32(k),
        out_c,
    )
    _ = d_keep
    if rc != 0:
        raise RuntimeError(f"ami_sdk_dequant_fp8_block_rows_f32 failed with status {rc}")
    return out_c.raw


# ---------------------------------------------------------------------------
# Fast Exact SWAR 8-Bin OLS RCO `q3_affine -> q2_affine` Transcoder (W17)
# ---------------------------------------------------------------------------

_Q3_CAND_MAPS: tuple[tuple[int, ...], ...] = (
    (0, 0, 1, 1, 2, 2, 3, 3),
    (0, 0, 1, 1, 1, 2, 2, 3),
    (0, 1, 1, 2, 2, 2, 3, 3),
    (0, 0, 0, 1, 2, 2, 3, 3),
    (0, 0, 1, 1, 2, 3, 3, 3),
    (0, 1, 1, 1, 2, 2, 2, 3),
    (0, 0, 1, 2, 2, 2, 3, 3),
    (0, 0, 1, 1, 2, 2, 2, 3),
    (0, 1, 1, 2, 2, 3, 3, 3),
    (0, 0, 0, 1, 1, 2, 3, 3),
    (0, 0, 1, 2, 2, 3, 3, 3),
    (0, 1, 2, 2, 2, 2, 3, 3),
    (0, 0, 0, 1, 2, 3, 3, 3),
    (0, 0, 1, 1, 1, 2, 3, 3),
    (0, 1, 1, 1, 1, 2, 2, 3),
    (0, 1, 1, 2, 2, 2, 2, 3),
)
_Q3_TABLES_READY = False
_Q3_LUT12_HIST: tuple[int, ...] = ()
_Q3_CAND_Q: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
_Q3_MAP_POS: dict[tuple[int, ...], bytes] = {}
_Q3_MAP_NEG: dict[tuple[int, ...], bytes] = {}


def _ensure_q3_to_q2_tables() -> None:
    global _Q3_TABLES_READY, _Q3_LUT12_HIST, _Q3_CAND_Q, _Q3_MAP_POS, _Q3_MAP_NEG
    if _Q3_TABLES_READY:
        return
    lut12_codes = tuple((x & 7, (x >> 3) & 7, (x >> 6) & 7, (x >> 9) & 7) for x in range(4096))
    _Q3_LUT12_HIST = tuple(
        (1 << (8 * c0)) + (1 << (8 * c1)) + (1 << (8 * c2)) + (1 << (8 * c3))
        for (c0, c1, c2, c3) in lut12_codes
    )
    _Q3_CAND_Q = [
        (m, tuple(q * q for q in m), tuple(ki * q for ki, q in enumerate(m)))
        for m in _Q3_CAND_MAPS
    ]
    _Q3_MAP_POS = {
        m: bytes(m[c0] | (m[c1] << 2) | (m[c2] << 4) | (m[c3] << 6) for (c0, c1, c2, c3) in lut12_codes)
        for m in _Q3_CAND_MAPS
    }
    _Q3_MAP_NEG = {
        m: bytes(
            (3 - m[c0]) | ((3 - m[c1]) << 2) | ((3 - m[c2]) << 4) | ((3 - m[c3]) << 6)
            for (c0, c1, c2, c3) in lut12_codes
        )
        for m in _Q3_CAND_MAPS
    }
    _Q3_TABLES_READY = True


def _decode_sf_float_tuple(raw: bytes | bytearray | memoryview, dtype_str: str) -> tuple[float, ...]:
    if dtype_str == "F16":
        n = len(raw) // 2
        return struct.unpack(f"<{n}e", raw)
    if dtype_str == "BF16":
        n = len(raw) // 2
        f32 = bytearray(n * 4)
        f32[2::4] = raw[0::2]
        f32[3::4] = raw[1::2]
        return struct.unpack(f"<{n}f", f32)
    if dtype_str == "F32":
        n = len(raw) // 4
        return struct.unpack(f"<{n}f", raw)
    raise ValueError(f"unsupported float dtype {dtype_str}")


def quantize_q3_blob_to_q2_rco(
    q3_data: bytes | bytearray | memoryview,
    s_vals: Sequence[float],
    b_vals: Sequence[float],
    n_rows: int,
    k: int,
    *,
    group_size: int = 64,
    compute_mse: bool = True,
) -> tuple[bytes, bytes, float]:
    """Exact 8-bin closed-form ridge-OLS RCO transcoding from MLX `q3_affine` to `q2_affine`.

    Because every weight in a `q3_affine` group takes one of 8 exact levels
    `w = b3 + u * s3` (`u in 0..7`), factoring OLS over the 8-bin histogram `h[0..7]`
    (extracted via SWAR 12-bit lookup tables) is mathematically exact (handles both
    positive and negative MLX `s3`) while running ~20x faster than 64-float dequant+RCO
    with strictly bounded RAM.
    """
    if group_size != 64 or k <= 0 or k % 64 != 0 or n_rows <= 0:
        raise ValueError(f"invalid q3->q2 geometry: n_rows={n_rows}, k={k}, group_size={group_size}")
    _ensure_q3_to_q2_tables()
    groups_per_row = k // 64
    total_groups = n_rows * groups_per_row
    if len(q3_data) != total_groups * 24:
        raise ValueError(f"q3_data length {len(q3_data)} != expected {total_groups * 24}")
    if len(s_vals) != total_groups or len(b_vals) != total_groups:
        raise ValueError(f"scale/bias count mismatch: expected {total_groups}")

    words = struct.unpack(f"<{total_groups * 6}I", q3_data)
    out_q2 = bytearray(total_groups * 16)
    out_sb = [0.0] * (total_groups * 2)
    lhist = _Q3_LUT12_HIST
    cand_q = _Q3_CAND_Q
    map_pos = _Q3_MAP_POS
    map_neg = _Q3_MAP_NEG
    f16_max = _F16_MAX
    mse_sum = 0.0

    for g in range(total_groups):
        wi = g * 6
        w0 = words[wi]
        w1 = words[wi + 1]
        w2 = words[wi + 2]
        w3 = words[wi + 3]
        w4 = words[wi + 4]
        w5 = words[wi + 5]
        n0 = w0 & 0xFFF
        n1 = (w0 >> 12) & 0xFFF
        n2 = (w0 >> 24) | ((w1 & 0xF) << 8)
        n3 = (w1 >> 4) & 0xFFF
        n4 = (w1 >> 16) & 0xFFF
        n5 = (w1 >> 28) | ((w2 & 0xFF) << 4)
        n6 = (w2 >> 8) & 0xFFF
        n7 = w2 >> 20
        n8 = w3 & 0xFFF
        n9 = (w3 >> 12) & 0xFFF
        n10 = (w3 >> 24) | ((w4 & 0xF) << 8)
        n11 = (w4 >> 4) & 0xFFF
        n12 = (w4 >> 16) & 0xFFF
        n13 = (w4 >> 28) | ((w5 & 0xFF) << 4)
        n14 = (w5 >> 8) & 0xFFF
        n15 = w5 >> 20

        H = (
            lhist[n0] + lhist[n1] + lhist[n2] + lhist[n3]
            + lhist[n4] + lhist[n5] + lhist[n6] + lhist[n7]
            + lhist[n8] + lhist[n9] + lhist[n10] + lhist[n11]
            + lhist[n12] + lhist[n13] + lhist[n14] + lhist[n15]
        )
        h0 = H & 0xFF
        h1 = (H >> 8) & 0xFF
        h2 = (H >> 16) & 0xFF
        h3 = (H >> 24) & 0xFF
        h4 = (H >> 32) & 0xFF
        h5 = (H >> 40) & 0xFF
        h6 = (H >> 48) & 0xFF
        h7 = (H >> 56) & 0xFF

        s3 = s_vals[g]
        b3 = b_vals[g]
        if s3 == 0.0 or not math.isfinite(s3) or not math.isfinite(b3):
            out_sb[2 * g] = 0.0
            out_sb[2 * g + 1] = _clamp_f16(b3)
            continue

        sum_u = h1 + 2 * h2 + 3 * h3 + 4 * h4 + 5 * h5 + 6 * h6 + 7 * h7
        best_score = -1.0
        best_su = 0.0
        best_bu = sum_u / 64.0
        best_m = _Q3_CAND_MAPS[0]

        for m, q2t, kqt in cand_q:
            sq = h1 * m[1] + h2 * m[2] + h3 * m[3] + h4 * m[4] + h5 * m[5] + h6 * m[6] + h7 * m[7]
            sq2 = h1 * q2t[1] + h2 * q2t[2] + h3 * q2t[3] + h4 * q2t[4] + h5 * q2t[5] + h6 * q2t[6] + h7 * q2t[7]
            denom = 64 * sq2 - sq * sq
            if denom <= 0:
                continue
            suq = h1 * kqt[1] + h2 * kqt[2] + h3 * kqt[3] + h4 * kqt[4] + h5 * kqt[5] + h6 * kqt[6] + h7 * kqt[7]
            num = 64 * suq - sum_u * sq
            if num <= 0:
                continue
            sc = (num * num) / denom
            if sc > best_score:
                best_score = sc
                best_su = num / (denom + 1e-8)
                best_bu = (sum_u - best_su * sq) / 64.0
                best_m = m

        if best_score < 0.0:
            # Degenerate group (e.g. 1 or 2 occupied q3 bins): fall back to exact 64-float RCO.
            grp_f32: list[float] = []
            for nib in (n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15):
                grp_f32.append(b3 + (nib & 7) * s3)
                grp_f32.append(b3 + ((nib >> 3) & 7) * s3)
                grp_f32.append(b3 + ((nib >> 6) & 7) * s3)
                grp_f32.append(b3 + ((nib >> 9) & 7) * s3)
            sh, bh, codes_fb, mse_fb = quantize_group_rco(grp_f32, 2, iters=3)
            out_sb[2 * g] = sh
            out_sb[2 * g + 1] = bh
            _pack_group_codes(codes_fb, 2, out_q2, g * 16)
            if compute_mse:
                mse_sum += mse_fb
            continue

        if s3 > 0.0:
            s2_raw = best_su * s3
            b2_raw = b3 + best_bu * s3
            tbl = map_pos[best_m]
            neg_scale = False
        else:
            s2_raw = -best_su * s3
            b2_raw = b3 + (best_bu + 3.0 * best_su) * s3
            tbl = map_neg[best_m]
            neg_scale = True

        if s2_raw > f16_max:
            s2_raw = f16_max
        elif s2_raw < 0.0:
            s2_raw = 0.0
        if b2_raw > f16_max:
            b2_raw = f16_max
        elif b2_raw < -f16_max:
            b2_raw = -f16_max
        out_sb[2 * g] = s2_raw
        out_sb[2 * g + 1] = b2_raw

        o2 = g * 16
        out_q2[o2] = tbl[n0]
        out_q2[o2 + 1] = tbl[n1]
        out_q2[o2 + 2] = tbl[n2]
        out_q2[o2 + 3] = tbl[n3]
        out_q2[o2 + 4] = tbl[n4]
        out_q2[o2 + 5] = tbl[n5]
        out_q2[o2 + 6] = tbl[n6]
        out_q2[o2 + 7] = tbl[n7]
        out_q2[o2 + 8] = tbl[n8]
        out_q2[o2 + 9] = tbl[n9]
        out_q2[o2 + 10] = tbl[n10]
        out_q2[o2 + 11] = tbl[n11]
        out_q2[o2 + 12] = tbl[n12]
        out_q2[o2 + 13] = tbl[n13]
        out_q2[o2 + 14] = tbl[n14]
        out_q2[o2 + 15] = tbl[n15]

        if compute_mse:
            s2_h, b2_h = _round_pair_f16(s2_raw, b2_raw)
            hs = (h0, h1, h2, h3, h4, h5, h6, h7)
            err2 = 0.0
            if neg_scale:
                for ki in range(8):
                    hk = hs[ki]
                    if hk:
                        d = (b3 + ki * s3) - (b2_h + (3 - best_m[ki]) * s2_h)
                        err2 += hk * d * d
            else:
                for ki in range(8):
                    hk = hs[ki]
                    if hk:
                        d = (b3 + ki * s3) - (b2_h + best_m[ki] * s2_h)
                        err2 += hk * d * d
            mse_sum += err2 / 64.0

    out_p = struct.pack(f"<{total_groups * 2}e", *out_sb)
    return bytes(out_q2), out_p, (mse_sum / total_groups if compute_mse else 0.0)


def _q3_to_q2_worker_task(
    args: tuple[bytes, bytes, bytes | None, str, int, int, bool]
) -> tuple[bytes, bytes, float]:
    """Worker task for parallel streaming `q3_affine -> q2_affine` expert transcoding."""
    q3_data, s_or_p_bytes, b_bytes, param_fmt, n_rows, k, compute_mse = args
    if param_fmt == "amf_half2":
        total_groups = n_rows * (k // 64)
        pairs = struct.unpack(f"<{total_groups * 2}e", s_or_p_bytes)
        s_vals = pairs[0::2]
        b_vals = pairs[1::2]
    else:
        assert b_bytes is not None
        s_vals = _decode_sf_float_tuple(s_or_p_bytes, param_fmt)
        b_vals = _decode_sf_float_tuple(b_bytes, param_fmt)
    return quantize_q3_blob_to_q2_rco(
        q3_data, s_vals, b_vals, n_rows, k, group_size=64, compute_mse=compute_mse
    )


# ---------------------------------------------------------------------------
# ARMv9 SME2 `LUT16` (`ZT0`, QuantParamKind = 1) Codebook Packer (ADR-0018, W17)
# ---------------------------------------------------------------------------


def _lloyd_1d_unweighted(
    sv: list[float],
    ps: list[float],
    ps2: list[float],
    init_centroids: list[float],
    lloyd_iters: int,
) -> tuple[list[float], float]:
    L = len(init_centroids)
    n = len(sv)
    c_vec = sorted(init_centroids)
    for _ in range(lloyd_iters):
        bounds = [0.5 * (c_vec[j] + c_vec[j + 1]) for j in range(L - 1)]
        prev = 0
        moved = False
        for j in range(L):
            nxt = bisect.bisect_right(sv, bounds[j], prev) if j < L - 1 else n
            if nxt > prev:
                nc = (ps[nxt] - ps[prev]) / (nxt - prev)
                if abs(nc - c_vec[j]) > 1e-8:
                    moved = True
                c_vec[j] = nc
            prev = nxt
        if not moved:
            break
    bounds = [0.5 * (c_vec[j] + c_vec[j + 1]) for j in range(L - 1)]
    prev = 0
    sse = 0.0
    for j in range(L):
        nxt = bisect.bisect_right(sv, bounds[j], prev) if j < L - 1 else n
        if nxt > prev:
            cj = c_vec[j]
            cnt = nxt - prev
            sse += max(0.0, (ps2[nxt] - ps2[prev]) - 2.0 * cj * (ps[nxt] - ps[prev]) + cnt * cj * cj)
        prev = nxt
    return c_vec, sse


def _lloyd_1d_weighted(
    sv: list[float],
    pw: list[float],
    pwx: list[float],
    pwx2: list[float],
    init_centroids: list[float],
    lloyd_iters: int,
) -> tuple[list[float], float]:
    L = len(init_centroids)
    n = len(sv)
    c_vec = sorted(init_centroids)
    for _ in range(lloyd_iters):
        bounds = [0.5 * (c_vec[j] + c_vec[j + 1]) for j in range(L - 1)]
        prev = 0
        moved = False
        for j in range(L):
            nxt = bisect.bisect_right(sv, bounds[j], prev) if j < L - 1 else n
            if nxt > prev:
                w_seg = pw[nxt] - pw[prev]
                if w_seg > 0.0:
                    nc = (pwx[nxt] - pwx[prev]) / w_seg
                    if abs(nc - c_vec[j]) > 1e-8:
                        moved = True
                    c_vec[j] = nc
            prev = nxt
        if not moved:
            break
    bounds = [0.5 * (c_vec[j] + c_vec[j + 1]) for j in range(L - 1)]
    prev = 0
    wsse = 0.0
    for j in range(L):
        nxt = bisect.bisect_right(sv, bounds[j], prev) if j < L - 1 else n
        if nxt > prev:
            cj = c_vec[j]
            w_seg = pw[nxt] - pw[prev]
            wsse += max(0.0, (pwx2[nxt] - pwx2[prev]) - 2.0 * cj * (pwx[nxt] - pwx[prev]) + w_seg * cj * cj)
        prev = nxt
    return c_vec, wsse


def fit_lut16_panel_group(
    tile_rows: Sequence[Sequence[float]],
    bits: int,
    *,
    col_weights: Sequence[float] | None = None,
    lloyd_iters: int = 10,
    bias_iters: int = 2,
) -> tuple[list[float], list[float], list[list[int]], float]:
    """Fit a per-`(panel, group)` weighted Lloyd-Max `ZT0` codebook + per-column `f16` RCO biases.

    Returns `(cb16_f16, biases16_f16, codes_2d, mse)` matching `src/cpu/sme.zig:packQuantLut16Panel64`:
    - `cb16_f16` has 16 IEEE-`f16` floats (`q2` uses `cb[0..4]`, `q3` `cb[0..8]`, `q4` `cb[0..16]`;
      unused entries are strictly `0.0`).
    - `biases16_f16` has 16 IEEE-`f16` per-column biases (padded columns `>= n_active` are `0.0`).
    - `codes_2d` has `n_active` rows of 64 integer codes in `0..(1 << bits) - 1`.
    - Exact dequantization formula: `w_hat[c, k] = float(f16(cb[code])) + float(f16(bias[c]))`.
    """
    if bits not in (2, 3, 4):
        raise ValueError(f"unsupported lut16 quant bits {bits} (expected 2, 3, or 4)")
    n_active = len(tile_rows)
    if not (1 <= n_active <= SME2_PANEL_COLS):
        raise ValueError(f"tile_rows must contain 1..16 rows, got {n_active}")
    L = 1 << bits
    g_len = len(tile_rows[0])
    if g_len != SME2_GROUP_K:
        raise ValueError(f"each tile row must have length {SME2_GROUP_K}, got {g_len}")
    if col_weights is not None and len(col_weights) != n_active:
        raise ValueError(f"col_weights length {len(col_weights)} != n_active {n_active}")

    biases = [_clamp_f16(math.fsum(r) / g_len) for r in tile_rows]
    n_tot = n_active * g_len

    if col_weights is None:
        sv = sorted(x - biases[c] for c, r in enumerate(tile_rows) for x in r)
        lo, hi = sv[0], sv[-1]
        if hi <= lo:
            cb16 = [0.0] * 16
            b16 = biases + [0.0] * (SME2_PANEL_COLS - n_active)
            codes = [[0] * g_len for _ in range(n_active)]
            err2 = 0.0
            for c, r in enumerate(tile_rows):
                bc = biases[c]
                for x in r:
                    d = x - bc
                    err2 += d * d
            return cb16, b16, codes, err2 / n_tot

        ps = [0.0] * (n_tot + 1)
        ps2 = [0.0] * (n_tot + 1)
        acc = 0.0
        acc2 = 0.0
        for i, x in enumerate(sv):
            acc += x
            acc2 += x * x
            ps[i + 1] = acc
            ps2[i + 1] = acc2

        # Candidate 1: LBG variance-splitting init (automatically captures heavy tails / outliers).
        cuts = [0, n_tot]
        while len(cuts) - 1 < L:
            best_i = -1
            best_sse = -1.0
            for i in range(len(cuts) - 1):
                a, b = cuts[i], cuts[i + 1]
                cnt = b - a
                if cnt < 2:
                    continue
                m = (ps[b] - ps[a]) / cnt
                seg_sse = (ps2[b] - ps2[a]) - cnt * m * m
                if seg_sse > best_sse:
                    best_sse = seg_sse
                    best_i = i
            if best_i < 0:
                break
            a, b = cuts[best_i], cuts[best_i + 1]
            mean_seg = (ps[b] - ps[a]) / (b - a)
            mid = bisect.bisect_right(sv, mean_seg, a, b)
            if mid <= a:
                mid = a + 1
            elif mid >= b:
                mid = b - 1
            cuts.insert(best_i + 1, mid)
        init_lbg = [(ps[cuts[i + 1]] - ps[cuts[i]]) / (cuts[i + 1] - cuts[i]) for i in range(len(cuts) - 1)]
        while len(init_lbg) < L:
            init_lbg.append(init_lbg[-1])
        c_lbg, sse_lbg = _lloyd_1d_unweighted(sv, ps, ps2, init_lbg, lloyd_iters)

        # Candidate 2: uniform-span centered init + Lloyd-Max.
        init_unif = [lo + (hi - lo) * ((j + 0.5) / L) for j in range(L)]
        c_unif, sse_unif = _lloyd_1d_unweighted(sv, ps, ps2, init_unif, lloyd_iters)
        cb_l = c_lbg if sse_lbg <= sse_unif else c_unif
    else:
        pairs = sorted(
            (x - biases[c], max(1e-6, float(col_weights[c])))
            for c, r in enumerate(tile_rows)
            for x in r
        )
        sv = [p[0] for p in pairs]
        lo, hi = sv[0], sv[-1]
        if hi <= lo:
            cb16 = [0.0] * 16
            b16 = biases + [0.0] * (SME2_PANEL_COLS - n_active)
            codes = [[0] * g_len for _ in range(n_active)]
            err2 = 0.0
            for c, r in enumerate(tile_rows):
                bc = biases[c]
                for x in r:
                    d = x - bc
                    err2 += d * d
            return cb16, b16, codes, err2 / n_tot

        pw = [0.0] * (n_tot + 1)
        pwx = [0.0] * (n_tot + 1)
        pwx2 = [0.0] * (n_tot + 1)
        aw = ax = ax2 = 0.0
        for i, (x, wt) in enumerate(pairs):
            aw += wt
            ax += wt * x
            ax2 += wt * x * x
            pw[i + 1] = aw
            pwx[i + 1] = ax
            pwx2[i + 1] = ax2

        cuts = [0, n_tot]
        while len(cuts) - 1 < L:
            best_i = -1
            best_sse = -1.0
            for i in range(len(cuts) - 1):
                a, b = cuts[i], cuts[i + 1]
                if b - a < 2:
                    continue
                w_seg = pw[b] - pw[a]
                if w_seg <= 0.0:
                    continue
                m = (pwx[b] - pwx[a]) / w_seg
                seg_sse = (pwx2[b] - pwx2[a]) - w_seg * m * m
                if seg_sse > best_sse:
                    best_sse = seg_sse
                    best_i = i
            if best_i < 0:
                break
            a, b = cuts[best_i], cuts[best_i + 1]
            mean_seg = (pwx[b] - pwx[a]) / (pw[b] - pw[a])
            mid = bisect.bisect_right(sv, mean_seg, a, b)
            if mid <= a:
                mid = a + 1
            elif mid >= b:
                mid = b - 1
            cuts.insert(best_i + 1, mid)
        init_lbg = [
            (pwx[cuts[i + 1]] - pwx[cuts[i]]) / max(1e-12, pw[cuts[i + 1]] - pw[cuts[i]])
            for i in range(len(cuts) - 1)
        ]
        while len(init_lbg) < L:
            init_lbg.append(init_lbg[-1])
        c_lbg, sse_lbg = _lloyd_1d_weighted(sv, pw, pwx, pwx2, init_lbg, lloyd_iters)
        init_unif = [lo + (hi - lo) * ((j + 0.5) / L) for j in range(L)]
        c_unif, sse_unif = _lloyd_1d_weighted(sv, pw, pwx, pwx2, init_unif, lloyd_iters)
        cb_l = c_lbg if sse_lbg <= sse_unif else c_unif

    def _eval_f16_state(
        cb_cand: Sequence[float],
        b_cand: Sequence[float],
    ) -> tuple[list[float], list[float], list[list[int]], float]:
        cb_h = sorted(_clamp_f16(v) for v in cb_cand)
        b_h = [_clamp_f16(v) for v in b_cand]
        bounds = [0.5 * (cb_h[j] + cb_h[j + 1]) for j in range(L - 1)]
        codes_out: list[list[int]] = []
        err2 = 0.0
        for c, row in enumerate(tile_rows):
            bc = b_h[c]
            rc = [0] * g_len
            for idx, x in enumerate(row):
                j = bisect.bisect_right(bounds, x - bc)
                rc[idx] = j
                d = x - (cb_h[j] + bc)
                err2 += d * d
            codes_out.append(rc)
        return cb_h, b_h, codes_out, err2 / n_tot

    best_cb, best_b, best_codes, best_mse = _eval_f16_state(cb_l, biases)

    # Alternating per-column RCO bias + codebook refinement in exact f16 space.
    cur_cb = list(best_cb)
    cur_b = list(best_b)
    for _ in range(bias_iters):
        bounds = [0.5 * (cur_cb[j] + cur_cb[j + 1]) for j in range(L - 1)]
        new_b = [0.0] * n_active
        c_sums = [0.0] * L
        c_wsums = [0.0] * L
        for c, row in enumerate(tile_rows):
            bc = cur_b[c]
            b_acc = 0.0
            for x in row:
                j = bisect.bisect_right(bounds, x - bc)
                b_acc += x - cur_cb[j]
            nb = _clamp_f16(b_acc / g_len)
            new_b[c] = nb
            wc = 1.0 if col_weights is None else max(1e-6, float(col_weights[c]))
            for x in row:
                res_val = x - nb
                j = bisect.bisect_right(bounds, res_val)
                c_sums[j] += wc * res_val
                c_wsums[j] += wc
        new_cb = [
            (c_sums[j] / c_wsums[j]) if c_wsums[j] > 0.0 else cur_cb[j]
            for j in range(L)
        ]
        cand_cb, cand_b, cand_codes, cand_mse = _eval_f16_state(new_cb, new_b)
        if cand_mse < best_mse:
            best_cb, best_b, best_codes, best_mse = cand_cb, cand_b, cand_codes, cand_mse
        else:
            break
        cur_cb, cur_b = cand_cb, cand_b

    cb16 = best_cb + [0.0] * (16 - L)
    b16 = best_b + [0.0] * (SME2_PANEL_COLS - n_active)
    return cb16, b16, best_codes, best_mse


def pack_lut16_panel_sme2(
    panel_rows: Sequence[Sequence[float]],
    bits: int,
    *,
    group_size: int = 64,
    col_weights: Sequence[float] | None = None,
    lloyd_iters: int = 10,
    bias_iters: int = 2,
) -> tuple[bytes, float]:
    """Fit and pack 1..16 fp32 rows into one `QuantParamKind.LUT16_CODEBOOK` `sme2_panel64` panel."""
    if group_size != SME2_GROUP_K:
        raise ValueError(f"LUT16 sme2_panel64 requires group_size=64, got {group_size}")
    n_active = len(panel_rows)
    if not (1 <= n_active <= SME2_PANEL_COLS):
        raise ValueError(f"panel_rows must contain 1..16 rows, got {n_active}")
    k = len(panel_rows[0])
    if k <= 0 or k % SME2_GROUP_K != 0:
        raise ValueError(f"LUT16 sme2_panel64 requires k > 0 and k % 64 == 0, got {k}")

    groups = k // SME2_GROUP_K
    headers: list[bytes] = []
    full_codes: list[list[int]] = [[0] * k for _ in range(n_active)]
    mse_sum = 0.0
    for g in range(groups):
        k0 = g * SME2_GROUP_K
        k1 = k0 + SME2_GROUP_K
        tile = [row[k0:k1] for row in panel_rows]
        cb16, b16, codes_g, mse_g = fit_lut16_panel_group(
            tile,
            bits,
            col_weights=col_weights,
            lloyd_iters=lloyd_iters,
            bias_iters=bias_iters,
        )
        mse_sum += mse_g
        cb_bytes = _F16_16_STRUCT.pack(*cb16)
        bias_dup = _F16_32_STRUCT.pack(*(v for b in b16 for v in (b, b)))
        headers.append(pack_sme2_lut16_header(cb_bytes, bias_dup))
        for c in range(n_active):
            full_codes[c][k0:k1] = codes_g[c]

    if bits == 4:
        d_rows = [pack_mlx_affine_4bit(rc) for rc in full_codes]
        panel_bytes = pack_sme2_panel64_q4_panel(
            d_rows, None, k, param_kind=QuantParamKind.LUT16_CODEBOOK, group_headers=headers
        )
    elif bits == 3:
        d_rows = [pack_mlx_affine_3bit(rc) for rc in full_codes]
        panel_bytes = pack_sme2_panel64_q3_panel(
            d_rows, None, k, param_kind=QuantParamKind.LUT16_CODEBOOK, group_headers=headers
        )
    elif bits == 2:
        panel_bytes = pack_sme2_panel64_q2_panel(
            full_codes, None, k, param_kind=QuantParamKind.LUT16_CODEBOOK, group_headers=headers
        )
    else:
        raise ValueError(f"unsupported lut16 quant bits {bits}")
    return panel_bytes, mse_sum / groups


def _lut16_batch_worker_task(
    args: tuple[list[list[float]], int, int, int]
) -> tuple[bytes, float]:
    batch_rows, bits, lloyd_iters, bias_iters = args
    parts: list[bytes] = []
    mse_acc = 0.0
    n_panels = 0
    for p0 in range(0, len(batch_rows), SME2_PANEL_COLS):
        pb, pmse = pack_lut16_panel_sme2(
            batch_rows[p0 : p0 + SME2_PANEL_COLS],
            bits,
            lloyd_iters=lloyd_iters,
            bias_iters=bias_iters,
        )
        parts.append(pb)
        mse_acc += pmse
        n_panels += 1
    return b"".join(parts), mse_acc / max(1, n_panels)


def repack_amf_entry_lut16_sme2(
    src_fh,
    entry: PackedTensorMeta,
    new_blob_bytes: int,
    w: _BlobWriter,
    *,
    lloyd_iters: int = 10,
    bias_iters: int = 2,
    workers: int = 1,
) -> float:
    """Stream-convert one quantized `.amf` entry into `QuantParamKind.LUT16_CODEBOOK` `sme2_panel64`."""
    if entry.dtype not in (DType.Q2_AFFINE, DType.Q3_AFFINE, DType.Q4_AFFINE):
        raise ValueError(f"LUT16 repack requires q2/q3/q4 dtype, got {entry.dtype.name} for {entry.name!r}")
    n_rows, k = entry.shape
    bits = _DTYPE_BITS_RANK[entry.dtype]
    groups = k // entry.group_size

    def _iter_row_batches() -> Iterator[list[list[float]]]:
        if entry.layout == TensorLayout.SME2_PANEL64:
            if entry.dtype == DType.Q4_AFFINE:
                panel_bytes = groups * SME2_Q4_GROUP_BYTES
                deq_p = dequantize_sme2_panel64_q4_panel_f32
            elif entry.dtype == DType.Q3_AFFINE:
                panel_bytes = groups * SME2_Q3_GROUP_BYTES
                deq_p = dequantize_sme2_panel64_q3_panel_f32
            else:
                panel_bytes = groups * SME2_Q2_GROUP_BYTES
                deq_p = dequantize_sme2_panel64_q2_panel_f32
            for r0 in range(0, n_rows, _ROW_BATCH_SIZE):
                r1 = min(n_rows, r0 + _ROW_BATCH_SIZE)
                batch: list[list[float]] = []
                for p_start in range(r0, r1, SME2_PANEL_COLS):
                    p_idx = p_start // SME2_PANEL_COLS
                    cnt = min(SME2_PANEL_COLS, n_rows - p_start)
                    raw_p = _read_exact(src_fh, entry.blob_offset + p_idx * panel_bytes, panel_bytes)
                    batch.extend(deq_p(raw_p, k, num_rows=cnt, param_kind=entry.quant_param_kind))
                yield batch
            return

        if entry.dtype == DType.Q4_AFFINE:
            row_d = k // 2
            deq = dequantize_q4_row_f32
        elif entry.dtype == DType.Q3_AFFINE:
            row_d = (k * 3) // 8
            deq = dequantize_q3_row_f32
        else:
            row_d = k // 4
            deq = dequantize_q2_row_f32
        row_p = groups * 4
        for r0 in range(0, n_rows, _ROW_BATCH_SIZE):
            cnt = min(_ROW_BATCH_SIZE, n_rows - r0)
            d_raw = _read_exact(src_fh, entry.blob_offset + r0 * row_d, cnt * row_d)
            p_raw = _read_exact(src_fh, entry.blob_offset + entry.params_offset + r0 * row_p, cnt * row_p)
            d_mv = memoryview(d_raw)
            p_mv = memoryview(p_raw)
            yield [
                deq(d_mv[i * row_d : (i + 1) * row_d], p_mv[i * row_p : (i + 1) * row_p], k, group_size=entry.group_size)
                for i in range(cnt)
            ]

    mse_acc = 0.0
    n_batches = 0
    if workers > 1 and n_rows >= _ROW_BATCH_SIZE * 2:
        max_inflight = max(2, workers)
        pending: deque[concurrent.futures.Future[tuple[bytes, float]]] = deque()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in _iter_row_batches():
                pending.append(pool.submit(_lut16_batch_worker_task, (batch, bits, lloyd_iters, bias_iters)))
                if len(pending) >= max_inflight:
                    chunk, mse_b = pending.popleft().result()
                    w.write(chunk)
                    mse_acc += mse_b
                    n_batches += 1
            while pending:
                chunk, mse_b = pending.popleft().result()
                w.write(chunk)
                mse_acc += mse_b
                n_batches += 1
    else:
        for batch in _iter_row_batches():
            chunk, mse_b = _lut16_batch_worker_task((batch, bits, lloyd_iters, bias_iters))
            w.write(chunk)
            mse_acc += mse_b
            n_batches += 1

    expected_data = sme2_panel64_data_bytes(entry.dtype, n_rows, k, entry.group_size)
    if w.written != expected_data:
        raise AssertionError(f"LUT16 repacked {w.written} bytes for {entry.name!r}, expected {expected_data}")
    w.zeros(new_blob_bytes - w.written)
    return mse_acc / max(1, n_batches)


def stream_safetensors_entry_lut16_sme2(
    entry: _PlannedEntry,
    readers: _ShardReaders,
    w: _BlobWriter,
    *,
    lloyd_iters: int = 10,
    bias_iters: int = 2,
    workers: int = 1,
) -> float:
    """Stream one quantized safetensors entry into `QuantParamKind.LUT16_CODEBOOK` `sme2_panel64`."""
    if entry.dtype not in (DType.Q2_AFFINE, DType.Q3_AFFINE, DType.Q4_AFFINE):
        raise ValueError(f"LUT16 pack requires q2/q3/q4 dtype, got {entry.dtype.name} for {entry.name!r}")
    assert entry.scales is not None and entry.biases is not None
    n_rows, k = entry.shape
    bits = _DTYPE_BITS_RANK[entry.dtype]
    gs = entry.group_size
    groups = k // gs
    if entry.dtype == DType.Q4_AFFINE:
        row_d = k // 2
        deq = dequantize_q4_row_f32
    elif entry.dtype == DType.Q3_AFFINE:
        row_d = (k * 3) // 8
        deq = dequantize_q3_row_f32
    else:
        row_d = k // 4
        deq = dequantize_q2_row_f32
    sb_elem = 2 if entry.scales.dtype in ("F16", "BF16") else 4
    row_sb = groups * sb_elem
    d_fh = readers.get(entry.data.path)
    s_fh = readers.get(entry.scales.path)
    b_fh = readers.get(entry.biases.path)

    def _iter_batches() -> Iterator[list[list[float]]]:
        for r0 in range(0, n_rows, _ROW_BATCH_SIZE):
            cnt = min(_ROW_BATCH_SIZE, n_rows - r0)
            d_raw = _read_exact(d_fh, entry.data.offset + r0 * row_d, cnt * row_d)
            s_raw = _read_exact(s_fh, entry.scales.offset + r0 * row_sb, cnt * row_sb)
            b_raw = _read_exact(b_fh, entry.biases.offset + r0 * row_sb, cnt * row_sb)
            s_vals = _decode_sf_float_tuple(s_raw, entry.scales.dtype)
            b_vals = _decode_sf_float_tuple(b_raw, entry.biases.dtype)
            d_mv = memoryview(d_raw)
            rows_out: list[list[float]] = []
            for i in range(cnt):
                g0 = i * groups
                p_buf = bytearray(groups * 4)
                for g_i in range(groups):
                    _F16_PAIR_STRUCT.pack_into(
                        p_buf, g_i * 4, _clamp_f16(s_vals[g0 + g_i]), _clamp_f16(b_vals[g0 + g_i])
                    )
                rows_out.append(deq(d_mv[i * row_d : (i + 1) * row_d], p_buf, k, group_size=gs))
            yield rows_out

    mse_acc = 0.0
    n_batches = 0
    if workers > 1 and n_rows >= _ROW_BATCH_SIZE * 2:
        max_inflight = max(2, workers)
        pending: deque[concurrent.futures.Future[tuple[bytes, float]]] = deque()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in _iter_batches():
                pending.append(pool.submit(_lut16_batch_worker_task, (batch, bits, lloyd_iters, bias_iters)))
                if len(pending) >= max_inflight:
                    chunk, mse_b = pending.popleft().result()
                    w.write(chunk)
                    mse_acc += mse_b
                    n_batches += 1
            while pending:
                chunk, mse_b = pending.popleft().result()
                w.write(chunk)
                mse_acc += mse_b
                n_batches += 1
    else:
        for batch in _iter_batches():
            chunk, mse_b = _lut16_batch_worker_task((batch, bits, lloyd_iters, bias_iters))
            w.write(chunk)
            mse_acc += mse_b
            n_batches += 1

    expected_data = sme2_panel64_data_bytes(entry.dtype, n_rows, k, entry.group_size)
    if w.written != expected_data:
        raise AssertionError(f"LUT16 packed {w.written} bytes for {entry.name!r}, expected {expected_data}")
    w.zeros(entry.blob_bytes - w.written)
    return mse_acc / max(1, n_batches)


# ---------------------------------------------------------------------------
# GSQ Sensitivity Scoring & Discrete Convex-Hull Knapsack Allocator
# ---------------------------------------------------------------------------


def _effective_payload_bytes(
    dtype: DType,
    shape: tuple[int, ...],
    group_size: int,
    *,
    src_params_bytes: int | None = None,
) -> tuple[int, int, int]:
    """Return `(data_bytes, params_offset, params_bytes)` for row-major storage."""
    numel = 1
    for d in shape:
        numel *= d
    if dtype in (DType.F16, DType.BF16):
        return numel * 2, 0, 0
    if dtype in (DType.F32, DType.U32):
        return numel * 4, 0, 0
    if dtype == DType.FP8_E4M3_TENSOR:
        if src_params_bytes is not None and len(shape) == 2 and src_params_bytes == shape[0] * 4:
            return numel, _align_up(numel, 64), src_params_bytes
        return numel, _align_up(numel, 64), 4
    if len(shape) != 2:
        raise ValueError(f"quantized dtype {dtype.name} requires 2D shape, got {shape}")
    n, k = shape
    if dtype == DType.FP8_E4M3_BLOCK:
        data_bytes = n * k
        params_bytes = ((n + 127) // 128) * ((k + 127) // 128) * 4
        return data_bytes, _align_up(data_bytes, 64), params_bytes
    if dtype == DType.FP8_E4M3_ROW:
        data_bytes = n * k
        return data_bytes, _align_up(data_bytes, 64), n * 4
    if dtype == DType.MXFP8_G32:
        data_bytes = n * k
        return data_bytes, _align_up(data_bytes, 64), n * (k // 32)
    if dtype == DType.NVFP4_G16:
        data_bytes = n * (k // 2)
        params_bytes = _align_up(n * (k // 16), 4) + 4
        return data_bytes, _align_up(data_bytes, 64), params_bytes
    if dtype >= DType.GGUF_Q4_0:
        from aminfer_tools.gguf import gguf_row_bytes_for_amf_dtype

        return n * gguf_row_bytes_for_amf_dtype(dtype, k), 0, 0
    if k % group_size != 0:
        raise ValueError(f"shape ({n}, {k}) incompatible with group_size={group_size}")
    bits = _DTYPE_BITS_RANK[dtype]
    data_bytes = n * ((k * bits) // 8)
    params_offset = _align_up(data_bytes, 64)
    params_bytes = n * (k // group_size) * 4
    return data_bytes, params_offset, params_bytes


def _algorithmic_bytes(
    dtype: DType,
    shape: tuple[int, ...],
    group_size: int,
    *,
    src_params_bytes: int | None = None,
) -> int:
    d, _, p = _effective_payload_bytes(dtype, shape, group_size, src_params_bytes=src_params_bytes)
    return d + p


def _role_of_tensor(name: str, kind: TensorKind, *, dense_kda_rco_q3: bool = False) -> str:
    lower = name.lower()
    if (
        kind == TensorKind.NORM
        or "norm" in lower
        or ".ln_" in lower
        or lower.endswith(".unified_pre_gamma")
        or "sink_bias" in lower
        or "attn_sinks" in lower
        or "attn_sink" in lower
    ):
        return "norm"
    if (
        kind == TensorKind.ROUTER
        or lower.endswith((
            ".gate",
            ".gate.weight",
            ".gate.bias",
            ".gate.bias_vl",
            ".gate.e_score_correction_bias",
            ".shared_expert_gate",
            ".shared_expert_gate.weight",
        ))
        or "router" in lower
    ):
        return "router"
    if kind == TensorKind.EMBEDDING:
        return "embedding"
    if kind == TensorKind.LM_HEAD:
        return "lm_head"
    if kind == TensorKind.SHARED_EXPERT or "shared_expert" in lower or "shared_exp" in lower:
        return "shared_expert"
    if kind == TensorKind.SPARSE_TABLE:
        return "sparse_table"
    if kind == TensorKind.LOOP_ADAPTER:
        return "loop_adapter"
    if kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT):
        return "moe_expert"
    if (
        "controller" in lower
        or "controllers" in lower
        or "message_gate" in lower
        or "_mgate" in lower
        or ".linear_attn.a_proj" in lower
        or ".linear_attn.b_proj" in lower
        or ".linear_attn.in_proj_a" in lower
        or ".linear_attn.in_proj_b" in lower
        or ".linear_attn.f_a_proj" in lower
        or ".linear_attn.g_a_proj" in lower
        or is_inkling2_controller_tensor(name)
    ):
        return "controller"
    if ".attn.idx." in lower or ".indexer." in lower or "kpool_" in lower:
        return "indexer"
    if "sconv" in lower or "conv1d" in lower or "convolution" in lower or "a_log" in lower or "dt_bias" in lower:
        return "sconv"
    if (
        "hc_" in lower
        or "_hc" in lower
        or "hyper_connection" in lower
        or "attn_res" in lower
        or "middle_cycle" in lower
        or ".phi" in lower
        or ".in_mix_" in lower
        or ".blk_inj." in lower
    ):
        return "ihc"
    if (
        lower.startswith(("mtp.", "mtp_layers.", "dflash.", "dflare.", "dfly.", "dfly_layers.", "candidate_selector."))
        or lower in ("fc.weight", "hidden_norm.weight")
        or ".mtp" in lower
        or ".eh_proj." in lower
        or ".enorm." in lower
        or ".hnorm." in lower
        or ".attn_conv." in lower
        or ".mlp_conv." in lower
        or "dflare" in lower
        or "dflash" in lower
        or "dfly" in lower
        or "markov_head" in lower
        or "confidence_head" in lower
        or "hidden_correction" in lower
        or "fuse_weight" in lower
        or "mask_embed" in lower
    ):
        return "mtp_dflare"
    if (
        "routed_expert_up_proj" in lower
        or "routed_expert_down_proj" in lower
        or ".engram_layer." in lower
        or ".engram." in lower
        or ".ple." in lower
    ):
        return "latent_moe_proj"
    if is_vision_tensor(name):
        return "vision"
    if dense_kda_rco_q3 and ".linear_attn." in lower and any(
        tok in lower for tok in (".q_proj", ".k_proj", ".v_proj", ".f_proj", ".g_proj", ".o_proj")
    ):
        return "kda_dense_proj"
    if ".self_attn." in lower or ".linear_attn." in lower or ".attn." in lower:
        if any(tok in lower for tok in (".v_proj", ".g_proj", ".wv_")):
            return "attn_v"
        if any(tok in lower for tok in (".o_proj", ".out_proj", ".wo_")):
            return "attn_o"
        return "attn_qk"
    if ".mlp." in lower or ".ffn." in lower:
        if ".down_proj" in lower or ".w2." in lower:
            return "ffn_down"
        return "dense_ffn"
    return "dense"


_ROLE_WEIGHT = {
    "router": 10.0,
    "loop_adapter": 8.0,
    "controller": 8.0,
    "indexer": 8.0,
    "sconv": 8.0,
    "ihc": 8.0,
    "mtp_dflare": 7.0,
    "latent_moe_proj": 6.0,
    "vision": 6.0,
    "embedding": 6.0,
    "lm_head": 6.0,
    "shared_expert": 5.0,
    "attn_v": 3.2,
    "attn_o": 3.2,
    "attn_vo": 3.2,
    "attn_qk": 2.4,
    "ffn_down": 1.8,
    "kda_dense_proj": 1.6,
    "dense_ffn": 1.0,
    "moe_expert": 1.0,
    "dense": 1.2,
    "sparse_table": 1.0,
    "norm": 100.0,
}

_PROTECTED_HIGH_PRECISION_ROLES = frozenset(
    {
        "router",
        "controller",
        "indexer",
        "sconv",
        "ihc",
        "mtp_dflare",
        "latent_moe_proj",
        "vision",
        "embedding",
        "lm_head",
        "shared_expert",
        "attn_v",
        "attn_o",
        "attn_vo",
        "attn_qk",
        "norm",
    }
)

_BACKBONE_PROTECTED_ROLES = _PROTECTED_HIGH_PRECISION_ROLES | frozenset(
    {
        "ssm_dt_a",
        "embed_head",
        "attn_qkv_o",
        "ssm_proj",
        "kda_dense_proj",
    }
)

# GSQ-RCO v2: architectural control, conv, iHC/AttnRes, draft, and LatentMoE/Engram bridge
# projections must not fall into Q2 or Q3 when quantizing higher-precision sources.
_STRICT_Q4_FLOOR_ROLES = frozenset(
    {
        "controller",
        "indexer",
        "sconv",
        "ihc",
        "mtp_dflare",
        "latent_moe_proj",
    }
)

# M9.11 (`W32`) `G18`-safe 4-bit floor for `Qwen4-35B-A3B` (`qwen4_moe`):
# the `G18` fused barriers in `src/model/graph/exec_core.zig` require
# `dequant.usesQuantFormats(q|k|v) == false` and
# `dequant.usesQuantFormats(shared_expert gate|up|down) == false`, so those
# fusable groups are promoted straight to `bf16` instead of a mixed q4/q5/q6 ladder.
# `q_gate_proj` (the sigmoid output gate half split out of the doubled QSA
# `q_proj`) rides the same bf16 class: its activations modulate attention output
# multiplicatively, so quantizing it degrades disproportionately.
_G18_FUSABLE_BF16_MARKERS: tuple[str, ...] = (
    ".self_attn.q_gate_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".shared_expert.gate_proj",
    ".shared_expert.up_proj",
    ".shared_expert.down_proj",
)

# Standalone (unfused) projections that may freely take q5/q6/q8_affine or bf16:
# `self_attn.o_proj`, GDN `out_proj` (-> compact `.linear_attn.o_proj.`),
# GDN `in_proj_z` (-> compact `.linear_attn.g_proj.`), and `lm_head`.
_UNFUSED_HIGH_PRECISION_MARKERS: tuple[str, ...] = (
    ".self_attn.o_proj",
    ".linear_attn.o_proj",
    ".linear_attn.g_proj",
    "lm_head",
)


def _is_g18_fusable_group(name: str) -> bool:
    """Return True when `name` belongs to a `G18`-fusable QKV / shared-expert group."""
    lower = name.lower()
    return any(marker in lower for marker in _G18_FUSABLE_BF16_MARKERS)


def _is_unfused_high_precision(name: str) -> bool:
    """Return True for standalone projections excluded from every `G18` fusion gate."""
    lower = name.lower()
    return any(marker in lower for marker in _UNFUSED_HIGH_PRECISION_MARKERS)


_INKLING2_IMATRIX_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_INKLING2_LOOP_MARKER_RE = re.compile(r"(?:^|\.)(?:loop_|controllers\.|.*_message_gate\.)")
_IMATRIX_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|blk)\.(\d+)\.")


def _resolve_unrolled_loop_layer(
    blk_idx: int,
    loop_schedule: tuple[int, int, int] | None,
) -> int:
    """Fold an unrolled recurrent step index `blk_idx` onto its physical layer index."""
    if loop_schedule is None:
        return blk_idx
    core_start, core_end, num_passes = loop_schedule
    core_len = core_end - core_start
    if core_len <= 0 or num_passes <= 1 or blk_idx < core_start:
        return blk_idx
    loop_end_step = core_start + core_len * num_passes
    if blk_idx < loop_end_step:
        return core_start + ((blk_idx - core_start) % core_len)
    return core_end + (blk_idx - loop_end_step)


def _detect_unrolled_loop_schedule(
    raw_names: Iterable[str],
    loop_schedule: tuple[int, int, int] | None = None,
) -> tuple[int, int, int] | None:
    """Return `(core_start, core_end, num_passes)` only when unrolled steps exist."""
    blk_indices: list[int] = []
    has_loop_markers = False
    for nm in raw_names:
        m = _INKLING2_IMATRIX_BLK_RE.match(nm)
        if m is not None:
            blk_indices.append(int(m.group(1)))
            if _INKLING2_LOOP_MARKER_RE.search(m.group(2)):
                has_loop_markers = True
    if not blk_indices:
        return None
    max_blk = max(blk_indices)
    if loop_schedule is not None:
        core_start, core_end, num_passes = loop_schedule
        if core_end > core_start and num_passes > 1:
            # Already-folded 24-layer GGUF (`blk.0..23`) has max_blk < core_start + core_len * num_passes.
            physical_blocks = core_end + (core_end - core_start) * 0
            loop_end_step = core_start + (core_end - core_start) * num_passes
            if max_blk + 1 >= loop_end_step and max_blk >= physical_blocks:
                return loop_schedule
        return None
    if max_blk == 47 and has_loop_markers:
        return (6, 18, 3)
    return None


def _pool_folded_imatrix_vectors(
    buckets: dict[str, tuple[list[float], list[float] | None]],
) -> dict[str, list[float]]:
    """Divide accumulated `sum_sq` vectors by pooled sample `counts`."""
    out: dict[str, list[float]] = {}
    for norm, (vals, cnts) in buckets.items():
        if cnts is None or len(cnts) == 0:
            out[norm] = vals
        elif len(cnts) == 1:
            denom = cnts[0] if (math.isfinite(cnts[0]) and cnts[0] > 0.0) else 1.0
            out[norm] = [v / denom for v in vals]
        elif len(cnts) == len(vals):
            out[norm] = [v / (c if (math.isfinite(c) and c > 0.0) else 1.0) for v, c in zip(vals, cnts)]
        elif len(vals) % len(cnts) == 0:
            stride = len(vals) // len(cnts)
            denoms = [c if (math.isfinite(c) and c > 0.0) else 1.0 for c in cnts]
            out[norm] = [v / denoms[i // stride] for i, v in enumerate(vals)]
        else:
            out[norm] = vals
    return out


def _exact_read(fh, n: int, *, context: str = "imatrix") -> bytes:
    if n < 0:
        raise ValueError(f"negative read length {n} in {context}")
    if n == 0:
        return b""
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"truncated {context}: expected {n} bytes, got {len(buf)}")
    return buf


def parse_gguf_imatrix(
    path: pathlib.Path,
    *,
    loop_schedule: tuple[int, int, int] | None = None,
) -> dict[str, list[float]]:
    """Parse importance matrix weights from llama.cpp `.gguf`, legacy `.dat`, or JSON imatrix.

    Automatically folds unrolled recurrent `48 -> 24` `inkling2_loop` entries (e.g.
    `blk.6..17`, `blk.18..29`, `blk.30..41` -> physical layers `6..17`) using
    sample-count-weighted pooling `(sum_sq_0 + sum_sq_1 + sum_sq_2) / (cnt_0 + cnt_1 + cnt_2)`
    while keeping natively folded `blk.0..23` GGUFs (`imatrix_unsloth.gguf_file`) intact.

    Returns `{normalized_tensor_name: [channel_importance, ...]}` where each channel entry
    tracks mean squared calibration activation `E[x^2]`.
    """
    p = pathlib.Path(path)
    with p.open("rb") as probe_fh:
        magic = probe_fh.read(4)
    if len(magic) < 4:
        raise ValueError(f"imatrix file is too small: {p}")

    if magic == b"GGUF":
        from aminfer_tools.gguf import normalize_gguf_tensor_name, read_gguf_header

        g = read_gguf_header(p)
        by_name = {t.name: t for t in g.tensors}
        base_names = [
            t.name.removesuffix(".in_sum2")
            for t in g.tensors
            if t.ggml_type == 0 and not t.name.endswith(".counts")
        ]
        eff_sched = _detect_unrolled_loop_schedule(base_names, loop_schedule=loop_schedule)
        accum: dict[str, tuple[list[float], list[float] | None]] = {}
        with p.open("rb") as fh:
            for t in g.tensors:
                if t.ggml_type != 0 or t.name.endswith(".counts"):  # F32 only
                    continue
                base_raw = t.name.removesuffix(".in_sum2")
                fh.seek(g.data_offset + t.offset)
                raw_vals = _exact_read(fh, t.numel * 4, context=f"GGUF imatrix {p} tensor {t.name!r}")
                vals = list(struct.unpack(f"<{t.numel}f", raw_vals))
                cnts: list[float] | None = None
                cnt_t = by_name.get(f"{base_raw}.counts")
                if cnt_t is None and base_raw.endswith(".weight"):
                    cnt_t = by_name.get(f"{base_raw[:-7]}.counts")
                if cnt_t is not None and cnt_t.ggml_type == 0 and cnt_t.numel > 0 and t.numel % cnt_t.numel == 0:
                    fh.seek(g.data_offset + cnt_t.offset)
                    raw_cnts = _exact_read(
                        fh, cnt_t.numel * 4, context=f"GGUF imatrix {p} tensor {cnt_t.name!r}"
                    )
                    cnts = [
                        float(c) if math.isfinite(c) and c > 0.0 else 0.0
                        for c in struct.unpack(f"<{cnt_t.numel}f", raw_cnts)
                    ]
                mb = _INKLING2_IMATRIX_BLK_RE.match(base_raw)
                if mb is not None and eff_sched is not None:
                    phys_l = _resolve_unrolled_loop_layer(int(mb.group(1)), eff_sched)
                    folded_raw = f"blk.{phys_l}.{mb.group(2)}"
                else:
                    folded_raw = base_raw
                norm = normalize_gguf_tensor_name(folded_raw)
                prev = accum.get(norm)
                if prev is None:
                    accum[norm] = (vals, list(cnts) if cnts is not None else None)
                else:
                    p_vals, p_cnts = prev
                    if len(p_vals) == len(vals):
                        for i, v in enumerate(vals):
                            p_vals[i] += v
                    if p_cnts is not None and cnts is not None and len(p_cnts) == len(cnts):
                        for i, c in enumerate(cnts):
                            p_cnts[i] += c
                    elif p_cnts is None and cnts is not None:
                        accum[norm] = (p_vals, list(cnts))
        return _pool_folded_imatrix_vectors(accum)

    raw = p.read_bytes()
    # Binary `.dat` headers start with int32 `n_entries` (<= 1_000_000 < 2^24),
    # so byte 3 is always 0x00 and e.g. n_entries=91 (0x5B='[') / 123 (0x7B='{')
    # collide with JSON openers on byte 0 alone; valid UTF-8 JSON never
    # contains NUL bytes. Require a NUL-free 16-byte prefix for JSON.
    if raw[:1] in (b"{", b"[") and b"\x00" not in raw[:16]:
        loaded = json.loads(raw.decode("utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"JSON imatrix in {p} must be an object mapping tensor names")
        out_json: dict[str, list[float]] = {}
        for k, v in loaded.items():
            vals = [float(v)] if isinstance(v, (int, float)) else [float(x) for x in v]
            out_json[str(k)] = vals
        return out_json

    # Legacy llama.cpp binary `.dat` format:
    # `int32 n_entries`, then per entry: `int32 name_len, bytes name, int32 ncall, int32 nval, float32[nval]`.
    off = 0
    (n_entries,) = struct.unpack_from("<i", raw, off)
    off += 4
    if n_entries < 0 or n_entries > 1_000_000:
        raise ValueError(f"implausible imatrix entry count {n_entries} in {p}")
    from aminfer_tools.gguf import normalize_gguf_tensor_name

    parsed_entries: list[tuple[str, int, tuple[float, ...]]] = []
    for _ in range(n_entries):
        if off + 4 > len(raw):
            raise ValueError(f"truncated imatrix .dat header in {p}")
        (name_len,) = struct.unpack_from("<i", raw, off)
        off += 4
        if name_len <= 0 or off + name_len + 8 > len(raw):
            raise ValueError(f"corrupt imatrix entry name_len={name_len} in {p}")
        raw_name = raw[off : off + name_len].decode("utf-8")
        off += name_len
        ncall, nval = struct.unpack_from("<2i", raw, off)
        off += 8
        if nval < 0 or off + nval * 4 > len(raw):
            raise ValueError(f"corrupt imatrix entry nval={nval} for {raw_name!r} in {p}")
        vals_raw = struct.unpack_from(f"<{nval}f", raw, off)
        off += nval * 4
        parsed_entries.append((raw_name, ncall, vals_raw))

    eff_sched_dat = _detect_unrolled_loop_schedule((e[0] for e in parsed_entries), loop_schedule=loop_schedule)
    accum_dat: dict[str, tuple[list[float], list[float] | None]] = {}
    for raw_name, ncall, vals_raw in parsed_entries:
        mb = _INKLING2_IMATRIX_BLK_RE.match(raw_name)
        if mb is not None and eff_sched_dat is not None:
            phys_l = _resolve_unrolled_loop_layer(int(mb.group(1)), eff_sched_dat)
            folded_raw = f"blk.{phys_l}.{mb.group(2)}"
        else:
            folded_raw = raw_name
        norm = normalize_gguf_tensor_name(folded_raw)
        denom = float(ncall) if ncall > 0 else 1.0
        vals_f = [float(v) for v in vals_raw]
        prev = accum_dat.get(norm)
        if prev is None:
            accum_dat[norm] = (vals_f, [denom])
        else:
            p_vals, p_cnts = prev
            if len(p_vals) == len(vals_f):
                for i, v in enumerate(vals_f):
                    p_vals[i] += v
            if p_cnts is not None:
                p_cnts[0] += denom
    return _pool_folded_imatrix_vectors(accum_dat)


_DAT_EXPERT_DOWN_RE = re.compile(
    r"(?:layers\.(\d+)\.mlp\.experts\.(\d+)\.down_proj(?:\.weight)?"
    r"|blk\.(\d+)\.ffn_down_exps\.(\d+)(?:\.weight)?)$"
)


def _dat_imatrix_expert_ncall_counts(path: pathlib.Path) -> dict[tuple[int, int], float]:
    """Extract per-expert `ncall` counts from a legacy binary `.dat` imatrix.

    Matches per-expert `down_proj` entries
    (`layers.<L>.mlp.experts.<E>.down_proj.weight`, plus the stacked-GGUF
    spelling `blk.<L>.ffn_down_exps.<E>.weight`) and returns
    `{(layer, expert): float(ncall)}` with duplicate entries summed. Returns
    `{}` for GGUF/JSON inputs and for `.dat` files without per-expert entries.
    Entry payloads are skipped with `seek`, so only headers are read.
    """
    p = pathlib.Path(path)
    with p.open("rb") as probe_fh:
        head = probe_fh.read(16)
    if len(head) < 4 or head[:4] == b"GGUF":
        return {}
    if head[:1] in (b"{", b"[") and b"\x00" not in head[:16]:
        return {}
    counts: dict[tuple[int, int], float] = {}
    with p.open("rb") as fh:
        (n_entries,) = struct.unpack("<i", _exact_read(fh, 4, context=f"imatrix .dat {p} header"))
        if n_entries < 0 or n_entries > 1_000_000:
            raise ValueError(f"implausible imatrix entry count {n_entries} in {p}")
        for _ in range(n_entries):
            (name_len,) = struct.unpack(
                "<i", _exact_read(fh, 4, context=f"imatrix .dat {p} entry header")
            )
            if name_len <= 0 or name_len > 16 * 1024 * 1024:
                raise ValueError(f"corrupt imatrix entry name_len={name_len} in {p}")
            raw_name = _exact_read(fh, name_len, context=f"imatrix .dat {p} entry name").decode(
                "utf-8", errors="replace"
            )
            ncall, nval = struct.unpack(
                "<2i", _exact_read(fh, 8, context=f"imatrix .dat {p} entry sizes")
            )
            if nval < 0:
                raise ValueError(f"corrupt imatrix entry nval={nval} for {raw_name!r} in {p}")
            if nval:
                fh.seek(nval * 4, os.SEEK_CUR)
            m = _DAT_EXPERT_DOWN_RE.search(raw_name)
            if m is not None and ncall > 0:
                if m.group(1) is not None:
                    key = (int(m.group(1)), int(m.group(2)))
                else:
                    key = (int(m.group(3)), int(m.group(4)))
                counts[key] = counts.get(key, 0.0) + float(ncall)
    return counts


def _imatrix_layer_and_role(key: str) -> tuple[int, str]:
    """Classify an imatrix key into `(layer_idx, role_group)` for depth-invariant normalization."""
    m = _IMATRIX_LAYER_RE.search(key)
    layer = int(m.group(1)) if m is not None else NO_LAYER
    lower = key.lower()
    if any(tok in lower for tok in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps", ".experts.", "switch_mlp")):
        return layer, "moe_expert"
    if "controller" in lower or "loop_" in lower or "message_gate" in lower:
        return layer, "controller"
    if "sconv" in lower or "conv_proj" in lower or "conv1d" in lower:
        return layer, "sconv"
    if "ffn_gate_inp" in lower or lower.endswith((".mlp.gate", ".mlp.gate.weight", ".ffn.gate", ".ffn.gate.weight")):
        return layer, "router"
    if any(tok in lower for tok in (".attn.", ".self_attn.", "attn_", "wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn")):
        return layer, "attn"
    if any(tok in lower for tok in ("ffn_", ".mlp.", "gate_proj", "up_proj", "down_proj", ".w13", ".w2")):
        return layer, "ffn"
    return layer, "dense"


def _imatrix_tensor_multipliers(
    imatrix: dict[str, list[float]],
    *,
    normalize_by: str = "layer_role",
) -> dict[str, float]:
    """Convert raw `imatrix` activation vectors into median-normalized `[0.5, 4.0]` GSQ priors.

    `normalize_by='layer_role'` (default) normalizes within each `(layer_idx, role_group)` bucket
    so Pre-LN depth activation growth across layers (`~760x` in `Inkling-2-Mini` / `Qwen3-30B-A3B`)
    does not clip shallow layers (`L0..L3`) to `0.5` and over-allocate `q2_affine` to `L0`.
    Pass `normalize_by='global'` for legacy cross-layer median normalization.
    """
    if normalize_by not in ("layer_role", "global"):
        raise ValueError(f"normalize_by must be 'layer_role' or 'global', got {normalize_by!r}")
    means: dict[str, float] = {}
    for k, vec in imatrix.items():
        if vec:
            inv_len = 1.0 / len(vec)
            m = math.fsum(float(v) * inv_len for v in vec if math.isfinite(v) and float(v) > 0.0)
            if math.isfinite(m) and m > 0.0:
                means[k] = m
    if not means:
        return {}

    def _median_of(vals: list[float]) -> float:
        s = sorted(vals)
        mid = len(s) // 2
        return s[mid] if (len(s) & 1) else 0.5 * (s[mid - 1] + s[mid])

    if normalize_by == "global":
        med = _median_of(list(means.values()))
        if not math.isfinite(med) or med <= 0.0:
            return {}
        return {k: max(0.5, min(4.0, v / med)) for k, v in means.items()}

    buckets: dict[tuple[int, str], list[str]] = {}
    for k in means:
        buckets.setdefault(_imatrix_layer_and_role(k), []).append(k)

    out: dict[str, float] = {}
    for keys in buckets.values():
        med = _median_of([means[k] for k in keys])
        if not math.isfinite(med) or med <= 0.0:
            continue
        for k in keys:
            out[k] = max(0.5, min(4.0, means[k] / med))
    return out


_MOE_PROJ_TO_GGUF_EXPS = {
    "gate_proj": ("ffn_gate_exps", "ffn_gate_up_exps"),
    "up_proj": ("ffn_up_exps", "ffn_gate_up_exps"),
    "down_proj": ("ffn_down_exps",),
    "w2": ("ffn_down_exps",),
    "gate_up_proj": ("ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps"),
    "w13": ("ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps"),
}

_INKLING2_CTRL_SLOT_ALIASES: dict[tuple[str, str], tuple[str, ...]] = {
    ("attn", "down_weight"): ("loop_attn_down", "loop_q_ctrl_down"),
    ("attn", "forget_weight"): ("loop_attn_forget", "loop_q_ctrl_forget"),
    ("attn", "gain_weight"): ("loop_attn_gain", "loop_q_ctrl_gain"),
    ("k", "down_weight"): ("loop_k_down", "loop_k_ctrl_down"),
    ("k", "forget_weight"): ("loop_k_forget", "loop_k_ctrl_forget"),
    ("k", "gain_weight"): ("loop_k_gain", "loop_k_ctrl_gain"),
    ("v", "down_weight"): ("loop_v_down", "loop_v_ctrl_down"),
    ("v", "forget_weight"): ("loop_v_forget", "loop_v_ctrl_forget"),
    ("v", "gain_weight"): ("loop_v_gain", "loop_v_ctrl_gain"),
    ("mlp", "down_weight"): ("loop_mlp_down", "loop_ffn_ctrl_down"),
    ("mlp", "forget_weight"): ("loop_mlp_forget", "loop_ffn_ctrl_forget"),
    ("mlp", "gain_weight"): ("loop_mlp_gain", "loop_ffn_ctrl_gain"),
}

_INKLING2_BACKBONE_IMATRIX_ALIASES: dict[str, tuple[str, ...]] = {
    "attn.wq_du": ("self_attn.q_proj", "attn.q_proj", "attn_q"),
    "attn.wk_dv": ("self_attn.k_proj", "attn.k_proj", "attn_k"),
    "attn.wv_dv": ("self_attn.v_proj", "attn.v_proj", "attn_v"),
    "attn.wo_ud": ("self_attn.o_proj", "attn.o_proj", "attn_output"),
    "attn.wr_du": ("attn.wr_du", "attn_rel", "self_attn.attn_rel", "attn.attn_rel"),
    "attn.gate_attn": ("self_attn.gate_proj", "attn.gate_proj", "attn_gate"),
    "attn.attn_sink_proj": ("self_attn.attn_sink_proj", "attn_sink_proj"),
    "attn.k_sconv.weight_proj": ("attn.k_sconv.weight_proj", "attn_k_conv_proj"),
    "attn.v_sconv.weight_proj": ("attn.v_sconv.weight_proj", "attn_v_conv_proj"),
    "mlp.gate": ("mlp.gate", "ffn_gate_inp"),
    # Qwen3.8-Flash-Next (`qwen4_exp`) compacted .amf <-> Unsloth GGUF imatrix aliases
    "self_attn.q_gate_proj": ("self_attn.q_proj", "attn_q"),
    "attn.idx.qk_proj": ("indexer.q_proj", "indexer.k_proj", "self_attn.indexer.index_qk_proj"),
    "linear_attn.q_proj": ("self_attn.qkv_proj", "attn_qkv"),
    "linear_attn.k_proj": ("self_attn.qkv_proj", "attn_qkv"),
    "linear_attn.v_proj": ("self_attn.qkv_proj", "attn_qkv"),
    "linear_attn.in_proj_qkv": ("self_attn.qkv_proj", "attn_qkv"),
    "linear_attn.g_proj": ("self_attn.gate_proj", "attn_gate"),
    "linear_attn.in_proj_z": ("self_attn.gate_proj", "attn_gate"),
    "linear_attn.o_proj": ("ssm_out", "linear_attn.out_proj"),
    "linear_attn.a_proj": ("ssm_alpha", "linear_attn.in_proj_a"),
    "linear_attn.b_proj": ("ssm_beta", "linear_attn.in_proj_b"),
    "attn_hc.in_mix_dn": ("hc_attn_down", "attn_hyper_connection.input_mix_weight_down"),
    "attn_hc.in_mix_up": ("hc_attn_up", "attn_hyper_connection.input_mix_weight_up"),
    "attn_hc.blk_inj": ("hc_attn_inject", "attn_hyper_connection.block_inject_weight"),
    "mlp_hc.in_mix_dn": ("hc_ffn_down", "mlp_hyper_connection.input_mix_weight_down"),
    "mlp_hc.in_mix_up": ("hc_ffn_up", "mlp_hyper_connection.input_mix_weight_up"),
    "mlp_hc.blk_inj": ("hc_ffn_inject", "mlp_hyper_connection.block_inject_weight"),
    "ple.key_proj": ("ple_key", "ple.key_proj"),
    "ple.value_proj": ("ple_value", "ple.value_proj"),
}


def _imatrix_direct_candidates(tensor_name: str) -> tuple[str, ...]:
    base = tensor_name.removesuffix(".weight")
    cands = [tensor_name, base, f"{base}.weight"]
    if not base.startswith("model."):
        cands.extend((f"model.{base}", f"model.{base}.weight"))
    else:
        stripped = base[len("model.") :]
        cands.extend((stripped, f"{stripped}.weight"))

    # Inkling 2 backbone & controller GGUF imatrix aliases (`wq_du <-> q_proj`, `controllers.* <-> loop_*`)
    ml = _IMATRIX_LAYER_RE.search(base)
    if ml is not None:
        layer_str = ml.group(1)
        rest = base[ml.end() :]
        for sub_alias in _INKLING2_BACKBONE_IMATRIX_ALIASES.get(rest, ()):
            for prefix in (f"layers.{layer_str}", f"model.layers.{layer_str}", f"blk.{layer_str}"):
                cands.extend((f"{prefix}.{sub_alias}.weight", f"{prefix}.{sub_alias}"))
        ctrl_m = re.match(r"^controllers\.(attn|k|v|mlp)\.(down_weight|forget_weight|gain_weight)$", rest)
        if ctrl_m is not None:
            for g_stem in _INKLING2_CTRL_SLOT_ALIASES.get((ctrl_m.group(1), ctrl_m.group(2)), ()):
                for prefix in (f"layers.{layer_str}", f"model.layers.{layer_str}", f"blk.{layer_str}"):
                    cands.extend((f"{prefix}.{g_stem}.weight", f"{prefix}.{g_stem}"))
    return tuple(dict.fromkeys(cands))


def _imatrix_stacked_moe_candidates(tensor_name: str, layer: int) -> tuple[str, ...]:
    base = tensor_name.removesuffix(".weight")
    proj = base.rsplit(".", 1)[-1]
    gguf_exps = _MOE_PROJ_TO_GGUF_EXPS.get(proj, ())
    if not gguf_exps:
        return ()
    cands: list[str] = []
    for g_name in gguf_exps:
        cands.extend(
            (
                f"layers.{layer}.{g_name}.weight",
                f"layers.{layer}.{g_name}",
                f"blk.{layer}.{g_name}.weight",
                f"blk.{layer}.{g_name}",
            )
        )
    proj_names = (proj, "gate_up_proj", "w13") if proj in ("gate_proj", "up_proj", "w13", "gate_up_proj") else (proj, "down_proj")
    for p_name in dict.fromkeys(proj_names):
        cands.extend(
            (
                f"layers.{layer}.mlp.switch_mlp.{p_name}.weight",
                f"layers.{layer}.mlp.switch_mlp.{p_name}",
                f"model.layers.{layer}.mlp.switch_mlp.{p_name}.weight",
                f"model.layers.{layer}.mlp.switch_mlp.{p_name}",
                f"layers.{layer}.mlp.experts.{p_name}.weight",
                f"layers.{layer}.mlp.experts.{p_name}",
                f"model.layers.{layer}.mlp.experts.{p_name}.weight",
                f"model.layers.{layer}.mlp.experts.{p_name}",
            )
        )
    return tuple(dict.fromkeys(cands))


def _imatrix_col_weights(
    imatrix: dict[str, list[float]],
    tensor_name: str,
    cols: int,
    *,
    layer: int = NO_LAYER,
    expert: int = NO_EXPERT,
) -> list[float] | None:
    """Return per-column `w_i = max(E[x_i^2], 1e-12)` vector matching `cols`, else `None`.

    Supports exact 2D / per-expert vectors (`len == cols`) as well as stacked 3D MoE
    imatrix entries (`blk.<L>.ffn_*_exps.weight`, `layers.<L>.mlp.switch_mlp.*`,
    `layers.<L>.mlp.experts.*`, plus `Inkling 2` `w13` <-> `ffn_gate_up_exps`/`ffn_gate_exps`/`ffn_up_exps`
    and `w2`/`down_proj` <-> `ffn_down_exps`) stored either as shared `[cols]` broadcasts
    or contiguous per-expert `[num_experts * cols]` slices (`vec[expert * cols : (expert + 1) * cols]`).
    """
    if not imatrix or cols <= 0:
        return None
    for key in _imatrix_direct_candidates(tensor_name):
        vec = imatrix.get(key)
        if vec is not None:
            if len(vec) != cols:
                return None
            return [max(1e-12, float(v)) if math.isfinite(v) else 1e-12 for v in vec]

    if layer != NO_LAYER and expert != NO_EXPERT and expert >= 0:
        base = tensor_name.removesuffix(".weight")
        proj = base.rsplit(".", 1)[-1]
        # If fused `w13` / `gate_up_proj` has no fused imatrix entry but separate `ffn_gate_exps`
        # and `ffn_up_exps` exist (they share the exact same input hidden activation `x`), pool them.
        if proj in ("w13", "gate_up_proj"):
            fused_hits = [
                k
                for k in (
                    f"layers.{layer}.ffn_gate_up_exps.weight",
                    f"layers.{layer}.ffn_gate_up_exps",
                    f"blk.{layer}.ffn_gate_up_exps.weight",
                    f"blk.{layer}.ffn_gate_up_exps",
                )
                if k in imatrix
            ]
            if not fused_hits:
                g_vec = _imatrix_col_weights(
                    imatrix,
                    f"layers.{layer}.mlp.experts.{expert}.gate_proj.weight",
                    cols,
                    layer=layer,
                    expert=expert,
                )
                u_vec = _imatrix_col_weights(
                    imatrix,
                    f"layers.{layer}.mlp.experts.{expert}.up_proj.weight",
                    cols,
                    layer=layer,
                    expert=expert,
                )
                if g_vec is not None and u_vec is not None:
                    return [0.5 * (a + b) for a, b in zip(g_vec, u_vec)]
                if g_vec is not None:
                    return g_vec
                if u_vec is not None:
                    return u_vec
        for key in _imatrix_stacked_moe_candidates(tensor_name, layer):
            vec = imatrix.get(key)
            if vec is None:
                continue
            if len(vec) == cols:
                return [max(1e-12, float(v)) if math.isfinite(v) else 1e-12 for v in vec]
            if len(vec) % cols == 0 and (expert + 1) * cols <= len(vec):
                sl = vec[expert * cols : (expert + 1) * cols]
                return [max(1e-12, float(v)) if math.isfinite(v) else 1e-12 for v in sl]
            return None
    return None


@dataclass(frozen=True)
class QuantUnitCandidate:
    dtype: DType
    alg_bytes: int
    weighted_distortion: float
    raw_mse: float
    group_size: int = 64


@dataclass(frozen=True)
class QuantUnitInput:
    unit_id: str
    tensor_names: tuple[str, ...]
    role: str
    layer: int
    expert: int
    numel: int
    sensitivity: float
    candidates: tuple[QuantUnitCandidate, ...]  # ordered by increasing alg_bytes
    is_specialist: bool = False


@dataclass(frozen=True)
class QuantUnitPlan:
    unit_id: str
    tensor_names: tuple[str, ...]
    role: str
    layer: int
    expert: int
    numel: int
    sensitivity: float
    chosen_dtype: DType
    alg_bytes: int
    weighted_distortion: float
    raw_mse: float
    group_size: int = 64


@dataclass(frozen=True)
class GsqAllocationReport:
    target_bits: float
    effective_bits: float
    total_weights: int
    total_alg_bytes: int
    pinned_weights: int
    pinned_alg_bytes: int
    units: tuple[QuantUnitPlan, ...]
    dtype_counts: dict[str, int]
    dtype_weight_share: dict[str, float]
    max_moe_scheme_buckets: int = 0


def _best_hull_step(
    cands: Sequence[QuantUnitCandidate],
    cur_idx: int,
    *,
    forbid_q2: bool = False,
) -> tuple[float, int] | None:
    """Find the upgrade `j > cur_idx` maximizing marginal distortion reduction per byte."""
    cur = cands[cur_idx]
    best_gain = 0.0
    best_j = -1
    for j in range(cur_idx + 1, len(cands)):
        nxt = cands[j]
        if forbid_q2 and nxt.dtype == DType.Q2_AFFINE:
            continue
        db = nxt.alg_bytes - cur.alg_bytes
        if db <= 0:
            continue
        dd = cur.weighted_distortion - nxt.weighted_distortion
        gain = dd / db if dd > 0.0 else 0.0
        if gain > best_gain:
            best_gain = gain
            best_j = j
    if best_j < 0:
        return None
    return best_gain, best_j


def solve_gsq_allocation(
    units: Sequence[QuantUnitInput],
    *,
    target_bits: float,
    pinned_weights: int = 0,
    pinned_alg_bytes: int = 0,
    enforce_backbone_floor: bool = True,
    max_q2_share: float | None = None,
    coding_priority: bool = False,
) -> GsqAllocationReport:
    """Discrete convex-hull marginal-distortion-per-byte knapsack solver (ADR-0017).

    Starts every quantizable unit at its lowest legal candidate (forbidding
    `q2_affine` on `_BACKBONE_PROTECTED_ROLES` when `enforce_backbone_floor=True`),
    enforces `q2_numel / quantizable_numel <= max_q2_share` when specified,
    applies sensitivity-guided protection floors when the budget permits, and
    then greedily upgrades units with the highest distortion reduction per extra
    byte until `target_bits` is reached.
    """
    if not math.isfinite(target_bits) or target_bits <= 0.0:
        raise ValueError(f"target_bits must be positive, got {target_bits}")
    if max_q2_share is not None and (not math.isfinite(max_q2_share) or max_q2_share < 0.0 or max_q2_share > 1.0):
        raise ValueError(f"max_q2_share must be in [0.0, 1.0], got {max_q2_share}")
    if coding_priority:
        if max_q2_share is not None and max_q2_share > 0.0:
            raise ValueError(f"coding_priority=True requires max_q2_share == 0.0, got {max_q2_share}")
        max_q2_share = 0.0

    total_weights = pinned_weights + sum(u.numel for u in units)
    if total_weights <= 0:
        raise ValueError("model has zero weights")
    budget_bytes = int(math.floor(target_bits * total_weights / 8.0 + 1e-9))

    chosen_idx = [0] * len(units)
    for idx, u in enumerate(units):
        if not u.candidates:
            raise ValueError(f"unit {u.unit_id!r} has no candidate dtypes")
        if (enforce_backbone_floor and u.role in _BACKBONE_PROTECTED_ROLES) or coding_priority:
            legal_j = next((j for j, c in enumerate(u.candidates) if c.dtype != DType.Q2_AFFINE), -1)
            if legal_j < 0:
                if enforce_backbone_floor and u.role in _BACKBONE_PROTECTED_ROLES:
                    raise ValueError(
                        f"backbone protection floor forbids q2_affine on protected unit {u.unit_id!r} (role={u.role})"
                    )
                raise ValueError(
                    f"coding_priority forbids q2_affine on unit {u.unit_id!r} (role={u.role})"
                )
            chosen_idx[idx] = legal_j

    cur_bytes = pinned_alg_bytes + sum(u.candidates[chosen_idx[i]].alg_bytes for i, u in enumerate(units))
    if cur_bytes > budget_bytes:
        min_bpw = (8.0 * cur_bytes) / total_weights
        raise ValueError(
            f"cannot satisfy target_bits={target_bits:.3f} under backbone floor "
            f"(minimum achievable {min_bpw:.3f} bpw)"
        )

    quantizable_numel = sum(u.numel for u in units)
    q2_numel = sum(
        u.numel for i, u in enumerate(units) if u.candidates[chosen_idx[i]].dtype == DType.Q2_AFFINE
    )
    max_q2_numel = (
        int(math.floor(max_q2_share * quantizable_numel + 1e-9))
        if (max_q2_share is not None and quantizable_numel > 0)
        else quantizable_numel
    )

    def _set_choice(idx: int, new_j: int) -> None:
        nonlocal cur_bytes, q2_numel
        u = units[idx]
        old_c = u.candidates[chosen_idx[idx]]
        new_c = u.candidates[new_j]
        cur_bytes += new_c.alg_bytes - old_c.alg_bytes
        if old_c.dtype == DType.Q2_AFFINE and new_c.dtype != DType.Q2_AFFINE:
            q2_numel -= u.numel
        elif old_c.dtype != DType.Q2_AFFINE and new_c.dtype == DType.Q2_AFFINE:
            q2_numel += u.numel
        chosen_idx[idx] = new_j

    # Enforce `max_q2_share` cap BEFORE optional protection upgrades so they cannot starve mandatory Q2 lifts.
    if max_q2_share is not None and quantizable_numel > 0:
        while q2_numel > max_q2_numel:
            best_pick: tuple[int, float, float, str, int, int] | None = None
            for idx, u in enumerate(units):
                cur_j = chosen_idx[idx]
                cur_c = u.candidates[cur_j]
                if cur_c.dtype != DType.Q2_AFFINE:
                    continue
                next_j = next(
                    (j for j in range(cur_j + 1, len(u.candidates)) if u.candidates[j].dtype != DType.Q2_AFFINE),
                    -1,
                )
                if next_j < 0:
                    continue
                nxt_c = u.candidates[next_j]
                extra = nxt_c.alg_bytes - cur_c.alg_bytes
                dd = cur_c.weighted_distortion - nxt_c.weighted_distortion
                gain = (dd / extra) if (dd > 0.0 and extra > 0) else 0.0
                fits = 0 if (cur_bytes + extra <= budget_bytes) else 1
                key = (fits, -gain, -u.sensitivity, u.unit_id, idx, next_j)
                if best_pick is None or key < best_pick:
                    best_pick = key
            if best_pick is None:
                raise ValueError(
                    f"cannot satisfy max_q2_share={max_q2_share:.3f}: no non-q2 candidate available"
                )
            _, _, _, _, pick_idx, pick_j = best_pick
            _set_choice(pick_idx, pick_j)
        if cur_bytes > budget_bytes:
            min_bpw = (8.0 * cur_bytes) / total_weights
            raise ValueError(
                f"cannot satisfy target_bits={target_bits:.3f} with max_q2_share={max_q2_share:.3f} "
                f"(minimum achievable {min_bpw:.3f} bpw)"
            )

    # Protection pass 1: routers are tiny (<0.05% of model) and directly control MoE routing.
    for idx, u in enumerate(units):
        if u.role == "router" and len(u.candidates) > 1:
            for cand_j in range(len(u.candidates) - 1, chosen_idx[idx], -1):
                if enforce_backbone_floor and u.candidates[cand_j].dtype == DType.Q2_AFFINE:
                    continue
                extra = u.candidates[cand_j].alg_bytes - u.candidates[chosen_idx[idx]].alg_bytes
                if cur_bytes + extra <= budget_bytes:
                    _set_choice(idx, cand_j)
                    break

    def _best_floor_candidate_idx(u: QuantUnitInput, cur_j: int) -> int:
        """Select highest quantized candidate `<= Q4_AFFINE` (i.e. Q4 if present, else Q3)."""
        target_j = cur_j
        for j, c in enumerate(u.candidates):
            if c.dtype == DType.Q4_AFFINE:
                return j
            if c.dtype == DType.Q3_AFFINE and j > target_j:
                target_j = j
        return target_j

    # Protection pass 2: protect critical architectural components (`embedding`, `lm_head`,
    # `shared_expert`, recurrent `controller`s, `sconv`, `ihc`, `mtp_dflare`, `vision`)
    # at >= q4_affine (or lossless source q3_affine on 3-bit checkpoints) when budget allows.
    for idx, u in enumerate(units):
        if u.role in ("embedding", "lm_head", "shared_expert"):
            target_j = _best_floor_candidate_idx(u, chosen_idx[idx])
            if target_j > chosen_idx[idx]:
                extra = u.candidates[target_j].alg_bytes - u.candidates[chosen_idx[idx]].alg_bytes
                if cur_bytes + extra <= budget_bytes:
                    _set_choice(idx, target_j)

    # Protection pass 3: protect recurrent controllers/sconv/iHC/MTP/DFlare/vision, boundary
    # layers (layer 0 and final layer), and attention projections at >= q4_affine when budget permits.
    layer_indices = [u.layer for u in units if u.layer != NO_LAYER]
    max_unit_layer = max(layer_indices) if layer_indices else -1
    has_boundary_layers = max_unit_layer >= 3

    def _protect_floor(predicate) -> None:
        # Order deterministically by highest sensitivity first so tighter budgets
        # protect the most critical units first.
        order = [
            idx for idx, u in enumerate(units)
            if predicate(u)
        ]
        order.sort(key=lambda i: (-units[i].sensitivity, units[i].unit_id))
        for idx in order:
            u = units[idx]
            target_j = _best_floor_candidate_idx(u, chosen_idx[idx])
            if target_j > chosen_idx[idx]:
                extra = u.candidates[target_j].alg_bytes - u.candidates[chosen_idx[idx]].alg_bytes
                if cur_bytes + extra <= budget_bytes:
                    _set_choice(idx, target_j)

    _protect_floor(lambda u: u.role in ("controller", "sconv", "ihc", "mtp_dflare", "latent_moe_proj", "vision"))
    if has_boundary_layers:
        _protect_floor(
            lambda u: u.role != "moe_expert" and u.layer in (0, max_unit_layer)
        )
    _protect_floor(lambda u: u.role in ("attn_v", "attn_o", "attn_vo", "attn_qk"))
    if coding_priority:
        _protect_floor(lambda u: u.role in ("dense_ffn", "ffn_down", "dense"))
        _protect_floor(lambda u: u.is_specialist)

    # Main greedy marginal-distortion-per-byte knapsack over lower convex hull.
    # Tie-break deterministically by (-sensitivity, unit_id).
    heap: list[tuple[float, float, str, int, int, int]] = []
    for idx, u in enumerate(units):
        forbid_q2 = coding_priority or (enforce_backbone_floor and u.role in _BACKBONE_PROTECTED_ROLES)
        step = _best_hull_step(u.candidates, chosen_idx[idx], forbid_q2=forbid_q2)
        if step is not None:
            gain, target_j = step
            heapq.heappush(heap, (-gain, -u.sensitivity, u.unit_id, idx, chosen_idx[idx], target_j))

    while heap:
        neg_gain, _, _, idx, from_j, target_j = heapq.heappop(heap)
        if chosen_idx[idx] != from_j:
            continue
        u = units[idx]
        cur_c = u.candidates[from_j]
        nxt_c = u.candidates[target_j]
        forbid_q2 = coding_priority or (enforce_backbone_floor and u.role in _BACKBONE_PROTECTED_ROLES)
        if forbid_q2 and nxt_c.dtype == DType.Q2_AFFINE:
            continue
        q2_cap_ok = not (
            max_q2_share is not None
            and nxt_c.dtype == DType.Q2_AFFINE
            and cur_c.dtype != DType.Q2_AFFINE
            and q2_numel + u.numel > max_q2_numel
        )
        extra = nxt_c.alg_bytes - cur_c.alg_bytes
        if q2_cap_ok and cur_bytes + extra <= budget_bytes:
            _set_choice(idx, target_j)
            nxt_step = _best_hull_step(u.candidates, target_j, forbid_q2=forbid_q2)
            if nxt_step is not None:
                gain, next_j = nxt_step
                heapq.heappush(heap, (-gain, -u.sensitivity, u.unit_id, idx, target_j, next_j))
        else:
            # Target jump (e.g., q4 -> bf16) did not fit; try any smaller intermediate step.
            best_small_gain = 0.0
            best_small_j = -1
            for j in range(from_j + 1, target_j):
                cand = u.candidates[j]
                if forbid_q2 and cand.dtype == DType.Q2_AFFINE:
                    continue
                if (
                    max_q2_share is not None
                    and cand.dtype == DType.Q2_AFFINE
                    and cur_c.dtype != DType.Q2_AFFINE
                    and q2_numel + u.numel > max_q2_numel
                ):
                    continue
                db = cand.alg_bytes - cur_c.alg_bytes
                if db <= 0 or cur_bytes + db > budget_bytes:
                    continue
                dd = cur_c.weighted_distortion - cand.weighted_distortion
                g = dd / db if dd > 0.0 else 0.0
                if g > best_small_gain:
                    best_small_gain = g
                    best_small_j = j
            if best_small_j >= 0:
                heapq.heappush(
                    heap,
                    (-best_small_gain, -u.sensitivity, u.unit_id, idx, from_j, best_small_j),
                )

    plans: list[QuantUnitPlan] = []
    dtype_counts: dict[str, int] = {}
    dtype_weights: dict[str, int] = {}
    for idx, u in enumerate(units):
        c = u.candidates[chosen_idx[idx]]
        plans.append(
            QuantUnitPlan(
                unit_id=u.unit_id,
                tensor_names=u.tensor_names,
                role=u.role,
                layer=u.layer,
                expert=u.expert,
                numel=u.numel,
                sensitivity=u.sensitivity,
                chosen_dtype=c.dtype,
                alg_bytes=c.alg_bytes,
                weighted_distortion=c.weighted_distortion,
                raw_mse=c.raw_mse,
                group_size=c.group_size,
            )
        )
        key = c.dtype.name.lower()
        dtype_counts[key] = dtype_counts.get(key, 0) + len(u.tensor_names)
        dtype_weights[key] = dtype_weights.get(key, 0) + u.numel

    # M9.11: per-layer distinct routed-expert `(dtype, group_size)` schemes; the Zig
    # runtime forces GPU indirect dispatch when `num_scheme_buckets > 1`
    # (`src/gpu/moe.zig` `shouldUseIndirectDispatch`).
    moe_schemes_by_layer: dict[int, set[tuple[str, int]]] = {}
    for u, c in zip(units, (u.candidates[chosen_idx[i]] for i, u in enumerate(units))):
        if u.role != "moe_expert" or u.layer == NO_LAYER:
            continue
        moe_schemes_by_layer.setdefault(u.layer, set()).add((c.dtype.name.lower(), c.group_size))
    max_scheme_buckets = max((len(v) for v in moe_schemes_by_layer.values()), default=0)

    eff_bits = (8.0 * cur_bytes) / total_weights
    weight_share = {k: v / total_weights for k, v in sorted(dtype_weights.items())}
    return GsqAllocationReport(
        target_bits=target_bits,
        effective_bits=eff_bits,
        total_weights=total_weights,
        total_alg_bytes=cur_bytes,
        pinned_weights=pinned_weights,
        pinned_alg_bytes=pinned_alg_bytes,
        units=tuple(plans),
        dtype_counts=dict(sorted(dtype_counts.items())),
        dtype_weight_share=weight_share,
        max_moe_scheme_buckets=max_scheme_buckets,
    )


# ---------------------------------------------------------------------------
# Unified Streaming Source Abstraction (`.amf` AND `.safetensors` checkpoints)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SourceTensor:
    name: str
    kind: TensorKind
    dtype: DType
    quant_bits: int
    group_size: int
    layer: int
    expert: int
    shape: tuple[int, ...]
    layout: TensorLayout
    quant_param_kind: QuantParamKind
    amf_meta: PackedTensorMeta | None = None
    sf_entry: _PlannedEntry | None = None


class _UnifiedSource:
    """Bounded-RAM streaming row reader over either an `.amf` v0 file or safetensors."""

    def __init__(
        self,
        input_path: pathlib.Path,
        *,
        group_size: int = 64,
        dtype_mode: str = "auto",
        cold_experts: set[tuple[int, int]],
        all_experts_cold: bool = False,
        tie_word_embeddings: bool | None = None,
        exclude_tensors: Iterable[str] = (),
        model_id_override: str | None = None,
        strip_vision: bool = True,
        stats_out: dict[str, int] | None = None,
        raw_tensors_override: Mapping[str, _ShardTensor] | None = None,
        qwen4_config: Mapping[str, Any] | None = None,
        qwen4_mtp_standalone: bool = False,
        split_stacked_gate_up: bool | None = None,
        glm5_dflash2_mode: bool = False,
    ) -> None:
        self.input_path = pathlib.Path(input_path)
        self.group_size = group_size
        self.dtype_mode = dtype_mode
        self._amf_reader: AmfReader | None = None
        self._sf_readers: _ShardReaders | None = None
        self.tensors: list[_SourceTensor] = []
        self.metadata_blobs: list[tuple[str, bytes]] = []
        self.glm5_dflash2_mode = bool(glm5_dflash2_mode)

        if self.input_path.is_file() and self.input_path.suffix == ".amf":
            reader = AmfReader(self.input_path)
            self._amf_reader = reader
            self.model_id = model_id_override or reader.header.model_id
            excl = set(exclude_tensors)
            for m in reader.entries:
                if m.kind == TensorKind.METADATA:
                    mb = reader.read_metadata_bytes(m.name, verify_crc=True)
                    self.metadata_blobs.append((m.name, mb))
                    if m.name == META_CONFIG_JSON and not self.glm5_dflash2_mode:
                        try:
                            from aminfer_tools.glm5 import is_glm5_dflash2_config

                            m_obj = json.loads(mb.decode("utf-8"))
                            if isinstance(m_obj, dict) and is_glm5_dflash2_config(m_obj):
                                self.glm5_dflash2_mode = True
                        except (UnicodeDecodeError, ValueError):
                            pass
                    continue
                if m.name in excl:
                    continue
                kind = m.kind
                if m.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT) or m.expert != NO_EXPERT:
                    if all_experts_cold or (m.layer, m.expert) in cold_experts:
                        kind = TensorKind.COLD_EXPERT
                    elif cold_experts:
                        kind = TensorKind.HOT_EXPERT
                self.tensors.append(
                    _SourceTensor(
                        name=m.name,
                        kind=kind,
                        dtype=m.dtype,
                        quant_bits=m.quant_bits,
                        group_size=m.group_size,
                        layer=m.layer,
                        expert=m.expert,
                        shape=m.shape,
                        layout=m.layout,
                        quant_param_kind=m.quant_param_kind,
                        amf_meta=m,
                    )
                )
        else:
            resolved = resolve_checkpoint(self.input_path)
            tie = _load_tie_flag(resolved.config_path) if tie_word_embeddings is None else tie_word_embeddings
            raw_tensors = (
                dict(raw_tensors_override)
                if raw_tensors_override is not None
                else _collect_tensors(resolved.shard_paths)
            )
            eff_mimo_cfg = None
            eff_mimo_tp = 1
            eff_qwen35_cfg = None
            eff_qwen4_cfg = qwen4_config
            eff_glm5_cfg = None
            eff_ling3_cfg = None
            if resolved.config_path is not None and resolved.config_path.is_file():
                from aminfer_tools.glm5 import is_glm5_config, is_glm5_dflash2_config
                from aminfer_tools.ling3 import is_ling3_config
                from aminfer_tools.mimo_v2 import (
                    _effective_mimo_cfg,
                    infer_mimo_qkv_tp_degree,
                    is_mimo_v2_config,
                    is_qwen35_config,
                )
                from aminfer_tools.qwen4_exp import (
                    _effective_text_config,
                    is_qwen4_config,
                )

                probe_cfg = json.loads(resolved.config_path.read_text(encoding="utf-8"))
                if isinstance(probe_cfg, dict):
                    if is_glm5_dflash2_config(probe_cfg) or self.glm5_dflash2_mode:
                        self.glm5_dflash2_mode = True
                    elif is_glm5_config(probe_cfg):
                        eff_glm5_cfg = probe_cfg
                    elif is_ling3_config(probe_cfg):
                        eff_ling3_cfg = probe_cfg
                    elif is_mimo_v2_config(probe_cfg):
                        eff_mimo_cfg = _effective_mimo_cfg(probe_cfg)
                        eff_mimo_tp = infer_mimo_qkv_tp_degree(probe_cfg, raw_tensors)
                    elif is_qwen35_config(probe_cfg):
                        eff_qwen35_cfg = _effective_mimo_cfg(probe_cfg)
                    elif eff_qwen4_cfg is None and is_qwen4_config(probe_cfg):
                        eff_qwen4_cfg = _effective_text_config(probe_cfg)
            planned = plan_amf_entries(
                raw_tensors,
                group_size=group_size,
                dtype_mode=dtype_mode,
                cold_experts=cold_experts,
                all_experts_cold=all_experts_cold,
                tie_word_embeddings=tie,
                exclude_tensors=exclude_tensors,
                sme2_pack="none",
                strip_vision=strip_vision,
                stats_out=stats_out,
                mimo_config=eff_mimo_cfg,
                mimo_qkv_tp_degree=eff_mimo_tp,
                qwen35_config=eff_qwen35_cfg,
                qwen4_config=eff_qwen4_cfg,
                qwen4_mtp_standalone=qwen4_mtp_standalone,
                split_stacked_gate_up=split_stacked_gate_up,
                glm5_config=eff_glm5_cfg,
                glm5_dflash2_mode=self.glm5_dflash2_mode,
                ling3_config=eff_ling3_cfg,
            )
            self._sf_readers = _ShardReaders()
            self.model_id = model_id_override or self.input_path.stem
            for e in planned:
                self.tensors.append(
                    _SourceTensor(
                        name=e.name,
                        kind=e.kind,
                        dtype=e.dtype,
                        quant_bits=e.quant_bits,
                        group_size=e.group_size,
                        layer=e.layer,
                        expert=e.expert,
                        shape=e.shape,
                        layout=e.layout,
                        quant_param_kind=e.quant_param_kind,
                        sf_entry=e,
                    )
                )

    def close(self) -> None:
        if self._amf_reader is not None:
            self._amf_reader.close()
            self._amf_reader = None
        if self._sf_readers is not None:
            self._sf_readers.close()
            self._sf_readers = None

    def read_1d_f32(self, t: _SourceTensor) -> list[float]:
        if self._amf_reader is not None:
            m = t.amf_meta
            assert m is not None
            raw = _read_exact(self._amf_reader._fh, m.blob_offset, m.data_bytes)
            if m.dtype == DType.F16:
                return f16_bytes_to_f32_list(raw)
            if m.dtype == DType.BF16:
                return bf16_bytes_to_f32_list(raw)
            if m.dtype == DType.F32:
                return f32_bytes_to_f32_list(raw)
            raise ValueError(f"unsupported 1D dtype {m.dtype.name} for {m.name}")
        assert self._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        fh = self._sf_readers.get(e.data.path)
        raw = _read_exact(fh, e.data.offset, e.data.length)
        if e.data.dtype == "F16":
            return f16_bytes_to_f32_list(raw)
        if e.data.dtype == "BF16":
            return bf16_bytes_to_f32_list(raw)
        if e.data.dtype == "F32":
            return f32_bytes_to_f32_list(raw)
        raise ValueError(f"unsupported 1D safetensors dtype {e.data.dtype} for {e.name}")

    def _decode_sf_quant_rows(self, e: _PlannedEntry, row_indices: Sequence[int]) -> list[list[float]]:
        assert self._sf_readers is not None
        n_rows, k = e.shape
        fh = self._sf_readers.get(e.data.path)
        out: list[list[float]] = []

        if e.dtype == DType.GGUF_MXFP4 and e.data_convert == "hf_mxfp4_to_gguf_mxfp4":
            from aminfer_tools.mimo_v2 import dequantize_hf_mxfp4_row_f32

            assert e.scales is not None
            row_w_b = k // 2
            row_s_b = k // 32
            s_fh = self._sf_readers.get(e.scales.path)
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                d_raw = _read_exact(fh, e.data.offset + r * row_w_b, row_w_b)
                s_raw = _read_exact(s_fh, e.scales.offset + r * row_s_b, row_s_b)
                out.append(dequantize_hf_mxfp4_row_f32(d_raw, s_raw, k))
            return out

        if e.mimo_qkv_slice is not None and e.scales is not None:
            from aminfer_tools.mimo_v2 import (
                dequantize_mimo_qkv_row_f32,
                map_mimo_contiguous_qkv_row,
            )

            spec, out_start, _ = e.mimo_qkv_slice
            s_fh = self._sf_readers.get(e.scales.path)
            sc_raw = _read_exact(s_fh, e.scales.offset, e.scales.length)
            sc_f32 = _decode_sf_floats(sc_raw, e.scales.dtype)
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                src_r, sc_r = map_mimo_contiguous_qkv_row(spec, out_start + r)
                d_raw = _read_exact(fh, e.data.offset + src_r * k, k)
                out.append(dequantize_mimo_qkv_row_f32(d_raw, sc_r, sc_f32, k))
            return out

        def _phys_row(log_r: int) -> int:
            if e.row_gather_runs is None:
                return log_r
            cur = log_r
            for r_start, r_cnt in e.row_gather_runs:
                if cur < r_cnt:
                    return r_start + cur
                cur -= r_cnt
            raise IndexError(f"row {log_r} out of bounds for gathered {e.name}")

        if e.mlx_kv_b_pair is not None:
            from aminfer_tools.amf import decode_mlx_affine_3d_head_f32

            (
                n_heads,
                kv_lora,
                qk_nope,
                v_hd,
                eq_w,
                eq_s,
                eq_b,
                eq_bits,
                eq_gs,
                uo_w,
                uo_s,
                uo_b,
                uo_bits,
                uo_gs,
            ) = e.mlx_kv_b_pair
            per_h = qk_nope + v_hd
            eq_cache: dict[int, list[list[float]]] = {}
            uo_cache: dict[int, list[list[float]]] = {}
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                h = r // per_h
                in_h = r % per_h
                if in_h < qk_nope:
                    if h not in eq_cache:
                        eq_cache[h] = decode_mlx_affine_3d_head_f32(
                            self._sf_readers, eq_w, eq_s, eq_b, eq_bits, eq_gs, n_heads, kv_lora, qk_nope, h
                        )
                    eq_mat = eq_cache[h]
                    out.append([eq_mat[kl][in_h] for kl in range(kv_lora)])
                else:
                    if h not in uo_cache:
                        uo_cache[h] = decode_mlx_affine_3d_head_f32(
                            self._sf_readers, uo_w, uo_s, uo_b, uo_bits, uo_gs, n_heads, v_hd, kv_lora, h
                        )
                    out.append(uo_cache[h][in_h - qk_nope])
            return out

        if e.data_convert is not None and e.data_convert.startswith("affine") and e.data_convert.endswith("_to_bf16"):
            assert e.scales is not None and e.biases is not None
            bits = int(e.data_convert[len("affine") : -len("_to_bf16")])
            aff_dt = _AFFINE_BITS_DTYPE[bits]
            row_data_fn, deq = _AFFINE_DEQUANT_SPEC[aff_dt]
            sb_elem = 2 if e.scales.dtype in ("F16", "BF16") else 4
            groups = (e.scales.length // sb_elem) // n_rows
            gs = k // groups
            row_d = row_data_fn(k)
            row_sb = groups * sb_elem
            s_fh = self._sf_readers.get(e.scales.path)
            b_fh = self._sf_readers.get(e.biases.path)
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                pr = _phys_row(r)
                d_raw = _read_exact(fh, e.data.offset + pr * row_d, row_d)
                s_raw = _read_exact(s_fh, e.scales.offset + pr * row_sb, row_sb)
                b_raw = _read_exact(b_fh, e.biases.offset + pr * row_sb, row_sb)
                s_vals = _decode_sf_floats(s_raw, e.scales.dtype)
                b_vals = _decode_sf_floats(b_raw, e.biases.dtype)
                p_buf = bytearray(groups * 4)
                for g_idx in range(groups):
                    _F16_PAIR_STRUCT.pack_into(p_buf, g_idx * 4, _clamp_f16(s_vals[g_idx]), _clamp_f16(b_vals[g_idx]))
                out.append(deq(d_raw, p_buf, k, group_size=gs))
            return out

        if e.dtype in _AFFINE_DEQUANT_SPEC:
            assert e.scales is not None and e.biases is not None
            row_data_fn, deq = _AFFINE_DEQUANT_SPEC[e.dtype]
            gs = e.group_size
            groups = k // gs
            row_d = row_data_fn(k)
            sb_elem = 2 if e.scales.dtype in ("F16", "BF16") else 4
            row_sb = groups * sb_elem
            s_fh = self._sf_readers.get(e.scales.path)
            b_fh = self._sf_readers.get(e.biases.path)
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                pr = _phys_row(r)
                d_raw = _read_exact(fh, e.data.offset + pr * row_d, row_d)
                s_raw = _read_exact(s_fh, e.scales.offset + pr * row_sb, row_sb)
                b_raw = _read_exact(b_fh, e.biases.offset + pr * row_sb, row_sb)
                s_vals = _decode_sf_floats(s_raw, e.scales.dtype)
                b_vals = _decode_sf_floats(b_raw, e.biases.dtype)
                p_buf = bytearray(groups * 4)
                for g_idx in range(groups):
                    _F16_PAIR_STRUCT.pack_into(p_buf, g_idx * 4, _clamp_f16(s_vals[g_idx]), _clamp_f16(b_vals[g_idx]))
                out.append(deq(d_raw, p_buf, k, group_size=gs))
            return out

        if e.dtype == DType.FP8_E4M3_BLOCK:
            assert e.scales is not None
            s_fh = self._sf_readers.get(e.scales.path)
            sc_raw = _read_exact(s_fh, e.scales.offset, e.scales.length)
            sc_f32 = _decode_sf_floats(sc_raw, e.scales.dtype)
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                d_raw = _read_exact(fh, e.data.offset + r * k, k)
                out.append(dequantize_fp8_block_row_f32(d_raw, r, sc_f32, n_rows, k))
            return out

        if e.dtype == DType.FP8_E4M3_ROW:
            assert e.scales is not None
            s_fh = self._sf_readers.get(e.scales.path)
            sc_raw = _read_exact(s_fh, e.scales.offset, e.scales.length)
            sc_f32 = _decode_sf_floats(sc_raw, e.scales.dtype)
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                d_raw = _read_exact(fh, e.data.offset + r * k, k)
                out.append(dequantize_fp8_row_f32(d_raw, sc_f32[r], k))
            return out

        if e.dtype == DType.FP8_E4M3_TENSOR:
            if e.scales is not None:
                sc_elem = 2 if e.scales.dtype in ("F16", "BF16") else 4
                is_per_row = e.params_bytes == n_rows * 4 or (n_rows > 1 and e.scales.length // sc_elem == n_rows)
                if is_per_row:
                    s_fh = self._sf_readers.get(e.scales.path)
                    sc_raw = _read_exact(s_fh, e.scales.offset, e.scales.length)
                    sc_f32 = _decode_sf_floats(sc_raw, e.scales.dtype)
                    for r in row_indices:
                        if r < 0 or r >= n_rows:
                            raise IndexError(f"row {r} out of bounds for {e.name}")
                        d_raw = _read_exact(fh, e.data.offset + r * k, k)
                        out.append(dequantize_fp8_tensor_f32(d_raw, sc_f32[r], k))
                    return out
            sc_val = _decode_scalar_f32_at(self._sf_readers, e.scales, 0) if e.scales is not None else e.outer_scale_const
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                d_raw = _read_exact(fh, e.data.offset + r * k, k)
                out.append(dequantize_fp8_tensor_f32(d_raw, sc_val, k))
            return out

        if e.dtype == DType.MXFP8_G32:
            assert e.scales is not None
            groups = k // 32
            s_fh = self._sf_readers.get(e.scales.path)
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                d_raw = _read_exact(fh, e.data.offset + r * k, k)
                if e.scale_tile_shape is not None:
                    t_row = r // 32
                    p_raw = _read_exact(s_fh, e.scales.offset + t_row * groups, groups)
                else:
                    p_raw = _read_exact(s_fh, e.scales.offset + r * groups, groups)
                out.append(dequantize_mxfp8_row_f32(d_raw, p_raw, k))
            return out

        if e.dtype == DType.NVFP4_G16:
            assert e.scales is not None
            groups = k // 16
            row_d = k // 2
            s_fh = self._sf_readers.get(e.scales.path)
            idx = max(0, e.outer_scale_expert_index)
            if e.outer_scale is not None:
                val = _decode_scalar_f32_at(self._sf_readers, e.outer_scale, idx)
                if e.outer_scale_denom is not None:
                    denom = _decode_scalar_f32_at(self._sf_readers, e.outer_scale_denom, idx)
                    outer_val = val / denom
                elif e.outer_scale_divisor_mode:
                    outer_val = 1.0 / val
                else:
                    outer_val = val / e.outer_scale_denom_const
            else:
                outer_val = e.outer_scale_const
            if (
                row_indices
                and isinstance(row_indices, range)
                and row_indices.step == 1
                and 0 <= row_indices.start
                and row_indices.stop <= n_rows
            ):
                cnt = len(row_indices)
                r0 = row_indices.start
                d_all = memoryview(_read_exact(fh, e.data.offset + r0 * row_d, cnt * row_d))
                p_all = memoryview(_read_exact(s_fh, e.scales.offset + r0 * groups, cnt * groups))
                for i in range(cnt):
                    out.append(
                        dequantize_nvfp4_row_f32(
                            d_all[i * row_d : (i + 1) * row_d],
                            p_all[i * groups : (i + 1) * groups],
                            outer_val,
                            k,
                        )
                    )
                return out
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {e.name}")
                d_raw = _read_exact(fh, e.data.offset + r * row_d, row_d)
                p_raw = _read_exact(s_fh, e.scales.offset + r * groups, groups)
                out.append(dequantize_nvfp4_row_f32(d_raw, p_raw, outer_val, k))
            return out

        raise ValueError(f"unsupported quantized safetensors dtype {e.dtype.name} for {e.name}")

    def read_rows_f32(self, t: _SourceTensor, row_indices: Sequence[int]) -> list[list[float]]:
        if self._amf_reader is not None:
            assert t.amf_meta is not None
            return self._amf_reader.read_rows_f32(t.amf_meta, row_indices)
        assert self._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        n_rows, k = e.shape
        fh = self._sf_readers.get(e.data.path)
        out: list[list[float]] = []

        if e.dtype in (
            *_AFFINE_DEQUANT_SPEC,
            DType.FP8_E4M3_BLOCK,
            DType.FP8_E4M3_ROW,
            DType.FP8_E4M3_TENSOR,
            DType.MXFP8_G32,
            DType.NVFP4_G16,
            DType.GGUF_MXFP4,
        ) or e.mimo_qkv_slice is not None or e.mlx_kv_b_pair is not None or (
            e.data_convert is not None and e.data_convert.startswith("affine") and e.data_convert.endswith("_to_bf16")
        ):
            return self._decode_sf_quant_rows(e, row_indices)

        def _phys_row_u(log_r: int) -> int:
            if e.row_gather_runs is None:
                return log_r
            cur = log_r
            for r_start, r_cnt in e.row_gather_runs:
                if cur < r_cnt:
                    return r_start + cur
                cur -= r_cnt
            raise IndexError(f"row {log_r} out of bounds for {e.name}")

        elem_b = 2 if e.data.dtype in ("F16", "BF16") else 4
        row_b = k * elem_b
        for r in row_indices:
            if r < 0 or r >= n_rows:
                raise IndexError(f"row {r} out of bounds for {e.name}")
            pr = _phys_row_u(r)
            raw = _read_exact(fh, e.data.offset + pr * row_b, row_b)
            out.append(_decode_sf_floats(raw, e.data.dtype))
        return out

    def iter_row_batches_f32(self, t: _SourceTensor, batch_rows: int = _ROW_BATCH_SIZE) -> Iterator[list[list[float]]]:
        """Stream a 2D tensor sequentially in contiguous chunks of `batch_rows` rows."""
        n_rows, k = t.shape
        if self._amf_reader is not None:
            m = t.amf_meta
            assert m is not None
            if m.layout == TensorLayout.SME2_PANEL64:
                step = max(SME2_PANEL_COLS, (batch_rows // SME2_PANEL_COLS) * SME2_PANEL_COLS)
                for r0 in range(0, n_rows, step):
                    r1 = min(n_rows, r0 + step)
                    rows_out: list[list[float]] = []
                    for p_start in range(r0, r1, SME2_PANEL_COLS):
                        p_idx = p_start // SME2_PANEL_COLS
                        valid = min(SME2_PANEL_COLS, n_rows - p_start)
                        rows_out.extend(self._amf_reader._read_sme2_panel_f32(m, p_idx, valid))
                    yield rows_out
                return

            fh = self._amf_reader._fh
            if m.dtype in (DType.F16, DType.BF16, DType.F32):
                elem_b = 4 if m.dtype == DType.F32 else 2
                row_b = k * elem_b
                conv = (
                    f16_bytes_to_f32_list
                    if m.dtype == DType.F16
                    else (bf16_bytes_to_f32_list if m.dtype == DType.BF16 else f32_bytes_to_f32_list)
                )
                for r0 in range(0, n_rows, batch_rows):
                    cnt = min(batch_rows, n_rows - r0)
                    raw = _read_exact(fh, m.blob_offset + r0 * row_b, cnt * row_b)
                    mv = memoryview(raw)
                    yield [conv(mv[i * row_b : (i + 1) * row_b]) for i in range(cnt)]
                return

            if (
                m.dtype in _AFFINE_DEQUANT_SPEC
                or m.dtype
                in (DType.FP8_E4M3_BLOCK, DType.FP8_E4M3_ROW, DType.FP8_E4M3_TENSOR, DType.MXFP8_G32, DType.NVFP4_G16)
                or m.dtype >= DType.GGUF_Q4_0
            ):
                for r0 in range(0, n_rows, batch_rows):
                    cnt = min(batch_rows, n_rows - r0)
                    yield self._amf_reader.read_rows_f32(m, range(r0, r0 + cnt))
                return
            raise ValueError(f"unsupported AMF dtype {m.dtype.name} for {m.name}")

        assert self._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        fh = self._sf_readers.get(e.data.path)
        if e.dtype in (
            *_AFFINE_DEQUANT_SPEC,
            DType.FP8_E4M3_BLOCK,
            DType.FP8_E4M3_ROW,
            DType.FP8_E4M3_TENSOR,
            DType.MXFP8_G32,
            DType.NVFP4_G16,
            DType.GGUF_MXFP4,
        ) or e.mimo_qkv_slice is not None or e.row_gather_runs is not None or e.mlx_kv_b_pair is not None or (
            e.data_convert is not None and e.data_convert.startswith("affine") and e.data_convert.endswith("_to_bf16")
        ):
            for r0 in range(0, n_rows, batch_rows):
                cnt = min(batch_rows, n_rows - r0)
                yield self.read_rows_f32(t, range(r0, r0 + cnt))
            return

        elem_b = 2 if e.data.dtype in ("F16", "BF16") else 4
        row_b = k * elem_b
        for r0 in range(0, n_rows, batch_rows):
            cnt = min(batch_rows, n_rows - r0)
            raw = _read_exact(fh, e.data.offset + r0 * row_b, cnt * row_b)
            mv = memoryview(raw)
            yield [_decode_sf_floats(mv[i * row_b : (i + 1) * row_b], e.data.dtype) for i in range(cnt)]

    def can_stream_raw_nvfp4_rows(self, t: _SourceTensor) -> bool:
        """Return True when `t` is a contiguous row-major `NVFP4_G16` safetensors entry."""
        if len(t.shape) != 2 or t.dtype != DType.NVFP4_G16 or (t.shape[1] % 16) != 0:
            return False
        if self._sf_readers is not None and t.sf_entry is not None:
            return t.sf_entry.dtype == DType.NVFP4_G16 and t.sf_entry.scales is not None
        return False

    def iter_raw_nvfp4_row_batches(
        self,
        t: _SourceTensor,
        batch_rows: int,
    ) -> Iterator[tuple[bytes, bytes, float, int]]:
        """Stream contiguous `[cnt, k]` raw NVFP4 data + E4M3 scales + outer_scale with 2 reads/batch."""
        assert self._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        assert e.scales is not None
        n_rows, k = e.shape
        groups = k // 16
        row_d = k // 2
        fh = self._sf_readers.get(e.data.path)
        s_fh = self._sf_readers.get(e.scales.path)
        idx = max(0, e.outer_scale_expert_index)
        if e.outer_scale is not None:
            val = _decode_scalar_f32_at(self._sf_readers, e.outer_scale, idx)
            if e.outer_scale_denom is not None:
                denom = _decode_scalar_f32_at(self._sf_readers, e.outer_scale_denom, idx)
                outer_val = val / denom
            elif e.outer_scale_divisor_mode:
                outer_val = 1.0 / val
            else:
                outer_val = val / e.outer_scale_denom_const
        else:
            outer_val = e.outer_scale_const
        for r0 in range(0, n_rows, batch_rows):
            cnt = min(batch_rows, n_rows - r0)
            d_raw = _read_exact(fh, e.data.offset + r0 * row_d, cnt * row_d)
            s_raw = _read_exact(s_fh, e.scales.offset + r0 * groups, cnt * groups)
            yield d_raw, s_raw, outer_val, cnt

    def can_stream_raw_fp8_block_rows(self, t: _SourceTensor) -> bool:
        """Return True when `t` is a contiguous row-major `FP8_E4M3_BLOCK` safetensors or AMF entry."""
        if len(t.shape) != 2 or t.dtype != DType.FP8_E4M3_BLOCK or t.shape[0] <= 0 or t.shape[1] <= 0:
            return False
        if self._amf_reader is not None:
            m = t.amf_meta
            return m is not None and m.layout == TensorLayout.ROW_MAJOR and m.dtype == DType.FP8_E4M3_BLOCK
        if self._sf_readers is not None and t.sf_entry is not None:
            e = t.sf_entry
            return (
                e.dtype == DType.FP8_E4M3_BLOCK
                and e.scales is not None
                and e.mimo_qkv_slice is None
                and e.row_gather_runs is None
            )
        return False

    def _load_fp8_block_scales_c(self, t: _SourceTensor) -> ctypes.Array[ctypes.c_float]:
        if self._amf_reader is not None:
            m = t.amf_meta
            assert m is not None
            p_raw = _read_exact(self._amf_reader._fh, m.blob_offset + m.params_offset, m.params_bytes)
            n_sc = m.params_bytes // 4
            sc_vals = struct.unpack(f"<{n_sc}f", p_raw)
            return (ctypes.c_float * n_sc)(*sc_vals)
        assert self._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        assert e.scales is not None
        s_fh = self._sf_readers.get(e.scales.path)
        sc_raw = _read_exact(s_fh, e.scales.offset, e.scales.length)
        sc_f32 = _decode_sf_floats(sc_raw, e.scales.dtype)
        return (ctypes.c_float * len(sc_f32))(*sc_f32)

    def read_raw_fp8_block_rows_f32(self, t: _SourceTensor, row_indices: Sequence[int]) -> bytes:
        """Read selected 2D FP8_E4M3_BLOCK rows and batch-dequantize via `libaminfer.dylib`."""
        n_rows, k = t.shape
        if not row_indices:
            return b""
        scales_c = self._load_fp8_block_scales_c(t)
        if self._amf_reader is not None:
            m = t.amf_meta
            assert m is not None
            fh = self._amf_reader._fh
            base_off = m.blob_offset
        else:
            assert self._sf_readers is not None and t.sf_entry is not None
            fh = self._sf_readers.get(t.sf_entry.data.path)
            base_off = t.sf_entry.data.offset
        first = row_indices[0]
        if (
            0 <= first
            and first + len(row_indices) <= n_rows
            and all(r == first + idx for idx, r in enumerate(row_indices))
        ):
            d_raw = _read_exact(fh, base_off + first * k, len(row_indices) * k)  # type: ignore[arg-type]
            return dequant_fp8_block_rows_f32_native(
                d_raw, scales_c, row_start=first, n_rows=len(row_indices), total_rows=n_rows, k=k
            )
        d_buf = bytearray(len(row_indices) * k)
        fd = int(fh.fileno())  # type: ignore[union-attr]
        for idx, r in enumerate(row_indices):
            chunk = os.pread(fd, k, base_off + r * k)
            if len(chunk) != k:
                raise ValueError(f"truncated pread for {t.name} row {r}")
            d_buf[idx * k : (idx + 1) * k] = chunk
        return dequant_fp8_block_rows_f32_native(
            d_buf, scales_c, row_indices=row_indices, n_rows=len(row_indices), total_rows=n_rows, k=k
        )

    def iter_raw_fp8_block_row_batches(
        self,
        t: _SourceTensor,
        batch_rows: int,
    ) -> Iterator[tuple[bytes, ctypes.Array[ctypes.c_float], int, int]]:
        """Stream contiguous `[cnt, k]` raw FP8_E4M3_BLOCK bytes + pre-decoded `scales_c` with 1 read/batch."""
        n_rows, k = t.shape
        scales_c = self._load_fp8_block_scales_c(t)
        if self._amf_reader is not None:
            m = t.amf_meta
            assert m is not None
            fh = self._amf_reader._fh
            base_off = m.blob_offset
        else:
            assert self._sf_readers is not None and t.sf_entry is not None
            fh = self._sf_readers.get(t.sf_entry.data.path)
            base_off = t.sf_entry.data.offset
        for r0 in range(0, n_rows, batch_rows):
            cnt = min(batch_rows, n_rows - r0)
            d_raw = _read_exact(fh, base_off + r0 * k, cnt * k)  # type: ignore[arg-type]
            yield d_raw, scales_c, r0, cnt

    def can_stream_raw_float_rows(self, t: _SourceTensor) -> bool:
        """Return True when `t` is stored on disk as contiguous row-major F32/F16/BF16 rows."""
        if len(t.shape) != 2 or t.dtype not in _NATIVE_FLOAT_DTYPES:
            return False
        if self._amf_reader is not None:
            m = t.amf_meta
            return m is not None and m.layout == TensorLayout.ROW_MAJOR and m.dtype in _NATIVE_FLOAT_DTYPES
        if self._sf_readers is not None:
            e = t.sf_entry
            return (
                e is not None
                and e.dtype in _NATIVE_FLOAT_DTYPES
                and e.scales is None
                and e.mimo_qkv_slice is None
                and e.row_gather_runs is None
                and not (e.data_convert is not None and e.data_convert.endswith("_to_bf16"))
                and e.data.dtype in _SF_FLOAT_DTYPE_CODES
            )
        return False

    def _raw_float_source_info(self, t: _SourceTensor) -> tuple[object, int, int, int]:
        """Return `(fh, base_offset, src_dtype_code, elem_bytes)` for a raw row-major float tensor."""
        if self._amf_reader is not None:
            m = t.amf_meta
            if m is None or m.layout != TensorLayout.ROW_MAJOR or m.dtype not in _NATIVE_FLOAT_DTYPES:
                raise ValueError(f"tensor {t.name} is not a contiguous row-major float AMF entry")
            code = _NATIVE_FLOAT_DTYPES[m.dtype]
            elem_b = 4 if code == _NATIVE_DTYPE_F32 else 2
            return self._amf_reader._fh, m.blob_offset, code, elem_b
        assert self._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        if e.dtype not in _NATIVE_FLOAT_DTYPES or e.scales is not None or e.data.dtype not in _SF_FLOAT_DTYPE_CODES:
            raise ValueError(f"tensor {t.name} is not a contiguous row-major float safetensors entry")
        code = _SF_FLOAT_DTYPE_CODES[e.data.dtype]
        elem_b = 4 if code == _NATIVE_DTYPE_F32 else 2
        return self._sf_readers.get(e.data.path), e.data.offset, code, elem_b

    def read_raw_float_rows(self, t: _SourceTensor, row_indices: Sequence[int]) -> tuple[bytes, int]:
        """Read selected 2D rows directly as contiguous raw float bytes `(raw_bytes, src_dtype_code)`."""
        n_rows, k = t.shape
        fh, base_off, code, elem_b = self._raw_float_source_info(t)
        if not row_indices:
            return b"", code
        row_b = k * elem_b
        first = row_indices[0]
        if (
            0 <= first
            and first + len(row_indices) <= n_rows
            and all(r == first + idx for idx, r in enumerate(row_indices))
        ):
            return _read_exact(fh, base_off + first * row_b, len(row_indices) * row_b), code  # type: ignore[arg-type]
        out = bytearray(len(row_indices) * row_b)
        fileno_fn = getattr(fh, "fileno", None)
        fd: int | None = None
        if callable(fileno_fn):
            try:
                fd = int(fileno_fn())
            except OSError:
                fd = None
        for idx, r in enumerate(row_indices):
            if r < 0 or r >= n_rows:
                raise IndexError(f"row {r} out of bounds for {t.name}")
            off = base_off + r * row_b
            if fd is not None:
                chunk = os.pread(fd, row_b, off)
                if len(chunk) != row_b:
                    raise ValueError(f"truncated pread at offset {off} for {t.name}")
                out[idx * row_b : (idx + 1) * row_b] = chunk
            else:
                out[idx * row_b : (idx + 1) * row_b] = _read_exact(fh, off, row_b)  # type: ignore[arg-type]
        return bytes(out), code

    def iter_raw_float_row_batches(
        self,
        t: _SourceTensor,
        batch_rows: int = _NATIVE_ROW_BATCH_MAX,
    ) -> Iterator[tuple[bytes, int, int]]:
        """Stream contiguous raw F32/F16/BF16 row batches `(raw_bytes, src_dtype_code, row_count)`."""
        if batch_rows <= 0:
            raise ValueError(f"batch_rows must be positive, got {batch_rows}")
        n_rows, k = t.shape
        fh, base_off, code, elem_b = self._raw_float_source_info(t)
        row_b = k * elem_b
        for r0 in range(0, n_rows, batch_rows):
            cnt = min(batch_rows, n_rows - r0)
            yield _read_exact(fh, base_off + r0 * row_b, cnt * row_b), code, cnt  # type: ignore[arg-type]

    def read_q3_raw_slices(self, t: _SourceTensor) -> tuple[bytes, bytes, bytes | None, str] | None:
        """Read contiguous raw `q3_affine` data & scales/biases in <=3 `pread`s when row-major."""
        if t.dtype != DType.Q3_AFFINE or t.group_size != 64 or len(t.shape) != 2:
            return None
        if self._amf_reader is not None:
            m = t.amf_meta
            assert m is not None
            if m.layout != TensorLayout.ROW_MAJOR:
                return None
            fh = self._amf_reader._fh
            d_raw = _read_exact(fh, m.blob_offset, m.data_bytes)
            p_raw = _read_exact(fh, m.blob_offset + m.params_offset, m.params_bytes)
            return d_raw, p_raw, None, "amf_half2"
        assert self._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        if e.scales is None or e.biases is None:
            return None
        d_raw = _read_exact(self._sf_readers.get(e.data.path), e.data.offset, e.data.length)
        s_raw = _read_exact(self._sf_readers.get(e.scales.path), e.scales.offset, e.scales.length)
        b_raw = _read_exact(self._sf_readers.get(e.biases.path), e.biases.offset, e.biases.length)
        return d_raw, s_raw, b_raw, e.scales.dtype

    def stream_raw_passthrough(self, t: _SourceTensor, w: _BlobWriter, target_dtype: DType, target_layout: TensorLayout, blob_bytes: int) -> None:
        """Stream-copy an unchanged tensor (possibly converting float dtype or SME2-packing)."""
        if self._amf_reader is not None:
            m = t.amf_meta
            assert m is not None
            src_fh = self._amf_reader._fh
            if m.dtype == target_dtype and m.layout == target_layout:
                done = 0
                while done < m.blob_bytes:
                    take = min(8 * 1024 * 1024, m.blob_bytes - done)
                    w.write(_read_exact(src_fh, m.blob_offset + done, take))
                    done += take
                return
            if m.dtype == target_dtype and m.layout == TensorLayout.ROW_MAJOR and target_layout == TensorLayout.SME2_PANEL64:
                from aminfer_tools.amf import _stream_repack_amf_entry

                _stream_repack_amf_entry(src_fh, m, blob_bytes, w)
                return
            # Float conversion (e.g. BF16 <-> F16) or SME2 -> ROW_MAJOR fallback via streaming rows.
            _stream_float_from_rows(self, t, target_dtype, target_layout, blob_bytes, w)
            return

        assert self._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        if e.dtype == target_dtype and e.layout == target_layout:
            _stream_entry(e, self._sf_readers, w)
            return
        if e.dtype == target_dtype and target_layout == TensorLayout.SME2_PANEL64:
            re_e = _PlannedEntry(
                name=e.name,
                kind=e.kind,
                dtype=e.dtype,
                quant_bits=e.quant_bits,
                group_size=e.group_size,
                layer=e.layer,
                expert=e.expert,
                shape=e.shape,
                data=e.data,
                data_convert=e.data_convert,
                scales=e.scales,
                biases=e.biases,
                data_bytes=sme2_panel64_data_bytes(e.dtype, e.shape[0], e.shape[1], e.group_size),
                params_offset=0,
                params_bytes=0,
                blob_bytes=blob_bytes,
                layout=TensorLayout.SME2_PANEL64,
                quant_param_kind=QuantParamKind.AFFINE_SCALE_BIAS,
            )
            _stream_entry(re_e, self._sf_readers, w)
            return
        _stream_float_from_rows(self, t, target_dtype, target_layout, blob_bytes, w)


def _decode_sf_floats(raw: bytes | bytearray | memoryview, dtype_str: str) -> list[float]:
    if dtype_str == "F16":
        return f16_bytes_to_f32_list(raw)
    if dtype_str == "BF16":
        return bf16_bytes_to_f32_list(raw)
    if dtype_str == "F32":
        return f32_bytes_to_f32_list(raw)
    raise ValueError(f"unsupported float dtype {dtype_str}")


def _stream_float_from_rows(
    src: _UnifiedSource,
    t: _SourceTensor,
    target_dtype: DType,
    target_layout: TensorLayout,
    blob_bytes: int,
    w: _BlobWriter,
) -> None:
    if len(t.shape) == 1:
        vals = src.read_1d_f32(t)
        if target_dtype == DType.F16:
            w.write(struct.pack(f"<{len(vals)}e", *(_clamp_f16(v) for v in vals)))
        elif target_dtype == DType.BF16:
            f32_raw = struct.pack(f"<{len(vals)}f", *vals)
            out = bytearray(len(vals) * 2)
            out[0::2] = f32_raw[2::4]
            out[1::2] = f32_raw[3::4]
            w.write(out)
        elif target_dtype == DType.F32:
            w.write(struct.pack(f"<{len(vals)}f", *vals))
        else:
            raise ValueError(f"unsupported 1D target dtype {target_dtype.name}")
        w.zeros(blob_bytes - w.written)
        return

    n_rows, k = t.shape
    row_packer_f16 = struct.Struct(f"<{k}e")
    row_packer_f32 = struct.Struct(f"<{k}f")

    def _encode_row(vals: list[float]) -> bytes:
        if target_dtype == DType.F16:
            return row_packer_f16.pack(*(_clamp_f16(v) for v in vals))
        if target_dtype == DType.BF16:
            f16_raw = row_packer_f16.pack(*(_clamp_f16(v) for v in vals))
            return f16_bytes_to_bf16_bytes(f16_raw)
        if target_dtype == DType.F32:
            return row_packer_f32.pack(*vals)
        raise ValueError(f"unsupported float target dtype {target_dtype.name}")

    for batch in src.iter_row_batches_f32(t, _ROW_BATCH_SIZE):
        encoded_rows = [_encode_row(r) for r in batch]
        if target_layout == TensorLayout.SME2_PANEL64:
            for p0 in range(0, len(encoded_rows), SME2_PANEL_COLS):
                w.write(pack_sme2_panel64_f16_panel(encoded_rows[p0 : p0 + SME2_PANEL_COLS], k))
        else:
            for rb in encoded_rows:
                w.write(rb)
    w.zeros(blob_bytes - w.written)


def _stream_scaled_float_rows(
    src: _UnifiedSource,
    t: _SourceTensor,
    target_dtype: DType,
    target_layout: TensorLayout,
    blob_bytes: int,
    w: _BlobWriter,
    row_scale: tuple[Sequence[float], bool, int] | None,
    col_scale: Sequence[float] | None,
) -> None:
    """Stream float-passthrough rows with Dual-AWQ row/col scaling applied (ADR-0035).

    Used when an `up_proj` stays float (e.g. BF16 passthrough) while its paired
    `down_proj` is quantized: the raw byte passthrough shortcut must NOT be taken
    when a scale is present.
    """
    n_rows, k = t.shape
    row_packer_f16 = struct.Struct(f"<{k}e")
    row_packer_f32 = struct.Struct(f"<{k}f")

    def _encode_row(vals: list[float]) -> bytes:
        if target_dtype == DType.F16:
            return row_packer_f16.pack(*(_clamp_f16(v) for v in vals))
        if target_dtype == DType.BF16:
            # Round-to-nearest-even (RNE) to BF16 instead of truncating the
            # low 16 bits: add `0x7FFF + lsb(retained)` before shifting.
            # Inf/NaN bit patterns are passed through unmodified (no carry).
            f32_raw = row_packer_f32.pack(*vals)
            bits = struct.unpack(f"<{len(vals)}I", f32_raw)
            out = bytearray(len(vals) * 2)
            for idx_i, u in enumerate(bits):
                if ((u >> 23) & 0xFF) == 0xFF:
                    bf = ((u >> 16) | 0x0040) & 0xFFFF if (u & 0x7FFFFFFF) > 0x7F800000 else (u >> 16) & 0xFFFF
                else:
                    bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
                out[idx_i * 2] = bf & 0xFF
                out[idx_i * 2 + 1] = (bf >> 8) & 0xFF
            return bytes(out)
        if target_dtype == DType.F32:
            return row_packer_f32.pack(*vals)
        raise ValueError(f"unsupported scaled float target dtype {target_dtype.name}")

    row_off = 0
    for batch in src.iter_row_batches_f32(t, _ROW_BATCH_SIZE):
        if row_scale is not None:
            sc_v, fused_v, inter_v = row_scale
            batch = scale_up_rows_f32(
                batch, row_off, sc_v, is_fused_gate_up=fused_v, intermediate_size=inter_v
            )
        if col_scale is not None:
            batch = scale_down_rows_f32(batch, col_scale)
        row_off += len(batch)
        encoded_rows = [_encode_row(r) for r in batch]
        if target_layout == TensorLayout.SME2_PANEL64:
            for p0 in range(0, len(encoded_rows), SME2_PANEL_COLS):
                w.write(pack_sme2_panel64_f16_panel(encoded_rows[p0 : p0 + SME2_PANEL_COLS], k))
        else:
            for rb in encoded_rows:
                w.write(rb)
    w.zeros(blob_bytes - w.written)


def _load_heat_routing_probs(heat_profile_path: pathlib.Path) -> dict[tuple[int, int], float]:
    """Extract normalized per-layer expert routing weights `mean == 1.0` from W8 `heat.json`."""
    raw = json.loads(pathlib.Path(heat_profile_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError(f"unsupported heat profile {heat_profile_path} (expected schema_version == 1)")
    layers = raw.get("layers")
    if not isinstance(layers, list):
        raise ValueError(f"heat profile {heat_profile_path} missing 'layers'")

    weights: dict[tuple[int, int], float] = {}
    for item in layers:
        l_idx = int(item["layer"])
        probs = item.get("routing_prob") or item.get("frequencies")
        if isinstance(probs, list) and probs:
            vals = [max(0.0, float(x)) for x in probs]
            mean_v = sum(vals) / len(vals)
            denom = mean_v if mean_v > 0.0 else 1.0
            for e_idx, v in enumerate(vals):
                weights[(l_idx, e_idx)] = v / denom
            continue
        counts = item.get("counts")
        if isinstance(counts, list) and counts:
            vals = [max(0.0, float(x)) for x in counts]
            mean_v = sum(vals) / len(vals)
            denom = mean_v if mean_v > 0.0 else 1.0
            for e_idx, v in enumerate(vals):
                weights[(l_idx, e_idx)] = v / denom
            continue
        ranked = item.get("ranked_hot_to_cold")
        if isinstance(ranked, list) and ranked:
            n_e = len(ranked)
            for rank_pos, e_id in enumerate(ranked):
                # Smooth Zipf-like rank decay from ~2.0 (hottest) down to ~0.2 (coldest).
                score = 2.0 - 1.8 * (rank_pos / max(1, n_e - 1))
                weights[(l_idx, int(e_id))] = score
    return weights


def _load_heat_specialist_experts(heat_profile_path: pathlib.Path) -> set[tuple[int, int]]:
    """Extract niche-language `specialist_experts` `(layer, expert)` pairs from W8/W31 `heat.json`."""
    raw = json.loads(pathlib.Path(heat_profile_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError(f"unsupported heat profile {heat_profile_path} (expected schema_version == 1)")
    out: set[tuple[int, int]] = set()
    layers = raw.get("layers")
    if isinstance(layers, list):
        for item in layers:
            if not isinstance(item, dict) or "layer" not in item:
                continue
            l_idx = int(item["layer"])
            specs = item.get("specialist_experts")
            if isinstance(specs, list):
                for e_id in specs:
                    out.add((l_idx, int(e_id)))
    cov = raw.get("language_expert_coverage")
    if isinstance(cov, dict) and isinstance(cov.get("specialist_experts"), list):
        for pair in cov["specialist_experts"]:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                out.add((int(pair[0]), int(pair[1])))
            elif isinstance(pair, str) and ":" in pair:
                l_s, e_s = pair.split(":", 1)
                out.add((int(l_s), int(e_s)))
    return out


def _sample_row_indices(n_rows: int, max_samples: int) -> list[int]:
    if n_rows <= max_samples:
        return list(range(n_rows))
    step = n_rows / max_samples
    return [min(n_rows - 1, int(i * step)) for i in range(max_samples)]


def _analyze_q3_sample_fast(
    src: _UnifiedSource,
    t: _SourceTensor,
    *,
    sample_rows: int,
    use_rco: bool,
) -> tuple[float, float, dict[DType, float]] | None:
    """Fast O(groups) sampling path for already-quantized `q3_affine` tensors (bounded syscalls)."""
    if t.dtype != DType.Q3_AFFINE or t.group_size != 64 or len(t.shape) != 2 or not use_rco:
        return None
    n_rows, k = t.shape
    row_ids = _sample_row_indices(n_rows, sample_rows)
    groups_per_row = k // 64
    row_d = (k * 3) // 8

    # Collect only the sampled rows' packed bytes + scales/biases.
    d_chunks: list[bytes] = []
    s_vals: list[float] = []
    b_vals: list[float] = []
    if src._amf_reader is not None:
        m = t.amf_meta
        assert m is not None
        if m.layout != TensorLayout.ROW_MAJOR:
            return None
        fh = src._amf_reader._fh
        row_p = groups_per_row * 4
        if m.data_bytes <= 2 * 1024 * 1024:
            all_d = memoryview(_read_exact(fh, m.blob_offset, m.data_bytes))
            all_p = memoryview(_read_exact(fh, m.blob_offset + m.params_offset, m.params_bytes))
            for r in row_ids:
                d_chunks.append(bytes(all_d[r * row_d : (r + 1) * row_d]))
                pairs = struct.unpack_from(f"<{groups_per_row * 2}e", all_p, r * row_p)
                s_vals.extend(pairs[0::2])
                b_vals.extend(pairs[1::2])
        else:
            for r in row_ids:
                d_chunks.append(_read_exact(fh, m.blob_offset + r * row_d, row_d))
                p_raw = _read_exact(fh, m.blob_offset + m.params_offset + r * row_p, row_p)
                pairs = struct.unpack(f"<{groups_per_row * 2}e", p_raw)
                s_vals.extend(pairs[0::2])
                b_vals.extend(pairs[1::2])
    else:
        assert src._sf_readers is not None and t.sf_entry is not None
        e = t.sf_entry
        if e.scales is None or e.biases is None:
            return None
        d_fh = src._sf_readers.get(e.data.path)
        s_fh = src._sf_readers.get(e.scales.path)
        b_fh = src._sf_readers.get(e.biases.path)
        sb_elem = 2 if e.scales.dtype in ("F16", "BF16") else 4
        row_sb = groups_per_row * sb_elem
        if e.data.length <= 2 * 1024 * 1024:
            all_d = memoryview(_read_exact(d_fh, e.data.offset, e.data.length))
            all_s = _decode_sf_float_tuple(_read_exact(s_fh, e.scales.offset, e.scales.length), e.scales.dtype)
            all_b = _decode_sf_float_tuple(_read_exact(b_fh, e.biases.offset, e.biases.length), e.biases.dtype)
            for r in row_ids:
                d_chunks.append(bytes(all_d[r * row_d : (r + 1) * row_d]))
                g0 = r * groups_per_row
                s_vals.extend(all_s[g0 : g0 + groups_per_row])
                b_vals.extend(all_b[g0 : g0 + groups_per_row])
        else:
            for r in row_ids:
                d_chunks.append(_read_exact(d_fh, e.data.offset + r * row_d, row_d))
                s_vals.extend(_decode_sf_float_tuple(_read_exact(s_fh, e.scales.offset + r * row_sb, row_sb), e.scales.dtype))
                b_vals.extend(_decode_sf_float_tuple(_read_exact(b_fh, e.biases.offset + r * row_sb, row_sb), e.biases.dtype))

    # Pick up to 64 evenly-strided groups from the sampled rows.
    n_sampled_rows = len(row_ids)
    total_avail = n_sampled_rows * groups_per_row
    max_groups = 64
    stride = max(1, total_avail // max_groups)
    sel_d = bytearray()
    sel_s: list[float] = []
    sel_b: list[float] = []
    for g_idx in range(0, total_avail, stride):
        if len(sel_s) >= max_groups:
            break
        r_i = g_idx // groups_per_row
        g_in_r = g_idx % groups_per_row
        sel_d.extend(d_chunks[r_i][g_in_r * 24 : (g_in_r + 1) * 24])
        sel_s.append(s_vals[g_idx])
        sel_b.append(b_vals[g_idx])

    n_sel = len(sel_s)
    if n_sel == 0:
        return None

    # Compute exact variance / outlier_ratio over the selected groups via 8-bin SWAR histograms!
    _ensure_q3_to_q2_tables()
    lhist = _Q3_LUT12_HIST
    words = struct.unpack(f"<{n_sel * 6}I", sel_d)
    sum_w = 0.0
    sum_w2 = 0.0
    max_abs = 0.0
    for g in range(n_sel):
        wi = g * 6
        w0, w1, w2, w3, w4, w5 = words[wi], words[wi + 1], words[wi + 2], words[wi + 3], words[wi + 4], words[wi + 5]
        H = (
            lhist[w0 & 0xFFF]
            + lhist[(w0 >> 12) & 0xFFF]
            + lhist[(w0 >> 24) | ((w1 & 0xF) << 8)]
            + lhist[(w1 >> 4) & 0xFFF]
            + lhist[(w1 >> 16) & 0xFFF]
            + lhist[(w1 >> 28) | ((w2 & 0xFF) << 4)]
            + lhist[(w2 >> 8) & 0xFFF]
            + lhist[w2 >> 20]
            + lhist[w3 & 0xFFF]
            + lhist[(w3 >> 12) & 0xFFF]
            + lhist[(w3 >> 24) | ((w4 & 0xF) << 8)]
            + lhist[(w4 >> 4) & 0xFFF]
            + lhist[(w4 >> 16) & 0xFFF]
            + lhist[(w4 >> 28) | ((w5 & 0xFF) << 4)]
            + lhist[(w5 >> 8) & 0xFFF]
            + lhist[w5 >> 20]
        )
        s3 = sel_s[g]
        b3 = sel_b[g]
        for ki in range(8):
            hk = (H >> (8 * ki)) & 0xFF
            if hk:
                val = b3 + ki * s3
                sum_w += hk * val
                sum_w2 += hk * val * val
                av = abs(val)
                max_abs = max(max_abs, av)

    n_vals = n_sel * 64
    mean = sum_w / n_vals
    var = max(1e-12, sum_w2 / n_vals - mean * mean)
    rms = math.sqrt(sum_w2 / n_vals)
    outlier_ratio = max_abs / max(1e-8, rms)
    outlier_factor = 1.0 + 0.12 * max(0.0, outlier_ratio - 3.0)

    _, _, mse_q2 = quantize_q3_blob_to_q2_rco(sel_d, sel_s, sel_b, n_sel, 64, group_size=64, compute_mse=True)
    return var, outlier_factor, {DType.Q2_AFFINE: mse_q2, DType.Q3_AFFINE: 0.0}


def _analyze_tensor_sample(
    src: _UnifiedSource,
    t: _SourceTensor,
    *,
    cand_specs: Sequence[tuple[DType, int]],
    sample_rows: int,
    use_rco: bool,
    rco_iters: int,
    col_weights: Sequence[float] | None = None,
    dual_awq_capture: dict[str, object] | None = None,
) -> tuple[float, float, dict[tuple[DType, int], float]]:
    """Stream-sample a 2D tensor to estimate `(var, outlier_factor, mse_by_spec)`.

    When `dual_awq_capture` is a dict (Dual-AWQ `down_proj` candidates only),
    the first up-to-8 sampled rows are captured once as a flat f32
    `array('f')` (`dual_awq_capture["f32_flat"]`) here, so the later Dual-AWQ
    search reuses them instead of issuing redundant uncached shard reads.
    """
    quant_specs = [spec for spec in cand_specs if spec[0] in _QUANT_DTYPES]
    if (
        col_weights is None
        and use_rco
        and t.dtype == DType.Q3_AFFINE
        and t.group_size == 64
        and quant_specs
        and set(quant_specs).issubset({(DType.Q2_AFFINE, 64), (DType.Q3_AFFINE, 64)})
    ):
        fast = _analyze_q3_sample_fast(src, t, sample_rows=sample_rows, use_rco=use_rco)
        if fast is not None:
            var_f, out_f, mse_map = fast
            return var_f, out_f, {(dt, 64): mse_map[dt] for dt, _ in quant_specs if dt in mse_map}
    n_rows, k = t.shape
    row_ids = _sample_row_indices(n_rows, sample_rows)
    native_lib = _load_native_rco_lib()
    can_fp8_fast = (
        native_lib is not None
        and getattr(native_lib, "ami_sdk_dequant_fp8_block_rows_f32", None) is not None
        and src.can_stream_raw_fp8_block_rows(t)
    )
    if native_lib is not None and (src.can_stream_raw_float_rows(t) or can_fp8_fast):
        if can_fp8_fast:
            raw_rows: bytes | bytearray = src.read_raw_fp8_block_rows_f32(t, row_ids)
            src_dtype_code = _NATIVE_DTYPE_F32
        else:
            raw_rows, src_dtype_code = src.read_raw_float_rows(t, row_ids)
        elem_b = 4 if src_dtype_code == _NATIVE_DTYPE_F32 else 2
        n_sampled_rows = len(row_ids)
        n_vals = n_sampled_rows * k
        sum_w, sum_w2, max_abs = _raw_float_stats_fast(raw_rows, src_dtype_code, n_vals)
        mean = sum_w / max(1, n_vals)
        var = max(1e-12, sum_w2 / max(1, n_vals) - mean * mean)
        rms = math.sqrt(sum_w2 / max(1, n_vals))
        outlier_ratio = max_abs / max(1e-8, rms)

        raw_mv = memoryview(raw_rows)
        row_b = k * elem_b
        if dual_awq_capture is not None and n_sampled_rows > 0:
            cap_rows = min(8, n_sampled_rows)
            cap_f32 = _widen_raw_float_batch_to_f32(
                raw_mv[: cap_rows * row_b],
                src_dtype_code,
                cap_rows * k,
                _load_accelerate_lib(),
            )
            cap_flat = array.array("f")
            cap_flat.frombytes(bytes(cap_f32))
            dual_awq_capture["f32_flat"] = cap_flat
            dual_awq_capture["n_rows"] = cap_rows
            dual_awq_capture["k"] = k
        max_groups = 64
        has_cw = col_weights is not None and len(col_weights) == k
        sampled_raw_by_gs: dict[int, tuple[bytes, ctypes.Array[ctypes.c_float] | None, int]] = {}

        def _get_sampled_raw_groups(gs: int) -> tuple[bytes, ctypes.Array[ctypes.c_float] | None, int]:
            cached_raw = sampled_raw_by_gs.get(gs)
            if cached_raw is not None:
                return cached_raw
            groups_per_row = k // gs
            total_avail = n_sampled_rows * groups_per_row
            if total_avail <= 0:
                res_empty: tuple[bytes, ctypes.Array[ctypes.c_float] | None, int] = (b"", None, 0)
                sampled_raw_by_gs[gs] = res_empty
                return res_empty
            stride = max(1, total_avail // max_groups)
            m_cnt = min(max_groups, (total_avail + stride - 1) // stride)
            grp_b = gs * elem_b
            s_buf = bytearray(m_cnt * grp_b)
            cw_flat: list[float] | None = [] if has_cw else None
            for idx_m in range(m_cnt):
                r_i, g_i = divmod(idx_m * stride, groups_per_row)
                off = r_i * row_b + g_i * grp_b
                s_buf[idx_m * grp_b : (idx_m + 1) * grp_b] = raw_mv[off : off + grp_b]
                if cw_flat is not None and col_weights is not None:
                    cw_flat.extend(col_weights[g_i * gs : (g_i + 1) * gs])
            cw_c = _pack_col_weights_c_f32(cw_flat, m_cnt * gs) if cw_flat is not None else None
            res = (bytes(s_buf), cw_c, m_cnt)
            sampled_raw_by_gs[gs] = res
            return res

        mse_by_spec_fast: dict[tuple[DType, int], float] = {}
        for dt, gs in quant_specs:
            if t.dtype == dt and (t.group_size or gs) == gs:
                mse_by_spec_fast[(dt, gs)] = 0.0
                continue
            bits = _DTYPE_BITS_RANK[dt]
            s_bytes, s_cw_c, m_cnt = _get_sampled_raw_groups(gs)
            if m_cnt == 0:
                mse_by_spec_fast[(dt, gs)] = 0.0
                continue
            _, _, m_mean = quantize_raw_rows_affine_native(
                s_bytes,
                src_dtype_code,
                1,
                m_cnt * gs,
                bits,
                gs,
                use_rco,
                rco_iters,
                s_cw_c,
                1,
            )
            mse_by_spec_fast[(dt, gs)] = m_mean

        outlier_factor = 1.0 + 0.12 * max(0.0, outlier_ratio - 3.0)
        return var, outlier_factor, mse_by_spec_fast

    rows = src.read_rows_f32(t, row_ids)
    if dual_awq_capture is not None and rows:
        cap_rows_py = rows[:8]
        capture_flat = array.array("f", itertools.chain.from_iterable(cap_rows_py))
        dual_awq_capture["f32_flat"] = capture_flat
        dual_awq_capture["n_rows"] = len(cap_rows_py)
        dual_awq_capture["k"] = k

    n_vals = 0
    sum_w = 0.0
    sum_w2 = 0.0
    max_abs = 0.0
    for row in rows:
        n_vals += len(row)
        sum_w += math.fsum(row)
        sum_w2 += math.sumprod(row, row)
        r_max = max(abs(min(row)), abs(max(row)))
        max_abs = max(max_abs, r_max)

    mean = sum_w / max(1, n_vals)
    var = max(1e-12, sum_w2 / max(1, n_vals) - mean * mean)
    rms = math.sqrt(sum_w2 / max(1, n_vals))
    outlier_ratio = max_abs / max(1e-8, rms)

    sampled_by_gs: dict[int, tuple[list[list[float]], list[Sequence[float]] | None]] = {}
    max_groups = 64

    def _get_sampled_groups(gs: int) -> tuple[list[list[float]], list[Sequence[float]] | None]:
        cached = sampled_by_gs.get(gs)
        if cached is not None:
            return cached
        groups_per_row = k // gs
        s_grps: list[list[float]] = []
        s_wts: list[Sequence[float]] | None = [] if (col_weights is not None and len(col_weights) == k) else None
        total_avail = len(rows) * groups_per_row
        stride = max(1, total_avail // max_groups)
        g_counter = 0
        for row in rows:
            for g in range(groups_per_row):
                if g_counter % stride == 0 and len(s_grps) < max_groups:
                    s_grps.append(row[g * gs : (g + 1) * gs])
                    if s_wts is not None and col_weights is not None:
                        s_wts.append(col_weights[g * gs : (g + 1) * gs])
                g_counter += 1
        sampled_by_gs[gs] = (s_grps, s_wts)
        return s_grps, s_wts

    mse_by_spec: dict[tuple[DType, int], float] = {}
    for dt, gs in quant_specs:
        if t.dtype == dt and (t.group_size or gs) == gs:
            mse_by_spec[(dt, gs)] = 0.0
            continue
        bits = _DTYPE_BITS_RANK[dt]
        s_grps, s_wts = _get_sampled_groups(gs)
        if native_lib is not None and s_grps:
            m_cnt = len(s_grps)
            f32_bytes = array.array("f", itertools.chain.from_iterable(s_grps)).tobytes()
            cw_flat_dec = list(itertools.chain.from_iterable(s_wts)) if s_wts is not None else None
            _, _, m_mean = quantize_raw_rows_affine_native(
                f32_bytes,
                _NATIVE_DTYPE_F32,
                1,
                m_cnt * gs,
                bits,
                gs,
                use_rco,
                rco_iters,
                cw_flat_dec,
                1,
            )
            mse_by_spec[(dt, gs)] = m_mean
            continue
        m_sum = 0.0
        qmax = (1 << bits) - 1
        for idx_g, grp in enumerate(s_grps):
            gw = s_wts[idx_g] if s_wts is not None else None
            if use_rco:
                _, _, _, m_val = quantize_group_rco(grp, bits, iters=rco_iters, weights=gw)
            else:
                s_mm, b_mm, _, m_val = quantize_group_minmax(grp, bits)
                if gw is not None:
                    w_norm = _normalize_group_weights(gw, gs)
                    if w_norm is not None:
                        _, m_val, _, _, _ = _eval_group_with_sb_weighted(grp, w_norm, s_mm, b_mm, qmax)
            m_sum += m_val
        mse_by_spec[(dt, gs)] = m_sum / max(1, len(s_grps))

    # Outlier multiplier boosts heavy-tailed tensors (activation-sensitive channels).
    outlier_factor = 1.0 + 0.12 * max(0.0, outlier_ratio - 3.0)
    return var, outlier_factor, mse_by_spec


def _output_name_for_tensor(src_name: str, target_dtype: DType, existing_names: set[str]) -> str:
    """Normalize `.weight` suffix when newly quantizing a float tensor (matching MLX AMF naming)."""
    if target_dtype in _QUANT_DTYPES and src_name.endswith(".weight"):
        cand = src_name[:-7]
        if cand and cand not in existing_names:
            return cand
    return src_name


def _read_tensor_f32_scaled(
    src: _UnifiedSource,
    t: _SourceTensor,
    *,
    row_scale: tuple[Sequence[float], bool, int] | None = None,
    col_scale: Sequence[float] | None = None,
) -> array.array:
    """Load a whole 2D tensor as flat f32, applying Dual-AWQ row/col scales.

    Uses the raw-float streaming + vDSP scaling fast path when available
    (zero per-element Python floats); falls back to decoded row batches.
    """
    _n_rows, k = t.shape
    out = array.array("f")
    accel = _load_accelerate_lib()
    if src.can_stream_raw_float_rows(t):
        f32_row_b = max(1, k * 4)
        raw_cap = max(SME2_PANEL_COLS, min(_NATIVE_ROW_BATCH_MAX, _NATIVE_BATCH_MAX_BYTES // f32_row_b))
        batch_rows = max(SME2_PANEL_COLS, (raw_cap // SME2_PANEL_COLS) * SME2_PANEL_COLS)
        col_seg_c = _pack_col_weights_c_f32(list(col_scale), k) if col_scale is not None else None
        col_seg_addr = ctypes.addressof(col_seg_c) if col_seg_c is not None else 0
        row_off = 0
        for raw_batch, src_dtype_code, cnt in src.iter_raw_float_row_batches(t, batch_rows):
            f32_ba = _widen_raw_float_batch_to_f32(raw_batch, src_dtype_code, cnt * k, accel)
            if cnt > 0 and (row_scale is not None or col_scale is not None):
                if accel is not None and _accel_has_vdsp_scalers(accel):
                    buf_c = (ctypes.c_char * (cnt * k * 4)).from_buffer(f32_ba)
                    buf_addr = ctypes.addressof(buf_c)
                    if col_seg_c is not None:
                        _apply_col_scale_vdsp(buf_addr, cnt, k, col_seg_addr, accel)
                    if row_scale is not None:
                        _apply_row_scale_vdsp(
                            buf_addr, cnt, k, row_off, list(row_scale[0]),
                            is_fused_gate_up=bool(row_scale[1]),
                            intermediate_size=int(row_scale[2]),
                            accel=accel,
                        )
                else:
                    flat = array.array("f")
                    flat.frombytes(bytes(f32_ba))
                    rows_py = [list(flat[i * k:(i + 1) * k]) for i in range(cnt)]
                    if row_scale is not None:
                        rows_py = scale_up_rows_f32(
                            rows_py, row_off, list(row_scale[0]),
                            is_fused_gate_up=bool(row_scale[1]),
                            intermediate_size=int(row_scale[2]),
                        )
                    if col_scale is not None:
                        rows_py = scale_down_rows_f32(rows_py, list(col_scale))
                    f32_ba = bytearray(
                        array.array("f", itertools.chain.from_iterable(rows_py)).tobytes()
                    )
            out.frombytes(bytes(f32_ba))
            row_off += cnt
        return out
    row_off = 0
    for batch in src.iter_row_batches_f32(t, _ROW_BATCH_SIZE):
        if row_scale is not None:
            batch = scale_up_rows_f32(
                batch, row_off, list(row_scale[0]),
                is_fused_gate_up=bool(row_scale[1]),
                intermediate_size=int(row_scale[2]),
            )
        if col_scale is not None:
            batch = scale_down_rows_f32(batch, list(col_scale))
        row_off += len(batch)
        out.frombytes(array.array("f", itertools.chain.from_iterable(batch)).tobytes())
    return out


def _stream_quantize_tensor(
    src: _UnifiedSource,
    t: _SourceTensor,
    *,
    target_dtype: DType,
    target_layout: TensorLayout,
    target_param_kind: QuantParamKind = QuantParamKind.AFFINE_SCALE_BIAS,
    group_size: int,
    blob_bytes: int,
    use_rco: bool,
    rco_iters: int,
    lloyd_iters: int = 10,
    col_weights: Sequence[float] | None = None,
    w: _BlobWriter,
    pool: concurrent.futures.ProcessPoolExecutor | None,
    workers: int | None = None,
    row_scale: tuple[Sequence[float], bool, int] | None = None,
    col_scale: Sequence[float] | None = None,
    rounding_mode: str = "rco",
    hessian_ctx: tuple[HessianEntry, array.array, array.array | None] | None = None,
    hessian_stats: dict[str, float] | None = None,
) -> float:
    """Stream-quantize a 2D tensor into `row_major`, affine `sme2_panel64`, or `lut16_codebook` `sme2_panel64`.

    When `row_scale`/`col_scale` are present (Dual-AWQ, ADR-0035), batches are
    decoded to f32, scaled (`up` rows divided by `s_j`, `down` columns multiplied
    by `s_j`), and fed directly into the native/Python affine quantizer.
    """
    n_rows, k = t.shape
    bits = _DTYPE_BITS_RANK[target_dtype]
    groups = k // group_size
    row_data_bytes = (k * bits) // 8
    row_param_bytes = groups * 4

    # Hessian-aware offline rounding (Spike S11 / #33, ADR-0035): only for
    # row-major q3/q4 affine targets with a resolved canonical Hessian and
    # never for HC projections.  Loads the (Dual-AWQ-scaled) float matrix,
    # runs GPTQ / SignRound monotonically against the RCO baseline, and
    # writes standard qweight -> 64B pad -> scale_bias -> 16KiB pad blobs.
    if (
        hessian_ctx is not None
        and rounding_mode != "rco"
        and target_layout == TensorLayout.ROW_MAJOR
        and target_param_kind == QuantParamKind.AFFINE_SCALE_BIAS
        and target_dtype in (DType.Q3_AFFINE, DType.Q4_AFFINE)
        and not is_dual_awq_excluded_tensor(t.name)
        and len(t.shape) == 2
    ):
        h_entry, h_sym, hinv_upper = hessian_ctx
        if h_entry.dim != k:
            raise ValueError(
                f"Hessian dim {h_entry.dim} != tensor cols {k} for {t.name}; refusing Hessian rounding"
            )
        w_f32_h = _read_tensor_f32_scaled(src, t, row_scale=row_scale, col_scale=col_scale)
        if rounding_mode == "gptq":
            if hinv_upper is None:
                raise ValueError("gptq rounding requires a cached Hinv Cholesky factor")
            q_h, p_h, base_loss_h, final_loss_h = quantize_matrix_gptq(
                w_f32_h, n_rows, k, bits, group_size, h_sym, hinv_upper,
                use_rco=use_rco, rco_iters=rco_iters, col_weights=col_weights,
            )
        elif rounding_mode == "signround":
            q_h, p_h, base_loss_h, final_loss_h = quantize_matrix_signround(
                w_f32_h, n_rows, k, bits, group_size, h_sym,
                use_rco=use_rco, rco_iters=rco_iters, col_weights=col_weights,
            )
        elif rounding_mode == "gptq+signround":
            if hinv_upper is None:
                raise ValueError("gptq+signround rounding requires a cached Hinv Cholesky factor")
            q1_h, p1_h, base_loss_h, _gptq_loss_h = quantize_matrix_gptq(
                w_f32_h, n_rows, k, bits, group_size, h_sym, hinv_upper,
                use_rco=use_rco, rco_iters=rco_iters, col_weights=col_weights,
            )
            q_h, p_h, _sr_init_h, final_loss_h = quantize_matrix_signround(
                w_f32_h, n_rows, k, bits, group_size, h_sym,
                use_rco=use_rco, rco_iters=rco_iters, col_weights=col_weights,
                init_q_bytes=q1_h, init_p_bytes=p1_h,
            )
        else:
            raise ValueError(f"rounding_mode must be one of {ROUNDING_MODES}, got {rounding_mode!r}")
        data_bytes_h, params_offset_h, params_bytes_h = _effective_payload_bytes(
            target_dtype, (n_rows, k), group_size
        )
        w.write(q_h)
        if w.written != data_bytes_h:
            raise AssertionError(f"wrote {w.written} qweight bytes for {t.name}, expected {data_bytes_h}")
        w.zeros(params_offset_h - data_bytes_h)
        w.write(p_h)
        if w.written != params_offset_h + params_bytes_h:
            raise AssertionError(
                f"wrote {w.written} payload bytes for {t.name}, expected {params_offset_h + params_bytes_h}"
            )
        w.zeros(blob_bytes - w.written)
        if hessian_stats is not None:
            hessian_stats["tensors_quantized"] = hessian_stats.get("tensors_quantized", 0.0) + 1.0
            if base_loss_h > 0.0 and math.isfinite(base_loss_h) and math.isfinite(final_loss_h):
                hessian_stats["loss_ratio_sum"] = hessian_stats.get("loss_ratio_sum", 0.0) + (final_loss_h / base_loss_h)
                hessian_stats["loss_ratio_count"] = hessian_stats.get("loss_ratio_count", 0.0) + 1.0
        what_h = dequantize_qp_to_f32(q_h, p_h, n_rows, k, bits, group_size)
        return compute_mean_squared_error(w_f32_h, what_h)

    # LUT16 ZT0 codebook path (`QuantParamKind.LUT16_CODEBOOK`, `reserved0 == 0x0101`).
    if target_layout == TensorLayout.SME2_PANEL64 and target_param_kind == QuantParamKind.LUT16_CODEBOOK:
        if target_dtype not in _SME2_QUANT_DTYPES or group_size != SME2_GROUP_K:
            raise ValueError(
                f"lut16_sme2 requires dtype in {_SME2_QUANT_DTYPES} and group_size={SME2_GROUP_K}, "
                f"got {target_dtype.name} group_size={group_size}"
            )
        mse_acc = 0.0
        n_batches = 0

        def _scale_batch(batch: list[list[float]], row_off: int) -> list[list[float]]:
            if row_scale is not None:
                sc_v, fused_v, inter_v = row_scale
                batch = scale_up_rows_f32(
                    batch, row_off, sc_v, is_fused_gate_up=fused_v, intermediate_size=inter_v
                )
            if col_scale is not None:
                batch = scale_down_rows_f32(batch, col_scale)
            return batch

        if pool is None or n_rows < _ROW_BATCH_SIZE * 2 or row_scale is not None or col_scale is not None:
            lut_row_off = 0
            for batch in src.iter_row_batches_f32(t, _ROW_BATCH_SIZE):
                batch = _scale_batch(batch, lut_row_off)
                lut_row_off += len(batch)
                chunk, mse_b = _lut16_batch_worker_task((batch, bits, lloyd_iters, 2))
                w.write(chunk)
                mse_acc += mse_b
                n_batches += 1
        else:
            max_inflight = max(2, (os.cpu_count() or 4))
            pending_lut: deque[concurrent.futures.Future[tuple[bytes, float]]] = deque()
            for batch in src.iter_row_batches_f32(t, _ROW_BATCH_SIZE):
                pending_lut.append(pool.submit(_lut16_batch_worker_task, (batch, bits, lloyd_iters, 2)))
                if len(pending_lut) >= max_inflight:
                    chunk, mse_b = pending_lut.popleft().result()
                    w.write(chunk)
                    mse_acc += mse_b
                    n_batches += 1
            while pending_lut:
                chunk, mse_b = pending_lut.popleft().result()
                w.write(chunk)
                mse_acc += mse_b
                n_batches += 1
        expected_data = sme2_panel64_data_bytes(target_dtype, n_rows, k, group_size)
        if w.written != expected_data:
            raise AssertionError(f"wrote {w.written} LUT16 bytes for {t.name}, expected {expected_data}")
        w.zeros(blob_bytes - w.written)
        return mse_acc / max(1, n_batches)

    # Fast exact SWAR 8-bin OLS RCO path for `q3_affine -> q2_affine` when unweighted & g=64.
    if (
        col_weights is None
        and row_scale is None
        and col_scale is None
        and t.dtype == DType.Q3_AFFINE
        and target_dtype == DType.Q2_AFFINE
        and use_rco
        and group_size == 64
        and n_rows * k <= 8_000_000
    ):
        raw_slices = src.read_q3_raw_slices(t)
        if raw_slices is not None:
            d_raw, sp_raw, b_raw, fmt = raw_slices
            qb, pb, mse_fast = _q3_to_q2_worker_task((d_raw, sp_raw, b_raw, fmt, n_rows, k, True))
            if target_layout == TensorLayout.SME2_PANEL64:
                d_mv = memoryview(qb)
                p_mv = memoryview(pb)
                for p0 in range(0, n_rows, SME2_PANEL_COLS):
                    cnt = min(SME2_PANEL_COLS, n_rows - p0)
                    d_rows = [d_mv[(p0 + c) * row_data_bytes : (p0 + c + 1) * row_data_bytes] for c in range(cnt)]
                    p_rows = [p_mv[(p0 + c) * row_param_bytes : (p0 + c + 1) * row_param_bytes] for c in range(cnt)]
                    w.write(pack_sme2_panel64_q2_from_mlx_panel(d_rows, p_rows, k))
                w.zeros(blob_bytes - w.written)
                return mse_fast
            data_bytes, params_offset, params_bytes = _effective_payload_bytes(target_dtype, (n_rows, k), group_size)
            w.write(qb)
            if w.written != data_bytes:
                raise AssertionError(f"wrote {w.written} qweight bytes for {t.name}, expected {data_bytes}")
            w.zeros(params_offset - data_bytes)
            w.write(pb)
            if w.written != params_offset + params_bytes:
                raise AssertionError(f"wrote {w.written} payload bytes for {t.name}, expected {params_offset + params_bytes}")
            w.zeros(blob_bytes - w.written)
            return mse_fast

    col_w_list = list(col_weights) if col_weights is not None else None
    native_lib = _load_native_rco_lib()

    def _iter_quantized_batches() -> Iterator[tuple[bytes, bytes, float]]:
        if row_scale is not None or col_scale is not None:
            # Fast C/Accelerate write path (Dual-AWQ): stream raw float batches
            # with zero per-element Python floats, widen BF16/F16/F32 into a
            # contiguous f32 bytearray, scale in place with vDSP (col: vmul per
            # row; row: vsmul per row), and feed the buffer straight into the
            # native quantizer. Falls back to the Python scaled loop below only
            # when the native lib or Accelerate vDSP is unavailable.
            accel_fast = _load_accelerate_lib()
            if (
                native_lib is not None
                and _accel_has_vdsp_scalers(accel_fast)
                and src.can_stream_raw_float_rows(t)
            ):
                assert accel_fast is not None
                cw_c_fast = _pack_col_weights_c_f32(col_w_list, k)
                native_threads_fast = max(1, workers or os.cpu_count() or 4)
                f32_row_b = max(1, k * 4)
                raw_cap_fast = max(
                    SME2_PANEL_COLS,
                    min(_NATIVE_ROW_BATCH_MAX, _NATIVE_BATCH_MAX_BYTES // f32_row_b),
                )
                native_batch_rows_fast = max(
                    SME2_PANEL_COLS,
                    (raw_cap_fast // SME2_PANEL_COLS) * SME2_PANEL_COLS,
                )
                col_seg_c = _pack_col_weights_c_f32(list(col_scale), k) if col_scale is not None else None
                col_seg_addr = ctypes.addressof(col_seg_c) if col_seg_c is not None else 0
                if row_scale is not None:
                    row_scales_fast = [float(s) for s in row_scale[0]]
                    row_fused_fast = bool(row_scale[1])
                    row_inter_fast = int(row_scale[2])
                else:
                    row_scales_fast = []
                    row_fused_fast = False
                    row_inter_fast = 0
                fast_row_off = 0
                for raw_batch, src_dtype_code, cnt in src.iter_raw_float_row_batches(
                    t, native_batch_rows_fast
                ):
                    f32_ba = _widen_raw_float_batch_to_f32(
                        raw_batch, src_dtype_code, cnt * k, accel_fast
                    )
                    if cnt > 0:
                        buf_c = (ctypes.c_char * (cnt * k * 4)).from_buffer(f32_ba)
                        buf_addr = ctypes.addressof(buf_c)
                        if col_seg_c is not None:
                            _apply_col_scale_vdsp(buf_addr, cnt, k, col_seg_addr, accel_fast)
                        if row_scale is not None:
                            _apply_row_scale_vdsp(
                                buf_addr,
                                cnt,
                                k,
                                fast_row_off,
                                row_scales_fast,
                                is_fused_gate_up=row_fused_fast,
                                intermediate_size=row_inter_fast,
                                accel=accel_fast,
                            )
                    yield quantize_raw_rows_affine_native(
                        f32_ba,
                        _NATIVE_DTYPE_F32,
                        cnt,
                        k,
                        bits,
                        group_size,
                        use_rco,
                        rco_iters,
                        cw_c_fast,
                        native_threads_fast,
                    )
                    fast_row_off += cnt
                return
            # Dual-AWQ scaled path: decode f32 batches, apply row/col scales, then
            # quantize directly (native when available, else Python RCO fallback).
            scaled_row_off = 0
            for batch in src.iter_row_batches_f32(t, _ROW_BATCH_SIZE):
                if row_scale is not None:
                    sc_v, fused_v, inter_v = row_scale
                    batch = scale_up_rows_f32(
                        batch, scaled_row_off, sc_v,
                        is_fused_gate_up=fused_v, intermediate_size=inter_v,
                    )
                if col_scale is not None:
                    batch = scale_down_rows_f32(batch, col_scale)
                scaled_row_off += len(batch)
                if native_lib is not None:
                    f32_bytes = array.array("f", itertools.chain.from_iterable(batch)).tobytes()
                    cw_c = _pack_col_weights_c_f32(col_w_list, k)
                    yield quantize_raw_rows_affine_native(
                        f32_bytes,
                        _NATIVE_DTYPE_F32,
                        len(batch),
                        k,
                        bits,
                        group_size,
                        use_rco,
                        rco_iters,
                        cw_c,
                        max(1, workers or os.cpu_count() or 4),
                    )
                else:
                    qb_s, pb_s, mse_s, _ = quantize_rows_affine(
                        batch,
                        bits,
                        group_size=group_size,
                        use_rco=use_rco,
                        rco_iters=rco_iters,
                        col_weights=col_w_list,
                    )
                    yield qb_s, pb_s, mse_s
            return

        if native_lib is not None:
            native_threads = max(1, workers or os.cpu_count() or 4)
            cw_c = _pack_col_weights_c_f32(col_w_list, k)
            if src.can_stream_raw_float_rows(t):
                elem_b = 4 if t.dtype == DType.F32 else 2
                row_b = max(1, k * elem_b)
                raw_cap = max(SME2_PANEL_COLS, min(_NATIVE_ROW_BATCH_MAX, _NATIVE_BATCH_MAX_BYTES // row_b))
                native_batch_rows = max(SME2_PANEL_COLS, (raw_cap // SME2_PANEL_COLS) * SME2_PANEL_COLS)
                for raw_batch, src_dtype_code, cnt in src.iter_raw_float_row_batches(t, native_batch_rows):
                    yield quantize_raw_rows_affine_native(
                        raw_batch,
                        src_dtype_code,
                        cnt,
                        k,
                        bits,
                        group_size,
                        use_rco,
                        rco_iters,
                        cw_c,
                        native_threads,
                    )
                return

            if getattr(native_lib, "ami_sdk_dequant_nvfp4_rows_f32", None) is not None and src.can_stream_raw_nvfp4_rows(t):
                raw_cap = max(SME2_PANEL_COLS, min(_NATIVE_ROW_BATCH_MAX, _NATIVE_BATCH_MAX_BYTES // max(1, k * 4)))
                nv_batch_rows = max(SME2_PANEL_COLS, (raw_cap // SME2_PANEL_COLS) * SME2_PANEL_COLS)
                for d_raw, s_raw, outer_val, cnt in src.iter_raw_nvfp4_row_batches(t, nv_batch_rows):
                    f32_buf = dequant_nvfp4_rows_f32_native(d_raw, s_raw, outer_val, cnt, k)
                    yield quantize_raw_rows_affine_native(
                        f32_buf,
                        _NATIVE_DTYPE_F32,
                        cnt,
                        k,
                        bits,
                        group_size,
                        use_rco,
                        rco_iters,
                        cw_c,
                        native_threads,
                    )
                return

            if getattr(native_lib, "ami_sdk_dequant_fp8_block_rows_f32", None) is not None and src.can_stream_raw_fp8_block_rows(t):
                raw_cap = max(SME2_PANEL_COLS, min(_NATIVE_ROW_BATCH_MAX, _NATIVE_BATCH_MAX_BYTES // max(1, k * 4)))
                fp8_batch_rows = max(SME2_PANEL_COLS, (raw_cap // SME2_PANEL_COLS) * SME2_PANEL_COLS)
                for d_raw, scales_c, r0, cnt in src.iter_raw_fp8_block_row_batches(t, fp8_batch_rows):
                    f32_buf = dequant_fp8_block_rows_f32_native(
                        d_raw, scales_c, row_start=r0, n_rows=cnt, total_rows=n_rows, k=k
                    )
                    yield quantize_raw_rows_affine_native(
                        f32_buf,
                        _NATIVE_DTYPE_F32,
                        cnt,
                        k,
                        bits,
                        group_size,
                        use_rco,
                        rco_iters,
                        cw_c,
                        native_threads,
                    )
                return

            dec_cap = max(SME2_PANEL_COLS, min(512, _NATIVE_BATCH_MAX_BYTES // max(1, k * 4)))
            dec_batch_rows = max(SME2_PANEL_COLS, (dec_cap // SME2_PANEL_COLS) * SME2_PANEL_COLS)
            for batch in src.iter_row_batches_f32(t, dec_batch_rows):
                f32_bytes = array.array("f", itertools.chain.from_iterable(batch)).tobytes()
                yield quantize_raw_rows_affine_native(
                    f32_bytes,
                    _NATIVE_DTYPE_F32,
                    len(batch),
                    k,
                    bits,
                    group_size,
                    use_rco,
                    rco_iters,
                    cw_c,
                    native_threads,
                )
            return

        if pool is None or n_rows < _ROW_BATCH_SIZE * 2:
            for batch in src.iter_row_batches_f32(t, _ROW_BATCH_SIZE):
                qb, pb, mse, _ = quantize_rows_affine(
                    batch,
                    bits,
                    group_size=group_size,
                    use_rco=use_rco,
                    rco_iters=rco_iters,
                    col_weights=col_w_list,
                )
                yield qb, pb, mse
            return

        # Bounded in-flight futures to keep host RSS constant even on multi-GB tensors.
        max_inflight = max(2, (os.cpu_count() or 4))
        pending: list[concurrent.futures.Future[tuple[bytes, bytes, float]]] = []
        for batch in src.iter_row_batches_f32(t, _ROW_BATCH_SIZE):
            pending.append(
                pool.submit(_quantize_worker_task, (batch, bits, group_size, use_rco, rco_iters, col_w_list))
            )
            if len(pending) >= max_inflight:
                yield pending.pop(0).result()
        for fut in pending:
            yield fut.result()

    if target_layout == TensorLayout.SME2_PANEL64:
        if target_dtype == DType.Q4_AFFINE:
            packer = pack_sme2_panel64_q4_panel
        elif target_dtype == DType.Q3_AFFINE:
            packer = pack_sme2_panel64_q3_panel
        else:
            packer = pack_sme2_panel64_q2_from_mlx_panel
        mse_row_sum = 0.0
        rows_seen = 0
        for qb, pb, mse in _iter_quantized_batches():
            b_rows = len(qb) // row_data_bytes
            mse_row_sum += mse * b_rows
            rows_seen += b_rows
            d_mv = memoryview(qb)
            p_mv = memoryview(pb)
            for p0 in range(0, b_rows, SME2_PANEL_COLS):
                cnt = min(SME2_PANEL_COLS, b_rows - p0)
                d_rows = [d_mv[(p0 + c) * row_data_bytes : (p0 + c + 1) * row_data_bytes] for c in range(cnt)]
                p_rows = [p_mv[(p0 + c) * row_param_bytes : (p0 + c + 1) * row_param_bytes] for c in range(cnt)]
                w.write(packer(d_rows, p_rows, k))
        w.zeros(blob_bytes - w.written)
        return mse_row_sum / max(1, rows_seen)

    # ROW_MAJOR layout: `qweight` (`data_bytes`) -> 64 B pad -> `scale_bias` (`params_bytes`) -> 16 KiB pad.
    # Buffer only `params_bytes` (~4 B per 64 weights = 6.25% of float size, e.g. <= 10 MiB for 151936x1024).
    data_bytes, params_offset, params_bytes = _effective_payload_bytes(target_dtype, (n_rows, k), group_size)
    params_chunks: list[bytes] = []
    mse_row_sum = 0.0
    rows_seen = 0
    for qb, pb, mse in _iter_quantized_batches():
        b_rows = len(qb) // row_data_bytes
        w.write(qb)
        params_chunks.append(pb)
        mse_row_sum += mse * b_rows
        rows_seen += b_rows
    if w.written != data_bytes:
        raise AssertionError(f"wrote {w.written} qweight bytes for {t.name}, expected {data_bytes}")
    w.zeros(params_offset - data_bytes)
    for pb in params_chunks:
        w.write(pb)
    if w.written != params_offset + params_bytes:
        raise AssertionError(f"wrote {w.written} payload bytes for {t.name}, expected {params_offset + params_bytes}")
    w.zeros(blob_bytes - w.written)
    return mse_row_sum / max(1, rows_seen)


@dataclass(frozen=True)
class GsqConvertReport:
    input_path: pathlib.Path
    output_path: pathlib.Path
    model_id: str
    target_bits: float
    effective_bits: float
    use_rco: bool
    allocation: GsqAllocationReport
    metas: list[PackedTensorMeta]
    mean_quant_mse: float
    lut16_sme2: bool = False
    lut16_tensor_count: int = 0
    dual_awq: bool = False
    dual_awq_pairs: int = 0
    dual_awq_scaled_pairs: int = 0
    dual_awq_clamp: tuple[float, float] = (DUAL_AWQ_CLAMP_MIN, DUAL_AWQ_CLAMP_MAX)
    rounding_mode: str = "rco"
    hessian_tensors_quantized: int = 0
    mean_hessian_loss_ratio: float = 1.0

    def to_manifest_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "input": str(self.input_path),
            "output": str(self.output_path),
            "model_id": self.model_id,
            "quant_profile": "gsq-rco" if self.use_rco else "gsq-minmax",
            "lut16_sme2": self.lut16_sme2,
            "lut16_tensor_count": self.lut16_tensor_count,
            "dual_awq": self.dual_awq,
            "dual_awq_pairs": self.dual_awq_pairs,
            "dual_awq_scaled_pairs": self.dual_awq_scaled_pairs,
            "dual_awq_clamp": [float(self.dual_awq_clamp[0]), float(self.dual_awq_clamp[1])],
            "rounding_mode": self.rounding_mode,
            "hessian_tensors_quantized": int(self.hessian_tensors_quantized),
            "mean_hessian_loss_ratio": float(self.mean_hessian_loss_ratio),
            "target_bits": self.target_bits,
            "effective_bits": round(self.effective_bits, 4),
            "total_weights": self.allocation.total_weights,
            "total_alg_bytes": self.allocation.total_alg_bytes,
            "mean_quant_mse": self.mean_quant_mse,
            "dtype_counts": self.allocation.dtype_counts,
            "dtype_weight_share": {k: round(v, 5) for k, v in self.allocation.dtype_weight_share.items()},
            "max_moe_scheme_buckets": self.allocation.max_moe_scheme_buckets,
            "units": [
                {
                    "unit_id": u.unit_id,
                    "role": u.role,
                    "layer": None if u.layer == NO_LAYER else u.layer,
                    "expert": None if u.expert == NO_EXPERT else u.expert,
                    "dtype": u.chosen_dtype.name.lower(),
                    "group_size": u.group_size,
                    "numel": u.numel,
                    "alg_bytes": u.alg_bytes,
                    "sensitivity": round(u.sensitivity, 6),
                    "sample_mse": u.raw_mse,
                    "tensors": list(u.tensor_names),
                }
                for u in self.allocation.units
            ],
        }


def _compute_layer_expert_im_mults(
    imatrix_raw: dict[str, list[float]],
    expert_groups: dict[tuple[int, int], list[_SourceTensor]],
) -> dict[tuple[int, int], float]:
    """Compute per-layer median-normalized `[0.5, 4.0]` expert multipliers from `imatrix_raw`."""
    if not imatrix_raw or not expert_groups:
        return {}
    by_layer: dict[int, dict[int, float]] = {}
    for (layer_i, exp_i), members in expert_groups.items():
        proj_means: list[float] = []
        for m in members:
            cw = _imatrix_col_weights(imatrix_raw, m.name, m.shape[1], layer=m.layer, expert=m.expert)
            if cw is None or not cw:
                continue
            mean_v = math.fsum(v for v in cw if math.isfinite(v) and v > 0.0) / len(cw)
            if math.isfinite(mean_v) and mean_v > 0.0:
                proj_means.append(mean_v)
        if proj_means:
            by_layer.setdefault(layer_i, {})[exp_i] = max(proj_means)

    out: dict[tuple[int, int], float] = {}
    for layer_i, exp_vals in by_layer.items():
        if len(exp_vals) < 2:
            continue
        s = sorted(exp_vals.values())
        mid = len(s) // 2
        med = s[mid] if (len(s) & 1) else 0.5 * (s[mid - 1] + s[mid])
        if not math.isfinite(med) or med <= 0.0:
            continue
        for exp_i, val in exp_vals.items():
            out[(layer_i, exp_i)] = max(0.5, min(4.0, val / med))
    return out


def _read_loop_schedule_from_config(input_path: pathlib.Path) -> tuple[int, int, int] | None:
    p = pathlib.Path(input_path)
    cfg_path = (p / "config.json") if p.is_dir() else (p.parent / "config.json")
    if not cfg_path.is_file():
        return None
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict):
        return None
    tc = loaded.get("text_config") if isinstance(loaded.get("text_config"), dict) else loaded
    lc = tc.get("loop_config") or loaded.get("loop_schedule")
    if not isinstance(lc, dict):
        return None
    cs = int(lc.get("core_start", 0) or 0)
    ce = int(lc.get("core_end", 0) or 0)
    np = int(lc.get("num_passes", 1) or 1)
    if ce > cs and np > 1:
        return (cs, ce, np)
    return None


def gsq_convert(
    input_path: pathlib.Path,
    output_path: pathlib.Path,
    *,
    target_bits: float | None = None,
    target_wired_gib: float | None = None,
    model_id: str | None = None,
    group_size: int = 64,
    dtype_mode: str = "auto",
    heat_profile: pathlib.Path | None = None,
    cold_experts: Iterable[tuple[int, int]] = (),
    cold_experts_per_layer: int | None = None,
    all_experts_cold: bool = False,
    tie_word_embeddings: bool | None = None,
    exclude_tensors: Iterable[str] = (),
    sme2_pack: str | None = None,
    lut16_sme2: bool = False,
    use_rco: bool = True,
    rco_iters: int = 3,
    lloyd_iters: int = 10,
    sample_rows: int = 32,
    manifest_path: pathlib.Path | None = None,
    workers: int = 1,
    strip_vision: bool = True,
    vision_block_dtype: str = "auto",
    imatrix_path: pathlib.Path | None = None,
    enforce_backbone_floor: bool = True,
    max_q2_share: float | None = None,
    allow_lowbit_q2_retranscode: bool = True,
    fine_rungs: bool = False,
    dense_kda_rco_q3: bool | None = None,
    coding_priority: bool = False,
    meta_blobs: Sequence[tuple[str, bytes]] = (),
    stats_out: dict[str, int] | None = None,
    raw_tensors_override: Mapping[str, _ShardTensor] | None = None,
    qwen4_config: Mapping[str, Any] | None = None,
    qwen4_mtp_standalone: bool = False,
    split_stacked_gate_up: bool | None = None,
    prepacked_records: Sequence[tuple] = (),
    min_bits: int | None = None,
    uniform_moe_bits: int | None = None,
    promote_fusable_to_bf16: bool = False,
    quant_ceiling_bits: int | None = None,
    glm5_dflash2_mode: bool = False,
    dual_awq: bool = False,
    dual_awq_clamp: tuple[float, float] = (DUAL_AWQ_CLAMP_MIN, DUAL_AWQ_CLAMP_MAX),
    hessian_path: pathlib.Path | None = None,
    rounding_mode: str = "rco",
) -> GsqConvertReport:
    """Convert a float/quantized safetensors checkpoint or `.amf` into a GSQ+RCO `.amf` v0.

    Streams weights row-batch by row-batch with bounded host RAM, enforces strict
    per-tensor and per-MoE-expert uniform `QuantScheme` (ADR-0017), writes 16 KiB
    page-aligned blobs with IEEE CRC-32 atomically, and optionally emits a JSON
    allocation manifest (`manifest_path`).

    M9.11 (`W32`) `G18`-safe 4-bit floor knobs:
    - `min_bits`: global candidate floor; rejects any quant dtype whose bit rank is
      below `min_bits` unless the source tensor is already at lower precision.
    - `quant_ceiling_bits`: global candidate ceiling (ADR-0029); rejects any quant
      candidate whose bit rank exceeds it, and rejects float passthrough candidates
      for units that have at least one legal quant candidate at or below the ceiling.
      Units with no legal quant candidate (e.g. shapes incompatible with the group
      size) keep float passthrough as their fallback, and already-quantized sources
      whose precision exceeds the ceiling keep their source passthrough rather than
      being re-quantized (cascading quantization loss). Structurally pinned tensors
      (1D norms, conv/recurrent scalar tensors) never enter the allocator, so the
      ceiling cannot touch them.
    - `uniform_moe_bits`: pins every routed MoE expert unit to a single homogeneous
      `qN_affine (g64)` scheme so the Zig runtime keeps `num_scheme_buckets == 1`
      (direct `M = 1` dispatch, no GPU indirect dispatch, uniform cold slots).
    - `promote_fusable_to_bf16`: promotes `G18`-fusable QSA QKV and `shared_expert`
      groups straight to `bf16` to keep `dequant.usesQuantFormats == false`.
    """
    if group_size not in AFFINE_GROUP_SIZES:
        raise ValueError(f"aminfer GSQ requires group_size in {AFFINE_GROUP_SIZES}, got {group_size}")
    if dtype_mode not in DTYPE_MODES:
        raise ValueError(f"dtype_mode must be one of {DTYPE_MODES}, got {dtype_mode!r}")
    if vision_block_dtype not in VISION_BLOCK_DTYPES:
        raise ValueError(f"vision_block_dtype must be one of {VISION_BLOCK_DTYPES}, got {vision_block_dtype!r}")
    if sme2_pack is not None and sme2_pack not in SME2_PACK_MODES:
        raise ValueError(f"sme2_pack must be one of {SME2_PACK_MODES}, got {sme2_pack!r}")
    if target_bits is not None and (not math.isfinite(target_bits) or target_bits <= 0.0):
        raise ValueError(f"target_bits must be positive, got {target_bits}")
    if target_wired_gib is not None and (not math.isfinite(target_wired_gib) or target_wired_gib <= 0.0):
        raise ValueError(f"target_wired_gib must be positive, got {target_wired_gib}")
    if max_q2_share is not None and (not math.isfinite(max_q2_share) or max_q2_share < 0.0 or max_q2_share > 1.0):
        raise ValueError(f"max_q2_share must be in [0.0, 1.0], got {max_q2_share}")
    if coding_priority:
        if max_q2_share is not None and max_q2_share > 0.0:
            raise ValueError(f"coding_priority=True requires max_q2_share == 0.0, got {max_q2_share}")
        max_q2_share = 0.0
    if min_bits is not None and min_bits not in _SUPPORTED_AFFINE_BITS:
        raise ValueError(f"min_bits must be one of {_SUPPORTED_AFFINE_BITS}, got {min_bits!r}")
    if uniform_moe_bits is not None and uniform_moe_bits not in _SUPPORTED_AFFINE_BITS:
        raise ValueError(f"uniform_moe_bits must be one of {_SUPPORTED_AFFINE_BITS}, got {uniform_moe_bits!r}")
    if uniform_moe_bits is not None and min_bits is not None and uniform_moe_bits < min_bits:
        raise ValueError(f"uniform_moe_bits={uniform_moe_bits} must be >= min_bits={min_bits}")
    if promote_fusable_to_bf16 and dtype_mode == "f16":
        raise ValueError("promote_fusable_to_bf16=True is incompatible with dtype_mode='f16'")
    if dual_awq and imatrix_path is None:
        raise ValueError("dual_awq=True requires imatrix_path")
    try:
        _dawq_cmin_raw, _dawq_cmax_raw = dual_awq_clamp
    except (TypeError, ValueError) as exc:
        raise ValueError(f"dual_awq_clamp must be a (min, max) pair, got {dual_awq_clamp!r}") from exc
    _dawq_cmin = float(_dawq_cmin_raw)
    _dawq_cmax = float(_dawq_cmax_raw)
    if not (math.isfinite(_dawq_cmin) and math.isfinite(_dawq_cmax)) or not (0.0 < _dawq_cmin <= 1.0 <= _dawq_cmax):
        raise ValueError(
            f"dual_awq_clamp must satisfy 0 < min <= 1.0 <= max (finite), got ({_dawq_cmin}, {_dawq_cmax})"
        )
    dual_awq_clamp = (_dawq_cmin, _dawq_cmax)
    if rounding_mode not in ROUNDING_MODES:
        raise ValueError(f"rounding_mode must be one of {ROUNDING_MODES}, got {rounding_mode!r}")
    if rounding_mode != "rco" and hessian_path is None:
        raise ValueError("rounding_mode != 'rco' requires hessian_path")
    if quant_ceiling_bits is not None:
        if quant_ceiling_bits not in _SUPPORTED_AFFINE_BITS:
            raise ValueError(f"quant_ceiling_bits must be one of {_SUPPORTED_AFFINE_BITS}, got {quant_ceiling_bits!r}")
        if min_bits is not None and min_bits > quant_ceiling_bits:
            raise ValueError(f"min_bits={min_bits} must be <= quant_ceiling_bits={quant_ceiling_bits}")
        if uniform_moe_bits is not None and uniform_moe_bits > quant_ceiling_bits:
            raise ValueError(f"uniform_moe_bits={uniform_moe_bits} must be <= quant_ceiling_bits={quant_ceiling_bits}")
        if promote_fusable_to_bf16 and quant_ceiling_bits <= 4:
            raise ValueError(
                "promote_fusable_to_bf16=True is incompatible with quant_ceiling_bits<=4 "
                "(bf16 promotion violates a 4-bit ceiling by definition)"
            )

    hessian_map: dict[str, HessianEntry] = {}
    if hessian_path is not None:
        hessian_map = parse_hessian_file(pathlib.Path(hessian_path))

    imatrix_raw: dict[str, list[float]] = {}
    imatrix_mults: dict[str, float] = {}
    if imatrix_path is not None:
        cfg_sched = _read_loop_schedule_from_config(pathlib.Path(input_path))
        imatrix_raw = parse_gguf_imatrix(pathlib.Path(imatrix_path), loop_schedule=cfg_sched)
        imatrix_mults = _imatrix_tensor_multipliers(imatrix_raw)

    effective_cold: set[tuple[int, int]] = set(cold_experts)
    heat_probs: dict[tuple[int, int], float] = {}
    specialist_experts: set[tuple[int, int]] = set()
    if heat_profile is not None:
        hp_path = pathlib.Path(heat_profile)
        heat_probs = _load_heat_routing_probs(hp_path)
        if coding_priority:
            specialist_experts = _load_heat_specialist_experts(hp_path)
        effective_cold.update(
            load_cold_experts_from_heat_profile(
                hp_path,
                cold_experts_per_layer=cold_experts_per_layer,
            )
        )
    elif imatrix_path is not None:
        im_file = pathlib.Path(imatrix_path)
        if im_file.is_file():
            with im_file.open("rb") as bfh:
                is_gguf_im = bfh.read(4) == b"GGUF"
            if is_gguf_im:
                from aminfer_tools.gguf import read_gguf_header

                g_im = read_gguf_header(im_file)
                cnt_re = re.compile(r"^blk\.(\d+)\.(ffn_down_exps|ffn_gate_exps|ffn_gate_up_exps)\.weight\.counts$")
                chosen_cnt: dict[int, object] = {}
                for gt in g_im.tensors:
                    mc = cnt_re.match(gt.name)
                    if mc is not None and gt.ggml_type == 0 and gt.numel > 1:
                        lid = int(mc.group(1))
                        if lid not in chosen_cnt or mc.group(2) == "ffn_down_exps":
                            chosen_cnt[lid] = gt
                if chosen_cnt:
                    with im_file.open("rb") as gfh:
                        for lid, gt in sorted(chosen_cnt.items()):
                            gfh.seek(g_im.data_offset + gt.offset)  # type: ignore[attr-defined]
                            n_e = int(gt.numel)  # type: ignore[attr-defined]
                            raw_cnt_b = _exact_read(
                                gfh, n_e * 4, context=f"GGUF imatrix counts {im_file} layer {lid}"
                            )
                            vals = [max(0.0, float(v)) if math.isfinite(v) else 0.0 for v in struct.unpack(f"<{n_e}f", raw_cnt_b)]
                            mean_v = (sum(vals) / n_e) if n_e > 0 else 0.0
                            denom = mean_v if mean_v > 0.0 else 1.0
                            for eid, v in enumerate(vals):
                                heat_probs[(lid, eid)] = v / denom
                            if cold_experts_per_layer is not None and cold_experts_per_layer > 0:
                                take_cold = min(int(cold_experts_per_layer), n_e)
                                ranked_cold_first = sorted(range(n_e), key=lambda eid: (vals[eid], -eid))
                                for eid in ranked_cold_first[:take_cold]:
                                    effective_cold.add((lid, eid))
                elif cold_experts_per_layer is not None and cold_experts_per_layer > 0:
                    raise ValueError("cold_experts_per_layer requires heat_profile or per-expert GGUF imatrix counts in gsq_convert")
            else:
                # Advisory #1: legacy binary `.dat` imatrix (not GGUF) carries
                # per-expert `ncall` counts on
                # `layers.<L>.mlp.experts.<E>.down_proj.weight` entries; mirror
                # the GGUF counts branch to derive `heat_probs`/`effective_cold`.
                dat_counts = _dat_imatrix_expert_ncall_counts(im_file)
                if dat_counts:
                    by_layer_dat: dict[int, dict[int, float]] = {}
                    for (lid_dat, eid_dat), v_dat in dat_counts.items():
                        by_layer_dat.setdefault(lid_dat, {})[eid_dat] = max(0.0, float(v_dat))
                    global_n_e_dat = max(
                        (max(exp_map) + 1 for exp_map in by_layer_dat.values() if exp_map),
                        default=0,
                    )
                    for lid_dat in sorted(by_layer_dat):
                        exp_vals_dat = by_layer_dat[lid_dat]
                        n_e_dat = global_n_e_dat
                        if n_e_dat <= 0:
                            continue
                        vals_dat = [exp_vals_dat.get(eid_dat, 0.0) for eid_dat in range(n_e_dat)]
                        mean_dat = (sum(vals_dat) / n_e_dat) if n_e_dat > 0 else 0.0
                        denom_dat = mean_dat if mean_dat > 0.0 else 1.0
                        for eid_dat, v_dat in enumerate(vals_dat):
                            heat_probs[(lid_dat, eid_dat)] = v_dat / denom_dat
                        if cold_experts_per_layer is not None and cold_experts_per_layer > 0:
                            take_cold_dat = min(int(cold_experts_per_layer), n_e_dat)
                            ranked_cold_first_dat = sorted(
                                range(n_e_dat), key=lambda eid: (vals_dat[eid], -eid)
                            )
                            for eid_dat in ranked_cold_first_dat[:take_cold_dat]:
                                effective_cold.add((lid_dat, eid_dat))
                elif (
                    cold_experts_per_layer is not None
                    and cold_experts_per_layer > 0
                    and im_file.suffix.lower() == ".dat"
                ):
                    raise ValueError(
                        "cold_experts_per_layer requires heat_profile or per-expert .dat imatrix counts in gsq_convert"
                    )
        elif cold_experts_per_layer is not None and cold_experts_per_layer > 0:
            raise ValueError("cold_experts_per_layer requires heat_profile in gsq_convert")
    elif cold_experts_per_layer is not None and cold_experts_per_layer > 0:
        raise ValueError("cold_experts_per_layer requires heat_profile in gsq_convert")

    src = _UnifiedSource(
        input_path,
        group_size=group_size,
        dtype_mode=dtype_mode,
        cold_experts=effective_cold,
        all_experts_cold=all_experts_cold,
        tie_word_embeddings=tie_word_embeddings,
        exclude_tensors=exclude_tensors,
        model_id_override=model_id,
        strip_vision=strip_vision,
        stats_out=stats_out,
        raw_tensors_override=raw_tensors_override,
        qwen4_config=qwen4_config,
        qwen4_mtp_standalone=qwen4_mtp_standalone,
        split_stacked_gate_up=split_stacked_gate_up,
        glm5_dflash2_mode=glm5_dflash2_mode,
    )
    try:
        if sme2_pack is None:
            req_sme2 = "controllers" if any(is_inkling2_controller_tensor(t.name) for t in src.tensors) else "none"
        else:
            req_sme2 = sme2_pack
        eff_sme2_pack = "all-linear" if (lut16_sme2 and req_sme2 == "none") else req_sme2
        if dense_kda_rco_q3 is not None:
            eff_dense_kda_rco_q3 = bool(dense_kda_rco_q3)
        else:
            eff_dense_kda_rco_q3 = False
            for m_nm, m_bytes in (*src.metadata_blobs, *meta_blobs):
                if m_nm == META_CONFIG_JSON:
                    try:
                        m_obj = json.loads(m_bytes.decode("utf-8"))
                        if isinstance(m_obj, dict) and m_obj.get("dense_kda_rco_q3"):
                            eff_dense_kda_rco_q3 = True
                    except (UnicodeDecodeError, ValueError):
                        pass
                    break
        model_id_str = src.model_id
        model_id_bytes = model_id_str.encode("utf-8")
        if len(model_id_bytes) == 0 or len(model_id_bytes) > 63:
            raise ValueError(f"model_id must be 1..63 UTF-8 bytes: {model_id_str!r}")

        # 1. Extract scale-invariant layer-norm channel peakiness (`max(|w|) / rms(w)`)
        #    for input & post-attention norms. Raw `mean(w^2)` grows by orders of
        #    magnitude with depth in pre-norm Transformers (e.g. Qwen3 L0 vs L26),
        #    which would invert sensitivity and starve early layers.
        ln_in_peak: dict[int, float] = {}
        ln_post_peak: dict[int, float] = {}
        max_layer = 0
        for t in src.tensors:
            if t.layer != NO_LAYER and t.layer > max_layer:
                max_layer = t.layer
            if t.kind == TensorKind.NORM and len(t.shape) == 1 and t.layer != NO_LAYER:
                vals = src.read_1d_f32(t)
                mean_sq = math.sumprod(vals, vals) / max(1, len(vals))
                rms = math.sqrt(mean_sq) if mean_sq > 0.0 else 0.0
                max_abs = max((abs(v) for v in vals), default=0.0)
                peakiness = (max_abs / rms) if rms > 0.0 else 1.0
                if "input_layernorm" in t.name or "in_norm" in t.name or "attn_norm" in t.name:
                    ln_in_peak[t.layer] = peakiness
                elif "post_attention_layernorm" in t.name or "post_norm" in t.name or "mlp_norm" in t.name:
                    ln_post_peak[t.layer] = peakiness

        def _median(vals: Iterable[float]) -> float:
            s = sorted(vals)
            if not s:
                return 1.0
            mid = len(s) // 2
            return s[mid] if (len(s) & 1) else 0.5 * (s[mid - 1] + s[mid])

        num_layers = max_layer + 1
        med_ln_in = _median(ln_in_peak.values())
        med_ln_post = _median(ln_post_peak.values())

        # 2. Partition tensors into pinned (unquantizable) vs atomic QuantUnits.
        #    MoE experts `(layer, expert)` and Inkling 2 `controllers` per layer each share ONE uniform DType!
        pinned_tensors: list[_SourceTensor] = []
        expert_groups: dict[tuple[int, int], list[_SourceTensor]] = {}
        controller_groups: dict[int, list[_SourceTensor]] = {}
        standalone_quant: list[_SourceTensor] = []

        _QUANTIZABLE_SRC_DTYPES = (
            DType.F16,
            DType.BF16,
            DType.F32,
            *_AFFINE_DEQUANT_SPEC,
            DType.FP8_E4M3_BLOCK,
            DType.FP8_E4M3_ROW,
            DType.FP8_E4M3_TENSOR,
            DType.MXFP8_G32,
            DType.NVFP4_G16,
        )
        for t in src.tensors:
            is_pinned_inkling_table = t.name.startswith(("attn_res.", "middle_cycle_cross_pass")) or t.name.endswith(
                (".q_l2_clip.scale", ".rel_l2_clip.scale", ".rel_logits_proj.proj", ".static_w")
            )
            is_pinned_gdn_gate = t.name.endswith(
                (
                    ".linear_attn.a_proj.weight",
                    ".linear_attn.a_proj",
                    ".linear_attn.b_proj.weight",
                    ".linear_attn.b_proj",
                    ".linear_attn.in_proj_a.weight",
                    ".linear_attn.in_proj_a",
                    ".linear_attn.in_proj_b.weight",
                    ".linear_attn.in_proj_b",
                    ".linear_attn.f_a_proj.weight",
                    ".linear_attn.f_a_proj",
                    ".linear_attn.g_a_proj.weight",
                    ".linear_attn.g_a_proj",
                    ".self_attn.g_proj.weight",
                    ".self_attn.g_proj",
                    ".hc_attn_fn",
                    ".hc_attn_fn.weight",
                    ".hc_ffn_fn",
                    ".hc_ffn_fn.weight",
                    ".attn.idx.kpool_gate",
                    ".attn.idx.kpool_gate.weight",
                    ".attn.idx.weights_proj",
                    ".attn.idx.weights_proj.weight",
                    ".attn.idx.qk_proj",
                    ".attn.idx.qk_proj.weight",
                    ".ple.conv1d",
                    ".ple.conv1d.weight",
                    ".engram.q_weight",
                    ".engram.k_weight",
                    ".shared_expert_gate",
                    ".shared_expert_gate.weight",
                )
            )
            is_ctrl = is_inkling2_controller_tensor(t.name) and t.layer != NO_LAYER
            is_pinned_dflash2_codebook = t.name.lower().endswith(
                (
                    "candidate_selector.predecessor_codebook",
                    "candidate_selector.successor_codebook",
                    ".predecessor_codebook",
                    ".successor_codebook",
                    ".predecessor_codebook.weight",
                    ".successor_codebook.weight",
                )
            )
            is_vis_pinned = (not strip_vision) and is_vision_tensor(t.name) and (
                is_vision_pinned_float(t.name, t.shape) or vision_block_dtype in ("f16", "bf16")
            )
            is_quantizable = (
                len(t.shape) == 2
                and not is_pinned_inkling_table
                and not is_pinned_gdn_gate
                and not is_pinned_dflash2_codebook
                and not is_vis_pinned
                and t.kind not in (TensorKind.NORM, TensorKind.SPARSE_TABLE, TensorKind.LOOP_ADAPTER, TensorKind.METADATA)
                and (t.dtype in _QUANTIZABLE_SRC_DTYPES or t.dtype >= DType.GGUF_Q4_0)
                and t.shape[1] > 0
                and (is_ctrl or (t.shape[1] % group_size == 0))
            )
            if not is_quantizable:
                pinned_tensors.append(t)
            elif t.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT) and t.expert != NO_EXPERT:
                expert_groups.setdefault((t.layer, t.expert), []).append(t)
            elif is_ctrl:
                controller_groups.setdefault(t.layer, []).append(t)
            else:
                standalone_quant.append(t)

        is_moe = len({e for (_, e) in expert_groups}) > 1
        if target_bits is None:
            eff_target_bits = 3.50 if is_moe else 4.15
            eff_max_q2_share = (0.0 if max_q2_share is None else max_q2_share) if not is_moe else max_q2_share
            if coding_priority:
                eff_max_q2_share = 0.0
        else:
            eff_target_bits = float(target_bits)
            eff_max_q2_share = 0.0 if coding_priority else max_q2_share

        expert_im_mults = _compute_layer_expert_im_mults(imatrix_raw, expert_groups) if imatrix_raw else {}

        # Dual-AWQ Pass-1 sample cache: eligible float `down_proj` tensors get
        # up to 8 sampled f32 rows captured inside `_analyze_tensor_sample`
        # below, eliminating redundant uncached shard reads in the later search.
        dual_awq_down_names: set[str] = set()
        dual_awq_sample_cache: dict[str, dict[str, object]] = {}
        if dual_awq:
            _src_by_name_pass1 = {t.name: t for t in src.tensors}
            _shapes_pass1 = {t.name: tuple(t.shape) for t in src.tensors}
            for _pair_pass1 in discover_dual_awq_pairs(_shapes_pass1):
                _up_pass1 = _src_by_name_pass1.get(_pair_pass1.up_name)
                _down_pass1 = _src_by_name_pass1.get(_pair_pass1.down_name)
                if (
                    _up_pass1 is not None
                    and _down_pass1 is not None
                    and _up_pass1.dtype in _NATIVE_FLOAT_DTYPES
                    and _down_pass1.dtype in _NATIVE_FLOAT_DTYPES
                ):
                    dual_awq_down_names.add(_pair_pass1.down_name)

        # Build QuantUnitInput list with sensitivity & empirical distortion curves.
        unit_inputs: list[QuantUnitInput] = []
        tensor_to_unit: dict[str, str] = {}
        col_weights_by_tensor: dict[str, list[float] | None] = {}

        def _float_target_for(t: _SourceTensor) -> DType:
            if dtype_mode == "f16":
                return DType.F16
            if dtype_mode == "bf16":
                return DType.BF16
            if t.dtype in (DType.F16, DType.BF16):
                return t.dtype
            return DType.F16

        def _layer_u_curve(layer: int) -> float:
            if layer == NO_LAYER or num_layers <= 1:
                return 1.25
            if num_layers >= 4:
                if layer == 0 or layer == num_layers - 1:
                    return 2.2
                if layer == 1 or layer == num_layers - 2:
                    return 1.5
            frac = layer / (num_layers - 1)
            return 1.0 + 0.35 * (1.0 - 4.0 * frac * (1.0 - frac))

        def _hessian_proxy(role: str, layer: int) -> float:
            if layer == NO_LAYER:
                return 1.0
            # Only apply input_layernorm proxy to projections directly fed by it
            # (`q_proj`, `k_proj`, `v_proj`; NOT `o_proj`), and post_attention_layernorm
            # proxy only to projections directly fed by it (`gate`, `up`, `router`,
            # `moe_expert`; NOT standalone `ffn_down`).
            if role in ("attn_qk", "attn_v") and layer in ln_in_peak and med_ln_in > 0.0:
                return max(0.85, min(1.6, ln_in_peak[layer] / med_ln_in))
            if role in ("dense_ffn", "moe_expert", "router", "shared_expert") and layer in ln_post_peak and med_ln_post > 0.0:
                return max(0.85, min(1.6, ln_post_peak[layer] / med_ln_post))
            return 1.0

        def _build_unit(unit_id: str, members: list[_SourceTensor], role: str, layer: int, expert: int) -> QuantUnitInput:
            # Cap candidate precision at the lowest source precision among members so we never
            # fabricate bits by upscaling an already-quantized input tensor.
            max_bits = min(_DTYPE_BITS_RANK.get(m.dtype, 4) for m in members)
            f_target = _float_target_for(members[0])
            src_dt = members[0].dtype
            all_same_src = all(m.dtype == src_dt for m in members)
            is_float_src = all(m.dtype in (DType.F16, DType.BF16, DType.F32) for m in members)

            cand_specs: list[tuple[DType, int]] = []
            seen_specs: set[tuple[DType, int]] = set()

            # M9.11 (`W32`) G18-safe 4-bit floor: pin every routed MoE expert unit to a
            # single homogeneous `qN_affine (g64)` scheme so the Zig runtime keeps
            # `num_scheme_buckets == 1` (direct `M = 1` dispatch, no GPU indirect
            # dispatch, uniform cold-slot size classes).
            is_uniform_moe_unit = uniform_moe_bits is not None and role == "moe_expert"
            uniform_moe_dtype: DType | None = None
            if is_uniform_moe_unit:
                uniform_moe_dtype = {
                    2: DType.Q2_AFFINE,
                    3: DType.Q3_AFFINE,
                    4: DType.Q4_AFFINE,
                    5: DType.Q5_AFFINE,
                    6: DType.Q6_AFFINE,
                    8: DType.Q8_AFFINE,
                }[int(uniform_moe_bits)]
            # M9.11: promote G18-fusable QSA QKV / shared_expert groups straight to bf16 so
            # `dequant.usesQuantFormats(...) == false` keeps the fused barriers intact.
            promote_bf16_unit = promote_fusable_to_bf16 and all(
                _is_g18_fusable_group(m.name) for m in members
            )
            if promote_bf16_unit:
                f_target = DType.BF16

            def _add_spec(cdt: DType, gs: int) -> None:
                if (cdt, gs) in seen_specs:
                    return
                if cdt != src_dt and _DTYPE_BITS_RANK.get(cdt, 16) > max_bits:
                    return
                if cdt in _QUANT_DTYPES and any(m.shape[1] % gs != 0 for m in members):
                    return
                if is_uniform_moe_unit:
                    # Homogeneous MoE ladder: only the pinned scheme survives.
                    if cdt != uniform_moe_dtype or gs != SME2_GROUP_K:
                        return
                if min_bits is not None and cdt in _QUANT_DTYPES and cdt != src_dt:
                    # Global floor; never applies to a source already below the floor.
                    if _DTYPE_BITS_RANK.get(cdt, 16) < min_bits:
                        return
                if quant_ceiling_bits is not None and cdt in _QUANT_DTYPES and cdt != src_dt:
                    # ADR-0029 ceiling; never re-quantizes a source already above the
                    # ceiling (cascading quantization loss) — the post-pass below
                    # handles that fallback instead.
                    if _DTYPE_BITS_RANK.get(cdt, 16) > quant_ceiling_bits:
                        return
                if promote_bf16_unit:
                    # G18 fusable group: only the bf16 float target survives.
                    if cdt != DType.BF16:
                        return
                if coding_priority and cdt != src_dt:
                    # Coding-priority mode enforces >= q3_affine across ALL units (0% Q2) and keeps
                    # backbone roles at >= q4_affine / bf16 whenever source precision allows.
                    if cdt == DType.Q2_AFFINE:
                        return
                    if (
                        role not in ("moe_expert", "kda_dense_proj")
                        and (is_moe or target_bits is None or float(target_bits) >= 4.5)
                        and cdt == DType.Q3_AFFINE
                        and src_dt not in (DType.Q2_AFFINE, DType.Q3_AFFINE)
                    ):
                        return
                if enforce_backbone_floor and cdt != src_dt:
                    if role in _BACKBONE_PROTECTED_ROLES and cdt == DType.Q2_AFFINE:
                        return
                    if (
                        role in _STRICT_Q4_FLOOR_ROLES
                        and cdt == DType.Q3_AFFINE
                        and src_dt not in (DType.Q2_AFFINE, DType.Q3_AFFINE)
                    ):
                        return
                    if (
                        eff_dense_kda_rco_q3
                        and role in ("attn_qk", "attn_v", "attn_o", "attn_vo")
                        and ".self_attn." in members[0].name.lower()
                        and cdt == DType.Q3_AFFINE
                        and src_dt not in (DType.Q2_AFFINE, DType.Q3_AFFINE)
                    ):
                        return
                seen_specs.add((cdt, gs))
                cand_specs.append((cdt, gs))

            if is_uniform_moe_unit:
                # M9.11: single homogeneous MoE scheme (`num_scheme_buckets == 1`).
                _add_spec(uniform_moe_dtype, SME2_GROUP_K)
                if not cand_specs and all_same_src and not is_float_src:
                    _add_spec(src_dt, members[0].group_size or SME2_GROUP_K)
            elif promote_bf16_unit:
                # M9.11: G18-fusable QSA QKV / shared_expert group pinned to bf16.
                if is_float_src:
                    _add_spec(DType.BF16, 0)
                elif all_same_src:
                    _add_spec(src_dt, members[0].group_size or group_size)
            elif (
                promote_fusable_to_bf16
                and not is_uniform_moe_unit
                and all(_is_unfused_high_precision(m.name) for m in members)
                and max_bits >= 4
            ):
                # M9.11: unfused standalone projections (`o_proj`, GDN `out_proj` /
                # `in_proj_z`, `lm_head`) may take q4/q5/q6/q8_affine or bf16 even
                # without `--fine-rungs`.
                for cdt, gs in (
                    (DType.Q4_AFFINE, group_size),
                    (DType.Q5_AFFINE, 64),
                    (DType.Q6_AFFINE, 64),
                    (DType.Q8_AFFINE, 64),
                ):
                    _add_spec(cdt, gs)
                if is_float_src:
                    _add_spec(f_target, 0)
                elif all_same_src:
                    _add_spec(src_dt, members[0].group_size or group_size)
            elif not strip_vision and role == "vision" and vision_block_dtype == "q4_affine" and max_bits >= 4 and all(
                m.shape[1] % group_size == 0 for m in members
            ):
                _add_spec(DType.Q4_AFFINE, group_size)
            elif eff_dense_kda_rco_q3 and role == "kda_dense_proj":
                # RCO-Q3 dense-KDA compression profile: keep KDA dense linear projections in
                # calibrated Q3_AFFINE (forbidding Q2_AFFINE and without lifting to Q4/BF16),
                # while keeping 9L global Gated MLA protected at >= Q4_AFFINE.
                _add_spec(DType.Q3_AFFINE, group_size)
                if fine_rungs and group_size != 32:
                    _add_spec(DType.Q3_AFFINE, 32)
                if not cand_specs:
                    if is_float_src:
                        _add_spec(f_target, 0)
                    elif all_same_src:
                        _add_spec(src_dt, members[0].group_size or group_size)
            elif role == "controller":
                # Inkling 2 `gate_rank=64` controllers in `M82Runtime` support Q4_AFFINE (g=64) or BF16/F16 only.
                if all(m.shape[1] % SME2_GROUP_K == 0 for m in members):
                    _add_spec(DType.Q4_AFFINE, SME2_GROUP_K)
                if is_float_src:
                    _add_spec(f_target, 0)
                elif all_same_src:
                    _add_spec(src_dt, members[0].group_size or SME2_GROUP_K)
            elif fine_rungs and max_bits >= 4:
                if role == "moe_expert":
                    # Strictly cap per-layer expert schemes <= 5 (`NUM_SCHEME_BUCKETS = 5` in `src/model/qwen3.zig`).
                    if all_same_src and src_dt == DType.NVFP4_G16:
                        expert_rungs: tuple[tuple[DType, int], ...] = (
                            (DType.Q2_AFFINE, group_size),
                            (DType.Q2_AFFINE, 32),
                            (DType.Q3_AFFINE, group_size),
                            (DType.NVFP4_G16, 16),
                        )
                    elif all_same_src and src_dt == DType.GGUF_MXFP4:
                        expert_rungs = (
                            (DType.Q2_AFFINE, group_size),
                            (DType.Q2_AFFINE, 32),
                            (DType.Q3_AFFINE, group_size),
                            (DType.GGUF_MXFP4, 32),
                        )
                    elif group_size == 64:
                        expert_rungs = (
                            (DType.Q2_AFFINE, 64),
                            (DType.Q2_AFFINE, 32),
                            (DType.Q3_AFFINE, 64),
                            (DType.Q4_AFFINE, 64),
                            (DType.Q6_AFFINE, 64),
                        )
                    else:
                        top_exp = (
                            (DType.Q6_AFFINE, 64)
                            if (max_bits >= 6 and all(m.shape[1] % 64 == 0 for m in members))
                            else ((f_target, 0) if is_float_src else (src_dt, members[0].group_size or group_size))
                        )
                        expert_rungs = (
                            (DType.Q2_AFFINE, group_size),
                            (DType.Q3_AFFINE, group_size),
                            (DType.Q4_AFFINE, group_size),
                            (DType.Q5_AFFINE, group_size),
                            top_exp,
                        )
                    for cdt, gs in expert_rungs:
                        _add_spec(cdt, gs)
                    if not cand_specs and all_same_src and not is_float_src:
                        _add_spec(src_dt, members[0].group_size or group_size)
                else:
                    for cdt, gs in (
                        (DType.Q2_AFFINE, group_size),
                        (DType.Q3_AFFINE, group_size),
                        (DType.Q4_AFFINE, group_size),
                        (DType.Q2_AFFINE, 32),
                        (DType.Q3_AFFINE, 32),
                        (DType.Q4_AFFINE, 32),
                        (DType.Q5_AFFINE, 64),
                        (DType.Q6_AFFINE, 64),
                        (DType.Q8_AFFINE, 64),
                    ):
                        _add_spec(cdt, gs)
                    if is_float_src:
                        _add_spec(f_target, 0)
                    elif all_same_src:
                        _add_spec(src_dt, members[0].group_size or group_size)
            else:
                for qdt, qb in ((DType.Q2_AFFINE, 2), (DType.Q3_AFFINE, 3), (DType.Q4_AFFINE, 4)):
                    if qb <= max_bits:
                        _add_spec(qdt, group_size)
                if all_same_src and src_dt not in (DType.F16, DType.BF16, DType.F32):
                    src_gs = members[0].group_size or group_size
                    _add_spec(src_dt, src_gs)
                if max_bits >= 16:
                    _add_spec(f_target, 0)

            if quant_ceiling_bits is not None:
                # ADR-0029: when a legal quant candidate survives the ceiling, float
                # passthrough candidates (f16/bf16/f32 targets) are removed so the
                # allocator cannot satisfy its bit budget by keeping the unit float.
                # Units without any legal quant candidate keep float passthrough as
                # their only fallback; already-quantized non-float source passthroughs
                # (FP8/NVFP4/MXFP4) are preserved untouched (re-quantizing them would
                # cascade quantization loss).
                has_legal_quant = any(
                    spec_dt in _QUANT_DTYPES and _DTYPE_BITS_RANK.get(spec_dt, 16) <= quant_ceiling_bits
                    for spec_dt, _spec_gs in cand_specs
                )
                if has_legal_quant:
                    cand_specs[:] = [
                        (spec_dt, spec_gs)
                        for spec_dt, spec_gs in cand_specs
                        if spec_dt not in (DType.F16, DType.BF16, DType.F32)
                    ]

            if not cand_specs:
                raise ValueError(
                    f"unit {unit_id!r} (role={role}, src={src_dt.name}) has no legal candidates under safety floor"
                )

            total_numel = 0
            var_weighted = 0.0
            out_weighted = 0.0
            mse_weighted: dict[tuple[DType, int], float] = {
                spec: 0.0 for spec in cand_specs if spec[0] in _QUANT_DTYPES
            }

            for m in members:
                numel_m = m.shape[0] * m.shape[1]
                total_numel += numel_m
                cw = _imatrix_col_weights(imatrix_raw, m.name, m.shape[1], layer=m.layer, expert=m.expert)
                col_weights_by_tensor[m.name] = cw
                _capture_awq: dict[str, object] | None = (
                    {} if (dual_awq and m.name in dual_awq_down_names) else None
                )
                var_m, out_m, mse_m = _analyze_tensor_sample(
                    src,
                    m,
                    cand_specs=cand_specs,
                    sample_rows=sample_rows,
                    use_rco=use_rco,
                    rco_iters=rco_iters,
                    col_weights=cw,
                    dual_awq_capture=_capture_awq,
                )
                if _capture_awq:
                    dual_awq_sample_cache[m.name] = _capture_awq
                var_weighted += var_m * numel_m
                out_weighted += out_m * numel_m
                for spec, qmse in mse_m.items():
                    if spec in mse_weighted:
                        mse_weighted[spec] += qmse * numel_m

            mean_var = max(1e-12, var_weighted / max(1, total_numel))
            mean_outlier = out_weighted / max(1, total_numel)

            heat_mult = 1.0
            if role == "moe_expert" and (layer, expert) in heat_probs:
                heat_mult = 0.25 + 2.5 * heat_probs[(layer, expert)]
            is_spec_unit = bool(coding_priority and role == "moe_expert" and (layer, expert) in specialist_experts)
            if is_spec_unit:
                heat_mult = max(heat_mult, 2.5) * 2.0

            im_mult = 1.0
            if role == "moe_expert" and (layer, expert) in expert_im_mults:
                im_mult = expert_im_mults[(layer, expert)]
            elif imatrix_mults:
                pos_im: list[float] = []
                for m in members:
                    val: float | None = None
                    for key in _imatrix_direct_candidates(m.name):
                        val = imatrix_mults.get(key)
                        if val is not None:
                            break
                    if val is None and m.layer != NO_LAYER and m.expert != NO_EXPERT:
                        for key in _imatrix_stacked_moe_candidates(m.name, m.layer):
                            val = imatrix_mults.get(key)
                            if val is not None:
                                break
                    if val is not None:
                        pos_im.append(val)
                if pos_im:
                    im_mult = max(pos_im)
                elif unit_id in imatrix_mults:
                    im_mult = imatrix_mults[unit_id]

            sensitivity = (
                _ROLE_WEIGHT.get(role, 1.0)
                * _layer_u_curve(layer)
                * _hessian_proxy(role, layer)
                * mean_outlier
                * heat_mult
                * im_mult
            )

            candidates: list[QuantUnitCandidate] = []
            for cdt, c_gs in cand_specs:
                eff_gs = c_gs if c_gs > 0 else group_size
                alg_b = sum(
                    _algorithmic_bytes(
                        cdt,
                        m.shape,
                        eff_gs,
                        src_params_bytes=(
                            (m.amf_meta.params_bytes if m.amf_meta is not None else m.sf_entry.params_bytes if m.sf_entry is not None else None)
                            if cdt == m.dtype
                            else None
                        ),
                    )
                    for m in members
                )
                if cdt in _QUANT_DTYPES:
                    raw_mse = mse_weighted[(cdt, c_gs)] / max(1, total_numel)
                else:
                    raw_mse = 0.0
                # Relative squared error weighted by unit sensitivity and parameter count.
                w_dist = sensitivity * total_numel * (raw_mse / mean_var)
                candidates.append(
                    QuantUnitCandidate(
                        dtype=cdt,
                        alg_bytes=alg_b,
                        weighted_distortion=w_dist,
                        raw_mse=raw_mse,
                        group_size=c_gs if cdt in _QUANT_DTYPES else (members[0].group_size if cdt == src_dt else 0),
                    )
                )

            candidates.sort(key=lambda c: (c.alg_bytes, _DTYPE_BITS_RANK.get(c.dtype, 16), -c.group_size))
            for m in members:
                tensor_to_unit[m.name] = unit_id
            return QuantUnitInput(
                unit_id=unit_id,
                tensor_names=tuple(m.name for m in members),
                role=role,
                layer=layer,
                expert=expert,
                numel=total_numel,
                sensitivity=sensitivity,
                candidates=tuple(candidates),
                is_specialist=is_spec_unit,
            )

        for t in standalone_quant:
            role = _role_of_tensor(t.name, t.kind, dense_kda_rco_q3=eff_dense_kda_rco_q3)
            unit_inputs.append(_build_unit(t.name, [t], role, t.layer, t.expert))
        for l_idx, members in sorted(controller_groups.items()):
            uid = f"layers.{l_idx}.controllers"
            unit_inputs.append(_build_unit(uid, members, "controller", l_idx, NO_EXPERT))
        for (l_idx, e_idx), members in sorted(expert_groups.items()):
            uid = f"layers.{l_idx}.mlp.experts.{e_idx}"
            unit_inputs.append(_build_unit(uid, members, "moe_expert", l_idx, e_idx))

        pinned_weights = 0
        pinned_alg_bytes = 0
        for t in pinned_tensors:
            numel_t = 1
            for d in t.shape:
                numel_t *= d
            pinned_weights += numel_t
            src_pb = t.amf_meta.params_bytes if t.amf_meta is not None else (t.sf_entry.params_bytes if t.sf_entry is not None else None)
            pinned_alg_bytes += _algorithmic_bytes(t.dtype, t.shape, t.group_size or group_size, src_params_bytes=src_pb)

        existing_names = {t.name for t in src.tensors}
        prepacked_list = list(prepacked_records)
        prepacked_bytes_total = 0
        for rec in prepacked_list:
            rec_name = rec[0]
            if rec_name in existing_names:
                raise ValueError(f"duplicate tensor name between backbone and prepacked record: {rec_name!r}")
            existing_names.add(rec_name)
            numel_r = 1
            for d in rec[7]:
                numel_r *= d
            pinned_weights += numel_r
            pinned_alg_bytes += len(rec[8]) + len(rec[9])
            p_off_r = _align_up(len(rec[8]), 64) if rec[9] else 0
            content_r = (p_off_r + len(rec[9])) if rec[9] else len(rec[8])
            prepacked_bytes_total += _align_up(max(content_r, 1), APPLE_PAGE_SIZE)

        total_w = pinned_weights + sum(u.numel for u in unit_inputs)
        if not allow_lowbit_q2_retranscode:
            src_by_name = {t.name: t for t in src.tensors}
            filtered_units: list[QuantUnitInput] = []
            min_no_lowbit_q2 = pinned_alg_bytes
            lowbit_q2_blocked = False
            for u in unit_inputs:
                has_lowbit_src = any(src_by_name[nm].dtype in _LOWBIT_AFFINE_DTYPES for nm in u.tensor_names)
                has_non_q2_src = any(src_by_name[nm].dtype != DType.Q2_AFFINE for nm in u.tensor_names)
                has_q2_cand = any(c.dtype == DType.Q2_AFFINE for c in u.candidates)
                if has_lowbit_src and has_non_q2_src and has_q2_cand:
                    lowbit_q2_blocked = True
                    kept = tuple(c for c in u.candidates if c.dtype != DType.Q2_AFFINE)
                    if not kept:
                        raise ValueError(
                            f"refusing to double-quantize low-bit unit {u.unit_id!r} to q2_affine "
                            "(pass allow_lowbit_q2_retranscode=True / --allow-retranscode-lowbit to override)"
                        )
                    u = QuantUnitInput(
                        unit_id=u.unit_id,
                        tensor_names=u.tensor_names,
                        role=u.role,
                        layer=u.layer,
                        expert=u.expert,
                        numel=u.numel,
                        sensitivity=u.sensitivity,
                        candidates=kept,
                    )
                filtered_units.append(u)
                min_no_lowbit_q2 += u.candidates[0].alg_bytes
            budget_b = int(math.floor(eff_target_bits * total_w / 8.0 + 1e-9)) if total_w > 0 else 0
            if lowbit_q2_blocked and target_wired_gib is None and min_no_lowbit_q2 > budget_b:
                min_bpw = (8.0 * min_no_lowbit_q2) / max(1, total_w)
                raise ValueError(
                    f"refusing to double-quantize low-bit (q2/q3/q4_affine) weights to q2_affine under "
                    f"target_bits={eff_target_bits:.3f} (minimum without q2 retranscode is {min_bpw:.3f} bpw; "
                    "pass --allow-retranscode-lowbit to override)"
                )
            unit_inputs = filtered_units

        merged_meta_map: dict[str, bytes] = dict(src.metadata_blobs)
        for m_name, m_bytes in meta_blobs:
            merged_meta_map[m_name] = bytes(m_bytes)
        eff_meta_blobs = list(merged_meta_map.items())

        if target_bits is None and target_wired_gib is None and (coding_priority or src.glm5_dflash2_mode) and total_w > 0:
            min_alg_b = pinned_alg_bytes + sum(
                min(
                    (c.alg_bytes for c in u.candidates if c.dtype != DType.Q2_AFFINE),
                    default=u.candidates[0].alg_bytes,
                )
                for u in unit_inputs
            )
            max_alg_b = pinned_alg_bytes + sum(u.candidates[-1].alg_bytes for u in unit_inputs)
            min_bpw = (8.0 * min_alg_b) / total_w
            max_bpw = (8.0 * max_alg_b) / total_w
            eff_target_bits = min(
                max_bpw,
                max(3.85 if is_moe else 4.25, min_bpw + (0.15 if coding_priority else 0.05)),
            )

        tensor_count = len(src.tensors) + len(prepacked_list) + len(eff_meta_blobs)
        dir_offset = APPLE_PAGE_SIZE
        dir_raw_len = tensor_count * ENTRY_STRUCT.size
        dir_bytes = 0 if tensor_count == 0 else _align_up(dir_raw_len, APPLE_PAGE_SIZE)
        meta_blob_total = sum(_align_up(len(m_bytes), APPLE_PAGE_SIZE) for _, m_bytes in eff_meta_blobs)

        def _plan_layout(chosen_by_unit: dict[str, tuple[DType, int]]) -> tuple[list[tuple[
            _SourceTensor,
            str,
            DType,
            int,
            int,
            TensorLayout,
            QuantParamKind,
            int,
            int,
            int,
            int,
            int,
        ]], int]:
            specs: list[
                tuple[
                    _SourceTensor,
                    str,
                    DType,
                    int,
                    int,
                    TensorLayout,
                    QuantParamKind,
                    int,
                    int,
                    int,
                    int,
                    int,
                ]
            ] = []
            cur = dir_offset + dir_bytes
            used_out_names: set[str] = set()

            # MoE layers in `src/model/qwen3.zig` require uniform `TensorLayout` across all experts
            # in the same layer (`layer_w.expert_layout`). If any expert in a layer chose a non-SME2
            # scheme (e.g. `q2_affine g=32` or `q5/q6/q8_affine` under `--fine-rungs`), keep every
            # expert in that layer in `ROW_MAJOR` while non-expert linears may still use `SME2_PANEL64`.
            moe_layer_sme2_allowed: dict[int, bool] = {}
            for t in src.tensors:
                if t.kind not in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT) or t.layer == NO_LAYER:
                    continue
                uid = tensor_to_unit.get(t.name)
                if uid is not None:
                    t_dt, t_gs = chosen_by_unit[uid]
                else:
                    t_dt, t_gs = t.dtype, t.group_size
                eff_gs_t = (t_gs if t_gs > 0 else group_size) if t_dt in _QUANT_DTYPES else (t.group_size if t_dt == t.dtype else 0)
                exp_sme2_ok = (
                    t_dt in (DType.F16, DType.BF16, *_SME2_QUANT_DTYPES)
                    and (t_dt not in _QUANT_DTYPES or eff_gs_t == SME2_GROUP_K)
                    and _should_sme2_pack(t.kind, t_dt, t.shape, eff_sme2_pack, name=t.name)
                )
                if t.layer not in moe_layer_sme2_allowed:
                    moe_layer_sme2_allowed[t.layer] = exp_sme2_ok
                elif not exp_sme2_ok:
                    moe_layer_sme2_allowed[t.layer] = False

            for t in src.tensors:
                uid = tensor_to_unit.get(t.name)
                if uid is not None:
                    target_dtype, chosen_gs = chosen_by_unit[uid]
                else:
                    target_dtype, chosen_gs = t.dtype, t.group_size
                out_name = (
                    t.name
                    if src.glm5_dflash2_mode
                    else _output_name_for_tensor(t.name, target_dtype, existing_names | used_out_names)
                )
                used_out_names.add(out_name)

                if target_dtype in _QUANT_DTYPES:
                    q_bits = _DTYPE_BITS_RANK[target_dtype]
                    g_size = chosen_gs if chosen_gs > 0 else group_size
                elif target_dtype == t.dtype:
                    q_bits = t.quant_bits
                    g_size = t.group_size
                else:
                    q_bits = 0
                    g_size = 0
                layer_allows_sme2 = (
                    moe_layer_sme2_allowed.get(t.layer, True)
                    if t.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT) and t.layer != NO_LAYER
                    else True
                )
                use_sme2 = (
                    layer_allows_sme2
                    and target_dtype in (DType.F16, DType.BF16, *_SME2_QUANT_DTYPES)
                    and (target_dtype not in _QUANT_DTYPES or g_size == SME2_GROUP_K)
                    and (
                        _should_sme2_pack(t.kind, target_dtype, t.shape, eff_sme2_pack, name=t.name)
                        or (t.kind == TensorKind.LOOP_ADAPTER and t.layout == TensorLayout.SME2_PANEL64)
                    )
                )
                if use_sme2:
                    layout = TensorLayout.SME2_PANEL64
                    param_kind = (
                        QuantParamKind.LUT16_CODEBOOK
                        if (lut16_sme2 and target_dtype in _SME2_QUANT_DTYPES and g_size == SME2_GROUP_K)
                        else QuantParamKind.AFFINE_SCALE_BIAS
                    )
                    data_bytes = sme2_panel64_data_bytes(target_dtype, t.shape[0], t.shape[1], g_size)
                    params_offset = 0
                    params_bytes = 0
                    content = data_bytes
                else:
                    layout = TensorLayout.ROW_MAJOR
                    param_kind = QuantParamKind.AFFINE_SCALE_BIAS
                    src_pb = (
                        (t.amf_meta.params_bytes if t.amf_meta is not None else (t.sf_entry.params_bytes if t.sf_entry is not None else None))
                        if target_dtype == t.dtype
                        else None
                    )
                    data_bytes, params_offset, params_bytes = _effective_payload_bytes(
                        target_dtype, t.shape, g_size or group_size, src_params_bytes=src_pb
                    )
                    content = (params_offset + params_bytes) if params_bytes > 0 else data_bytes

                blob_bytes = _align_up(max(content, 1), APPLE_PAGE_SIZE)
                specs.append(
                    (
                        t,
                        out_name,
                        target_dtype,
                        q_bits,
                        g_size,
                        layout,
                        param_kind,
                        cur,
                        blob_bytes,
                        data_bytes,
                        params_offset,
                        params_bytes,
                    )
                )
                cur += blob_bytes
            return specs, cur

        if target_wired_gib is not None:
            target_wired_bytes = int(target_wired_gib * (1024**3))
            if target_bits is None:
                overhead_est = (
                    dir_offset
                    + dir_bytes
                    + prepacked_bytes_total
                    + meta_blob_total
                    + len(src.tensors) * (APPLE_PAGE_SIZE // 2)
                )
                avail_w_bytes = target_wired_bytes - overhead_est
                if avail_w_bytes <= 0:
                    raise ValueError(
                        f"target_wired_gib={target_wired_gib:.3f} ({target_wired_bytes} B) is smaller than "
                        f"AMF header/padding overhead ({overhead_est} B)"
                    )
                eff_target_bits = (8.0 * avail_w_bytes) / max(1, total_w)

        alloc = solve_gsq_allocation(
            unit_inputs,
            target_bits=eff_target_bits,
            pinned_weights=pinned_weights,
            pinned_alg_bytes=pinned_alg_bytes,
            enforce_backbone_floor=enforce_backbone_floor,
            max_q2_share=eff_max_q2_share,
            coding_priority=coding_priority,
        )
        out_specs, cursor = _plan_layout({u.unit_id: (u.chosen_dtype, u.group_size) for u in alloc.units})

        if target_wired_gib is not None:
            target_wired_bytes = int(target_wired_gib * (1024**3))
            for _ in range(6):
                total_planned_bytes = cursor + prepacked_bytes_total + meta_blob_total
                if total_planned_bytes <= target_wired_bytes:
                    break
                excess_bytes = total_planned_bytes - target_wired_bytes
                delta_bits = max(0.005, ((excess_bytes + APPLE_PAGE_SIZE) * 8.0) / max(1, total_w))
                eff_target_bits = max(1e-3, eff_target_bits - delta_bits)
                alloc = solve_gsq_allocation(
                    unit_inputs,
                    target_bits=eff_target_bits,
                    pinned_weights=pinned_weights,
                    pinned_alg_bytes=pinned_alg_bytes,
                    enforce_backbone_floor=enforce_backbone_floor,
                    max_q2_share=eff_max_q2_share,
                    coding_priority=coding_priority,
                )
                out_specs, cursor = _plan_layout({u.unit_id: (u.chosen_dtype, u.group_size) for u in alloc.units})
            if cursor + prepacked_bytes_total + meta_blob_total > target_wired_bytes:
                raise ValueError(
                    f"unable to fit .amf within target_wired_gib={target_wired_gib:.3f} "
                    f"(planned {(cursor + prepacked_bytes_total + meta_blob_total) / (1024**3):.3f} GiB)"
                )

        # Dual-AWQ (ADR-0035, #34): compute clamped per-channel scales for eligible
        # SwiGLU up->down pairs BEFORE writing blobs, reusing up to 8 sampled
        # down_proj rows per pair captured during Pass-1 analysis (no extra
        # shard I/O on the cache-hit path) with exact per-group native scoring.
        dual_awq_pairs_count = 0
        dual_awq_scaled_pairs = 0
        row_scale_by_tensor: dict[str, tuple[tuple[float, ...], bool, int]] = {}
        col_scale_by_tensor: dict[str, tuple[float, ...]] = {}
        if dual_awq:
            _src_by_name_awq = {t.name: t for t in src.tensors}
            _out_by_name_awq = {spec[0].name: spec for spec in out_specs}
            _shapes_awq = {t.name: tuple(t.shape) for t in src.tensors}
            _awq_jobs: list[tuple[Any, list[float], int, int, array.array | None, list[list[float]] | None]] = []
            for _pair in discover_dual_awq_pairs(_shapes_awq):
                _up_t = _src_by_name_awq.get(_pair.up_name)
                _down_t = _src_by_name_awq.get(_pair.down_name)
                _down_spec = _out_by_name_awq.get(_pair.down_name)
                if _up_t is None or _down_t is None or _down_spec is None:
                    continue
                _down_target = _down_spec[2]
                if _down_target not in _QUANT_DTYPES:
                    continue
                # Never cascade onto already-quantized sources: both tensors must
                # be float sources that we can scale cleanly in f32.
                if _up_t.dtype not in _NATIVE_FLOAT_DTYPES or _down_t.dtype not in _NATIVE_FLOAT_DTYPES:
                    continue
                if len(_down_t.shape) != 2 or _down_t.shape[1] != _pair.intermediate_size:
                    continue
                dual_awq_pairs_count += 1
                _imat_down = _imatrix_col_weights(
                    imatrix_raw,
                    _pair.down_name,
                    _pair.intermediate_size,
                    layer=_down_t.layer,
                    expert=_down_t.expert,
                )
                if _imat_down is None:
                    continue
                _down_gs = int(_down_spec[4]) or group_size
                _cached_awq = dual_awq_sample_cache.get(_pair.down_name)
                if _cached_awq is not None and "f32_flat" in _cached_awq:
                    _awq_jobs.append(
                        (_pair, _imat_down, _down_gs, _DTYPE_BITS_RANK[_down_target], _cached_awq["f32_flat"], None)  # type: ignore[arg-type]
                    )
                else:
                    _sample_ids = _sample_row_indices(_down_t.shape[0], 8)
                    _sample_rows = src.read_rows_f32(_down_t, _sample_ids)
                    _awq_jobs.append((_pair, _imat_down, _down_gs, _DTYPE_BITS_RANK[_down_target], None, _sample_rows))

            def _eval_awq_job(
                job: tuple[Any, list[float], int, int, array.array | None, list[list[float]] | None],
            ) -> tuple[Any, list[float], Any]:
                _p, _im_d, _gs_d, _bits_d, _flat_d, _rows_d = job
                _plan = compute_dual_awq_scales(
                    _im_d,
                    _rows_d if _rows_d is not None else [],
                    group_size=_gs_d,
                    down_bits=_bits_d,
                    clamp_min=dual_awq_clamp[0],
                    clamp_max=dual_awq_clamp[1],
                    use_rco=use_rco,
                    rco_iters=1,
                    sample_rows_f32_flat=_flat_d,
                    workers=1,
                )
                return _p, _im_d, _plan

            _awq_threads = min(max(1, workers or os.cpu_count() or 1), 4, max(1, len(_awq_jobs)))
            if _awq_threads > 1 and len(_awq_jobs) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=_awq_threads) as _awq_pool:
                    _awq_results = list(_awq_pool.map(_eval_awq_job, _awq_jobs))
            else:
                _awq_results = [_eval_awq_job(j) for j in _awq_jobs]

            for _pair, _imat_down, _plan in _awq_results:
                if not _plan.applied:
                    continue
                dual_awq_scaled_pairs += 1
                col_scale_by_tensor[_pair.down_name] = _plan.scales
                col_weights_by_tensor[_pair.down_name] = adjust_down_imatrix_for_awq(
                    _imat_down, _plan.scales
                )
                row_scale_by_tensor[_pair.up_name] = (
                    _plan.scales,
                    _pair.is_fused_gate_up,
                    _pair.intermediate_size,
                )
            dual_awq_sample_cache.clear()

        prepacked_layouts: list[tuple[tuple, int, int, int, int, int]] = []
        for rec in prepacked_list:
            data = rec[8]
            params = rec[9]
            if params:
                p_off = _align_up(len(data), 64)
                content = p_off + len(params)
            else:
                p_off = 0
                content = len(data)
            blob_b = _align_up(max(content, 1), APPLE_PAGE_SIZE)
            prepacked_layouts.append((rec, cursor, blob_b, len(data), p_off, len(params)))
            cursor += blob_b

        m_offsets: list[tuple[str, bytes, int, int]] = []
        for m_name, m_bytes in eff_meta_blobs:
            m_blob = _align_up(len(m_bytes), APPLE_PAGE_SIZE)
            m_offsets.append((m_name, m_bytes, cursor, m_blob))
            cursor += m_blob

        # 4. Stream tensors straight into `<output>.partial`, compute CRC-32, fsync, atomic rename.
        out_path = pathlib.Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        partial = out_path.with_name(out_path.name + ".partial")
        metas: list[PackedTensorMeta] = []
        quant_mse_sum = 0.0
        quant_tensor_count = 0
        lut16_tensor_count = 0
        # Bounded LRU Hessian cache keyed by (canonical entry name, Dual-AWQ
        # col_scale), capped at _HESSIAN_CACHE_MAX *unscaled* entries: every
        # routed expert in a layer shares ONE packed gate_up/down Hessian
        # (and its Hinv Cholesky) instead of one per expert tensor.  Scaled
        # (per-tensor col_scale) entries are NEVER cached: they are built
        # transiently for that tensor alone and freed right after it is
        # quantized, so a Dual-AWQ run cannot leak one dense Hessian per
        # expert (tens of GiB on large MoE checkpoints).
        hessian_cache: OrderedDict[
            tuple[str, tuple[float, ...] | None],
            tuple[HessianEntry, array.array, array.array | None],
        ] = OrderedDict()
        hessian_stats: dict[str, float] = {
            "tensors_quantized": 0.0,
            "loss_ratio_sum": 0.0,
            "loss_ratio_count": 0.0,
        }

        native_rco_avail = _load_native_rco_lib() is not None
        needs_py_pool = False
        if workers > 1:
            for t_s, _, t_dt, _, gs_s, _, pk_s, *_ in out_specs:
                if t_dt in _QUANT_DTYPES and (
                    t_dt != t_s.dtype or gs_s != t_s.group_size or pk_s == QuantParamKind.LUT16_CODEBOOK
                ):
                    if pk_s == QuantParamKind.LUT16_CODEBOOK or not native_rco_avail or t_s.dtype == DType.Q3_AFFINE:
                        needs_py_pool = True
                        break
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers) if (workers > 1 and needs_py_pool) else None
        try:
            with partial.open("wb") as out_fh:
                _set_nocache(out_fh.fileno())
                prefix = _BlobWriter(out_fh)
                prefix.zeros(dir_offset + dir_bytes)

                # Bounded sliding-window worker pipeline for fast parallel `q3 -> q2` MoE experts.
                q3_futures: dict[int, concurrent.futures.Future[tuple[bytes, bytes, float]]] = {}
                max_q3_inflight = max(2, workers * 2) if pool is not None else 0
                next_scan = 0

                def _is_fast_q3_to_q2(spec_idx: int) -> bool:
                    t_s, _, t_dt, _, gs_s, lay_s, pk_s, *_ = out_specs[spec_idx]
                    return (
                        pool is not None
                        and col_weights_by_tensor.get(t_s.name) is None
                        and t_s.name not in row_scale_by_tensor
                        and t_s.name not in col_scale_by_tensor
                        and t_s.dtype == DType.Q3_AFFINE
                        and t_dt == DType.Q2_AFFINE
                        and lay_s == TensorLayout.ROW_MAJOR
                        and pk_s == QuantParamKind.AFFINE_SCALE_BIAS
                        and use_rco
                        and gs_s == 64
                        and len(t_s.shape) == 2
                        and t_s.shape[0] * t_s.shape[1] <= 8_000_000
                    )

                def _refill_q3_window(cur_idx: int) -> None:
                    nonlocal next_scan
                    if pool is None:
                        return
                    next_scan = max(next_scan, cur_idx)
                    while len(q3_futures) < max_q3_inflight and next_scan < len(out_specs):
                        if _is_fast_q3_to_q2(next_scan):
                            t_s = out_specs[next_scan][0]
                            raw_slices = src.read_q3_raw_slices(t_s)
                            if raw_slices is not None:
                                d_raw, sp_raw, b_raw, fmt = raw_slices
                                q3_futures[next_scan] = pool.submit(
                                    _q3_to_q2_worker_task,
                                    (d_raw, sp_raw, b_raw, fmt, t_s.shape[0], t_s.shape[1], True),
                                )
                        next_scan += 1

                for spec_idx, (
                    t,
                    out_name,
                    target_dtype,
                    q_bits,
                    g_size,
                    layout,
                    param_kind,
                    blob_offset,
                    blob_bytes,
                    data_bytes,
                    params_offset,
                    params_bytes,
                ) in enumerate(out_specs):
                    _refill_q3_window(spec_idx)
                    if out_fh.tell() != blob_offset:
                        raise AssertionError(f"planned offset {blob_offset} != pos {out_fh.tell()} for {out_name}")
                    w = _BlobWriter(out_fh)
                    hessian_ctx: tuple[HessianEntry, array.array, array.array | None] | None = None
                    if (
                        rounding_mode != "rco"
                        and hessian_map
                        and target_dtype in (DType.Q3_AFFINE, DType.Q4_AFFINE)
                        and layout == TensorLayout.ROW_MAJOR
                        and param_kind == QuantParamKind.AFFINE_SCALE_BIAS
                        and len(t.shape) == 2
                        and not is_dual_awq_excluded_tensor(t.name)
                        # Already quantized at the target dtype/group (affine,
                        # row-major, no Dual-AWQ scale): pass the codes through
                        # untouched instead of triggering Hessian re-quantization.
                        and not (
                            target_dtype == t.dtype
                            and g_size == t.group_size
                            and t.dtype in _QUANT_DTYPES
                            and t.layout == TensorLayout.ROW_MAJOR
                            and t.quant_param_kind == QuantParamKind.AFFINE_SCALE_BIAS
                            and t.name not in row_scale_by_tensor
                            and t.name not in col_scale_by_tensor
                        )
                    ):
                        _h_entry = resolve_hessian_entry(
                            hessian_map,
                            t.name,
                            t.shape[1],
                            layer=t.layer if t.layer != NO_LAYER else None,
                            expert=t.expert if t.expert != NO_EXPERT else None,
                        )
                        if _h_entry is not None:
                            _cs_h = col_scale_by_tensor.get(t.name)
                            _cs_key_h = tuple(float(_v) for _v in _cs_h) if _cs_h is not None else None
                            if _cs_key_h is not None:
                                # Per-tensor scaled Hessian: compute transiently
                                # and never cache.  hessian_ctx is dropped (set
                                # to None) right after this tensor is quantized
                                # below, freeing H_sym/Hinv immediately.
                                _hsym_h = expand_upper_to_sym_f32(_h_entry, _cs_key_h)
                                _hinv_h = (
                                    compute_gptq_hinv_cholesky(_hsym_h, _h_entry.dim)
                                    if rounding_mode in ("gptq", "gptq+signround")
                                    else None
                                )
                                hessian_ctx = (_h_entry, _hsym_h, _hinv_h)
                            else:
                                _ckey_h = (_h_entry.name, None)
                                _cached_h = hessian_cache.get(_ckey_h)
                                if _cached_h is not None:
                                    hessian_cache.move_to_end(_ckey_h)
                                else:
                                    _hsym_h = expand_upper_to_sym_f32(_h_entry, None)
                                    _hinv_h = (
                                        compute_gptq_hinv_cholesky(_hsym_h, _h_entry.dim)
                                        if rounding_mode in ("gptq", "gptq+signround")
                                        else None
                                    )
                                    _cached_h = (_h_entry, _hsym_h, _hinv_h)
                                    hessian_cache[_ckey_h] = _cached_h
                                    while len(hessian_cache) > _HESSIAN_CACHE_MAX:
                                        hessian_cache.popitem(last=False)
                                hessian_ctx = _cached_h
                    if spec_idx in q3_futures:
                        qb, pb, mse_t = q3_futures.pop(spec_idx).result()
                        w.write(qb)
                        if w.written != data_bytes:
                            raise AssertionError(f"wrote {w.written} qweight bytes for {out_name}, expected {data_bytes}")
                        w.zeros(params_offset - data_bytes)
                        w.write(pb)
                        if w.written != params_offset + params_bytes:
                            raise AssertionError(
                                f"wrote {w.written} payload bytes for {out_name}, expected {params_offset + params_bytes}"
                            )
                        w.zeros(blob_bytes - w.written)
                        quant_mse_sum += mse_t
                        quant_tensor_count += 1
                    elif target_dtype in _QUANT_DTYPES and (
                        target_dtype != t.dtype
                        or g_size != t.group_size
                        or param_kind == QuantParamKind.LUT16_CODEBOOK
                        or t.name in row_scale_by_tensor
                        or t.name in col_scale_by_tensor
                        or hessian_ctx is not None
                    ):
                        mse_t = _stream_quantize_tensor(
                            src,
                            t,
                            target_dtype=target_dtype,
                            target_layout=layout,
                            target_param_kind=param_kind,
                            group_size=g_size,
                            blob_bytes=blob_bytes,
                            use_rco=use_rco,
                            rco_iters=rco_iters,
                            lloyd_iters=lloyd_iters,
                            col_weights=col_weights_by_tensor.get(t.name),
                            w=w,
                            pool=pool,
                            workers=workers if workers > 1 else None,
                            row_scale=row_scale_by_tensor.get(t.name),
                            col_scale=col_scale_by_tensor.get(t.name),
                            rounding_mode=rounding_mode,
                            hessian_ctx=hessian_ctx,
                            hessian_stats=hessian_stats,
                        )
                        quant_mse_sum += mse_t
                        quant_tensor_count += 1
                        # Free any transient (uncached, Dual-AWQ-scaled) Hessian
                        # immediately; cached unscaled entries stay in the LRU.
                        hessian_ctx = None
                        if param_kind == QuantParamKind.LUT16_CODEBOOK:
                            lut16_tensor_count += 1
                    elif t.name in row_scale_by_tensor or t.name in col_scale_by_tensor:
                        # Scaled float passthrough (e.g. BF16 up_proj): never take the
                        # raw byte passthrough shortcut when a Dual-AWQ scale applies.
                        _stream_scaled_float_rows(
                            src, t, target_dtype, layout, blob_bytes, w,
                            row_scale_by_tensor.get(t.name),
                            col_scale_by_tensor.get(t.name),
                        )
                    else:
                        src.stream_raw_passthrough(t, w, target_dtype, layout, blob_bytes)

                    if w.written != blob_bytes:
                        raise AssertionError(f"wrote {w.written} bytes for {out_name}, planned {blob_bytes}")
                    metas.append(
                        PackedTensorMeta(
                            name=out_name,
                            kind=t.kind,
                            dtype=target_dtype,
                            quant_bits=q_bits,
                            group_size=g_size,
                            layer=t.layer,
                            expert=t.expert,
                            shape=t.shape,
                            blob_offset=blob_offset,
                            blob_bytes=blob_bytes,
                            data_bytes=data_bytes,
                            params_offset=params_offset,
                            params_bytes=params_bytes,
                            blob_crc32=w.crc & 0xFFFFFFFF,
                            layout=layout,
                            quant_param_kind=param_kind,
                        )
                    )

                for rec, blob_offset, blob_b, data_b, p_off, p_b in prepacked_layouts:
                    r_name, r_kind, r_dt, r_qb, r_gs, r_layer, r_exp, r_shape, r_data, r_params, r_layout, r_pk = rec
                    if out_fh.tell() != blob_offset:
                        raise AssertionError(f"planned prepacked offset {blob_offset} != pos {out_fh.tell()} for {r_name}")
                    rw = _BlobWriter(out_fh)
                    rw.write(r_data)
                    if r_params:
                        rw.zeros(p_off - len(r_data))
                        rw.write(r_params)
                    rw.zeros(blob_b - rw.written)
                    metas.append(
                        PackedTensorMeta(
                            name=r_name,
                            kind=r_kind,
                            dtype=r_dt,
                            quant_bits=r_qb,
                            group_size=r_gs,
                            layer=r_layer,
                            expert=r_exp,
                            shape=r_shape,
                            blob_offset=blob_offset,
                            blob_bytes=blob_b,
                            data_bytes=data_b,
                            params_offset=p_off,
                            params_bytes=p_b,
                            blob_crc32=rw.crc & 0xFFFFFFFF,
                            layout=r_layout,
                            quant_param_kind=r_pk,
                        )
                    )

                for m_name, m_bytes, m_off, m_blob in m_offsets:
                    if out_fh.tell() != m_off:
                        raise AssertionError(f"planned metadata offset {m_off} != pos {out_fh.tell()} for {m_name}")
                    mw = _BlobWriter(out_fh)
                    mw.write(m_bytes)
                    if m_blob > len(m_bytes):
                        mw.zeros(m_blob - len(m_bytes))
                    metas.append(
                        PackedTensorMeta(
                            name=m_name,
                            kind=TensorKind.METADATA,
                            dtype=DType.U32,
                            quant_bits=0,
                            group_size=0,
                            layer=NO_LAYER,
                            expert=NO_EXPERT,
                            shape=(len(m_bytes),),
                            blob_offset=m_off,
                            blob_bytes=m_blob,
                            data_bytes=len(m_bytes),
                            params_offset=0,
                            params_bytes=0,
                            blob_crc32=mw.crc & 0xFFFFFFFF,
                            layout=TensorLayout.ROW_MAJOR,
                            quant_param_kind=QuantParamKind.AFFINE_SCALE_BIAS,
                        )
                    )

                if out_fh.tell() != cursor:
                    raise AssertionError(f"final size {out_fh.tell()} != planned {cursor}")

                dir_raw = _pack_directory(metas)
                hdr_flags = FLAG_EMBEDDED_METADATA if m_offsets else 0
                header = _pack_header(model_id_bytes, tensor_count, dir_offset, dir_bytes, _crc32(dir_raw), flags=hdr_flags)
                out_fh.seek(0)
                out_fh.write(header)
                if dir_raw:
                    out_fh.seek(dir_offset)
                    out_fh.write(dir_raw)
                out_fh.flush()
                os.fsync(out_fh.fileno())
            os.replace(partial, out_path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        mean_quant_mse = quant_mse_sum / max(1, quant_tensor_count)
        hessian_tensors_quantized = int(hessian_stats.get("tensors_quantized", 0.0))
        _h_ratio_count = hessian_stats.get("loss_ratio_count", 0.0)
        mean_hessian_loss_ratio = (
            hessian_stats.get("loss_ratio_sum", 0.0) / _h_ratio_count if _h_ratio_count > 0 else 1.0
        )
        report = GsqConvertReport(
            input_path=pathlib.Path(input_path),
            output_path=out_path,
            model_id=model_id_str,
            target_bits=eff_target_bits,
            effective_bits=alloc.effective_bits,
            use_rco=use_rco,
            allocation=alloc,
            metas=metas,
            mean_quant_mse=mean_quant_mse,
            lut16_sme2=lut16_sme2,
            lut16_tensor_count=lut16_tensor_count,
            dual_awq=bool(dual_awq),
            dual_awq_pairs=dual_awq_pairs_count,
            dual_awq_scaled_pairs=dual_awq_scaled_pairs,
            dual_awq_clamp=(float(dual_awq_clamp[0]), float(dual_awq_clamp[1])),
            rounding_mode=rounding_mode,
            hessian_tensors_quantized=hessian_tensors_quantized,
            mean_hessian_loss_ratio=float(mean_hessian_loss_ratio),
        )
        if stats_out is not None:
            stats_out["max_moe_scheme_buckets"] = alloc.max_moe_scheme_buckets
            stats_out["min_bits_floor"] = int(min_bits or 0)
            stats_out["uniform_moe_bits"] = int(uniform_moe_bits or 0)
            stats_out["promote_fusable_to_bf16"] = int(bool(promote_fusable_to_bf16))
            stats_out["quant_ceiling_bits"] = int(quant_ceiling_bits or 0)
        if manifest_path is not None:
            m_path = pathlib.Path(manifest_path)
            m_path.parent.mkdir(parents=True, exist_ok=True)
            m_path.write_text(json.dumps(report.to_manifest_dict(), indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        src.close()
