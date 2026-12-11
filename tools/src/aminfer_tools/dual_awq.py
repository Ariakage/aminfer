"""Clamped Dual-AWQ SwiGLU pair scaling for offline GSQ+RCO conversion (ADR-0035, #34).

Pure Python standard-library implementation (zero torch/numpy/scipy runtime
requirements), matching the existing style in `gsq_rco.py`. Emits 100% standard
`.amf` `q3_affine`/`q4_affine` weights: zero runtime, kernel, or format changes.

Dual-AWQ rescales SwiGLU `up_proj -> down_proj` linear pairs by a per-channel
scale vector `s_j` clamped to `[0.125, 8.0]`:

- `W'_up[j, :] = W_up[j, :] / s_j`
- `W'_down[:, j] = W_down[:, j] * s_j`

which is algebraically exact in float (`W'_down @ (SiLU(W_gate @ x) * (W'_up @ x))
== W_down @ (SiLU(W_gate @ x) * (W_up @ x))`) but reallocates quantization
range toward salient intermediate channels before group-affine RCO quantization.
For fused `gate_up_proj`/`w13` tensors only the `[I..2I)` `up` row slice is
scaled; the `[0..I)` `gate` slice is never touched because `SiLU` is nonlinear.
`down_proj` imatrix column weights are rescaled by `1 / s_j**2` so downstream
weighted RCO does not double-weight the salience.

Hyper-connection projections (`attn_hc`, `mlp_hc`, terminal `hc_mixer`, and raw
`hyper_connection` names) are explicitly excluded to preserve Qwen4 4-stream HC
stability and G18 fusion invariants.
"""

from __future__ import annotations

import array
import concurrent.futures
import ctypes
import itertools
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

DUAL_AWQ_CLAMP_MIN = 0.125
DUAL_AWQ_CLAMP_MAX = 8.0

_DUAL_AWQ_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
_DUAL_AWQ_BETAS: tuple[float, ...] = (0.0, 0.25)
_DUAL_AWQ_EXCLUDED_TOKENS: tuple[str, ...] = (
    "attn_hc",
    "mlp_hc",
    "hc_mixer",
    "hyper_connection",
)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")
_FUSED_UP_HEADS = ("gate_up_proj", "w13")
_FUSED_DOWN_FOR_UP = {"gate_up_proj": "down_proj", "w13": "w2"}


@dataclass(frozen=True)
class DualAwqPairSpec:
    """One eligible SwiGLU `up -> down` linear pair discovered in a checkpoint."""

    up_name: str
    down_name: str
    is_fused_gate_up: bool
    intermediate_size: int
    layer: int
    expert: int


@dataclass(frozen=True)
class DualAwqScalePlan:
    """Result of the exact monotonic Dual-AWQ scale search for one pair."""

    scales: tuple[float, ...]
    best_alpha: float
    best_beta: float
    base_wmse: float
    best_wmse: float
    applied: bool


def is_dual_awq_excluded_tensor(name: str) -> bool:
    """Return True for HC projections that must never receive Dual-AWQ scaling."""
    low = name.lower()
    return any(tok in low for tok in _DUAL_AWQ_EXCLUDED_TOKENS)


def _strip_weight_suffix(name: str) -> str:
    return name[:-7] if name.endswith(".weight") else name


def _parse_layer_expert(name: str) -> tuple[int, int]:
    lm = _LAYER_RE.search(name)
    layer = int(lm.group(1)) if lm is not None else -1
    em = _EXPERT_RE.search(name)
    expert = int(em.group(1)) if em is not None else -1
    return layer, expert


def discover_dual_awq_pairs(
    tensor_shapes: Mapping[str, tuple[int, ...]],
) -> list[DualAwqPairSpec]:
    """Discover SwiGLU `up -> down` pairs from tensor names/shapes deterministically.

    Matches separate `(up_proj, down_proj)` pairs with `up.shape == (I, H)` and
    `down.shape == (H, I)`, plus fused `(gate_up_proj | w13, down_proj | w2)`
    pairs with `up.shape == (2I, H)` and `down.shape == (H, I)` (flagged via
    `is_fused_gate_up`). HC tensors are strictly skipped.
    """
    by_stem: dict[str, str] = {}
    for name in sorted(tensor_shapes):
        by_stem.setdefault(_strip_weight_suffix(name), name)

    pairs: list[DualAwqPairSpec] = []
    seen_down: set[str] = set()

    def _add(up_name: str, down_name: str, fused: bool, inter: int) -> None:
        if down_name in seen_down:
            return
        if is_dual_awq_excluded_tensor(up_name) or is_dual_awq_excluded_tensor(down_name):
            return
        seen_down.add(down_name)
        layer, expert = _parse_layer_expert(down_name)
        pairs.append(
            DualAwqPairSpec(
                up_name=up_name,
                down_name=down_name,
                is_fused_gate_up=fused,
                intermediate_size=inter,
                layer=layer,
                expert=expert,
            )
        )

    for stem in sorted(by_stem):
        up_name = by_stem[stem]
        if is_dual_awq_excluded_tensor(stem):
            continue
        up_shape = tuple(tensor_shapes[up_name])
        if len(up_shape) != 2 or up_shape[0] <= 0 or up_shape[1] <= 0:
            continue
        head = stem.rsplit(".", 1)[-1]
        prefix = stem[: -(len(head) + 1)] if "." in stem else ""
        if head == "up_proj" and prefix:
            down_stem = f"{prefix}.down_proj"
            down_name = by_stem.get(down_stem)
            if down_name is None:
                continue
            down_shape = tuple(tensor_shapes[down_name])
            if len(down_shape) != 2:
                continue
            inter, hidden = up_shape
            if down_shape == (hidden, inter):
                _add(up_name, down_name, False, inter)
        elif head in _FUSED_DOWN_FOR_UP and prefix:
            down_stem = f"{prefix}.{_FUSED_DOWN_FOR_UP[head]}"
            down_name = by_stem.get(down_stem)
            if down_name is None:
                continue
            down_shape = tuple(tensor_shapes[down_name])
            if len(down_shape) != 2:
                continue
            rows_up, hidden = up_shape
            if rows_up % 2 != 0:
                continue
            inter = rows_up // 2
            if down_shape == (hidden, inter):
                _add(up_name, down_name, True, inter)

    pairs.sort(key=lambda p: (p.layer, p.expert, p.down_name, p.up_name))
    return pairs


def adjust_down_imatrix_for_awq(
    imat_down: Sequence[float],
    scales: Sequence[float],
) -> list[float]:
    """Rescale `down_proj` imatrix weights by `1 / s_j**2` (no double-weighting)."""
    if len(imat_down) != len(scales):
        raise ValueError(
            f"imat_down length {len(imat_down)} != scales length {len(scales)}"
        )
    isfinite = math.isfinite
    ws = [float(w) for w in imat_down]
    ss = [float(s) for s in scales]
    return [
        max(1e-12, (w if isfinite(w) else 1e-12) / d)
        if (d := s * s) > 0.0 and isfinite(d)
        else max(1e-12, w if isfinite(w) else 1e-12)
        for w, s in zip(ws, ss, strict=True)
    ]


def scale_up_rows_f32(
    rows: Sequence[Sequence[float]],
    row_start: int,
    scales: Sequence[float],
    *,
    is_fused_gate_up: bool,
    intermediate_size: int,
) -> list[list[float]]:
    """Divide `up` rows by `s_j`; fused `[0..I)` gate rows stay bit-identical."""
    if intermediate_size <= 0:
        raise ValueError(f"intermediate_size must be positive, got {intermediate_size}")
    sc = [float(s) for s in scales]
    out: list[list[float]] = []
    for idx, row in enumerate(rows):
        r_global = row_start + idx
        if is_fused_gate_up:
            if r_global < intermediate_size:
                out.append([float(v) for v in row])
                continue
            j = r_global - intermediate_size
        else:
            j = r_global
        if j < 0 or j >= len(sc):
            raise ValueError(
                f"up row {r_global} (channel {j}) outside scales length {len(sc)}"
            )
        s = sc[j]
        if s == 1.0:
            out.append([float(v) for v in row])
        else:
            out.append([float(v) / s for v in row])
    return out


def scale_down_rows_f32(
    rows: Sequence[Sequence[float]],
    scales: Sequence[float],
) -> list[list[float]]:
    """Multiply `down` column `j` of every row by `s_j`."""
    sc = [float(s) for s in scales]
    out: list[list[float]] = []
    for row in rows:
        if len(row) != len(sc):
            raise ValueError(f"down row length {len(row)} != scales length {len(sc)}")
        out.append([float(v) * sc[j] for j, v in enumerate(row)])
    return out


def _load_accelerate_for_buffer_scaling() -> object | None:
    """Best-effort Accelerate handle for `vDSP` buffer scaling (`None` off-macOS)."""
    try:
        from aminfer_tools.gsq_rco import _load_accelerate_lib

        accel = _load_accelerate_lib()
    except (ImportError, OSError, AttributeError):
        return None
    if accel is None:
        return None
    if getattr(accel, "vDSP_vmul", None) is None or getattr(accel, "vDSP_vsmul", None) is None:
        return None
    return accel


def scale_up_f32_buffer(
    values: array.array,
    row_start: int,
    n_rows: int,
    k: int,
    scales: Sequence[float],
    *,
    is_fused_gate_up: bool,
    intermediate_size: int,
) -> array.array:
    """In-place `array('f')` row scaling for a contiguous `[n_rows, k]` buffer.

    Uses Accelerate `vDSP_vsmul` per row when available (one C call per scaled
    row, zero Python element iterations); falls back to a Python loop only when
    Accelerate is unavailable (e.g. Linux CI without the native RCO library).
    """
    if intermediate_size <= 0:
        raise ValueError(f"intermediate_size must be positive, got {intermediate_size}")
    if len(values) < n_rows * k:
        raise ValueError("f32 buffer too small for [n_rows, k] scaling")
    sc = [float(s) for s in scales]
    inv_by_row: list[float | None] = []
    for r in range(n_rows):
        r_global = row_start + r
        if is_fused_gate_up:
            if r_global < intermediate_size:
                inv_by_row.append(None)
                continue
            j = r_global - intermediate_size
        else:
            j = r_global
        if j < 0 or j >= len(sc):
            raise ValueError(
                f"up row {r_global} (channel {j}) outside scales length {len(sc)}"
            )
        s = sc[j]
        inv_by_row.append(None if s == 1.0 else 1.0 / s)
    if all(inv is None for inv in inv_by_row):
        return values
    accel = _load_accelerate_for_buffer_scaling()
    if accel is not None:
        buf_c = (ctypes.c_float * len(values)).from_buffer(values)
        base_addr = ctypes.addressof(buf_c)
        scalar = ctypes.c_float(1.0)
        for r, inv in enumerate(inv_by_row):
            if inv is None:
                continue
            scalar.value = float(inv)
            row_addr = base_addr + r * k * 4
            accel.vDSP_vsmul(  # type: ignore[attr-defined]
                ctypes.c_void_p(row_addr),
                1,
                ctypes.byref(scalar),
                ctypes.c_void_p(row_addr),
                1,
                k,
            )
        return values
    for r, inv in enumerate(inv_by_row):
        if inv is None:
            continue
        base = r * k
        for c in range(k):
            values[base + c] = values[base + c] * inv
    return values


def scale_down_f32_buffer(
    values: array.array,
    n_rows: int,
    k: int,
    scales: Sequence[float],
) -> array.array:
    """In-place `array('f')` column scaling for a contiguous `[n_rows, k]` buffer.

    Uses Accelerate `vDSP_vmul` per row when available (one C call per row,
    zero Python element iterations); falls back to a Python loop only when
    Accelerate is unavailable (e.g. Linux CI without the native RCO library).
    """
    if len(values) < n_rows * k:
        raise ValueError("f32 buffer too small for [n_rows, k] scaling")
    if len(scales) != k:
        raise ValueError(f"scales length {len(scales)} != k={k}")
    sc = [float(s) for s in scales]
    if all(s == 1.0 for s in sc):
        return values
    accel = _load_accelerate_for_buffer_scaling()
    if accel is not None:
        buf_c = (ctypes.c_float * len(values)).from_buffer(values)
        base_addr = ctypes.addressof(buf_c)
        seg_c = (ctypes.c_float * k)(*sc)
        seg_addr = ctypes.addressof(seg_c)
        for r in range(n_rows):
            row_addr = base_addr + r * k * 4
            accel.vDSP_vmul(  # type: ignore[attr-defined]
                ctypes.c_void_p(row_addr),
                1,
                ctypes.c_void_p(seg_addr),
                1,
                ctypes.c_void_p(row_addr),
                1,
                k,
            )
        return values
    for r in range(n_rows):
        base = r * k
        for c in range(k):
            s = sc[c]
            if s != 1.0:
                values[base + c] = values[base + c] * s
    return values


def _clamp_scale(v: float, clamp_min: float, clamp_max: float) -> float:
    if not math.isfinite(v) or v <= 0.0:
        return clamp_min
    if v < clamp_min:
        return clamp_min
    if v > clamp_max:
        return clamp_max
    return v


def _effective_group_size(inter: int, group_size: int) -> int:
    gs = int(group_size)
    if gs <= 0:
        gs = 64
    while gs > 1 and inter % gs != 0:
        gs //= 2
    if gs <= 1 or inter % gs != 0:
        return min(inter, 64) if inter > 0 else 64
    return gs


def _candidate_scale_logs(
    a_rms: Sequence[float],
    w_rms: Sequence[float],
    group_size: int,
) -> tuple[list[float], list[float]]:
    """Per-channel `log(a/gmean_a)` / `log(gmean_w/w)` vectors (computed once)."""
    inter = len(a_rms)
    gs = max(1, int(group_size))
    log_ra: list[float] = [0.0] * inter
    log_rw: list[float] = [0.0] * inter
    log = math.log
    for g0 in range(0, inter, gs):
        g1 = min(inter, g0 + gs)
        seg_a = [max(1e-12, float(a_rms[j])) for j in range(g0, g1)]
        seg_w = [max(1e-12, float(w_rms[j])) for j in range(g0, g1)]
        gmean_a = math.exp(math.fsum(log(v) for v in seg_a) / len(seg_a))
        gmean_w = math.exp(math.fsum(log(v) for v in seg_w) / len(seg_w))
        if not math.isfinite(gmean_a) or gmean_a <= 0.0:
            gmean_a = 1e-12
        if not math.isfinite(gmean_w) or gmean_w <= 0.0:
            gmean_w = 1e-12
        log_gmean_a = log(gmean_a)
        log_gmean_w = log(gmean_w)
        for ref in range(g0, g1):
            log_ra[ref] = log(max(1e-12, float(a_rms[ref]))) - log_gmean_a
            log_rw[ref] = log_gmean_w - log(max(1e-12, float(w_rms[ref])))
    return log_ra, log_rw


def _candidate_scales_from_logs(
    log_ra: Sequence[float],
    log_rw: Sequence[float],
    alpha: float,
    beta: float,
    clamp_min: float,
    clamp_max: float,
) -> tuple[float, ...]:
    """Clamped candidate scales from precomputed log ratios (`exp` per channel)."""
    if alpha == 0.0 and beta == 0.0:
        return (1.0,) * len(log_ra)
    exp = math.exp
    # Clamp in log-space first (exp is monotonic): identical results to
    # clamping after `exp`, but immune to `exp` overflow for extreme ratios.
    lo = math.log(float(clamp_min))
    hi = math.log(float(clamp_max))
    if alpha == 0.0:
        return tuple([exp(min(hi, max(lo, beta * x))) for x in log_rw])
    if beta == 0.0:
        return tuple([exp(min(hi, max(lo, alpha * x))) for x in log_ra])
    return tuple(
        [exp(min(hi, max(lo, alpha * a + beta * b))) for a, b in zip(log_ra, log_rw, strict=True)]
    )


def _candidate_scales(
    a_rms: Sequence[float],
    w_rms: Sequence[float],
    group_size: int,
    alpha: float,
    beta: float,
    clamp_min: float,
    clamp_max: float,
) -> tuple[float, ...]:
    if alpha == 0.0 and beta == 0.0:
        return (1.0,) * len(a_rms)
    log_ra, log_rw = _candidate_scale_logs(a_rms, w_rms, group_size)
    return _candidate_scales_from_logs(log_ra, log_rw, alpha, beta, clamp_min, clamp_max)


def _score_scales_python(
    sample_rows: Sequence[Sequence[float]],
    scales: Sequence[float],
    imat_down: Sequence[float],
    *,
    down_bits: int,
    group_size: int,
    use_rco: bool,
    rco_iters: int,
) -> float:
    """Exact output-space weighted MSE (per-element) via group RCO on scaled rows."""
    from aminfer_tools.gsq_rco import quantize_group_rco

    inter = len(imat_down)
    adj_w = adjust_down_imatrix_for_awq(imat_down, scales)
    total = 0.0
    denom = 0
    for row in sample_rows:
        scaled = [float(row[j]) * float(scales[j]) for j in range(inter)]
        denom += inter
        for g0 in range(0, inter, group_size):
            g1 = min(inter, g0 + group_size)
            grp = scaled[g0:g1]
            gw = adj_w[g0:g1]
            if use_rco:
                _, _, _, wmse = quantize_group_rco(grp, down_bits, iters=rco_iters, weights=gw)
            else:
                # Match `rco.zig` non-RCO weighted path exactly: unweighted
                # min-max `(s, b)` first, then the *weighted* normalized MSE
                # `sum(w_norm*e^2)/n == sum(w_adj*e^2)/sum(w_adj)` over the
                # group via `_eval_group_with_sb_weighted` (not the unweighted
                # min-max MSE, which would rescale by `S_g` spuriously).
                from aminfer_tools.gsq_rco import (
                    _eval_group_with_sb_weighted,
                    _normalize_group_weights,
                    quantize_group_minmax,
                )

                s_mm, b_mm, _, mse_unweighted = quantize_group_minmax(grp, down_bits)
                w_norm = _normalize_group_weights(gw, len(grp))
                if w_norm is not None:
                    qmax = (1 << down_bits) - 1
                    _, wmse, _, _, _ = _eval_group_with_sb_weighted(grp, w_norm, s_mm, b_mm, qmax)
                else:
                    wmse = mse_unweighted
            # Weighted wmse = sum(w_adj*e^2)/sum(w_adj) over the group, so
            # `wmse * S_g` with `S_g = sum(w_adj)` is the exact group error sum.
            total += wmse * math.fsum(gw)
    if denom <= 0:
        return 0.0
    return total / denom


_CFLOAT_ARRAY_TYPES: dict[int, type[ctypes.Array]] = {}


def _c_float_array_type(n: int) -> type[ctypes.Array]:
    """Cached `c_float * n` ctypes array types (creation is comparatively slow)."""
    arr_type = _CFLOAT_ARRAY_TYPES.get(n)
    if arr_type is None:
        arr_type = ctypes.c_float * n  # type: ignore[valid-type]
        _CFLOAT_ARRAY_TYPES[n] = arr_type  # type: ignore[assignment]
    return arr_type


def _score_native_from_flat_f32(
    base_f32: array.array,
    n_rows: int,
    inter: int,
    scales: Sequence[float],
    imat_down: Sequence[float],
    *,
    down_bits: int,
    group_size: int,
    use_rco: bool,
    rco_iters: int,
    native_lib: object,
    accel: object | None = None,
) -> float:
    """Exact native score from a flat row-major `[n_rows, inter]` f32 buffer.

    Scores **per group** (`N_g == 1` per native call) so each call returns
    `mean_mse_g = (1/R) * sum_r [E_{r,g} / S_g]` with `E_{r,g}` the weighted
    squared-error sum over group `g` and `S_g = sum_{j in g} w_adj_j` (the Zig
    weighted evaluator normalizes weights to sum to `group_size`, hence
    `wmse_g = sum(w_norm*e^2)/gs == E_g/S_g` exactly; see
    `src/quant/rco.zig` `evalGroupWithSbWeighted`/`normalizeGroupWeights`).
    Therefore `mean_mse_g * S_g == (1/R) * sum_r E_{r,g}` and

        score = sum_g(mean_mse_g * S_g) / inter
              = (1 / (R * inter)) * sum_{r,j} w_adj_j * err_{r,j}^2

    which is exactly the `_score_scales_python` denominator/numerator. A
    single multi-group call would instead return the *unweighted* mean over
    groups of `E_{r,g}/S_g`, which no global rescaling can undo when `S_g`
    varies across groups.
    """
    from aminfer_tools.gsq_rco import _NATIVE_DTYPE_F32, _pack_col_weights_c_f32

    if group_size <= 0 or inter % group_size != 0:
        raise ValueError(
            f"intermediate_size {inter} must be a positive multiple of group_size {group_size}"
        )
    if len(base_f32) < n_rows * inter:
        raise ValueError("native sample buffer too small for [n_rows, inter] scoring")
    adj_w = adjust_down_imatrix_for_awq(imat_down, scales)
    sc = [float(s) for s in scales]
    fn = native_lib.ami_sdk_quantize_rows_affine_raw  # type: ignore[attr-defined]
    q_buf = ctypes.create_string_buffer(n_rows * ((group_size * down_bits) // 8))
    p_buf = ctypes.create_string_buffer(n_rows * 4)
    mse_out = ctypes.c_double(0.0)
    mse_ref = ctypes.byref(mse_out)
    use_rco_int = 1 if use_rco else 0
    iters_int = max(0, int(rco_iters))
    total = 0.0
    if accel is not None and getattr(accel, "vDSP_vmul", None) is not None:
        # Fast path: `memmove` each row segment into a reusable f32 group
        # buffer, scale rows in place with `vDSP_vmul`, quantize directly.
        # Zero per-element Python iterations; buffers are call-local, so
        # concurrent candidate scoring on worker threads stays race-free.
        vmul = accel.vDSP_vmul  # type: ignore[attr-defined]
        base_c = _c_float_array_type(len(base_f32)).from_buffer(base_f32)
        base_addr = ctypes.addressof(base_c)
        grp_c = _c_float_array_type(n_rows * group_size)()
        grp_addr = ctypes.addressof(grp_c)
        seg_type = _c_float_array_type(group_size)
        for g0 in range(0, inter, group_size):
            g1 = g0 + group_size
            for r_idx in range(n_rows):
                ctypes.memmove(
                    grp_addr + r_idx * group_size * 4,
                    base_addr + (r_idx * inter + g0) * 4,
                    group_size * 4,
                )
            seg_c = seg_type(*sc[g0:g1])
            seg_addr = ctypes.addressof(seg_c)
            for r_idx in range(n_rows):
                row_addr = grp_addr + r_idx * group_size * 4
                vmul(
                    ctypes.c_void_p(row_addr),
                    1,
                    ctypes.c_void_p(seg_addr),
                    1,
                    ctypes.c_void_p(row_addr),
                    1,
                    group_size,
                )
            cw_c = _pack_col_weights_c_f32(adj_w[g0:g1], group_size)
            rc = fn(
                grp_c,
                _NATIVE_DTYPE_F32,
                n_rows,
                group_size,
                down_bits,
                group_size,
                use_rco_int,
                iters_int,
                cw_c,
                1,
                q_buf,
                p_buf,
                mse_ref,
            )
            if rc != 0:
                raise RuntimeError(f"ami_sdk_quantize_rows_affine_raw failed with status {rc}")
            total += float(mse_out.value) * math.fsum(adj_w[g0:g1])
        score = total / inter
        if not math.isfinite(score):
            raise RuntimeError(f"native Dual-AWQ score is not finite: {score}")
        return float(score)
    for g0 in range(0, inter, group_size):
        g1 = g0 + group_size
        grp = array.array("f", bytes(4 * n_rows * group_size))
        for r_idx in range(n_rows):
            grp[r_idx * group_size : (r_idx + 1) * group_size] = base_f32[
                r_idx * inter + g0 : r_idx * inter + g1
            ]
        scale_down_f32_buffer(grp, n_rows, group_size, sc[g0:g1])
        grp_c = _c_float_array_type(n_rows * group_size).from_buffer(grp)
        cw_c = _pack_col_weights_c_f32(adj_w[g0:g1], group_size)
        rc = fn(
            grp_c,
            _NATIVE_DTYPE_F32,
            n_rows,
            group_size,
            down_bits,
            group_size,
            use_rco_int,
            iters_int,
            cw_c,
            1,
            q_buf,
            p_buf,
            mse_ref,
        )
        if rc != 0:
            raise RuntimeError(f"ami_sdk_quantize_rows_affine_raw failed with status {rc}")
        total += float(mse_out.value) * math.fsum(adj_w[g0:g1])
    score = total / inter
    if not math.isfinite(score):
        raise RuntimeError(f"native Dual-AWQ score is not finite: {score}")
    return float(score)


def _score_scales_native(
    sample_rows: Sequence[Sequence[float]],
    scales: Sequence[float],
    imat_down: Sequence[float],
    *,
    down_bits: int,
    group_size: int,
    use_rco: bool,
    rco_iters: int,
) -> float | None:
    """Batch-score one candidate via `libaminfer.dylib` (fast path).

    Returns `None` only when the native library is unavailable (the sole
    legitimate Python-fallback trigger); shape errors and native failures
    propagate instead of being silently masked.
    """
    from aminfer_tools.gsq_rco import _load_native_rco_lib

    lib = _load_native_rco_lib()
    if lib is None:
        return None
    inter = len(imat_down)
    if inter <= 0 or group_size <= 0 or inter % group_size != 0:
        raise ValueError(
            f"intermediate_size {inter} must be a positive multiple of group_size {group_size}"
        )
    if not sample_rows:
        raise ValueError("sample_rows must be non-empty for native Dual-AWQ scoring")
    for row in sample_rows:
        if len(row) != inter:
            raise ValueError(f"sample row length {len(row)} != imat_down length {inter}")
    base_f32 = array.array("f", itertools.chain.from_iterable(sample_rows))
    return _score_native_from_flat_f32(
        base_f32,
        len(sample_rows),
        inter,
        scales,
        imat_down,
        down_bits=down_bits,
        group_size=group_size,
        use_rco=use_rco,
        rco_iters=rco_iters,
        native_lib=lib,
        accel=_load_accelerate_for_buffer_scaling(),
    )


def compute_dual_awq_scales(
    imat_down: Sequence[float],
    sample_rows_down: Sequence[Sequence[float]],
    *,
    group_size: int = 64,
    down_bits: int = 3,
    clamp_min: float = DUAL_AWQ_CLAMP_MIN,
    clamp_max: float = DUAL_AWQ_CLAMP_MAX,
    use_rco: bool = True,
    rco_iters: int = 1,
    native_sample_rows: int = 8,
    python_sample_rows: int = 4,
    sample_rows_f32_flat: array.array | bytes | bytearray | memoryview | None = None,
    workers: int | None = None,
) -> DualAwqScalePlan:
    """Grid-search clamped per-channel scales minimizing weighted `down` MSE.

    Evaluates `(0.0, 0.0)` (`s_j == 1.0`) first, then the deterministic grid
    `alpha in (0, 0.25, 0.5, 0.75, 1.0)` x `beta in (0, 0.25)`. Scales are only
    adopted when `best_wmse < base_wmse * (1 - 1e-6)` (strict monotonicity);
    otherwise the identity plan is returned with `applied=False`.

    `sample_rows_f32_flat` optionally supplies the sampled `down` rows as one
    contiguous flat f32 buffer (`[R, inter]`), captured once during GSQ Pass-1
    analysis; the per-candidate native scorer then reuses that buffer and
    scales only `[R, group_size]` group slices in place (`vDSP_vmul` via
    `scale_down_f32_buffer`) instead of rebuilding/scaling full rows per
    candidate. `workers=None` auto-parallelizes candidate evaluation across
    `ThreadPoolExecutor(max_workers=max(1, workers))` threads when the native
    library is present (safe because `ctypes` releases the GIL during the Zig
    call); the pure-Python fallback stays single-threaded.
    """
    inter = len(imat_down)
    if inter <= 0:
        raise ValueError("imat_down must be non-empty")
    if down_bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"unsupported down_bits {down_bits}")
    if not (0.0 < clamp_min <= 1.0 <= clamp_max) or not (
        math.isfinite(clamp_min) and math.isfinite(clamp_max)
    ):
        raise ValueError(
            f"dual_awq clamp must satisfy 0 < min <= 1 <= max, got ({clamp_min}, {clamp_max})"
        )
    ones = (1.0,) * inter

    flat_f32: array.array | None = None
    n_flat_rows = 0
    if sample_rows_f32_flat is not None:
        if isinstance(sample_rows_f32_flat, array.array):
            flat_f32 = array.array("f", sample_rows_f32_flat)
        elif isinstance(sample_rows_f32_flat, (bytes, bytearray, memoryview)):
            raw_flat = bytes(sample_rows_f32_flat)
            if len(raw_flat) % 4 != 0:
                raise ValueError("sample_rows_f32_flat byte length must be a multiple of 4")
            flat_f32 = array.array("f")
            flat_f32.frombytes(raw_flat)
        else:
            flat_f32 = array.array("f", sample_rows_f32_flat)  # type: ignore[arg-type]
        if len(flat_f32) % inter != 0:
            raise ValueError(
                f"sample_rows_f32_flat length {len(flat_f32)} is not a multiple of inter {inter}"
            )
        n_flat_rows = len(flat_f32) // inter

    rows_all: list[list[float]] = []
    for row in sample_rows_down:
        if len(row) != inter:
            raise ValueError(f"sample row length {len(row)} != imat_down length {inter}")
        rows_all.append([float(v) for v in row])
    if not rows_all and n_flat_rows <= 0:
        return DualAwqScalePlan(
            scales=ones, best_alpha=0.0, best_beta=0.0,
            base_wmse=0.0, best_wmse=0.0, applied=False,
        )

    imat = [
        max(1e-12, float(v)) if math.isfinite(float(v)) else 1e-12 for v in imat_down
    ]
    a_rms = [math.sqrt(v) for v in imat]

    if flat_f32 is None:
        base_all_f32 = array.array("f", itertools.chain.from_iterable(rows_all))
        n_samp = len(rows_all)
    else:
        base_all_f32 = flat_f32
        n_samp = n_flat_rows if not rows_all else max(n_flat_rows, len(rows_all))
        if rows_all and n_flat_rows != len(rows_all):
            # Explicit list input wins for statistics; flat buffer is only a
            # scoring cache when the caller supplies no rows.
            base_all_f32 = array.array("f", itertools.chain.from_iterable(rows_all))
            n_samp = len(rows_all)
    w_rms: list[float] = []
    for j in range(inter):
        col = base_all_f32[j::inter]
        ss = math.sumprod(col, col)
        w_rms.append(max(1e-12, math.sqrt(ss / max(1, n_samp))))

    gs_eff = _effective_group_size(inter, group_size)

    native_n_rows = min(n_samp, max(1, int(native_sample_rows)))
    native_base_f32 = base_all_f32[: native_n_rows * inter]

    from aminfer_tools.gsq_rco import _load_native_rco_lib

    native_lib = _load_native_rco_lib()
    accel_lib = _load_accelerate_for_buffer_scaling() if native_lib is not None else None
    python_rows: list[list[float]] = []
    if native_lib is None:
        if rows_all:
            python_rows = rows_all[: max(1, int(python_sample_rows))]
        else:
            take = min(n_samp, max(1, int(python_sample_rows)))
            python_rows = [
                list(base_all_f32[r * inter : (r + 1) * inter]) for r in range(take)
            ]

    def _score(scales: tuple[float, ...]) -> float:
        if native_lib is not None:
            return _score_native_from_flat_f32(
                native_base_f32,
                native_n_rows,
                inter,
                scales,
                imat,
                down_bits=down_bits,
                group_size=gs_eff,
                use_rco=use_rco,
                rco_iters=rco_iters,
                native_lib=native_lib,
                accel=accel_lib,
            )
        return _score_scales_python(
            python_rows, scales, imat,
            down_bits=down_bits, group_size=gs_eff,
            use_rco=use_rco, rco_iters=rco_iters,
        )

    grid: list[tuple[float, float]] = [(0.0, 0.0)]
    for alpha in _DUAL_AWQ_ALPHAS:
        for beta in _DUAL_AWQ_BETAS:
            if alpha == 0.0 and beta == 0.0:
                continue
            grid.append((alpha, beta))

    log_ra, log_rw = _candidate_scale_logs(a_rms, w_rms, gs_eff)

    def _eval_grid_item(item: tuple[float, float]) -> tuple[tuple[float, float, tuple[float, ...]], float]:
        alpha_i, beta_i = item
        if alpha_i == 0.0 and beta_i == 0.0:
            cand_i: tuple[float, ...] = ones
        else:
            cand_i = _candidate_scales_from_logs(log_ra, log_rw, alpha_i, beta_i, clamp_min, clamp_max)
        return (alpha_i, beta_i, cand_i), _score(cand_i)

    if workers is None:
        eff_workers = min(4, os.cpu_count() or 1) if native_lib is not None else 1
    else:
        eff_workers = max(1, int(workers))
    if eff_workers > 1 and len(grid) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, eff_workers)) as pool:
            evaluated = list(pool.map(_eval_grid_item, grid))
    else:
        evaluated = [_eval_grid_item(item) for item in grid]
    candidates = [entry for entry, _score_v in evaluated]
    scores = [score_v for _entry, score_v in evaluated]

    base_wmse = scores[0]
    best_wmse = base_wmse
    best_scales: tuple[float, ...] = ones
    best_alpha = 0.0
    best_beta = 0.0
    for (alpha, beta, cand), score in zip(candidates[1:], scores[1:], strict=True):
        if math.isfinite(score) and score < best_wmse:
            best_wmse = score
            best_scales = cand
            best_alpha = alpha
            best_beta = beta

    applied = bool(
        math.isfinite(base_wmse)
        and math.isfinite(best_wmse)
        and base_wmse > 0.0
        and best_wmse < base_wmse * (1.0 - 1e-6)
        and best_scales != ones
    )
    if not applied:
        return DualAwqScalePlan(
            scales=ones, best_alpha=0.0, best_beta=0.0,
            base_wmse=float(base_wmse), best_wmse=float(base_wmse), applied=False,
        )
    return DualAwqScalePlan(
        scales=tuple(float(s) for s in best_scales),
        best_alpha=float(best_alpha),
        best_beta=float(best_beta),
        base_wmse=float(base_wmse),
        best_wmse=float(best_wmse),
        applied=True,
    )
