"""Spike S11 Hessian-aware offline rounding: GPTQ + SignRound/AutoRound (ADR-0035, #39/#33).

Pure Python standard library plus optional macOS Accelerate (BLAS/LAPACK/vDSP
via ``ctypes``) with a clean pure-Python fallback.  Zero torch/numpy/scipy.
Emits 100% standard ``.amf`` ``q*_affine`` row-major weights: no runtime,
kernel, or format changes.  ``rounding_mode="rco"`` remains the default
everywhere this module is wired in, so existing flows are unchanged.

Hessian files (``AMHES001``) are produced by the Zig
``aminfer collect-imatrix --dump-hessian <path.ahes>`` path: a 24-byte
little-endian header followed by per-tensor upper-triangular float32
Hessians ``H = E[x x^T]`` already normalized by ``1/N``.
"""

from __future__ import annotations

import array
import ctypes
import math
import pathlib
import re
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from aminfer_tools.dual_awq import is_dual_awq_excluded_tensor

HESSIAN_MAGIC = b"AMHES001"
HESSIAN_VERSION = 1
ROUNDING_MODES = ("rco", "gptq", "signround", "gptq+signround")

_HEADER_STRUCT = struct.Struct("<8sIIII")
_AFFINE_GROUP_SIZES = (32, 64, 128)
_SUPPORTED_BITS = (2, 3, 4, 5, 6, 8)
_PACK_BLOCK_CODES = {2: 4, 3: 8, 4: 2, 5: 8, 6: 4, 8: 1}
_F16_PAIR = struct.Struct("<2e")
_MAX_SLAB_ROWS = 4096  # row-slab cap for GPTQ/SignRound on huge matrices (e.g. lm_head)


@dataclass
class HessianEntry:
    """One upper-triangular Hessian record from an ``AMHES001`` file."""

    name: str
    dim: int
    ncall: int
    upper_tri: array.array  # array('f'), row-major upper triangle


# --------------------------------------------------------------------------
# AMHES001 file I/O
# --------------------------------------------------------------------------

def _upper_index(dim: int, i: int) -> int:
    """Offset of diagonal entry ``(i, i)`` in row-major upper-triangle packing."""
    return i * dim - (i * (i - 1)) // 2


def parse_hessian_file(path: pathlib.Path) -> dict[str, HessianEntry]:
    """Parse and strictly validate an ``AMHES001`` Hessian file."""
    p = pathlib.Path(path)
    data = p.read_bytes()
    if len(data) < _HEADER_STRUCT.size:
        raise ValueError(f"Hessian file {p} too small: {len(data)} bytes")
    magic, version, n_entries, reserved, payload_crc32 = _HEADER_STRUCT.unpack_from(data, 0)
    if magic != HESSIAN_MAGIC:
        raise ValueError(f"bad Hessian magic {magic!r}, expected {HESSIAN_MAGIC!r}")
    if version != HESSIAN_VERSION:
        raise ValueError(f"unsupported Hessian version {version}, expected {HESSIAN_VERSION}")
    if reserved != 0:
        raise ValueError(f"Hessian header reserved field must be 0, got {reserved}")
    payload = data[_HEADER_STRUCT.size:]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != payload_crc32:
        raise ValueError("Hessian payload CRC32 mismatch")

    out: dict[str, HessianEntry] = {}
    off = _HEADER_STRUCT.size
    n_bytes = len(data)
    for _ in range(n_entries):
        if off + 4 > n_bytes:
            raise ValueError("truncated Hessian record (name_len)")
        (name_len,) = struct.unpack_from("<I", data, off)
        off += 4
        if name_len <= 0 or off + name_len > n_bytes:
            raise ValueError(f"invalid Hessian name_len {name_len}")
        try:
            name = data[off:off + name_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Hessian tensor name is not valid UTF-8: {exc}") from exc
        off += name_len
        if off + 4 + 8 > n_bytes:
            raise ValueError("truncated Hessian record (dim/ncall)")
        dim, ncall = struct.unpack_from("<IQ", data, off)
        off += 12
        if dim < 1:
            raise ValueError(f"Hessian dim must be >= 1, got {dim} for {name!r}")
        if ncall < 1:
            raise ValueError(f"Hessian ncall must be >= 1, got {ncall} for {name!r}")
        upper_count = dim * (dim + 1) // 2
        need = upper_count * 4
        if off + need > n_bytes:
            raise ValueError(f"truncated Hessian upper triangle for {name!r}")
        upper = array.array("f")
        upper.frombytes(data[off:off + need])
        off += need
        for idx, v in enumerate(upper):
            if not math.isfinite(float(v)):
                raise ValueError(f"Hessian upper-triangle entry {idx} for {name!r} must be finite, got {float(v)}")
        for i in range(dim):
            d = float(upper[_upper_index(dim, i)])
            if d < 0.0:
                raise ValueError(f"Hessian diagonal entry {i} for {name!r} must be finite and >= 0, got {d}")
        out[name] = HessianEntry(name=name, dim=int(dim), ncall=int(ncall), upper_tri=upper)
    if off != n_bytes:
        raise ValueError(f"Hessian file has {n_bytes - off} trailing bytes")
    return out


def write_hessian_file(
    path: pathlib.Path,
    entries: Mapping[str, HessianEntry] | Sequence[HessianEntry],
) -> pathlib.Path:
    """Write an ``AMHES001`` Hessian file (used by tests / tooling)."""
    items: list[HessianEntry]
    if isinstance(entries, Mapping):
        items = list(entries.values())
    else:
        items = list(entries)
    payload = bytearray()
    for entry in items:
        if entry.dim < 1:
            raise ValueError(f"Hessian dim must be >= 1, got {entry.dim} for {entry.name!r}")
        if entry.ncall < 1:
            raise ValueError(f"Hessian ncall must be >= 1, got {entry.ncall} for {entry.name!r}")
        expected = entry.dim * (entry.dim + 1) // 2
        if len(entry.upper_tri) != expected:
            raise ValueError(
                f"Hessian upper_tri length {len(entry.upper_tri)} != {expected} for {entry.name!r}"
            )
        for idx, v in enumerate(entry.upper_tri):
            if not math.isfinite(float(v)):
                raise ValueError(
                    f"Hessian upper-triangle entry {idx} for {entry.name!r} must be finite, got {float(v)}"
                )
        for i in range(entry.dim):
            d = float(entry.upper_tri[_upper_index(entry.dim, i)])
            if d < 0.0:
                raise ValueError(f"Hessian diagonal entry {i} for {entry.name!r} must be finite and >= 0, got {d}")
        name_b = entry.name.encode("utf-8")
        payload += struct.pack("<I", len(name_b))
        payload += name_b
        payload += struct.pack("<IQ", int(entry.dim), int(entry.ncall))
        payload += array.array("f", entry.upper_tri).tobytes()
    crc = zlib.crc32(bytes(payload)) & 0xFFFFFFFF
    header = _HEADER_STRUCT.pack(HESSIAN_MAGIC, HESSIAN_VERSION, len(items), 0, crc)
    p = pathlib.Path(path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(header + bytes(payload))
    return p


# --------------------------------------------------------------------------
# Canonical Hessian key resolution
# --------------------------------------------------------------------------

_LINEAR_ATTN_LEAVES = (
    "k_proj", "v_proj", "g_proj", "a_proj", "b_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
)
_SELF_ATTN_LEAVES = ("k_proj", "v_proj", "q_gate_proj")
_MLP_UP_LEAVES = ("up_proj", "gate_up_proj", "w13")
_MOE_UP_LEAVES = ("gate_proj", "up_proj", "w13", "gate_up_proj")
_MOE_DOWN_LEAVES = ("down_proj", "w2")


def _stem_of(name: str) -> str:
    stem = name
    if stem.startswith("model."):
        stem = stem[len("model."):]
    if stem.endswith(".weight"):
        stem = stem[:-len(".weight")]
    return stem


def _alias_stems(stem: str) -> list[str]:
    """Shared input-projection Hessian aliases for a canonical stem."""
    out: list[str] = []

    def _add(v: str) -> None:
        if v and v not in out:
            out.append(v)

    m = re.match(r"^(.*\.linear_attn)\.(" + "|".join(_LINEAR_ATTN_LEAVES) + r")$", stem)
    if m:
        _add(f"{m.group(1)}.q_proj")
    m = re.match(r"^(.*\.self_attn)\.(" + "|".join(_SELF_ATTN_LEAVES) + r")$", stem)
    if m:
        _add(f"{m.group(1)}.q_proj")
    m = re.match(r"^(.*)\.out_proj$", stem)
    if m:
        _add(f"{m.group(1)}.o_proj")
    m = re.match(r"^(.*\.mlp)\.(" + "|".join(_MLP_UP_LEAVES) + r")$", stem)
    if m:
        _add(f"{m.group(1)}.gate_proj")
    m = re.match(r"^(.*)\.mlp\.gate$", stem)
    if m:
        _add(f"{m.group(1)}.ffn_gate_up_exps")
    m = re.match(r"^(.*)\.mlp\.shared_expert\.(gate_proj|up_proj)$", stem)
    if m:
        _add(f"{m.group(1)}.ffn_gate_up_exps")
    m = re.match(r"^(.*)\.mlp\.experts\.\d+\.(" + "|".join(_MOE_UP_LEAVES) + r")$", stem)
    if m:
        _add(f"{m.group(1)}.ffn_gate_up_exps")
    m = re.match(r"^(.*)\.mlp\.experts\.\d+\.(" + "|".join(_MOE_DOWN_LEAVES) + r")$", stem)
    if m:
        _add(f"{m.group(1)}.ffn_down_exps")
    return out


def resolve_hessian_entry(
    hessian_map: Mapping[str, HessianEntry],
    tensor_name: str,
    cols: int,
    *,
    layer: int | None = None,
    expert: int | None = None,
) -> HessianEntry | None:
    """Resolve the canonical Hessian entry for ``tensor_name`` with width ``cols``.

    Returns ``None`` (fail-safe RCO fallback) on HC-excluded tensors, missing
    entries, or dimension mismatch.  ``layer``/``expert`` are accepted for
    callers that already parsed them; the name itself is authoritative.
    """
    _ = (layer, expert)
    if is_dual_awq_excluded_tensor(tensor_name):
        return None
    if cols <= 0:
        return None
    stem = _stem_of(tensor_name)
    candidates = [stem, *_alias_stems(stem)]
    seen_stems: list[str] = []
    for cand in candidates:
        if cand in seen_stems:
            continue
        seen_stems.append(cand)
        for key in (cand + ".weight", cand, "model." + cand + ".weight", "model." + cand):
            entry = hessian_map.get(key)
            if entry is not None and entry.dim == cols:
                return entry
    return None


# --------------------------------------------------------------------------
# Accelerate loading (clean pure-Python fallback when unavailable)
# --------------------------------------------------------------------------

_ACCEL_CACHE: list[ctypes.CDLL | None] = []
_REQUIRED_ACCEL_SYMBOLS = (
    "cblas_sgemm", "cblas_sger", "cblas_scopy", "cblas_sdot", "cblas_dcopy",
    "vDSP_vadd", "vDSP_vsub", "vDSP_vmul", "vDSP_vsmul", "vDSP_vsadd",
    "vDSP_vclip", "vDSP_vfixu8", "vDSP_vfltu8", "vDSP_vthrsc", "vDSP_vdpsp",
    "vDSP_vspdp", "vDSP_vabs", "vDSP_vneg", "vDSP_vsmsa",
    "dpotrf_", "dpotri_",
)


def _configure_accel(lib: ctypes.CDLL) -> bool:
    vp = ctypes.c_void_p
    cl = ctypes.c_long
    cul = ctypes.c_ulong
    ci = ctypes.c_int
    cf = ctypes.c_float
    try:
        for name in _REQUIRED_ACCEL_SYMBOLS:
            getattr(lib, name)
        lib.cblas_sgemm.argtypes = [ci, ci, ci, ci, ci, ci, cf, vp, ci, vp, ci, cf, vp, ci]
        lib.cblas_sgemm.restype = None
        lib.cblas_sger.argtypes = [ci, ci, ci, cf, vp, ci, vp, ci, vp, ci]
        lib.cblas_sger.restype = None
        lib.cblas_scopy.argtypes = [ci, vp, ci, vp, ci]
        lib.cblas_scopy.restype = None
        lib.cblas_dcopy.argtypes = [ci, vp, ci, vp, ci]
        lib.cblas_dcopy.restype = None
        lib.cblas_sdot.argtypes = [ci, vp, ci, vp, ci]
        lib.cblas_sdot.restype = cf
        _vec3 = [vp, cl, vp, cl, vp, cl, cul]
        for name in ("vDSP_vadd", "vDSP_vsub", "vDSP_vmul"):
            fn = getattr(lib, name)
            fn.argtypes = _vec3
            fn.restype = None
        for name in ("vDSP_vsmul", "vDSP_vsadd"):
            fn = getattr(lib, name)
            fn.argtypes = [vp, cl, vp, vp, cl, cul]
            fn.restype = None
        lib.vDSP_vclip.argtypes = [vp, cl, vp, vp, vp, cl, cul]
        lib.vDSP_vclip.restype = None
        for name in ("vDSP_vfixu8", "vDSP_vfltu8"):
            fn = getattr(lib, name)
            fn.argtypes = [vp, cl, vp, cl, cul]
            fn.restype = None
        lib.vDSP_vthrsc.argtypes = [vp, cl, vp, vp, vp, cl, cul]
        lib.vDSP_vthrsc.restype = None
        lib.vDSP_vdpsp.argtypes = [vp, cl, vp, cl, cul]
        lib.vDSP_vdpsp.restype = None
        lib.vDSP_vspdp.argtypes = [vp, cl, vp, cl, cul]
        lib.vDSP_vspdp.restype = None
        for name in ("vDSP_vabs", "vDSP_vneg"):
            fn = getattr(lib, name)
            fn.argtypes = [vp, cl, vp, cl, cul]
            fn.restype = None
        lib.vDSP_vsmsa.argtypes = [vp, cl, vp, vp, vp, cl, cul]
        lib.vDSP_vsmsa.restype = None
        for name in ("dpotrf_", "dpotri_"):
            fn = getattr(lib, name)
            fn.argtypes = [vp, vp, vp, vp, vp]
            fn.restype = None
    except AttributeError:
        return False
    return True


def _load_accelerate() -> ctypes.CDLL | None:
    if _ACCEL_CACHE:
        return _ACCEL_CACHE[0]
    lib: ctypes.CDLL | None = None
    try:
        cand = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        if _configure_accel(cand):
            lib = cand
    except OSError:
        lib = None
    _ACCEL_CACHE.append(lib)
    return lib


def _f32_ptr(arr: array.array, offset: int = 0) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.buffer_info()[0] + offset * 4)


def _f64_ptr(arr: array.array, offset: int = 0) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.buffer_info()[0] + offset * 8)


def _zeros_f32(n: int) -> array.array:
    return array.array("f", bytes(4 * n)) if n > 0 else array.array("f")


def _zeros_f64(n: int) -> array.array:
    return array.array("d", bytes(8 * n)) if n > 0 else array.array("d")


def _as_f32_array(values: Sequence[float] | array.array) -> array.array:
    if isinstance(values, array.array) and values.typecode == "f":
        return values
    return array.array("f", values)


# --------------------------------------------------------------------------
# Dense Hessian expansion / Dual-AWQ scaling
# --------------------------------------------------------------------------

def _validate_col_scale(col_scale: Sequence[float], dim: int) -> list[float]:
    if len(col_scale) != dim:
        raise ValueError(f"col_scale length {len(col_scale)} != Hessian dim {dim}")
    out = [float(s) for s in col_scale]
    for s in out:
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"col_scale entries must be finite and > 0, got {s}")
    return out


def _scale_dense_sym_inplace(mat: array.array, dim: int, scales: list[float]) -> None:
    """Apply ``H[i,j] /= s_i * s_j`` in place to a row-major symmetric matrix."""
    accel = _load_accelerate()
    if accel is not None:
        scalar = ctypes.c_float(0.0)
        sptr = ctypes.byref(scalar)
        # Row pass: divide row i by s_i.
        for i in range(dim):
            si = scales[i]
            if si == 1.0:
                continue
            scalar.value = 1.0 / si
            accel.vDSP_vsmul(_f32_ptr(mat, i * dim), 1, sptr, _f32_ptr(mat, i * dim), 1, dim)
        # Column pass: divide column j by s_j (strided).
        for j in range(dim):
            sj = scales[j]
            if sj == 1.0:
                continue
            scalar.value = 1.0 / sj
            accel.vDSP_vsmul(_f32_ptr(mat, j), dim, sptr, _f32_ptr(mat, j), dim, dim)
        return
    for i in range(dim):
        si = scales[i]
        base_i = i * dim
        for j in range(dim):
            mat[base_i + j] = float(mat[base_i + j]) / (si * scales[j])


def expand_upper_to_sym_f32(
    entry: HessianEntry,
    col_scale: Sequence[float] | None = None,
) -> array.array:
    """Unpack an upper-triangular Hessian into dense row-major symmetric ``f32``.

    When Dual-AWQ ``col_scale`` ``s_j`` (on ``down_proj``) is supplied, applies
    ``H'[i,j] = H[i,j] / (s_i * s_j)`` so Dual-AWQ and GPTQ/SignRound compose
    without double-weighting.
    """
    dim = int(entry.dim)
    if dim < 1:
        raise ValueError(f"HessianEntry dim must be >= 1, got {dim}")
    expected = dim * (dim + 1) // 2
    if len(entry.upper_tri) != expected:
        raise ValueError(f"Hessian upper_tri length {len(entry.upper_tri)} != {expected} for dim {dim}")
    out = _zeros_f32(dim * dim)
    idx = 0
    upper = entry.upper_tri
    for i in range(dim):
        base_i = i * dim
        for j in range(i, dim):
            v = float(upper[idx])
            idx += 1
            out[base_i + j] = v
            out[j * dim + i] = v
    if col_scale is not None:
        scales = _validate_col_scale(col_scale, dim)
        _scale_dense_sym_inplace(out, dim, scales)
    return out


def scale_hessian_for_awq(
    source: HessianEntry | Sequence[float],
    *args: object,
    col_scale: Sequence[float] | None = None,
    dim: int | None = None,
) -> array.array:
    """Scale a Hessian for Dual-AWQ: ``H'[i,j] = H[i,j] / (s_i * s_j)``.

    Accepts ``(entry, col_scale)``, ``(dense_f32, col_scale)``,
    ``(dense_f32, dim, col_scale)``, or keyword ``dim=``/``col_scale=``.
    """
    scales_arg: Sequence[float] | None = col_scale
    dim_arg: int | None = dim
    if len(args) == 1:
        if scales_arg is not None:
            raise TypeError("scale_hessian_for_awq: col_scale given twice")
        scales_arg = args[0]  # type: ignore[assignment]
    elif len(args) == 2:
        if scales_arg is not None or dim_arg is not None:
            raise TypeError("scale_hessian_for_awq: dim/col_scale given twice")
        dim_arg = int(args[0])  # type: ignore[arg-type]
        scales_arg = args[1]  # type: ignore[assignment]
    elif len(args) > 2:
        raise TypeError(f"scale_hessian_for_awq takes at most 3 positional arguments, got {1 + len(args)}")
    if isinstance(source, HessianEntry):
        return expand_upper_to_sym_f32(source, scales_arg)
    mat_src = _as_f32_array(source)  # type: ignore[arg-type]
    if scales_arg is None:
        return array.array("f", mat_src)
    k = int(dim_arg) if dim_arg is not None else int(math.isqrt(len(mat_src)))
    if k * k != len(mat_src):
        raise ValueError(f"dense Hessian length {len(mat_src)} is not a square matrix")
    out = array.array("f", mat_src)
    scales = _validate_col_scale(scales_arg, k)
    _scale_dense_sym_inplace(out, k, scales)
    return out


# --------------------------------------------------------------------------
# Cholesky of the damped inverse Hessian (GPTQ Hinv)
# --------------------------------------------------------------------------

def _chol_upper_f64(mat: list[float], dim: int) -> list[float] | None:
    """Upper Cholesky factor ``U`` (row-major, zero below diag) or ``None``."""
    u = [0.0] * (dim * dim)
    for i in range(dim):
        ui = i * dim
        for j in range(i, dim):
            s = mat[ui + j]
            # subtract sum_{t<i} U[t,i] * U[t,j]
            acc = 0.0
            for t in range(i):
                acc += u[t * dim + i] * u[t * dim + j]
            s -= acc
            if i == j:
                if not math.isfinite(s) or s <= 0.0:
                    return None
                u[ui + j] = math.sqrt(s)
            else:
                u[ui + j] = s / u[ui + i]
    return u


def _hinv_chol_python(h_sym: array.array, dim: int, lam: float) -> array.array | None:
    mat = [float(v) for v in h_sym]
    for i in range(dim):
        mat[i * dim + i] += lam
    u = _chol_upper_f64(mat, dim)
    if u is None:
        return None
    # Inverse of upper-triangular U.
    x = [0.0] * (dim * dim)
    for j in range(dim):
        for i in range(j, -1, -1):
            if i == j:
                x[i * dim + j] = 1.0 / u[i * dim + i]
            else:
                acc = 0.0
                for t in range(i + 1, j + 1):
                    acc += u[i * dim + t] * x[t * dim + j]
                x[i * dim + j] = -acc / u[i * dim + i]
    # Hinv = X @ X^T (symmetric).
    hinv = [0.0] * (dim * dim)
    for i in range(dim):
        for j in range(i, dim):
            acc = 0.0
            xi = i * dim
            xj = j * dim
            for t in range(j, dim):
                acc += x[xi + t] * x[xj + t]
            hinv[xi + j] = acc
            hinv[xj + i] = acc
    u2 = _chol_upper_f64(hinv, dim)
    if u2 is None:
        return None
    return array.array("f", u2)


def _hinv_chol_lapack(
    accel: ctypes.CDLL,
    h_sym: array.array,
    dim: int,
    lam: float,
) -> array.array | None:
    n = dim * dim
    a = _zeros_f64(n)  # column-major storage of the symmetric damped matrix
    accel.vDSP_vspdp(_f32_ptr(h_sym), 1, _f64_ptr(a), 1, n)
    for i in range(dim):
        a[i * dim + i] += lam
    info = ctypes.c_int(0)
    n_c = ctypes.c_int(dim)
    lda = ctypes.c_int(dim)
    uplo = ctypes.c_char(b"U")
    accel.dpotrf_(
        ctypes.byref(uplo), ctypes.byref(n_c), _f64_ptr(a), ctypes.byref(lda), ctypes.byref(info)
    )
    if info.value != 0:
        return None
    accel.dpotri_(
        ctypes.byref(uplo), ctypes.byref(n_c), _f64_ptr(a), ctypes.byref(lda), ctypes.byref(info)
    )
    if info.value != 0:
        return None
    # Symmetrize: copy each upper column segment into the lower row segment.
    b = array.array("d", a)
    for j in range(1, dim):
        accel.cblas_dcopy(j, _f64_ptr(b, j * dim), 1, _f64_ptr(b, j), dim)
    accel.dpotrf_(
        ctypes.byref(uplo), ctypes.byref(n_c), _f64_ptr(b), ctypes.byref(lda), ctypes.byref(info)
    )
    if info.value != 0:
        return None
    out = _zeros_f32(n)
    tmp_d = _zeros_f64(dim)
    for i in range(dim):
        length = dim - i
        accel.cblas_dcopy(length, _f64_ptr(b, i * dim + i), dim, _f64_ptr(tmp_d), 1)
        accel.vDSP_vdpsp(_f64_ptr(tmp_d), 1, _f32_ptr(out, i * dim + i), 1, length)
    return out


def compute_gptq_hinv_cholesky(
    h_sym_f32: array.array,
    dim: int,
    *,
    damp_ratio: float = 0.01,
) -> array.array:
    """Upper Cholesky factor of ``(H + lambda I)^{-1}`` (GPTQ ``Hinv``).

    ``lambda = max(1e-6, damp_ratio * mean(diag(H)))``; retries with 2x/4x/10x
    dampening when near-singular.  Uses Accelerate LAPACK operated in f64 on
    macOS, with a pure-Python f64 Cholesky fallback elsewhere.
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if not math.isfinite(damp_ratio) or damp_ratio <= 0.0:
        raise ValueError(f"damp_ratio must be finite and > 0, got {damp_ratio}")
    h = _as_f32_array(h_sym_f32)
    if len(h) != dim * dim:
        raise ValueError(f"h_sym_f32 length {len(h)} != {dim * dim} for dim {dim}")
    mean_diag = math.fsum(float(h[i * dim + i]) for i in range(dim)) / dim
    base_lam = max(1e-6, damp_ratio * mean_diag)
    accel = _load_accelerate()
    for mult in (1.0, 2.0, 4.0, 10.0):
        lam = base_lam * mult
        result: array.array | None = None
        if accel is not None:
            result = _hinv_chol_lapack(accel, h, dim, lam)
        else:
            result = _hinv_chol_python(h, dim, lam)
        if result is not None:
            return result
    raise ValueError(
        "Hessian is not symmetric positive definite even after dampening "
        f"(dim={dim}, damp_ratio={damp_ratio})"
    )


# --------------------------------------------------------------------------
# Hessian output loss / plain MSE
# --------------------------------------------------------------------------

def compute_hessian_output_loss(
    w_orig_f32: Sequence[float] | array.array,
    w_hat_f32: Sequence[float] | array.array,
    h_sym_f32: Sequence[float] | array.array,
    n_rows: int,
    k: int,
) -> float:
    """Exact ``tr((What - W) H (What - W)^T) / (n_rows * k)``."""
    if n_rows < 0 or k <= 0:
        raise ValueError(f"invalid shape [{n_rows}, {k}]")
    if n_rows == 0:
        return 0.0
    w = _as_f32_array(w_orig_f32)  # type: ignore[arg-type]
    what = _as_f32_array(w_hat_f32)  # type: ignore[arg-type]
    h = _as_f32_array(h_sym_f32)  # type: ignore[arg-type]
    total = n_rows * k
    if len(w) != total or len(what) != total:
        raise ValueError(f"weight length mismatch for [{n_rows}, {k}]: {len(w)} / {len(what)}")
    if len(h) != k * k:
        raise ValueError(f"Hessian length {len(h)} != {k * k}")
    accel = _load_accelerate()
    if accel is not None:
        delta = _zeros_f32(total)
        accel.vDSP_vsub(_f32_ptr(w), 1, _f32_ptr(what), 1, _f32_ptr(delta), 1, total)  # vDSP_vsub(B,A)=A-B: delta=what-w
        tmp = _zeros_f32(total)
        accel.cblas_sgemm(
            101, 111, 111, n_rows, k, k, 1.0,
            _f32_ptr(delta), k, _f32_ptr(h), k, 0.0, _f32_ptr(tmp), k,
        )
        acc = 0.0
        for r in range(n_rows):
            acc += float(
                accel.cblas_sdot(k, _f32_ptr(delta, r * k), 1, _f32_ptr(tmp, r * k), 1)
            )
        return acc / float(total)
    acc = 0.0
    for r in range(n_rows):
        base = r * k
        delta_row = [float(what[base + j]) - float(w[base + j]) for j in range(k)]
        g_row = [0.0] * k
        for t_idx, d_t in enumerate(delta_row):
            if d_t == 0.0:
                continue
            h_base = t_idx * k
            g_row = [g + d_t * float(h[h_base + j]) for j, g in enumerate(g_row)]
        acc += math.fsum(d * g for d, g in zip(delta_row, g_row))
    return acc / float(total)


def compute_mean_squared_error(
    w_orig_f32: Sequence[float] | array.array,
    w_hat_f32: Sequence[float] | array.array,
) -> float:
    """Mean squared error between two flat float matrices."""
    w = _as_f32_array(w_orig_f32)  # type: ignore[arg-type]
    what = _as_f32_array(w_hat_f32)  # type: ignore[arg-type]
    if len(w) != len(what):
        raise ValueError(f"length mismatch: {len(w)} vs {len(what)}")
    if len(w) == 0:
        return 0.0
    accel = _load_accelerate()
    if accel is not None:
        delta = _zeros_f32(len(w))
        accel.vDSP_vsub(_f32_ptr(w), 1, _f32_ptr(what), 1, _f32_ptr(delta), 1, len(w))  # delta=what-w (see above)
        return float(accel.cblas_sdot(len(w), _f32_ptr(delta), 1, _f32_ptr(delta), 1)) / len(w)
    return math.fsum((float(a) - float(b)) ** 2 for a, b in zip(what, w)) / len(w)


# --------------------------------------------------------------------------
# Code packing / unpacking (standard .amf row-major MLX affine layout)
# --------------------------------------------------------------------------

def _pack_codes_bytes(codes_b: bytes, bits: int) -> bytes:
    if bits not in _PACK_BLOCK_CODES:
        raise ValueError(f"unsupported quant bits {bits}")
    total = len(codes_b)
    if bits == 8:
        return bytes(codes_b)
    per_block = _PACK_BLOCK_CODES[bits]
    block_bytes = per_block * bits // 8
    if total % per_block != 0:
        raise ValueError(f"code count {total} must be a multiple of {per_block} for {bits}-bit packing")
    chunk_codes = max(per_block, 8192)
    out = bytearray()
    for start in range(0, total, chunk_codes):
        chunk = codes_b[start:start + chunk_codes]
        blocks = len(chunk) // per_block
        packed_int = 0
        for j in range(per_block):
            spread = bytearray(blocks * block_bytes)
            spread[0::block_bytes] = chunk[j::per_block]
            packed_int |= int.from_bytes(spread, "little") << (j * bits)
        out += packed_int.to_bytes(blocks * block_bytes, "little")
    return bytes(out)


def _unpack_codes_bytes(packed: bytes, bits: int, total: int) -> bytes:
    if bits not in _PACK_BLOCK_CODES:
        raise ValueError(f"unsupported quant bits {bits}")
    if bits == 8:
        if len(packed) < total:
            raise ValueError("packed 8-bit codes too short")
        return bytes(packed[:total])
    per_block = _PACK_BLOCK_CODES[bits]
    block_bytes = per_block * bits // 8
    if total % per_block != 0:
        raise ValueError(f"code count {total} must be a multiple of {per_block} for {bits}-bit unpacking")
    mask_byte = (1 << bits) - 1
    mask_pattern = bytes([mask_byte]) + bytes(block_bytes - 1)
    codes_out = bytearray(total)
    blocks_total = total // per_block
    chunk_blocks = max(1, 8192 // per_block)
    packed_off = 0
    code_off = 0
    remaining = blocks_total
    while remaining > 0:
        bchunk = min(chunk_blocks, remaining)
        chunk_len = bchunk * block_bytes
        p_int = int.from_bytes(packed[packed_off:packed_off + chunk_len], "little")
        mask_int = int.from_bytes(mask_pattern * bchunk, "little")
        for j in range(per_block):
            masked = (p_int >> (j * bits)) & mask_int
            start_bytes = masked.to_bytes(chunk_len, "little")
            codes_out[code_off + j:code_off + bchunk * per_block:per_block] = start_bytes[0::block_bytes]
        packed_off += chunk_len
        code_off += bchunk * per_block
        remaining -= bchunk
    return bytes(codes_out)


def _validate_quant_args(
    w_f32: Sequence[float] | array.array,
    n_rows: int,
    k: int,
    bits: int,
    group_size: int,
) -> array.array:
    if bits not in _SUPPORTED_BITS:
        raise ValueError(f"unsupported quant bits {bits} (expected one of {_SUPPORTED_BITS})")
    if group_size not in _AFFINE_GROUP_SIZES:
        raise ValueError(f"unsupported quant group_size {group_size} (expected {_AFFINE_GROUP_SIZES})")
    if n_rows < 0:
        raise ValueError(f"n_rows must be non-negative, got {n_rows}")
    if k <= 0 or k % group_size != 0:
        raise ValueError(f"quantized row width k={k} must be a positive multiple of {group_size}")
    w = _as_f32_array(w_f32)  # type: ignore[arg-type]
    if len(w) != n_rows * k:
        raise ValueError(f"w_f32 length {len(w)} != {n_rows * k} for [{n_rows}, {k}]")
    return w


def _validate_col_weights(col_weights: Sequence[float] | None, k: int) -> list[float] | None:
    if col_weights is None:
        return None
    if len(col_weights) != k:
        raise ValueError(f"col_weights length {len(col_weights)} != row width k={k}")
    return [float(v) for v in col_weights]


def _scales_biases_from_params(
    p_bytes: bytes, n_rows: int, k: int, group_size: int
) -> tuple[list[float], list[float]]:
    groups = k // group_size
    expected = n_rows * groups * 4
    if len(p_bytes) != expected:
        raise ValueError(f"scale_bias length {len(p_bytes)} != {expected} for [{n_rows}, {k}] g{group_size}")
    flat = struct.unpack(f"<{n_rows * groups * 2}e", p_bytes) if n_rows else ()
    scales = [float(flat[i * 2]) for i in range(n_rows * groups)]
    biases = [float(flat[i * 2 + 1]) for i in range(n_rows * groups)]
    return scales, biases


def _params_from_scales_biases(scales: Sequence[float], biases: Sequence[float]) -> bytes:
    if len(scales) != len(biases):
        raise ValueError("scales/biases length mismatch")
    flat: list[float] = [0.0] * (2 * len(scales))
    for i, (s, b) in enumerate(zip(scales, biases)):
        flat[2 * i] = float(s)
        flat[2 * i + 1] = float(b)
    return struct.pack(f"<{len(flat)}e", *flat) if flat else b""


def _round_f16_pair(s: float, b: float) -> tuple[float, float]:
    if not math.isfinite(s) or s < 0.0:
        s = 0.0
    elif s > 65504.0:
        s = 65504.0
    if not math.isfinite(b):
        b = 0.0
    elif b > 65504.0:
        b = 65504.0
    elif b < -65504.0:
        b = -65504.0
    return _F16_PAIR.unpack(_F16_PAIR.pack(s, b))


def _expand_scale_bias(
    scales: Sequence[float],
    biases: Sequence[float],
    n_rows: int,
    k: int,
    group_size: int,
) -> tuple[array.array, array.array, array.array]:
    """Per-element ``(s, b, 1/s)`` f32 expansions (``1/s == 0`` when ``s == 0``)."""
    groups = k // group_size
    total = n_rows * k
    accel = _load_accelerate()
    if accel is not None and total > 0:
        # Broadcast via one tiny sgemm per vector: expanded = per-group values
        # [n, groups] @ block-ones [groups, k].  Each output sums exactly one
        # nonzero product, so this is exact and avoids per-segment fills.
        block_ones = _zeros_f32(groups * k)
        for g in range(groups):
            block_ones[g * k + g * group_size:g * k + (g + 1) * group_size] = (
                array.array("f", [1.0]) * group_size
            )

        def _broadcast(values: Sequence[float]) -> array.array:
            src = array.array("f", values)
            out = _zeros_f32(total)
            accel.cblas_sgemm(
                101, 111, 111, n_rows, k, groups, 1.0,
                _f32_ptr(src), groups,
                _f32_ptr(block_ones), k,
                0.0, _f32_ptr(out), k,
            )
            return out

        inv_values = [(1.0 / float(v) if float(v) > 0.0 else 0.0) for v in scales]
        return _broadcast(scales), _broadcast(biases), _broadcast(inv_values)
    s_elem = _zeros_f32(total)
    b_elem = _zeros_f32(total)
    inv_elem = _zeros_f32(total)
    gs = group_size
    for r in range(n_rows):
        base = r * k
        sbase = r * groups
        for g in range(groups):
            s = float(scales[sbase + g])
            b = float(biases[sbase + g])
            seg = slice(base + g * gs, base + (g + 1) * gs)
            s_elem[seg] = array.array("f", [s]) * gs
            b_elem[seg] = array.array("f", [b]) * gs
            inv_elem[seg] = array.array("f", [1.0 / s if s > 0.0 else 0.0]) * gs
    return s_elem, b_elem, inv_elem


def dequantize_qp_to_f32(
    q_bytes: bytes,
    p_bytes: bytes,
    n_rows: int,
    k: int,
    bits: int,
    group_size: int = 64,
) -> array.array:
    """Dequantize standard row-major affine ``(q_bytes, p_bytes)`` to flat f32."""
    if bits not in _SUPPORTED_BITS:
        raise ValueError(f"unsupported quant bits {bits}")
    if group_size not in _AFFINE_GROUP_SIZES:
        raise ValueError(f"unsupported quant group_size {group_size}")
    if k <= 0 or k % group_size != 0 or n_rows < 0:
        raise ValueError(f"invalid geometry [{n_rows}, {k}] g{group_size}")
    total = n_rows * k
    q_expected = n_rows * ((k * bits) // 8)
    if len(q_bytes) != q_expected:
        raise ValueError(f"q_bytes length {len(q_bytes)} != {q_expected} for [{n_rows}, {k}] {bits}-bit")
    scales, biases = _scales_biases_from_params(p_bytes, n_rows, k, group_size)
    if total == 0:
        return array.array("f")
    codes_b = _unpack_codes_bytes(bytes(q_bytes), bits, total)
    accel = _load_accelerate()
    if accel is not None:
        codes_c = ctypes.create_string_buffer(codes_b, total)
        codes_f = _zeros_f32(total)
        accel.vDSP_vfltu8(ctypes.c_void_p(ctypes.addressof(codes_c)), 1, _f32_ptr(codes_f), 1, total)
        s_elem, b_elem, _inv = _expand_scale_bias(scales, biases, n_rows, k, group_size)
        accel.vDSP_vmul(_f32_ptr(codes_f), 1, _f32_ptr(s_elem), 1, _f32_ptr(codes_f), 1, total)
        accel.vDSP_vadd(_f32_ptr(codes_f), 1, _f32_ptr(b_elem), 1, _f32_ptr(codes_f), 1, total)
        return codes_f
    out = array.array("f", bytes(4 * total))
    groups = k // group_size
    for idx in range(total):
        col = idx % k
        row = idx // k
        gi = row * groups + col // group_size
        out[idx] = biases[gi] + codes_b[idx] * scales[gi]
    return out


# --------------------------------------------------------------------------
# Baseline RCO quantization (native when available, Python fallback)
# --------------------------------------------------------------------------

def _baseline_quantize(
    w_f32: array.array,
    n_rows: int,
    k: int,
    bits: int,
    group_size: int,
    use_rco: bool,
    rco_iters: int,
    col_weights: list[float] | None,
) -> tuple[bytes, bytes, float]:
    from aminfer_tools.gsq_rco import (
        _load_native_rco_lib,
        quantize_raw_rows_affine_native,
        quantize_rows_affine,
    )

    if n_rows == 0:
        return b"", b"", 0.0
    if _load_native_rco_lib() is not None:
        return quantize_raw_rows_affine_native(
            w_f32.tobytes(), 0, n_rows, k, bits, group_size,
            use_rco, rco_iters, col_weights,
        )
    rows = [list(w_f32[r * k:(r + 1) * k]) for r in range(n_rows)]
    qb, pb, mse, _mm = quantize_rows_affine(
        rows, bits, group_size=group_size, use_rco=use_rco,
        rco_iters=rco_iters, col_weights=col_weights,
    )
    return qb, pb, mse


def _block_scales_biases(
    block_f32: array.array,
    n_rows: int,
    gs: int,
    bits: int,
    use_rco: bool,
    rco_iters: int,
    col_weights_block: list[float] | None,
) -> tuple[list[float], list[float]]:
    from aminfer_tools.gsq_rco import (
        _load_native_rco_lib,
        quantize_group_rco,
        quantize_raw_rows_affine_native,
    )

    if n_rows == 0:
        return [], []
    if _load_native_rco_lib() is not None:
        _qb, pb, _mse = quantize_raw_rows_affine_native(
            block_f32.tobytes(), 0, n_rows, gs, bits, gs,
            use_rco, rco_iters, col_weights_block,
        )
        flat = struct.unpack(f"<{n_rows * 2}e", pb)
        return (
            [float(flat[i * 2]) for i in range(n_rows)],
            [float(flat[i * 2 + 1]) for i in range(n_rows)],
        )
    scales: list[float] = []
    biases: list[float] = []
    for r in range(n_rows):
        row = list(block_f32[r * gs:(r + 1) * gs])
        if use_rco:
            s, b, _c, _m = quantize_group_rco(row, bits, iters=rco_iters, weights=col_weights_block)
        else:
            from aminfer_tools.gsq_rco import quantize_group_minmax

            s, b, _c, _m = quantize_group_minmax(row, bits)
        scales.append(float(s))
        biases.append(float(b))
    return scales, biases


def _clamp_round_code(x: float, qmax: int) -> int:
    if x <= 0.0:
        return 0
    q = int(x + 0.5)
    return qmax if q > qmax else q


# --------------------------------------------------------------------------
# GPTQ (Hessian-damped, block-64)
# --------------------------------------------------------------------------

def quantize_matrix_gptq(
    w_f32: array.array,
    n_rows: int,
    k: int,
    bits: int,
    group_size: int,
    h_sym_f32: array.array,
    hinv_upper_f32: array.array,
    *,
    use_rco: bool = True,
    rco_iters: int = 3,
    col_weights: Sequence[float] | None = None,
    max_slab_rows: int = _MAX_SLAB_ROWS,
) -> tuple[bytes, bytes, float, float]:
    """Block-64 GPTQ rounding against ``H`` with Cholesky factor ``hinv_upper_f32``.

    Returns ``(q_bytes, p_bytes, rco_loss, gptq_loss)`` where both losses are
    exact Hessian output losses.  Monotonicity is strict: when GPTQ does not
    beat the RCO baseline the baseline bytes are returned instead.

    ``tr((W_hat - W) H (W_hat - W)^T)`` is row-independent, so matrices with
    ``n_rows > max_slab_rows`` (default 4096; e.g. a 248K-row ``lm_head``)
    are processed in independent row slabs and the per-slab losses are
    combined with the exact row-weighted average.  This bounds peak RAM
    regardless of ``n_rows`` with no numerical change per row.
    """
    if max_slab_rows <= 0:
        raise ValueError(f"max_slab_rows must be > 0, got {max_slab_rows}")
    w = _validate_quant_args(w_f32, n_rows, k, bits, group_size)
    h = _as_f32_array(h_sym_f32)
    hinv = _as_f32_array(hinv_upper_f32)
    if len(h) != k * k:
        raise ValueError(f"h_sym_f32 length {len(h)} != {k * k}")
    if len(hinv) != k * k:
        raise ValueError(f"hinv_upper_f32 length {len(hinv)} != {k * k}")
    cw = _validate_col_weights(col_weights, k)
    if n_rows == 0:
        return b"", b"", 0.0, 0.0
    if n_rows > max_slab_rows:
        q_parts: list[bytes] = []
        p_parts: list[bytes] = []
        base_acc = 0.0
        gptq_acc = 0.0
        for r0 in range(0, n_rows, max_slab_rows):
            r1 = min(r0 + max_slab_rows, n_rows)
            slab_w = w[r0 * k:r1 * k]
            q_s, p_s, base_s, gptq_s = quantize_matrix_gptq(
                slab_w, r1 - r0, k, bits, group_size, h, hinv,
                use_rco=use_rco, rco_iters=rco_iters, col_weights=cw,
                max_slab_rows=max_slab_rows,
            )
            q_parts.append(q_s)
            p_parts.append(p_s)
            base_acc += base_s * float(r1 - r0)
            gptq_acc += gptq_s * float(r1 - r0)
        return b"".join(q_parts), b"".join(p_parts), base_acc / float(n_rows), gptq_acc / float(n_rows)
    qmax = (1 << bits) - 1
    groups = k // group_size
    gs = group_size

    base_q, base_p, _base_mse = _baseline_quantize(
        w, n_rows, k, bits, group_size, use_rco, rco_iters, cw
    )
    base_what = dequantize_qp_to_f32(base_q, base_p, n_rows, k, bits, group_size)
    base_loss = compute_hessian_output_loss(w, base_what, h, n_rows, k)

    accel = _load_accelerate()
    scales_all = [0.0] * (n_rows * groups)
    biases_all = [0.0] * (n_rows * groups)
    codes_b: bytes

    if accel is not None:
        codes_b, scales_all, biases_all, gptq_what = _gptq_accel(
            accel, w, n_rows, k, bits, gs, hinv, qmax, use_rco, rco_iters, cw
        )
    else:
        codes_b, scales_all, biases_all = _gptq_python(
            w, n_rows, k, bits, gs, hinv, qmax, use_rco, rco_iters, cw
        )
        gptq_q_tmp = _pack_codes_bytes(codes_b, bits)
        gptq_p_tmp = _params_from_scales_biases(scales_all, biases_all)
        gptq_what = dequantize_qp_to_f32(gptq_q_tmp, gptq_p_tmp, n_rows, k, bits, group_size)

    gptq_loss = compute_hessian_output_loss(w, gptq_what, h, n_rows, k)
    if not math.isfinite(gptq_loss) or gptq_loss >= base_loss:
        return base_q, base_p, base_loss, base_loss
    q_bytes = _pack_codes_bytes(codes_b, bits)
    p_bytes = _params_from_scales_biases(scales_all, biases_all)
    return q_bytes, p_bytes, base_loss, gptq_loss


def _gptq_accel(
    accel: ctypes.CDLL,
    w: array.array,
    n_rows: int,
    k: int,
    bits: int,
    gs: int,
    hinv: array.array,
    qmax: int,
    use_rco: bool,
    rco_iters: int,
    cw: list[float] | None,
) -> tuple[bytes, list[float], list[float], array.array]:
    total = n_rows * k
    groups = k // gs
    scales_all = [0.0] * (n_rows * groups)
    biases_all = [0.0] * (n_rows * groups)
    work = array.array("f", w)
    codes_f_mat = _zeros_f32(total)

    wcol = _zeros_f32(n_rows)
    tmp = _zeros_f32(n_rows)
    codes_f_col = _zeros_f32(n_rows)
    err_col = _zeros_f32(n_rows)
    scale_vec = _zeros_f32(n_rows)
    bias_vec = _zeros_f32(n_rows)
    neg_bias_vec = _zeros_f32(n_rows)
    inv_scale_vec = _zeros_f32(n_rows)
    codes_u8_col = ctypes.create_string_buffer(n_rows)
    zero_f = ctypes.c_float(0.0)
    half_f = ctypes.c_float(0.5)
    qmax_f = ctypes.c_float(float(qmax))
    diag_inv_f = ctypes.c_float(0.0)

    block_f = _zeros_f32(n_rows * gs)

    for b0 in range(0, k, gs):
        b1 = b0 + gs
        gidx = b0 // gs
        for r in range(n_rows):
            block_f[r * gs:(r + 1) * gs] = work[r * k + b0:r * k + b1]
        cw_block = cw[b0:b1] if cw is not None else None
        blk_scales, blk_biases = _block_scales_biases(
            block_f, n_rows, gs, bits, use_rco, rco_iters, cw_block
        )
        for r in range(n_rows):
            s = float(blk_scales[r])
            b = float(blk_biases[r])
            scales_all[r * groups + gidx] = s
            biases_all[r * groups + gidx] = b
            scale_vec[r] = s
            bias_vec[r] = b
            neg_bias_vec[r] = -b
            inv_scale_vec[r] = 1.0 / s if s > 0.0 else 0.0
        err_blk = _zeros_f32(n_rows * gs)
        for j in range(gs):
            col = b0 + j
            accel.cblas_scopy(n_rows, _f32_ptr(work, col), k, _f32_ptr(wcol), 1)
            accel.vDSP_vadd(_f32_ptr(wcol), 1, _f32_ptr(neg_bias_vec), 1, _f32_ptr(tmp), 1, n_rows)
            accel.vDSP_vmul(_f32_ptr(tmp), 1, _f32_ptr(inv_scale_vec), 1, _f32_ptr(tmp), 1, n_rows)
            accel.vDSP_vsadd(_f32_ptr(tmp), 1, ctypes.byref(half_f), _f32_ptr(tmp), 1, n_rows)
            accel.vDSP_vclip(
                _f32_ptr(tmp), 1, ctypes.byref(zero_f), ctypes.byref(qmax_f), _f32_ptr(tmp), 1, n_rows
            )
            accel.vDSP_vfixu8(
                _f32_ptr(tmp), 1, ctypes.c_void_p(ctypes.addressof(codes_u8_col)), 1, n_rows
            )
            accel.vDSP_vfltu8(
                ctypes.c_void_p(ctypes.addressof(codes_u8_col)), 1, _f32_ptr(codes_f_col), 1, n_rows
            )
            accel.cblas_scopy(n_rows, _f32_ptr(codes_f_col), 1, _f32_ptr(codes_f_mat, col), k)
            # what = codes * s + b  (in tmp); err = (wcol - what) / Hinv[col, col]
            accel.vDSP_vmul(_f32_ptr(codes_f_col), 1, _f32_ptr(scale_vec), 1, _f32_ptr(tmp), 1, n_rows)
            accel.vDSP_vadd(_f32_ptr(tmp), 1, _f32_ptr(bias_vec), 1, _f32_ptr(tmp), 1, n_rows)
            accel.vDSP_vsub(_f32_ptr(tmp), 1, _f32_ptr(wcol), 1, _f32_ptr(err_col), 1, n_rows)  # err=wcol-what
            diag = float(hinv[col * k + col])
            diag_inv_f.value = 1.0 / diag if diag != 0.0 else 0.0
            accel.vDSP_vsmul(
                _f32_ptr(err_col), 1, ctypes.byref(diag_inv_f), _f32_ptr(err_col), 1, n_rows
            )
            accel.cblas_scopy(n_rows, _f32_ptr(err_col), 1, _f32_ptr(err_blk, j), gs)
            remaining = gs - j - 1
            if remaining > 0:
                accel.cblas_sger(
                    101, n_rows, remaining, -1.0,
                    _f32_ptr(err_col), 1,
                    _f32_ptr(hinv, col * k + col + 1), 1,
                    _f32_ptr(work, col + 1), k,
                )
        if b1 < k:
            accel.cblas_sgemm(
                101, 111, 111, n_rows, k - b1, gs, -1.0,
                _f32_ptr(err_blk), gs,
                _f32_ptr(hinv, b0 * k + b1), k,
                1.0, _f32_ptr(work, b1), k,
            )

    codes_u8 = ctypes.create_string_buffer(total)
    accel.vDSP_vfixu8(_f32_ptr(codes_f_mat), 1, ctypes.c_void_p(ctypes.addressof(codes_u8)), 1, total)
    codes_b = codes_u8.raw
    # What = codes * s_elem + b_elem (codes_f_mat is integral-valued here).
    s_elem, b_elem, _inv = _expand_scale_bias(scales_all, biases_all, n_rows, k, gs)
    what = array.array("f", codes_f_mat)
    accel.vDSP_vmul(_f32_ptr(what), 1, _f32_ptr(s_elem), 1, _f32_ptr(what), 1, total)
    accel.vDSP_vadd(_f32_ptr(what), 1, _f32_ptr(b_elem), 1, _f32_ptr(what), 1, total)
    return codes_b, scales_all, biases_all, what


def _gptq_python(
    w: array.array,
    n_rows: int,
    k: int,
    bits: int,
    gs: int,
    hinv: array.array,
    qmax: int,
    use_rco: bool,
    rco_iters: int,
    cw: list[float] | None,
) -> tuple[bytes, list[float], list[float]]:
    from aminfer_tools.gsq_rco import quantize_group_minmax, quantize_group_rco

    groups = k // gs
    scales_all = [0.0] * (n_rows * groups)
    biases_all = [0.0] * (n_rows * groups)
    work = array.array("f", w)
    codes_b = bytearray(n_rows * k)
    for b0 in range(0, k, gs):
        b1 = b0 + gs
        gidx = b0 // gs
        cw_block = cw[b0:b1] if cw is not None else None
        blk_scales: list[float] = []
        blk_biases: list[float] = []
        for r in range(n_rows):
            row_vals = list(work[r * k + b0:r * k + b1])
            if use_rco:
                s, b, _c, _m = quantize_group_rco(row_vals, bits, iters=rco_iters, weights=cw_block)
            else:
                s, b, _c, _m = quantize_group_minmax(row_vals, bits)
            blk_scales.append(float(s))
            blk_biases.append(float(b))
            scales_all[r * groups + gidx] = float(s)
            biases_all[r * groups + gidx] = float(b)
        err_blk = [[0.0] * gs for _ in range(n_rows)]
        for j in range(gs):
            col = b0 + j
            diag = float(hinv[col * k + col])
            hinv_row_base = col * k
            for r in range(n_rows):
                idx = r * k + col
                w_val = float(work[idx])
                s = blk_scales[r]
                b = blk_biases[r]
                if s > 0.0:
                    code = _clamp_round_code((w_val - b) / s, qmax)
                    what = b + code * s
                else:
                    code = 0
                    what = b
                codes_b[idx] = code
                err = (w_val - what) / diag if diag != 0.0 else 0.0
                err_blk[r][j] = err
                if err != 0.0:
                    for c in range(col + 1, b1):
                        work[r * k + c] -= err * float(hinv[hinv_row_base + c])
        if b1 < k:
            for r in range(n_rows):
                err_row = err_blk[r]
                base = r * k
                for c in range(b1, k):
                    corr = 0.0
                    for t in range(gs):
                        corr += err_row[t] * float(hinv[(b0 + t) * k + c])
                    work[base + c] -= corr
    return bytes(codes_b), scales_all, biases_all


# --------------------------------------------------------------------------
# SignRound / AutoRound
# --------------------------------------------------------------------------

def _ols_refine(
    w_orig: array.array,
    codes_b: bytes,
    scales: list[float],
    biases: list[float],
    n_rows: int,
    k: int,
    group_size: int,
    col_weights_list: list[float] | None,
    h_diag: list[float],
) -> tuple[list[float], list[float]]:
    """Weighted closed-form OLS ``(s, b)`` refinement per group (fixed codes)."""
    groups = k // group_size
    gs = group_size
    new_scales = list(scales)
    new_biases = list(biases)
    for r in range(n_rows):
        row_base = r * k
        for g in range(groups):
            gi = r * groups + g
            c0 = g * gs
            s_old = scales[gi]
            b_old = biases[gi]
            sw = swq = swq2 = swx = swxq = 0.0
            for t in range(gs):
                col = c0 + t
                wt = col_weights_list[col] if col_weights_list is not None else h_diag[col]
                if not math.isfinite(wt) or wt <= 0.0:
                    wt = 1e-12
                q = float(codes_b[row_base + col])
                x = float(w_orig[row_base + col])
                sw += wt
                swq += wt * q
                swq2 += wt * q * q
                swx += wt * x
                swxq += wt * x * q
            denom = sw * swq2 - swq * swq
            if denom <= 0.0 or sw <= 0.0:
                continue
            s_new_raw = (sw * swxq - swq * swx) / denom
            b_new_raw = (swx - s_new_raw * swq) / sw
            s_new, b_new = _round_f16_pair(s_new_raw, b_new_raw)
            if s_new <= 0.0 or (s_new == s_old and b_new == b_old):
                continue

            def _wmse(sv: float, bv: float) -> float:
                tot = 0.0
                for t in range(gs):
                    col = c0 + t
                    wt = col_weights_list[col] if col_weights_list is not None else h_diag[col]
                    if not math.isfinite(wt) or wt <= 0.0:
                        wt = 1e-12
                    d = float(w_orig[row_base + col]) - (bv + codes_b[row_base + col] * sv)
                    tot += wt * d * d
                return tot

            if _wmse(s_new, b_new) < _wmse(s_old, b_old):
                new_scales[gi] = s_new
                new_biases[gi] = b_new
    return new_scales, new_biases


def quantize_matrix_signround(
    w_f32: array.array,
    n_rows: int,
    k: int,
    bits: int,
    group_size: int,
    h_sym_f32: array.array,
    *,
    iters: int = 24,
    lr_v: float = 0.08,
    use_rco: bool = True,
    rco_iters: int = 3,
    col_weights: Sequence[float] | None = None,
    init_q_bytes: bytes | None = None,
    init_p_bytes: bytes | None = None,
    max_slab_rows: int = _MAX_SLAB_ROWS,
) -> tuple[bytes, bytes, float, float]:
    """SignRound/AutoRound sign-SGD rounding against exact Hessian loss.

    Returns ``(q_bytes, p_bytes, init_loss, best_loss)`` with
    ``best_loss <= init_loss`` always.  Initializes from RCO, or from
    ``init_q_bytes``/``init_p_bytes`` (e.g. GPTQ output in
    ``gptq+signround`` mode) when supplied.

    ``tr((W_hat - W) H (W_hat - W)^T)`` is row-independent, so matrices with
    ``n_rows > max_slab_rows`` (default 4096; e.g. a 248K-row ``lm_head``)
    are processed in independent row slabs (init bytes sliced per slab) and
    the per-slab losses are combined with the exact row-weighted average.
    This bounds peak RAM regardless of ``n_rows`` with no numerical change
    per row.
    """
    if max_slab_rows <= 0:
        raise ValueError(f"max_slab_rows must be > 0, got {max_slab_rows}")
    w = _validate_quant_args(w_f32, n_rows, k, bits, group_size)
    h = _as_f32_array(h_sym_f32)
    if len(h) != k * k:
        raise ValueError(f"h_sym_f32 length {len(h)} != {k * k}")
    cw = _validate_col_weights(col_weights, k)
    if (init_q_bytes is None) != (init_p_bytes is None):
        raise ValueError("init_q_bytes and init_p_bytes must be supplied together")
    if iters < 0:
        raise ValueError(f"iters must be non-negative, got {iters}")
    if not math.isfinite(lr_v) or lr_v < 0.0:
        raise ValueError(f"lr_v must be finite and non-negative, got {lr_v}")
    if n_rows == 0:
        return b"", b"", 0.0, 0.0
    if n_rows > max_slab_rows:
        q_row_bytes = (k * bits) // 8
        p_row_bytes = (k // group_size) * 4
        q_parts: list[bytes] = []
        p_parts: list[bytes] = []
        init_acc = 0.0
        best_acc = 0.0
        for r0 in range(0, n_rows, max_slab_rows):
            r1 = min(r0 + max_slab_rows, n_rows)
            slab_w = w[r0 * k:r1 * k]
            slab_init_q = (
                bytes(init_q_bytes[r0 * q_row_bytes:r1 * q_row_bytes])
                if init_q_bytes is not None else None
            )
            slab_init_p = (
                bytes(init_p_bytes[r0 * p_row_bytes:r1 * p_row_bytes])
                if init_p_bytes is not None else None
            )
            q_s, p_s, init_s, best_s = quantize_matrix_signround(
                slab_w, r1 - r0, k, bits, group_size, h,
                iters=iters, lr_v=lr_v, use_rco=use_rco, rco_iters=rco_iters,
                col_weights=cw, init_q_bytes=slab_init_q, init_p_bytes=slab_init_p,
                max_slab_rows=max_slab_rows,
            )
            q_parts.append(q_s)
            p_parts.append(p_s)
            init_acc += init_s * float(r1 - r0)
            best_acc += best_s * float(r1 - r0)
        return (
            b"".join(q_parts), b"".join(p_parts),
            init_acc / float(n_rows), best_acc / float(n_rows),
        )
    qmax = (1 << bits) - 1
    total = n_rows * k

    if init_q_bytes is not None and init_p_bytes is not None:
        scales, biases = _scales_biases_from_params(init_p_bytes, n_rows, k, group_size)
        init_what = dequantize_qp_to_f32(init_q_bytes, init_p_bytes, n_rows, k, bits, group_size)
        init_codes_b = _unpack_codes_bytes(bytes(init_q_bytes), bits, total)
    else:
        base_q, base_p, _mse = _baseline_quantize(
            w, n_rows, k, bits, group_size, use_rco, rco_iters, cw
        )
        scales, biases = _scales_biases_from_params(base_p, n_rows, k, group_size)
        init_what = dequantize_qp_to_f32(base_q, base_p, n_rows, k, bits, group_size)
        init_codes_b = _unpack_codes_bytes(bytes(base_q), bits, total)
    init_loss = compute_hessian_output_loss(w, init_what, h, n_rows, k)

    accel = _load_accelerate()
    h_diag = [float(h[j * k + j]) for j in range(k)]
    do_ols = total <= 262_144

    if accel is not None:
        best_loss, best_codes_f, best_scales, best_biases = _signround_accel(
            accel, w, h, n_rows, k, bits, group_size, qmax,
            scales, biases, init_codes_b, init_loss,
            iters=iters, lr_v=lr_v, cw=cw, h_diag=h_diag, do_ols=do_ols,
        )
        codes_u8 = ctypes.create_string_buffer(total)
        accel.vDSP_vfixu8(_f32_ptr(best_codes_f), 1, ctypes.c_void_p(ctypes.addressof(codes_u8)), 1, total)
        best_codes_b = codes_u8.raw
    else:
        best_loss, best_codes_b, best_scales, best_biases = _signround_python(
            w, h, n_rows, k, bits, group_size, qmax,
            scales, biases, init_codes_b, init_loss,
            iters=iters, lr_v=lr_v, cw=cw, h_diag=h_diag, do_ols=do_ols,
        )

    if not math.isfinite(best_loss) or best_loss > init_loss:  # defensive; tracking already guarantees this
        best_loss = init_loss
        best_codes_b = init_codes_b
        best_scales, best_biases = scales, biases
    return (
        _pack_codes_bytes(best_codes_b, bits),
        _params_from_scales_biases(best_scales, best_biases),
        init_loss,
        best_loss,
    )


def _greedy_refine_python(
    w: array.array,
    h: array.array,
    codes_b: bytearray,
    what: array.array,
    scales: list[float],
    biases: list[float],
    n_rows: int,
    k: int,
    group_size: int,
    qmax: int,
    h_diag: list[float],
    cur_loss: float,
) -> float:
    """Sequential exact-gain single-code flips (pure-Python SignRound path).

    For a flip of code ``j`` by ``+1`` the exact Hessian-loss change (per row,
    up to the shared ``1/(n*k)`` factor) is ``2*s*G_j + s^2*H_jj`` with
    ``G = (What - W) @ H``; symmetrically for ``-1``.  Flips are applied
    sequentially with ``G`` maintained exactly per row, so every accepted
    flip strictly decreases the loss.  Mutates ``codes_b``/``what`` in place
    and returns the refined loss (recomputed exactly by the caller path).
    """
    groups = k // group_size
    # Expanded per-element scales (small matrices on this fallback path).
    s_list = [0.0] * (n_rows * k)
    for r in range(n_rows):
        for g in range(groups):
            seg = slice(r * k + g * group_size, r * k + (g + 1) * group_size)
            s_list[seg] = [scales[r * groups + g]] * group_size
    for _sweep in range(3):
        saved_codes = bytes(codes_b)
        saved_what = array.array("f", what)
        flips = 0
        for r in range(n_rows):
            base = r * k
            delta_row = [float(what[base + j]) - float(w[base + j]) for j in range(k)]
            g_row: list[float] = []
            for j in range(k):
                g_row.append(math.fsum(delta_row[t] * float(h[t * k + j]) for t in range(k)))
            for j in range(k):
                idx = base + j
                s = s_list[idx]
                if s <= 0.0:
                    continue
                gj = g_row[j]
                hss = s * s * h_diag[j]
                code = int(codes_b[idx])
                best_change = 0
                best_gain = 0.0
                if code < qmax:
                    gain_plus = 2.0 * s * gj + hss
                    if gain_plus < best_gain:
                        best_gain = gain_plus
                        best_change = 1
                if code > 0:
                    gain_minus = -2.0 * s * gj + hss
                    if gain_minus < best_gain:
                        best_gain = gain_minus
                        best_change = -1
                if best_change == 0:
                    continue
                cv = best_change * s
                codes_b[idx] = code + best_change
                what[idx] = float(what[idx]) + cv
                delta_row[j] += cv
                hb = j * k
                g_row = [gv + cv * float(h[hb + t]) for t, gv in enumerate(g_row)]
                flips += 1
        if flips == 0:
            break
        new_loss = compute_hessian_output_loss(w, what, h, n_rows, k)
        if not math.isfinite(new_loss) or new_loss >= cur_loss:
            codes_b[:] = saved_codes
            what[:] = saved_what
            break
        cur_loss = new_loss
    return cur_loss


def _greedy_refine_accel(
    accel: ctypes.CDLL,
    w: array.array,
    h: array.array,
    codes_f_in: array.array,
    scales: list[float],
    biases: list[float],
    n_rows: int,
    k: int,
    group_size: int,
    qmax: int,
    h_diag: list[float],
    cur_loss: float,
) -> tuple[float, array.array]:
    """Batch exact-gain flip sweeps (Accelerate SignRound path).

    A flip by ``-sign(G_j)`` is beneficial iff ``|G_j| > s_j*H_jj/2`` (exact
    gain ``s_j^2*H_jj - 2*s_j*|G_j| < 0``).  Sweeps flip only strongly
    beneficial codes (margin thresholds 1.0, 0.25, 0.0), recompute the exact
    loss, and revert the whole sweep if it did not improve, so the returned
    codes never regress.
    """
    total = n_rows * k
    codes_f = array.array("f", codes_f_in)
    s_elem, b_elem, _inv = _expand_scale_bias(scales, biases, n_rows, k, group_size)
    hh_elem = array.array("f", h_diag) * n_rows if n_rows else array.array("f")
    what = array.array("f", codes_f)
    accel.vDSP_vmul(_f32_ptr(what), 1, _f32_ptr(s_elem), 1, _f32_ptr(what), 1, total)
    accel.vDSP_vadd(_f32_ptr(what), 1, _f32_ptr(b_elem), 1, _f32_ptr(what), 1, total)
    delta = _zeros_f32(total)
    grad = _zeros_f32(total)
    abs_g = _zeros_f32(total)
    thresh = _zeros_f32(total)
    work1 = _zeros_f32(total)
    work2 = _zeros_f32(total)
    work3 = _zeros_f32(total)
    dir_f = _zeros_f32(total)
    allow = _zeros_f32(total)
    change = _zeros_f32(total)
    zero_f = ctypes.c_float(0.0)
    half_f = ctypes.c_float(0.5)
    one_f = ctypes.c_float(1.0)
    thr_half_f = ctypes.c_float(0.5)
    qmax_f = ctypes.c_float(float(qmax))
    neg_half_f = ctypes.c_float(-0.5)
    neg_one_f = ctypes.c_float(-1.0)
    coeff_f = ctypes.c_float(0.0)
    min_thr_f = ctypes.c_float(1e-30)
    max_thr_f = ctypes.c_float(float("inf"))

    for tau in (1.0, 0.25, 0.0):
        accel.vDSP_vsub(_f32_ptr(w), 1, _f32_ptr(what), 1, _f32_ptr(delta), 1, total)  # delta=what-w
        accel.cblas_sgemm(
            101, 111, 111, n_rows, k, k, 1.0,
            _f32_ptr(delta), k, _f32_ptr(h), k, 0.0, _f32_ptr(grad), k,
        )
        # strong01 = (|G| >= coeff*s*Hjj) mapped to {0,1}
        accel.vDSP_vabs(_f32_ptr(grad), 1, _f32_ptr(abs_g), 1, total)
        coeff_f.value = 0.5 * (1.0 + tau)
        accel.vDSP_vmul(_f32_ptr(s_elem), 1, _f32_ptr(hh_elem), 1, _f32_ptr(thresh), 1, total)
        accel.vDSP_vsmul(_f32_ptr(thresh), 1, ctypes.byref(coeff_f), _f32_ptr(thresh), 1, total)
        if tau == 0.0:
            # Clamp thresh to >= 1e-30 so exact 0.0 == 0.0 zero-scale /
            # zero-gradient entries never spuriously flip on the final sweep.
            accel.vDSP_vclip(
                _f32_ptr(thresh), 1, ctypes.byref(min_thr_f), ctypes.byref(max_thr_f),
                _f32_ptr(thresh), 1, total,
            )
        accel.vDSP_vsub(_f32_ptr(thresh), 1, _f32_ptr(abs_g), 1, _f32_ptr(work1), 1, total)  # |G|-thresh
        accel.vDSP_vthrsc(
            _f32_ptr(work1), 1, ctypes.byref(zero_f), ctypes.byref(one_f),
            _f32_ptr(allow), 1, total,
        )  # diff>=0 ? +1 : -1, in `allow` temporarily
        accel.vDSP_vsmsa(
            _f32_ptr(allow), 1, ctypes.byref(half_f), ctypes.byref(half_f),
            _f32_ptr(allow), 1, total,
        )  # strong01 in allow
        # dir = -sign(G); pos01 = (dir+1)/2 into work2, neg01 = (1-dir)/2 into work3
        accel.vDSP_vthrsc(
            _f32_ptr(grad), 1, ctypes.byref(zero_f), ctypes.byref(one_f),
            _f32_ptr(dir_f), 1, total,
        )  # sign(G) (+1 for G>=0)
        accel.vDSP_vneg(_f32_ptr(dir_f), 1, _f32_ptr(dir_f), 1, total)  # dir=-sign(G)
        accel.vDSP_vsmsa(
            _f32_ptr(dir_f), 1, ctypes.byref(half_f), ctypes.byref(half_f),
            _f32_ptr(work2), 1, total,
        )  # pos01
        accel.vDSP_vsmsa(
            _f32_ptr(dir_f), 1, ctypes.byref(neg_half_f), ctypes.byref(half_f),
            _f32_ptr(work3), 1, total,
        )  # neg01
        # plus01 in work1: (qmax-code >= 0.5) ? 1 : 0  == code < qmax
        accel.vDSP_vsmsa(
            _f32_ptr(codes_f), 1, ctypes.byref(neg_one_f), ctypes.byref(qmax_f),
            _f32_ptr(work1), 1, total,
        )  # qmax - 1.0*code into work1 (overwrites diff, no longer needed)
        accel.vDSP_vthrsc(
            _f32_ptr(work1), 1, ctypes.byref(thr_half_f), ctypes.byref(one_f),
            _f32_ptr(work1), 1, total,
        )
        accel.vDSP_vsmsa(
            _f32_ptr(work1), 1, ctypes.byref(half_f), ctypes.byref(half_f),
            _f32_ptr(work1), 1, total,
        )  # plus01
        # minus01 in work3: reuse work3 after folding neg01*minus01 below is
        # avoided by computing minus01 into a fresh reuse of work2's slot:
        # valid = pos01*plus01 + neg01*minus01.  Compute minus01 into work2
        # only after pos01*plus01 has been folded into `valid` (work1 reuse).
        # Step 1: valid = pos01*plus01 -> store in thresh buffer.
        accel.vDSP_vmul(_f32_ptr(work2), 1, _f32_ptr(work1), 1, _f32_ptr(thresh), 1, total)
        # minus01 into work1: (code >= 0.5) ? 1 : 0
        accel.vDSP_vthrsc(
            _f32_ptr(codes_f), 1, ctypes.byref(thr_half_f), ctypes.byref(one_f),
            _f32_ptr(work1), 1, total,
        )
        accel.vDSP_vsmsa(
            _f32_ptr(work1), 1, ctypes.byref(half_f), ctypes.byref(half_f),
            _f32_ptr(work1), 1, total,
        )  # minus01
        accel.vDSP_vmul(_f32_ptr(work3), 1, _f32_ptr(work1), 1, _f32_ptr(work1), 1, total)  # neg01*minus01
        accel.vDSP_vadd(_f32_ptr(thresh), 1, _f32_ptr(work1), 1, _f32_ptr(thresh), 1, total)  # valid
        accel.vDSP_vmul(_f32_ptr(allow), 1, _f32_ptr(thresh), 1, _f32_ptr(allow), 1, total)
        accel.vDSP_vmul(_f32_ptr(dir_f), 1, _f32_ptr(allow), 1, _f32_ptr(change), 1, total)
        flip_mag2 = float(accel.cblas_sdot(total, _f32_ptr(change), 1, _f32_ptr(change), 1))
        if flip_mag2 == 0.0:
            continue
        saved_codes = array.array("f", codes_f)
        accel.vDSP_vadd(_f32_ptr(codes_f), 1, _f32_ptr(change), 1, _f32_ptr(codes_f), 1, total)
        accel.vDSP_vclip(
            _f32_ptr(codes_f), 1, ctypes.byref(zero_f), ctypes.byref(qmax_f),
            _f32_ptr(codes_f), 1, total,
        )
        accel.vDSP_vmul(_f32_ptr(codes_f), 1, _f32_ptr(s_elem), 1, _f32_ptr(what), 1, total)
        accel.vDSP_vadd(_f32_ptr(what), 1, _f32_ptr(b_elem), 1, _f32_ptr(what), 1, total)
        cand_loss = compute_hessian_output_loss(w, what, h, n_rows, k)
        if cand_loss < cur_loss:
            cur_loss = cand_loss
        else:
            codes_f = saved_codes
            accel.vDSP_vmul(_f32_ptr(codes_f), 1, _f32_ptr(s_elem), 1, _f32_ptr(what), 1, total)
            accel.vDSP_vadd(_f32_ptr(what), 1, _f32_ptr(b_elem), 1, _f32_ptr(what), 1, total)
            break
    return cur_loss, codes_f


def _signround_accel(
    accel: ctypes.CDLL,
    w: array.array,
    h: array.array,
    n_rows: int,
    k: int,
    bits: int,
    group_size: int,
    qmax: int,
    scales_in: list[float],
    biases_in: list[float],
    init_codes_b: bytes,
    init_loss: float,
    *,
    iters: int,
    lr_v: float,
    cw: list[float] | None,
    h_diag: list[float],
    do_ols: bool,
) -> tuple[float, array.array, list[float], list[float]]:
    total = n_rows * k
    scales = list(scales_in)
    biases = list(biases_in)
    codes_c = ctypes.create_string_buffer(init_codes_b, total)
    codes_f = _zeros_f32(total)
    accel.vDSP_vfltu8(ctypes.c_void_p(ctypes.addressof(codes_c)), 1, _f32_ptr(codes_f), 1, total)
    s_elem, b_elem, inv_elem = _expand_scale_bias(scales, biases, n_rows, k, group_size)
    what = array.array("f", codes_f)
    accel.vDSP_vmul(_f32_ptr(what), 1, _f32_ptr(s_elem), 1, _f32_ptr(what), 1, total)
    accel.vDSP_vadd(_f32_ptr(what), 1, _f32_ptr(b_elem), 1, _f32_ptr(what), 1, total)

    v_f = _zeros_f32(total)
    delta = _zeros_f32(total)
    grad = _zeros_f32(total)
    sign_f = _zeros_f32(total)
    codes_u8 = ctypes.create_string_buffer(total)
    zero_f = ctypes.c_float(0.0)
    half_f = ctypes.c_float(0.5)
    qmax_f = ctypes.c_float(float(qmax))
    neg_half_f = ctypes.c_float(-0.5)
    pos_half_f = ctypes.c_float(0.5)
    one_f = ctypes.c_float(1.0)
    lr_f = ctypes.c_float(0.0)

    best_loss = float(init_loss)
    best_codes_f = array.array("f", codes_f)
    best_scales = list(scales)
    best_biases = list(biases)

    for t in range(iters):
        accel.vDSP_vsub(_f32_ptr(w), 1, _f32_ptr(what), 1, _f32_ptr(delta), 1, total)  # delta=what-w
        accel.cblas_sgemm(
            101, 111, 111, n_rows, k, k, 1.0,
            _f32_ptr(delta), k, _f32_ptr(h), k, 0.0, _f32_ptr(grad), k,
        )
        acc = 0.0
        for r in range(n_rows):
            acc += float(accel.cblas_sdot(k, _f32_ptr(delta, r * k), 1, _f32_ptr(grad, r * k), 1))
        loss = acc / float(total)
        if loss < best_loss:
            best_loss = loss
            best_codes_f = array.array("f", codes_f)
            best_scales = list(scales)
            best_biases = list(biases)
        lr_t = lr_v * (1.0 - t / iters) if iters > 0 else 0.0
        if lr_t == 0.0:
            break
        accel.vDSP_vthrsc(
            _f32_ptr(grad), 1, ctypes.byref(zero_f), ctypes.byref(one_f),
            _f32_ptr(sign_f), 1, total,
        )
        lr_f.value = -lr_t
        accel.vDSP_vsmul(_f32_ptr(sign_f), 1, ctypes.byref(lr_f), _f32_ptr(sign_f), 1, total)
        accel.vDSP_vadd(_f32_ptr(v_f), 1, _f32_ptr(sign_f), 1, _f32_ptr(v_f), 1, total)
        accel.vDSP_vclip(
            _f32_ptr(v_f), 1, ctypes.byref(neg_half_f), ctypes.byref(pos_half_f),
            _f32_ptr(v_f), 1, total,
        )
        # codes = clamp(round((W - b)/s + v)) into codes_f via grad scratch.
        accel.vDSP_vsub(_f32_ptr(b_elem), 1, _f32_ptr(w), 1, _f32_ptr(grad), 1, total)  # grad=W-b_elem
        accel.vDSP_vmul(_f32_ptr(grad), 1, _f32_ptr(inv_elem), 1, _f32_ptr(grad), 1, total)
        accel.vDSP_vadd(_f32_ptr(grad), 1, _f32_ptr(v_f), 1, _f32_ptr(grad), 1, total)
        accel.vDSP_vsadd(_f32_ptr(grad), 1, ctypes.byref(half_f), _f32_ptr(grad), 1, total)
        accel.vDSP_vclip(
            _f32_ptr(grad), 1, ctypes.byref(zero_f), ctypes.byref(qmax_f),
            _f32_ptr(grad), 1, total,
        )
        accel.vDSP_vfixu8(_f32_ptr(grad), 1, ctypes.c_void_p(ctypes.addressof(codes_u8)), 1, total)
        accel.vDSP_vfltu8(ctypes.c_void_p(ctypes.addressof(codes_u8)), 1, _f32_ptr(codes_f), 1, total)
        accel.vDSP_vmul(_f32_ptr(codes_f), 1, _f32_ptr(s_elem), 1, _f32_ptr(what), 1, total)
        accel.vDSP_vadd(_f32_ptr(what), 1, _f32_ptr(b_elem), 1, _f32_ptr(what), 1, total)

        if do_ols and (t + 1) % 8 == 0 and t + 1 < iters:
            accel.vDSP_vfixu8(
                _f32_ptr(codes_f), 1, ctypes.c_void_p(ctypes.addressof(codes_u8)), 1, total
            )
            new_scales, new_biases = _ols_refine(
                w, codes_u8.raw, scales, biases, n_rows, k, group_size, cw, h_diag
            )
            if new_scales != scales or new_biases != biases:
                scales, biases = new_scales, new_biases
                s_elem, b_elem, inv_elem = _expand_scale_bias(
                    scales, biases, n_rows, k, group_size
                )
                accel.vDSP_vmul(_f32_ptr(codes_f), 1, _f32_ptr(s_elem), 1, _f32_ptr(what), 1, total)
                accel.vDSP_vadd(_f32_ptr(what), 1, _f32_ptr(b_elem), 1, _f32_ptr(what), 1, total)

    final_loss = compute_hessian_output_loss(w, what, h, n_rows, k)
    if final_loss < best_loss:
        best_loss = final_loss
        best_codes_f = array.array("f", codes_f)
        best_scales = list(scales)
        best_biases = list(biases)
    if iters > 0:
        # Exact-gain flip refinement from the best sign-SGD state seen: the
        # simultaneous sign step alone can overshoot under strong Hessian
        # coupling (second-order term), while gain-gated flips are exact.
        greedy_loss, greedy_codes = _greedy_refine_accel(
            accel, w, h, best_codes_f, best_scales, best_biases,
            n_rows, k, group_size, qmax, h_diag, best_loss,
        )
        if greedy_loss < best_loss:
            best_loss = greedy_loss
            best_codes_f = greedy_codes
    return best_loss, best_codes_f, best_scales, best_biases


def _signround_python(
    w: array.array,
    h: array.array,
    n_rows: int,
    k: int,
    bits: int,
    group_size: int,
    qmax: int,
    scales_in: list[float],
    biases_in: list[float],
    init_codes_b: bytes,
    init_loss: float,
    *,
    iters: int,
    lr_v: float,
    cw: list[float] | None,
    h_diag: list[float],
    do_ols: bool,
) -> tuple[float, bytes, list[float], list[float]]:
    total = n_rows * k
    groups = k // group_size
    scales = list(scales_in)
    biases = list(biases_in)
    codes_b = bytearray(init_codes_b)
    v_f = array.array("f", bytes(4 * total))
    what = array.array("f", bytes(4 * total))

    def _expanded() -> tuple[list[float], list[float], list[float]]:
        s_list: list[float] = [0.0] * total
        b_list: list[float] = [0.0] * total
        inv_list: list[float] = [0.0] * total
        for r in range(n_rows):
            for g in range(groups):
                s = scales[r * groups + g]
                seg = slice(r * k + g * group_size, r * k + (g + 1) * group_size)
                s_list[seg] = [s] * group_size
                b_list[seg] = [biases[r * groups + g]] * group_size
                inv_list[seg] = [(1.0 / s if s > 0.0 else 0.0)] * group_size
        return s_list, b_list, inv_list

    s_list, b_list, inv_list = _expanded()
    for idx in range(total):
        what[idx] = b_list[idx] + codes_b[idx] * s_list[idx]

    best_loss = float(init_loss)
    best_codes_b = bytes(codes_b)
    best_scales = list(scales)
    best_biases = list(biases)

    def _gradient_and_loss() -> tuple[array.array, float]:
        grad = array.array("f", bytes(4 * total))
        acc = 0.0
        for r in range(n_rows):
            base = r * k
            delta_row = [float(what[base + j]) - float(w[base + j]) for j in range(k)]
            g_row = [0.0] * k
            for t_idx, d_t in enumerate(delta_row):
                if d_t == 0.0:
                    continue
                h_base = t_idx * k
                g_row = [gv + d_t * float(h[h_base + j]) for j, gv in enumerate(g_row)]
            grad[base:base + k] = array.array("f", g_row)
            acc += math.fsum(d * g for d, g in zip(delta_row, g_row))
        return grad, acc / float(total) if total else 0.0

    for t in range(iters):
        grad, loss = _gradient_and_loss()
        if loss < best_loss:
            best_loss = loss
            best_codes_b = bytes(codes_b)
            best_scales = list(scales)
            best_biases = list(biases)
        lr_t = lr_v * (1.0 - t / iters) if iters > 0 else 0.0
        if lr_t == 0.0:
            break
        for idx in range(total):
            gv = float(grad[idx])
            step = lr_t if gv >= 0.0 else -lr_t
            nv = float(v_f[idx]) - step
            if nv < -0.5:
                nv = -0.5
            elif nv > 0.5:
                nv = 0.5
            v_f[idx] = nv
            s = s_list[idx]
            if s > 0.0:
                code = _clamp_round_code((float(w[idx]) - b_list[idx]) * inv_list[idx] + nv, qmax)
            else:
                code = 0
            codes_b[idx] = code
            what[idx] = b_list[idx] + code * s
        if do_ols and (t + 1) % 8 == 0 and t + 1 < iters:
            new_scales, new_biases = _ols_refine(
                w, bytes(codes_b), scales, biases, n_rows, k, group_size, cw, h_diag
            )
            if new_scales != scales or new_biases != biases:
                scales, biases = new_scales, new_biases
                s_list, b_list, inv_list = _expanded()
                for idx in range(total):
                    what[idx] = b_list[idx] + codes_b[idx] * s_list[idx]

    final_loss = compute_hessian_output_loss(w, what, h, n_rows, k)
    if final_loss < best_loss:
        best_loss = final_loss
        best_codes_b = bytes(codes_b)
        best_scales = list(scales)
        best_biases = list(biases)
    if iters > 0:
        greedy_codes = bytearray(best_codes_b)
        groups_g = k // group_size
        greedy_what = array.array("f", bytes(4 * total))
        for idx in range(total):
            gi = (idx // k) * groups_g + (idx % k) // group_size
            greedy_what[idx] = best_biases[gi] + greedy_codes[idx] * best_scales[gi]
        greedy_loss = _greedy_refine_python(
            w, h, greedy_codes, greedy_what, best_scales, best_biases,
            n_rows, k, group_size, qmax, h_diag, best_loss,
        )
        greedy_loss = compute_hessian_output_loss(w, greedy_what, h, n_rows, k)
        if greedy_loss < best_loss:
            best_loss = greedy_loss
            best_codes_b = bytes(greedy_codes)
    return best_loss, best_codes_b, best_scales, best_biases
