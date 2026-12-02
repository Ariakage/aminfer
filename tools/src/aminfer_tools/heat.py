"""Offline MoE expert activation heat profiler (W8, Milestone M4).

Pure standard-library Python implementation (ADR-0001). Reads `.amf` or
safetensors checkpoints with bounded host memory (`F_NOCACHE` + `os.pread`),
scores MoE router gates (`layers.{l}.mlp.gate`) over either:

1. A recorded router trace JSONL (`{"layer": l, "experts": [...]}`),
2. A token-ID corpus JSONL (`{"token_ids": [...]}` / `{"tokens": [...]}` /
   `{"input_ids": [...]}` / bare JSON int lists), scored against streamed
   `embed_tokens` rows + per-layer routers, or
3. A deterministic built-in representative multilingual/code token sample (fast:
   `< 5 s` on 48-layer `Qwen3-30B-A3B-3bit`),

and emits a schema-v1 JSON heat profile consumed by both `aminfer-tools
pack-amf --heat-profile` and Zig `Qwen3Model` startup loading.
"""

from __future__ import annotations

import collections
import json
import math
import os
import pathlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from aminfer_tools import APPLE_PAGE_SIZE
from aminfer_tools.amf import (
    _SWITCH_MLP_RE,
    META_CONFIG_JSON,
    NO_EXPERT,
    NO_LAYER,
    AmfReader,
    PackedTensorMeta,
    TensorKind,
    _align_up,
    _collect_tensors,
    _quant_bits_for,
    _read_exact,
    _ShardReaders,
    _ShardTensor,
    _to_f16_chunk,
    bf16_bytes_to_f32_list,
    dequantize_q3_row_f32,
    dequantize_q4_row_f32,
    f16_bytes_to_f32_list,
    f32_bytes_to_f32_list,
    interleave_scale_bias_f16,
    resolve_checkpoint,
)

HEAT_SCHEMA_VERSION = 1
DEFAULT_TOP_K = 8
DEFAULT_SAMPLE_TOKENS = 48

_ROUTER_NAME_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.gate(?:\.weight)?$")
_EXPERT_TENSOR_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.")

# Representative token ID anchors spanning ASCII/code syntax, high-frequency
# English/programming BPE merges, multilingual/CJK ranges, and long-tail domain
# vocabulary (calibrated for Qwen3 151,936 vocab; wrapped modulo `vocab_size`
# for smaller synthetic test models).
_REPRESENTATIVE_TOKEN_ANCHORS: tuple[int, ...] = (
    # ASCII / code syntax / whitespace / punctuation / digits
    11, 13, 15, 16, 17, 25, 26, 28, 40, 41, 61, 91, 93, 123, 125, 198,
    # High-frequency English & programming keywords/subwords
    220, 264, 279, 311, 315, 323, 369, 374, 389, 419, 458, 525, 700, 755, 872, 1084,
    # Code / technical / math / structured text subwords
    1493, 1988, 2684, 3452, 4710, 6144, 8192, 11234,
    # Multilingual / CJK / domain-specific vocabulary strata
    16384, 24576, 36864, 52428, 73728, 99840, 120000, 140288,
)


@dataclass(frozen=True)
class LayerHeatProfile:
    layer: int
    total_activations: int
    counts: tuple[int, ...]
    frequencies: tuple[float, ...]
    ranked_hot_to_cold: tuple[int, ...]
    cold_experts: tuple[int, ...]
    dead_experts: tuple[int, ...] = ()
    specialist_experts: tuple[int, ...] = ()
    language_expert_coverage: dict[str, dict[str, object]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "layer": self.layer,
            "total_activations": self.total_activations,
            "counts": list(self.counts),
            "frequencies": list(self.frequencies),
            "ranked_hot_to_cold": list(self.ranked_hot_to_cold),
            "cold_experts": list(self.cold_experts),
            "dead_experts": list(self.dead_experts),
            "specialist_experts": list(self.specialist_experts),
            "language_expert_coverage": self.language_expert_coverage,
        }


@dataclass(frozen=True)
class ExpertHeatProfile:
    schema_version: int
    model_id: str
    source_path: str
    calibration_mode: str
    sample_tokens: int
    num_layers: int
    num_experts: int
    top_k: int
    cold_experts_per_layer: int | None
    wired_budget_mib: float | None
    total_hot_experts: int
    total_cold_experts: int
    estimated_wired_bytes: int
    estimated_cold_bytes: int
    cold_spec_arg: str
    layers: tuple[LayerHeatProfile, ...]
    dead_experts: dict[int, tuple[int, ...]] = field(default_factory=dict)
    specialist_experts: dict[int, tuple[int, ...]] = field(default_factory=dict)
    language_expert_coverage: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "source_path": self.source_path,
            "calibration_mode": self.calibration_mode,
            "sample_tokens": self.sample_tokens,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "cold_experts_per_layer": self.cold_experts_per_layer,
            "wired_budget_mib": self.wired_budget_mib,
            "total_hot_experts": self.total_hot_experts,
            "total_cold_experts": self.total_cold_experts,
            "estimated_wired_bytes": self.estimated_wired_bytes,
            "estimated_cold_bytes": self.estimated_cold_bytes,
            "cold_spec_arg": self.cold_spec_arg,
            "dead_experts": {str(l): list(es) for l, es in self.dead_experts.items()},
            "specialist_experts": {str(l): list(es) for l, es in self.specialist_experts.items()},
            "language_expert_coverage": self.language_expert_coverage,
            "layers": [lp.to_dict() for lp in self.layers],
        }


def _rms_normalize(vec: list[float], eps: float = 1e-6) -> list[float]:
    n = len(vec)
    if n == 0:
        return []
    mean_sq = math.sumprod(vec, vec) / n
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [v * inv_rms for v in vec]


def _select_topk_indices(scores: Sequence[float], top_k: int) -> list[int]:
    """Select `top_k` indices with largest score (deterministic tie-break by lower index)."""
    n = len(scores)
    k = min(top_k, n)
    if k <= 0:
        return []
    if k == n:
        return sorted(range(n), key=lambda idx: (-scores[idx], idx))
    # Partial selection via sorted indices; n is typically 8..256 so sort is < 20 us.
    return sorted(range(n), key=lambda idx: (-scores[idx], idx))[:k]


def _default_sample_token_ids(vocab_size: int, count: int) -> list[int]:
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    target = min(max(1, count), vocab_size)
    chosen: list[int] = []
    seen: set[int] = set()
    for anchor in _REPRESENTATIVE_TOKEN_ANCHORS:
        tid = anchor % vocab_size
        if tid not in seen:
            seen.add(tid)
            chosen.append(tid)
            if len(chosen) >= target:
                return chosen
    # Deterministically stride across remaining vocabulary if count > len(anchors).
    step = max(1, vocab_size // target)
    cur = 0
    while len(chosen) < target:
        tid = cur % vocab_size
        if tid not in seen:
            seen.add(tid)
            chosen.append(tid)
        cur += step
        if cur >= vocab_size * 2:
            # Linear sweep fallback if step and vocab_size share a common divisor.
            for fallback_tid in range(vocab_size):
                if fallback_tid not in seen:
                    seen.add(fallback_tid)
                    chosen.append(fallback_tid)
                    if len(chosen) >= target:
                        break
            break
    return chosen


def _synthetic_probe_vectors(hidden_size: int, count: int) -> list[list[float]]:
    """Deterministic normalized cosine/Walsh-like probe vectors when embed_tokens is absent."""
    probes: list[list[float]] = []
    inv_sqrt_h = 1.0 / math.sqrt(hidden_size)
    for p in range(count):
        freq = (p + 1) * math.pi / (hidden_size + 1)
        phase = 0.37 * (p + 1)
        vec = [math.cos(freq * (j + 0.5) + phase) * inv_sqrt_h for j in range(hidden_size)]
        probes.append(_rms_normalize(vec))
    return probes


class _ModelHeatSource:
    """Unified bounded-RAM view over `.amf` or safetensors routers and embeddings."""

    def __init__(self, path: pathlib.Path, *, model_id: str | None = None, group_size: int = 64) -> None:
        self.path = pathlib.Path(path)
        self.group_size = group_size
        self._amf: AmfReader | None = None
        self._shard_readers: _ShardReaders | None = None
        self._st_routers: dict[int, tuple[_ShardTensor, _ShardTensor | None, _ShardTensor | None]] = {}
        self._st_embed: tuple[_ShardTensor, _ShardTensor | None, _ShardTensor | None] | None = None
        self._amf_routers: dict[int, PackedTensorMeta] = {}
        self._amf_embed: PackedTensorMeta | None = None

        self.non_expert_bytes: int = 0
        self.expert_bytes: dict[tuple[int, int], int] = {}
        self.default_top_k: int | None = None
        self.loop_schedule: tuple[int, int, int] | None = None

        if self.path.is_file() and self.path.suffix.lower() == ".amf":
            self._init_from_amf(model_id)
        else:
            self._init_from_safetensors(model_id)

        if not self.layer_ids:
            raise ValueError(f"no MoE router tensors (layers.*.mlp.gate) found in {self.path}")

    @staticmethod
    def _extract_loop_schedule_from_cfg(cfg: object) -> tuple[int, int, int] | None:
        if not isinstance(cfg, dict):
            return None
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        lc = tc.get("loop_config") or cfg.get("loop_schedule")
        if not isinstance(lc, dict):
            return None
        cs = int(lc.get("core_start", lc.get("start_layer", 0)) or 0)
        ce = int(lc.get("core_end", lc.get("end_layer", 0)) or 0)
        np = int(lc.get("num_passes", lc.get("max_loops", 1)) or 1)
        if ce > cs and np > 1:
            return (cs, ce, np)
        return None

    def _init_from_amf(self, model_id_override: str | None) -> None:
        self._amf = AmfReader(self.path)
        self.model_id = model_id_override or self._amf.header.model_id or self.path.stem
        for entry in self._amf.entries:
            if entry.kind == TensorKind.METADATA and entry.name == META_CONFIG_JSON:
                try:
                    cfg_obj = json.loads(self._amf.read_metadata_bytes(META_CONFIG_JSON).decode("utf-8"))
                    self.loop_schedule = self._extract_loop_schedule_from_cfg(cfg_obj)
                    if isinstance(cfg_obj, dict) and "num_experts_per_tok" in cfg_obj:
                        self.default_top_k = int(cfg_obj["num_experts_per_tok"])
                except (UnicodeDecodeError, ValueError):
                    pass
                continue
            if entry.kind == TensorKind.ROUTER:
                if entry.name.endswith(".bias") and len(entry.shape) == 1:
                    pass
                elif entry.layer == NO_LAYER or len(entry.shape) != 2:
                    raise ValueError(f"malformed router tensor {entry.name!r} in {self.path}")
                else:
                    self._amf_routers[entry.layer] = entry
            elif entry.kind == TensorKind.EMBEDDING and self._amf_embed is None:
                if len(entry.shape) == 2:
                    self._amf_embed = entry

            if entry.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT) or entry.expert != NO_EXPERT:
                key = (entry.layer, entry.expert)
                self.expert_bytes[key] = self.expert_bytes.get(key, 0) + entry.blob_bytes
            else:
                self.non_expert_bytes += entry.blob_bytes

        if self.loop_schedule is None:
            sibling_cfg = self.path.parent / "config.json"
            if sibling_cfg.is_file():
                try:
                    self.loop_schedule = self._extract_loop_schedule_from_cfg(
                        json.loads(sibling_cfg.read_text(encoding="utf-8"))
                    )
                except (OSError, ValueError):
                    pass

        self.layer_ids = sorted(self._amf_routers.keys())
        if self.layer_ids:
            first = self._amf_routers[self.layer_ids[0]]
            self.num_experts, self.hidden_size = first.shape
            for lid in self.layer_ids[1:]:
                sh = self._amf_routers[lid].shape
                if sh != (self.num_experts, self.hidden_size):
                    raise ValueError(
                        f"inconsistent router shapes: layer {self.layer_ids[0]} has {first.shape}, "
                        f"layer {lid} has {sh}"
                    )
        else:
            self.num_experts = 0
            self.hidden_size = 0
        self.vocab_size = self._amf_embed.shape[0] if self._amf_embed is not None else None

    def _init_from_safetensors(self, model_id_override: str | None) -> None:
        resolved = resolve_checkpoint(self.path)
        if resolved.config_path is not None:
            cfg = json.loads(resolved.config_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                self.loop_schedule = self._extract_loop_schedule_from_cfg(cfg)
                tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
                if "num_experts_per_tok" in cfg:
                    self.default_top_k = int(cfg["num_experts_per_tok"])
                elif isinstance(tc, dict) and "num_experts_per_tok" in tc:
                    self.default_top_k = int(tc["num_experts_per_tok"])
                qcfg = cfg.get("quantization") or cfg.get("quantization_config")
                if isinstance(qcfg, dict) and "group_size" in qcfg:
                    self.group_size = int(qcfg["group_size"])
        self.model_id = model_id_override or (
            self.path.name if self.path.is_dir() else self.path.parent.name or self.path.stem
        )
        tensors = _collect_tensors(resolved.shard_paths)
        self._shard_readers = _ShardReaders()

        quant_prefixes: set[str] = set()
        for name in tensors:
            if name.endswith(".scales"):
                prefix = name[: -len(".scales")]
                if f"{prefix}.weight" in tensors and f"{prefix}.biases" in tensors:
                    quant_prefixes.add(prefix)

        consumed: set[str] = set()
        for prefix in sorted(quant_prefixes):
            w = tensors[f"{prefix}.weight"]
            s = tensors[f"{prefix}.scales"]
            b = tensors[f"{prefix}.biases"]
            consumed.update((w.name, s.name, b.name))
            rm = _ROUTER_NAME_RE.match(prefix)
            if rm is not None:
                self._st_routers[int(rm.group(1))] = (w, s, b)
            elif prefix in ("embed_tokens", "model.embed_tokens") and self._st_embed is None:
                self._st_embed = (w, s, b)

            # Estimate 16 KiB-aligned AMF blob sizes for wired-budget calculations.
            sw = _SWITCH_MLP_RE.match(prefix)
            if sw is not None and len(w.shape) == 3:
                num_e = w.shape[0]
                layer = int(sw.group(1))
                w_step = w.length // num_e
                s_step = (s.length // num_e) // (2 if s.dtype in ("F16", "BF16") else 4) * 4
                blob_sz = _align_up(_align_up(w_step, 64) + s_step, APPLE_PAGE_SIZE)
                for e in range(num_e):
                    self.expert_bytes[(layer, e)] = self.expert_bytes.get((layer, e), 0) + blob_sz
            else:
                em = _EXPERT_TENSOR_RE.match(prefix)
                params_sz = (s.length // (2 if s.dtype in ("F16", "BF16") else 4)) * 4
                blob_sz = _align_up(_align_up(w.length, 64) + params_sz, APPLE_PAGE_SIZE)
                if em is not None:
                    key = (int(em.group(1)), int(em.group(2)))
                    self.expert_bytes[key] = self.expert_bytes.get(key, 0) + blob_sz
                else:
                    self.non_expert_bytes += blob_sz

        for name, t in tensors.items():
            if name in consumed:
                continue
            if name.startswith(("mtp.", "model.mtp.", "visual.", "model.visual.")) or ".ple_embedding.ngram_embedding." in name:
                continue
            if name.endswith((".weight_scale", ".weight_scale_inv", ".scale_inv")):
                continue
            rm = _ROUTER_NAME_RE.match(name)
            if rm is not None and int(rm.group(1)) not in self._st_routers:
                self._st_routers[int(rm.group(1))] = (t, None, None)
            elif name in (
                "embed_tokens.weight",
                "model.embed_tokens.weight",
                "language_model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
            ) and self._st_embed is None:
                self._st_embed = (t, None, None)

            base = name.removesuffix(".weight")
            sw = _SWITCH_MLP_RE.match(base)
            if sw is not None and len(t.shape) == 3:
                num_e = t.shape[0]
                layer = int(sw.group(1))
                blob_sz = _align_up(t.length // num_e, APPLE_PAGE_SIZE)
                for e in range(num_e):
                    self.expert_bytes[(layer, e)] = self.expert_bytes.get((layer, e), 0) + blob_sz
            else:
                em = _EXPERT_TENSOR_RE.match(name)
                blob_sz = _align_up(max(t.length, 1), APPLE_PAGE_SIZE)
                if em is not None:
                    key = (int(em.group(1)), int(em.group(2)))
                    self.expert_bytes[key] = self.expert_bytes.get(key, 0) + blob_sz
                else:
                    self.non_expert_bytes += blob_sz

        self.layer_ids = sorted(self._st_routers.keys())
        if self.layer_ids:
            w0, s0, _ = self._st_routers[self.layer_ids[0]]
            self.num_experts, self.hidden_size = self._st_tensor_2d_shape(w0, s0)
        else:
            self.num_experts = 0
            self.hidden_size = 0
        if self._st_embed is not None:
            ew, es, _ = self._st_embed
            self.vocab_size = self._st_tensor_2d_shape(ew, es)[0]
        else:
            self.vocab_size = None

    def _st_tensor_2d_shape(self, w: _ShardTensor, s: _ShardTensor | None) -> tuple[int, int]:
        if len(w.shape) != 2:
            raise ValueError(f"expected 2D tensor for {w.name!r}, got {w.shape}")
        if s is not None:
            return (w.shape[0], s.shape[1] * self.group_size)
        return (w.shape[0], w.shape[1])

    def __enter__(self) -> _ModelHeatSource:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._amf is not None:
            self._amf.close()
            self._amf = None
        if self._shard_readers is not None:
            self._shard_readers.close()
            self._shard_readers = None

    def _read_st_rows_f32(
        self,
        triple: tuple[_ShardTensor, _ShardTensor | None, _ShardTensor | None],
        row_indices: Sequence[int],
    ) -> list[list[float]]:
        assert self._shard_readers is not None
        w, s, b = triple
        n_rows, k = self._st_tensor_2d_shape(w, s)
        w_fh = self._shard_readers.get(w.path)
        out: list[list[float]] = []

        if s is not None and b is not None:
            bits, _dtype = _quant_bits_for(w.name, w.shape[1], s.shape[1], self.group_size)
            row_w_bytes = w.length // n_rows
            row_s_bytes = s.length // n_rows
            s_fh = self._shard_readers.get(s.path)
            b_fh = self._shard_readers.get(b.path)
            deq = dequantize_q3_row_f32 if bits == 3 else dequantize_q4_row_f32
            for r in row_indices:
                if r < 0 or r >= n_rows:
                    raise IndexError(f"row {r} out of bounds for {w.name!r} with {n_rows} rows")
                w_raw = _read_exact(w_fh, w.offset + r * row_w_bytes, row_w_bytes)
                s_raw = _read_exact(s_fh, s.offset + r * row_s_bytes, row_s_bytes)
                b_raw = _read_exact(b_fh, b.offset + r * row_s_bytes, row_s_bytes)
                params_f16 = interleave_scale_bias_f16(
                    _to_f16_chunk(s_raw, s.dtype, f"{w.name} scales"),
                    _to_f16_chunk(b_raw, b.dtype, f"{w.name} biases"),
                )
                out.append(deq(w_raw, params_f16, k, group_size=self.group_size))
            return out

        row_bytes = w.length // n_rows
        for r in row_indices:
            if r < 0 or r >= n_rows:
                raise IndexError(f"row {r} out of bounds for {w.name!r} with {n_rows} rows")
            raw = _read_exact(w_fh, w.offset + r * row_bytes, row_bytes)
            if w.dtype == "F16":
                out.append(f16_bytes_to_f32_list(raw))
            elif w.dtype == "BF16":
                out.append(bf16_bytes_to_f32_list(raw))
            elif w.dtype == "F32":
                out.append(f32_bytes_to_f32_list(raw))
            else:
                raise ValueError(f"unsupported router/embedding dtype {w.dtype} for {w.name!r}")
        return out

    def read_router_f32(self, layer: int) -> list[list[float]]:
        if self._amf is not None:
            return self._amf.read_matrix_f32(self._amf_routers[layer])
        triple = self._st_routers[layer]
        return self._read_st_rows_f32(triple, range(self.num_experts))

    def read_embed_rows_f32(self, token_ids: Sequence[int]) -> list[list[float]] | None:
        if self._amf is not None:
            if self._amf_embed is None:
                return None
            return self._amf.read_rows_f32(self._amf_embed, token_ids)
        if self._st_embed is None:
            return None
        return self._read_st_rows_f32(self._st_embed, token_ids)


def _resolve_calibration_paths(
    calibration_jsonl: pathlib.Path | str | Sequence[pathlib.Path | str],
) -> list[pathlib.Path]:
    raw_items: Sequence[pathlib.Path | str]
    if isinstance(calibration_jsonl, (str, pathlib.Path)):
        raw_items = (calibration_jsonl,)
    else:
        raw_items = calibration_jsonl
    resolved: list[pathlib.Path] = []
    for item in raw_items:
        p = pathlib.Path(item)
        if p.is_dir():
            files = sorted(f for f in p.glob("*.jsonl") if f.is_file())
            if not files:
                raise ValueError(f"calibration directory {p} contains no *.jsonl files")
            resolved.extend(files)
        else:
            if not p.is_file():
                raise ValueError(f"calibration JSONL path does not exist: {p}")
            resolved.append(p)
    if not resolved:
        raise ValueError("calibration_jsonl must specify at least one file or directory")
    return resolved


def _fold_loop_layer(layer_idx: int, loop_schedule: tuple[int, int, int] | None) -> int:
    if loop_schedule is None:
        return layer_idx
    core_start, core_end, num_passes = loop_schedule
    core_len = core_end - core_start
    if core_len <= 0 or num_passes <= 1 or layer_idx < core_start:
        return layer_idx
    loop_end_step = core_start + core_len * num_passes
    if layer_idx < loop_end_step:
        return core_start + ((layer_idx - core_start) % core_len)
    return core_end + (layer_idx - loop_end_step)


def _parse_calibration_jsonl(
    calibration_jsonl: pathlib.Path | str | Sequence[pathlib.Path | str],
) -> tuple[
    str,
    dict[int, list[tuple[list[int], int]]],
    collections.Counter[int],
    dict[str, dict[int, list[tuple[list[int], int]]]],
]:
    """Parse calibration JSONL file(s) or directory into router traces or token-ID frequencies.

    Returns `(mode, router_traces, token_counter, lang_router_traces)` where `mode` is
    `"router_trace"` or `"token_jsonl"`.
    """
    paths = _resolve_calibration_paths(calibration_jsonl)
    router_traces: dict[int, list[tuple[list[int], int]]] = collections.defaultdict(list)
    lang_router_traces: dict[str, dict[int, list[tuple[list[int], int]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    token_counter: collections.Counter[int] = collections.Counter()
    mode: str | None = None

    for path in paths:
        with path.open("rb") as probe_fh:
            magic4 = probe_fh.read(4)
        if magic4 == b"GGUF":
            import struct as _struct

            from aminfer_tools.gguf import read_gguf_header

            if mode is None:
                mode = "router_trace"
            elif mode != "router_trace":
                raise ValueError(f"{path}: cannot mix GGUF imatrix expert counts with token-ID records")
            g = read_gguf_header(path)
            cnt_re = re.compile(r"^blk\.(\d+)\.(ffn_down_exps|ffn_gate_exps|ffn_gate_up_exps)\.weight\.counts$")
            chosen_by_layer: dict[int, object] = {}
            for gt in g.tensors:
                m_cnt = cnt_re.match(gt.name)
                if m_cnt is None or gt.ggml_type != 0 or gt.numel <= 1:
                    continue
                l_id = int(m_cnt.group(1))
                if l_id not in chosen_by_layer or m_cnt.group(2) == "ffn_down_exps":
                    chosen_by_layer[l_id] = gt
            if not chosen_by_layer:
                raise ValueError(f"GGUF imatrix {path} contains no per-expert blk.*.ffn_*_exps.weight.counts tensors")
            with path.open("rb") as gfh:
                for l_id, gt in sorted(chosen_by_layer.items()):
                    gfh.seek(g.data_offset + gt.offset)  # type: ignore[attr-defined]
                    numel = int(gt.numel)  # type: ignore[attr-defined]
                    vals = _struct.unpack(f"<{numel}f", gfh.read(numel * 4))
                    for e_idx, fv in enumerate(vals):
                        w_cnt = int(round(fv)) if math.isfinite(fv) and fv > 0.0 else 0
                        if w_cnt > 0:
                            router_traces[l_id].append(([e_idx], w_cnt))
            continue

        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc

                if isinstance(obj, list):
                    if mode is None:
                        mode = "token_jsonl"
                    elif mode != "token_jsonl":
                        raise ValueError(f"{path}:{line_no}: cannot mix router-trace and token-ID records")
                    for tok in obj:
                        if not isinstance(tok, int) or isinstance(tok, bool) or tok < 0:
                            raise ValueError(f"{path}:{line_no}: invalid token ID {tok!r}")
                        token_counter[tok] += 1
                    continue

                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object or int list")

                if "layer" in obj and "experts" in obj:
                    if mode is None:
                        mode = "router_trace"
                    elif mode != "router_trace":
                        raise ValueError(f"{path}:{line_no}: cannot mix router-trace and token-ID records")
                    layer = int(obj["layer"])
                    weight = int(obj.get("weight", obj.get("count", 1)))
                    if weight <= 0:
                        raise ValueError(f"{path}:{line_no}: weight/count must be positive, got {weight}")
                    raw_lang = obj.get("language")
                    lang: str | None = None
                    if isinstance(raw_lang, str) and raw_lang.strip():
                        lang = raw_lang.strip().lower()
                    raw_experts = obj["experts"]
                    if not isinstance(raw_experts, list):
                        raise ValueError(f"{path}:{line_no}: 'experts' must be a list")
                    if raw_experts and isinstance(raw_experts[0], list):
                        for sub in raw_experts:
                            if not isinstance(sub, list):
                                raise ValueError(f"{path}:{line_no}: malformed nested 'experts' list")
                            ex_list = [int(e) for e in sub]
                            router_traces[layer].append((ex_list, weight))
                            if lang is not None:
                                lang_router_traces[lang][layer].append((ex_list, weight))
                    else:
                        ex_list = [int(e) for e in raw_experts]
                        router_traces[layer].append((ex_list, weight))
                        if lang is not None:
                            lang_router_traces[lang][layer].append((ex_list, weight))
                    continue

                tok_key = None
                for candidate in ("token_ids", "tokens", "input_ids"):
                    if candidate in obj:
                        tok_key = candidate
                        break
                if tok_key is not None:
                    if mode is None:
                        mode = "token_jsonl"
                    elif mode != "token_jsonl":
                        raise ValueError(f"{path}:{line_no}: cannot mix router-trace and token-ID records")
                    raw_toks = obj[tok_key]
                    if not isinstance(raw_toks, list):
                        raise ValueError(f"{path}:{line_no}: {tok_key!r} must be a list of token IDs")
                    weight = int(obj.get("weight", obj.get("count", 1)))
                    if weight <= 0:
                        raise ValueError(f"{path}:{line_no}: weight/count must be positive, got {weight}")
                    for tok in raw_toks:
                        if not isinstance(tok, int) or isinstance(tok, bool) or tok < 0:
                            raise ValueError(f"{path}:{line_no}: invalid token ID {tok!r}")
                        token_counter[tok] += weight
                    continue

                raise ValueError(
                    f"{path}:{line_no}: expected {{'layer', 'experts'}} or {{'token_ids'|'tokens'|'input_ids'}}"
                )

    if mode is None:
        raise ValueError(f"calibration JSONL {paths[0]} contains no records")
    return mode, router_traces, token_counter, lang_router_traces


def compute_expert_heat(
    input_path: pathlib.Path,
    *,
    calibration_jsonl: pathlib.Path | str | Sequence[pathlib.Path | str] | None = None,
    top_k: int | None = None,
    cold_experts_per_layer: int | None = None,
    wired_budget_mib: float | None = None,
    slot_reserve_mib: float = 0.0,
    sample_tokens: int = DEFAULT_SAMPLE_TOKENS,
    model_id: str | None = None,
    group_size: int = 64,
) -> ExpertHeatProfile:
    """Compute per-layer MoE expert activation heat statistics and hot/cold split."""
    if cold_experts_per_layer is not None and wired_budget_mib is not None:
        raise ValueError("specify at most one of cold_experts_per_layer and wired_budget_mib")
    if sample_tokens <= 0:
        raise ValueError(f"sample_tokens must be positive, got {sample_tokens}")
    if slot_reserve_mib < 0.0:
        raise ValueError(f"slot_reserve_mib must be non-negative, got {slot_reserve_mib}")

    with _ModelHeatSource(input_path, model_id=model_id, group_size=group_size) as src:
        eff_top_k = top_k if top_k is not None else (src.default_top_k or DEFAULT_TOP_K)
        if eff_top_k <= 0 or eff_top_k > src.num_experts:
            raise ValueError(f"top_k={eff_top_k} out of range 1..{src.num_experts}")
        if cold_experts_per_layer is not None and not (0 <= cold_experts_per_layer <= src.num_experts):
            raise ValueError(
                f"cold_experts_per_layer={cold_experts_per_layer} out of range 0..{src.num_experts}"
            )

        counts_by_layer: dict[int, list[int]] = {l: [0] * src.num_experts for l in src.layer_ids}
        norms_by_layer: dict[int, list[float]] = {l: [0.0] * src.num_experts for l in src.layer_ids}
        lang_counts: dict[str, dict[int, list[int]]] = {}

        if calibration_jsonl is not None:
            cal_mode, router_traces, token_counter, lang_router_traces = _parse_calibration_jsonl(calibration_jsonl)
        else:
            cal_mode = "builtin_sample"
            router_traces = {}
            token_counter = collections.Counter()
            lang_router_traces = {}

        if cal_mode == "router_trace":
            eff_loop_sched = src.loop_schedule
            if eff_loop_sched is None and router_traces:
                if any(lid not in counts_by_layer for lid in router_traces):
                    if max(router_traces) == 47 and src.layer_ids == list(range(24)):
                        eff_loop_sched = (6, 18, 3)

            if eff_loop_sched is not None and any(lid not in counts_by_layer for lid in router_traces):
                folded_traces: dict[int, list[tuple[list[int], int]]] = collections.defaultdict(list)
                for raw_lid, entries in router_traces.items():
                    folded_traces[_fold_loop_layer(raw_lid, eff_loop_sched)].extend(entries)
                router_traces = folded_traces
                folded_lang: dict[str, dict[int, list[tuple[list[int], int]]]] = collections.defaultdict(
                    lambda: collections.defaultdict(list)
                )
                for lang, l_map in lang_router_traces.items():
                    for raw_lid, entries in l_map.items():
                        folded_lang[lang][_fold_loop_layer(raw_lid, eff_loop_sched)].extend(entries)
                lang_router_traces = folded_lang

            total_sample_tokens = 0
            for layer_id, entries in router_traces.items():
                if layer_id not in counts_by_layer:
                    raise ValueError(
                        f"router trace references layer {layer_id}, not present in model ({src.layer_ids[0]}..{src.layer_ids[-1]})"
                    )
                layer_counts = counts_by_layer[layer_id]
                for experts, weight in entries:
                    total_sample_tokens += weight
                    for e in experts:
                        if e < 0 or e >= src.num_experts:
                            raise ValueError(
                                f"router trace expert index {e} out of range 0..{src.num_experts - 1}"
                            )
                        layer_counts[e] += weight
            for lang, l_map in lang_router_traces.items():
                lc = {l: [0] * src.num_experts for l in src.layer_ids}
                for layer_id, entries in l_map.items():
                    if layer_id not in lc:
                        continue
                    dst_l = lc[layer_id]
                    for experts, weight in entries:
                        for e in experts:
                            if 0 <= e < src.num_experts:
                                dst_l[e] += weight
                lang_counts[lang] = lc
            # Still use router L2 norms as a deterministic secondary tie-breaker for zero-count experts.
            for layer_id in src.layer_ids:
                router = src.read_router_f32(layer_id)
                norms_by_layer[layer_id] = [math.sqrt(math.sumprod(row, row)) for row in router]
            eff_sample_tokens = max(1, total_sample_tokens // max(1, len(src.layer_ids)))
            calibration_mode = "router_trace"
        else:
            if cal_mode == "token_jsonl":
                if src.vocab_size is None:
                    raise ValueError(
                        f"token-ID calibration requires embed_tokens, which was not found in {input_path}"
                    )
                for tid in token_counter:
                    if tid >= src.vocab_size:
                        raise ValueError(
                            f"calibration token ID {tid} exceeds model vocab_size {src.vocab_size}"
                        )
                unique_tids = sorted(token_counter.keys())
                weights = [token_counter[tid] for tid in unique_tids]
                raw_embeds = src.read_embed_rows_f32(unique_tids)
                assert raw_embeds is not None
                probe_vecs = [_rms_normalize(v) for v in raw_embeds]
                eff_sample_tokens = sum(weights)
                calibration_mode = "token_jsonl_embed_router"
            else:
                if src.vocab_size is not None:
                    tids = _default_sample_token_ids(src.vocab_size, sample_tokens)
                    raw_embeds = src.read_embed_rows_f32(tids)
                    assert raw_embeds is not None
                    probe_vecs = [_rms_normalize(v) for v in raw_embeds]
                    weights = [1] * len(probe_vecs)
                    eff_sample_tokens = len(probe_vecs)
                    calibration_mode = "embed_router_sample"
                else:
                    probe_vecs = _synthetic_probe_vectors(src.hidden_size, sample_tokens)
                    weights = [1] * len(probe_vecs)
                    eff_sample_tokens = len(probe_vecs)
                    calibration_mode = "router_probe_sample"

            # Stream one layer router at a time to keep host RAM tiny (< 4 MiB).
            for layer_id in src.layer_ids:
                router = src.read_router_f32(layer_id)
                norms_by_layer[layer_id] = [math.sqrt(math.sumprod(row, row)) for row in router]
                layer_counts = counts_by_layer[layer_id]
                for x_vec, weight in zip(probe_vecs, weights):
                    logits = [math.sumprod(x_vec, r_row) for r_row in router]
                    for e in _select_topk_indices(logits, eff_top_k):
                        layer_counts[e] += weight

        # Rank hot -> cold per layer deterministically.
        ranked_by_layer: dict[int, list[int]] = {}
        freq_by_layer: dict[int, list[float]] = {}
        for layer_id in src.layer_ids:
            counts = counts_by_layer[layer_id]
            norms = norms_by_layer[layer_id]
            total = sum(counts)
            freq_by_layer[layer_id] = [
                round(c / total, 6) if total > 0 else 0.0 for c in counts
            ]
            ranked_by_layer[layer_id] = sorted(
                range(src.num_experts),
                key=lambda e: (-counts[e], -norms[e], e),
            )

        # Select cold experts per layer according to policy.
        cold_by_layer: dict[int, list[int]] = {l: [] for l in src.layer_ids}
        if cold_experts_per_layer is not None:
            for layer_id in src.layer_ids:
                ranked = ranked_by_layer[layer_id]
                if cold_experts_per_layer > 0:
                    cold_by_layer[layer_id] = sorted(ranked[src.num_experts - cold_experts_per_layer :])
        elif wired_budget_mib is not None:
            if wired_budget_mib <= 0.0:
                raise ValueError(f"wired_budget_mib must be positive, got {wired_budget_mib}")
            budget_bytes = int(wired_budget_mib * 1024.0 * 1024.0)
            reserve_bytes = int(slot_reserve_mib * 1024.0 * 1024.0)
            avail_hot_bytes = max(0, budget_bytes - src.non_expert_bytes - reserve_bytes)
            all_pairs = [
                (layer_id, e)
                for layer_id in src.layer_ids
                for e in range(src.num_experts)
            ]
            all_pairs.sort(
                key=lambda le: (
                    -freq_by_layer[le[0]][le[1]],
                    -counts_by_layer[le[0]][le[1]],
                    -norms_by_layer[le[0]][le[1]],
                    le[0],
                    le[1],
                )
            )
            used_hot_bytes = 0
            for layer_id, e in all_pairs:
                eb = src.expert_bytes.get((layer_id, e), 0)
                if used_hot_bytes + eb <= avail_hot_bytes:
                    used_hot_bytes += eb
                else:
                    cold_by_layer[layer_id].append(e)
            for layer_id in src.layer_ids:
                cold_by_layer[layer_id].sort()

        layer_profiles: list[LayerHeatProfile] = []
        cold_spec_parts: list[str] = []
        total_cold = 0
        total_hot = 0
        est_cold_bytes = 0
        est_hot_expert_bytes = 0
        dead_by_layer: dict[int, tuple[int, ...]] = {}
        spec_by_layer: dict[int, tuple[int, ...]] = {}
        lang_summary: dict[str, dict[str, object]] = {
            lang: {
                "total_activations": 0,
                "unique_experts": 0,
                "_union_ids": set(),
                "per_layer_unique_experts": {},
                "specialist_experts": [],
                "specialist_experts_by_layer": {},
            }
            for lang in sorted(lang_counts)
        }

        for layer_id in src.layer_ids:
            counts = counts_by_layer[layer_id]
            freqs = freq_by_layer[layer_id]
            ranked = ranked_by_layer[layer_id]
            cold_list = cold_by_layer[layer_id]
            cold_set_l = set(cold_list)
            total_cold += len(cold_list)
            total_hot += src.num_experts - len(cold_list)
            for e in range(src.num_experts):
                eb = src.expert_bytes.get((layer_id, e), 0)
                if e in cold_set_l:
                    est_cold_bytes += eb
                else:
                    est_hot_expert_bytes += eb
            for e in cold_list:
                cold_spec_parts.append(f"{layer_id}:{e}")

            dead_l = tuple(e for e in range(src.num_experts) if counts[e] == 0)
            dead_by_layer[layer_id] = dead_l
            corpus_total_l = sum(counts)
            layer_lang_cov: dict[str, dict[str, object]] = {}
            layer_spec_set: set[int] = set()

            for lang in sorted(lang_counts):
                lc_l = lang_counts[lang][layer_id]
                lang_total_l = sum(lc_l)
                active_e = [e for e in range(src.num_experts) if lc_l[e] > 0]
                lang_spec_l: list[int] = []
                if lang_total_l > 0 and corpus_total_l > 0:
                    for e in active_e:
                        # Specialist expert: activation share in a single niche language >= 2.5x corpus-wide mean share.
                        if 2 * lc_l[e] * corpus_total_l >= 5 * counts[e] * lang_total_l:
                            lang_spec_l.append(e)
                            layer_spec_set.add(e)
                layer_lang_cov[lang] = {
                    "total_activations": lang_total_l,
                    "unique_experts": len(active_e),
                    "coverage_ratio": round(len(active_e) / max(1, src.num_experts), 6),
                    "active_experts": active_e,
                    "specialist_experts": lang_spec_l,
                }
                ls_entry = lang_summary[lang]
                ls_entry["total_activations"] = int(ls_entry["total_activations"]) + lang_total_l
                ls_entry["unique_experts"] = int(ls_entry["unique_experts"]) + len(active_e)
                ls_entry["_union_ids"].update(active_e)
                ls_entry["per_layer_unique_experts"][str(layer_id)] = len(active_e)
                if lang_spec_l:
                    ls_entry["specialist_experts"].extend([layer_id, e] for e in lang_spec_l)
                    ls_entry["specialist_experts_by_layer"][str(layer_id)] = lang_spec_l

            spec_l = tuple(sorted(layer_spec_set))
            spec_by_layer[layer_id] = spec_l
            layer_profiles.append(
                LayerHeatProfile(
                    layer=layer_id,
                    total_activations=corpus_total_l,
                    counts=tuple(counts),
                    frequencies=tuple(freqs),
                    ranked_hot_to_cold=tuple(ranked),
                    cold_experts=tuple(cold_list),
                    dead_experts=dead_l,
                    specialist_experts=spec_l,
                    language_expert_coverage=layer_lang_cov,
                )
            )

        total_slots = max(1, len(src.layer_ids) * src.num_experts)
        clean_lang_summary: dict[str, object] = {}
        for lang, ls_entry in lang_summary.items():
            union_ids = ls_entry.pop("_union_ids")
            ls_entry["unique_expert_ids"] = len(union_ids)
            ls_entry["coverage_ratio"] = round(int(ls_entry["unique_experts"]) / total_slots, 6)
            clean_lang_summary[lang] = ls_entry

        all_dead_pairs = [[l, e] for l in src.layer_ids for e in dead_by_layer[l]]
        all_spec_pairs = [[l, e] for l in src.layer_ids for e in spec_by_layer[l]]
        top_lang_coverage: dict[str, object] = {
            "languages": clean_lang_summary,
            "dead_experts": all_dead_pairs,
            "dead_experts_by_layer": {str(l): list(es) for l, es in dead_by_layer.items() if es},
            "dead_expert_count": len(all_dead_pairs),
            "specialist_experts": all_spec_pairs,
            "specialist_experts_by_layer": {str(l): list(es) for l, es in spec_by_layer.items() if es},
            "specialist_expert_count": len(all_spec_pairs),
            "specialist_threshold_ratio": 2.5,
        }

        return ExpertHeatProfile(
            schema_version=HEAT_SCHEMA_VERSION,
            model_id=src.model_id,
            source_path=str(src.path),
            calibration_mode=calibration_mode,
            sample_tokens=eff_sample_tokens,
            num_layers=len(src.layer_ids),
            num_experts=src.num_experts,
            top_k=eff_top_k,
            cold_experts_per_layer=cold_experts_per_layer,
            wired_budget_mib=wired_budget_mib,
            total_hot_experts=total_hot,
            total_cold_experts=total_cold,
            estimated_wired_bytes=src.non_expert_bytes + est_hot_expert_bytes,
            estimated_cold_bytes=est_cold_bytes,
            cold_spec_arg=",".join(cold_spec_parts),
            layers=tuple(layer_profiles),
            dead_experts=dead_by_layer,
            specialist_experts=spec_by_layer,
            language_expert_coverage=top_lang_coverage,
        )


def write_heat_profile(profile: ExpertHeatProfile, output_path: pathlib.Path) -> pathlib.Path:
    """Write a heat profile JSON atomically."""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    payload = json.dumps(profile.to_dict(), indent=2) + "\n"
    try:
        partial.write_text(payload, encoding="utf-8")
        os.replace(partial, out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return out
