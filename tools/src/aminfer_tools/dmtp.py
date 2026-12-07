"""DMTP (`DFlash2-HC` + `mtp_prefix_conditioner` + `CandidateSelector`) offline exporter and validator (`M9.20`).

Pure standard-library Python implementation (ADR-0001, ADR-0006, ADR-0016)
handling `Piggy12/Qwen4-35B-A3B-dmtp` and compatible DMTP checkpoints across
three quantization profiles (`bf16`, `q4-linear`, `q4-all`) with deterministic
`<= 47 B` `.amf` tensor name compaction, `canFuseQwen4Hc` dtype parity, and
16 KiB-aligned streaming `.amf` output.
"""

from __future__ import annotations

import array
import concurrent.futures
import json
import math
import os
import pathlib
import struct
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aminfer_tools import APPLE_PAGE_SIZE
from aminfer_tools.amf import (
    _COPY_CHUNK_BYTES,
    _CONVERT_CHUNK_ELEMS,
    AFFINE_GROUP_SIZES,
    DTYPE_MODES,
    FLAG_EMBEDDED_METADATA,
    META_CONFIG_JSON,
    NO_EXPERT,
    NO_LAYER,
    DType,
    PackedTensorMeta,
    QuantParamKind,
    TensorKind,
    TensorLayout,
    _align_up,
    _BlobWriter,
    _classify_tensor,
    _collect_tensors,
    _crc32,
    _f32_bytes_to_f16_bytes,
    _pack_directory,
    _pack_header,
    _read_exact,
    _set_nocache,
    _ShardReaders,
    _ShardTensor,
    bf16_bytes_to_f16_bytes,
    bf16_bytes_to_f32_list,
    f16_bytes_to_bf16_bytes,
    f16_bytes_to_f32_list,
    f32_bytes_to_f32_list,
    resolve_checkpoint,
)
from aminfer_tools.glm5 import is_glm5_dflash2_config
from aminfer_tools.gsq_rco import (
    _load_native_rco_lib,
    quantize_raw_rows_affine_native,
    quantize_rows_affine,
)
from aminfer_tools.qwen4_exp import QWEN4_HC_COMPACT_MAP

DMTP_QUANT_PROFILES: tuple[str, ...] = ("bf16", "q4-linear", "q4-all")

_DMTP_CODEBOOK_NAMES: frozenset[str] = frozenset(
    {
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    }
)
_DMTP_OUTER_PREFIXES: tuple[str, ...] = ("model.", "dflash2.", "dflash.")
_HC_LEAF_TAILS: tuple[tuple[str, str], ...] = (
    (".input_mix_weight_down", ".in_mix_dn"),
    (".input_mix_weight_up", ".in_mix_up"),
    (".block_inject_weight", ".blk_inj"),
)
_HC_WEIGHT_TAILS: tuple[str, ...] = (".in_mix_dn", ".in_mix_up", ".blk_inj", ".hc_norm")
_NATIVE_SRC_DTYPE_CODES: dict[str, int] = {"F32": 0, "F16": 1, "BF16": 2}
_SAFETENSORS_ELEM_BYTES: dict[str, int] = {"F32": 4, "F16": 2, "BF16": 2}


def _pick_first(*values: Any) -> Any:
    for val in values:
        if val is not None:
            return val
    return None


def _cfg_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    return None


def _strip_outer_prefix(raw_name: str) -> str:
    for pref in _DMTP_OUTER_PREFIXES:
        if raw_name.startswith(pref):
            return raw_name[len(pref) :]
    return raw_name


def is_dmtp_config(
    cfg: Mapping[str, Any] | None,
    *,
    tensor_names: Iterable[str] | None = None,
) -> bool:
    """Return True if `cfg` (and optional `tensor_names`) describes a DMTP (`DFlash2-HC`) draft checkpoint."""
    stripped_names = [_strip_outer_prefix(n) for n in tensor_names] if tensor_names is not None else None
    has_cond = False
    has_sel = False
    has_hc_tensors = False
    if stripped_names is not None:
        has_cond = any(s.startswith("mtp_prefix_conditioner.") for s in stripped_names)
        has_sel = any(s.startswith("candidate_selector.") for s in stripped_names)
        has_hc_tensors = any(
            ".attn_hc." in s
            or ".attn_hyper_connection." in s
            or ".mlp_hc." in s
            or ".mlp_hyper_connection." in s
            or s.startswith(("hc_mixer.", "hyper_connection_mixer."))
            for s in stripped_names
        )
        if not (has_cond or has_sel):
            return False
        if not (has_cond or has_hc_tensors):
            return False

    if not isinstance(cfg, Mapping) or not cfg:
        return bool(stripped_names is not None and has_cond and (has_sel or has_hc_tensors))

    dc = cfg.get("dflash_config") if isinstance(cfg.get("dflash_config"), Mapping) else {}
    mtp_flag = any(
        _cfg_bool(v) is True
        for v in (
            cfg.get("mtp"),
            dc.get("mtp"),
            cfg.get("mtp_prefix"),
            dc.get("mtp_prefix"),
            cfg.get("mtp_t1_residual"),
            dc.get("mtp_t1_residual"),
        )
    )
    hc_flag = any(_cfg_bool(v) is True for v in (cfg.get("use_hc"), dc.get("use_hc")))
    dflash_marker = (
        is_glm5_dflash2_config(cfg)
        or "mask_mode" in cfg
        or "mask_mode" in dc
        or "mtp_t1_residual" in cfg
        or "mtp_t1_residual" in dc
    )
    if stripped_names is not None:
        return bool(dflash_marker and mtp_flag and (hc_flag or has_hc_tensors))
    return bool(dflash_marker and mtp_flag and hc_flag)


def is_dmtp_checkpoint(
    input_path: pathlib.Path,
    *,
    config_path: pathlib.Path | None = None,
) -> bool:
    """Probe a checkpoint file or directory on disk and return True if it is a DMTP checkpoint."""
    in_p = pathlib.Path(input_path)
    if in_p.is_file() and in_p.suffix.lower() == ".gguf":
        return False
    cfg_obj: dict[str, Any] | None = None
    tensor_names: Iterable[str] | None = None
    if in_p.exists():
        try:
            resolved = resolve_checkpoint(in_p)
            tensors = _collect_tensors(resolved.shard_paths)
            tensor_names = tensors.keys()
            cfg_p = pathlib.Path(config_path) if config_path is not None else resolved.config_path
            if cfg_p is not None and cfg_p.is_file():
                loaded = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg_obj = loaded
        except (OSError, ValueError):
            return False
    return is_dmtp_config(cfg_obj, tensor_names=tensor_names)


def resolve_dmtp_quant_profile(
    quant_profile: str,
    *,
    quantize_codebooks: bool = False,
) -> str:
    """Normalize a CLI or API DMTP quantization profile into `bf16`, `q4-linear`, or `q4-all`."""
    key = quant_profile.strip().lower()
    if key in ("bf16", "uniform"):
        if quantize_codebooks:
            raise ValueError("--quantize-codebooks cannot be combined with bf16/uniform profile")
        return "bf16"
    if key in ("q4-linear", "gsq-rco"):
        return "q4-all" if quantize_codebooks else "q4-linear"
    if key == "q4-all":
        return "q4-all"
    raise ValueError(
        f"unsupported DMTP quant_profile {quant_profile!r}; expected one of {DMTP_QUANT_PROFILES} (or uniform/gsq-rco)"
    )


def normalize_dmtp_tensor_name(raw_name: str) -> str:
    """Normalize a DMTP tensor name deterministically to `<= 47 B` `.amf` form (`max 43 B`)."""
    name = _strip_outer_prefix(raw_name)
    for src_seg, dst_seg in QWEN4_HC_COMPACT_MAP:
        name = name.replace(src_seg, dst_seg)
    for src_tail, dst_tail in _HC_LEAF_TAILS:
        if name.endswith(src_tail):
            name = name[: -len(src_tail)] + dst_tail
            break
    name = name.replace(".attention_conv.", ".attn_conv.")
    if ".attn_hc." in name or ".mlp_hc." in name or name.startswith("hc_mixer."):
        if name.endswith(_HC_WEIGHT_TAILS):
            name = f"{name}.weight"
    enc = name.encode("utf-8")
    if len(enc) == 0 or len(enc) > 47:
        raise ValueError(f"AMF DMTP tensor name must be 1..47 UTF-8 bytes, got {len(enc)}: {name!r}")
    return name


def build_dmtp_config_dict(
    src_cfg: Mapping[str, Any],
    *,
    target_cfg: Mapping[str, Any] | None = None,
    block_size_override: int | None = None,
) -> dict[str, Any]:
    """Build canonical `dmtp_config.json` matching `#927 §4` and `DFlareConfig.fromJson`."""
    dc = src_cfg.get("dflash_config") if isinstance(src_cfg.get("dflash_config"), Mapping) else {}
    t_raw = dict(target_cfg) if target_cfg else {}
    tcfg = t_raw.get("text_config") if isinstance(t_raw.get("text_config"), Mapping) else t_raw
    rope_p = src_cfg.get("rope_parameters") if isinstance(src_cfg.get("rope_parameters"), Mapping) else {}
    rope_s = src_cfg.get("rope_scaling") if isinstance(src_cfg.get("rope_scaling"), Mapping) else {}
    zcg = dc.get("zero_centered_gamma") if isinstance(dc.get("zero_centered_gamma"), Mapping) else {}

    def _cfg_int(*vals: Any, default: int) -> int:
        v = _pick_first(*vals)
        return int(v) if v is not None else default

    def _cfg_float(*vals: Any, default: float) -> float:
        v = _pick_first(*vals)
        return float(v) if v is not None else default

    def _cfg_bool_opt(*vals: Any, default: bool) -> bool:
        v = _pick_first(*vals)
        return bool(v) if v is not None else default

    num_layers = _cfg_int(src_cfg.get("num_hidden_layers"), dc.get("num_hidden_layers"), default=5)
    hd = _cfg_int(src_cfg.get("head_dim"), default=256)
    v_hd = _cfg_int(src_cfg.get("v_head_dim"), default=hd)
    bsize = _cfg_int(block_size_override, src_cfg.get("block_size"), dc.get("block_size"), default=8)
    swin = _cfg_int(src_cfg.get("sliding_window"), dc.get("sliding_window"), default=2049)
    swa_win = _cfg_int(
        dc.get("swa_window_size"),
        src_cfg.get("swa_window_size"),
        default=max(swin - 1, 0) if swin > 0 else 0,
    )

    raw_taps = _pick_first(dc.get("target_layer_ids"), src_cfg.get("target_layer_ids"))
    taps = (
        [int(x) for x in raw_taps]
        if isinstance(raw_taps, Sequence) and not isinstance(raw_taps, (str, bytes))
        else [0, 10, 20, 30, 39]
    )

    raw_ltypes = _pick_first(src_cfg.get("layer_types"), dc.get("layer_types"))
    if isinstance(raw_ltypes, Sequence) and not isinstance(raw_ltypes, (str, bytes)):
        layer_types = [str(x) for x in raw_ltypes]
    elif num_layers >= 1:
        layer_types = ["sliding_attention"] * (num_layers - 1) + ["full_attention"]
    else:
        layer_types = []

    is_causal = _cfg_bool_opt(src_cfg.get("is_causal"), dc.get("is_causal"), default=False)
    attention_causal = _cfg_bool_opt(src_cfg.get("attention_causal"), dc.get("attention_causal"), default=is_causal)

    r_theta = _cfg_float(
        src_cfg.get("rope_theta"),
        rope_p.get("rope_theta"),
        rope_s.get("rope_theta"),
        dc.get("rope_theta"),
        default=10000000.0,
    )
    prf = _cfg_float(
        src_cfg.get("partial_rotary_factor"),
        src_cfg.get("rotary_percent"),
        rope_p.get("partial_rotary_factor"),
        rope_s.get("partial_rotary_factor"),
        dc.get("partial_rotary_factor"),
        dc.get("rotary_percent"),
        default=0.25,
    )
    r_dim = _cfg_int(
        src_cfg.get("rope_dim"),
        src_cfg.get("rotary_dim"),
        rope_p.get("rope_dim"),
        rope_s.get("rope_dim"),
        default=max(2, int(hd * prf) & ~1) if int(hd * prf) >= 2 else int(hd * prf),
    )
    raw_mrope = _pick_first(
        src_cfg.get("mrope_section"),
        rope_p.get("mrope_section"),
        rope_s.get("mrope_section"),
        dc.get("mrope_section"),
    )
    mrope_section = (
        [int(x) for x in raw_mrope]
        if isinstance(raw_mrope, Sequence) and not isinstance(raw_mrope, (str, bytes))
        else [11, 11, 10]
    )
    mrope_interleaved = _cfg_bool_opt(
        src_cfg.get("mrope_interleaved"),
        rope_p.get("mrope_interleaved"),
        rope_s.get("mrope_interleaved"),
        dc.get("mrope_interleaved"),
        default=True,
    )

    use_gemma_norm = _cfg_bool_opt(
        src_cfg.get("use_gemma_norm"),
        dc.get("use_gemma_norm"),
        zcg.get("block_norms"),
        zcg.get("hidden_norm"),
        default=True,
    )
    rmsnorm_unit_offset = _cfg_bool_opt(
        src_cfg.get("rmsnorm_unit_offset"),
        dc.get("rmsnorm_unit_offset"),
        default=use_gemma_norm,
    )

    raw_slots = _pick_first(src_cfg.get("scored_query_slots"), dc.get("scored_query_slots"))
    if isinstance(raw_slots, Sequence) and not isinstance(raw_slots, (str, bytes)):
        scored_slots = [int(x) for x in raw_slots]
    else:
        scored_slots = list(range(1, max(bsize - 1, 2)))

    conv_gs = _cfg_int(
        dc.get("conv_group_size"),
        src_cfg.get("conv_group_size"),
        dc.get("conv_groups"),
        src_cfg.get("conv_groups"),
        default=16,
    )

    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": str(_pick_first(src_cfg.get("model_type"), "qwen3")),
        "draft_kind": "dflash2",
        "dflare_format": "dflash2",
        "dflash_version": 2,
        "hidden_size": _cfg_int(src_cfg.get("hidden_size"), tcfg.get("hidden_size"), default=2048),
        "intermediate_size": _cfg_int(src_cfg.get("intermediate_size"), default=512),
        "num_hidden_layers": num_layers,
        "num_attention_heads": _cfg_int(src_cfg.get("num_attention_heads"), default=16),
        "num_key_value_heads": _cfg_int(src_cfg.get("num_key_value_heads"), default=2),
        "head_dim": hd,
        "v_head_dim": v_hd,
        "vocab_size": _cfg_int(
            src_cfg.get("vocab_size"),
            src_cfg.get("draft_vocab_size"),
            tcfg.get("vocab_size"),
            default=248320,
        ),
        "block_size": bsize,
        "mask_token_id": _cfg_int(dc.get("mask_token_id"), src_cfg.get("mask_token_id"), default=248280),
        "mask_mode": str(_pick_first(src_cfg.get("mask_mode"), dc.get("mask_mode"), "consecutive")),
        "target_layer_ids": taps,
        "target_hidden_source": str(
            _pick_first(
                src_cfg.get("target_hidden_source"),
                dc.get("target_hidden_source"),
                dc.get("feature_source"),
                "post_next_hc_mix",
            )
        ),
        "layer_types": layer_types,
        "sliding_window": swin,
        "swa_window_size": swa_win,
        "is_causal": is_causal,
        "attention_causal": attention_causal,
        "rope_theta": r_theta,
        "partial_rotary_factor": prf,
        "rope_dim": r_dim,
        "mrope_section": mrope_section,
        "mrope_interleaved": mrope_interleaved,
        "rms_norm_eps": _cfg_float(src_cfg.get("rms_norm_eps"), dc.get("rms_norm_eps"), default=1e-6),
        "use_gemma_norm": use_gemma_norm,
        "rmsnorm_unit_offset": rmsnorm_unit_offset,
        "use_hc": _cfg_bool_opt(src_cfg.get("use_hc"), dc.get("use_hc"), default=True),
        "hc_count": _cfg_int(src_cfg.get("hc_count"), dc.get("hc_count"), default=4),
        "hc_lowrank": _cfg_int(src_cfg.get("hc_lowrank"), dc.get("hc_lowrank"), default=256),
        "hc_per_branch_norm": _cfg_bool_opt(
            src_cfg.get("hc_per_branch_norm"), dc.get("hc_per_branch_norm"), default=True
        ),
        "use_final_hc_mixer": _cfg_bool_opt(
            src_cfg.get("use_final_hc_mixer"), dc.get("use_final_hc_mixer"), default=True
        ),
        "has_final_layernorm": _cfg_bool_opt(
            src_cfg.get("has_final_layernorm"), dc.get("has_final_layernorm"), default=False
        ),
        "use_attn_output_gate": _cfg_bool_opt(
            src_cfg.get("use_attn_output_gate"), dc.get("use_attn_output_gate"), default=True
        ),
        "clip_mlp_output": _cfg_float(src_cfg.get("clip_mlp_output"), dc.get("clip_mlp_output"), default=1000.0),
        "conv_kernel_size": _cfg_int(dc.get("conv_kernel_size"), src_cfg.get("conv_kernel_size"), default=2),
        "conv_group_size": conv_gs,
        "conv_layout": "attn_conv",
        "conv_base_kernel_identity_folded": _cfg_bool_opt(
            dc.get("conv_base_kernel_identity_folded"),
            src_cfg.get("conv_base_kernel_identity_folded"),
            default=True,
        ),
        "selector_rank": _cfg_int(dc.get("selector_rank"), src_cfg.get("selector_rank"), default=256),
        "selector_top_k": _cfg_int(dc.get("selector_top_k"), src_cfg.get("selector_top_k"), default=16),
        "output_multiplier": _cfg_float(src_cfg.get("output_multiplier"), dc.get("output_multiplier"), default=1.0),
        "has_embed_tokens": _cfg_bool_opt(
            src_cfg.get("has_embed_tokens"),
            dc.get("has_embed_tokens"),
            dc.get("has_draft_embedding"),
            default=False,
        ),
        "mtp": _cfg_bool_opt(src_cfg.get("mtp"), dc.get("mtp"), default=True),
        "mtp_prefix": _cfg_bool_opt(src_cfg.get("mtp_prefix"), dc.get("mtp_prefix"), default=True),
        "mtp_t1_residual": _cfg_bool_opt(src_cfg.get("mtp_t1_residual"), dc.get("mtp_t1_residual"), default=True),
        "mtp_t1_residual_type": str(
            _pick_first(
                src_cfg.get("mtp_t1_residual_type"),
                dc.get("mtp_t1_residual_type"),
                "frozen_t1_lowrank_rmsnorm",
            )
        ),
        "mtp_t1_residual_rank": _cfg_int(
            src_cfg.get("mtp_t1_residual_rank"), dc.get("mtp_t1_residual_rank"), default=256
        ),
        "mtp_t1_residual_eps": _cfg_float(
            src_cfg.get("mtp_t1_residual_eps"), dc.get("mtp_t1_residual_eps"), default=1e-6
        ),
        "mtp_t1_residual_norm_zero_centered_gamma": _cfg_bool_opt(
            src_cfg.get("mtp_t1_residual_norm_zero_centered_gamma"),
            dc.get("mtp_t1_residual_norm_zero_centered_gamma"),
            default=False,
        ),
        "mtp_t1_input_slot": _cfg_int(src_cfg.get("mtp_t1_input_slot"), dc.get("mtp_t1_input_slot"), default=1),
        "scored_query_slots": scored_slots,
        "mtp_proposal_token_count": _cfg_int(
            src_cfg.get("mtp_proposal_token_count"), dc.get("mtp_proposal_token_count"), default=1
        ),
        "dflash_proposal_token_count": _cfg_int(
            src_cfg.get("dflash_proposal_token_count"),
            dc.get("dflash_proposal_token_count"),
            default=len(scored_slots),
        ),
        "total_proposal_token_count": _cfg_int(
            src_cfg.get("total_proposal_token_count"),
            dc.get("total_proposal_token_count"),
            default=bsize,
        ),
    }


@dataclass(frozen=True)
class DmtpMetadataReport:
    """Verified HF metadata + header report for `Piggy12/Qwen4-35B-A3B-dmtp` (`DFlash2-HC`)."""

    metadata_dir: pathlib.Path
    num_hidden_layers: int
    hidden_size: int
    vocab_size: int
    block_size: int
    hc_count: int
    hc_lowrank: int
    selector_rank: int
    target_layer_ids: tuple[int, ...]
    tensor_count: int
    max_name_bytes: int
    long_names: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "arch": "dmtp",
            "metadata_dir": str(self.metadata_dir),
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "block_size": self.block_size,
            "hc_count": self.hc_count,
            "hc_lowrank": self.hc_lowrank,
            "selector_rank": self.selector_rank,
            "target_layer_ids": list(self.target_layer_ids),
            "tensor_count": self.tensor_count,
            "max_name_bytes": self.max_name_bytes,
            "long_names": self.long_names,
            "errors": list(self.errors),
        }


def validate_dmtp_metadata_dir(meta_dir: pathlib.Path) -> DmtpMetadataReport:
    """Offline metadata validator for a DMTP checkpoint directory (`config.json` + safetensors headers)."""
    root = pathlib.Path(meta_dir)
    cfg_p = root / "config.json"
    if not cfg_p.is_file():
        raise FileNotFoundError(f"missing config.json in {root}")
    raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    resolved = resolve_checkpoint(root)
    tensors = _collect_tensors(resolved.shard_paths)
    errors: list[str] = []
    if not is_dmtp_config(raw_cfg, tensor_names=tensors.keys()):
        errors.append("checkpoint does not match DMTP (DFlash2-HC + MTP) schema")
    built = build_dmtp_config_dict(raw_cfg)
    max_b = 0
    long_n = 0
    seen_norm: set[str] = set()
    for raw_name in tensors:
        try:
            nm = normalize_dmtp_tensor_name(raw_name)
            nb = len(nm.encode("utf-8"))
            max_b = max(max_b, nb)
            if nm in seen_norm:
                errors.append(f"duplicate compacted tensor name: {nm}")
            seen_norm.add(nm)
        except ValueError as exc:
            long_n += 1
            errors.append(str(exc))

    required_top = (
        "fc.weight",
        "hidden_norm.weight",
        "hc_mixer.hc_norm.weight",
        "hc_mixer.in_mix_dn.weight",
        "hc_mixer.in_mix_up.weight",
        "mtp_prefix_conditioner.norm.weight",
        "mtp_prefix_conditioner.down_proj.weight",
        "mtp_prefix_conditioner.proj.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    )
    for req in required_top:
        if req not in seen_norm:
            errors.append(f"missing required top-level DMTP tensor {req!r}")

    n_layers = int(built["num_hidden_layers"])
    for l_idx in range(n_layers):
        for suffix in (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.output_gate_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "attn_hc.hc_norm.weight",
            "attn_hc.in_mix_dn.weight",
            "attn_hc.in_mix_up.weight",
            "attn_hc.blk_inj.weight",
            "mlp_hc.hc_norm.weight",
            "mlp_hc.in_mix_dn.weight",
            "mlp_hc.in_mix_up.weight",
            "mlp_hc.blk_inj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "attn_conv.base_kernel",
            "attn_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight",
        ):
            full = f"layers.{l_idx}.{suffix}"
            if full not in seen_norm:
                errors.append(f"missing required DMTP layer tensor {full!r}")

    return DmtpMetadataReport(
        metadata_dir=root,
        num_hidden_layers=n_layers,
        hidden_size=int(built["hidden_size"]),
        vocab_size=int(built["vocab_size"]),
        block_size=int(built["block_size"]),
        hc_count=int(built["hc_count"]),
        hc_lowrank=int(built["hc_lowrank"]),
        selector_rank=int(built["selector_rank"]),
        target_layer_ids=tuple(int(x) for x in built["target_layer_ids"]),
        tensor_count=len(tensors),
        max_name_bytes=max_b,
        long_names=long_n,
        errors=tuple(errors),
    )


@dataclass(frozen=True)
class _PlannedDmtpEntry:
    name: str
    kind: TensorKind
    dtype: DType
    quant_bits: int
    group_size: int
    layer: int
    expert: int
    shape: tuple[int, ...]
    src: _ShardTensor | None
    meta_bytes: bytes | None
    blob_offset: int
    blob_bytes: int
    data_bytes: int
    params_offset: int
    params_bytes: int


def _should_quantize_dmtp_tensor(norm_name: str, shape: tuple[int, ...], eff_profile: str) -> bool:
    if eff_profile == "bf16":
        return False
    if len(shape) != 2:
        return False
    if norm_name in _DMTP_CODEBOOK_NAMES:
        return eff_profile == "q4-all"
    return True


def _resolve_target_float_dtype(src_dtype: str, dtype_mode: str) -> DType:
    if src_dtype not in _SAFETENSORS_ELEM_BYTES:
        raise ValueError(f"unsupported safetensors float dtype {src_dtype!r} for DMTP export")
    if dtype_mode == "bf16" or (dtype_mode == "auto" and src_dtype == "BF16"):
        return DType.BF16
    if dtype_mode == "f16" or (dtype_mode == "auto" and src_dtype == "F16"):
        return DType.F16
    if dtype_mode == "auto" and src_dtype == "F32":
        return DType.F32
    raise ValueError(f"unsupported dtype_mode={dtype_mode!r} for source dtype {src_dtype!r}")


def _f32_bytes_to_bf16_bytes_chunk(raw: bytes | bytearray | memoryview) -> bytes:
    if len(raw) % 4 != 0:
        raise ValueError(f"f32 byte length must be a multiple of 4, got {len(raw)}")
    bits = array.array("I")
    bits.frombytes(raw)
    if sys.byteorder != "little":
        bits.byteswap()
    out = array.array(
        "H",
        [
            ((u >> 16) | 0x0040) if (u & 0x7FFFFFFF) > 0x7F800000 else ((u + 0x7FFF + ((u >> 16) & 1)) >> 16)
            for u in bits
        ],
    )
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def _convert_float_chunk(raw: bytes, src_dtype: str, dst_dtype: DType, what: str) -> bytes:
    if src_dtype == "BF16":
        if dst_dtype == DType.BF16:
            return raw
        if dst_dtype == DType.F16:
            return bf16_bytes_to_f16_bytes(raw, what=what)
    elif src_dtype == "F16":
        if dst_dtype == DType.F16:
            return raw
        if dst_dtype == DType.BF16:
            return f16_bytes_to_bf16_bytes(raw)
    elif src_dtype == "F32":
        if dst_dtype == DType.F32:
            return raw
        if dst_dtype == DType.BF16:
            return _f32_bytes_to_bf16_bytes_chunk(raw)
        if dst_dtype == DType.F16:
            return _f32_bytes_to_f16_bytes(raw, what)
    raise ValueError(f"{what}: unsupported float conversion {src_dtype} -> {dst_dtype.name}")


def _decode_chunk_to_rows(raw: bytes, src_dtype: str, n_rows: int, k: int) -> list[list[float]]:
    if src_dtype == "BF16":
        flat = bf16_bytes_to_f32_list(raw)
    elif src_dtype == "F16":
        flat = f16_bytes_to_f32_list(raw)
    elif src_dtype == "F32":
        flat = f32_bytes_to_f32_list(raw)
    else:
        raise ValueError(f"unsupported quant source dtype {src_dtype!r}")
    return [flat[r * k : (r + 1) * k] for r in range(n_rows)]


def _quantize_q4_chunk_py(args: tuple[bytes, str, int, int, int, bool]) -> tuple[bytes, bytes]:
    raw_chunk, src_dtype, n_rows, k, group_size, use_rco = args
    rows = _decode_chunk_to_rows(raw_chunk, src_dtype, n_rows, k)
    qb, pb, _, _ = quantize_rows_affine(rows, 4, group_size=group_size, use_rco=use_rco)
    return qb, pb


def _validate_dmtp_hc_quant_parity(planned: Sequence[_PlannedDmtpEntry]) -> None:
    """Verify `canFuseQwen4Hc` guard (`blk_inj_dtype == in_mix_dn_dtype` & same group_size)."""
    by_name = {p.name: p for p in planned if p.meta_bytes is None}
    for name, inj in by_name.items():
        if not name.endswith(".blk_inj.weight"):
            continue
        dn_name = name[: -len(".blk_inj.weight")] + ".in_mix_dn.weight"
        dn = by_name.get(dn_name)
        if dn is None:
            continue
        if inj.dtype != dn.dtype or inj.group_size != dn.group_size:
            raise ValueError(
                f"canFuseQwen4Hc parity violation: {name} has ({inj.dtype.name}, gs={inj.group_size}) "
                f"!= {dn_name} ({dn.dtype.name}, gs={dn.group_size})"
            )


def _stream_float_tensor(
    readers: _ShardReaders,
    st: _ShardTensor,
    dst_dtype: DType,
    what: str,
    w: _BlobWriter,
) -> None:
    fh = readers.get(st.path)
    src_eb = _SAFETENSORS_ELEM_BYTES[st.dtype]
    raw_match = (
        (st.dtype == "BF16" and dst_dtype == DType.BF16)
        or (st.dtype == "F16" and dst_dtype == DType.F16)
        or (st.dtype == "F32" and dst_dtype == DType.F32)
    )
    chunk_bytes = _COPY_CHUNK_BYTES if raw_match else (_CONVERT_CHUNK_ELEMS * src_eb)
    rem = st.length
    off = st.offset
    while rem > 0:
        take = min(rem, chunk_bytes)
        raw = _read_exact(fh, off, take)
        w.write(raw if raw_match else _convert_float_chunk(raw, st.dtype, dst_dtype, what))
        off += take
        rem -= take


def _stream_q4_tensor(
    readers: _ShardReaders,
    st: _ShardTensor,
    entry: _PlannedDmtpEntry,
    *,
    use_rco: bool,
    workers: int,
    w: _BlobWriter,
) -> None:
    n_rows, k = entry.shape
    src_eb = _SAFETENSORS_ELEM_BYTES[st.dtype]
    row_src_bytes = k * src_eb
    fh = readers.get(st.path)
    src_code = _NATIVE_SRC_DTYPE_CODES[st.dtype]
    has_native = _load_native_rco_lib() is not None

    chunk_rows = max(1, min(n_rows, (8 * 1024 * 1024) // max(row_src_bytes, 1)))
    p_parts: list[bytes] = []

    if has_native or workers <= 1 or n_rows < 256:
        for r0 in range(0, n_rows, chunk_rows):
            cnt = min(chunk_rows, n_rows - r0)
            raw_chunk = _read_exact(fh, st.offset + r0 * row_src_bytes, cnt * row_src_bytes)
            if has_native:
                qb, pb, _ = quantize_raw_rows_affine_native(
                    raw_chunk,
                    src_code,
                    cnt,
                    k,
                    4,
                    group_size=entry.group_size,
                    use_rco=use_rco,
                    num_threads=max(0, workers),
                )
            else:
                qb, pb = _quantize_q4_chunk_py((raw_chunk, st.dtype, cnt, k, entry.group_size, use_rco))
            w.write(qb)
            p_parts.append(pb)
    else:
        py_chunk_rows = max(1, min(n_rows, max(16, math.ceil(n_rows / max(workers * 2, 1)))))
        tasks: list[tuple[bytes, str, int, int, int, bool]] = []
        for r0 in range(0, n_rows, py_chunk_rows):
            cnt = min(py_chunk_rows, n_rows - r0)
            raw_chunk = _read_exact(fh, st.offset + r0 * row_src_bytes, cnt * row_src_bytes)
            tasks.append((raw_chunk, st.dtype, cnt, k, entry.group_size, use_rco))
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for qb, pb in pool.map(_quantize_q4_chunk_py, tasks):
                w.write(qb)
                p_parts.append(pb)

    pad_to_params = entry.params_offset - entry.data_bytes
    if pad_to_params > 0:
        w.zeros(pad_to_params)
    for pb in p_parts:
        w.write(pb)


def export_qwen4_dmtp(
    dmtp_input: pathlib.Path,
    output_amf: pathlib.Path,
    *,
    target_config: Mapping[str, Any] | None = None,
    block_size_override: int | None = None,
    model_id: str = "qwen4-35b-a3b-dmtp",
    dtype_mode: str = "bf16",
    quant_profile: str = "bf16",
    group_size: int = 64,
    use_rco: bool = True,
    quantize_codebooks: bool = False,
    embed_metadata: bool = True,
    config_output: pathlib.Path | None = None,
    config_path: pathlib.Path | None = None,
    write_sibling_config: bool = True,
    workers: int = 1,
) -> list[PackedTensorMeta]:
    """Export `Piggy12/Qwen4-35B-A3B-dmtp` (`DFlash2-HC`) to a 16 KiB-aligned `.amf` v0 file.

    Supports three quantization modes:
    - `bf16` (or `uniform`): all tensors kept in `BF16` (or `dtype_mode` when specified).
    - `q4-linear`: all 2D linears including `blk_inj` quantized to `q4_affine` (`gs=64`),
      keeping 1D norms, 3D `base_kernel`, and `candidate_selector.{predecessor,successor}_codebook` in `BF16`.
    - `q4-all`: all 2D linears including `blk_inj` AND `candidate_selector.{predecessor,successor}_codebook`
      quantized to `q4_affine` (`gs=64`), keeping 1D norms and 3D `base_kernel` in `BF16`.
    """
    if dtype_mode not in DTYPE_MODES:
        raise ValueError(f"dtype_mode must be one of {DTYPE_MODES}, got {dtype_mode!r}")
    if group_size not in AFFINE_GROUP_SIZES:
        raise ValueError(f"group_size must be one of {AFFINE_GROUP_SIZES}, got {group_size}")
    eff_profile = resolve_dmtp_quant_profile(quant_profile, quantize_codebooks=quantize_codebooks)
    eff_model_id = model_id[:63]
    model_id_bytes = eff_model_id.encode("utf-8")
    if len(model_id_bytes) > 63:
        raise ValueError(f"model_id exceeds 63 UTF-8 bytes: {model_id!r}")

    in_p = pathlib.Path(dmtp_input)
    out_p = pathlib.Path(output_amf)
    resolved = resolve_checkpoint(in_p)
    raw_tensors = _collect_tensors(resolved.shard_paths)
    if not raw_tensors:
        raise ValueError(f"no tensors found in DMTP checkpoint {in_p}")

    eff_cfg_path = pathlib.Path(config_path) if config_path is not None else resolved.config_path
    src_cfg: dict[str, Any] = {}
    if eff_cfg_path is not None and eff_cfg_path.is_file():
        loaded = json.loads(eff_cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            src_cfg = loaded
    if not is_dmtp_config(src_cfg, tensor_names=raw_tensors.keys()):
        raise ValueError(
            f"{in_p} does not look like a DMTP (DFlash2-HC + MTP) checkpoint "
            "(expected mtp=true, use_hc=true, and mtp_prefix_conditioner / candidate_selector)"
        )

    cfg_dict = build_dmtp_config_dict(
        src_cfg,
        target_cfg=target_config,
        block_size_override=block_size_override,
    )
    cfg_bytes = json.dumps(cfg_dict, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"

    eff_cfg_out: pathlib.Path | None = None
    if config_output is not None:
        eff_cfg_out = pathlib.Path(config_output)
    elif write_sibling_config:
        sibling_name = "dmtp_config.json" if out_p.name == "dmtp.amf" else f"{out_p.stem}_config.json"
        eff_cfg_out = out_p.with_name(sibling_name)
    if eff_cfg_out is not None:
        eff_cfg_out.parent.mkdir(parents=True, exist_ok=True)
        eff_cfg_out.write_bytes(cfg_bytes)

    # Pass 1: plan normalized names, dtypes, shapes, and exact 16 KiB-aligned offsets.
    seen_names: set[str] = set()
    normalized_items: list[tuple[str, _ShardTensor]] = []
    for raw_name in sorted(raw_tensors):
        norm_name = normalize_dmtp_tensor_name(raw_name)
        if norm_name in seen_names:
            raise ValueError(f"duplicate normalized DMTP tensor name {norm_name!r} (from {raw_name!r})")
        seen_names.add(norm_name)
        normalized_items.append((norm_name, raw_tensors[raw_name]))

    total_entries = len(normalized_items) + (1 if embed_metadata else 0)
    dir_offset = APPLE_PAGE_SIZE
    dir_bytes = 0 if total_entries == 0 else _align_up(total_entries * 128, APPLE_PAGE_SIZE)
    cursor = dir_offset + dir_bytes

    planned: list[_PlannedDmtpEntry] = []
    for norm_name, st in normalized_items:
        shape = tuple(int(d) for d in st.shape)
        if not (1 <= len(shape) <= 4):
            raise ValueError(f"tensor rank must be 1..4 for {norm_name!r}, got {len(shape)}")
        kind, layer, expert = _classify_tensor(norm_name, set(), False)
        quantize = _should_quantize_dmtp_tensor(norm_name, shape, eff_profile)
        if quantize:
            n_rows, k = shape
            if k <= 0 or (k % group_size) != 0:
                raise ValueError(
                    f"DMTP tensor {norm_name!r} shape {shape} width {k} must be divisible by group_size={group_size} "
                    f"for quant_profile={eff_profile!r}"
                )
            if st.dtype not in _NATIVE_SRC_DTYPE_CODES:
                raise ValueError(f"DMTP tensor {norm_name!r} has unsupported source dtype {st.dtype!r}")
            dtype = DType.Q4_AFFINE
            quant_bits = 4
            eff_gs = group_size
            data_bytes = n_rows * ((k * 4) // 8)
            params_offset = _align_up(data_bytes, 64)
            params_bytes = n_rows * (k // eff_gs) * 4
            content_len = params_offset + params_bytes
        else:
            dtype = _resolve_target_float_dtype(st.dtype, dtype_mode)
            quant_bits = 0
            eff_gs = 0
            elem_bytes = 4 if dtype == DType.F32 else 2
            data_bytes = math.prod(shape) * elem_bytes
            params_offset = 0
            params_bytes = 0
            content_len = data_bytes
        blob_bytes = _align_up(max(content_len, 1), APPLE_PAGE_SIZE)
        planned.append(
            _PlannedDmtpEntry(
                name=norm_name,
                kind=kind,
                dtype=dtype,
                quant_bits=quant_bits,
                group_size=eff_gs,
                layer=layer,
                expert=expert,
                shape=shape,
                src=st,
                meta_bytes=None,
                blob_offset=cursor,
                blob_bytes=blob_bytes,
                data_bytes=data_bytes,
                params_offset=params_offset,
                params_bytes=params_bytes,
            )
        )
        cursor += blob_bytes

    _validate_dmtp_hc_quant_parity(planned)

    if embed_metadata:
        meta_blob_bytes = _align_up(len(cfg_bytes), APPLE_PAGE_SIZE)
        planned.append(
            _PlannedDmtpEntry(
                name=META_CONFIG_JSON,
                kind=TensorKind.METADATA,
                dtype=DType.U32,
                quant_bits=0,
                group_size=0,
                layer=NO_LAYER,
                expert=NO_EXPERT,
                shape=(len(cfg_bytes),),
                src=None,
                meta_bytes=cfg_bytes,
                blob_offset=cursor,
                blob_bytes=meta_blob_bytes,
                data_bytes=len(cfg_bytes),
                params_offset=0,
                params_bytes=0,
            )
        )
        cursor += meta_blob_bytes

    # Pass 2: stream tensor blobs directly into `.partial` then atomically replace `out_p`.
    out_p.parent.mkdir(parents=True, exist_ok=True)
    partial = out_p.with_name(out_p.name + ".partial")
    metas: list[PackedTensorMeta] = []
    readers = _ShardReaders()
    try:
        with partial.open("wb") as out_fh:
            _set_nocache(out_fh.fileno())
            _BlobWriter(out_fh).zeros(dir_offset + dir_bytes)

            for entry in planned:
                if out_fh.tell() != entry.blob_offset:
                    raise AssertionError(
                        f"planned offset {entry.blob_offset} != file pos {out_fh.tell()} for {entry.name!r}"
                    )
                w = _BlobWriter(out_fh)
                if entry.meta_bytes is not None:
                    w.write(entry.meta_bytes)
                    pad_len = entry.blob_bytes - len(entry.meta_bytes)
                    if pad_len > 0:
                        w.zeros(pad_len)
                else:
                    assert entry.src is not None
                    if entry.dtype == DType.Q4_AFFINE:
                        _stream_q4_tensor(
                            readers,
                            entry.src,
                            entry,
                            use_rco=use_rco,
                            workers=max(1, int(workers)),
                            w=w,
                        )
                        content_end = entry.params_offset + entry.params_bytes
                    else:
                        _stream_float_tensor(readers, entry.src, entry.dtype, entry.name, w)
                        content_end = entry.data_bytes
                    tail_pad = entry.blob_bytes - content_end
                    if tail_pad > 0:
                        w.zeros(tail_pad)

                metas.append(
                    PackedTensorMeta(
                        name=entry.name,
                        kind=entry.kind,
                        dtype=entry.dtype,
                        quant_bits=entry.quant_bits,
                        group_size=entry.group_size,
                        layer=entry.layer,
                        expert=entry.expert,
                        shape=entry.shape,
                        blob_offset=entry.blob_offset,
                        blob_bytes=entry.blob_bytes,
                        data_bytes=entry.data_bytes,
                        params_offset=entry.params_offset,
                        params_bytes=entry.params_bytes,
                        blob_crc32=w.crc & 0xFFFFFFFF,
                        layout=TensorLayout.ROW_MAJOR,
                        quant_param_kind=QuantParamKind.AFFINE_SCALE_BIAS,
                    )
                )

            dir_raw = _pack_directory(metas)
            hdr_flags = FLAG_EMBEDDED_METADATA if embed_metadata else 0
            hdr = _pack_header(
                model_id_bytes,
                len(metas),
                dir_offset,
                dir_bytes,
                _crc32(dir_raw),
                flags=hdr_flags,
            )
            out_fh.seek(0)
            out_fh.write(hdr)
            if dir_raw:
                out_fh.seek(dir_offset)
                out_fh.write(dir_raw)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(partial, out_p)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    finally:
        readers.close()

    return metas
