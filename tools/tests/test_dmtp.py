"""Unit and real-HF metadata validation tests for M9.20 DMTP (`DFlash2-HC`) offline exporter."""

from __future__ import annotations

import io
import json
import os
import pathlib
import random
import re
import struct
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout

from aminfer_tools import APPLE_PAGE_SIZE
from aminfer_tools.agx_check import (
    DEFAULT_KERNEL_MANIFEST,
    DMTP_KERNEL_MANIFEST,
    has_metal_toolchain,
    resolve_kernel_manifest,
)
from aminfer_tools.amf import (
    FLAG_EMBEDDED_METADATA,
    META_CONFIG_JSON,
    AmfReader,
    DType,
    TensorKind,
    TensorLayout,
    f32_to_bf16_bytes,
)
from aminfer_tools.cli import main as cli_main
from aminfer_tools.dmtp import (
    build_dmtp_config_dict,
    export_qwen4_dmtp,
    is_dmtp_checkpoint,
    is_dmtp_config,
    normalize_dmtp_tensor_name,
    resolve_dmtp_quant_profile,
    validate_dmtp_metadata_dir,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _require_bin_enabled() -> bool:
    return os.environ.get("AMINFER_REQUIRE_BIN", "0").strip() == "1"


def _resolve_real_dmtp_dir() -> pathlib.Path | None:
    env_dir = os.environ.get("AMINFER_DMTP_DIR", "").strip()
    if env_dir:
        return pathlib.Path(env_dir)
    models_dir = os.environ.get("AMINFER_MODELS_DIR", "").strip()
    if models_dir:
        cand = pathlib.Path(models_dir) / "Qwen4-35B-A3B-dmtp"
        if cand.is_dir():
            return cand
    return None


def _resolve_aminfer_bin() -> pathlib.Path:
    env_bin = os.environ.get("AMINFER_BIN", "").strip()
    if env_bin:
        return pathlib.Path(env_bin)
    return REPO_ROOT / "zig-out" / "bin" / "aminfer"


def _require_or_skip_aminfer_bin(test: unittest.TestCase) -> pathlib.Path:
    bin_path = _resolve_aminfer_bin()
    if bin_path.is_file():
        return bin_path
    msg = f"missing compiled binary {bin_path}; run `zig build` first"
    if _require_bin_enabled():
        test.fail(msg)
    raise unittest.SkipTest(f"{msg} (set AMINFER_REQUIRE_BIN=1 to require)")


def _verify_amf_with_zig(test: unittest.TestCase, amf_path: pathlib.Path, expected_tensors: int) -> None:
    aminfer_bin = _require_or_skip_aminfer_bin(test)
    proc = subprocess.run(
        [str(aminfer_bin), "verify-amf", str(amf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    test.assertEqual(proc.returncode, 0, f"verify-amf failed on {amf_path}:\n{proc.stdout}\n{proc.stderr}")
    test.assertIsNotNone(re.search(r"^amf\.status\s+ok$", proc.stdout, re.MULTILINE), proc.stdout)
    test.assertIsNotNone(
        re.search(rf"^amf\.tensors\s+{expected_tensors}$", proc.stdout, re.MULTILINE),
        f"expected amf.tensors={expected_tensors} in:\n{proc.stdout}",
    )


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    offset = 0
    payloads: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payloads.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_padded = hdr_bytes + b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_padded)))
        fh.write(hdr_padded)
        for p in payloads:
            fh.write(p)


def _write_synth_dmtp_checkpoint(
    out_dir: pathlib.Path,
    *,
    num_layers: int = 2,
    hidden_size: int = 128,
    intermediate_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 256,
    hc_count: int = 4,
    hc_lowrank: int = 64,
    selector_rank: int = 64,
    conv_k: int = 2,
    conv_g: int = 16,
    seed: int = 920,
) -> tuple[dict[str, object], dict[str, list[float]], int]:
    rng = random.Random(seed)
    h = hidden_size
    hc_h = hc_count * h
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    kp_rows = 2 * conv_k * (h // conv_g)
    layer_types = ["sliding_attention"] * max(num_layers - 1, 0) + (["full_attention"] if num_layers >= 1 else [])
    cfg: dict[str, object] = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "dtype": "bfloat16",
        "hidden_size": h,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab_size,
        "rope_theta": 10000000.0,
        "rope_scaling": {"rope_type": "default", "mrope_section": [11, 11, 10], "mrope_interleaved": True},
        "partial_rotary_factor": 0.25,
        "layer_types": layer_types,
        "sliding_window": 2049,
        "is_causal": False,
        "block_size": 8,
        "num_target_layers": 40,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 248280,
            "mask_mode": "consecutive",
            "is_causal": False,
            "swa_window_size": 2048,
            "target_layer_ids": [0, 10, 20, 30, 39],
            "target_hidden_source": "post_next_hc_mix",
            "zero_centered_gamma": {
                "block_norms": True,
                "hidden_norm": True,
                "pre_fc_norm": True,
                "hc_norm": True,
            },
            "use_attn_output_gate": True,
            "use_hc": True,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "hc_per_branch_norm": True,
            "clip_mlp_output": 1000.0,
            "use_final_hc_mixer": True,
            "has_final_layernorm": False,
            "conv_type": "dflash2",
            "conv_kernel_size": conv_k,
            "conv_group_size": conv_g,
            "selector_rank": selector_rank,
            "selector_top_k": 16,
            "conv_base_kernel_identity_folded": True,
            "mtp_prefix": True,
            "mtp_t1_residual": True,
            "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
            "mtp_t1_residual_rank": hc_lowrank,
            "mtp_t1_residual_eps": 1e-6,
            "mtp_t1_residual_norm_zero_centered_gamma": False,
            "mtp_t1_input_slot": 1,
            "scored_query_slots": [1, 2, 3, 4, 5, 6],
            "mtp_proposal_token_count": 1,
            "dflash_proposal_token_count": 6,
            "total_proposal_token_count": 8,
            "mtp": True,
        },
    }

    ref_vals: dict[str, list[float]] = {}
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def _add(name: str, shape: tuple[int, ...], vals: list[float]) -> None:
        raw = f32_to_bf16_bytes(vals)
        tensors[name] = ("BF16", shape, raw)
        ref_vals[normalize_dmtp_tensor_name(name)] = vals

    def _rand_vec(cnt: int, scale: float = 0.25) -> list[float]:
        return [scale * ((rng.random() * 2.0) - 1.0) for _ in range(cnt)]

    _add("fc.weight", (h, 5 * h), _rand_vec(h * 5 * h))
    _add("hidden_norm.weight", (h,), _rand_vec(h, 0.1))
    _add("hc_mixer.hc_norm.weight", (hc_h,), _rand_vec(hc_h, 0.2))
    _add("hc_mixer.input_mix_weight_down.weight", (hc_lowrank, hc_h), _rand_vec(hc_lowrank * hc_h))
    _add("hc_mixer.input_mix_weight_up.weight", (hc_h, hc_lowrank), _rand_vec(hc_h * hc_lowrank))
    _add("mtp_prefix_conditioner.norm.weight", (h,), _rand_vec(h, 0.02))
    _add("mtp_prefix_conditioner.down_proj.weight", (hc_lowrank, h), _rand_vec(hc_lowrank * h))
    _add("mtp_prefix_conditioner.proj.weight", (h, hc_lowrank), _rand_vec(h * hc_lowrank))
    _add("candidate_selector.hidden_projection.weight", (selector_rank, h), _rand_vec(selector_rank * h))
    _add("candidate_selector.predecessor_codebook", (vocab_size, selector_rank), _rand_vec(vocab_size * selector_rank))
    _add("candidate_selector.successor_codebook", (vocab_size, selector_rank), _rand_vec(vocab_size * selector_rank))

    for l_idx in range(num_layers):
        _add(f"layers.{l_idx}.self_attn.q_proj.weight", (q_dim, h), _rand_vec(q_dim * h))
        _add(f"layers.{l_idx}.self_attn.k_proj.weight", (kv_dim, h), _rand_vec(kv_dim * h))
        _add(f"layers.{l_idx}.self_attn.v_proj.weight", (kv_dim, h), _rand_vec(kv_dim * h))
        _add(f"layers.{l_idx}.self_attn.o_proj.weight", (h, q_dim), _rand_vec(h * q_dim))
        _add(f"layers.{l_idx}.self_attn.output_gate_proj.weight", (q_dim, h), _rand_vec(q_dim * h))
        _add(f"layers.{l_idx}.self_attn.q_norm.weight", (head_dim,), _rand_vec(head_dim, 0.3))
        _add(f"layers.{l_idx}.self_attn.k_norm.weight", (head_dim,), _rand_vec(head_dim, 0.3))

        for hc_sub in ("attn_hc", "mlp_hc"):
            _add(f"layers.{l_idx}.{hc_sub}.hc_norm.weight", (hc_h,), _rand_vec(hc_h, 0.2))
            _add(f"layers.{l_idx}.{hc_sub}.input_mix_weight_down.weight", (hc_lowrank, hc_h), _rand_vec(hc_lowrank * hc_h))
            _add(f"layers.{l_idx}.{hc_sub}.input_mix_weight_up.weight", (hc_h, hc_lowrank), _rand_vec(hc_h * hc_lowrank))
            _add(f"layers.{l_idx}.{hc_sub}.block_inject_weight.weight", (hc_count, hc_h), _rand_vec(hc_count * hc_h))

        _add(f"layers.{l_idx}.mlp.gate_proj.weight", (intermediate_size, h), _rand_vec(intermediate_size * h))
        _add(f"layers.{l_idx}.mlp.up_proj.weight", (intermediate_size, h), _rand_vec(intermediate_size * h))
        _add(f"layers.{l_idx}.mlp.down_proj.weight", (h, intermediate_size), _rand_vec(h * intermediate_size))
        _add(f"layers.{l_idx}.attention_conv.base_kernel", (2, conv_k, h), _rand_vec(2 * conv_k * h, 1.0))
        _add(f"layers.{l_idx}.attention_conv.kernel_projection.weight", (kp_rows, h), _rand_vec(kp_rows * h))
        _add(f"layers.{l_idx}.mlp_conv.base_kernel", (2, conv_k, h), _rand_vec(2 * conv_k * h, 1.0))
        _add(f"layers.{l_idx}.mlp_conv.kernel_projection.weight", (kp_rows, h), _rand_vec(kp_rows * h))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_safetensors(out_dir / "model.safetensors", tensors)
    return cfg, ref_vals, len(tensors)


class DmtpTests(unittest.TestCase):
    def test_detection_and_name_compaction(self) -> None:
        dmtp_cfg = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "dflash_config": {
                "mtp": True,
                "use_hc": True,
                "selector_rank": 256,
                "conv_kernel_size": 2,
            },
        }
        legacy_dflash2 = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "dflash_config": {"selector_rank": 256, "conv_kernel_size": 2},
        }
        qwen4_backbone = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {"hc_count": 4, "hc_lowrank": 256, "mtp": {"hybrid": True}},
        }
        self.assertTrue(is_dmtp_config(dmtp_cfg))
        self.assertTrue(
            is_dmtp_config(
                dmtp_cfg,
                tensor_names=["mtp_prefix_conditioner.norm.weight", "fc.weight"],
            )
        )
        self.assertTrue(
            is_dmtp_config(
                dmtp_cfg,
                tensor_names=["candidate_selector.predecessor_codebook", "layers.0.attn_hc.blk_inj.weight"],
            )
        )
        self.assertFalse(is_dmtp_config(legacy_dflash2))
        self.assertFalse(is_dmtp_config(legacy_dflash2, tensor_names=["candidate_selector.predecessor_codebook", "fc.weight"]))
        self.assertFalse(is_dmtp_config(qwen4_backbone))

        cases = {
            "layers.0.attention_conv.kernel_projection.weight": "layers.0.attn_conv.kernel_projection.weight",
            "layers.4.attention_conv.base_kernel": "layers.4.attn_conv.base_kernel",
            "layers.0.attn_hc.input_mix_weight_down.weight": "layers.0.attn_hc.in_mix_dn.weight",
            "layers.0.attn_hc.input_mix_weight_up.weight": "layers.0.attn_hc.in_mix_up.weight",
            "layers.0.attn_hc.block_inject_weight.weight": "layers.0.attn_hc.blk_inj.weight",
            "layers.0.attn_hyper_connection.block_inject_weight": "layers.0.attn_hc.blk_inj.weight",
            "layers.1.mlp_hyper_connection.input_mix_weight_down": "layers.1.mlp_hc.in_mix_dn.weight",
            "hyper_connection_mixer.input_mix_weight_up": "hc_mixer.in_mix_up.weight",
            "hc_mixer.input_mix_weight_down.weight": "hc_mixer.in_mix_dn.weight",
            "hc_mixer.hc_norm": "hc_mixer.hc_norm.weight",
            "fc.weight": "fc.weight",
            "hidden_norm.weight": "hidden_norm.weight",
            "mtp_prefix_conditioner.norm.weight": "mtp_prefix_conditioner.norm.weight",
            "candidate_selector.predecessor_codebook": "candidate_selector.predecessor_codebook",
            "layers.0.self_attn.output_gate_proj.weight": "layers.0.self_attn.output_gate_proj.weight",
        }
        for raw, expected in cases.items():
            got = normalize_dmtp_tensor_name(raw)
            self.assertEqual(got, expected)
            self.assertLessEqual(len(got.encode("utf-8")), 47)

        with self.assertRaises(ValueError):
            normalize_dmtp_tensor_name("x" * 48)

    def test_resolve_dmtp_quant_profile_aliases(self) -> None:
        self.assertEqual(resolve_dmtp_quant_profile("bf16"), "bf16")
        self.assertEqual(resolve_dmtp_quant_profile("uniform"), "bf16")
        self.assertEqual(resolve_dmtp_quant_profile("q4-linear"), "q4-linear")
        self.assertEqual(resolve_dmtp_quant_profile("gsq-rco"), "q4-linear")
        self.assertEqual(resolve_dmtp_quant_profile("q4-linear", quantize_codebooks=True), "q4-all")
        self.assertEqual(resolve_dmtp_quant_profile("gsq-rco", quantize_codebooks=True), "q4-all")
        self.assertEqual(resolve_dmtp_quant_profile("q4-all"), "q4-all")
        with self.assertRaises(ValueError):
            resolve_dmtp_quant_profile("bf16", quantize_codebooks=True)

    def test_build_dmtp_config_dict_complete_fields_and_idempotent(self) -> None:
        raw_cfg = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 2048,
            "intermediate_size": 512,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "rope_scaling": {"rope_type": "default", "mrope_section": [11, 11, 10], "mrope_interleaved": True},
            "partial_rotary_factor": 0.25,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "sliding_window": 2049,
            "is_causal": False,
            "block_size": 8,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 248280,
                "mask_mode": "consecutive",
                "is_causal": False,
                "swa_window_size": 2048,
                "target_layer_ids": [0, 10, 20, 30, 39],
                "target_hidden_source": "post_next_hc_mix",
                "zero_centered_gamma": {"block_norms": True, "hidden_norm": True, "pre_fc_norm": True, "hc_norm": True},
                "use_attn_output_gate": True,
                "use_hc": True,
                "hc_count": 4,
                "hc_lowrank": 256,
                "hc_per_branch_norm": True,
                "clip_mlp_output": 1000.0,
                "use_final_hc_mixer": True,
                "has_final_layernorm": False,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "conv_base_kernel_identity_folded": True,
                "has_draft_embedding": False,
                "mtp_prefix": True,
                "mtp_t1_residual": True,
                "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
                "mtp_t1_residual_rank": 256,
                "mtp_t1_residual_eps": 1e-6,
                "mtp_t1_residual_norm_zero_centered_gamma": False,
                "mtp_t1_input_slot": 1,
                "scored_query_slots": [1, 2, 3, 4, 5, 6],
                "mtp_proposal_token_count": 1,
                "dflash_proposal_token_count": 6,
                "total_proposal_token_count": 8,
                "mtp": True,
            },
        }
        out = build_dmtp_config_dict(raw_cfg)
        expected = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "draft_kind": "dflash2",
            "dflare_format": "dflash2",
            "dflash_version": 2,
            "hidden_size": 2048,
            "intermediate_size": 512,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "v_head_dim": 256,
            "vocab_size": 248320,
            "block_size": 8,
            "mask_token_id": 248280,
            "mask_mode": "consecutive",
            "target_layer_ids": [0, 10, 20, 30, 39],
            "target_hidden_source": "post_next_hc_mix",
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "sliding_window": 2049,
            "swa_window_size": 2048,
            "is_causal": False,
            "attention_causal": False,
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "rope_dim": 64,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
            "rms_norm_eps": 1e-6,
            "use_gemma_norm": True,
            "rmsnorm_unit_offset": True,
            "use_hc": True,
            "hc_count": 4,
            "hc_lowrank": 256,
            "hc_per_branch_norm": True,
            "use_final_hc_mixer": True,
            "has_final_layernorm": False,
            "use_attn_output_gate": True,
            "clip_mlp_output": 1000.0,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "conv_layout": "attn_conv",
            "conv_base_kernel_identity_folded": True,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "has_embed_tokens": False,
            "mtp": True,
            "mtp_prefix": True,
            "mtp_t1_residual": True,
            "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
            "mtp_t1_residual_rank": 256,
            "mtp_t1_residual_eps": 1e-6,
            "mtp_t1_residual_norm_zero_centered_gamma": False,
            "mtp_t1_input_slot": 1,
            "scored_query_slots": [1, 2, 3, 4, 5, 6],
            "mtp_proposal_token_count": 1,
            "dflash_proposal_token_count": 6,
            "total_proposal_token_count": 8,
        }
        self.assertEqual(out, expected)
        self.assertEqual(build_dmtp_config_dict(out), out)
        self.assertTrue(is_dmtp_config(out))

    def test_synth_export_all_three_modes_and_verify_amf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_dir = root / "synth_dmtp"
            _, ref_vals, n_weights = _write_synth_dmtp_checkpoint(src_dir)
            self.assertEqual(n_weights, 11 + 2 * 22)

            # 1. BF16 export via export_qwen4_dmtp (auto sibling dmtp_config.json)
            bf16_amf = root / "bf16" / "dmtp.amf"
            metas_bf16 = export_qwen4_dmtp(src_dir, bf16_amf, quant_profile="bf16")
            self.assertEqual(len(metas_bf16), n_weights + 1)
            bf16_cfg_p = bf16_amf.with_name("dmtp_config.json")
            self.assertTrue(bf16_cfg_p.is_file())
            with AmfReader(bf16_amf, verify_header_crc=True, verify_dir_crc=True) as rdr:
                self.assertEqual(rdr.header.flags & FLAG_EMBEDDED_METADATA, FLAG_EMBEDDED_METADATA)
                weights = [m for m in rdr.entries if m.kind != TensorKind.METADATA]
                self.assertEqual(len(weights), n_weights)
                self.assertTrue(all(m.dtype == DType.BF16 for m in weights))
                self.assertTrue(all(m.layout == TensorLayout.ROW_MAJOR for m in weights))
                self.assertTrue(all(m.blob_offset % APPLE_PAGE_SIZE == 0 and m.blob_bytes % APPLE_PAGE_SIZE == 0 for m in rdr.entries))
                self.assertLessEqual(max(len(m.name.encode("utf-8")) for m in weights), 43)
                self.assertIn("layers.0.attn_conv.kernel_projection.weight", rdr.by_name)
                self.assertIn("layers.0.attn_hc.blk_inj.weight", rdr.by_name)
                self.assertIn("layers.0.attn_hc.in_mix_dn.weight", rdr.by_name)
                self.assertIn("layers.1.mlp_hc.blk_inj.weight", rdr.by_name)
                self.assertEqual(rdr.read_metadata_bytes(META_CONFIG_JSON, verify_crc=True), bf16_cfg_p.read_bytes())

            # 2. q4-linear export via CLI convert-dmtp
            q4lin_amf = root / "q4lin" / "dmtp-q4lin.amf"
            q4lin_cfg = root / "q4lin" / "custom_q4lin.json"
            rc = cli_main(
                [
                    "convert-dmtp",
                    "--input",
                    str(src_dir),
                    "--output",
                    str(q4lin_amf),
                    "--config-output",
                    str(q4lin_cfg),
                    "--quant-profile",
                    "q4-linear",
                    "--workers",
                    "2",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(q4lin_cfg.is_file())
            with AmfReader(q4lin_amf, verify_header_crc=True, verify_dir_crc=True) as rdr:
                self.assertLessEqual(max(len(m.name.encode("utf-8")) for m in rdr.entries), 43)
                for m in rdr.entries:
                    if m.kind == TensorKind.METADATA:
                        continue
                    self.assertEqual(m.layout, TensorLayout.ROW_MAJOR, msg=m.name)
                    if len(m.shape) != 2 or m.name in (
                        "candidate_selector.predecessor_codebook",
                        "candidate_selector.successor_codebook",
                    ):
                        self.assertEqual(m.dtype, DType.BF16, msg=m.name)
                    else:
                        self.assertEqual(m.dtype, DType.Q4_AFFINE, msg=m.name)
                        self.assertEqual(m.group_size, 64, msg=m.name)
                for l_idx in range(2):
                    for hc_sub in ("attn_hc", "mlp_hc"):
                        bi = rdr.by_name[f"layers.{l_idx}.{hc_sub}.blk_inj.weight"]
                        dn = rdr.by_name[f"layers.{l_idx}.{hc_sub}.in_mix_dn.weight"]
                        self.assertEqual(bi.dtype, dn.dtype)
                        self.assertEqual(bi.dtype, DType.Q4_AFFINE)
                        self.assertEqual(bi.group_size, dn.group_size)
                # Spot-check dequantized Q4 fidelity on blk_inj & q_proj
                bi_entry = rdr.by_name["layers.0.attn_hc.blk_inj.weight"]
                got_bi = [v for row in rdr.read_rows_f32(bi_entry, range(bi_entry.shape[0])) for v in row]
                exp_bi = ref_vals["layers.0.attn_hc.blk_inj.weight"]
                max_err = max(abs(a - b) for a, b in zip(got_bi, exp_bi, strict=True))
                self.assertLess(max_err, 0.05)

            # 3. q4-all export via CLI convert-dmtp --quant-profile q4-all
            q4all_amf = root / "q4all" / "dmtp-q4.amf"
            rc_all = cli_main(
                [
                    "convert-dmtp",
                    "--input",
                    str(src_dir),
                    "--output",
                    str(q4all_amf),
                    "--quant-profile",
                    "q4-all",
                    "--workers",
                    "1",
                ]
            )
            self.assertEqual(rc_all, 0)
            self.assertTrue(q4all_amf.with_name("dmtp-q4_config.json").is_file())
            with AmfReader(q4all_amf, verify_header_crc=True, verify_dir_crc=True) as rdr:
                for m in rdr.entries:
                    if m.kind == TensorKind.METADATA:
                        continue
                    self.assertEqual(m.layout, TensorLayout.ROW_MAJOR, msg=m.name)
                    if len(m.shape) != 2:
                        self.assertEqual(m.dtype, DType.BF16, msg=m.name)
                    else:
                        self.assertEqual(m.dtype, DType.Q4_AFFINE, msg=m.name)
                        self.assertEqual(m.group_size, 64, msg=m.name)
                pred_e = rdr.by_name["candidate_selector.predecessor_codebook"]
                got_pred = [v for row in rdr.read_rows_f32(pred_e, range(4)) for v in row]
                exp_pred = ref_vals["candidate_selector.predecessor_codebook"][: 4 * 64]
                self.assertLess(max(abs(a - b) for a, b in zip(got_pred, exp_pred, strict=True)), 0.05)

            _verify_amf_with_zig(self, bf16_amf, n_weights + 1)
            _verify_amf_with_zig(self, q4lin_amf, n_weights + 1)
            _verify_amf_with_zig(self, q4all_amf, n_weights + 1)

    def test_pack_amf_dmtp_detection_quantize_codebooks_and_inspect_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src_dir = root / "dmtp_src"
            _, _, n_weights = _write_synth_dmtp_checkpoint(src_dir)

            # inspect-metadata auto-detects dmtp
            out_insp = io.StringIO()
            with redirect_stdout(out_insp):
                rc_insp = cli_main(["inspect-metadata", "--input", str(src_dir), "--json"])
            self.assertEqual(rc_insp, 0)
            insp = json.loads(out_insp.getvalue())
            self.assertEqual(insp["arch"], "dmtp")
            self.assertEqual(insp["errors"], [])
            self.assertEqual(insp["tensor_count"], n_weights)
            self.assertLessEqual(insp["max_name_bytes"], 43)

            # pack-amf uniform -> BF16
            p_bf16 = root / "pack_bf16" / "dmtp.amf"
            self.assertEqual(
                cli_main(["pack-amf", "--input", str(src_dir), "--output", str(p_bf16), "--quant-profile", "uniform", "--dtype", "bf16"]),
                0,
            )
            with AmfReader(p_bf16) as rdr:
                self.assertTrue(all(m.dtype == DType.BF16 for m in rdr.entries if m.kind != TensorKind.METADATA))

            # pack-amf gsq-rco -> q4-linear (codebooks stay BF16)
            p_q4l = root / "pack_q4l" / "dmtp-q4lin.amf"
            self.assertEqual(
                cli_main(["pack-amf", "--input", str(src_dir), "--output", str(p_q4l), "--quant-profile", "gsq-rco"]),
                0,
            )
            with AmfReader(p_q4l) as rdr:
                self.assertEqual(rdr.by_name["candidate_selector.predecessor_codebook"].dtype, DType.BF16)
                self.assertEqual(rdr.by_name["layers.0.attn_hc.blk_inj.weight"].dtype, DType.Q4_AFFINE)

            # pack-amf gsq-rco --quantize-codebooks -> q4-all
            p_q4a = root / "pack_q4a" / "dmtp-q4.amf"
            self.assertEqual(
                cli_main(
                    [
                        "pack-amf",
                        "--input",
                        str(src_dir),
                        "--output",
                        str(p_q4a),
                        "--quant-profile",
                        "gsq-rco",
                        "--quantize-codebooks",
                    ]
                ),
                0,
            )
            with AmfReader(p_q4a) as rdr:
                self.assertEqual(rdr.by_name["candidate_selector.predecessor_codebook"].dtype, DType.Q4_AFFINE)
                self.assertEqual(rdr.by_name["candidate_selector.successor_codebook"].dtype, DType.Q4_AFFINE)

    def test_agx_check_dmtp_suite_keeps_baseline_intact(self) -> None:
        self.assertEqual(len(DEFAULT_KERNEL_MANIFEST), 19)
        self.assertGreaterEqual(len(DMTP_KERNEL_MANIFEST), 10)
        self.assertEqual(len(resolve_kernel_manifest("baseline")), 19)
        self.assertEqual(resolve_kernel_manifest("dmtp"), DMTP_KERNEL_MANIFEST)
        self.assertGreater(len(resolve_kernel_manifest("all")), 19)
        if has_metal_toolchain():
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "check-agx-registers",
                        "--suite",
                        "dmtp",
                        "--arch",
                        "applegpu_g16g",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["all_passed"])
            self.assertEqual(payload["failed_count"], 0)
            for row in payload["results"]:
                self.assertEqual(row["stack_spill_bytes"], 0, msg=row["label"])

    def test_real_hf_dmtp_metadata_and_header_validation(self) -> None:
        dmtp_dir = _resolve_real_dmtp_dir()
        if dmtp_dir is None or not dmtp_dir.is_dir():
            self.skipTest("real DMTP staging dir not present (set AMINFER_DMTP_DIR or AMINFER_MODELS_DIR)")
        self.assertTrue(is_dmtp_checkpoint(dmtp_dir))
        rep = validate_dmtp_metadata_dir(dmtp_dir)
        self.assertEqual(rep.errors, ())
        self.assertEqual(rep.tensor_count, 121)
        self.assertEqual(rep.long_names, 0)
        self.assertEqual(rep.max_name_bytes, 43)
        self.assertEqual(rep.num_hidden_layers, 5)
        self.assertEqual(rep.hidden_size, 2048)
        self.assertEqual(rep.vocab_size, 248320)
        self.assertEqual(rep.hc_count, 4)
        self.assertEqual(rep.hc_lowrank, 256)
        self.assertEqual(rep.selector_rank, 256)
        self.assertEqual(rep.target_layer_ids, (0, 10, 20, 30, 39))

        raw_cfg = json.loads((dmtp_dir / "config.json").read_text(encoding="utf-8"))
        built = build_dmtp_config_dict(raw_cfg)
        self.assertEqual(built["sliding_window"], 2049)
        self.assertEqual(built["swa_window_size"], 2048)
        self.assertFalse(built["is_causal"])
        self.assertTrue(built["conv_base_kernel_identity_folded"])
        self.assertTrue(built["use_gemma_norm"])
        self.assertTrue(built["rmsnorm_unit_offset"])
        self.assertFalse(built["mtp_t1_residual_norm_zero_centered_gamma"])
        self.assertEqual(built["clip_mlp_output"], 1000.0)
        self.assertEqual(built["scored_query_slots"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(built["target_hidden_source"], "post_next_hc_mix")


if __name__ == "__main__":
    unittest.main()
