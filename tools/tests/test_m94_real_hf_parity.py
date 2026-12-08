"""W28 real-HF parity tests for Qwen3.8-Flash-Next (`qwen4_exp`) & DeepSeek-V4.1-Flash-1017 (`deepseek41`)."""

from __future__ import annotations

import json
import os
import pathlib
import random
import struct
import subprocess
import tempfile
import unittest

from aminfer_tools import APPLE_PAGE_SIZE
from aminfer_tools.amf import (
    FLAG_EMBEDDED_METADATA,
    META_CONFIG_JSON,
    AmfReader,
    DType,
    TensorKind,
    e4m3_byte_to_f32,
    retag_amf_cold_experts,
)
from aminfer_tools.cli import main as cli_main
from aminfer_tools.deepseek41 import (
    DEEPSEEK41_PRESETS,
    TIER_WIRED_BUDGET_BYTES,
    HardwareTierError,
    convert_deepseek41_checkpoint,
    generate_synth_deepseek41_bundle,
    is_engram_tensor,
)
from aminfer_tools.deepseek41 import validate_hf_metadata_dir as validate_ds_dir
from aminfer_tools.glm5 import build_glm5_dflash2_config_dict, validate_glm5_dflash2_metadata_dir
from aminfer_tools.gsq_rco import _role_of_tensor, resolve_gsq_arch_tier_profile
from aminfer_tools.mimo_v2 import dequantize_hf_mxfp4_row_f32
from aminfer_tools.qwen4_exp import (
    _resolve_default_cold_experts_per_layer,
    build_qwen4_mtp_config_dict,
    generate_real_hf_qwen4_synth_bundle,
    is_dense_ple_tensor,
    is_ple_tensor,
    normalize_qwen4_tensor_name,
    pack_qwen4_checkpoint,
    validate_hf_metadata_dir as validate_qwen4_metadata_dir,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
AMINFER_BIN = REPO_ROOT / "zig-out" / "bin" / "aminfer"


def _require_bin_enabled() -> bool:
    return os.environ.get("AMINFER_REQUIRE_BIN", "0").strip() == "1"


def _resolve_aminfer_bin() -> pathlib.Path:
    override = os.environ.get("AMINFER_BIN", "").strip()
    if override:
        return pathlib.Path(override)
    return AMINFER_BIN


def _require_or_skip_aminfer_bin(test: unittest.TestCase) -> pathlib.Path:
    bin_path = _resolve_aminfer_bin()
    if bin_path.is_file():
        return bin_path
    msg = f"missing compiled binary {bin_path}; run `zig build` first"
    if _require_bin_enabled():
        test.fail(msg)
    raise unittest.SkipTest(f"{msg} (set AMINFER_REQUIRE_BIN=1 to require)")


def _write_safetensors(
    path: pathlib.Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]
) -> None:
    header: dict[str, object] = {}
    cursor = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for chunk in chunks:
            fh.write(chunk)


def _verify_amf_cli(tc: unittest.TestCase, amf_path: pathlib.Path) -> None:
    aminfer_bin = _require_or_skip_aminfer_bin(tc)
    res = subprocess.run(
        [str(aminfer_bin), "verify-amf", str(amf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    tc.assertEqual(
        res.returncode,
        0,
        msg=f"verify-amf failed for {amf_path}:\n{res.stdout}\n{res.stderr}",
    )


def _bf16_list(values: list[float]) -> bytes:
    u16s = [
        (struct.unpack("<I", struct.pack("<f", v))[0] >> 16) & 0xFFFF for v in values
    ]
    return struct.pack(f"<{len(u16s)}H", *u16s)


class TestQwen4RealHfParity(unittest.TestCase):
    def test_qwen4_name_compaction_and_ple_dense_vs_shard_classification(self) -> None:
        long_samples = [
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.layers.47.attn_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.47.mlp_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.47.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.47.self_attn.indexer.q_layernorm.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        ]
        for raw in long_samples:
            compacted = normalize_qwen4_tensor_name(raw)
            self.assertLessEqual(
                len(compacted.encode("utf-8")), 47, msg=f"name > 47B: {compacted}"
            )

        self.assertEqual(
            normalize_qwen4_tensor_name(
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                mtp_standalone=True,
            ),
            "hc_mixer.in_mix_dn.weight",
        )
        self.assertEqual(
            normalize_qwen4_tensor_name(
                "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
                mtp_standalone=True,
            ),
            "layers.0.attn.idx.qk_proj.weight",
        )

        # Dense PLE conditioning stays wired; ONLY external N-gram lookup shards are SPARSE_TABLE.
        self.assertTrue(
            is_dense_ple_tensor("model.language_model.layers.1.ple.conv1d.weight")
        )
        self.assertTrue(
            is_dense_ple_tensor("model.language_model.layers.1.ple.key_proj.weight")
        )
        self.assertTrue(
            is_dense_ple_tensor(
                "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
            )
        )
        self.assertFalse(
            is_ple_tensor("model.language_model.layers.1.ple.conv1d.weight")
        )
        self.assertFalse(
            is_ple_tensor(
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"
            )
        )
        self.assertTrue(
            is_ple_tensor(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            )
        )
        self.assertTrue(is_ple_tensor("model.layers.0.ple.weight"))

    def test_qwen4_real_hf_synth_conversion_slicing_and_verify_amf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "q4_real_hf"
            bundle = generate_real_hf_qwen4_synth_bundle(
                out_dir,
                num_layers=4,
                hidden_size=128,
                vocab_size=512,
                num_experts=4,
                moe_intermediate_size=64,
                hc_count=4,
                hc_lowrank=16,
                ple_shards=2,
                ple_rows_per_shard=64,
                ple_embed_dim=64,
                include_mtp=True,
                include_vision_sidecar=True,
                seed=77,
            )

            self.assertEqual(len(bundle.ple_paths), 2)
            self.assertIsNotNone(bundle.mtp_path)
            self.assertIsNotNone(bundle.mtp_config_path)
            self.assertIsNotNone(bundle.vision_path)
            self.assertTrue(bundle.config_path.is_file())

            with AmfReader(
                bundle.amf_path, verify_header_crc=True, verify_dir_crc=True
            ) as r:
                names = set(r.by_name.keys())
                for m in r.entries:
                    self.assertLessEqual(len(m.name.encode("utf-8")), 47)
                    self.assertEqual(m.blob_offset % APPLE_PAGE_SIZE, 0)
                    self.assertEqual(m.blob_bytes % APPLE_PAGE_SIZE, 0)
                    r.read_blob(m, verify_crc=True)

                # hc_count=4 hyper-connection projections present with compacted names.
                self.assertIn("hc_mixer.hc_norm.weight", names)
                self.assertIn("hc_mixer.in_mix_dn.weight", names)
                self.assertIn("layers.0.attn_hc.blk_inj.weight", names)
                self.assertIn("layers.0.mlp_hc.in_mix_up.weight", names)

                # GDN projection splits & F32 SSM parameters.
                self.assertIn("layers.0.linear_attn.q_proj.weight", names)
                self.assertIn("layers.0.linear_attn.k_proj.weight", names)
                self.assertIn("layers.0.linear_attn.v_proj.weight", names)
                self.assertIn("layers.0.linear_attn.g_proj.weight", names)
                self.assertIn("layers.0.linear_attn.a_proj.weight", names)
                self.assertIn("layers.0.linear_attn.b_proj.weight", names)
                self.assertIn("layers.0.linear_attn.o_proj.weight", names)
                self.assertEqual(
                    r.by_name["layers.0.linear_attn.conv1d.weight"].dtype, DType.F32
                )
                self.assertEqual(
                    r.by_name["layers.0.linear_attn.conv1d.weight"].shape[1], 4
                )
                self.assertEqual(
                    r.by_name["layers.0.linear_attn.dt_bias"].dtype, DType.F32
                )

                # QSA output-gated q_proj split & indexer weights.
                self.assertIn("layers.3.self_attn.q_proj.weight", names)
                self.assertIn("layers.3.self_attn.q_gate_proj.weight", names)
                self.assertIn("layers.3.attn.idx.qk_proj.weight", names)
                self.assertIn("layers.3.attn.idx.q_norm.weight", names)
                self.assertIn("layers.3.attn.idx.k_norm.weight", names)

                # Dense PLE conditioning stays wired in model.amf (NOT SPARSE_TABLE).
                self.assertEqual(
                    r.by_name["layers.1.ple.conv1d.weight"].kind, TensorKind.DENSE
                )
                self.assertEqual(
                    r.by_name["layers.1.ple.conv1d.weight"].shape, (4 * 128, 4)
                )
                self.assertEqual(
                    r.by_name["layers.1.ple.norm_conv.weight"].kind, TensorKind.NORM
                )
                self.assertEqual(r.by_name["layers.1.ple.layer_mult"].dtype, DType.U32)
                self.assertEqual(r.by_name["layers.1.ple.layer_mult"].shape, (3, 2))
                raw_mult = r.read_blob(
                    r.by_name["layers.1.ple.layer_mult"], verify_crc=True
                )[:24]
                self.assertEqual(
                    list(struct.unpack("<3q", raw_mult)), [1000003, 2000003, 3000017]
                )

                # 3D stacked experts sliced cleanly into per-expert gate_proj, up_proj, down_proj.
                self.assertEqual(
                    r.by_name["layers.0.mlp.experts.0.gate_proj.weight"].kind,
                    TensorKind.HOT_EXPERT,
                )
                self.assertEqual(
                    r.by_name["layers.0.mlp.experts.0.up_proj.weight"].shape, (64, 128)
                )
                self.assertEqual(
                    r.by_name["layers.0.mlp.experts.3.down_proj.weight"].kind,
                    TensorKind.COLD_EXPERT,
                )
                self.assertEqual(
                    r.by_name["layers.0.mlp.shared_expert_gate.weight"].kind,
                    TensorKind.SHARED_EXPERT,
                )

            cfg_json = json.loads(bundle.config_path.read_text(encoding="utf-8"))
            self.assertEqual(
                cfg_json["ple"]["layer_multipliers"], [1000003, 2000003, 3000017]
            )
            self.assertEqual(
                cfg_json["ple"]["ngram_heads_vocab_sizes"], [16, 16, 16, 16]
            )
            self.assertTrue(cfg_json["ple"]["dense_conditioning"])

            # External NVMe PLE shards are strictly SPARSE_TABLE.
            for pp in bundle.ple_paths:
                with AmfReader(pp, verify_header_crc=True, verify_dir_crc=True) as pr:
                    self.assertEqual(len(pr.entries), 1)
                    self.assertEqual(pr.entries[0].kind, TensorKind.SPARSE_TABLE)
                _verify_amf_cli(self, pp)

            # Standalone 1L MTP .amf + mtp_config.json.
            assert bundle.mtp_path is not None and bundle.mtp_config_path is not None
            with AmfReader(
                bundle.mtp_path, verify_header_crc=True, verify_dir_crc=True
            ) as mr:
                self.assertIn("fc_embedding.weight", mr.by_name)
                self.assertIn("hc_mixer.in_mix_dn.weight", mr.by_name)
                self.assertIn("layers.0.self_attn.q_gate_proj.weight", mr.by_name)
                self.assertIn("layers.0.mlp.experts.0.gate_proj.weight", mr.by_name)
                for m in mr.entries:
                    self.assertLessEqual(len(m.name.encode("utf-8")), 47)
            _verify_amf_cli(self, bundle.mtp_path)
            _verify_amf_cli(self, bundle.amf_path)
            assert bundle.vision_path is not None
            _verify_amf_cli(self, bundle.vision_path)

    def test_qwen4_real_hf_exact_slicing_and_gsq_rco_pinning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "sf"
            amf_gsq = pathlib.Path(tmp) / "model_gsq.amf"
            h = 128
            qh, hd = 2, 64
            moe_i = 64
            n_exp = 16

            # Distinct identifiable values per expert half and per Q/gate head.
            q_rows: list[float] = []
            for h_i in range(qh):
                for _ in range(hd):
                    q_rows.extend([0.25 if h_i == 0 else 0.75] * h)
                for _ in range(hd):
                    q_rows.extend([-0.25 if h_i == 0 else -0.75] * h)

            gate_up_vals: list[float] = []
            for e_idx in range(n_exp):
                g_v = 0.125 + 0.25 * (e_idx % 2)
                u_v = -(0.125 + 0.25 * (e_idx % 2))
                gate_up_vals.extend([g_v] * (moe_i * h))
                gate_up_vals.extend([u_v] * (moe_i * h))
            down_vals = [0.25] * (n_exp * h * moe_i)

            tensors = {
                "model.language_model.embed_tokens.weight": (
                    "BF16",
                    (64, h),
                    _bf16_list([0.05] * (64 * h)),
                ),
                "lm_head.weight": ("BF16", (64, h), _bf16_list([0.05] * (64 * h))),
                "model.language_model.norm.weight": (
                    "BF16",
                    (h,),
                    _bf16_list([1.0] * h),
                ),
                "model.language_model.layers.0.input_layernorm.weight": (
                    "BF16",
                    (h,),
                    _bf16_list([1.0] * h),
                ),
                "model.language_model.layers.0.post_attention_layernorm.weight": (
                    "BF16",
                    (h,),
                    _bf16_list([1.0] * h),
                ),
                "model.language_model.layers.0.linear_attn.in_proj_a.weight": (
                    "BF16",
                    (4, h),
                    _bf16_list([0.1] * (4 * h)),
                ),
                "model.language_model.layers.0.linear_attn.in_proj_b.weight": (
                    "BF16",
                    (4, h),
                    _bf16_list([0.2] * (4 * h)),
                ),
                "model.language_model.layers.0.self_attn.q_proj.weight": (
                    "BF16",
                    (2 * qh * hd, h),
                    _bf16_list(q_rows),
                ),
                "model.language_model.layers.0.self_attn.o_proj.weight": (
                    "BF16",
                    (h, qh * hd),
                    _bf16_list([0.1] * (h * qh * hd)),
                ),
                "model.language_model.layers.0.self_attn.indexer.index_qk_proj.weight": (
                    "BF16",
                    (128, h),
                    _bf16_list([0.1] * (128 * h)),
                ),
                "model.language_model.layers.0.mlp.experts.gate_up_proj": (
                    "BF16",
                    (n_exp, 2 * moe_i, h),
                    _bf16_list(gate_up_vals),
                ),
                "model.language_model.layers.0.mlp.experts.down_proj": (
                    "BF16",
                    (n_exp, h, moe_i),
                    _bf16_list(down_vals),
                ),
            }
            cfg = {
                "model_type": "qwen4_exp",
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "num_hidden_layers": 1,
                    "layer_types": ["full_attention"],
                    "hidden_size": h,
                    "vocab_size": 64,
                    "num_attention_heads": qh,
                    "num_key_value_heads": 1,
                    "head_dim": hd,
                    "output_gate_type": "sigmoid",
                    "num_experts": n_exp,
                    "moe_intermediate_size": moe_i,
                    "tie_word_embeddings": False,
                },
            }
            _write_safetensors(sf_dir / "model.safetensors", tensors)
            (sf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            amf_u = pathlib.Path(tmp) / "model_uniform.amf"
            pack_qwen4_checkpoint(sf_dir, amf_u, quant_profile="uniform")
            with AmfReader(amf_u, verify_header_crc=True, verify_dir_crc=True) as ru:
                q_mat = ru.read_matrix_f32(
                    ru.by_name["layers.0.self_attn.q_proj.weight"]
                )
                qg_mat = ru.read_matrix_f32(
                    ru.by_name["layers.0.self_attn.q_gate_proj.weight"]
                )
                self.assertAlmostEqual(q_mat[0][0], 0.25, places=4)
                self.assertAlmostEqual(q_mat[hd][0], 0.75, places=4)
                self.assertAlmostEqual(qg_mat[0][0], -0.25, places=4)
                self.assertAlmostEqual(qg_mat[hd][0], -0.75, places=4)

                e0_g = ru.read_matrix_f32(
                    ru.by_name["layers.0.mlp.experts.0.gate_proj.weight"]
                )
                e0_u = ru.read_matrix_f32(
                    ru.by_name["layers.0.mlp.experts.0.up_proj.weight"]
                )
                e1_g = ru.read_matrix_f32(
                    ru.by_name["layers.0.mlp.experts.1.gate_proj.weight"]
                )
                e1_u = ru.read_matrix_f32(
                    ru.by_name["layers.0.mlp.experts.1.up_proj.weight"]
                )
                self.assertAlmostEqual(e0_g[0][0], 0.125, places=4)
                self.assertAlmostEqual(e0_u[0][0], -0.125, places=4)
                self.assertAlmostEqual(e1_g[0][0], 0.375, places=4)
                self.assertAlmostEqual(e1_u[0][0], -0.375, places=4)

            prof = resolve_gsq_arch_tier_profile("qwen4_exp", "24gb-m4")
            self.assertIsNotNone(prof)
            pack_qwen4_checkpoint(
                sf_dir, amf_gsq, quant_profile="gsq-rco", target_tier="24gb-m4"
            )
            with AmfReader(amf_gsq, verify_header_crc=True, verify_dir_crc=True) as rg:
                self.assertEqual(
                    rg.by_name["layers.0.linear_attn.a_proj.weight"].dtype, DType.BF16
                )
                self.assertEqual(
                    rg.by_name["layers.0.linear_attn.b_proj.weight"].dtype, DType.BF16
                )
                self.assertEqual(
                    rg.by_name["layers.0.attn.idx.qk_proj.weight"].dtype, DType.BF16
                )
            _verify_amf_cli(self, amf_gsq)

    def test_opportunistic_tiny_random_qwen4exp_conversion(self) -> None:
        models_env = os.environ.get("AMINFER_MODELS_DIR")
        if not models_env:
            self.skipTest("AMINFER_MODELS_DIR not set")
        root = pathlib.Path(models_env)
        malaiwah_dir = root / "qwen4-exp-tiny-random-bf16"
        hf_tiny_dir = root / "tiny-random-Qwen4ExpForConditionalGeneration"
        if (
            not (malaiwah_dir / "model.safetensors").is_file()
            and not (hf_tiny_dir / "model.safetensors").is_file()
        ):
            self.skipTest(
                "tiny-random Qwen4Exp fixtures not present under AMINFER_MODELS_DIR"
            )

        with tempfile.TemporaryDirectory() as tmp:
            if (malaiwah_dir / "model.safetensors").is_file():
                m_out = pathlib.Path(tmp) / "malaiwah"
                rep = pack_qwen4_checkpoint(
                    malaiwah_dir,
                    m_out / "model.amf",
                    model_id="qwen4-tiny-bf16",
                    ple_output=m_out / "ple.amf",
                    ple_shards=2,
                    mtp_output=m_out / "mtp.amf",
                    vision_sidecar=m_out / "vision.amf",
                    config_output=m_out / "config.json",
                )
                for m in rep.metas:
                    self.assertLessEqual(len(m.name.encode("utf-8")), 47)
                _verify_amf_cli(self, m_out / "model.amf")
                if (m_out / "vision.amf").is_file():
                    _verify_amf_cli(self, m_out / "vision.amf")
                for pp in rep.ple_shard_paths:
                    _verify_amf_cli(self, pp)
                if rep.mtp_amf_path is not None:
                    _verify_amf_cli(self, rep.mtp_amf_path)

            if (hf_tiny_dir / "model.safetensors").is_file():
                t_out = pathlib.Path(tmp) / "hf_tiny"
                rep_t = pack_qwen4_checkpoint(
                    hf_tiny_dir,
                    t_out / "model.amf",
                    model_id="qwen4-hf-tiny-f32",
                    ple_output=t_out / "ple.amf",
                    ple_shards=4,
                    mtp_output=t_out / "mtp.amf",
                    vision_sidecar=t_out / "vision.amf",
                    config_output=t_out / "config.json",
                )
                for m in rep_t.metas:
                    self.assertLessEqual(len(m.name.encode("utf-8")), 47)
                _verify_amf_cli(self, t_out / "model.amf")
                for pp in rep_t.ple_shard_paths:
                    _verify_amf_cli(self, pp)

    def test_qwen38_fp8_ple_mtp_gsq_rco_and_imatrix_aliases(self) -> None:
        from aminfer_tools.gsq_rco import (
            _imatrix_col_weights,
            _imatrix_direct_candidates,
        )

        # 1. Verify all 16 compacted Qwen3.8-Flash-Next names resolve Unsloth GGUF imatrix keys.
        fake_im = {
            "layers.0.self_attn.qkv_proj.weight": [1.0] * 128,
            "layers.0.self_attn.gate_proj.weight": [2.0] * 128,
            "layers.0.ssm_out.weight": [3.0] * 128,
            "layers.0.ssm_alpha.weight": [4.0] * 128,
            "layers.0.ssm_beta.weight": [5.0] * 128,
            "layers.0.hc_attn_down.weight": [6.0] * 512,
            "layers.0.hc_attn_up.weight": [7.0] * 64,
            "layers.0.hc_attn_inject.weight": [8.0] * 512,
            "layers.0.hc_ffn_down.weight": [9.0] * 512,
            "layers.0.hc_ffn_up.weight": [10.0] * 64,
            "layers.0.hc_ffn_inject.weight": [11.0] * 512,
            "layers.1.ple_key.weight": [12.0] * 128,
            "layers.1.ple_value.weight": [13.0] * 128,
            "layers.3.self_attn.q_proj.weight": [14.0] * 128,
            "layers.3.indexer.q_proj.weight": [15.0] * 128,
        }
        for name, cols, expected in (
            ("layers.0.linear_attn.q_proj.weight", 128, 1.0),
            ("layers.0.linear_attn.g_proj.weight", 128, 2.0),
            ("layers.0.linear_attn.o_proj.weight", 128, 3.0),
            ("layers.0.attn_hc.in_mix_dn.weight", 512, 6.0),
            ("layers.0.attn_hc.in_mix_up.weight", 64, 7.0),
            ("layers.0.mlp_hc.in_mix_dn.weight", 512, 9.0),
            ("layers.1.ple.key_proj.weight", 128, 12.0),
            ("layers.1.ple.value_proj.weight", 128, 13.0),
            ("layers.3.self_attn.q_gate_proj.weight", 128, 14.0),
            ("layers.3.attn.idx.qk_proj.weight", 128, 15.0),
        ):
            cw = _imatrix_col_weights(fake_im, name, cols, layer=int(name.split(".")[1]))
            self.assertIsNotNone(cw, f"missing imatrix mapping for {name}: {_imatrix_direct_candidates(name)}")
            assert cw is not None
            self.assertAlmostEqual(cw[0], expected, places=5)

        # 2. Build miniature FP8 PLE + FP8 MTP + BF16 backbone checkpoint and verify GSQ-RCO v2 output.
        def bf16_fill(count: int, val: float = 0.05) -> bytes:
            u32 = struct.unpack("<I", struct.pack("<f", val))[0]
            return struct.pack("<H", u32 >> 16) * count

        def fp8_fill(count: int, byte_val: int = 0x38) -> bytes:
            return bytes([byte_val]) * count

        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "fp8_ckpt"
            sf_dir.mkdir(parents=True)
            cfg = {
                "model_type": "qwen4_exp",
                "tie_word_embeddings": False,
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "hidden_size": 128,
                    "vocab_size": 256,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 64,
                    "hc_count": 4,
                    "hc_lowrank": 64,
                    "output_gate_type": "sigmoid",
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64,
                    "shared_expert_intermediate_size": 64,
                    "ple_embed_dim": 128,
                    "ple_layer_ids": [2],
                    "ngram_size": 3,
                    "mtp_num_hidden_layers": 1,
                    "layer_types": ["full_attention", "full_attention"],
                },
            }
            (sf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
                "model.language_model.embed_tokens.weight": ("BF16", (256, 128), bf16_fill(256 * 128, 0.02)),
                "lm_head.weight": ("BF16", (256, 128), bf16_fill(256 * 128, 0.02)),
                "model.language_model.hyper_connection_mixer.hc_norm.weight": ("BF16", (512,), bf16_fill(512, 0.0)),
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": ("BF16", (64, 512), bf16_fill(64 * 512, 0.01)),
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": ("BF16", (512, 64), bf16_fill(512 * 64, 0.01)),
                # FP8 PLE shards + scalar BF16 [1] weight_scale on layer 1
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": ("F8_E4M3", (16, 64), fp8_fill(16 * 64, 0x38)),
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": ("F8_E4M3", (16, 64), fp8_fill(16 * 64, 0x40)),
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": ("BF16", (1,), bf16_fill(1, 0.25)),
                "model.language_model.layers.1.ple.conv1d.weight": ("BF16", (512, 1, 4), bf16_fill(512 * 4, 0.01)),
                "model.language_model.layers.1.ple.key_proj.weight": ("BF16", (512, 128), bf16_fill(512 * 128, 0.01)),
                "model.language_model.layers.1.ple.value_proj.weight": ("BF16", (128, 128), bf16_fill(128 * 128, 0.01)),
                "model.language_model.layers.1.ple.norm_conv.weight": ("BF16", (512,), bf16_fill(512, 0.0)),
                "model.language_model.layers.1.ple.norm_key.weight": ("BF16", (512,), bf16_fill(512, 0.0)),
                "model.language_model.layers.1.ple.norm_query.weight": ("BF16", (512,), bf16_fill(512, 0.0)),
                "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": ("I64", (3,), struct.pack("<3q", 3, 5, 7)),
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": ("I64", (2,), struct.pack("<2q", 0, 16)),
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": ("I64", (2,), struct.pack("<2q", 16, 16)),
            }
            for l_id in range(2):
                p = f"model.language_model.layers.{l_id}"
                tensors[f"{p}.attn_hyper_connection.hc_norm.weight"] = ("BF16", (512,), bf16_fill(512, 0.0))
                tensors[f"{p}.attn_hyper_connection.input_mix_weight_down.weight"] = ("BF16", (64, 512), bf16_fill(64 * 512, 0.01))
                tensors[f"{p}.attn_hyper_connection.input_mix_weight_up.weight"] = ("BF16", (512, 64), bf16_fill(512 * 64, 0.01))
                tensors[f"{p}.attn_hyper_connection.block_inject_weight.weight"] = ("BF16", (4, 512), bf16_fill(4 * 512, 0.01))
                tensors[f"{p}.mlp_hyper_connection.hc_norm.weight"] = ("BF16", (512,), bf16_fill(512, 0.0))
                tensors[f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"] = ("BF16", (64, 512), bf16_fill(64 * 512, 0.01))
                tensors[f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"] = ("BF16", (512, 64), bf16_fill(512 * 64, 0.01))
                tensors[f"{p}.mlp_hyper_connection.block_inject_weight.weight"] = ("BF16", (4, 512), bf16_fill(4 * 512, 0.01))
                tensors[f"{p}.self_attn.q_proj.weight"] = ("BF16", (256, 128), bf16_fill(256 * 128, 0.02))
                tensors[f"{p}.self_attn.k_proj.weight"] = ("BF16", (64, 128), bf16_fill(64 * 128, 0.02))
                tensors[f"{p}.self_attn.v_proj.weight"] = ("BF16", (64, 128), bf16_fill(64 * 128, 0.02))
                tensors[f"{p}.self_attn.o_proj.weight"] = ("BF16", (128, 128), bf16_fill(128 * 128, 0.02))
                tensors[f"{p}.self_attn.q_norm.weight"] = ("BF16", (64,), bf16_fill(64, 0.0))
                tensors[f"{p}.self_attn.k_norm.weight"] = ("BF16", (64,), bf16_fill(64, 0.0))
                tensors[f"{p}.mlp.gate.weight"] = ("BF16", (4, 128), bf16_fill(4 * 128, 0.02))
                tensors[f"{p}.mlp.shared_expert.gate_proj.weight"] = ("BF16", (64, 128), bf16_fill(64 * 128, 0.02))
                tensors[f"{p}.mlp.shared_expert.up_proj.weight"] = ("BF16", (64, 128), bf16_fill(64 * 128, 0.02))
                tensors[f"{p}.mlp.shared_expert.down_proj.weight"] = ("BF16", (128, 64), bf16_fill(128 * 64, 0.02))
                tensors[f"{p}.mlp.shared_expert_gate.weight"] = ("BF16", (1, 128), bf16_fill(128, 0.02))
                for e_id in range(4):
                    for pj, sh, sc_sh in (("gate_proj", (64, 128), (1, 1)), ("up_proj", (64, 128), (1, 1)), ("down_proj", (128, 64), (1, 1))):
                        tensors[f"{p}.mlp.experts.{e_id}.{pj}.weight"] = ("F8_E4M3", sh, fp8_fill(sh[0] * sh[1], 0x38))
                        tensors[f"{p}.mlp.experts.{e_id}.{pj}.weight_scale_inv"] = ("BF16", sc_sh, bf16_fill(1, 0.05))

            # Real-HF MTP without input_layernorm / post_attention_layernorm and with FP8_E4M3_BLOCK experts
            tensors["mtp.pre_fc_norm_embedding.weight"] = ("BF16", (128,), bf16_fill(128, 0.0))
            tensors["mtp.pre_fc_norm_hidden.weight"] = ("BF16", (512,), bf16_fill(512, 0.0))
            tensors["mtp.fc_embedding.weight"] = ("BF16", (128, 128), bf16_fill(128 * 128, 0.02))
            tensors["mtp.fc_hidden.weight"] = ("BF16", (128, 128), bf16_fill(128 * 128, 0.02))
            tensors["mtp.hyper_connection_mixer.hc_norm.weight"] = ("BF16", (512,), bf16_fill(512, 0.0))
            tensors["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = ("BF16", (64, 512), bf16_fill(64 * 512, 0.01))
            tensors["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = ("BF16", (512, 64), bf16_fill(512 * 64, 0.01))
            mp = "mtp.layers.0"
            tensors[f"{mp}.attn_hyper_connection.hc_norm.weight"] = ("BF16", (512,), bf16_fill(512, 0.0))
            tensors[f"{mp}.attn_hyper_connection.input_mix_weight_down.weight"] = ("BF16", (64, 512), bf16_fill(64 * 512, 0.01))
            tensors[f"{mp}.attn_hyper_connection.input_mix_weight_up.weight"] = ("BF16", (512, 64), bf16_fill(512 * 64, 0.01))
            tensors[f"{mp}.attn_hyper_connection.block_inject_weight.weight"] = ("BF16", (4, 512), bf16_fill(4 * 512, 0.01))
            tensors[f"{mp}.mlp_hyper_connection.hc_norm.weight"] = ("BF16", (512,), bf16_fill(512, 0.0))
            tensors[f"{mp}.mlp_hyper_connection.input_mix_weight_down.weight"] = ("BF16", (64, 512), bf16_fill(64 * 512, 0.01))
            tensors[f"{mp}.mlp_hyper_connection.input_mix_weight_up.weight"] = ("BF16", (512, 64), bf16_fill(512 * 64, 0.01))
            tensors[f"{mp}.mlp_hyper_connection.block_inject_weight.weight"] = ("BF16", (4, 512), bf16_fill(4 * 512, 0.01))
            tensors[f"{mp}.self_attn.q_proj.weight"] = ("BF16", (256, 128), bf16_fill(256 * 128, 0.02))
            tensors[f"{mp}.self_attn.k_proj.weight"] = ("BF16", (64, 128), bf16_fill(64 * 128, 0.02))
            tensors[f"{mp}.self_attn.v_proj.weight"] = ("BF16", (64, 128), bf16_fill(64 * 128, 0.02))
            tensors[f"{mp}.self_attn.o_proj.weight"] = ("BF16", (128, 128), bf16_fill(128 * 128, 0.02))
            tensors[f"{mp}.self_attn.q_norm.weight"] = ("BF16", (64,), bf16_fill(64, 0.0))
            tensors[f"{mp}.self_attn.k_norm.weight"] = ("BF16", (64,), bf16_fill(64, 0.0))
            tensors[f"{mp}.mlp.gate.weight"] = ("BF16", (4, 128), bf16_fill(4 * 128, 0.02))
            tensors[f"{mp}.mlp.shared_expert.gate_proj.weight"] = ("BF16", (64, 128), bf16_fill(64 * 128, 0.02))
            tensors[f"{mp}.mlp.shared_expert.up_proj.weight"] = ("BF16", (64, 128), bf16_fill(64 * 128, 0.02))
            tensors[f"{mp}.mlp.shared_expert.down_proj.weight"] = ("BF16", (128, 64), bf16_fill(128 * 64, 0.02))
            tensors[f"{mp}.mlp.shared_expert_gate.weight"] = ("BF16", (1, 128), bf16_fill(128, 0.02))
            for e_id in range(4):
                for pj, sh in (("gate_proj", (64, 128)), ("up_proj", (64, 128)), ("down_proj", (128, 64))):
                    tensors[f"{mp}.mlp.experts.{e_id}.{pj}.weight"] = ("F8_E4M3", sh, fp8_fill(sh[0] * sh[1], 0x38))
                    tensors[f"{mp}.mlp.experts.{e_id}.{pj}.weight_scale_inv"] = ("BF16", (1, 1), bf16_fill(1, 0.05))

            _write_safetensors(sf_dir / "model.safetensors", tensors)
            out_dir = pathlib.Path(tmp) / "amf_out"
            rep = pack_qwen4_checkpoint(
                sf_dir,
                out_dir / "model.amf",
                model_id="qwen38-fp8-test",
                quant_profile="gsq-rco",
                coding_priority=True,
                fine_rungs=True,
                target_tier="24gb-m4",
                ple_output=out_dir / "ple.amf",
                ple_shards=2,
                mtp_output=out_dir / "mtp.amf",
                config_output=out_dir / "config.json",
                embed_metadata=True,
            )
            self.assertEqual(len(rep.ple_shard_paths), 2)
            for pp in rep.ple_shard_paths:
                _verify_amf_cli(self, pp)
                with AmfReader(pp, verify_header_crc=True, verify_dir_crc=True) as pr:
                    self.assertEqual(pr.entries[0].dtype, DType.FP8_E4M3_TENSOR)
                    self.assertEqual(pr.entries[0].params_bytes, 4)
            assert rep.mtp_amf_path is not None
            _verify_amf_cli(self, rep.mtp_amf_path)
            with AmfReader(rep.mtp_amf_path, verify_header_crc=True, verify_dir_crc=True) as mr:
                exp_dtypes = {m.dtype for m in mr.entries if ".experts." in m.name}
                self.assertTrue(exp_dtypes.issubset({DType.Q3_AFFINE, DType.Q4_AFFINE}), f"got {exp_dtypes}")
            _verify_amf_cli(self, out_dir / "model.amf")
            with AmfReader(out_dir / "model.amf", verify_header_crc=True, verify_dir_crc=True) as br:
                self.assertIn("__meta.config_json", br.by_name)
                self.assertNotEqual(br.header.flags & FLAG_EMBEDDED_METADATA, 0)
            hot_n, cold_n = retag_amf_cold_experts(out_dir / "model.amf", {(0, 2), (0, 3)})
            self.assertEqual((hot_n, cold_n), (18, 6))
            _verify_amf_cli(self, out_dir / "model.amf")
            with AmfReader(out_dir / "model.amf", verify_header_crc=True, verify_dir_crc=True) as br2:
                self.assertNotEqual(br2.header.flags & FLAG_EMBEDDED_METADATA, 0)
                self.assertIn("__meta.config_json", br2.by_name)
            self.assertEqual(
                _role_of_tensor("layers.0.mlp.shared_expert_gate.weight", TensorKind.SHARED_EXPERT),
                "router",
            )
            self.assertEqual(
                _role_of_tensor("layers.0.mlp.shared_expert_gate", TensorKind.SHARED_EXPERT),
                "router",
            )
            self.assertEqual(
                _role_of_tensor("layers.0.mlp.shared_expert.gate_proj", TensorKind.SHARED_EXPERT),
                "shared_expert",
            )


class TestM911Qwen4MoeW32(unittest.TestCase):
    """M9.11 (`W32`) `Qwen4-35B-A3B` (`qwen4_moe`) recognition + G18-safe 4-bit floor policy tests."""

    def _write_qwen4_moe_fixture(
        self,
        sf_dir: pathlib.Path,
        *,
        h: int = 128,
        qh: int = 2,
        hd: int = 64,
        n_exp: int = 8,
        moe_i: int = 64,
        vocab: int = 64,
    ) -> None:
        """Minimal real-HF-schema `qwen4_moe` checkpoint: 1 QSA layer + stacked 3D routed experts."""
        tensors = {
            "model.language_model.embed_tokens.weight": ("BF16", (vocab, h), _bf16_list([0.05] * (vocab * h))),
            "lm_head.weight": ("BF16", (vocab, h), _bf16_list([0.05] * (vocab * h))),
            "model.language_model.norm.weight": ("BF16", (h,), _bf16_list([1.0] * h)),
            "model.language_model.layers.0.input_layernorm.weight": ("BF16", (h,), _bf16_list([1.0] * h)),
            "model.language_model.layers.0.post_attention_layernorm.weight": ("BF16", (h,), _bf16_list([1.0] * h)),
            "model.language_model.layers.0.self_attn.q_proj.weight": (
                "BF16",
                (2 * qh * hd, h),
                _bf16_list([0.11] * (2 * qh * hd * h)),
            ),
            "model.language_model.layers.0.self_attn.k_proj.weight": (
                "BF16",
                (hd, h),
                _bf16_list([0.12] * (hd * h)),
            ),
            "model.language_model.layers.0.self_attn.v_proj.weight": (
                "BF16",
                (hd, h),
                _bf16_list([0.13] * (hd * h)),
            ),
            "model.language_model.layers.0.self_attn.o_proj.weight": (
                "BF16",
                (h, qh * hd),
                _bf16_list([0.14] * (h * qh * hd)),
            ),
            "model.language_model.layers.0.self_attn.indexer.index_qk_proj.weight": (
                "BF16",
                (128, h),
                _bf16_list([0.1] * (128 * h)),
            ),
            "model.language_model.layers.0.mlp.experts.gate_up_proj": (
                "BF16",
                (n_exp, 2 * moe_i, h),
                _bf16_list([0.2] * (n_exp * 2 * moe_i * h)),
            ),
            "model.language_model.layers.0.mlp.experts.down_proj": (
                "BF16",
                (n_exp, h, moe_i),
                _bf16_list([0.25] * (n_exp * h * moe_i)),
            ),
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": (
                "BF16",
                (moe_i, h),
                _bf16_list([0.3] * (moe_i * h)),
            ),
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": (
                "BF16",
                (moe_i, h),
                _bf16_list([0.3] * (moe_i * h)),
            ),
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": (
                "BF16",
                (h, moe_i),
                _bf16_list([0.3] * (h * moe_i)),
            ),
            "model.language_model.layers.0.mlp.shared_expert_gate.weight": (
                "BF16",
                (1, h),
                _bf16_list([0.3] * h),
            ),
        }
        cfg = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "hidden_size": h,
                "vocab_size": vocab,
                "num_attention_heads": qh,
                "num_key_value_heads": 1,
                "head_dim": hd,
                "output_gate_type": "sigmoid",
                "num_experts": n_exp,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": moe_i,
                "shared_expert_intermediate_size": moe_i,
                "hc_count": 4,
                "hc_lowrank": 16,
                "tie_word_embeddings": False,
            },
        }
        _write_safetensors(sf_dir / "model.safetensors", tensors)
        (sf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def test_qwen4_moe_metadata_recognition_nested_text_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            cfg = {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "num_hidden_layers": 40,
                    "layer_types": (
                        ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10
                    ),
                    "hidden_size": 2048,
                    "vocab_size": 248320,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "partial_rotary_factor": 0.25,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "indexer_n_heads": 4,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "hc_count": 4,
                    "hc_lowrank": 256,
                    "ple_layer_ids": [2],
                    "split_ngram_parts": 4,
                    "mtp_num_hidden_layers": 1,
                },
            }
            wm = {
                "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                "lm_head.weight": "model-00001.safetensors",
                "model.language_model.layers.0.linear_attn.A_log": "model-00001.safetensors",
                "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00001.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00002.safetensors",
                "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight": "model-00001.safetensors",
                "mtp.fc_embedding.weight": "model-00001.safetensors",
            }
            (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (d / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 111_000_000_000}, "weight_map": wm}),
                encoding="utf-8",
            )

            rep = validate_qwen4_metadata_dir(d)
            self.assertEqual(rep.model_type, "qwen4_moe")
            self.assertEqual(rep.num_hidden_layers, 40)
            self.assertEqual(rep.gdn_layers, 30)
            self.assertEqual(rep.qsa_layers, 10)
            self.assertEqual(rep.num_experts, 256)
            self.assertEqual(rep.operator_axes.attention_kind, "hybrid_gdn_qsa")
            self.assertEqual(rep.operator_axes.residual_kind, "gated_4branch")
            self.assertEqual(rep.ple_shards_detected, 1)
            self.assertEqual(rep.stacked_expert_tensor_count, 1)
            self.assertEqual(len(rep.long_backbone_names), 0)

    def test_qwen4_moe_volume_adaptive_cold_expert_sizing(self) -> None:
        # `Qwen4-35B-A3B` (`256E`, hidden 2048, moe_i 512, 40L) must resolve the confirmed
        # `24gb-m4` default `160/256` hot (cold 96) instead of the legacy 512E `80`-hot quota.
        cfg_35b = {
            "num_experts": 256,
            "hidden_size": 2048,
            "moe_intermediate_size": 512,
            "num_hidden_layers": 40,
        }
        cold_35b = _resolve_default_cold_experts_per_layer(cfg_35b, 256)
        self.assertEqual(cold_35b, 96)
        self.assertEqual(256 - cold_35b, 160)

        # `Qwen3.8-Flash-Next` (`512E`) keeps the calibrated legacy `80/512` hot sizing.
        cfg_38 = {
            "num_experts": 512,
            "hidden_size": 2560,
            "moe_intermediate_size": 640,
            "num_hidden_layers": 48,
        }
        cold_38 = _resolve_default_cold_experts_per_layer(cfg_38, 512)
        self.assertEqual(cold_38, 432)
        self.assertEqual(512 - cold_38, 80)

        # Degenerate configs fall back to the 256E default band, never below `96` hot.
        self.assertEqual(_resolve_default_cold_experts_per_layer({}, 256), 96)
        self.assertEqual(_resolve_default_cold_experts_per_layer({}, 0), 0)

    def test_qwen4_moe_gsq_rco_g18_safe_4bit_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "sf"
            self._write_qwen4_moe_fixture(sf_dir, h=256, hd=128, moe_i=128, n_exp=32, vocab=256)
            out_dir = pathlib.Path(tmp) / "out"
            manifest = out_dir / "manifest.json"
            rep = pack_qwen4_checkpoint(
                sf_dir,
                out_dir / "model.amf",
                model_id="qwen4-moe-m911",
                quant_profile="gsq-rco",
                target_bits=5.6,
                manifest_path=manifest,
                config_output=out_dir / "config.json",
                embed_metadata=True,
                min_bits=4,
                uniform_moe_bits=4,
                promote_fusable_to_bf16=True,
            )
            self.assertTrue((out_dir / "model.amf").is_file())

            # 1. Homogeneous routed experts: single `q4_affine@g64` scheme everywhere.
            low_bits = {DType.Q2_AFFINE, DType.Q3_AFFINE}
            with AmfReader(out_dir / "model.amf", verify_header_crc=True, verify_dir_crc=True) as r:
                expert_dtypes = {
                    m.dtype
                    for m in r.entries
                    if ".mlp.experts." in m.name and m.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT)
                }
                self.assertEqual(expert_dtypes, {DType.Q4_AFFINE}, f"got {expert_dtypes}")
                for m in r.entries:
                    self.assertNotIn(m.dtype, low_bits, f"{m.name} quantized below the 4-bit floor")

                # 2. G18-fusable QSA Q/K/V (+ sigmoid `q_gate_proj`) and shared_expert groups
                #    promoted to bf16 so `dequant.usesQuantFormats == false` keeps fusion legal.
                for probe in (
                    "layers.0.self_attn.q_proj.weight",
                    "layers.0.self_attn.q_gate_proj.weight",
                    "layers.0.self_attn.k_proj.weight",
                    "layers.0.self_attn.v_proj.weight",
                    "layers.0.mlp.shared_expert.gate_proj.weight",
                    "layers.0.mlp.shared_expert.up_proj.weight",
                    "layers.0.mlp.shared_expert.down_proj.weight",
                ):
                    self.assertIn(probe, r.by_name, f"missing {probe}")
                    self.assertEqual(
                        r.by_name[probe].dtype,
                        DType.BF16,
                        f"{probe} must stay bf16 for G18 dequant fusion",
                    )

            # 3. Manifest pins `max_moe_scheme_buckets == 1` (direct `M = 1` dispatch, no indirect).
            man = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(man["max_moe_scheme_buckets"], 1, man.get("dtype_counts"))
            expert_units = [u for u in man["units"] if u["role"] == "moe_expert"]
            self.assertTrue(expert_units)
            self.assertTrue(all(u["dtype"] == "q4_affine" for u in expert_units))
            # The sigmoid gate half rides the same bf16 class as the fused QKV inputs.
            gate_units = [u for u in man["units"] if any("q_gate_proj" in t for t in u["tensors"])]
            self.assertTrue(gate_units)
            self.assertTrue(all(u["dtype"] == "bf16" for u in gate_units))

            # 4. Packer forwards the explicit `rmsnorm_unit_offset` (mirroring the Zig default).
            out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(out_cfg["rmsnorm_unit_offset"])
            tc_out = out_cfg.get("text_config")
            if isinstance(tc_out, dict):
                self.assertTrue(tc_out["rmsnorm_unit_offset"])

            self.assertTrue(rep.metas)

    def test_qwen4_moe_gsq_floor_flag_validation(self) -> None:
        from aminfer_tools.gsq_rco import gsq_convert

        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "sf"
            self._write_qwen4_moe_fixture(sf_dir, h=256, hd=128, moe_i=128, n_exp=32, vocab=256)
            # `uniform_moe_bits` must be >= `min_bits`.
            with self.assertRaises(ValueError):
                gsq_convert(
                    sf_dir,
                    pathlib.Path(tmp) / "bad.amf",
                    target_bits=5.6,
                    min_bits=4,
                    uniform_moe_bits=3,
                )
            # Invalid bit ranks are rejected.
            with self.assertRaises(ValueError):
                gsq_convert(sf_dir, pathlib.Path(tmp) / "bad2.amf", target_bits=5.6, min_bits=7)
            # Baseline (no floor) at a low target must quantize some unit below 4 bits,
            # so the floor test below is not vacuous.
            rep_lo = gsq_convert(
                sf_dir,
                pathlib.Path(tmp) / "lo.amf",
                target_bits=2.8,
                model_id="qwen4-moe-lo",
                manifest_path=pathlib.Path(tmp) / "lo_manifest.json",
            )
            del rep_lo
            man_lo = json.loads((pathlib.Path(tmp) / "lo_manifest.json").read_text(encoding="utf-8"))
            q23 = {"q2_affine", "q3_affine"}
            dtypes_lo = {u["dtype"] for u in man_lo["units"]}
            self.assertTrue(dtypes_lo & q23, f"baseline low-bit conversion unexpectedly quantized nothing below 4 bits: {dtypes_lo}")

            # The same low target with `min_bits=4` is unsatisfiable and must fail loudly
            # rather than silently dropping the floor.
            with self.assertRaises(ValueError):
                gsq_convert(
                    sf_dir,
                    pathlib.Path(tmp) / "floor_bad.amf",
                    target_bits=2.8,
                    min_bits=4,
                    uniform_moe_bits=4,
                )

            # With a reachable target the floor holds: nothing below q4 anywhere.
            gsq_convert(
                sf_dir,
                pathlib.Path(tmp) / "floor.amf",
                target_bits=4.7,
                model_id="qwen4-moe-floor",
                manifest_path=pathlib.Path(tmp) / "floor_manifest.json",
                min_bits=4,
                uniform_moe_bits=4,
            )
            man_f = json.loads((pathlib.Path(tmp) / "floor_manifest.json").read_text(encoding="utf-8"))
            dtypes_f = {u["dtype"] for u in man_f["units"]}
            self.assertFalse(dtypes_f & q23, f"4-bit floor violated: {dtypes_f}")
            self.assertEqual(man_f["max_moe_scheme_buckets"], 1)

    def test_qwen4_moe_tier_default_target_raised_under_floor(self) -> None:
        # `24gb-m4` tier default (3.25 bpw) is unreachable under the 4-bit floor; the packer
        # must raise tier-defaulted targets to `floor_bits + 0.75` instead of erroring.
        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "sf"
            self._write_qwen4_moe_fixture(sf_dir, h=256, hd=128, moe_i=128, n_exp=32, vocab=256)
            out_dir = pathlib.Path(tmp) / "out"
            manifest = out_dir / "manifest.json"
            rep = pack_qwen4_checkpoint(
                sf_dir,
                out_dir / "model.amf",
                model_id="qwen4-moe-tier",
                quant_profile="gsq-rco",
                target_tier="24gb-m4",
                manifest_path=manifest,
                min_bits=4,
                uniform_moe_bits=4,
                promote_fusable_to_bf16=False,
            )
            self.assertTrue(rep.metas)
            man = json.loads(manifest.read_text(encoding="utf-8"))
            # Without the floor-aware bump the 3.25 bpw tier default would error out; the
            # bumped 4.75 bpw budget lands the fixture at the homogeneous `q4_affine` hull.
            self.assertGreaterEqual(man["effective_bits"], 4.5)
            self.assertLessEqual(man["effective_bits"], 5.0)
            self.assertEqual(man["max_moe_scheme_buckets"], 1)
            moe_dtypes = {u["dtype"] for u in man["units"] if u["role"] == "moe_expert"}
            self.assertEqual(moe_dtypes, {"q4_affine"})

    def test_qwen4_moe_gsq_rco_max4bit_ceiling(self) -> None:
        """ADR-0029 `--max-bits 4` ceiling: no bf16 promotion, everything quantizable lands at q4."""
        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "sf"
            self._write_qwen4_moe_fixture(sf_dir, h=256, hd=128, moe_i=128, n_exp=32, vocab=256)
            out_dir = pathlib.Path(tmp) / "out"
            manifest = out_dir / "manifest.json"
            rep = pack_qwen4_checkpoint(
                sf_dir,
                out_dir / "model.amf",
                model_id="qwen4-moe-max4",
                quant_profile="gsq-rco",
                target_bits=5.6,
                manifest_path=manifest,
                embed_metadata=True,
                min_bits=4,
                uniform_moe_bits=4,
                quant_ceiling_bits=4,
            )
            self.assertTrue(rep.metas)
            man = json.loads(manifest.read_text(encoding="utf-8"))

            # 1. Every quant unit in the manifest is exactly `q4_affine` — no q5/q6/q8/bf16/f16
            #    unit survives the ceiling, even though the generous 5.6 bpw budget would
            #    otherwise buy float passthrough for sensitive groups.
            float_or_high = {"q5_affine", "q6_affine", "q8_affine", "bf16", "f16", "f32"}
            unit_dtypes = {u["dtype"] for u in man["units"]}
            self.assertFalse(
                unit_dtypes & float_or_high,
                f"ceiling violated by unit dtypes: {unit_dtypes & float_or_high}",
            )
            self.assertEqual(unit_dtypes, {"q4_affine"}, f"unexpected non-q4 units: {unit_dtypes}")

            # 2. The groups bf16-pinned under the M9.11 hybrid policy are now quantized.
            #    (Quantized tensors drop the `.weight` suffix in `.amf` naming; bf16-pinned
            #    float tensors keep it — hence the differing probe names vs the floor test.)
            with AmfReader(out_dir / "model.amf", verify_header_crc=True, verify_dir_crc=True) as r:
                for probe in (
                    "layers.0.self_attn.q_proj",
                    "layers.0.self_attn.q_gate_proj",
                    "layers.0.self_attn.k_proj",
                    "layers.0.self_attn.v_proj",
                    "layers.0.mlp.shared_expert.gate_proj",
                    "layers.0.mlp.shared_expert.up_proj",
                    "layers.0.mlp.shared_expert.down_proj",
                ):
                    self.assertIn(probe, r.by_name, f"missing {probe}")
                    self.assertEqual(
                        r.by_name[probe].dtype,
                        DType.Q4_AFFINE,
                        f"{probe} must quantize to q4_affine under the ceiling",
                    )

                # 3. Structurally pinned tensors (1D norms) stay bf16 — the ceiling must not
                #    touch tensors that never enter the quant allocator.
                norm_probe = "layers.0.input_layernorm.weight"
                if norm_probe in r.by_name:
                    self.assertEqual(
                        r.by_name[norm_probe].dtype,
                        DType.BF16,
                        "1D norm tensors must stay float (structurally pinned)",
                    )

            # 4. MoE homogeneity is preserved under the ceiling.
            self.assertEqual(man["max_moe_scheme_buckets"], 1, man.get("dtype_counts"))

    def test_qwen4_moe_mtp_quantized_under_ceiling(self) -> None:
        """ADR-0029: stacked-expert MTP draft heads must follow the explicit MoE-quantization
        flags into `gsq_convert` instead of silently falling back to bf16 passthrough."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "q4_mtp_max4"
            bundle = generate_real_hf_qwen4_synth_bundle(
                out_dir,
                num_layers=4,
                hidden_size=128,
                vocab_size=512,
                num_experts=4,
                moe_intermediate_size=64,
                hc_count=4,
                hc_lowrank=16,
                ple_shards=2,
                ple_rows_per_shard=64,
                ple_embed_dim=64,
                include_mtp=True,
                quant_profile="gsq-rco",
                # Small fixtures have high pinned-float overhead share (fc/norm/hc tables
                # dominate tiny expert counts), so the minimum achievable bpw exceeds the
                # 4.75-ish budgets the real 35B MTP satisfies. 6.5 is satisfiable here while
                # the ceiling still forces every legal unit to q4.
                target_bits=6.5,
                min_bits=4,
                uniform_moe_bits=4,
                quant_ceiling_bits=4,
                seed=79,
            )
            self.assertIsNotNone(bundle.mtp_path)
            with AmfReader(bundle.mtp_path, verify_header_crc=True, verify_dir_crc=True) as r:
                expert_entries = [
                    m for m in r.entries
                    if m.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT)
                ]
                self.assertTrue(expert_entries, "no expert tensors found in packed mtp.amf")
                expert_dtypes = {m.dtype for m in expert_entries}
                self.assertEqual(
                    expert_dtypes,
                    {DType.Q4_AFFINE},
                    f"MTP experts must quantize to q4_affine under the ceiling, got {expert_dtypes}",
                )
                # 2D MTP projection weights (fc/fc_hidden) must not stay bf16 either —
                # the only float survivors are structurally pinned norms/conv/scalars,
                # the sparse-attention indexer `qk_proj`, and the `[1, H]` scalar
                # `shared_expert_gate.weight` (-1 quantized tensor vs pre-M9.17; pinned
                # in BF16 with `.weight` preserved so `src/spec/draft.zig` binds it).
                _pinned_suffixes = (
                    ".a_proj.weight",
                    ".b_proj.weight",
                    ".in_proj_a.weight",
                    ".in_proj_b.weight",
                    ".qk_proj.weight",
                    ".shared_expert_gate.weight",
                )
                big_float = [
                    m.name for m in r.entries
                    if m.dtype in (DType.BF16, DType.F16) and len(m.shape) == 2 and m.shape[1] % 64 == 0
                    and not m.name.endswith(_pinned_suffixes)
                ]
                self.assertEqual(big_float, [], f"2D weights left in bf16 despite the ceiling: {big_float}")
                self.assertIn("layers.0.mlp.shared_expert_gate.weight", r.by_name)
                self.assertNotIn("layers.0.mlp.shared_expert_gate", r.by_name)
                sg_meta = r.by_name["layers.0.mlp.shared_expert_gate.weight"]
                self.assertEqual(sg_meta.dtype, DType.BF16)
                self.assertEqual(sg_meta.kind, TensorKind.SHARED_EXPERT)
                self.assertEqual(r.by_name["fc_embedding"].dtype, DType.Q4_AFFINE)
                self.assertEqual(r.by_name["fc_hidden"].dtype, DType.Q4_AFFINE)
            _verify_amf_cli(self, bundle.mtp_path)
            assert bundle.mtp_config_path is not None
            mtp_cfg = json.loads(bundle.mtp_config_path.read_text(encoding="utf-8"))
            self.assertEqual(mtp_cfg["rope_theta"], 10_000_000.0)
            self.assertEqual(mtp_cfg["partial_rotary_factor"], 0.25)
            self.assertAlmostEqual(mtp_cfg["rms_norm_eps"], 1e-6)
            self.assertTrue(mtp_cfg["norm_topk_prob"])
            self.assertEqual(mtp_cfg["indexer_compress_ratio"], 4)
            self.assertEqual(mtp_cfg["indexer_budget"], 64)

    def test_qwen4_mtp_config_emits_rope_theta_and_hf_fields(self) -> None:
        """M9.17: `mtp_config.json` must emit HF `rope_theta` (1e7), `partial_rotary_factor`,
        `rms_norm_eps`, `norm_topk_prob`, `indexer_compress_ratio`, and `indexer_budget`."""
        hf_cfg = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "vocab_size": 248320,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rms_norm_eps": 1e-6,
                "hc_count": 4,
                "hc_lowrank": 256,
                "output_gate_type": "sigmoid",
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_compress_ratio": 4,
                "indexer_budget": 2048,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "mtp_num_hidden_layers": 1,
                "mtp": {
                    "hybrid": True,
                    "layer_types": ["full_attention"],
                    "num_hidden_layers": 1,
                    "rope_theta": 10000000,
                },
                "rope_parameters": {
                    "mrope_interleaved": True,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default",
                },
            },
        }
        out = build_qwen4_mtp_config_dict(hf_cfg)
        self.assertEqual(out["draft_format"], "qwen4_exp_mtp")
        self.assertEqual(out["num_hidden_layers"], 1)
        self.assertEqual(out["rope_theta"], 10_000_000.0)
        self.assertEqual(out["partial_rotary_factor"], 0.25)
        self.assertAlmostEqual(out["rms_norm_eps"], 1e-6)
        self.assertTrue(out["norm_topk_prob"])
        self.assertEqual(out["indexer_compress_ratio"], 4)
        self.assertEqual(out["indexer_budget"], 2048)

        # Precedence chain: mtp.rope_theta -> text_config.rope_parameters.rope_theta ->
        # text_config.rope_theta -> rope_parameters.rope_theta -> rope_theta -> 10000000.0.
        self.assertEqual(
            build_qwen4_mtp_config_dict(
                {
                    "rope_theta": 1_000_000,
                    "rope_parameters": {"rope_theta": 2_000_000},
                    "text_config": {
                        "rope_theta": 3_000_000,
                        "rope_parameters": {"rope_theta": 4_000_000},
                        "mtp": {"rope_theta": 5_000_000},
                    },
                }
            )["rope_theta"],
            5_000_000.0,
        )
        self.assertEqual(
            build_qwen4_mtp_config_dict(
                {
                    "rope_theta": 1_000_000,
                    "rope_parameters": {"rope_theta": 2_000_000},
                    "text_config": {
                        "rope_theta": 3_000_000,
                        "rope_parameters": {"rope_theta": 4_000_000},
                    },
                }
            )["rope_theta"],
            4_000_000.0,
        )
        self.assertEqual(
            build_qwen4_mtp_config_dict(
                {
                    "rope_theta": 1_000_000,
                    "rope_parameters": {"rope_theta": 2_000_000},
                    "text_config": {"rope_theta": 3_000_000},
                }
            )["rope_theta"],
            3_000_000.0,
        )
        self.assertEqual(
            build_qwen4_mtp_config_dict(
                {"rope_theta": 1_000_000, "rope_parameters": {"rope_theta": 2_000_000}}
            )["rope_theta"],
            2_000_000.0,
        )
        self.assertEqual(build_qwen4_mtp_config_dict({"rope_theta": 1_000_000})["rope_theta"], 1_000_000.0)
        self.assertEqual(build_qwen4_mtp_config_dict({})["rope_theta"], 10_000_000.0)

        # Explicit False on `norm_topk_prob` must not be overridden by default True.
        explicit_false = build_qwen4_mtp_config_dict(
            {"text_config": {"norm_topk_prob": False, "partial_rotary_factor": 0.5, "rms_norm_eps": 1e-5}}
        )
        self.assertFalse(explicit_false["norm_topk_prob"])
        self.assertEqual(explicit_false["partial_rotary_factor"], 0.5)
        self.assertAlmostEqual(explicit_false["rms_norm_eps"], 1e-5)

    def test_qwen4_moe_mtp_gsq_rco_pins_shared_expert_gate_bf16_and_emits_config(self) -> None:
        """M9.17: both `gsq-rco` and `--max-bits 4` MTP export must keep `shared_expert_gate.weight`
        unquantized in BF16 with `.weight` preserved, quantize MoE experts, and emit HF MTP config."""
        h, qh, hd, n_exp, moe_i, vocab = 128, 2, 64, 4, 64, 128

        def _bf16(cnt: int, val: float) -> bytes:
            return _bf16_list([val] * cnt)

        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "sf"
            sf_dir.mkdir(parents=True)
            cfg = {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "num_hidden_layers": 1,
                    "layer_types": ["full_attention"],
                    "hidden_size": h,
                    "vocab_size": vocab,
                    "num_attention_heads": qh,
                    "num_key_value_heads": 1,
                    "head_dim": hd,
                    "output_gate_type": "sigmoid",
                    "partial_rotary_factor": 0.25,
                    "rms_norm_eps": 1e-6,
                    "norm_topk_prob": True,
                    "hc_count": 4,
                    "hc_lowrank": 16,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 32,
                    "indexer_compress_ratio": 4,
                    "indexer_budget": 2048,
                    "num_experts": n_exp,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": moe_i,
                    "shared_expert_intermediate_size": moe_i,
                    "mtp_num_hidden_layers": 1,
                    "mtp": {
                        "hybrid": True,
                        "layer_types": ["full_attention"],
                        "num_hidden_layers": 1,
                        "rope_theta": 10000000,
                    },
                    "rope_parameters": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000,
                        "rope_type": "default",
                    },
                    "tie_word_embeddings": False,
                },
            }
            tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
                "model.language_model.embed_tokens.weight": ("BF16", (vocab, h), _bf16(vocab * h, 0.05)),
                "lm_head.weight": ("BF16", (vocab, h), _bf16(vocab * h, 0.05)),
                "model.language_model.hyper_connection_mixer.hc_norm.weight": ("BF16", (4 * h,), _bf16(4 * h, 0.0)),
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": ("BF16", (16, 4 * h), _bf16(16 * 4 * h, 0.01)),
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": ("BF16", (4 * h, 16), _bf16(4 * h * 16, 0.01)),
                "model.language_model.layers.0.input_layernorm.weight": ("BF16", (h,), _bf16(h, 0.0)),
                "model.language_model.layers.0.post_attention_layernorm.weight": ("BF16", (h,), _bf16(h, 0.0)),
                "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": ("BF16", (4 * h,), _bf16(4 * h, 0.0)),
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": ("BF16", (16, 4 * h), _bf16(16 * 4 * h, 0.01)),
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight": ("BF16", (4 * h, 16), _bf16(4 * h * 16, 0.01)),
                "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": ("BF16", (4, 4 * h), _bf16(4 * 4 * h, 0.01)),
                "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight": ("BF16", (4 * h,), _bf16(4 * h, 0.0)),
                "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": ("BF16", (16, 4 * h), _bf16(16 * 4 * h, 0.01)),
                "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": ("BF16", (4 * h, 16), _bf16(4 * h * 16, 0.01)),
                "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight": ("BF16", (4, 4 * h), _bf16(4 * 4 * h, 0.01)),
                "model.language_model.layers.0.self_attn.q_proj.weight": ("BF16", (2 * qh * hd, h), _bf16(2 * qh * hd * h, 0.11)),
                "model.language_model.layers.0.self_attn.k_proj.weight": ("BF16", (hd, h), _bf16(hd * h, 0.12)),
                "model.language_model.layers.0.self_attn.v_proj.weight": ("BF16", (hd, h), _bf16(hd * h, 0.13)),
                "model.language_model.layers.0.self_attn.o_proj.weight": ("BF16", (h, qh * hd), _bf16(h * qh * hd, 0.14)),
                "model.language_model.layers.0.self_attn.q_norm.weight": ("BF16", (hd,), _bf16(hd, 0.0)),
                "model.language_model.layers.0.self_attn.k_norm.weight": ("BF16", (hd,), _bf16(hd, 0.0)),
                "model.language_model.layers.0.self_attn.indexer.index_qk_proj.weight": ("BF16", (96, h), _bf16(96 * h, 0.1)),
                "model.language_model.layers.0.self_attn.indexer.q_layernorm.weight": ("BF16", (32,), _bf16(32, 0.0)),
                "model.language_model.layers.0.self_attn.indexer.k_layernorm.weight": ("BF16", (32,), _bf16(32, 0.0)),
                "model.language_model.layers.0.mlp.gate.weight": ("BF16", (n_exp, h), _bf16(n_exp * h, 0.02)),
                "model.language_model.layers.0.mlp.experts.gate_up_proj": ("BF16", (n_exp, 2 * moe_i, h), _bf16(n_exp * 2 * moe_i * h, 0.2)),
                "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", (n_exp, h, moe_i), _bf16(n_exp * h * moe_i, 0.25)),
                "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": ("BF16", (moe_i, h), _bf16(moe_i * h, 0.3)),
                "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": ("BF16", (moe_i, h), _bf16(moe_i * h, 0.3)),
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", (h, moe_i), _bf16(h * moe_i, 0.3)),
                "model.language_model.layers.0.mlp.shared_expert_gate.weight": ("BF16", (1, h), _bf16(h, 0.35)),
                # Embedded 1L MTP tensors with distinct shared_expert_gate scalar values.
                "mtp.pre_fc_norm_embedding.weight": ("BF16", (h,), _bf16(h, 0.0)),
                "mtp.pre_fc_norm_hidden.weight": ("BF16", (4 * h,), _bf16(4 * h, 0.0)),
                "mtp.fc_embedding.weight": ("BF16", (h, h), _bf16(h * h, 0.02)),
                "mtp.fc_hidden.weight": ("BF16", (h, h), _bf16(h * h, 0.03)),
                "mtp.hyper_connection_mixer.hc_norm.weight": ("BF16", (4 * h,), _bf16(4 * h, 0.0)),
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight": ("BF16", (16, 4 * h), _bf16(16 * 4 * h, 0.01)),
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight": ("BF16", (4 * h, 16), _bf16(4 * h * 16, 0.01)),
                "mtp.layers.0.attn_hyper_connection.hc_norm.weight": ("BF16", (4 * h,), _bf16(4 * h, 0.0)),
                "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": ("BF16", (16, 4 * h), _bf16(16 * 4 * h, 0.01)),
                "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": ("BF16", (4 * h, 16), _bf16(4 * h * 16, 0.01)),
                "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": ("BF16", (4, 4 * h), _bf16(4 * 4 * h, 0.01)),
                "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": ("BF16", (4 * h,), _bf16(4 * h, 0.0)),
                "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": ("BF16", (16, 4 * h), _bf16(16 * 4 * h, 0.01)),
                "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": ("BF16", (4 * h, 16), _bf16(4 * h * 16, 0.01)),
                "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": ("BF16", (4, 4 * h), _bf16(4 * 4 * h, 0.01)),
                "mtp.layers.0.self_attn.q_proj.weight": ("BF16", (2 * qh * hd, h), _bf16(2 * qh * hd * h, 0.11)),
                "mtp.layers.0.self_attn.k_proj.weight": ("BF16", (hd, h), _bf16(hd * h, 0.12)),
                "mtp.layers.0.self_attn.v_proj.weight": ("BF16", (hd, h), _bf16(hd * h, 0.13)),
                "mtp.layers.0.self_attn.o_proj.weight": ("BF16", (h, qh * hd), _bf16(h * qh * hd, 0.14)),
                "mtp.layers.0.self_attn.q_norm.weight": ("BF16", (hd,), _bf16(hd, 0.0)),
                "mtp.layers.0.self_attn.k_norm.weight": ("BF16", (hd,), _bf16(hd, 0.0)),
                "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": ("BF16", (96, h), _bf16(96 * h, 0.1)),
                "mtp.layers.0.self_attn.indexer.q_layernorm.weight": ("BF16", (32,), _bf16(32, 0.0)),
                "mtp.layers.0.self_attn.indexer.k_layernorm.weight": ("BF16", (32,), _bf16(32, 0.0)),
                "mtp.layers.0.mlp.gate.weight": ("BF16", (n_exp, h), _bf16(n_exp * h, 0.02)),
                "mtp.layers.0.mlp.experts.gate_up_proj": ("BF16", (n_exp, 2 * moe_i, h), _bf16(n_exp * 2 * moe_i * h, 0.2)),
                "mtp.layers.0.mlp.experts.down_proj": ("BF16", (n_exp, h, moe_i), _bf16(n_exp * h * moe_i, 0.25)),
                "mtp.layers.0.mlp.shared_expert.gate_proj.weight": ("BF16", (moe_i, h), _bf16(moe_i * h, 0.3)),
                "mtp.layers.0.mlp.shared_expert.up_proj.weight": ("BF16", (moe_i, h), _bf16(moe_i * h, 0.3)),
                "mtp.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", (h, moe_i), _bf16(h * moe_i, 0.3)),
                "mtp.layers.0.mlp.shared_expert_gate.weight": (
                    "BF16",
                    (1, h),
                    _bf16_list([0.25 + 0.001 * i for i in range(h)]),
                ),
            }
            _write_safetensors(sf_dir / "model.safetensors", tensors)
            (sf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            out_dir = pathlib.Path(tmp) / "out_max4"
            rc = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(sf_dir),
                    "--output",
                    str(out_dir / "model.amf"),
                    "--mtp-output",
                    str(out_dir / "mtp.amf"),
                    "--config-output",
                    str(out_dir / "config.json"),
                    "--quant-profile",
                    "gsq-rco",
                    "--target-bits",
                    "6.5",
                    "--min-bits",
                    "4",
                    "--uniform-moe-bits",
                    "4",
                    "--max-bits",
                    "4",
                ]
            )
            self.assertEqual(rc, 0)
            _verify_amf_cli(self, out_dir / "model.amf")
            _verify_amf_cli(self, out_dir / "mtp.amf")

            with AmfReader(out_dir / "mtp.amf", verify_header_crc=True, verify_dir_crc=True) as mr:
                self.assertIn("layers.0.mlp.shared_expert_gate.weight", mr.by_name)
                self.assertNotIn("layers.0.mlp.shared_expert_gate", mr.by_name)
                sg = mr.by_name["layers.0.mlp.shared_expert_gate.weight"]
                self.assertEqual(sg.dtype, DType.BF16)
                self.assertEqual(sg.kind, TensorKind.SHARED_EXPERT)
                self.assertEqual(sg.shape, (1, h))
                got_sg = mr.read_matrix_f32(sg)[0]
                for i in range(h):
                    self.assertAlmostEqual(got_sg[i], 0.25 + 0.001 * i, delta=5e-3)
                exp_dtypes = {
                    m.dtype for m in mr.entries if m.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT)
                }
                self.assertEqual(exp_dtypes, {DType.Q4_AFFINE})

            mtp_cfg = json.loads((out_dir / "mtp_config.json").read_text(encoding="utf-8"))
            self.assertEqual(mtp_cfg["draft_format"], "qwen4_exp_mtp")
            self.assertEqual(mtp_cfg["rope_theta"], 10_000_000.0)
            self.assertEqual(mtp_cfg["partial_rotary_factor"], 0.25)
            self.assertAlmostEqual(mtp_cfg["rms_norm_eps"], 1e-6)
            self.assertTrue(mtp_cfg["norm_topk_prob"])
            self.assertEqual(mtp_cfg["indexer_compress_ratio"], 4)
            self.assertEqual(mtp_cfg["indexer_budget"], 2048)

            # Plain `gsq-rco` (no `--max-bits` ceiling) also keeps `shared_expert_gate.weight`
            # unquantized in BF16 while quantizing experts.
            out_gsq = pathlib.Path(tmp) / "out_gsq"
            rc_gsq = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(sf_dir),
                    "--output",
                    str(out_gsq / "model.amf"),
                    "--mtp-output",
                    str(out_gsq / "mtp.amf"),
                    "--config-output",
                    str(out_gsq / "config.json"),
                    "--quant-profile",
                    "gsq-rco",
                    "--target-bits",
                    "6.5",
                    "--min-bits",
                    "4",
                    "--uniform-moe-bits",
                    "4",
                ]
            )
            self.assertEqual(rc_gsq, 0)
            _verify_amf_cli(self, out_gsq / "mtp.amf")
            with AmfReader(out_gsq / "mtp.amf", verify_header_crc=True, verify_dir_crc=True) as mr_gsq:
                self.assertIn("layers.0.mlp.shared_expert_gate.weight", mr_gsq.by_name)
                self.assertNotIn("layers.0.mlp.shared_expert_gate", mr_gsq.by_name)
                self.assertEqual(mr_gsq.by_name["layers.0.mlp.shared_expert_gate.weight"].dtype, DType.BF16)
                self.assertEqual(
                    {m.dtype for m in mr_gsq.entries if m.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT)},
                    {DType.Q4_AFFINE},
                )

    def test_qwen4_moe_gsq_ceiling_flag_validation(self) -> None:
        from aminfer_tools.gsq_rco import gsq_convert

        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "sf"
            self._write_qwen4_moe_fixture(sf_dir, h=256, hd=128, moe_i=128, n_exp=32, vocab=256)
            # `min_bits` must be <= `quant_ceiling_bits`.
            with self.assertRaises(ValueError):
                gsq_convert(
                    sf_dir,
                    pathlib.Path(tmp) / "bad.amf",
                    target_bits=5.6,
                    min_bits=6,
                    quant_ceiling_bits=4,
                )
            # `uniform_moe_bits` must be <= `quant_ceiling_bits`.
            with self.assertRaises(ValueError):
                gsq_convert(
                    sf_dir,
                    pathlib.Path(tmp) / "bad2.amf",
                    target_bits=5.6,
                    uniform_moe_bits=6,
                    quant_ceiling_bits=4,
                )
            # bf16 promotion contradicts a 4-bit ceiling.
            with self.assertRaises(ValueError):
                gsq_convert(
                    sf_dir,
                    pathlib.Path(tmp) / "bad3.amf",
                    target_bits=5.6,
                    promote_fusable_to_bf16=True,
                    quant_ceiling_bits=4,
                )
            # Invalid ceiling ranks are rejected.
            with self.assertRaises(ValueError):
                gsq_convert(sf_dir, pathlib.Path(tmp) / "bad4.amf", target_bits=5.6, quant_ceiling_bits=7)

    def test_qwen4_pack_mtp_only_and_skip_ple_skip_mtp(self) -> None:
        from aminfer_tools.amf import AmfReader, DType, TensorKind
        from aminfer_tools.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "sf"
            sf_dir.mkdir()
            h, hd, moe_i, n_exp, vocab = 256, 128, 128, 8, 256
            cfg = {
                "model_type": "qwen4_exp",
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "hidden_size": h,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": hd,
                    "intermediate_size": moe_i,
                    "moe_intermediate_size": moe_i,
                    "shared_expert_intermediate_size": moe_i,
                    "num_experts": n_exp,
                    "num_experts_per_tok": 2,
                    "vocab_size": vocab,
                    "hc_count": 4,
                    "hc_lowrank": 64,
                    "norm_topk_prob": True,
                    "rms_norm_eps": 1e-6,
                    "layer_types": ["full_attention"],
                    "rope_parameters": {"rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
                    "indexer_compress_ratio": 4,
                    "indexer_budget": 2048,
                },
            }
            tensors = {
                "model.language_model.embed_tokens.weight": (
                    "BF16",
                    (vocab, h),
                    _bf16_list([0.01 * ((i % 7) - 3) for i in range(vocab * h)]),
                ),
                "model.language_model.norm.weight": ("BF16", (h,), _bf16_list([0.0] * h)),
                "lm_head.weight": (
                    "BF16",
                    (vocab, h),
                    _bf16_list([0.01 * ((i % 5) - 2) for i in range(vocab * h)]),
                ),
                "model.language_model.layers.0.self_attn.q_proj.weight": (
                    "BF16",
                    (h, h),
                    _bf16_list([0.02 * ((i % 9) - 4) for i in range(h * h)]),
                ),
                "model.language_model.layers.0.mlp.gate.weight": (
                    "BF16",
                    (n_exp, h),
                    _bf16_list([0.01 * ((i % 5) - 2) for i in range(n_exp * h)]),
                ),
                "model.language_model.layers.0.mlp.experts.gate_up_proj": (
                    "BF16",
                    (n_exp, 2 * moe_i, h),
                    _bf16_list([0.01 * ((i % 11) - 5) for i in range(n_exp * 2 * moe_i * h)]),
                ),
                "model.language_model.layers.0.mlp.experts.down_proj": (
                    "BF16",
                    (n_exp, h, moe_i),
                    _bf16_list([0.01 * ((i % 13) - 6) for i in range(n_exp * h * moe_i)]),
                ),
                "model.language_model.per_layer_embeddings.0.weight": (
                    "BF16",
                    (64, 64),
                    _bf16_list([0.01] * (64 * 64)),
                ),
                "mtp.fc_hidden.weight": (
                    "BF16",
                    (h, 4 * h),
                    _bf16_list([0.01 * ((i % 7) - 3) for i in range(h * 4 * h)]),
                ),
                "mtp.layers.0.mlp.gate.weight": (
                    "BF16",
                    (n_exp, h),
                    _bf16_list([0.01 * ((i % 5) - 2) for i in range(n_exp * h)]),
                ),
                "mtp.layers.0.mlp.experts.gate_up_proj": (
                    "BF16",
                    (n_exp, 2 * moe_i, h),
                    _bf16_list([0.01 * ((i % 11) - 5) for i in range(n_exp * 2 * moe_i * h)]),
                ),
                "mtp.layers.0.mlp.experts.down_proj": (
                    "BF16",
                    (n_exp, h, moe_i),
                    _bf16_list([0.01 * ((i % 13) - 6) for i in range(n_exp * h * moe_i)]),
                ),
                "mtp.layers.0.mlp.shared_expert_gate.weight": (
                    "BF16",
                    (1, h),
                    _bf16_list([0.125] * h),
                ),
            }
            _write_safetensors(sf_dir / "model.safetensors", tensors)
            (sf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            # 1. `--mtp-only` emits ONLY the MTP bundle + `mtp_config.json` (no backbone, no PLE).
            mtp_dir = pathlib.Path(tmp) / "mtp_only"
            rc_mtp = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(sf_dir),
                    "--output",
                    str(mtp_dir / "mtp.amf"),
                    "--mtp-only",
                    "--quant-profile",
                    "gsq-rco",
                    "--target-bits",
                    "5.5",
                    "--min-bits",
                    "3",
                    "--uniform-moe-bits",
                    "3",
                    "--max-bits",
                    "3",
                    "--manifest",
                    str(mtp_dir / "mtp_manifest.json"),
                ]
            )
            self.assertEqual(rc_mtp, 0)
            self.assertTrue((mtp_dir / "mtp.amf").is_file())
            self.assertTrue((mtp_dir / "mtp_config.json").is_file())
            self.assertTrue((mtp_dir / "mtp_manifest.json").is_file())
            self.assertEqual(list(mtp_dir.glob("*ple*")), [])
            _verify_amf_cli(self, mtp_dir / "mtp.amf")
            with AmfReader(mtp_dir / "mtp.amf", verify_header_crc=True, verify_dir_crc=True) as mr:
                self.assertIn("layers.0.mlp.shared_expert_gate.weight", mr.by_name)
                self.assertEqual(mr.by_name["layers.0.mlp.shared_expert_gate.weight"].dtype, DType.BF16)
                exp_dtypes = {
                    m.dtype for m in mr.entries if m.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT)
                }
                self.assertEqual(exp_dtypes, {DType.Q3_AFFINE})

            # 2. `--skip-ple --skip-mtp` emits ONLY the backbone + config (reusing external PLE & MTP).
            bb_dir = pathlib.Path(tmp) / "backbone_only"
            rc_bb = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(sf_dir),
                    "--output",
                    str(bb_dir / "model.amf"),
                    "--config-output",
                    str(bb_dir / "config.json"),
                    "--skip-ple",
                    "--skip-mtp",
                    "--quant-profile",
                    "gsq-rco",
                    "--target-bits",
                    "5.5",
                    "--min-bits",
                    "3",
                    "--uniform-moe-bits",
                    "3",
                    "--max-bits",
                    "4",
                ]
            )
            self.assertEqual(rc_bb, 0)
            self.assertTrue((bb_dir / "model.amf").is_file())
            self.assertTrue((bb_dir / "config.json").is_file())
            self.assertEqual(list(bb_dir.glob("*ple*")), [])
            self.assertEqual(list(bb_dir.glob("*mtp*")), [])
            _verify_amf_cli(self, bb_dir / "model.amf")
            with AmfReader(bb_dir / "model.amf", verify_header_crc=True, verify_dir_crc=True) as br:
                exp_dtypes = {
                    m.dtype for m in br.entries if m.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT)
                }
                self.assertEqual(exp_dtypes, {DType.Q3_AFFINE})

    def test_ple_bf16_fp8_row_export_roundtrip(self) -> None:
        """M9.11 `BF16 -> FP8_E4M3_ROW` PLE export: dtype/layout/scales + round-trip error."""
        from aminfer_tools.amf import e4m3_byte_to_f32
        from aminfer_tools.qwen4_exp import pack_ple_shards_from_safetensors

        rows, dim = 96, 128
        rng = random.Random(1234)
        vals = [rng.uniform(-3.0, 3.0) for _ in range(rows * dim)]
        # Sprinkle large/small magnitudes so per-row scales must differ.
        for r in range(0, rows, 3):
            vals[r * dim + (r % dim)] = (r % 7 + 1) * 40.0
        raw = _bf16_list(vals)
        # The quantizer sees the BF16-rounded values, so round-trip fidelity must be
        # measured against them (not the original f64 samples).
        from aminfer_tools.amf import bf16_bytes_to_f32_list

        vals = bf16_bytes_to_f32_list(raw)
        with tempfile.TemporaryDirectory() as tmp:
            sf = pathlib.Path(tmp) / "ple_src.safetensors"
            tname = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            _write_safetensors(sf, {tname: ("BF16", (rows, dim), raw)})

            from aminfer_tools.amf import _collect_tensors

            ple_tensors = _collect_tensors([sf])
            out_base = pathlib.Path(tmp) / "ple.amf"
            paths, metas = pack_ple_shards_from_safetensors(
                ple_tensors,
                out_base,
                num_shards=2,
                model_id="t-ple",
                fp8_export=True,
                fp8_workers=1,
            )
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(p.is_file() for p in paths))
            total_rows = 0
            max_rel_err = 0.0
            from aminfer_tools.amf import AmfReader, DType

            row_cursor = 0
            for shard_idx, (p, shard_metas) in enumerate(zip(paths, metas)):
                self.assertEqual(len(shard_metas), 1)
                m = shard_metas[0]
                self.assertEqual(m.dtype, DType.FP8_E4M3_ROW)
                self.assertEqual(m.quant_bits, 8)
                self.assertEqual(m.shape[1], dim)
                cnt = m.shape[0]
                self.assertEqual(m.data_bytes, cnt * dim)
                self.assertEqual(m.params_bytes, cnt * 4)
                self.assertEqual(m.blob_bytes % APPLE_PAGE_SIZE, 0)
                total_rows += cnt
                with AmfReader(p, verify_header_crc=True, verify_dir_crc=True) as rdr:
                    blob = rdr.read_blob(m, verify_crc=True)
                codes = blob[: cnt * dim]
                p_off = m.params_offset
                scales = struct.unpack(f"<{cnt}f", blob[p_off : p_off + cnt * 4])
                for r in range(cnt):
                    src_row = vals[(row_cursor + r) * dim : (row_cursor + r + 1) * dim]
                    maxabs = max(abs(v) for v in src_row)
                    exp_scale = maxabs / 448.0 if maxabs > 1e-12 else 1.0
                    # BF16 source rounding shifts maxabs slightly; allow 1 ulp of slack.
                    self.assertAlmostEqual(scales[r], exp_scale, delta=exp_scale * 0.02 + 1e-9)
                    for d in range(dim):
                        v = src_row[d]
                        q = e4m3_byte_to_f32(codes[r * dim + d]) * scales[r]
                        # Scale-relative error: the quantization LSB is `scale * 2^-3`,
                        # so absolute error normalized by the row max (not by tiny
                        # near-zero elements, where relative error is meaningless)
                        # must stay within one coarse bin of the row peak magnitude.
                        denom = max(1e-12, maxabs)
                        max_rel_err = max(max_rel_err, abs(q - v) / denom)
                row_cursor += cnt
            self.assertEqual(total_rows, rows)
            # E4M3 has 3 mantissa bits: the coarsest bins near the row peak are
            # `scale * 32` wide, so worst-case rounding is half a bin = `scale * 16`.
            # Normalized by `row_maxabs = scale * 448` this is exactly `16/448 ~= 3.6%`
            # of the row peak — the irreducible quantization noise floor for any
            # maxabs-scaled E4M3 row encoding. Values near a boundary sit at the
            # worst case, so we accept `< 4%` but require the encoding to beat `5%`.
            self.assertLess(max_rel_err, 0.04)

            # Verify the emitted shards pass the Zig verifier.
            for p in paths:
                _verify_amf_cli(self, p)

    def test_ple_pack_resume_reuses_verified_shards_and_rewrites_corrupted(self) -> None:
        """Resume: a fully-committed shard is reused after CRC verification; corrupted/short files are rewritten."""
        from aminfer_tools.amf import AmfReader, DType, _collect_tensors
        from aminfer_tools.qwen4_exp import pack_ple_shards_from_safetensors

        rows, dim = 32, 64
        rng = random.Random(99)
        vals = [rng.uniform(-2.0, 2.0) for _ in range(rows * dim)]
        raw = _bf16_list(vals)
        with tempfile.TemporaryDirectory() as tmp:
            sf = pathlib.Path(tmp) / "ple_src.safetensors"
            tname = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            _write_safetensors(sf, {tname: ("BF16", (rows, dim), raw)})
            ple_tensors = _collect_tensors([sf])
            out_base = pathlib.Path(tmp) / "ple.amf"

            paths1, metas1 = pack_ple_shards_from_safetensors(
                ple_tensors, out_base, num_shards=2, model_id="t-ple", fp8_export=True, fp8_workers=1
            )
            self.assertEqual(len(paths1), 2)
            blob1 = [p.read_bytes() for p in paths1]
            mtime1 = [p.stat().st_mtime_ns for p in paths1]

            # 1. Unmodified rerun: verified shards must be reused byte-identically
            #    (no rewrite => mtimes unchanged), with equal metadata.
            paths2, metas2 = pack_ple_shards_from_safetensors(
                ple_tensors, out_base, num_shards=2, model_id="t-ple", fp8_export=True, fp8_workers=1
            )
            self.assertEqual([p.stat().st_mtime_ns for p in paths2], mtime1)
            self.assertEqual([p.read_bytes() for p in paths2], blob1)
            for sm1, sm2 in zip(metas1, metas2):
                self.assertEqual(len(sm1), len(sm2))
                for a, b in zip(sm1, sm2):
                    self.assertEqual(a.blob_crc32, b.blob_crc32)
                    self.assertEqual(a.shape, b.shape)
                    self.assertEqual(a.dtype, b.dtype)

            # 2. Corrupt one byte inside the first shard's blob: CRC verification must
            #    fail and the shard must be rewritten (content restored, mtime bumps).
            victim = paths1[0]
            corrupted = bytearray(blob1[0])
            # Flip a byte well inside the blob region (past the 32 KiB header+dir).
            corrupted[32768 + 128] ^= 0xFF
            victim.write_bytes(bytes(corrupted))
            with AmfReader(victim) as rdr:
                self.assertEqual(len(rdr.entries), 1)  # directory itself still parses
            paths3, metas3 = pack_ple_shards_from_safetensors(
                ple_tensors, out_base, num_shards=2, model_id="t-ple", fp8_export=True, fp8_workers=1
            )
            self.assertEqual(paths3[0].read_bytes(), blob1[0])  # rewritten to original content
            self.assertGreaterEqual(paths3[0].stat().st_mtime_ns, mtime1[0])
            self.assertEqual(paths3[1].read_bytes(), blob1[1])  # untouched shard still reused

            # 3. resume=False forces a rewrite even for valid shards.
            before = [p.stat().st_mtime_ns for p in paths3]
            import time

            time.sleep(0.01)
            paths4, _metas4 = pack_ple_shards_from_safetensors(
                ple_tensors, out_base, num_shards=2, model_id="t-ple", fp8_export=True, fp8_workers=1, resume=False
            )
            self.assertTrue(any(p.stat().st_mtime_ns > b for p, b in zip(paths4, before)))

    def test_ple_fp8_export_disabled_preserves_bf16_passthrough(self) -> None:
        """Default (`fp8_export=False`) behavior is unchanged: BF16 tables pass through bit-exact."""
        from aminfer_tools.qwen4_exp import pack_ple_shards_from_safetensors

        rows, dim = 16, 32
        vals = [0.25 + i * 0.01 for i in range(rows * dim)]
        raw = _bf16_list(vals)
        with tempfile.TemporaryDirectory() as tmp:
            sf = pathlib.Path(tmp) / "ple_src.safetensors"
            tname = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            _write_safetensors(sf, {tname: ("BF16", (rows, dim), raw)})
            from aminfer_tools.amf import _collect_tensors

            ple_tensors = _collect_tensors([sf])
            out_base = pathlib.Path(tmp) / "ple.amf"
            paths, metas = pack_ple_shards_from_safetensors(
                ple_tensors,
                out_base,
                num_shards=1,
                model_id="t-ple",
                fp8_export=False,
            )
            self.assertEqual(len(paths), 1)
            m = metas[0][0]
            from aminfer_tools.amf import AmfReader, DType

            self.assertEqual(m.dtype, DType.BF16)
            self.assertEqual(m.params_bytes, 0)
            with AmfReader(paths[0], verify_header_crc=True, verify_dir_crc=True) as rdr:
                blob = rdr.read_blob(m, verify_crc=True)
            self.assertEqual(blob[: len(raw)], raw)

    def test_ple_fp8_export_multiprocess_matches_serial(self) -> None:
        """`fp8_workers > 1` multiprocessing output is byte-identical to the serial path."""
        from aminfer_tools.qwen4_exp import pack_ple_shards_from_safetensors

        rows, dim = 8200, 128  # spans multiple `_PLE_FP8_ROWS_PER_TASK` chunks
        rng = random.Random(77)
        vals = [rng.uniform(-2.0, 2.0) for _ in range(rows * dim)]
        raw = _bf16_list(vals)
        with tempfile.TemporaryDirectory() as tmp:
            sf = pathlib.Path(tmp) / "ple_src.safetensors"
            tname = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            _write_safetensors(sf, {tname: ("BF16", (rows, dim), raw)})
            from aminfer_tools.amf import _collect_tensors

            ple_tensors = _collect_tensors([sf])
            blobs = []
            for workers in (1, 2):
                out_base = pathlib.Path(tmp) / f"ple_w{workers}.amf"
                paths, metas = pack_ple_shards_from_safetensors(
                    ple_tensors,
                    out_base,
                    num_shards=1,
                    model_id="t-ple",
                    fp8_export=True,
                    fp8_workers=workers,
                )
                from aminfer_tools.amf import AmfReader

                with AmfReader(paths[0], verify_header_crc=True, verify_dir_crc=True) as rdr:
                    blobs.append(rdr.read_blob(metas[0][0], verify_crc=True))
            self.assertEqual(blobs[0], blobs[1])


class TestDeepSeek41RealHfParity(unittest.TestCase):
    def test_mxfp8_32x32_and_mxfp4_i8_numerical_parity_and_engram_split(self) -> None:
        self.assertFalse(is_engram_tensor("layers.1.engram.wkv.weight"))
        self.assertFalse(is_engram_tensor("layers.1.engram.q_weight"))
        self.assertFalse(is_engram_tensor("layers.1.engram.k_weight"))
        self.assertTrue(is_engram_tensor("layers.1.engram.embed.weight"))
        self.assertTrue(is_engram_tensor("layers.1.engram.embed.scale"))

        with tempfile.TemporaryDirectory() as tmp:
            sf_dir = pathlib.Path(tmp) / "ds_sf"
            rng = random.Random(314)
            n_rows, k_cols = (
                48,
                64,
            )  # non-multiple-of-32 rows tests [ceil(48/32), ceil(64/32)] = [2, 2] broadcast!
            nb32, kb32 = 2, 2
            w_e4m3 = bytes(
                ((0x80 if (i * 5 + 1) % 3 == 0 else 0x00) | (0x20 + (i % 16)))
                for i in range(n_rows * k_cols)
            )
            s_ue8m0 = bytes([124, 127, 126, 129])

            mxfp4_i8_raw = bytes(
                (rng.randrange(0, 16) << 4) | rng.randrange(0, 16)
                for _ in range(n_rows * (k_cols // 2))
            )
            mxfp4_scale = bytes(125 + (i % 4) for i in range(n_rows * kb32))

            eng_w = bytes(
                ((0x80 if i % 4 == 0 else 0x00) | (0x22 + (i % 12)))
                for i in range(32 * 64)
            )
            eng_s = bytes(126 + (i % 3) for i in range(32 * 2))

            tensors = {
                "embed.weight": ("BF16", (64, 64), _bf16_list([0.05] * (64 * 64))),
                "head.weight": ("BF16", (64, 64), _bf16_list([0.05] * (64 * 64))),
                "norm.weight": ("BF16", (64,), _bf16_list([1.0] * 64)),
                "layers.0.attn_norm.weight": ("BF16", (64,), _bf16_list([1.0] * 64)),
                "layers.0.ffn_norm.weight": ("BF16", (64,), _bf16_list([1.0] * 64)),
                "layers.0.attn.wkv.weight": ("F8_E4M3", (n_rows, k_cols), w_e4m3),
                "layers.0.attn.wkv.scale": ("F8_E8M0", (nb32, kb32), s_ue8m0),
                "layers.0.ffn.experts.0.w1.weight": (
                    "I8",
                    (n_rows, k_cols // 2),
                    mxfp4_i8_raw,
                ),
                "layers.0.ffn.experts.0.w1.scale": (
                    "F8_E8M0",
                    (n_rows, kb32),
                    mxfp4_scale,
                ),
                "layers.0.engram.wkv.weight": ("F8_E4M3", (n_rows, k_cols), w_e4m3),
                "layers.0.engram.wkv.scale": ("F8_E8M0", (nb32, kb32), s_ue8m0),
                "layers.0.engram.q_weight": ("BF16", (4, 64), _bf16_list([0.1] * 256)),
                "layers.0.engram.k_weight": ("BF16", (4, 64), _bf16_list([0.2] * 256)),
                "layers.0.engram.embed.weight": ("F8_E4M3", (32, 64), eng_w),
                "layers.0.engram.embed.scale": ("F8_E8M0", (32, 2), eng_s),
            }
            cfg = {
                "model_type": "deepseek_v41",
                "quantization_config": {
                    "quant_method": "fp8",
                    "expert_dtype": "fp4",
                    "scale_block_size": [32, 32],
                },
                "text_config": {
                    "model_type": "deepseek_v41_text",
                    "num_hidden_layers": 1,
                    "num_encoder_layers": 1,
                    "num_decoder_layers": 0,
                    "hidden_size": 64,
                    "vocab_size": 64,
                    "n_routed_experts": 1,
                    "tie_word_embeddings": False,
                },
            }
            _write_safetensors(sf_dir / "model.safetensors", tensors)
            (sf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            # 1. Lossless auto mode preserves MXFP8_G32 + GGUF_MXFP4 bit-exact.
            out_auto = pathlib.Path(tmp) / "out_auto" / "model.amf"
            rep = convert_deepseek41_checkpoint(sf_dir, out_auto, target_dtype="auto")
            self.assertEqual(len(rep.engram_paths), 1)
            with AmfReader(out_auto, verify_header_crc=True, verify_dir_crc=True) as r:
                wkv_m = r.by_name["layers.0.attn.wkv"]
                self.assertEqual(wkv_m.dtype, DType.MXFP8_G32)
                mat_wkv = r.read_matrix_f32(wkv_m)
                for row_i in (0, 31, 32, 47):
                    for col_i in (0, 31, 32, 63):
                        exp_sc = 2.0 ** (
                            s_ue8m0[(row_i // 32) * kb32 + (col_i // 32)] - 127
                        )
                        exp_v = (
                            e4m3_byte_to_f32(w_e4m3[row_i * k_cols + col_i]) * exp_sc
                        )
                        self.assertAlmostEqual(mat_wkv[row_i][col_i], exp_v, places=6)

                exp_m = r.by_name["layers.0.ffn.experts.0.w1.weight"]
                self.assertEqual(exp_m.dtype, DType.GGUF_MXFP4)
                mat_exp = r.read_matrix_f32(exp_m)
                for row_i in (0, 17, 47):
                    expected_row = dequantize_hf_mxfp4_row_f32(
                        mxfp4_i8_raw[
                            row_i * (k_cols // 2) : (row_i + 1) * (k_cols // 2)
                        ],
                        mxfp4_scale[row_i * kb32 : (row_i + 1) * kb32],
                        k_cols,
                    )
                    self.assertEqual(mat_exp[row_i], expected_row)

                self.assertEqual(
                    r.by_name["layers.0.engram.wkv"].kind, TensorKind.DENSE
                )
                self.assertEqual(
                    r.by_name["layers.0.engram.q_weight"].kind, TensorKind.DENSE
                )
            with AmfReader(
                rep.engram_paths[0], verify_header_crc=True, verify_dir_crc=True
            ) as er:
                self.assertEqual(
                    er.by_name["engram.layers.0.weight"].dtype, DType.MXFP8_G32
                )
                self.assertEqual(
                    er.by_name["engram.layers.0.weight"].kind, TensorKind.SPARSE_TABLE
                )
            _verify_amf_cli(self, out_auto)
            _verify_amf_cli(self, rep.engram_paths[0])

            # 2. Re-quantizing to q4_affine & BF16 dequant works cleanly over MXFP8_G32 + GGUF_MXFP4!
            out_q4 = pathlib.Path(tmp) / "out_q4" / "model.amf"
            convert_deepseek41_checkpoint(sf_dir, out_q4, target_dtype="q4_affine")
            with AmfReader(out_q4, verify_header_crc=True, verify_dir_crc=True) as rq4:
                self.assertEqual(
                    rq4.by_name["layers.0.attn.wkv"].dtype, DType.Q4_AFFINE
                )
                self.assertEqual(
                    rq4.by_name["layers.0.ffn.experts.0.w1"].dtype, DType.Q4_AFFINE
                )
            _verify_amf_cli(self, out_q4)

            out_bf16 = pathlib.Path(tmp) / "out_bf16" / "model.amf"
            convert_deepseek41_checkpoint(sf_dir, out_bf16, target_dtype="bf16")
            with AmfReader(
                out_bf16, verify_header_crc=True, verify_dir_crc=True
            ) as rbf:
                self.assertEqual(
                    rbf.by_name["layers.0.ffn.experts.0.w1.weight"].dtype, DType.BF16
                )
            _verify_amf_cli(self, out_bf16)

    def test_24gb_m4_encoder_cold_decoder_hot_and_3l_dspark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Real-HF synth bundle with 2L Enc + 2L Dec, MXFP8 + GGUF_MXFP4 + 3L DSpark, encoder-cold on 24gb-m4.
            synth_dir = pathlib.Path(tmp) / "ds_real_hf"
            bundle = generate_synth_deepseek41_bundle(
                synth_dir,
                preset="tiny-deepseek41",
                seed=2026,
                real_hf_schema=True,
                target_tier="24gb-m4",
                encoder_cold_decoder_hot=True,
            )
            self.assertIsNotNone(bundle.dspark_amf_path)
            self.assertIsNotNone(bundle.dspark_config_path)
            with AmfReader(
                bundle.amf_path, verify_header_crc=True, verify_dir_crc=True
            ) as r:
                # Encoder layers (0, 1) must have ALL experts cold; Decoder layers (2, 3) have hot experts!
                enc_cold = {
                    e.expert
                    for e in r.entries
                    if e.layer < 2 and e.kind == TensorKind.COLD_EXPERT
                }
                enc_hot = {
                    e.expert
                    for e in r.entries
                    if e.layer < 2 and e.kind == TensorKind.HOT_EXPERT
                }
                dec_hot = {
                    e.expert
                    for e in r.entries
                    if e.layer >= 2 and e.kind == TensorKind.HOT_EXPERT
                }
                self.assertGreater(len(enc_cold), 0)
                self.assertEqual(len(enc_hot), 0)
                self.assertGreater(len(dec_hot), 0)
                self.assertIn("layers.0.hc_attn_scale", r.by_name)
                self.assertEqual(r.by_name["layers.0.hc_attn_scale"].dtype, DType.F32)
                self.assertIn("layers.0.ffn.gate.bias_vl", r.by_name)
                self.assertIn("layers.0.attn.attn_sink", r.by_name)

            # 3L DSpark preserves exact layer numbers (0, 1, 2) and verifies cleanly!
            assert (
                bundle.dspark_amf_path is not None
                and bundle.dspark_config_path is not None
            )
            ds_cfg = json.loads(bundle.dspark_config_path.read_text(encoding="utf-8"))
            self.assertEqual(ds_cfg["draft_format"], "dspark_3l_mtp")
            self.assertEqual(ds_cfg["num_nextn_predict_layers"], 3)
            with AmfReader(
                bundle.dspark_amf_path, verify_header_crc=True, verify_dir_crc=True
            ) as dr:
                self.assertIn("mtp.0.main_norm.weight", dr.by_name)
                self.assertIn("mtp.0.main_proj", dr.by_name)
                self.assertIn("mtp.2.markov_head.embed.weight", dr.by_name)
                self.assertIn("mtp.2.confidence_head.proj.weight", dr.by_name)
                self.assertEqual(dr.by_name["mtp.0.ffn.experts.0.w1.weight"].layer, 0)
                self.assertEqual(dr.by_name["mtp.1.ffn.experts.0.w1.weight"].layer, 1)
                self.assertEqual(dr.by_name["mtp.2.ffn.experts.0.w1.weight"].layer, 2)
                for m in dr.entries:
                    self.assertLessEqual(len(m.name.encode("utf-8")), 47)

            _verify_amf_cli(self, bundle.amf_path)
            _verify_amf_cli(self, bundle.engram_paths[0])
            _verify_amf_cli(self, bundle.dspark_amf_path)

            # 2. Verify CLI synth-qwen4 --real-hf-schema and synth-deepseek41 --real-hf-schema
            cli_q4 = pathlib.Path(tmp) / "cli_q4"
            self.assertEqual(
                cli_main(
                    [
                        "synth-qwen4",
                        "--preset",
                        "tiny-qwen4",
                        "--real-hf-schema",
                        "--output-dir",
                        str(cli_q4),
                    ]
                ),
                0,
            )
            _verify_amf_cli(self, cli_q4 / "model.amf")

            cli_ds = pathlib.Path(tmp) / "cli_ds"
            self.assertEqual(
                cli_main(
                    [
                        "synth-deepseek41",
                        "--preset",
                        "tiny-deepseek41",
                        "--real-hf-schema",
                        "--output-dir",
                        str(cli_ds),
                    ]
                ),
                0,
            )
            _verify_amf_cli(self, cli_ds / "model.amf")

            # 3. Verify 384E metadata config allows 24gb-m4 ONLY when encoder_cold_decoder_hot or allow_tier_override.
            meta_env = os.environ.get("AMINFER_METADATA_DIR")
            if (
                meta_env
                and (
                    pathlib.Path(meta_env)
                    / "deepseek-ai__DeepSeek-V4.1-Flash-1017"
                    / "config.json"
                ).is_file()
            ):
                ds_rep = validate_ds_dir(
                    pathlib.Path(meta_env) / "deepseek-ai__DeepSeek-V4.1-Flash-1017"
                )
                self.assertFalse(ds_rep.tier_admission["24gb-m4"]["fits_all_wired_q3"])
                self.assertLessEqual(
                    ds_rep.tier_admission["24gb-m4"]["encoder_cold_decoder_hot"][
                        "non_expert_q3_gib"
                    ],
                    TIER_WIRED_BUDGET_BYTES["24gb-m4"] / (1024**3),
                )
            with self.assertRaises(HardwareTierError):
                generate_synth_deepseek41_bundle(
                    pathlib.Path(tmp) / "reject_552b",
                    preset="full-deepseek41-552b",
                    config=DEEPSEEK41_PRESETS["full-deepseek41-552b"],
                )


class TestM914Qwen4Dflash2Export(unittest.TestCase):
    """M9.14 `Qwen4-35B-A3B-Dflash2` config builder, standalone `pack-amf`, and GSQ-RCO codebook protection tests."""

    @staticmethod
    def _write_dflash2_fixture(
        df2_dir: pathlib.Path,
        *,
        is_causal: bool | None = True,
        layer_types: tuple[str, ...] | list[str] | None = ("sliding_attention",),
    ) -> tuple[dict[str, object], int]:
        h, inter, qh, kvh, hd, vocab, sel_r, conv_k, conv_g = 128, 256, 4, 2, 32, 128, 64, 2, 16
        kp_rows = 2 * conv_k * (h // conv_g)
        cfg: dict[str, object] = {
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": qh,
            "num_key_value_heads": kvh,
            "head_dim": hd,
            "vocab_size": vocab,
            "draft_vocab_size": vocab,
            "sliding_window": 2048,
            "use_gemma_norm": False,
            "has_embed_tokens": False,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 1.0,
                "rope_type": "default",
            },
            "rms_norm_eps": 1e-6,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077,
                "conv_kernel_size": conv_k,
                "conv_group_size": conv_g,
                "selector_rank": sel_r,
                "selector_top_k": 16,
                "output_multiplier": 1.0,
                "final_logit_softcapping": None,
                "attention_value_scale": None,
            },
        }
        if is_causal is not None:
            cfg["is_causal"] = is_causal
        if layer_types is not None:
            cfg["layer_types"] = list(layer_types)
        rng = random.Random(914)

        def _bf16(cnt: int, scale: float = 0.05) -> bytes:
            return _bf16_list([scale * ((rng.random() * 2.0) - 1.0) for _ in range(cnt)])

        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
            "fc.weight": ("BF16", (h, 5 * h), _bf16(h * 5 * h)),
            "hidden_norm.weight": ("BF16", (h,), _bf16_list([1.0] * h)),
            "norm.weight": ("BF16", (h,), _bf16_list([1.0] * h)),
            "candidate_selector.hidden_projection.weight": ("BF16", (sel_r, h), _bf16(sel_r * h)),
            "candidate_selector.predecessor_codebook": ("BF16", (vocab, sel_r), _bf16(vocab * sel_r)),
            "candidate_selector.successor_codebook": ("BF16", (vocab, sel_r), _bf16(vocab * sel_r)),
            "layers.0.input_layernorm.weight": ("BF16", (h,), _bf16_list([0.9] * h)),
            "layers.0.post_attention_layernorm.weight": ("BF16", (h,), _bf16_list([0.9] * h)),
            "layers.0.self_attn.q_proj.weight": ("BF16", (qh * hd, h), _bf16(qh * hd * h)),
            "layers.0.self_attn.k_proj.weight": ("BF16", (kvh * hd, h), _bf16(kvh * hd * h)),
            "layers.0.self_attn.v_proj.weight": ("BF16", (kvh * hd, h), _bf16(kvh * hd * h)),
            "layers.0.self_attn.o_proj.weight": ("BF16", (h, qh * hd), _bf16(h * qh * hd)),
            "layers.0.self_attn.q_norm.weight": ("BF16", (hd,), _bf16_list([1.1] * hd)),
            "layers.0.self_attn.k_norm.weight": ("BF16", (hd,), _bf16_list([1.1] * hd)),
            "layers.0.attention_conv.base_kernel": ("BF16", (2, conv_k, h), _bf16(2 * conv_k * h)),
            "layers.0.attention_conv.kernel_projection.weight": ("BF16", (kp_rows, h), _bf16(kp_rows * h)),
            "layers.0.mlp_conv.base_kernel": ("BF16", (2, conv_k, h), _bf16(2 * conv_k * h)),
            "layers.0.mlp_conv.kernel_projection.weight": ("BF16", (kp_rows, h), _bf16(kp_rows * h)),
            "layers.0.mlp.gate_proj.weight": ("BF16", (inter, h), _bf16(inter * h)),
            "layers.0.mlp.up_proj.weight": ("BF16", (inter, h), _bf16(inter * h)),
            "layers.0.mlp.down_proj.weight": ("BF16", (h, inter), _bf16(h * inter)),
        }
        df2_dir.mkdir(parents=True, exist_ok=True)
        (df2_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        _write_safetensors(df2_dir / "model.safetensors", tensors)
        return cfg, len(tensors)

    def test_build_glm5_dflash2_config_dict_hardening_and_fallbacks(self) -> None:
        cfg = {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 248320,
            "sliding_window": 0,
            "use_gemma_norm": True,
            "has_embed_tokens": False,
            "rope_scaling": {"rope_theta": 5000000, "partial_rotary_factor": 0.5},
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 0,
                "target_layer_ids": [0],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "output_multiplier": 1.25,
                "final_logit_softcapping": 30.0,
                "attention_value_scale": 0.612,
            },
        }
        out = build_glm5_dflash2_config_dict(cfg)
        self.assertEqual(out["sliding_window"], 0)
        self.assertEqual(out["mask_token_id"], 0)
        self.assertEqual(out["target_layer_ids"], [0])
        self.assertEqual(out["rope_theta"], 5000000.0)
        self.assertEqual(out["partial_rotary_factor"], 0.5)
        self.assertEqual(out["rope_dim"], 64)
        self.assertTrue(out["use_gemma_norm"])
        self.assertFalse(out["has_embed_tokens"])
        self.assertAlmostEqual(out["output_multiplier"], 1.25)
        self.assertAlmostEqual(out["final_logit_softcapping"], 30.0)
        self.assertAlmostEqual(out["attention_value_scale"], 0.612)
        self.assertFalse(out["attention_causal"])
        self.assertFalse(out["is_causal"])
        self.assertNotIn("layer_types", out)
        self.assertEqual(build_glm5_dflash2_config_dict(out), out)

        # Target config causality must not bleed into legacy GLM-5 / MiMo-V2 bidirectional draft configs.
        legacy_with_target = build_glm5_dflash2_config_dict(
            cfg,
            target_cfg={"is_causal": True, "layer_types": ["sliding_attention"] * 4},
        )
        self.assertFalse(legacy_with_target["attention_causal"])
        self.assertFalse(legacy_with_target["is_causal"])

        # Explicit `is_causal=True` (Qwen4-35B-A3B-Dflash2) -> True, with and without `layer_types`.
        qwen4_explicit = build_glm5_dflash2_config_dict(
            {
                **cfg,
                "is_causal": True,
                "layer_types": ["sliding_attention"] * 5,
            }
        )
        self.assertTrue(qwen4_explicit["attention_causal"])
        self.assertTrue(qwen4_explicit["is_causal"])
        self.assertEqual(qwen4_explicit["layer_types"], ["sliding_attention"] * 5)
        self.assertEqual(build_glm5_dflash2_config_dict(qwen4_explicit), qwen4_explicit)

        qwen4_no_ltypes = build_glm5_dflash2_config_dict({**cfg, "is_causal": True})
        self.assertTrue(qwen4_no_ltypes["attention_causal"])
        self.assertTrue(qwen4_no_ltypes["is_causal"])
        self.assertNotIn("layer_types", qwen4_no_ltypes)

        # Omitted `is_causal` (absent or None) + all-`sliding_attention` `layer_types` -> True (SGLang rule).
        swa_inferred = build_glm5_dflash2_config_dict(
            {
                **cfg,
                "is_causal": None,
                "layer_types": ["sliding_attention"] * 5,
            }
        )
        self.assertTrue(swa_inferred["attention_causal"])
        self.assertTrue(swa_inferred["is_causal"])
        self.assertEqual(swa_inferred["layer_types"], ["sliding_attention"] * 5)

        # Nested `dflash_config.is_causal` / `dflash_config.attention_causal` fallback.
        dc_cfg = cfg["dflash_config"]
        assert isinstance(dc_cfg, dict)
        nested_causal = build_glm5_dflash2_config_dict(
            {**cfg, "dflash_config": {**dc_cfg, "is_causal": True}}
        )
        self.assertTrue(nested_causal["attention_causal"])
        self.assertTrue(nested_causal["is_causal"])
        nested_attn_causal = build_glm5_dflash2_config_dict(
            {**cfg, "dflash_config": {**dc_cfg, "attention_causal": True}}
        )
        self.assertTrue(nested_attn_causal["attention_causal"])
        self.assertTrue(nested_attn_causal["is_causal"])

        # Explicit `is_causal=False` overrides `sliding_attention` `layer_types`.
        explicit_false_over_swa = build_glm5_dflash2_config_dict(
            {**cfg, "is_causal": False, "layer_types": ["sliding_attention"] * 5}
        )
        self.assertFalse(explicit_false_over_swa["attention_causal"])
        self.assertFalse(explicit_false_over_swa["is_causal"])
        self.assertEqual(explicit_false_over_swa["layer_types"], ["sliding_attention"] * 5)

        # Empty, full_attention, or mixed `layer_types` stay non-causal.
        for non_causal_lt in ([], ["full_attention", "full_attention"], ["sliding_attention", "full_attention"]):
            non_causal = build_glm5_dflash2_config_dict({**cfg, "layer_types": non_causal_lt})
            self.assertFalse(non_causal["attention_causal"])
            self.assertFalse(non_causal["is_causal"])
            self.assertEqual(non_causal["layer_types"], non_causal_lt)

    def test_pack_amf_standalone_dflash2_bf16_and_gsq_rco_codebook_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            df2_dir = root / "Qwen4-35B-A3B-Dflash2"
            _, n_weights = self._write_dflash2_fixture(df2_dir)

            out_amf = root / "dflash2.amf"
            out_cfg = root / "dflash2_config.json"
            rc = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(df2_dir),
                    "--output",
                    str(out_amf),
                    "--config-output",
                    str(out_cfg),
                    "--model-id",
                    "qwen4-dflash2-bf16",
                    "--dtype",
                    "auto",
                    "--quant-profile",
                    "uniform",
                ]
            )
            self.assertEqual(rc, 0)
            _verify_amf_cli(self, out_amf)
            with AmfReader(out_amf, verify_header_crc=True, verify_dir_crc=True) as rdr:
                weights = [m for m in rdr.entries if m.kind != TensorKind.METADATA]
                self.assertEqual(len(weights), n_weights)
                self.assertTrue(all(m.dtype == DType.BF16 for m in weights))
                self.assertLessEqual(max(len(m.name.encode("utf-8")) for m in weights), 43)
                self.assertIn("layers.0.attn_conv.kernel_projection.weight", rdr.by_name)
                self.assertNotIn("layers.0.attention_conv.kernel_projection.weight", rdr.by_name)
                meta_bytes = rdr.read_metadata_bytes(META_CONFIG_JSON, verify_crc=True)
                self.assertEqual(meta_bytes, out_cfg.read_bytes())
                meta_cfg = json.loads(meta_bytes)
                self.assertEqual(meta_cfg["target_layer_ids"], [19, 23, 27, 31, 35])
                self.assertEqual(meta_cfg["mask_token_id"], 248077)
                self.assertEqual(meta_cfg["sliding_window"], 2048)
                self.assertFalse(meta_cfg["use_gemma_norm"])
                self.assertFalse(meta_cfg["has_embed_tokens"])
                self.assertEqual(meta_cfg["rope_theta"], 10000000.0)
                self.assertEqual(meta_cfg["output_multiplier"], 1.0)
                self.assertTrue(meta_cfg["attention_causal"])
                self.assertTrue(meta_cfg["is_causal"])
                self.assertEqual(meta_cfg["layer_types"], ["sliding_attention"])
                self.assertNotIn("final_logit_softcapping", meta_cfg)
                self.assertNotIn("attention_value_scale", meta_cfg)

            # GSQ-RCO on standalone DFlash2 must keep codebooks float (BF16/F16/F32) while quantizing eligible linears.
            out_gsq = root / "dflash2_gsq.amf"
            rc_gsq = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(df2_dir),
                    "--output",
                    str(out_gsq),
                    "--quant-profile",
                    "gsq-rco",
                    "--target-bits",
                    "7.5",
                ]
            )
            self.assertEqual(rc_gsq, 0)
            _verify_amf_cli(self, out_gsq)
            with AmfReader(out_gsq, verify_header_crc=True, verify_dir_crc=True) as grdr:
                self.assertEqual(grdr.by_name["candidate_selector.predecessor_codebook"].dtype, DType.BF16)
                self.assertEqual(grdr.by_name["candidate_selector.successor_codebook"].dtype, DType.BF16)
                self.assertEqual(grdr.by_name["layers.0.attn_conv.base_kernel"].dtype, DType.BF16)
                self.assertLessEqual(max(len(m.name.encode("utf-8")) for m in grdr.entries), 43)
                self.assertIn(
                    grdr.by_name["layers.0.mlp.gate_proj.weight"].dtype,
                    (DType.Q4_AFFINE, DType.Q5_AFFINE, DType.Q6_AFFINE, DType.Q8_AFFINE),
                )

            # Auto target_bits=None under gsq-rco must also succeed cleanly without failing on pinned codebook bpw.
            out_gsq_auto = root / "dflash2_gsq_auto.amf"
            rc_auto = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(df2_dir),
                    "--output",
                    str(out_gsq_auto),
                    "--quant-profile",
                    "gsq-rco",
                ]
            )
            self.assertEqual(rc_auto, 0)
            with AmfReader(out_gsq_auto, verify_header_crc=True, verify_dir_crc=True) as ardr:
                self.assertEqual(ardr.by_name["candidate_selector.predecessor_codebook"].dtype, DType.BF16)
                self.assertEqual(ardr.by_name["candidate_selector.successor_codebook"].dtype, DType.BF16)

            # Verify convert-glm5 CLI dflash2 forwarding (`--dflash2-config-output`).
            out_cg = root / "dflash2_cg.amf"
            out_cg_cfg = root / "dflash2_cg_config.json"
            rc_cg = cli_main(
                [
                    "convert-glm5",
                    "--input",
                    str(df2_dir),
                    "--output",
                    str(out_cg),
                    "--dflash2-config-output",
                    str(out_cg_cfg),
                ]
            )
            self.assertEqual(rc_cg, 0)
            self.assertTrue(out_cg_cfg.is_file())

    def test_pack_amf_qwen4_companion_dflash2_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            q4_dir = root / "qwen4_bb"
            df2_dir = root / "dflash2_src"
            TestM911Qwen4MoeW32()._write_qwen4_moe_fixture(q4_dir)
            _, n_df2 = self._write_dflash2_fixture(df2_dir)

            bb_amf = root / "out" / "model.amf"
            bb_cfg = root / "out" / "config.json"
            df2_amf = root / "out" / "dflash2.amf"
            df2_cfg = root / "out" / "dflash2_config.json"
            rc = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(q4_dir),
                    "--output",
                    str(bb_amf),
                    "--config-output",
                    str(bb_cfg),
                    "--dflash2-input",
                    str(df2_dir),
                    "--dflash2-output",
                    str(df2_amf),
                    "--dflash2-config-output",
                    str(df2_cfg),
                    "--dflash-block-size",
                    "16",
                ]
            )
            self.assertEqual(rc, 0)
            _verify_amf_cli(self, bb_amf)
            _verify_amf_cli(self, df2_amf)
            parsed_bb = json.loads(bb_cfg.read_text(encoding="utf-8"))
            self.assertEqual(parsed_bb["dflash2"]["amf_file"], "dflash2.amf")
            self.assertEqual(parsed_bb["dflash2"]["config_file"], "dflash2_config.json")
            self.assertEqual(parsed_bb["dflash2"]["tensor_count"], n_df2 + 1)
            parsed_df2 = json.loads(df2_cfg.read_text(encoding="utf-8"))
            self.assertEqual(parsed_df2["block_size"], 16)

    def test_opportunistic_real_qwen4_dflash2_validation_and_export(self) -> None:
        models_env = os.environ.get("AMINFER_MODELS_DIR")
        if not models_env:
            return
        df2_dir = pathlib.Path(models_env) / "Qwen4-35B-A3B-Dflash2"
        if not df2_dir.is_dir():
            return
        rep = validate_glm5_dflash2_metadata_dir(df2_dir)
        self.assertEqual(rep.errors, ())
        self.assertEqual(rep.tensor_count, 81)
        self.assertEqual(rep.long_names, 0)
        self.assertEqual(rep.max_name_bytes, 43)
        self.assertEqual(rep.target_layer_ids, (19, 23, 27, 31, 35))
        with tempfile.TemporaryDirectory() as tmp:
            out_amf = pathlib.Path(tmp) / "dflash2.amf"
            out_cfg = pathlib.Path(tmp) / "dflash2_config.json"
            rc = cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(df2_dir),
                    "--output",
                    str(out_amf),
                    "--config-output",
                    str(out_cfg),
                    "--model-id",
                    "qwen4-35b-a3b-dflash2",
                ]
            )
            self.assertEqual(rc, 0)
            _verify_amf_cli(self, out_amf)
            with AmfReader(out_amf, verify_header_crc=True, verify_dir_crc=True) as rdr:
                weights = [m for m in rdr.entries if m.kind != TensorKind.METADATA]
                self.assertEqual(len(weights), 81)
                self.assertLessEqual(max(len(m.name.encode("utf-8")) for m in weights), 43)
                real_meta_cfg = json.loads(rdr.read_metadata_bytes(META_CONFIG_JSON, verify_crc=True))
                real_disk_cfg = json.loads(out_cfg.read_text(encoding="utf-8"))
                self.assertTrue(real_meta_cfg["attention_causal"])
                self.assertTrue(real_meta_cfg["is_causal"])
                self.assertEqual(real_meta_cfg["layer_types"], ["sliding_attention"] * 5)
                self.assertEqual(real_meta_cfg, real_disk_cfg)
