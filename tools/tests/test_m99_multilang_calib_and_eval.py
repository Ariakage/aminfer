"""Tests for Milestone M9.9 (ADR-0028 W31): multi-language calibration, coding-priority GSQ-RCO v2,
single-pass streaming qwen4_exp packing, and 10-task executable coding regression suite.
"""

from __future__ import annotations

import collections
import io
import json
import os
import pathlib
import random
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from aminfer_tools.amf import (
    AmfReader,
    DType,
    TensorKind,
)
from aminfer_tools.cli import main as cli_main
from aminfer_tools.coding_calib import (
    CALIB_LANGUAGES,
    CALIBRATION_CORPUS,
    CORPUS_VERSION,
    MULTILANG_EVAL_TASKS,
    collect_router_traces,
    export_calibration_corpus_jsonl,
    extract_code_block,
    get_calibration_corpus,
    run_multilang_coding_suite,
    strip_thinking_blocks,
)
from aminfer_tools.gsq_rco import gsq_convert
from aminfer_tools.heat import compute_expert_heat, write_heat_profile
from aminfer_tools.qwen4_exp import pack_qwen4_checkpoint
from aminfer_tools.synth import PRESETS, generate_qwen3_bundle


def _require_bin_enabled() -> bool:
    return os.environ.get("AMINFER_REQUIRE_BIN", "0").strip() == "1"


def _has_macos_metal_compiler() -> bool:
    if sys.platform != "darwin" or shutil.which("xcrun") is None:
        return False
    res = subprocess.run(
        ["xcrun", "-sdk", "macosx", "--find", "metal"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0 and bool(res.stdout.strip())


def _missing_multilang_compilers() -> list[str]:
    missing: list[str] = []
    for tool in ("python3", "bun", "rustc", "clang++", "go", "zig", "sqlite3"):
        if shutil.which(tool) is None:
            missing.append(tool)
    if not pathlib.Path("/bin/zsh").is_file():
        missing.append("/bin/zsh")
    if not _has_macos_metal_compiler():
        missing.append("xcrun metal (macOS Metal SDK)")
    return missing


def _write_safetensors(
    path: pathlib.Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
) -> None:
    header: dict[str, object] = {}
    payload_parts: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        dtype_str, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload_parts.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(payload_parts))


def _det_bf16_bytes(rng: random.Random, count: int, scale: float = 0.25) -> bytes:
    out = bytearray(count * 2)
    for i in range(count):
        v = rng.gauss(0.0, scale)
        u32 = struct.unpack("<I", struct.pack("<f", v))[0]
        struct.pack_into("<H", out, i * 2, (u32 >> 16) & 0xFFFF)
    return bytes(out)


def _det_f16_bytes(rng: random.Random, count: int, scale: float = 0.25) -> bytes:
    return struct.pack(f"<{count}e", *(max(-65000.0, min(65000.0, rng.gauss(0.0, scale))) for _ in range(count)))


def _make_moe_safetensors_dir(
    root: pathlib.Path,
    *,
    num_layers: int = 2,
    num_experts: int = 6,
    hidden: int = 64,
    inter: int = 128,
    seed: int = 31337,
) -> pathlib.Path:
    rng = random.Random(seed)
    root.mkdir(parents=True, exist_ok=True)
    vocab = 128
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.embed_tokens.weight": ("BF16", (vocab, hidden), _det_bf16_bytes(rng, vocab * hidden)),
        "model.norm.weight": ("BF16", (hidden,), _det_bf16_bytes(rng, hidden, scale=0.5)),
        "lm_head.weight": ("BF16", (vocab, hidden), _det_bf16_bytes(rng, vocab * hidden)),
    }
    for l_idx in range(num_layers):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = ("BF16", (hidden,), _det_bf16_bytes(rng, hidden, scale=0.5))
        tensors[f"{p}.post_attention_layernorm.weight"] = ("BF16", (hidden,), _det_bf16_bytes(rng, hidden, scale=0.5))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"{p}.self_attn.{proj}.weight"] = ("BF16", (hidden, hidden), _det_bf16_bytes(rng, hidden * hidden))
        tensors[f"{p}.mlp.gate.weight"] = ("BF16", (num_experts, hidden), _det_bf16_bytes(rng, num_experts * hidden))
        for e_idx in range(num_experts):
            tensors[f"{p}.mlp.experts.{e_idx}.gate_proj.weight"] = (
                "BF16",
                (inter, hidden),
                _det_bf16_bytes(rng, inter * hidden),
            )
            tensors[f"{p}.mlp.experts.{e_idx}.up_proj.weight"] = (
                "BF16",
                (inter, hidden),
                _det_bf16_bytes(rng, inter * hidden),
            )
            tensors[f"{p}.mlp.experts.{e_idx}.down_proj.weight"] = (
                "BF16",
                (hidden, inter),
                _det_bf16_bytes(rng, hidden * inter),
            )
    _write_safetensors(root / "model.safetensors", tensors)
    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "moe_intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return root


def _make_qwen4_combined_ckpt(root: pathlib.Path, *, seed: int = 9901) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    rng = random.Random(seed)
    ckpt = root / "qwen4_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    hidden = 64
    inter = 128
    vocab = 128
    num_layers = 2
    num_experts = 4

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.embed_tokens.weight": ("BF16", (vocab, hidden), _det_bf16_bytes(rng, vocab * hidden)),
        "model.norm.weight": ("BF16", (hidden,), _det_bf16_bytes(rng, hidden, scale=0.5)),
        "lm_head.weight": ("BF16", (vocab, hidden), _det_bf16_bytes(rng, vocab * hidden)),
        "visual.patch_embed.proj.weight": ("BF16", (hidden, hidden), _det_bf16_bytes(rng, hidden * hidden)),
        "visual.blocks.0.attn.qkv.weight": ("BF16", (hidden, hidden), _det_bf16_bytes(rng, hidden * hidden)),
        "visual.merger.mlp.0.weight": ("BF16", (hidden, hidden), _det_bf16_bytes(rng, hidden * hidden)),
        # PLE sparse table
        "ple.layers.0.weight": ("F16", (16, hidden), _det_f16_bytes(rng, 16 * hidden)),
        # MTP head
        "mtp.layers.0.input_layernorm.weight": ("BF16", (hidden,), _det_bf16_bytes(rng, hidden)),
        "mtp.layers.0.self_attn.q_proj.weight": ("BF16", (hidden, hidden), _det_bf16_bytes(rng, hidden * hidden)),
    }
    for l_idx in range(num_layers):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = ("BF16", (hidden,), _det_bf16_bytes(rng, hidden, scale=0.5))
        tensors[f"{p}.post_attention_layernorm.weight"] = ("BF16", (hidden,), _det_bf16_bytes(rng, hidden, scale=0.5))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"{p}.self_attn.{proj}.weight"] = ("BF16", (hidden, hidden), _det_bf16_bytes(rng, hidden * hidden))
        tensors[f"{p}.mlp.gate.weight"] = ("BF16", (num_experts, hidden), _det_bf16_bytes(rng, num_experts * hidden))
        tensors[f"{p}.mlp.shared_expert.gate_proj.weight"] = ("BF16", (inter, hidden), _det_bf16_bytes(rng, inter * hidden))
        tensors[f"{p}.mlp.shared_expert.up_proj.weight"] = ("BF16", (inter, hidden), _det_bf16_bytes(rng, inter * hidden))
        tensors[f"{p}.mlp.shared_expert.down_proj.weight"] = ("BF16", (hidden, inter), _det_bf16_bytes(rng, hidden * inter))
        for e_idx in range(num_experts):
            tensors[f"{p}.mlp.experts.{e_idx}.gate_proj.weight"] = ("BF16", (inter, hidden), _det_bf16_bytes(rng, inter * hidden))
            tensors[f"{p}.mlp.experts.{e_idx}.up_proj.weight"] = ("BF16", (inter, hidden), _det_bf16_bytes(rng, inter * hidden))
            tensors[f"{p}.mlp.experts.{e_idx}.down_proj.weight"] = ("BF16", (hidden, inter), _det_bf16_bytes(rng, hidden * inter))
    _write_safetensors(ckpt / "model.safetensors", tensors)
    cfg = {
        "model_type": "qwen4_exp",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "moe_intermediate_size": inter,
        "shared_expert_intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "tie_word_embeddings": False,
        "loop_schedule": {
            "mode": "gated_loop_adapter",
            "start_layer": 0,
            "end_layer": 2,
            "max_loops": 2,
            "early_exit_gate": "none",
        },
    }
    (ckpt / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # External loop adapter safetensors (`alpha == 0.0` at step 0 per ADR-0019).
    ad_dir = root / "loop_adapters"
    ad_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "loop.step.0.layers.0.q_proj.alpha": ("F32", (1,), struct.pack("<f", 0.0)),
        "loop.step.0.layers.0.q_proj.lora_a": ("F16", (8, hidden), _det_f16_bytes(rng, 8 * hidden)),
        "loop.step.0.layers.0.q_proj.lora_b": ("F16", (hidden, 8), _det_f16_bytes(rng, hidden * 8)),
        "loop.step.1.layers.0.q_proj.alpha": ("F32", (1,), struct.pack("<f", 0.5)),
        "loop.step.1.layers.0.q_proj.lora_a": ("F16", (8, hidden), _det_f16_bytes(rng, 8 * hidden)),
        "loop.step.1.layers.0.q_proj.lora_b": ("F16", (hidden, 8), _det_f16_bytes(rng, hidden * 8)),
    }
    _write_safetensors(ad_dir / "model.safetensors", ad_tensors)

    # Simple JSON-like text `.dat` imatrix recognized by `parse_gguf_imatrix` fallback.
    imatrix_path = root / "imatrix.json"
    im_obj = {
        "model.layers.0.mlp.experts.2.gate_proj.weight": [4.0] * hidden,
        "model.layers.0.mlp.experts.2.up_proj.weight": [4.0] * hidden,
        "model.layers.0.mlp.experts.2.down_proj.weight": [4.0] * inter,
    }
    imatrix_path.write_text(json.dumps(im_obj), encoding="utf-8")
    return ckpt, ad_dir, imatrix_path


class TestM99MultilangCalibAndEval(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="aminfer_m99_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_w31_90_prompt_corpus_structure_and_export_cli(self) -> None:
        self.assertEqual(CORPUS_VERSION, "w31-multilang-v1")
        self.assertEqual(len(CALIB_LANGUAGES), 9)
        self.assertEqual(len(CALIBRATION_CORPUS), 90)

        ids = [p.prompt_id for p in CALIBRATION_CORPUS]
        prompts = [p.prompt for p in CALIBRATION_CORPUS]
        self.assertEqual(len(set(ids)), 90)
        self.assertEqual(len(set(prompts)), 90)

        by_lang = collections.Counter(p.language for p in CALIBRATION_CORPUS)
        for lang in CALIB_LANGUAGES:
            self.assertEqual(by_lang[lang], 10)
            lang_items = get_calibration_corpus(languages=[lang])
            modes = collections.Counter(p.mode for p in lang_items)
            self.assertEqual(modes["direct"], 5)
            self.assertEqual(modes["think"], 5)
            for item in lang_items:
                self.assertGreaterEqual(len(item.prompt), 80)
                if item.mode == "think":
                    self.assertIn("<think>", item.prompt)

        out_jsonl = self.tmp_dir / "calib.jsonl"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["export-calib-corpus", "--output", str(out_jsonl)])
        self.assertEqual(rc, 0)
        lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 90)
        self.assertEqual(lines[0]["corpus_version"], CORPUS_VERSION)

        sub_jsonl = self.tmp_dir / "rust_zig.jsonl"
        export_calibration_corpus_jsonl(sub_jsonl, languages=["rust,zig"], limit=7)
        sub_lines = [json.loads(ln) for ln in sub_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(sub_lines), 7)
        self.assertTrue(all(rec["language"] in ("rust", "zig") for rec in sub_lines))

    def test_heat_multifile_directory_loop_fold_and_specialist_experts(self) -> None:
        # Build a 24-layer synthetic MoE model with loop_schedule 48 -> 24 (6, 18, 3) to test loop folding + specialist detection.
        ckpt_24 = self.tmp_dir / "loop_moe"
        _make_moe_safetensors_dir(ckpt_24, num_layers=24, num_experts=6, hidden=64, inter=64, seed=4242)
        cfg_path = ckpt_24 / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["loop_config"] = {"core_start": 6, "core_end": 18, "num_passes": 3}
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        trace_dir = self.tmp_dir / "traces"
        trace_dir.mkdir()
        langs = ("python", "rust", "zig", "metal")
        # Generate 4 JSONL files; expert 4 on layer 10 is ONLY activated in zig (100% zig -> 4.0x >= 2.5x corpus share!).
        # Expert 5 on every layer is never activated (dead_expert!).
        for lang in langs:
            lines: list[str] = []
            for step in range(48):
                exps = [4, 0] if (lang == "zig" and step == 10) else [0, 1]
                if lang == "rust" and step == 0:
                    exps = [2, 3]
                # Even though step 22 > 23, loop_config folds step 22 -> physical layer 6 + ((22 - 6) % 12) = 10!
                if lang == "zig" and step == 22:
                    exps = [4, 1]
                lines.append(json.dumps({"layer": step, "experts": exps, "language": lang}))
            (trace_dir / f"{lang}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

        prof_dir = compute_expert_heat(ckpt_24, calibration_jsonl=trace_dir, top_k=2, cold_experts_per_layer=1)
        self.assertEqual(prof_dir.schema_version, 1)
        self.assertEqual(prof_dir.calibration_mode, "router_trace")
        self.assertEqual(prof_dir.num_layers, 24)

        # Compare directory aggregation vs explicit file-list aggregation via CLI.
        heat_cli_out = self.tmp_dir / "heat_cli.json"
        files = sorted(trace_dir.glob("*.jsonl"))
        with redirect_stdout(io.StringIO()):
            rc = cli_main([
                "expert-heat",
                "--input", str(ckpt_24),
                "--calibration-jsonl", *(str(f) for f in files),
                "--top-k", "2",
                "--cold-experts-per-layer", "1",
                "--output", str(heat_cli_out),
            ])
        self.assertEqual(rc, 0)
        cli_doc = json.loads(heat_cli_out.read_text(encoding="utf-8"))
        self.assertEqual(cli_doc, prof_dir.to_dict())

        # Verify zero-hit dead_experts and >= 2.5x specialist_experts on layer 10.
        layer10 = prof_dir.layers[10]
        self.assertIn(5, layer10.dead_experts)
        self.assertIn(4, layer10.specialist_experts)
        self.assertNotIn(0, layer10.specialist_experts)
        self.assertIn("zig", layer10.language_expert_coverage)
        self.assertIn(4, layer10.language_expert_coverage["zig"]["specialist_experts"])
        cov = prof_dir.language_expert_coverage
        self.assertIn("zig", cov["languages"])
        self.assertGreater(cov["dead_expert_count"], 0)
        self.assertIn([10, 4], cov["specialist_experts"])

    def test_collect_router_trace_with_fake_aminfer_bin(self) -> None:
        bundle = generate_qwen3_bundle(self.tmp_dir / "synth_moe", config=PRESETS["tiny-moe"], seed=17)
        fake_bin = self.tmp_dir / "fake_aminfer.py"
        fake_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "assert args[0] == 'decode'\n"
            "assert '--loop-cd' in args and '--max-loops' in args\n"
            "idx = args.index('--dump-router-trace')\n"
            "out = pathlib.Path(args[idx + 1])\n"
            "prompt = args[args.index('--prompt') + 1]\n"
            "exp = [3, 0] if 'Zig' in prompt or 'comptime' in prompt else [0, 1]\n"
            "lines = [json.dumps({'layer': l, 'experts': exp}) for l in range(2)]\n"
            "out.write_text('\\n'.join(lines) + '\\n', encoding='utf-8')\n"
            "print('decode.swapouts_delta            0')\n"
            "print('decode.text                      ok')\n",
            encoding="utf-8",
        )
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

        trace_out = self.tmp_dir / "collected_trace.jsonl"
        heat_out = self.tmp_dir / "collected_heat.json"
        profile = collect_router_traces(
            fake_bin,
            bundle.amf_path,
            trace_out,
            heat_output_path=heat_out,
            languages=["python", "rust", "zig"],
            limit=6,
            max_tokens=8,
            loop_cd=True,
            max_loops=2,
            top_k=2,
        )
        self.assertEqual(profile.calibration_mode, "router_trace")
        self.assertTrue(trace_out.is_file())
        self.assertTrue(heat_out.is_file())
        rows = [json.loads(ln) for ln in trace_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(rows), 12)
        self.assertTrue(all("language" in r and "prompt_id" in r for r in rows))

    def test_coding_priority_gsq_rco_protects_specialists_and_zero_q2(self) -> None:
        ckpt = _make_moe_safetensors_dir(self.tmp_dir / "coding_moe", num_layers=2, num_experts=6, hidden=64, inter=64, seed=77)
        # Create trace where expert 5 on layer 0 & 1 is a rare Zig specialist (3 hits in zig, 0 in 5 other langs).
        trace_path = self.tmp_dir / "coding_trace.jsonl"
        trace_lines: list[str] = []
        for lang in ("python", "typescript", "rust", "cpp", "go", "zig"):
            for _ in range(3):
                for l_idx in range(2):
                    exps = [5, 0] if lang == "zig" else [0, 1]
                    trace_lines.append(json.dumps({"layer": l_idx, "experts": exps, "language": lang}))
        trace_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")

        heat_path = self.tmp_dir / "coding_heat.json"
        prof = compute_expert_heat(ckpt, calibration_jsonl=trace_path, top_k=2, cold_experts_per_layer=1)
        write_heat_profile(prof, heat_path)
        self.assertIn(5, prof.layers[0].specialist_experts)

        out_amf = self.tmp_dir / "coding_prio.amf"
        manifest = self.tmp_dir / "coding_manifest.json"
        with redirect_stdout(io.StringIO()):
            rc = cli_main([
                "gsq-convert",
                "--input", str(ckpt),
                "--output", str(out_amf),
                "--heat-profile", str(heat_path),
                "--cold-experts-per-layer", "1",
                "--coding-priority",
                "--fine-rungs",
                "--manifest", str(manifest),
            ])
        self.assertEqual(rc, 0)
        with AmfReader(out_amf, verify_header_crc=True, verify_dir_crc=True) as rdr:
            q2_entries = [m for m in rdr.entries if m.dtype == DType.Q2_AFFINE]
            self.assertEqual(q2_entries, [])
            for m in rdr.entries:
                if m.kind in (TensorKind.HOT_EXPERT, TensorKind.COLD_EXPERT):
                    self.assertGreaterEqual(m.quant_bits or 16, 3)
                elif m.kind in (TensorKind.EMBEDDING, TensorKind.LM_HEAD, TensorKind.ROUTER) or (
                    m.kind == TensorKind.DENSE and ".self_attn." in m.name
                ):
                    self.assertTrue(m.dtype in (DType.BF16, DType.F16) or (m.quant_bits or 0) >= 4)
            cold_entries = [m for m in rdr.entries if m.kind == TensorKind.COLD_EXPERT]
            self.assertGreater(len(cold_entries), 0)
            # Specialist expert 5 must be protected at >= q4_affine!
            spec_gate = rdr.by_name.get("layers.0.mlp.experts.5.gate_proj") or rdr.by_name["layers.0.mlp.experts.5.gate_proj.weight"]
            self.assertGreaterEqual(spec_gate.quant_bits or 16, 4)

        # Also check pack-amf --coding-priority and conflicting flag rejection.
        out_pack = self.tmp_dir / "pack_cp.amf"
        with redirect_stdout(io.StringIO()):
            rc_p = cli_main([
                "pack-amf",
                "--input", str(ckpt),
                "--output", str(out_pack),
                "--quant-profile", "gsq-rco",
                "--coding-priority",
                "--heat-profile", str(heat_path),
            ])
        self.assertEqual(rc_p, 0)
        with AmfReader(out_pack, verify_header_crc=True, verify_dir_crc=True) as rdr2:
            self.assertEqual([m for m in rdr2.entries if m.dtype == DType.Q2_AFFINE], [])

        with redirect_stdout(io.StringIO()), io.StringIO() as err_buf:
            with mock.patch("sys.stderr", err_buf), self.assertRaises(SystemExit) as ctx:
                cli_main([
                    "gsq-convert",
                    "--input", str(ckpt),
                    "--output", str(self.tmp_dir / "bad.amf"),
                    "--coding-priority",
                    "--allow-unsafe-q2",
                ])
            self.assertNotEqual(ctx.exception.code, 0)

    def test_qwen4_exp_single_pass_streaming_and_cli_flags(self) -> None:
        ckpt, ad_dir, imatrix_path = _make_qwen4_combined_ckpt(self.tmp_dir)
        out_amf = self.tmp_dir / "qwen4_stream.amf"
        ple_out = self.tmp_dir / "qwen4_ple.amf"
        mtp_out = self.tmp_dir / "qwen4_mtp.amf"
        cfg_out = self.tmp_dir / "qwen4_cfg.json"
        manifest_out = self.tmp_dir / "qwen4_manifest.json"

        # Verify `_write_backbone_with_adapters` is NOT invoked for the backbone when `quant_profile == "gsq-rco"`
        # (only once for standalone MTP head)!
        import aminfer_tools.qwen4_exp as q4_mod

        orig_writer = q4_mod._write_backbone_with_adapters
        writer_calls: list[str] = []

        def spy_writer(*args, **kwargs):
            writer_calls.append(str(kwargs.get("model_id", "")))
            return orig_writer(*args, **kwargs)

        with mock.patch.object(q4_mod, "_write_backbone_with_adapters", side_effect=spy_writer):
            with redirect_stdout(io.StringIO()):
                rc = cli_main([
                    "pack-amf",
                    "--input", str(ckpt),
                    "--output", str(out_amf),
                    "--model-id", "q4-stream",
                    "--quant-profile", "gsq-rco",
                    "--coding-priority",
                    "--max-q2-share", "0.0",
                    "--allow-retranscode-lowbit",
                    "--fine-rungs",
                    "--imatrix", str(imatrix_path),
                    "--ple-output", str(ple_out),
                    "--mtp-output", str(mtp_out),
                    "--loop-adapter-input", str(ad_dir),
                    "--config-output", str(cfg_out),
                    "--include-vision",
                    "--manifest", str(manifest_out),
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(writer_calls, ["q4-stream-mtp"])
        self.assertTrue(ple_out.is_file())
        self.assertTrue(mtp_out.is_file())
        self.assertTrue(cfg_out.is_file())

        with AmfReader(out_amf, verify_header_crc=True, verify_dir_crc=True) as rdr:
            self.assertEqual([m for m in rdr.entries if m.dtype == DType.Q2_AFFINE], [])
            loop_entries = [m for m in rdr.entries if m.kind == TensorKind.LOOP_ADAPTER]
            self.assertEqual(len(loop_entries), 6)
            vis_entries = [m for m in rdr.entries if m.name.startswith("visual.")]
            self.assertEqual(len(vis_entries), 3)
            self.assertEqual(rdr.by_name["visual.patch_embed.proj.weight"].dtype, DType.BF16)

    def _make_fake_eval_aminfer(self) -> tuple[pathlib.Path, pathlib.Path]:
        sol_map = {t.prompt: t.reference_solution for t in MULTILANG_EVAL_TASKS}
        sol_file = self.tmp_dir / "ref_solutions.json"
        sol_file.write_text(json.dumps(sol_map), encoding="utf-8")

        fake_bin = self.tmp_dir / "fake_eval_aminfer.py"
        fake_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "assert args[0] == 'decode'\n"
            "assert '--loop-cd' in args and '--max-loops' in args\n"
            "prompt = args[args.index('--prompt') + 1]\n"
            "temp = args[args.index('--temperature') + 1]\n"
            "if 'expr_eval' in prompt:\n"
            "    assert temp == '0.60' and '--seed' in args\n"
            f"sols = json.loads(pathlib.Path({str(sol_file)!r}).read_text(encoding='utf-8'))\n"
            "swap = os.environ.get('FAKE_SWAPOUTS_DELTA', '0')\n"
            "print(f'decode.swapouts_delta            {swap}')\n"
            "print('decode.text                      ' + sols[prompt])\n",
            encoding="utf-8",
        )
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

        dummy_amf = self.tmp_dir / "dummy.amf"
        dummy_amf.write_bytes(b"AMF0")
        return fake_bin, dummy_amf

    def test_eval_coding_suite_helpers_and_python_mock_aminfer(self) -> None:
        # 1. Verify thinking stripping & code block extraction helpers (cross-platform).
        raw_think = "<think>Plan: handle unary minus\nand precedence</think>\n```python\ndef expr_eval(s):\n    return 1.0\n```"
        self.assertEqual(strip_thinking_blocks(raw_think), "```python\ndef expr_eval(s):\n    return 1.0\n```")
        self.assertEqual(extract_code_block(raw_think, "python"), "def expr_eval(s):\n    return 1.0")
        self.assertEqual(extract_code_block("reasoning...\n</think>\nSELECT 1;", "sql"), "SELECT 1;")
        self.assertEqual(
            extract_code_block("export function f() { return 1; }\n<|endoftext|>", "typescript"),
            "export function f() { return 1; }",
        )
        self.assertEqual(
            extract_code_block("fn main() {}\n<|im_end|><|endoftext|>\n", "rust"),
            "fn main() {}",
        )

        # 2. Verify Python tasks pass via CLI `--self-test --languages python` on all OSes.
        self.assertEqual(len(MULTILANG_EVAL_TASKS), 10)
        summary_json = self.tmp_dir / "self_test_python_summary.json"
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            rc = cli_main([
                "eval-coding-suite",
                "--self-test",
                "--languages", "python",
                "--output", str(summary_json),
            ])
        self.assertEqual(rc, 0, msg=out_buf.getvalue())
        doc = json.loads(summary_json.read_text(encoding="utf-8"))
        self.assertEqual(doc["total_tasks"], 2)
        self.assertEqual(doc["passed_tasks"], 2)
        self.assertTrue(doc["all_passed"])

        # 3. Verify mock `aminfer` invocation + zero-swap & non-zero-swap regression gate.
        fake_bin, dummy_amf = self._make_fake_eval_aminfer()
        rep = run_multilang_coding_suite(
            aminfer_bin=fake_bin,
            model_path=dummy_amf,
            languages=("python",),
            loop_cd=True,
            max_loops=3,
            max_tokens=256,
        )
        self.assertTrue(rep.all_passed)
        self.assertEqual(rep.passed_tasks, 2)
        self.assertEqual(rep.swapouts_delta, 0)
        self.assertTrue(rep.no_swap_passed)

        with mock.patch.dict(os.environ, {"FAKE_SWAPOUTS_DELTA": "2"}), redirect_stdout(io.StringIO()):
            rc_fail = cli_main([
                "eval-coding-suite",
                "--aminfer-bin", str(fake_bin),
                "-m", str(dummy_amf),
                "--loop-cd",
                "--max-loops", "3",
                "--languages", "python",
            ])
        self.assertEqual(rc_fail, 1)

    def test_eval_coding_suite_self_test_all_10_compilers_and_mock_aminfer(self) -> None:
        missing = _missing_multilang_compilers()
        if missing:
            msg = f"missing external compiler toolchain(s) for 10-language eval self-test: {', '.join(missing)}"
            if _require_bin_enabled():
                self.fail(f"{msg} (AMINFER_REQUIRE_BIN=1)")
            raise unittest.SkipTest(f"{msg} (set AMINFER_REQUIRE_BIN=1 to require)")

        # 1. Verify all 10 real local compilers/interpreters pass via CLI `--self-test` in < 15s!
        self.assertEqual(len(MULTILANG_EVAL_TASKS), 10)
        summary_json = self.tmp_dir / "self_test_summary.json"
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            rc = cli_main(["eval-coding-suite", "--self-test", "--output", str(summary_json)])
        self.assertEqual(rc, 0, msg=out_buf.getvalue())
        doc = json.loads(summary_json.read_text(encoding="utf-8"))
        self.assertEqual(doc["total_tasks"], 10)
        self.assertEqual(doc["passed_tasks"], 10)
        self.assertTrue(doc["all_passed"])
        self.assertLess(doc["elapsed_s"], 15.0)

        # 2. Verify all 10 tasks against fake `aminfer` binary with `--loop-cd --max-loops 3`.
        fake_bin, dummy_amf = self._make_fake_eval_aminfer()
        rep = run_multilang_coding_suite(
            aminfer_bin=fake_bin,
            model_path=dummy_amf,
            loop_cd=True,
            max_loops=3,
            max_tokens=256,
        )
        self.assertTrue(rep.all_passed)
        self.assertEqual(rep.passed_tasks, 10)
        self.assertEqual(rep.swapouts_delta, 0)
        self.assertTrue(rep.no_swap_passed)

    def test_security_hygiene_no_shell_true_pickle_or_hardcoded_volumes(self) -> None:
        import ast

        tools_src = pathlib.Path(__file__).resolve().parents[1] / "src" / "aminfer_tools"
        cc_src = (tools_src / "coding_calib.py").read_text(encoding="utf-8")
        self.assertNotIn("shell=True", cc_src)
        self.assertNotIn("/Volumes/", cc_src)
        tree = ast.parse(cc_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertFalse(any(a.name == "pickle" for a in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "pickle")
        for fname in ("heat.py", "gsq_rco.py", "qwen4_exp.py", "cli.py"):
            txt = (tools_src / fname).read_text(encoding="utf-8")
            self.assertNotIn("/Volumes/", txt, msg=f"unexpected /Volumes/ path in {fname}")


if __name__ == "__main__":
    unittest.main()
