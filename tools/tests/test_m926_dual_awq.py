"""Tests for M9.26 (ADR-0035, #34): clamped Dual-AWQ + w31-multilang-v1 corpus export."""

from __future__ import annotations

import json
import math
import pathlib
import random
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
import io

from aminfer_tools.amf import AmfReader, DType
from aminfer_tools.cli import main as cli_main
from aminfer_tools.coding_calib import CORPUS_VERSION, export_calibration_corpus_jsonl
from aminfer_tools.dual_awq import (
    DUAL_AWQ_CLAMP_MAX,
    DUAL_AWQ_CLAMP_MIN,
    _score_scales_native,
    _score_scales_python,
    adjust_down_imatrix_for_awq,
    compute_dual_awq_scales,
    discover_dual_awq_pairs,
    is_dual_awq_excluded_tensor,
    scale_down_rows_f32,
    scale_up_rows_f32,
)
from aminfer_tools.gsq_rco import (
    _dat_imatrix_expert_ncall_counts,
    gsq_convert,
    parse_gguf_imatrix,
    quantize_group_rco,
)


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def _matvec(mat: list[list[float]], x: list[float]) -> list[float]:
    return [math.fsum(row[j] * x[j] for j in range(len(x))) for row in mat]


def _write_safetensors(
    path: pathlib.Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
) -> None:
    header: dict[str, object] = {}
    payloads: list[bytes] = []
    cursor = 0
    for name in sorted(tensors):
        dtype_str, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        payloads.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(payloads))


def _f32_to_bf16_bytes(vals: list[float]) -> bytes:
    f32_buf = struct.pack(f"<{len(vals)}f", *vals)
    out = bytearray(len(vals) * 2)
    out[0::2] = f32_buf[2::4]
    out[1::2] = f32_buf[3::4]
    return bytes(out)


def _bf16_tensor(
    rng: random.Random, rows: int, cols: int, scale: float = 1.0
) -> tuple[list[list[float]], bytes]:
    vals: list[list[float]] = []
    flat: list[float] = []
    for _ in range(rows):
        row = [rng.gauss(0.0, scale) for _ in range(cols)]
        vals.append(row)
        flat.extend(row)
    return vals, _f32_to_bf16_bytes(flat)


class TestDualAwqAlgebra(unittest.TestCase):
    def test_separate_pair_algebraic_equivalence(self) -> None:
        rng = random.Random(42)
        h_size, inter = 16, 32
        w_gate = [[rng.gauss(0, 0.5) for _ in range(h_size)] for _ in range(inter)]
        w_up = [[rng.gauss(0, 0.5) for _ in range(h_size)] for _ in range(inter)]
        w_down = [[rng.gauss(0, 0.5) for _ in range(inter)] for _ in range(h_size)]
        x = [rng.gauss(0, 1.0) for _ in range(h_size)]
        scales = [0.25 + 0.37 * i for i in range(inter)]

        def _mlp(wg: list[list[float]], wu: list[list[float]], wd: list[list[float]]) -> list[float]:
            g = _matvec(wg, x)
            u = _matvec(wu, x)
            hid = [_silu(g[j]) * u[j] for j in range(inter)]
            return _matvec(wd, hid)

        y_ref = _mlp(w_gate, w_up, w_down)
        w_up_s = scale_up_rows_f32(w_up, 0, scales, is_fused_gate_up=False, intermediate_size=inter)
        w_down_s = scale_down_rows_f32(w_down, scales)
        y_scaled = _mlp(w_gate, w_up_s, w_down_s)
        max_abs = max(abs(a - b) for a, b in zip(y_ref, y_scaled))
        self.assertLess(max_abs, 1e-5)

    def test_fused_gate_up_only_scales_up_slice(self) -> None:
        rng = random.Random(43)
        h_size, inter = 16, 32
        w13 = [[rng.gauss(0, 0.5) for _ in range(h_size)] for _ in range(2 * inter)]
        w_gate = w13[:inter]
        w_up = w13[inter:]
        w_down = [[rng.gauss(0, 0.5) for _ in range(inter)] for _ in range(h_size)]
        x = [rng.gauss(0, 1.0) for _ in range(h_size)]
        scales = [0.3 + 0.29 * i for i in range(inter)]

        def _mlp(
            wg: list[list[float]], wu: list[list[float]], wd: list[list[float]]
        ) -> list[float]:
            g = _matvec(wg, x)
            u = _matvec(wu, x)
            hid = [_silu(g[j]) * u[j] for j in range(inter)]
            return _matvec(wd, hid)

        y_ref = _mlp(w_gate, w_up, w_down)
        w13_s = scale_up_rows_f32(w13, 0, scales, is_fused_gate_up=True, intermediate_size=inter)
        # Gate slice [0..I) must be bit-identical.
        self.assertEqual(w13_s[:inter], w13[:inter])
        self.assertNotEqual(w13_s[inter:], w13[inter:])
        w_down_s = scale_down_rows_f32(w_down, scales)
        y_scaled = _mlp(w13_s[:inter], w13_s[inter:], w_down_s)
        max_abs = max(abs(a - b) for a, b in zip(y_ref, y_scaled))
        self.assertLess(max_abs, 1e-5)

    def test_strict_clamp_under_extreme_spikes(self) -> None:
        rng = random.Random(7)
        inter = 128
        imat = [1.0] * inter
        imat[0] = 1e8
        imat[1] = 1e-12
        imat[64] = 1e8
        imat[65] = 1e-12
        rows = []
        for _ in range(16):
            row = [rng.gauss(0, 1.0) for _ in range(inter)]
            row[0] = rng.gauss(0, 1e-6)
            row[64] = rng.gauss(0, 1e-6)
            row[1] = rng.gauss(0, 100.0)
            row[65] = rng.gauss(0, 100.0)
            rows.append(row)
        plan = compute_dual_awq_scales(imat, rows, group_size=64, down_bits=3, rco_iters=1)
        self.assertEqual(len(plan.scales), inter)
        for s in plan.scales:
            self.assertGreaterEqual(s, DUAL_AWQ_CLAMP_MIN)
            self.assertLessEqual(s, DUAL_AWQ_CLAMP_MAX)
        self.assertEqual(DUAL_AWQ_CLAMP_MIN, 0.125)
        self.assertEqual(DUAL_AWQ_CLAMP_MAX, 8.0)

    def test_imatrix_rescaling_prevents_double_weighting(self) -> None:
        imat = [100.0, 1.0, 4.0]
        scales = [2.0, 0.5, 1.0]
        adjusted = adjust_down_imatrix_for_awq(imat, scales)
        self.assertAlmostEqual(adjusted[0], 25.0)
        self.assertAlmostEqual(adjusted[1], 4.0)
        self.assertAlmostEqual(adjusted[2], 4.0)
        for w, s, a in zip(imat, scales, adjusted):
            self.assertAlmostEqual(a * s * s, w)

    def test_hc_exclusion_guard(self) -> None:
        for name in (
            "layers.0.attn_hc.in_mix_dn.weight",
            "layers.0.mlp_hc.blk_inj",
            "hc_mixer.layers.0.weight",
            "layers.0.hyper_connection_mixer.weight",
            "model.layers.0.attn_hc.up_proj",
        ):
            self.assertTrue(is_dual_awq_excluded_tensor(name), name)
        self.assertFalse(is_dual_awq_excluded_tensor("layers.0.mlp.up_proj.weight"))
        shapes = {
            "layers.0.attn_hc.up_proj": (128, 64),
            "layers.0.attn_hc.down_proj": (64, 128),
            "layers.0.mlp.up_proj.weight": (128, 64),
            "layers.0.mlp.down_proj.weight": (64, 128),
            "layers.0.mlp.experts.2.w13": (256, 64),
            "layers.0.mlp.experts.2.w2": (64, 128),
            "layers.0.mlp.shared_expert.up_proj": (128, 64),
            "layers.0.mlp.shared_expert.down_proj": (64, 128),
        }
        pairs = discover_dual_awq_pairs(shapes)
        names = {(p.up_name, p.down_name) for p in pairs}
        self.assertNotIn(
            ("layers.0.attn_hc.up_proj", "layers.0.attn_hc.down_proj"), names
        )
        self.assertIn(("layers.0.mlp.up_proj.weight", "layers.0.mlp.down_proj.weight"), names)
        fused = [p for p in pairs if p.is_fused_gate_up]
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].intermediate_size, 128)
        self.assertEqual(fused[0].expert, 2)
        self.assertEqual(fused[0].layer, 0)

    def test_monotonic_spiked_swiglu_output_mse(self) -> None:
        rng = random.Random(7)
        inter, h_size = 128, 32
        imat = [1.0] * inter
        imat[0] = 400.0
        imat[64] = 400.0
        imat[1] = 100.0
        imat[65] = 100.0
        rows: list[list[float]] = []
        for _ in range(h_size):
            row = [rng.gauss(0, 1.0) for _ in range(inter)]
            row[0] = rng.gauss(0, 0.05)
            row[64] = rng.gauss(0, 0.05)
            row[1] = rng.gauss(0, 0.1)
            row[65] = rng.gauss(0, 0.1)
            rows.append(row)

        plan = compute_dual_awq_scales(imat, rows, group_size=64, down_bits=3, rco_iters=1)
        self.assertTrue(plan.applied)
        self.assertLess(plan.best_wmse, plan.base_wmse * (1.0 - 1e-6))

        def _out_mse(scales: list[float], weighted: bool) -> float:
            tot = 0.0
            n = 0
            for row in rows:
                scaled = [row[j] * scales[j] for j in range(inter)]
                for g0 in range(0, inter, 64):
                    grp = scaled[g0 : g0 + 64]
                    gw = (
                        [imat[j] / (scales[j] * scales[j]) for j in range(g0, g0 + 64)]
                        if weighted
                        else None
                    )
                    s_v, b_v, codes, _ = quantize_group_rco(grp, 3, iters=3, weights=gw)
                    for jj in range(64):
                        j = g0 + jj
                        err = ((b_v + codes[jj] * s_v) - scaled[j]) / scales[j]
                        tot += imat[j] * err * err
                        n += 1
            return tot / n

        ones = [1.0] * inter
        mse_unweighted = _out_mse(ones, False)
        mse_weighted = _out_mse(ones, True)
        mse_dual = _out_mse(list(plan.scales), True)
        self.assertLess(mse_dual, mse_weighted)
        self.assertLess(mse_weighted, mse_unweighted)

    def test_exact_native_python_score_asymmetric_multigroup_spike(self) -> None:
        # Spike in Group 0 ONLY (groups 1..7 flat): group weight sums S_g vary
        # across groups, which is exactly where the old multi-group
        # `mean_mse * global_mean_w` rescaling broke monotonicity.
        rng = random.Random(11)
        inter, group_size = 512, 64
        imat = [1.0] * inter
        imat[0] = 400.0
        imat[1] = 100.0
        rows: list[list[float]] = []
        for _ in range(8):
            row = [rng.gauss(0, 1.0) for _ in range(inter)]
            row[0] = rng.gauss(0, 0.05)
            row[1] = rng.gauss(0, 0.1)
            rows.append(row)

        plan = compute_dual_awq_scales(imat, rows, group_size=group_size, down_bits=3, rco_iters=1)
        self.assertTrue(plan.applied)
        ones = [1.0] * inter

        native_available = False
        for scales in (ones, list(plan.scales)):
            for use_rco in (True, False):
                py_score = _score_scales_python(
                    rows, scales, imat,
                    down_bits=3, group_size=group_size, use_rco=use_rco, rco_iters=1,
                )
                native_score = _score_scales_native(
                    rows, scales, imat,
                    down_bits=3, group_size=group_size, use_rco=use_rco, rco_iters=1,
                )
                if native_score is None:
                    continue
                native_available = True
                self.assertLess(abs(native_score - py_score), 1e-5)

        # Independent true output-space WMSE (dequantize codes, unscale by
        # s_j, weight by the ORIGINAL imatrix) must not regress under the
        # adopted scales. Rows match the scorer's sample: all 8 on the native
        # path, first 4 on the pure-Python fallback path.
        scorer_rows = rows if native_available else rows[:4]

        def _true_wmse(scales: list[float]) -> float:
            adj = adjust_down_imatrix_for_awq(imat, scales)
            tot = 0.0
            n = 0
            for row in scorer_rows:
                scaled = [row[j] * scales[j] for j in range(inter)]
                for g0 in range(0, inter, group_size):
                    grp = scaled[g0 : g0 + group_size]
                    gw = adj[g0 : g0 + group_size]
                    s_v, b_v, codes, _ = quantize_group_rco(grp, 3, iters=1, weights=gw)
                    for jj in range(group_size):
                        j = g0 + jj
                        err = ((b_v + codes[jj] * s_v) - scaled[j]) / scales[j]
                        tot += imat[j] * err * err
                        n += 1
            return tot / n

        self.assertLessEqual(_true_wmse(list(plan.scales)), _true_wmse(ones))


class TestDualAwqEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _write_config(self, root: pathlib.Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_text(
            json.dumps({"model_type": "hy4"}), encoding="utf-8"
        )

    def test_dual_awq_requires_imatrix(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            gsq_convert(
                self.tmp / "missing",
                self.tmp / "out.amf",
                dual_awq=True,
            )
        self.assertEqual(str(ctx.exception), "dual_awq=True requires imatrix_path")

    def test_invalid_clamp_rejected(self) -> None:
        im_p = self.tmp / "im.json"
        im_p.write_text(json.dumps({"layers.0.mlp.down_proj": [1.0] * 4}), encoding="utf-8")
        for bad in ((0.0, 8.0), (0.5, 0.5), (2.0, 8.0)):
            with self.assertRaises(ValueError):
                gsq_convert(
                    self.tmp / "missing",
                    self.tmp / "out.amf",
                    imatrix_path=im_p,
                    dual_awq=True,
                    dual_awq_clamp=bad,  # type: ignore[arg-type]
                )

    def _write_binary_dat_imatrix(
        self, path: pathlib.Path, entries: list[tuple[str, int, tuple[float, ...]]]
    ) -> None:
        parts = [struct.pack("<i", len(entries))]
        for name, ncall, vals in entries:
            name_b = name.encode("utf-8")
            parts.append(struct.pack("<i", len(name_b)) + name_b)
            parts.append(struct.pack("<2i", ncall, len(vals)) + struct.pack(f"<{len(vals)}f", *vals))
        path.write_bytes(b"".join(parts))

    def test_binary_dat_header_collision_91_and_123(self) -> None:
        # n_entries=91 -> 0x5B ('[') and 123 -> 0x7B ('{') collide with JSON
        # openers on the first byte; the NUL-guard must route them to `.dat`.
        for n_entries in (91, 123):
            entries = [
                (
                    f"layers.0.mlp.experts.{i}.down_proj.weight",
                    i + 1,
                    (10.0 * (i + 1), 2.0),
                )
                for i in range(n_entries)
            ]
            dat_p = self.tmp / f"im_{n_entries}.dat"
            self._write_binary_dat_imatrix(dat_p, entries)
            self.assertEqual(dat_p.read_bytes()[:1], b"[" if n_entries == 91 else b"{")
            out = parse_gguf_imatrix(dat_p)
            self.assertEqual(len(out), n_entries)
            last_key = next(k for k in out if f"experts.{n_entries - 1}." in k)
            # Values are pooled by ncall: (ncall * 10*ncall) / ncall**2 == 10.
            self.assertAlmostEqual(out[last_key][0], 10.0, places=5)

    def test_dat_expert_ncall_counts(self) -> None:
        dat_p = self.tmp / "im_counts.dat"
        entries = [
            ("layers.0.mlp.experts.0.down_proj.weight", 100, (1.0, 1.0)),
            ("layers.0.mlp.experts.1.down_proj.weight", 1, (1.0, 1.0)),
            ("layers.0.mlp.experts.2.down_proj.weight", 50, (1.0, 1.0)),
            ("layers.1.mlp.experts.0.down_proj.weight", 7, (1.0, 1.0)),
            ("layers.0.mlp.down_proj.weight", 999, (1.0, 1.0)),
        ]
        self._write_binary_dat_imatrix(dat_p, entries)
        counts = _dat_imatrix_expert_ncall_counts(dat_p)
        self.assertEqual(
            counts,
            {(0, 0): 100.0, (0, 1): 1.0, (0, 2): 50.0, (1, 0): 7.0},
        )

    def test_cli_pack_dual_awq_requires_imatrix_upfront(self) -> None:
        ckpt = self.tmp / "cli_ckpt"
        self._write_config(ckpt)
        with self.assertRaises(SystemExit) as ctx:
            cli_main(
                [
                    "pack-amf",
                    "--input",
                    str(ckpt),
                    "--output",
                    str(self.tmp / "cli_out.amf"),
                    "--dual-awq",
                ]
            )
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertFalse((self.tmp / "cli_out.amf").exists())

    def test_float_up_quantized_down_end_to_end(self) -> None:
        # H=96 keeps up_proj (cols=96) pinned float while down_proj (cols=128)
        # quantizes: exercises the scaled float-passthrough write path.
        rng = random.Random(99)
        ckpt = self.tmp / "ckpt_float_up"
        self._write_config(ckpt)
        hidden, inter = 96, 512
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        _, b = _bf16_tensor(rng, 16, hidden, 0.5)
        tensors["model.embed_tokens.weight"] = ("BF16", (16, hidden), b)
        tensors["model.layers.0.input_layernorm.weight"] = (
            "BF16",
            (hidden,),
            _f32_to_bf16_bytes([1.0] * hidden),
        )
        tensors["model.layers.0.post_attention_layernorm.weight"] = (
            "BF16",
            (hidden,),
            _f32_to_bf16_bytes([1.0] * hidden),
        )

        up_vals, up_b = _bf16_tensor(rng, inter, hidden, 1.0)
        # Spike channels: tiny up rows for high-activation channels 0/1.
        for r in (0, 1):
            up_vals[r] = [v * 0.05 for v in up_vals[r]]
        up_b = _f32_to_bf16_bytes([v for row in up_vals for v in row])
        tensors["model.layers.0.mlp.up_proj.weight"] = ("BF16", (inter, hidden), up_b)

        down_vals, _ = _bf16_tensor(rng, hidden, inter, 1.0)
        for row in down_vals:
            row[0] *= 0.05
            row[1] *= 0.1
        down_b = _f32_to_bf16_bytes([v for row in down_vals for v in row])
        tensors["model.layers.0.mlp.down_proj.weight"] = ("BF16", (hidden, inter), down_b)
        _write_safetensors(ckpt / "model.safetensors", tensors)

        down_im = [1.0] * inter
        down_im[0] = 400.0
        down_im[1] = 100.0
        im_p = self.tmp / "im_float.json"
        im_p.write_text(
            json.dumps(
                {
                    "layers.0.mlp.down_proj": down_im,
                    "layers.0.mlp.up_proj": [1.0] * hidden,
                }
            ),
            encoding="utf-8",
        )
        out_amf = self.tmp / "float_up.amf"
        manifest_p = self.tmp / "float_up_manifest.json"
        # Pinned-float up/embed/norms dominate bpw; target sits just above the
        # achievable floor so the dense down unit is quantized (q2/q3/q4).
        rep = gsq_convert(
            ckpt,
            out_amf,
            target_bits=10.0,
            group_size=64,
            sample_rows=8,
            imatrix_path=im_p,
            dual_awq=True,
            manifest_path=manifest_p,
        )
        self.assertTrue(rep.dual_awq)
        self.assertGreaterEqual(rep.dual_awq_pairs, 1)
        self.assertGreaterEqual(rep.dual_awq_scaled_pairs, 1)
        manifest = rep.to_manifest_dict()
        self.assertTrue(manifest["dual_awq"])
        self.assertEqual(manifest["dual_awq_clamp"], [0.125, 8.0])
        self.assertTrue(manifest_p.is_file())

        by_name = {m.name: m for m in rep.metas}
        up_meta = by_name.get("layers.0.mlp.up_proj.weight") or by_name["layers.0.mlp.up_proj"]
        down_meta = by_name.get("layers.0.mlp.down_proj") or by_name["layers.0.mlp.down_proj.weight"]
        self.assertIn(up_meta.dtype, (DType.BF16, DType.F16))
        self.assertIn(down_meta.dtype, (DType.Q2_AFFINE, DType.Q3_AFFINE, DType.Q4_AFFINE))

        with AmfReader(out_amf) as rdr:
            self.assertEqual(len(rdr.entries), len(rep.metas))
            up_rows = rdr.read_rows_f32(up_meta, list(range(inter)))
        # Row 0 must have been scaled by a constant in [0.125, 8.0]: the ratio
        # orig_scaled_row / amf_row is (approximately) constant across columns.
        ratios = [
            a / b
            for a, b in zip(up_vals[0], up_rows[0])
            if abs(b) > 1e-6 and abs(a) > 1e-6
        ]
        self.assertTrue(ratios)
        med = sorted(ratios)[len(ratios) // 2]
        self.assertGreaterEqual(med, 0.125 * 0.9)
        self.assertLessEqual(med, 8.0 * 1.1)
        spread = max(ratios) - min(ratios)
        self.assertLess(spread, 0.05 * max(1.0, abs(med)))

    def test_uniform_moe_q3_end_to_end(self) -> None:
        rng = random.Random(123)
        ckpt = self.tmp / "ckpt_moe"
        self._write_config(ckpt)
        hidden, inter = 64, 128
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        _, b = _bf16_tensor(rng, 16, hidden, 0.5)
        tensors["model.embed_tokens.weight"] = ("BF16", (16, hidden), b)
        tensors["model.layers.0.input_layernorm.weight"] = (
            "BF16",
            (hidden,),
            _f32_to_bf16_bytes([1.0] * hidden),
        )
        tensors["model.layers.0.post_attention_layernorm.weight"] = (
            "BF16",
            (hidden,),
            _f32_to_bf16_bytes([1.0] * hidden),
        )
        _, b = _bf16_tensor(rng, hidden, hidden, 0.2)
        tensors["model.layers.0.self_attn.q_proj.weight"] = ("BF16", (hidden, hidden), b)
        imatrix: dict[str, list[float]] = {"layers.0.mlp.up_proj": [1.0] * hidden}
        for e_idx in range(4):
            _, b = _bf16_tensor(rng, inter, hidden, 0.5)
            tensors[f"model.layers.0.mlp.experts.{e_idx}.gate_proj.weight"] = (
                "BF16",
                (inter, hidden),
                b,
            )
            up_vals, _b2 = _bf16_tensor(rng, inter, hidden, 1.0)
            for r in (0, 1):
                up_vals[r] = [v * 0.05 for v in up_vals[r]]
            tensors[f"model.layers.0.mlp.experts.{e_idx}.up_proj.weight"] = (
                "BF16",
                (inter, hidden),
                _f32_to_bf16_bytes([v for row in up_vals for v in row]),
            )
            down_vals, _b3 = _bf16_tensor(rng, hidden, inter, 1.0)
            for row in down_vals:
                row[0] *= 0.05
                row[1] *= 0.1
            tensors[f"model.layers.0.mlp.experts.{e_idx}.down_proj.weight"] = (
                "BF16",
                (hidden, inter),
                _f32_to_bf16_bytes([v for row in down_vals for v in row]),
            )
            down_im = [1.0] * inter
            down_im[0] = 400.0
            down_im[1] = 100.0
            imatrix[f"layers.0.mlp.experts.{e_idx}.down_proj"] = down_im
        _write_safetensors(ckpt / "model.safetensors", tensors)
        im_p = self.tmp / "im_moe.json"
        im_p.write_text(json.dumps(imatrix), encoding="utf-8")

        out_amf = self.tmp / "moe_q3.amf"
        rep = gsq_convert(
            ckpt,
            out_amf,
            target_bits=3.75,
            group_size=64,
            sample_rows=8,
            imatrix_path=im_p,
            dual_awq=True,
            uniform_moe_bits=3,
        )
        self.assertTrue(rep.dual_awq)
        self.assertGreaterEqual(rep.dual_awq_pairs, 4)
        self.assertGreaterEqual(rep.dual_awq_scaled_pairs, 1)
        by_name = {m.name: m for m in rep.metas}
        for e_idx in range(4):
            down_meta = by_name.get(f"layers.0.mlp.experts.{e_idx}.down_proj") or by_name[
                f"layers.0.mlp.experts.{e_idx}.down_proj.weight"
            ]
            self.assertEqual(down_meta.dtype, DType.Q3_AFFINE, down_meta.name)
            self.assertEqual(down_meta.group_size, 64)
        with AmfReader(out_amf) as rdr:
            self.assertEqual(len(rdr.entries), len(rep.metas))

    def test_f16_safetensors_dual_awq_memoryview_widening(self) -> None:
        """Exercises F16 memoryview widening in `_widen_raw_float_batch_to_f32` + vDSP scaling."""
        rng = random.Random(20261211)
        hidden = 64
        inter = 128
        ckpt = self.tmp / "ckpt_f16"
        ckpt.mkdir()
        (ckpt / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3",
                    "hidden_size": hidden,
                    "intermediate_size": inter,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "vocab_size": 64,
                }
            ),
            encoding="utf-8",
        )
        f16_vals = lambda r, c, scale: struct.pack(
            f"<{r * c}e", *(rng.uniform(-scale, scale) for _ in range(r * c))
        )
        up_rows = [[rng.uniform(-1.0, 1.0) * (0.05 if ri in (0, 1) else 1.0) for _ in range(hidden)] for ri in range(inter)]
        down_rows = [[rng.uniform(-1.0, 1.0) * (0.05 if ci == 0 else (0.1 if ci == 1 else 1.0)) for ci in range(inter)] for _ in range(hidden)]
        tensors = {
            "model.embed_tokens.weight": ("F16", (64, hidden), f16_vals(64, hidden, 0.2)),
            "model.layers.0.input_layernorm.weight": ("F16", (hidden,), struct.pack(f"<{hidden}e", *([1.0] * hidden))),
            "model.layers.0.post_attention_layernorm.weight": ("F16", (hidden,), struct.pack(f"<{hidden}e", *([1.0] * hidden))),
            "model.layers.0.self_attn.q_proj.weight": ("F16", (hidden, hidden), f16_vals(hidden, hidden, 0.2)),
            "model.layers.0.mlp.gate_proj.weight": ("F16", (inter, hidden), f16_vals(inter, hidden, 0.5)),
            "model.layers.0.mlp.up_proj.weight": ("F16", (inter, hidden), struct.pack(f"<{inter * hidden}e", *(v for row in up_rows for v in row))),
            "model.layers.0.mlp.down_proj.weight": ("F16", (hidden, inter), struct.pack(f"<{hidden * inter}e", *(v for row in down_rows for v in row))),
        }
        _write_safetensors(ckpt / "model.safetensors", tensors)
        down_im = [1.0] * inter
        down_im[0] = 400.0
        down_im[1] = 100.0
        im_p = self.tmp / "im_f16.json"
        im_p.write_text(json.dumps({"layers.0.mlp.down_proj": down_im, "layers.0.mlp.up_proj": [1.0] * hidden}), encoding="utf-8")

        out_amf = self.tmp / "f16_dual_awq.amf"
        rep = gsq_convert(
            ckpt,
            out_amf,
            target_bits=3.55,
            min_bits=3,
            quant_ceiling_bits=3,
            group_size=64,
            sample_rows=8,
            imatrix_path=im_p,
            dual_awq=True,
            workers=2,
        )
        self.assertTrue(rep.dual_awq)
        self.assertEqual(rep.dual_awq_pairs, 1)
        self.assertEqual(rep.dual_awq_scaled_pairs, 1)
        with AmfReader(out_amf) as rdr:
            self.assertEqual(len(rdr.entries), len(rep.metas))
            for ent in rdr.entries:
                _ = rdr.read_blob(ent, verify_crc=True)


class TestExportCalibCorpus(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_export_function_and_cli(self) -> None:
        out_p = self.tmp / "corpus.jsonl"
        count = export_calibration_corpus_jsonl(out_p, max_prompts=5)
        self.assertEqual(count, 5)
        lines = [ln for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 5)
        first = json.loads(lines[0])
        for key in ("prompt_id", "language", "mode", "title", "prompt", "corpus_version"):
            self.assertIn(key, first)
        self.assertEqual(first["corpus_version"], CORPUS_VERSION)
        self.assertEqual(CORPUS_VERSION, "w31-multilang-v1")

        cli_out = self.tmp / "corpus_cli.jsonl"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "export-calib-corpus",
                    "--output",
                    str(cli_out),
                    "--max-prompts",
                    "3",
                ]
            )
        self.assertEqual(rc, 0)
        cli_lines = [
            ln for ln in cli_out.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        self.assertEqual(len(cli_lines), 3)
        self.assertIn("exported 3 coding calibration prompts", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
