"""Tests for M9.26 Stage 3B (ADR-0035, #39 Spike S11 + #33 Hessian GPTQ).

Covers the AMHES001 Hessian wire format, canonical Hessian key resolution,
correlated-synthetic GPTQ/SignRound loss reduction vs RCO, Dual-AWQ Hessian
scaling invariance, end-to-end gsq_convert Hessian modes, and M4 timing.
"""

from __future__ import annotations

import array
import json
import math
import pathlib
import random
import struct
import tempfile
import time
import unittest
import zlib

from aminfer_tools.amf import AmfReader, pack_mlx_affine_3bit, pack_mlx_affine_4bit
from aminfer_tools.cli import main as cli_main
from aminfer_tools.gsq_rco import gsq_convert
from aminfer_tools.spike_s11_rounding import (
    HESSIAN_MAGIC,
    HESSIAN_VERSION,
    ROUNDING_MODES,
    HessianEntry,
    _greedy_refine_accel,
    _load_accelerate,
    _pack_codes_bytes,
    _unpack_codes_bytes,
    compute_gptq_hinv_cholesky,
    compute_hessian_output_loss,
    dequantize_qp_to_f32,
    expand_upper_to_sym_f32,
    parse_hessian_file,
    quantize_matrix_gptq,
    quantize_matrix_signround,
    resolve_hessian_entry,
    scale_hessian_for_awq,
    write_hessian_file,
)


def _entry(name: str, dim: int, ncall: int = 10, fill: float = 1.0) -> HessianEntry:
    return HessianEntry(
        name=name,
        dim=dim,
        ncall=ncall,
        upper_tri=array.array("f", [fill] * (dim * (dim + 1) // 2)),
    )


def _correlated_upper(rng: random.Random, k: int, n_samples: int, neighbor: float = 0.9) -> list[float]:
    xs: list[list[float]] = []
    for _ in range(n_samples):
        z = [rng.gauss(0.0, 1.0) for _ in range(k + 1)]
        xs.append([z[j] + neighbor * z[j + 1] for j in range(k)])
    return [
        math.fsum(x[i] * x[j] for x in xs) / n_samples
        for i in range(k)
        for j in range(i, k)
    ]


def _hessian_f32(rng: random.Random, k: int, n_samples: int = 128) -> array.array:
    upper = _correlated_upper(rng, k, n_samples)
    return expand_upper_to_sym_f32(HessianEntry("test.weight", k, n_samples, array.array("f", upper)))


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header: dict[str, object] = {}
    payloads: list[bytes] = []
    cursor = 0
    for name in sorted(tensors):
        dtype_str, shape, raw = tensors[name]
        header[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [cursor, cursor + len(raw)]}
        payloads.append(raw)
        cursor += len(raw)
    hdr = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"".join(payloads))


def _f32_to_bf16_bytes(vals: list[float]) -> bytes:
    f32_buf = struct.pack(f"<{len(vals)}f", *vals)
    out = bytearray(len(vals) * 2)
    out[0::2] = f32_buf[2::4]
    out[1::2] = f32_buf[3::4]
    return bytes(out)


def _bf16_tensor(rng: random.Random, rows: int, cols: int, scale: float = 0.4):
    vals = [rng.gauss(0.0, scale) for _ in range(rows * cols)]
    return ("BF16", (rows, cols), _f32_to_bf16_bytes(vals))


class TestHessianFileIO(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_round_trip(self) -> None:
        e1 = _entry("layers.0.mlp.gate_proj.weight", 4, ncall=123)
        e2 = _entry("layers.1.ffn_down_exps", 3, ncall=7, fill=2.5)
        p = self.tmp / "h.ahes"
        write_hessian_file(p, {"a": e1, "b": e2})
        raw = p.read_bytes()
        magic, version, n_entries, reserved, crc = struct.unpack_from("<8sIIII", raw, 0)
        self.assertEqual(magic, HESSIAN_MAGIC)
        self.assertEqual(version, HESSIAN_VERSION)
        self.assertEqual(n_entries, 2)
        self.assertEqual(reserved, 0)
        self.assertEqual(crc, zlib.crc32(raw[24:]) & 0xFFFFFFFF)
        parsed = parse_hessian_file(p)
        self.assertEqual(set(parsed), {e1.name, e2.name})
        self.assertEqual(parsed[e1.name].dim, 4)
        self.assertEqual(parsed[e1.name].ncall, 123)
        self.assertEqual(list(parsed[e1.name].upper_tri), list(e1.upper_tri))
        self.assertEqual(list(parsed[e2.name].upper_tri), list(e2.upper_tri))

    def test_crc_corruption_rejected(self) -> None:
        p = self.tmp / "h.ahes"
        write_hessian_file(p, [_entry("layers.0.x.weight", 4)])
        raw = bytearray(p.read_bytes())
        raw[-1] ^= 0xFF
        p.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            parse_hessian_file(p)

    def test_bad_magic_and_version_rejected(self) -> None:
        p = self.tmp / "h.ahes"
        write_hessian_file(p, [_entry("layers.0.x.weight", 4)])
        good = p.read_bytes()
        bad_magic = bytearray(good)
        bad_magic[0:8] = b"XXXXXXXX"
        p.write_bytes(bytes(bad_magic))
        with self.assertRaises(ValueError):
            parse_hessian_file(p)
        bad_ver = bytearray(good)
        struct.pack_into("<I", bad_ver, 8, 99)
        p.write_bytes(bytes(bad_ver))
        with self.assertRaises(ValueError):
            parse_hessian_file(p)

    def test_negative_diagonal_rejected_by_parser(self) -> None:
        # dim=2 upper = [(0,0)=-1, (0,1)=0, (1,1)=1], hand-built with valid CRC.
        name_b = b"x.weight"
        payload = (
            struct.pack("<I", len(name_b)) + name_b
            + struct.pack("<IQ", 2, 5)
            + struct.pack("<3f", -1.0, 0.0, 1.0)
        )
        header = struct.pack(
            "<8sIIII", HESSIAN_MAGIC, HESSIAN_VERSION, 1, 0, zlib.crc32(payload) & 0xFFFFFFFF
        )
        p = self.tmp / "neg.ahes"
        p.write_bytes(header + payload)
        with self.assertRaises(ValueError):
            parse_hessian_file(p)

    def test_off_diagonal_nonfinite_rejected_by_parser(self) -> None:
        # dim=2 upper = [(0,0)=1, (0,1)=NaN/Inf, (1,1)=1], hand-built with valid CRC.
        for tag, bad in (("nan", float("nan")), ("inf", float("inf"))):
            name_b = b"x.weight"
            payload = (
                struct.pack("<I", len(name_b)) + name_b
                + struct.pack("<IQ", 2, 5)
                + struct.pack("<3f", 1.0, bad, 1.0)
            )
            header = struct.pack(
                "<8sIIII", HESSIAN_MAGIC, HESSIAN_VERSION, 1, 0, zlib.crc32(payload) & 0xFFFFFFFF
            )
            p = self.tmp / f"offdiag_{tag}.ahes"
            p.write_bytes(header + payload)
            with self.assertRaises(ValueError, msg=tag):
                parse_hessian_file(p)
            # The writer must reject non-finite off-diagonal entries too.
            bad_entry = HessianEntry(
                "x.weight", 2, 5, array.array("f", [1.0, bad, 1.0])
            )
            with self.assertRaises(ValueError, msg=tag):
                write_hessian_file(self.tmp / f"offdiag_{tag}_w.ahes", [bad_entry])


class TestResolveHessianEntry(unittest.TestCase):
    def setUp(self) -> None:
        self.gate_up = _entry("layers.0.ffn_gate_up_exps.weight", 128)
        self.down = _entry("layers.0.ffn_down_exps.weight", 64)
        self.q1 = _entry("layers.1.self_attn.q_proj.weight", 96)
        self.q2 = _entry("layers.2.linear_attn.q_proj.weight", 96)
        self.gate3 = _entry("layers.3.mlp.gate_proj.weight", 128)
        self.hc = _entry("layers.0.attn_hc.up_proj.weight", 128)
        self.lin_o = _entry("layers.2.linear_attn.o_proj.weight", 128)
        self.self_o = _entry("layers.1.self_attn.o_proj.weight", 96)
        self.m = {
            e.name: e
            for e in (
                self.gate_up, self.down, self.q1, self.q2, self.gate3, self.hc,
                self.lin_o, self.self_o,
            )
        }

    def test_exact_with_and_without_weight_and_model_prefix(self) -> None:
        self.assertIs(resolve_hessian_entry(self.m, "layers.0.ffn_gate_up_exps.weight", 128), self.gate_up)
        self.assertIs(resolve_hessian_entry(self.m, "layers.0.ffn_gate_up_exps", 128), self.gate_up)
        self.assertIs(resolve_hessian_entry(self.m, "model.layers.0.ffn_gate_up_exps.weight", 128), self.gate_up)
        self.assertIs(resolve_hessian_entry(self.m, "model.layers.0.ffn_gate_up_exps", 128), self.gate_up)

    def test_moe_and_shared_aliases(self) -> None:
        for leaf in ("gate_proj", "up_proj", "w13", "gate_up_proj"):
            got = resolve_hessian_entry(self.m, f"layers.0.mlp.experts.7.{leaf}.weight", 128)
            self.assertIs(got, self.gate_up, leaf)
        for leaf in ("down_proj", "w2"):
            got = resolve_hessian_entry(self.m, f"model.layers.0.mlp.experts.3.{leaf}.weight", 64)
            self.assertIs(got, self.down, leaf)
        self.assertIs(
            resolve_hessian_entry(self.m, "layers.0.mlp.shared_expert.up_proj.weight", 128), self.gate_up
        )
        self.assertIs(
            resolve_hessian_entry(self.m, "layers.0.mlp.shared_expert.gate_proj.weight", 128), self.gate_up
        )
        self.assertIs(resolve_hessian_entry(self.m, "layers.0.mlp.gate", 128), self.gate_up)

    def test_dense_and_attention_aliases(self) -> None:
        for leaf in ("up_proj", "gate_up_proj", "w13"):
            self.assertIs(
                resolve_hessian_entry(self.m, f"layers.3.mlp.{leaf}.weight", 128), self.gate3, leaf
            )
        for leaf in ("k_proj", "v_proj", "q_gate_proj"):
            self.assertIs(
                resolve_hessian_entry(self.m, f"layers.1.self_attn.{leaf}.weight", 96), self.q1, leaf
            )
        for leaf in (
            "k_proj", "v_proj", "g_proj", "a_proj", "b_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
        ):
            self.assertIs(
                resolve_hessian_entry(self.m, f"layers.2.linear_attn.{leaf}.weight", 96), self.q2, leaf
            )
        # GDN/linear-attn `out_proj` resolves via the canonical `o_proj` Hessian.
        self.assertIs(
            resolve_hessian_entry(self.m, "layers.2.linear_attn.out_proj.weight", 128), self.lin_o
        )
        self.assertIs(
            resolve_hessian_entry(self.m, "layers.1.self_attn.out_proj.weight", 96), self.self_o
        )

    def test_dimension_mismatch_and_unknown_fall_back(self) -> None:
        self.assertIsNone(resolve_hessian_entry(self.m, "layers.0.mlp.experts.7.gate_proj.weight", 64))
        self.assertIsNone(resolve_hessian_entry(self.m, "layers.9.mlp.down_proj.weight", 64))
        self.assertIsNone(resolve_hessian_entry(self.m, "embed_tokens.weight", 128))

    def test_hc_excluded(self) -> None:
        for name in (
            "layers.0.attn_hc.up_proj.weight",
            "layers.0.mlp_hc.down_proj.weight",
            "hc_mixer.weight",
            "layers.0.hyper_connection_mixer.weight",
        ):
            self.assertIsNone(resolve_hessian_entry(self.m, name, 128), name)


class TestExpandAndAwqScaling(unittest.TestCase):
    def test_expand_upper_symmetric(self) -> None:
        entry = HessianEntry("x", 3, 9, array.array("f", [2.0, 0.5, -1.0, 3.0, 0.25, 4.0]))
        dense = expand_upper_to_sym_f32(entry)
        expected = [2.0, 0.5, -1.0, 0.5, 3.0, 0.25, -1.0, 0.25, 4.0]
        for got, exp in zip(dense, expected):
            self.assertAlmostEqual(float(got), exp, places=6)

    def test_awq_scaling_and_algebraic_invariance(self) -> None:
        rng = random.Random(11)
        k = 64
        h = _hessian_f32(rng, k, n_samples=96)
        dim = k
        entry_upper: list[float] = []
        for i in range(dim):
            for j in range(i, dim):
                entry_upper.append(float(h[i * dim + j]))
        entry = HessianEntry("layers.0.mlp.down_proj.weight", dim, 96, array.array("f", entry_upper))
        scales = [0.25 + 0.05 * (i % 13) for i in range(dim)]  # in [0.25, 0.85]
        h_scaled = scale_hessian_for_awq(entry, scales)
        h_scaled2 = expand_upper_to_sym_f32(entry, scales)
        for a, b in zip(h_scaled, h_scaled2):
            self.assertAlmostEqual(float(a), float(b), places=6)
        # H'[0,1] = H[0,1] / (s0*s1); H'[1,1] = H[1,1] / s1^2
        self.assertAlmostEqual(float(h_scaled[1]), float(h[1]) / (scales[0] * scales[1]), places=5)
        self.assertAlmostEqual(
            float(h_scaled[dim + 1]), float(h[dim + 1]) / (scales[1] * scales[1]), places=4
        )
        # Algebraic invariance: loss(delta * s, H') == loss(delta, H).
        n_rows = 8
        w_orig = array.array("f", [rng.gauss(0, 0.5) for _ in range(n_rows * dim)])
        w_scaled = array.array(
            "f",
            [float(w_orig[r * dim + j]) * scales[j] for r in range(n_rows) for j in range(dim)],
        )
        _q, _p, _init, _best = quantize_matrix_signround(
            w_scaled, n_rows, dim, 3, 64, h_scaled, iters=0
        )
        what_scaled = dequantize_qp_to_f32(_q, _p, n_rows, dim, 3, 64)
        what_orig = array.array(
            "f",
            [float(what_scaled[r * dim + j]) / scales[j] for r in range(n_rows) for j in range(dim)],
        )
        loss_orig = compute_hessian_output_loss(w_orig, what_orig, h, n_rows, dim)
        loss_scaled = compute_hessian_output_loss(w_scaled, what_scaled, h_scaled, n_rows, dim)
        self.assertAlmostEqual(loss_orig, loss_scaled, delta=max(1e-9, loss_orig * 1e-4))


class TestCodePacking(unittest.TestCase):
    def test_pack_unpack_round_trip_all_bits(self) -> None:
        rng = random.Random(3)
        for bits, total in ((2, 256), (3, 256), (4, 256), (5, 256), (6, 256), (8, 256)):
            qmax = (1 << bits) - 1
            codes = bytes(rng.randint(0, qmax) for _ in range(total))
            packed = _pack_codes_bytes(codes, bits)
            self.assertEqual(_unpack_codes_bytes(packed, bits, total), codes, bits)

    def test_pack_matches_mlx_helpers_3_and_4_bit(self) -> None:
        rng = random.Random(4)
        codes3 = [rng.randint(0, 7) for _ in range(512)]
        self.assertEqual(_pack_codes_bytes(bytes(codes3), 3), pack_mlx_affine_3bit(codes3))
        codes4 = [rng.randint(0, 15) for _ in range(512)]
        self.assertEqual(_pack_codes_bytes(bytes(codes4), 4), pack_mlx_affine_4bit(codes4))


class TestSyntheticRounding(unittest.TestCase):
    def test_hinv_cholesky_inverts_damped_hessian(self) -> None:
        rng = random.Random(21)
        k = 16
        h = _hessian_f32(rng, k, n_samples=256)
        hinv = compute_gptq_hinv_cholesky(h, k, damp_ratio=0.01)
        mean_diag = math.fsum(float(h[i * k + i]) for i in range(k)) / k
        lam = max(1e-6, 0.01 * mean_diag)
        # UTU should approximate inv(H + lam I); check (H+lamI) @ UTU ~= I.
        utu = [
            [math.fsum(float(hinv[t * k + i]) * float(hinv[t * k + j]) for t in range(k)) for j in range(k)]
            for i in range(k)
        ]
        max_err = 0.0
        for i in range(k):
            for j in range(k):
                val = math.fsum(
                    (float(h[i * k + t]) + (lam if i == t else 0.0)) * utu[t][j] for t in range(k)
                )
                max_err = max(max_err, abs(val - (1.0 if i == j else 0.0)))
        self.assertLess(max_err, 1e-3)

    def test_gptq_and_signround_beat_rco_on_correlated_hessian(self) -> None:
        rng = random.Random(1234)
        n_rows, k = 32, 128
        h = _hessian_f32(rng, k, n_samples=256, )
        hinv = compute_gptq_hinv_cholesky(h, k)
        w = array.array("f", [rng.gauss(0.0, 0.5) for _ in range(n_rows * k)])

        q_g, p_g, rco_loss, gptq_loss = quantize_matrix_gptq(w, n_rows, k, 3, 64, h, hinv)
        self.assertLess(gptq_loss, rco_loss)
        self.assertEqual(len(q_g), n_rows * (k * 3 // 8))
        self.assertEqual(len(p_g), n_rows * (k // 64) * 4)
        exact_gptq = compute_hessian_output_loss(
            w, dequantize_qp_to_f32(q_g, p_g, n_rows, k, 3, 64), h, n_rows, k
        )
        self.assertAlmostEqual(exact_gptq, gptq_loss, delta=max(1e-12, gptq_loss * 1e-4))
        self.assertLess(exact_gptq, rco_loss)

        q_s, p_s, init_loss, sr_loss = quantize_matrix_signround(w, n_rows, k, 3, 64, h)
        self.assertAlmostEqual(init_loss, rco_loss, delta=max(1e-12, rco_loss * 1e-4))
        self.assertLess(sr_loss, init_loss)
        exact_sr = compute_hessian_output_loss(
            w, dequantize_qp_to_f32(q_s, p_s, n_rows, k, 3, 64), h, n_rows, k
        )
        self.assertLess(exact_sr, rco_loss)

        q_c, p_c, combo_init, combo_loss = quantize_matrix_signround(
            w, n_rows, k, 3, 64, h, init_q_bytes=q_g, init_p_bytes=p_g
        )
        exact_combo = compute_hessian_output_loss(
            w, dequantize_qp_to_f32(q_c, p_c, n_rows, k, 3, 64), h, n_rows, k
        )
        self.assertLessEqual(combo_loss, min(gptq_loss, rco_loss) * (1.0 + 1e-5))
        self.assertLessEqual(exact_combo, min(exact_gptq, rco_loss) * (1.0 + 1e-4))

    def test_gptq_monotonic_even_for_identity_hessian_4bit(self) -> None:
        rng = random.Random(77)
        n_rows, k = 16, 128
        h = array.array("f", bytes(4 * k * k))
        for i in range(k):
            h[i * k + i] = 1.0
        hinv = compute_gptq_hinv_cholesky(h, k)
        w = array.array("f", [rng.gauss(0.0, 0.5) for _ in range(n_rows * k)])
        _q, _p, rco_loss, gptq_loss = quantize_matrix_gptq(w, n_rows, k, 4, 64, h, hinv)
        self.assertLessEqual(gptq_loss, rco_loss)
        _q2, _p2, init_loss, sr_loss = quantize_matrix_signround(w, n_rows, k, 4, 64, h)
        self.assertLessEqual(sr_loss, init_loss)

    def test_row_slab_chunking_bit_identical(self) -> None:
        # Row-slab chunking (max_slab_rows=4) must reproduce the unchunked
        # (q_bytes, p_bytes) bit-for-bit; losses are the exact row-weighted
        # average of per-slab losses, so they agree to floating-point
        # summation-order rounding only.
        rng = random.Random(2026)
        n_rows, k = 16, 64
        h = _hessian_f32(rng, k, n_samples=128)
        hinv = compute_gptq_hinv_cholesky(h, k)
        w = array.array("f", [rng.gauss(0.0, 0.5) for _ in range(n_rows * k)])

        def _assert_loss_close(got: float, full: float) -> None:
            self.assertAlmostEqual(got, full, delta=max(1e-12, abs(full) * 1e-9))

        q_full, p_full, base_full, gptq_full = quantize_matrix_gptq(w, n_rows, k, 3, 64, h, hinv)
        q_slab, p_slab, base_slab, gptq_slab = quantize_matrix_gptq(
            w, n_rows, k, 3, 64, h, hinv, max_slab_rows=4
        )
        self.assertEqual(q_slab, q_full)
        self.assertEqual(p_slab, p_full)
        _assert_loss_close(base_slab, base_full)
        _assert_loss_close(gptq_slab, gptq_full)

        # SignRound's best-snapshot / batch-flip acceptance is a global
        # decision, so slab-invariance is exact when rows decouple (diagonal
        # Hessian: per-element exact gains are additive and every accepted
        # flip strictly improves its own row).  GPTQ above already covers the
        # correlated-Hessian slab path.
        rng2 = random.Random(2026)
        h_ident = array.array("f", bytes(4 * k * k))
        for i in range(k):
            h_ident[i * k + i] = 1.0
        w2 = array.array("f", [rng2.gauss(0.0, 0.5) for _ in range(n_rows * k)])
        qg2, pg2, _bg2, _gg2 = quantize_matrix_gptq(
            w2, n_rows, k, 3, 64, h_ident, compute_gptq_hinv_cholesky(h_ident, k)
        )

        qs_full, ps_full, init_full, best_full = quantize_matrix_signround(w2, n_rows, k, 3, 64, h_ident)
        qs_slab, ps_slab, init_slab, best_slab = quantize_matrix_signround(
            w2, n_rows, k, 3, 64, h_ident, max_slab_rows=4
        )
        self.assertEqual(qs_slab, qs_full)
        self.assertEqual(ps_slab, ps_full)
        _assert_loss_close(init_slab, init_full)
        _assert_loss_close(best_slab, best_full)

        # GPTQ-initialized SignRound exercises per-slab slicing of init bytes.
        qc_full, pc_full, initc_full, bestc_full = quantize_matrix_signround(
            w2, n_rows, k, 3, 64, h_ident, init_q_bytes=qg2, init_p_bytes=pg2
        )
        qc_slab, pc_slab, initc_slab, bestc_slab = quantize_matrix_signround(
            w2, n_rows, k, 3, 64, h_ident,
            init_q_bytes=qg2, init_p_bytes=pg2, max_slab_rows=4,
        )
        self.assertEqual(qc_slab, qc_full)
        self.assertEqual(pc_slab, pc_full)
        _assert_loss_close(initc_slab, initc_full)
        _assert_loss_close(bestc_slab, bestc_full)


class TestGreedyRefineAccel(unittest.TestCase):
    def test_looser_tau_sweeps_run_and_saturated_code_never_flips(self) -> None:
        # tau=1.0 finds zero flips here (both strong gradients are < s*Hjj);
        # the looser tau=0.25 sweep must still run and flip the normal entry,
        # while the saturated code == qmax entry must never flip upward even
        # though its tau=1.0 gradient is strong.
        accel = _load_accelerate()
        if accel is None:
            self.skipTest("Accelerate unavailable (non-macOS)")
        k = 64
        qmax = 7
        h = array.array("f", bytes(4 * k * k))
        for i in range(k):
            h[i * k + i] = 1.0
        codes = [3.0] * k
        codes[0] = float(qmax)  # saturated; G_0 = -1.5 (flip dir +1, invalid)
        w_vals = [3.0] * k
        w_vals[0] = float(qmax) + 1.5  # what - w = -1.5
        w_vals[1] = 3.75  # code 3, G_1 = -0.75: blocked at tau=1.0, flips at tau=0.25
        w = array.array("f", w_vals)
        codes_f = array.array("f", codes)
        what0 = array.array("f", codes)  # s=1, b=0
        cur_loss = compute_hessian_output_loss(w, what0, h, 1, k)
        loss, refined = _greedy_refine_accel(
            accel, w, h, codes_f, [1.0], [0.0], 1, k, 64, qmax, [1.0] * k, cur_loss
        )
        self.assertEqual(float(refined[0]), float(qmax))
        self.assertEqual(float(refined[1]), 4.0)
        self.assertTrue(all(float(v) == 3.0 for v in refined[2:]))
        self.assertLess(loss, cur_loss)
        expected = compute_hessian_output_loss(w, refined, h, 1, k)
        self.assertAlmostEqual(loss, expected, delta=max(1e-12, abs(expected) * 1e-9))


class TestEndToEndGsqConvert(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)
        self.ckpt = self.tmp / "ckpt"
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_text(json.dumps({"model_type": "hy4"}), encoding="utf-8")
        rng = random.Random(42)
        hidden = 128
        tensors = {
            "model.embed_tokens.weight": _bf16_tensor(rng, 64, hidden, 0.3),
            "model.layers.0.input_layernorm.weight": ("BF16", (hidden,), _f32_to_bf16_bytes([1.0] * hidden)),
            "model.layers.0.post_attention_layernorm.weight": (
                "BF16", (hidden,), _f32_to_bf16_bytes([1.0] * hidden),
            ),
            "model.layers.0.self_attn.q_proj.weight": _bf16_tensor(rng, hidden, hidden, 0.3),
            "model.layers.0.self_attn.k_proj.weight": _bf16_tensor(rng, hidden, hidden, 0.3),
            "model.layers.0.self_attn.v_proj.weight": _bf16_tensor(rng, hidden, hidden, 0.3),
            "model.layers.0.mlp.gate_proj.weight": _bf16_tensor(rng, hidden, hidden, 0.4),
            "model.layers.0.mlp.up_proj.weight": _bf16_tensor(rng, hidden, hidden, 0.4),
            "model.layers.0.mlp.down_proj.weight": _bf16_tensor(rng, hidden, hidden, 0.4),
        }
        _write_safetensors(self.ckpt / "model.safetensors", tensors)
        entries = []
        for idx, name in enumerate((
            "layers.0.self_attn.q_proj.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.down_proj.weight",
        )):
            hrng = random.Random(100 + idx)
            upper = _correlated_upper(hrng, hidden, 64, neighbor=0.8)
            entries.append(HessianEntry(name, hidden, 64, array.array("f", upper)))
        self.hessian_path = self.tmp / "model.ahes"
        write_hessian_file(self.hessian_path, entries)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            gsq_convert(self.ckpt, self.tmp / "x.amf", rounding_mode="gptq")
        self.assertEqual(str(ctx.exception), "rounding_mode != 'rco' requires hessian_path")
        with self.assertRaises(ValueError):
            gsq_convert(
                self.ckpt, self.tmp / "x.amf",
                rounding_mode="bogus", hessian_path=self.hessian_path,
            )
        self.assertEqual(ROUNDING_MODES, ("rco", "gptq", "signround", "gptq+signround"))

    def _run_mode(self, mode: str) -> None:
        out_amf = self.tmp / f"out_{mode}.amf"
        manifest_p = self.tmp / f"manifest_{mode}.json"
        rep = gsq_convert(
            self.ckpt,
            out_amf,
            target_bits=3.75,
            group_size=64,
            sample_rows=8,
            hessian_path=self.hessian_path,
            rounding_mode=mode,
            manifest_path=manifest_p,
        )
        self.assertEqual(rep.rounding_mode, mode)
        self.assertGreater(rep.hessian_tensors_quantized, 0)
        self.assertLess(rep.mean_hessian_loss_ratio, 1.0)
        self.assertLessEqual(rep.mean_hessian_loss_ratio, 1.0)
        manifest = rep.to_manifest_dict()
        self.assertEqual(manifest["rounding_mode"], mode)
        self.assertGreater(int(manifest["hessian_tensors_quantized"]), 0)  # type: ignore[arg-type]
        self.assertLess(float(manifest["mean_hessian_loss_ratio"]), 1.0)  # type: ignore[arg-type]
        on_disk = json.loads(manifest_p.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["rounding_mode"], mode)
        with AmfReader(out_amf) as rdr:
            self.assertEqual(len(rdr.entries), len(rep.metas))
            for ent in rdr.entries:
                _ = rdr.read_blob(ent, verify_crc=True)

    def test_gptq_end_to_end(self) -> None:
        self._run_mode("gptq")

    def test_signround_end_to_end(self) -> None:
        self._run_mode("signround")

    def test_default_rco_unchanged_manifest(self) -> None:
        rep = gsq_convert(
            self.ckpt, self.tmp / "out_rco.amf", target_bits=3.75, group_size=64, sample_rows=8
        )
        self.assertEqual(rep.rounding_mode, "rco")
        self.assertEqual(rep.hessian_tensors_quantized, 0)
        self.assertEqual(rep.mean_hessian_loss_ratio, 1.0)

    def test_cli_gsq_convert_requires_hessian(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            cli_main([
                "gsq-convert",
                "--input", str(self.ckpt),
                "--output", str(self.tmp / "cli.amf"),
                "--rounding-mode", "gptq",
            ])
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertFalse((self.tmp / "cli.amf").exists())

    def test_cli_gsq_convert_gptq(self) -> None:
        rc = cli_main([
            "gsq-convert",
            "--input", str(self.ckpt),
            "--output", str(self.tmp / "cli_gptq.amf"),
            "--rounding-mode", "gptq",
            "--hessian", str(self.hessian_path),
            "--target-bits", "3.75",
            "--sample-rows", "8",
        ])
        self.assertEqual(rc, 0)
        with AmfReader(self.tmp / "cli_gptq.amf") as rdr:
            for ent in rdr.entries:
                _ = rdr.read_blob(ent, verify_crc=True)


def _tridiag_hessian(k: int) -> array.array:
    upper = array.array("f", bytes(4 * (k * (k + 1) // 2)))
    for i in range(k):
        upper[i * k - (i * (i - 1)) // 2] = 1.0
        if i + 1 < k:
            upper[i * k - (i * (i - 1)) // 2 + 1] = 0.5
    return expand_upper_to_sym_f32(HessianEntry("timing.weight", k, 1, upper))


class TestMatrixTiming(unittest.TestCase):
    def test_large_matrix_timing_m4(self) -> None:
        if _load_accelerate() is None:
            self.skipTest("Accelerate unavailable (non-macOS); pure-Python timing not meaningful")
        rng = random.Random(9)
        timings: dict[str, float] = {}
        for (n_rows, k) in ((2048, 512), (512, 2048)):
            h = _tridiag_hessian(k)
            t0 = time.perf_counter()
            hinv = compute_gptq_hinv_cholesky(h, k)
            timings[f"hinv_{n_rows}x{k}"] = time.perf_counter() - t0
            w = array.array("f", [rng.gauss(0.0, 0.3) for _ in range(n_rows * k)])
            t0 = time.perf_counter()
            _q, _p, _r, _g = quantize_matrix_gptq(w, n_rows, k, 3, 64, h, hinv)
            timings[f"gptq_{n_rows}x{k}"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            _q2, _p2, _i, _b = quantize_matrix_signround(w, n_rows, k, 3, 64, h)
            timings[f"signround_{n_rows}x{k}"] = time.perf_counter() - t0
        for name, dt in timings.items():
            print(f"[timing] {name}: {dt * 1000.0:.1f} ms", flush=True)
        # Generous sanity bounds (target: gptq < 40 ms, signround < 150 ms on
        # an idle M4); strict bounds would be flaky under shared CI load.
        self.assertLess(timings["gptq_2048x512"], 30.0)
        self.assertLess(timings["gptq_512x2048"], 30.0)
        self.assertLess(timings["signround_2048x512"], 60.0)
        self.assertLess(timings["signround_512x2048"], 60.0)


if __name__ == "__main__":
    unittest.main()
