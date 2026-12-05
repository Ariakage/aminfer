"""Tests for M9.12 cold-expert media separation (ADR-0030):
`write_amf_streaming` + `split_cold_media` + coldmap manifest semantics."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import struct
import tempfile
import unittest

from aminfer_tools import APPLE_PAGE_SIZE
from aminfer_tools.amf import (
    AmfReader,
    DType,
    TensorKind,
    write_amf,
    write_amf_streaming,
    split_cold_media,
    _crc32,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
AMINFER_BIN = REPO_ROOT / "zig-out" / "bin" / "aminfer"


def _q4_blob_pair(rows: int, cols: int, seed: int) -> tuple[bytes, bytes]:
    """Deterministic fake q4 data+params pair with realistic sizes."""
    import random

    rng = random.Random(seed)
    data = bytes(rng.randbytes(rows * cols // 2))
    params = bytes(rng.randbytes(rows * (cols // 64) * 4))
    return data, params


def _build_moe_amf(path: pathlib.Path, *, n_layers: int = 2, n_experts: int = 4) -> None:
    """Small synthetic MoE .amf: half the experts hot, half cold."""
    records = []
    seed = 0
    for layer in range(n_layers):
        for expert in range(n_experts):
            kind = TensorKind.HOT_EXPERT if expert < n_experts // 2 else TensorKind.COLD_EXPERT
            for proj in ("gate_proj", "up_proj", "down_proj"):
                seed += 1
                data, params = _q4_blob_pair(8, 64, seed)
                records.append(
                    (
                        f"layers.{layer}.mlp.experts.{expert}.{proj}",
                        kind,
                        DType.Q4_AFFINE,
                        4,
                        64,
                        layer,
                        expert,
                        (8, 64),
                        data,
                        params,
                    )
                )
        # a non-expert tensor per layer (stays out of the sidecar)
        records.append(
            (
                f"layers.{layer}.self_attn.q_proj.weight",
                TensorKind.DENSE,
                DType.BF16,
                0,
                0,
                layer,
                0xFFFF,
                (8, 8),
                bytes(8 * 8 * 2),
                b"",
            )
        )
    write_amf(path, "split-test", records)


class TestWriteAmfStreaming(unittest.TestCase):
    def test_streaming_writer_byte_identical_to_write_amf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = pathlib.Path(tmp) / "a.amf"
            b = pathlib.Path(tmp) / "b.amf"
            records = []
            for i in range(4):
                data, params = _q4_blob_pair(8, 64, i + 1)
                records.append(
                    (
                        f"layers.0.mlp.experts.{i}.gate_proj",
                        TensorKind.COLD_EXPERT,
                        DType.Q4_AFFINE,
                        4,
                        64,
                        0,
                        i,
                        (8, 64),
                        data,
                        params,
                    )
                )
            write_amf(a, "cmp", records)
            write_amf_streaming(b, "cmp", records)
            self.assertEqual(
                a.read_bytes(),
                b.read_bytes(),
                "streaming writer must produce byte-identical output to write_amf for identical inputs",
            )

    def test_streaming_writer_large_blob_low_memory(self) -> None:
        """A blob larger than typical RAM chunks must stream; output stays valid."""
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "big.amf"
            big_data = bytes(range(256)) * (32 * 1024)  # 8 MiB data
            params = bytes(4096)
            write_amf_streaming(
                out,
                "big",
                [("layers.0.mlp.experts.0.gate_proj", TensorKind.COLD_EXPERT, DType.Q4_AFFINE, 4, 64, 0, 0, (128, 512), big_data, params)],
            )
            with AmfReader(out) as r:
                self.assertEqual(len(r.entries), 1)
                e = r.entries[0]
                self.assertEqual(e.blob_bytes % APPLE_PAGE_SIZE, 0)
                blob = r.read_blob(e, verify_crc=True)
                self.assertEqual(blob[: len(big_data)], big_data)
                self.assertEqual(blob[e.params_offset : e.params_offset + len(params)], params)


class TestSplitColdMedia(unittest.TestCase):
    def test_roundtrip_only_cold_and_bit_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "model.amf"
            _build_moe_amf(src)
            sidecar, coldmap = split_cold_media(src, pathlib.Path(tmp) / "fast" / "model.cold.amf")
            self.assertTrue(sidecar.is_file())
            self.assertTrue(coldmap.is_file())

            with AmfReader(src) as r_src, AmfReader(sidecar) as r_side:
                src_cold = [e for e in r_src.entries if e.kind == TensorKind.COLD_EXPERT]
                self.assertTrue(src_cold, "fixture must have cold experts")
                self.assertEqual(len(r_side.entries), len(src_cold), "sidecar must contain exactly the cold tensors")
                self.assertTrue(all(e.kind == TensorKind.COLD_EXPERT for e in r_side.entries))
                side_names = {e.name for e in r_side.entries}
                self.assertEqual(side_names, {e.name for e in src_cold})
                for e_src in src_cold:
                    e_dst = r_side.by_name[e_src.name]
                    blob_src = r_src.read_blob(e_src, verify_crc=True)
                    blob_dst = r_side.read_blob(e_dst, verify_crc=True)
                    self.assertEqual(blob_src, blob_dst, f"blob mismatch for {e_src.name}")
                    self.assertEqual(e_dst.blob_offset % APPLE_PAGE_SIZE, 0)

            manifest = json.loads(coldmap.read_text())
            self.assertEqual(manifest["schema"], "coldmap-v1")
            self.assertEqual(manifest["model_id"], "split-test")
            self.assertEqual(manifest["source_file_bytes"], src.stat().st_size)
            self.assertIn("source_header_crc32", manifest)
            entries = manifest["entries"]
            self.assertEqual(len(entries), len(src_cold))
            for name, rec in entries.items():
                self.assertIn("blob_offset", rec)
                self.assertIn("blob_bytes", rec)
                self.assertIn("source_blob_offset", rec)

    def test_zero_cold_experts_is_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "model.amf"
            write_amf(
                src,
                "hot-only",
                [
                    ("layers.0.self_attn.q_proj.weight", TensorKind.DENSE, DType.BF16, 0, 0, 0, 0xFFFF, (8, 8), bytes(128), b""),
                ],
            )
            with self.assertRaises(ValueError):
                split_cold_media(src, pathlib.Path(tmp) / "out.cold.amf")

    def test_free_space_preflight_rejects_small_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "model.amf"
            _build_moe_amf(src)
            usage = shutil.disk_usage(tmp)
            tiny_free = shutil.disk_usage(tmp)._replace(free=1024)
            import unittest.mock as mock

            with mock.patch("shutil.disk_usage", return_value=tiny_free):
                with self.assertRaises(ValueError) as ctx:
                    split_cold_media(src, pathlib.Path(tmp) / "out.cold.amf")
                self.assertIn("space", str(ctx.exception).lower())

    def test_interrupted_partial_is_rewritten_not_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "model.amf"
            _build_moe_amf(src)
            out = pathlib.Path(tmp) / "model.cold.amf"
            # simulate a torn previous run: garbage partial file present
            partial = out.with_name(out.name + ".partial")
            partial.write_bytes(b"torn-garbage")
            sidecar, coldmap = split_cold_media(src, out)
            self.assertTrue(sidecar.is_file())
            self.assertFalse(partial.exists(), "partial must be consumed/removed after commit")
            with AmfReader(sidecar) as r:
                for e in r.entries:
                    r.read_blob(e, verify_crc=True)

    def test_source_corruption_detected_by_inflight_crc(self) -> None:
        """If a source blob's bytes don't match its own directory CRC, the split must fail loudly."""
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "model.amf"
            _build_moe_amf(src)
            # corrupt one cold blob in place (post-write bit rot simulation)
            with AmfReader(src, verify_header_crc=False, verify_dir_crc=False) as r:
                target = next(e for e in r.entries if e.kind == TensorKind.COLD_EXPERT)
                off = target.blob_offset
            with src.open("r+b") as fh:
                fh.seek(off)
                fh.write(b"\xff" * 16)
            with self.assertRaises(ValueError) as ctx:
                split_cold_media(src, pathlib.Path(tmp) / "out.cold.amf")
            self.assertIn("crc", str(ctx.exception).lower())

    def test_cli_smoke(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "model.amf"
            _build_moe_amf(src)
            out = pathlib.Path(tmp) / "fast" / "model.cold.amf"
            proc = subprocess.run(
                [
                    "uv",
                    "run",
                    "aminfer-tools",
                    "split-cold-media",
                    "--input",
                    str(src),
                    "--output",
                    str(out),
                ],
                cwd=REPO_ROOT / "tools",
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
            self.assertTrue(out.is_file())
            self.assertTrue(out.with_suffix(".coldmap.json").is_file() or pathlib.Path(str(out).replace(".cold.amf", ".coldmap.json")).is_file())


if __name__ == "__main__":
    unittest.main()
