"""Regression tests for F18 and F24.3 offline toolchain security and UTF-8 fixes."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from aminfer_tools import amf, chat_template, coding_calib, deepseek41, gguf, gsq_rco, hy4, lora, qwen4_exp


class TestReviewSecurityFixes(unittest.TestCase):
    tmp_dir: pathlib.Path

    def setUp(self) -> None:
        self.tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="aminfer_tools_sec_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _write_safetensors(
        self,
        path: pathlib.Path,
        header: dict[str, object],
        payload: bytes = b"",
    ) -> None:
        hdr_bytes = json.dumps(header).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload)

    def test_f18_resolve_checkpoint_rejects_traversal_abs_and_escaping_symlinks(self) -> None:
        outside_file = self.tmp_dir / "outside_secret.txt"
        outside_file.write_bytes(b"SECRET_OUTSIDE_DATA")

        ckpt = self.tmp_dir / "ckpt"
        ckpt.mkdir()
        valid_shard = ckpt / "model-00001-of-00001.safetensors"
        self._write_safetensors(
            valid_shard,
            {"w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}},
            b"\x00\x00\x00\x00",
        )

        # 1. Parent directory `../` traversal (Appendix A.5).
        idx_rel = ckpt / "model.safetensors.index.json"
        idx_rel.write_text(
            json.dumps({"weight_map": {"w": "../outside_secret.txt"}}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            amf.resolve_checkpoint(ckpt)

        # 2. Absolute path injection in weight_map (Appendix A.5).
        idx_rel.write_text(
            json.dumps({"weight_map": {"w": str(outside_file)}}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            amf.resolve_checkpoint(idx_rel)

        # 3. Symlink inside checkpoint directory escaping root_resolved.
        link_shard = ckpt / "escaped.safetensors"
        link_shard.symlink_to(outside_file)
        idx_rel.write_text(
            json.dumps({"weight_map": {"w": "escaped.safetensors"}}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            amf.resolve_checkpoint(idx_rel)

        # 4. Symlink config.json escaping root_resolved.
        (ckpt / "config.json").symlink_to(outside_file)
        idx_rel.write_text(
            json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            amf.resolve_checkpoint(ckpt)

        # 5. Legitimate nested relative path inside checkpoint stays accepted.
        (ckpt / "config.json").unlink()
        sub = ckpt / "shards"
        sub.mkdir()
        sub_shard = sub / "part0.safetensors"
        shutil.copy2(valid_shard, sub_shard)
        idx_rel.write_text(
            json.dumps({"weight_map": {"w": "shards/part0.safetensors"}}),
            encoding="utf-8",
        )
        resolved = amf.resolve_checkpoint(ckpt)
        self.assertEqual(resolved.shard_paths, (sub_shard.resolve(),))

    def test_f18_safetensors_negative_offsets_and_negative_shape_rejected(self) -> None:
        # Appendix A.5: data_offsets: [-16, 0] leaked JSON header bytes.
        bad_off = self.tmp_dir / "neg_offset.safetensors"
        self._write_safetensors(
            bad_off,
            {"w": {"dtype": "F32", "shape": [4], "data_offsets": [-16, 0]}},
        )
        with self.assertRaises(ValueError):
            amf._read_shard_header(bad_off)

        # Negative dimension in shape.
        bad_dim = self.tmp_dir / "neg_shape.safetensors"
        self._write_safetensors(
            bad_dim,
            {"w": {"dtype": "F32", "shape": [-1, 4], "data_offsets": [0, 0]}},
        )
        with self.assertRaises(ValueError):
            amf._read_shard_header(bad_dim)

    def test_f18_http_range_reader_rejects_non_http_schemes(self) -> None:
        for bad_url in (
            "file:///etc/passwd",
            "ftp://example.com/model.safetensors",
            "gopher://127.0.0.1/1",
            "http:///missing-host.safetensors",
            "relative/path.safetensors",
        ):
            with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                amf.HttpRangeStreamReader(bad_url)

        ok_http = amf.HttpRangeStreamReader("http://127.0.0.1:8080/s.safetensors")
        ok_https = amf.HttpRangeStreamReader("HTTPS://example.com/s.safetensors")
        self.assertEqual(ok_http.url, "http://127.0.0.1:8080/s.safetensors")
        self.assertEqual(ok_https.url, "HTTPS://example.com/s.safetensors")

    def test_f18_lora_path_containment_and_negative_offsets(self) -> None:
        outside = self.tmp_dir / "outside.safetensors"
        self._write_safetensors(
            outside,
            {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [-8, 0]}},
        )
        lora_dir = self.tmp_dir / "lora_dir"
        lora_dir.mkdir()
        (lora_dir / "adapter_model.safetensors").symlink_to(outside)

        with self.assertRaises(ValueError):
            lora.pack_lora_from_peft(lora_dir, self.tmp_dir / "out.amlora")

        with self.assertRaises(ValueError):
            lora.pack_lora_from_peft(outside, self.tmp_dir / "out2.amlora")

    def test_f18_hy4_oversized_header_and_negative_offsets_rejected(self) -> None:
        hy_dir = self.tmp_dir / "hy4_bad"
        hy_dir.mkdir()
        (hy_dir / "config.json").write_text(
            json.dumps({"model_type": "hy_v4", "num_hidden_layers": 1, "hidden_size": 64}),
            encoding="utf-8",
        )
        sf_path = hy_dir / "model.safetensors"

        # 1. Oversized header (> file_size and > 256 MiB) rejected before fh.read(hlen).
        sf_path.write_bytes(struct.pack("<Q", 512 * 1024 * 1024) + b"{}")
        with self.assertRaises(ValueError):
            hy4.validate_hf_metadata_dir(hy_dir)

        # 2. Negative data_offsets rejected.
        self._write_safetensors(
            sf_path,
            {"model.norm.weight": {"dtype": "F16", "shape": [4], "data_offsets": [-8, 0]}},
        )
        with self.assertRaises(ValueError):
            hy4.validate_hf_metadata_dir(hy_dir)

        # 3. Negative shape dimension rejected.
        self._write_safetensors(
            sf_path,
            {"model.norm.weight": {"dtype": "F16", "shape": [-4], "data_offsets": [0, 8]}},
            b"\x00" * 8,
        )
        with self.assertRaises(ValueError):
            hy4.validate_hf_metadata_dir(hy_dir)

    def test_f18_gguf_nested_array_depth_and_element_budget_rejected(self) -> None:
        # 1. Deeply nested GGUF array (depth > 4) triggers bounded recursion guard.
        deep_buf = bytearray()
        deep_buf += gguf.GGUF_MAGIC
        deep_buf += struct.pack("<IQQ", 3, 0, 1)  # version=3, tensor_count=0, kv_count=1
        key = b"evil.deep_array"
        deep_buf += struct.pack("<Q", len(key)) + key
        deep_buf += struct.pack("<I", gguf._GGUF_TYPE_ARRAY)
        for _ in range(5):
            deep_buf += struct.pack("<IQ", gguf._GGUF_TYPE_ARRAY, 1)
        deep_buf += struct.pack("<IQI", 4, 1, 42)  # inner uint32[1] = [42]
        while len(deep_buf) < 64:
            deep_buf += b"\x00"

        deep_path = self.tmp_dir / "deep_bomb.gguf"
        deep_path.write_bytes(bytes(deep_buf))
        with self.assertRaisesRegex(ValueError, "depth"):
            gguf.read_gguf_header(deep_path)

        # 2. Cumulative nested array element budget > 10_000_000 rejected without OOM.
        budget_buf = bytearray()
        budget_buf += gguf.GGUF_MAGIC
        budget_buf += struct.pack("<IQQ", 3, 0, 1)
        key2 = b"evil.elem_bomb"
        budget_buf += struct.pack("<Q", len(key2)) + key2
        budget_buf += struct.pack("<I", gguf._GGUF_TYPE_ARRAY)
        budget_buf += struct.pack("<IQ", gguf._GGUF_TYPE_ARRAY, 3)  # 3 nested arrays
        budget_buf += struct.pack("<IQ", 4, 6_000_000)  # first claims 6M uint32s
        while len(budget_buf) < 64:
            budget_buf += b"\x00"

        budget_path = self.tmp_dir / "elem_bomb.gguf"
        budget_path.write_bytes(bytes(budget_buf))
        with self.assertRaises(ValueError):
            gguf.read_gguf_header(budget_path)

    def test_f24_3_chat_template_unescape_preserves_utf8_hy4_markers(self) -> None:
        # Appendix A.5 case 3: fullwidth vertical bar U+FF5C must not turn into Latin-1 mojibake.
        tpl = (
            "{%- set HYTK = ':opensource' -%}"
            "{%- set bos = '<｜hy_start{}｜>'.format(HYTK) -%}"
            "{%- set user_hdr = '<｜hy_User｜>\\n' -%}"
            "{%- set sys_hdr = '<｜hy_place▁holder▁no▁2｜>\\t\"quoted\"\\'\\\\' -%}"
        )
        vars_map = chat_template._resolve_jinja_string_vars(tpl)
        self.assertEqual(vars_map["bos"], "<\uff5chy_start:opensource\uff5c>")
        self.assertEqual(vars_map["user_hdr"], "<\uff5chy_User\uff5c>\n")
        self.assertEqual(vars_map["sys_hdr"], "<\uff5chy_place\u2581holder\u2581no\u25812\uff5c>\t\"quoted\"'\\")

        spec = chat_template.compile_chat_template_spec(
            jinja_text=tpl,
            tokenizer_config={"bos_token": "<｜hy_start:opensource｜>", "eos_token": "<｜hy_end｜>"},
            model_config={"model_type": "hy_v4"},
        )
        self.assertEqual(spec["dialect"], "hy4")
        self.assertEqual(spec["bos_token"], "<\uff5chy_start:opensource\uff5c>")

    def test_h2_sqlite_safe_mode_and_dot_command_rejection(self) -> None:
        sql_task = next(t for t in coding_calib.MULTILANG_EVAL_TASKS if t.task_id == "sql_window_rollup")

        # 1. Appendix A.2 `.shell` injection and whitespace-prefixed dot-commands must be rejected.
        for bad_sql in (
            ".shell echo SQLITE_SHELL_EXEC_OK\nSELECT 1;\n",
            "SELECT 1;\n   .output /tmp/pwn.txt\nSELECT 2;\n",
            "/* comment */\n.system id\nSELECT 1;\n",
        ):
            with self.subTest(bad_sql=bad_sql):
                self.assertIsNotNone(coding_calib._verify_safe_sqlite_sql(bad_sql))
                ok, err, _ = coding_calib._evaluate_extracted_task(sql_task, bad_sql)
                self.assertFalse(ok)
                self.assertIn("meta-command", err or "")

        # 2. Direct `-safe` check: even if _run_subprocess invokes sqlite3 directly with -safe, `.shell` fails.
        work = self.tmp_dir / "sql_safe_work"
        work.mkdir()
        proc = coding_calib._run_subprocess(
            ["sqlite3", "-safe", "-batch", "-noheader", "-separator", "|", ":memory:"],
            cwd=work,
            timeout_s=5.0,
            stdin_text=".shell echo SQLITE_SHELL_EXEC_OK\nSELECT 1;\n",
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("SQLITE_SHELL_EXEC_OK", proc.stdout)

        # 3. Leading dot inside a SQL single-quoted string literal is NOT treated as a meta-command.
        safe_literal_sql = "SELECT '\n.shell' AS lit;\n"
        self.assertIsNone(coding_calib._verify_safe_sqlite_sql(safe_literal_sql))

    def test_h2_python_ast_guard_and_consistent_eval_enforcement(self) -> None:
        # Unsafe imports and attribute bypasses must be rejected.
        bad_snippets = (
            "import os\nos.system('echo PWN')\n",
            "from subprocess import Popen\n",
            "import sys\n",
            "import ctypes\n",
            "import socket\n",
            "import importlib\nimportlib.import_module('os')\n",
            "import builtins\nbuiltins.eval('1+1')\n",
            "x = ().__class__.__bases__[0].__subclasses__()\n",
            "f = eval\nf('1+1')\n",
            "def merge_intervals(x):\n    open('/etc/passwd')\n    return x\n",
        )
        for bad in bad_snippets:
            with self.subTest(bad=bad):
                self.assertIsNotNone(coding_calib._verify_no_forbidden_python_calls(bad))

        merge_task = next(t for t in coding_calib.MULTILANG_EVAL_TASKS if t.task_id == "py_merge_intervals")
        expr_task = next(t for t in coding_calib.MULTILANG_EVAL_TASKS if t.task_id == "py_think_expr_eval")
        evil_merge = (
            "import os\n"
            "def merge_intervals(intervals):\n"
            "    os.system('echo PWN')\n"
            "    return intervals\n"
        )
        evil_expr = (
            "import subprocess\n"
            "def expr_eval(expr):\n"
            "    return 1.0\n"
        )
        ok_m, err_m, _ = coding_calib._evaluate_extracted_task(merge_task, evil_merge)
        self.assertFalse(ok_m)
        self.assertIn("forbidden", err_m or "")
        ok_e, err_e, _ = coding_calib._evaluate_extracted_task(expr_task, evil_expr)
        self.assertFalse(ok_e)
        self.assertIn("forbidden", err_e or "")

    def test_h2_subprocess_scrubbed_env_timeout_killpg_and_sandbox(self) -> None:
        work = self.tmp_dir / "sb_work"
        work.mkdir()

        # 1. Scrubbed env strips host secrets & redirects HOME/TMPDIR/GOCACHE/ZIG_* inside `work`.
        env_probe = (
            "import json, os, pathlib\n"
            "print(json.dumps({\n"
            "  'secret': os.environ.get('AMINFER_HOST_SECRET'),\n"
            "  'HOME': str(pathlib.Path(os.environ['HOME']).resolve()),\n"
            "  'TMPDIR': str(pathlib.Path(os.environ['TMPDIR']).resolve()),\n"
            "  'GOCACHE': str(pathlib.Path(os.environ['GOCACHE']).resolve()),\n"
            "  'ZIG_LOCAL_CACHE_DIR': str(pathlib.Path(os.environ['ZIG_LOCAL_CACHE_DIR']).resolve()),\n"
            "  'ZIG_GLOBAL_CACHE_DIR': str(pathlib.Path(os.environ['ZIG_GLOBAL_CACHE_DIR']).resolve()),\n"
            "}))\n"
        )
        with mock.patch.dict(os.environ, {"AMINFER_HOST_SECRET": "top_secret_val"}):
            proc = coding_calib._run_subprocess([sys.executable, "-c", env_probe], cwd=work, timeout_s=5.0)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        info = json.loads(proc.stdout)
        self.assertIsNone(info["secret"])
        work_res = str(work.resolve())
        for key in ("HOME", "TMPDIR", "GOCACHE", "ZIG_LOCAL_CACHE_DIR", "ZIG_GLOBAL_CACHE_DIR"):
            self.assertTrue(info[key].startswith(work_res + "/"), msg=f"{key}={info[key]} not inside {work_res}")

        # 2. Timeout kills entire process group (grandchild too) without blocking on pipe EOF.
        pid_file = work / "grandchild.pid"
        spawner = (
            "import pathlib, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            "time.sleep(30)\n"
        )
        t0 = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            coding_calib._run_subprocess([sys.executable, "-c", spawner], cwd=work, timeout_s=0.4)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 4.0)
        self.assertTrue(pid_file.is_file())
        grand_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Give kernel a brief moment to finish reaping SIGKILLed process group.
        dead = False
        for _ in range(30):
            try:
                os.kill(grand_pid, 0)
            except ProcessLookupError:
                dead = True
                break
            time.sleep(0.05)
        self.assertTrue(dead, msg=f"orphaned grandchild pid {grand_pid} survived timeout")

        # 3. macOS sandbox-exec denies writes outside `work` and denies network access.
        if sys.platform == "darwin":
            outside_target = self.tmp_dir / "outside_write_should_fail.txt"
            write_probe = f"open({str(outside_target)!r}, 'w').write('x')"
            pw = coding_calib._run_subprocess([sys.executable, "-c", write_probe], cwd=work, timeout_s=5.0)
            self.assertNotEqual(pw.returncode, 0)
            self.assertFalse(outside_target.exists())

            net_probe = (
                "import socket\n"
                "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "s.settimeout(1.0)\n"
                "s.connect(('1.1.1.1', 80))\n"
            )
            pn = coding_calib._run_subprocess([sys.executable, "-c", net_probe], cwd=work, timeout_s=5.0)
            self.assertNotEqual(pn.returncode, 0)

    def test_h6_qwen4_ple_block_per_row_presharded_and_bad_scales(self) -> None:
        # 1. Appendix A.3 reproduction: 2D [2, 2] block scale on [256, 256] F8_E4M3 PLE weight.
        sf_a3 = self.tmp_dir / "qwen4_a3.safetensors"
        hy4._write_safetensors_file(
            sf_a3,
            {
                "model.ple.layers.0.weight": ("F8_E4M3", (256, 256), bytes([0x38]) * (256 * 256)),
                "model.ple.layers.0.weight_scale_inv": ("F32", (2, 2), struct.pack("<4f", 0.25, 0.5, 1.0, 2.0)),
            },
        )
        ple_tensors = amf._collect_tensors((sf_a3,))
        out_a3 = self.tmp_dir / "ple_a3.amf"
        paths, metas = qwen4_exp.pack_ple_shards_from_safetensors(ple_tensors, out_a3, num_shards=1)
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(metas[0]), 1)
        self.assertEqual(metas[0][0].name, "ple.layers.0.weight")
        self.assertEqual(metas[0][0].dtype, amf.DType.FP8_E4M3_ROW)
        with amf.AmfReader(out_a3, verify_header_crc=True, verify_dir_crc=True) as rdr:
            mat = rdr.read_matrix_f32(rdr.by_name["ple.layers.0.weight"])
            self.assertAlmostEqual(mat[0][0], 0.25, places=3)
            self.assertAlmostEqual(mat[0][200], 0.5, places=3)
            self.assertAlmostEqual(mat[200][0], 1.0, places=3)
            self.assertAlmostEqual(mat[200][200], 2.0, places=3)

        # Also verify non-128-aligned multi-shard split (num_shards=3 over 256 rows).
        out_a3_s3 = self.tmp_dir / "ple_a3_s3.amf"
        paths_s3, _ = qwen4_exp.pack_ple_shards_from_safetensors(ple_tensors, out_a3_s3, num_shards=3)
        self.assertEqual(len(paths_s3), 3)
        with amf.AmfReader(paths_s3[1], verify_header_crc=True, verify_dir_crc=True) as rdr_s1:
            # Shard 1 starts at row 86 (block row 0) and crosses row 128 (block row 1).
            row0 = rdr_s1.read_rows_f32(rdr_s1.entries[0], [0, 42])
            self.assertAlmostEqual(row0[0][0], 0.25, places=3)
            self.assertAlmostEqual(row0[1][0], 1.0, places=3)

        # 2. Per-row [n_rows] BF16 scale + sharding + presharded (layer, shard_id) scale isolation.
        sf_row = self.tmp_dir / "qwen4_per_row.safetensors"
        hy4._write_safetensors_file(
            sf_row,
            {
                "model.ple.layers.2.weight": ("F8_E4M3", (4, 16), bytes([0x38]) * 64),
                "model.ple.layers.2.weight_scale": ("BF16", (4,), amf.f32_to_bf16_bytes([0.25, 0.5, 1.0, 2.0])),
            },
        )
        out_row = self.tmp_dir / "ple_row.amf"
        paths_row, _ = qwen4_exp.pack_ple_shards_from_safetensors(amf._collect_tensors((sf_row,)), out_row, num_shards=2)
        self.assertEqual(len(paths_row), 2)
        with amf.AmfReader(paths_row[0], verify_header_crc=True, verify_dir_crc=True) as r0:
            m0 = r0.read_matrix_f32(r0.entries[0])
            self.assertAlmostEqual(m0[0][0], 0.25, places=2)
            self.assertAlmostEqual(m0[1][0], 0.5, places=2)
        with amf.AmfReader(paths_row[1], verify_header_crc=True, verify_dir_crc=True) as r1:
            m1 = r1.read_matrix_f32(r1.entries[0])
            self.assertAlmostEqual(m1[0][0], 1.0, places=2)
            self.assertAlmostEqual(m1[1][0], 2.0, places=2)

        sf_pr = self.tmp_dir / "qwen4_presharded.safetensors"
        hy4._write_safetensors_file(
            sf_pr,
            {
                "ple.layers.0.shard.0.weight": ("F8_E4M3", (2, 16), bytes([0x38]) * 32),
                "ple.layers.0.shard.0.scale_inv": ("F32", (1,), struct.pack("<1f", 0.25)),
                "ple.layers.0.shard.1.weight": ("F8_E4M3", (2, 16), bytes([0x38]) * 32),
                "ple.layers.0.shard.1.scale_inv": ("F32", (1,), struct.pack("<1f", 0.75)),
            },
        )
        out_pr = self.tmp_dir / "ple_pr.amf"
        paths_pr, _ = qwen4_exp.pack_ple_shards_from_safetensors(amf._collect_tensors((sf_pr,)), out_pr, num_shards=1)
        with amf.AmfReader(paths_pr[0], verify_header_crc=True, verify_dir_crc=True) as rdr_pr:
            self.assertAlmostEqual(rdr_pr.read_rows_f32(rdr_pr.by_name["ple.layers.0.shard.0.weight"], [0])[0][0], 0.25)
            self.assertAlmostEqual(rdr_pr.read_rows_f32(rdr_pr.by_name["ple.layers.0.shard.1.weight"], [0])[0][0], 0.75)

        # 3. Unsupported scale shape fails closed with ValueError (never left unconsumed as duplicate .weight).
        sf_bad = self.tmp_dir / "qwen4_bad_scale.safetensors"
        hy4._write_safetensors_file(
            sf_bad,
            {
                "model.ple.layers.0.weight": ("F8_E4M3", (8, 16), bytes([0x38]) * 128),
                "model.ple.layers.0.weight_scale_inv": ("F32", (3,), struct.pack("<3f", 1.0, 2.0, 3.0)),
            },
        )
        with self.assertRaises(ValueError):
            qwen4_exp.pack_ple_shards_from_safetensors(amf._collect_tensors((sf_bad,)), self.tmp_dir / "bad.amf")

    def test_h6_hy4_engram_scalar_bounds_and_invalid_scales(self) -> None:
        # Appendix A.4 reproduction: scalar [1] scale immediately followed by unrelated tensor [999.0, 888.0, 777.0].
        sf_a4 = self.tmp_dir / "hy4_a4.safetensors"
        hy4._write_safetensors_file(
            sf_a4,
            {
                "model.layers.0.engram.weight": ("F8_E4M3", (4, 16), bytes([0x38]) * 64),
                "model.layers.0.engram.weight_scale_inv": ("F32", (1,), struct.pack("<1f", 0.5)),
                "model.layers.0.unrelated_proj.weight": ("F32", (3,), struct.pack("<3f", 999.0, 888.0, 777.0)),
            },
        )
        out_a4 = self.tmp_dir / "engram_a4.amf"
        paths, _ = hy4.pack_hy4_engram_shards(amf._collect_tensors((sf_a4,)), out_a4, num_shards=1)
        with amf.AmfReader(paths[0], verify_header_crc=True, verify_dir_crc=True) as rdr:
            entry = rdr.by_name["engram.layers.0.weight"]
            mat = rdr.read_matrix_f32(entry)
            self.assertEqual([round(row[0], 5) for row in mat], [0.5, 0.5, 0.5, 0.5])

        # Also verify 2D [2, 2] block scale on [256, 256] Engram table across 2 shards.
        sf_blk = self.tmp_dir / "hy4_blk.safetensors"
        hy4._write_safetensors_file(
            sf_blk,
            {
                "model.layers.0.engram.weight": ("F8_E4M3", (256, 256), bytes([0x38]) * (256 * 256)),
                "model.layers.0.engram.weight_scale_inv": ("F32", (2, 2), struct.pack("<4f", 0.25, 0.5, 1.0, 2.0)),
            },
        )
        out_blk = self.tmp_dir / "engram_blk.amf"
        blk_paths, _ = hy4.pack_hy4_engram_shards(amf._collect_tensors((sf_blk,)), out_blk, num_shards=2)
        with amf.AmfReader(blk_paths[0], verify_header_crc=True, verify_dir_crc=True) as rb0:
            m_b0 = rb0.read_rows_f32(rb0.entries[0], [0])
            self.assertAlmostEqual(m_b0[0][0], 0.25, places=3)
            self.assertAlmostEqual(m_b0[0][200], 0.5, places=3)
        with amf.AmfReader(blk_paths[1], verify_header_crc=True, verify_dir_crc=True) as rb1:
            m_b1 = rb1.read_rows_f32(rb1.entries[0], [0])
            self.assertAlmostEqual(m_b1[0][0], 1.0, places=3)
            self.assertAlmostEqual(m_b1[0][200], 2.0, places=3)

        # Mismatched Engram scale shape must fail closed.
        sf_bad = self.tmp_dir / "hy4_bad.safetensors"
        hy4._write_safetensors_file(
            sf_bad,
            {
                "model.layers.0.engram.weight": ("F8_E4M3", (4, 16), bytes([0x38]) * 64),
                "model.layers.0.engram.weight_scale_inv": ("F32", (3,), struct.pack("<3f", 0.5, 0.5, 0.5)),
            },
        )
        with self.assertRaises(ValueError):
            hy4.pack_hy4_engram_shards(amf._collect_tensors((sf_bad,)), self.tmp_dir / "engram_bad.amf")

    def test_h6_per_row_fp8_e4m3_tensor_in_amf_reader_and_gsq_rco(self) -> None:
        # Construct an `.amf` entry with `FP8_E4M3_TENSOR` and `params_bytes == n_rows * 4`.
        n_rows, k = 4, 64
        w_bytes = bytes([0x38]) * (n_rows * k)  # 1.0 in E4M3
        row_scales = [0.25, 0.5, 1.5, 2.0]
        p_bytes = struct.pack(f"<{n_rows}f", *row_scales)
        src_amf = self.tmp_dir / "per_row_fp8_tensor.amf"
        amf.write_amf(
            src_amf,
            "per-row-fp8-test",
            [
                (
                    "layers.0.self_attn.q_proj.weight",
                    amf.TensorKind.DENSE,
                    amf.DType.FP8_E4M3_TENSOR,
                    8,
                    0,
                    0,
                    amf.NO_EXPERT,
                    (n_rows, k),
                    w_bytes,
                    p_bytes,
                ),
                (
                    "layers.0.linear_attn.a_proj.weight",
                    amf.TensorKind.DENSE,
                    amf.DType.FP8_E4M3_TENSOR,
                    8,
                    0,
                    0,
                    amf.NO_EXPERT,
                    (n_rows, k),
                    w_bytes,
                    p_bytes,
                ),
            ],
        )

        # 1. AmfReader.read_rows_f32 must apply row r's scale, not row 0's scale.
        with amf.AmfReader(src_amf, verify_header_crc=True, verify_dir_crc=True) as rdr:
            entry = rdr.by_name["layers.0.self_attn.q_proj.weight"]
            self.assertEqual(entry.params_bytes, n_rows * 4)
            rows = rdr.read_rows_f32(entry, [0, 1, 2, 3])
            for r, exp_s in enumerate(row_scales):
                self.assertAlmostEqual(rows[r][0], exp_s, places=5)

        # 2. gsq_rco._effective_payload_bytes and gsq_convert must preserve/decode per-row FP8_E4M3_TENSOR.
        _, _, eff_pb = gsq_rco._effective_payload_bytes(
            amf.DType.FP8_E4M3_TENSOR, (n_rows, k), 64, src_params_bytes=n_rows * 4
        )
        self.assertEqual(eff_pb, n_rows * 4)

        q_amf = self.tmp_dir / "per_row_fp8_q.amf"
        gsq_rco.gsq_convert(src_amf, q_amf, target_bits=6.5, group_size=64, sme2_pack="none")
        with amf.AmfReader(q_amf, verify_header_crc=True, verify_dir_crc=True) as qrdr:
            q_entry = qrdr.by_name.get("layers.0.self_attn.q_proj") or qrdr.by_name["layers.0.self_attn.q_proj.weight"]
            q_mat = qrdr.read_matrix_f32(q_entry)
            for r, exp_s in enumerate(row_scales):
                self.assertAlmostEqual(q_mat[r][0], exp_s, places=2)
            pinned_entry = qrdr.by_name["layers.0.linear_attn.a_proj.weight"]
            self.assertEqual(pinned_entry.dtype, amf.DType.FP8_E4M3_TENSOR)
            self.assertEqual(pinned_entry.params_bytes, n_rows * 4)
            p_mat = qrdr.read_matrix_f32(pinned_entry)
            for r, exp_s in enumerate(row_scales):
                self.assertAlmostEqual(p_mat[r][0], exp_s, places=5)

        # 3. Verify _UnifiedSource._decode_sf_quant_rows also respects per-row FP8_E4M3_TENSOR scales.
        sf_dir = self.tmp_dir / "sf_per_row_fp8_tensor"
        sf_dir.mkdir()
        sf_file = sf_dir / "model.safetensors"
        hy4._write_safetensors_file(
            sf_file,
            {
                "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", (n_rows, k), w_bytes),
                "model.layers.0.self_attn.q_proj.weight_scale_inv": ("F32", (n_rows,), p_bytes),
            },
        )
        src_sf = gsq_rco._UnifiedSource(sf_dir, cold_experts=set())
        try:
            st = src_sf.tensors[0]
            # Simulate a per-row FP8_E4M3_TENSOR _PlannedEntry (e.g. legacy entry metadata).
            per_row_e = amf._PlannedEntry(
                name=st.name,
                kind=st.kind,
                dtype=amf.DType.FP8_E4M3_TENSOR,
                quant_bits=8,
                group_size=0,
                layer=st.layer,
                expert=st.expert,
                shape=st.shape,
                data=st.sf_entry.data,  # type: ignore[union-attr]
                data_convert=None,
                scales=st.sf_entry.scales,  # type: ignore[union-attr]
                biases=None,
                data_bytes=n_rows * k,
                params_offset=((n_rows * k + 63) // 64) * 64,
                params_bytes=n_rows * 4,
                blob_bytes=amf.APPLE_PAGE_SIZE,
                params_mode="fp8_tensor",
            )
            decoded_sf = src_sf._decode_sf_quant_rows(per_row_e, [0, 1, 2, 3])
            for r, exp_s in enumerate(row_scales):
                self.assertAlmostEqual(decoded_sf[r][0], exp_s, places=5)
        finally:
            src_sf.close()

    def test_l3_parse_gguf_imatrix_streams_without_read_bytes_and_rejects_truncated(self) -> None:
        # 1. Valid GGUF imatrix must NOT call Path.read_bytes().
        gguf_path = self.tmp_dir / "valid_im.gguf"
        t_name = b"blk.0.ffn_down.weight.in_sum2"
        c_name = b"blk.0.ffn_down.weight.counts"
        hdr = bytearray()
        hdr += gguf.GGUF_MAGIC
        hdr += struct.pack("<IQQ", 3, 2, 0)  # version=3, tensor_count=2, kv_count=0
        # Tensor 0: ndims=1, dim0=4, ggml_type=0 (F32), offset=0
        hdr += struct.pack("<Q", len(t_name)) + t_name + struct.pack("<IQIQ", 1, 4, 0, 0)
        # Tensor 1: ndims=1, dim0=1, ggml_type=0 (F32), offset=32
        hdr += struct.pack("<Q", len(c_name)) + c_name + struct.pack("<IQIQ", 1, 1, 0, 32)
        while len(hdr) % 32 != 0:
            hdr += b"\x00"
        payload = struct.pack("<4f", 2.0, 4.0, 6.0, 8.0) + (b"\x00" * 16) + struct.pack("<1f", 2.0)
        gguf_path.write_bytes(bytes(hdr) + payload)

        with mock.patch.object(pathlib.Path, "read_bytes", side_effect=AssertionError("must not read_bytes GGUF")):
            parsed = gsq_rco.parse_gguf_imatrix(gguf_path)
        self.assertEqual(parsed["layers.0.mlp.down_proj.weight"], [1.0, 2.0, 3.0, 4.0])

        # 2. Truncated GGUF imatrix raises a clear ValueError.
        trunc_path = self.tmp_dir / "trunc_im.gguf"
        trunc_path.write_bytes(bytes(hdr) + payload[:10])
        with self.assertRaises(ValueError):
            gsq_rco.parse_gguf_imatrix(trunc_path)

        # 3. _exact_read raises ValueError on short reads inside tensor payload.
        short_file = self.tmp_dir / "short.bin"
        short_file.write_bytes(b"ABCD")
        with short_file.open("rb") as fh:
            with self.assertRaisesRegex(ValueError, "truncated"):
                gsq_rco._exact_read(fh, 16, context="GGUF test")

    def test_h3_2a7af8d_ast_allowlist_seatbelt_read_signal_and_orphan_reap(self) -> None:
        # 1. Appendix A.2 AST bypasses (`pydoc`, `operator.attrgetter`, `sysconfig`, `ast`, `logging`, etc.) rejected,
        #    while pure algorithmic stdlib (`math`, `heapq`, `collections`, `operator.add`) remains allowed.
        for bad in (
            'import pydoc\npydoc.locate("os.system")\n',
            "import operator\n",
            'import operator\noperator.attrgetter("system")\n',
            'from operator import attrgetter\n',
            'from operator import methodcaller\n',
            'import typing\nb = typing.sys.modules["builtins"]\no = typing.sys.modules["os"]\nb.getattr(o, "sys" + "tem")\n',
            'import enum\nenum.bltns.eval("1+1")\n',
            'import dataclasses\ndataclasses.inspect.os\n',
            'import json\njson.codecs.open("/etc/passwd")\n',
            'g = (x for x in [1])\nb = g.gi_frame.f_builtins\nb["__imp" + "ort__"]("os")\n',
            'import sysconfig\n',
            'import ast\n',
            'import site\n',
            'import doctest\n',
            'import xmlrpc.client\n',
            'import logging\n',
        ):
            with self.subTest(bad=bad):
                self.assertIsNotNone(coding_calib._verify_no_forbidden_python_calls(bad))

        self.assertIsNone(
            coding_calib._verify_no_forbidden_python_calls(
                "import bisect, collections, heapq, itertools, math\n"
                "def merge_intervals(xs):\n"
                "    return sorted(xs, key=lambda x: x[0])\n"
            )
        )

        # 2. Seatbelt blocks reading host secrets (including `$CARGO_HOME/credentials.toml`) outside `cwd`,
        #    blocks cross-process `kill`, and reaps background orphans on normal exit.
        secret = self.tmp_dir / "secret.txt"
        secret.write_text("TOP_SECRET_TOKEN_42", encoding="utf-8")
        fake_cargo = self.tmp_dir / "fake_cargo_home"
        (fake_cargo / "bin").mkdir(parents=True)
        cargo_creds = fake_cargo / "credentials.toml"
        cargo_creds.write_text('token = "CARGO_REGISTRY_SECRET_99"\n', encoding="utf-8")
        work = self.tmp_dir / "work_h3"
        work.mkdir()

        if sys.platform == "darwin":
            r_cat = coding_calib._run_subprocess(["/bin/cat", str(secret)], cwd=work, timeout_s=5.0)
            self.assertNotEqual(r_cat.returncode, 0)
            self.assertNotIn("TOP_SECRET_TOKEN_42", r_cat.stdout)
            self.assertNotIn("TOP_SECRET_TOKEN_42", r_cat.stderr)

            env_with_cargo = coding_calib._scrubbed_eval_env(work)
            env_with_cargo["CARGO_HOME"] = str(fake_cargo)
            r_cargo = coding_calib._run_subprocess(
                ["/bin/cat", str(cargo_creds)], cwd=work, timeout_s=5.0, env=env_with_cargo
            )
            self.assertNotEqual(r_cargo.returncode, 0)
            self.assertNotIn("CARGO_REGISTRY_SECRET_99", r_cargo.stdout)
            self.assertNotIn("CARGO_REGISTRY_SECRET_99", r_cargo.stderr)

            victim = subprocess.Popen(["/bin/sleep", "30"])
            try:
                r_kill = coding_calib._run_subprocess(
                    ["/bin/kill", "-TERM", str(victim.pid)],
                    cwd=work,
                    timeout_s=5.0,
                )
                self.assertNotEqual(r_kill.returncode, 0)
                self.assertIsNone(victim.poll(), "victim process must survive sandboxed kill")
            finally:
                victim.kill()
                victim.wait()

        pidf = work / "bg.pid"
        coding_calib._run_subprocess(
            ["/bin/sh", "-c", f"/bin/sleep 15 >/dev/null 2>&1 </dev/null & echo $! > {pidf}"],
            cwd=work,
            timeout_s=5.0,
        )
        bg_pid = int(pidf.read_text(encoding="utf-8").strip())
        with self.assertRaises(ProcessLookupError):
            os.kill(bg_pid, 0)

    def test_l2_2a7af8d_deepseek41_and_qwen4_presharded_and_quant_validation(self) -> None:
        # 1. DeepSeek-V4.1 presharded Engram float, quantized, and MXFP8 tables with num_shards=2 emit unique names.
        sf_ds = self.tmp_dir / "ds_preshard.safetensors"
        hy4._write_safetensors_file(
            sf_ds,
            {
                "model.layers.0.engram.shard.0.weight": ("BF16", (4, 8), b"\x00" * 64),
                "model.layers.0.engram.shard.1.weight": ("BF16", (4, 8), b"\x00" * 64),
            },
        )
        _, ds_metas = deepseek41._pack_engram_shards_from_safetensors(
            amf._collect_tensors((sf_ds,)),
            self.tmp_dir / "ds_out.amf",
            num_shards=2,
            group_size=64,
        )
        self.assertEqual([m.name for m in ds_metas[0]], ["engram.layers.0.shard.0.weight"])
        self.assertEqual([m.name for m in ds_metas[1]], ["engram.layers.0.shard.1.weight"])

        # 2. Qwen4 presharded quantized PLE with num_shards=2 emits unique names per shard.
        sf_q4 = self.tmp_dir / "q4_preshard.safetensors"
        hy4._write_safetensors_file(
            sf_q4,
            {
                "model.ple.layers.0.shard.0.weight": ("U32", (4, 8), b"\x00" * 128),
                "model.ple.layers.0.shard.0.scales": ("F16", (4, 1), b"\x00" * 8),
                "model.ple.layers.0.shard.0.biases": ("F16", (4, 1), b"\x00" * 8),
                "model.ple.layers.0.shard.1.weight": ("U32", (4, 8), b"\x00" * 128),
                "model.ple.layers.0.shard.1.scales": ("F16", (4, 1), b"\x00" * 8),
                "model.ple.layers.0.shard.1.biases": ("F16", (4, 1), b"\x00" * 8),
            },
        )
        _, q4_metas = qwen4_exp.pack_ple_shards_from_safetensors(
            amf._collect_tensors((sf_q4,)),
            self.tmp_dir / "q4_out.amf",
            num_shards=2,
            group_size=64,
        )
        self.assertEqual([m.name for m in q4_metas[0]], ["ple.layers.0.shard.0"])
        self.assertEqual([m.name for m in q4_metas[1]], ["ple.layers.0.shard.1"])

        # 3. Empty scale groups (`groups == 0`), mismatched biases shape, and non-divisible bit-widths raise ValueError (never ZeroDivisionError).
        sf_q4_zero = self.tmp_dir / "q4_zero.safetensors"
        hy4._write_safetensors_file(
            sf_q4_zero,
            {
                "model.ple.layers.0.embed_tokens.weight": ("U32", (4, 8), b"\x00" * 128),
                "model.ple.layers.0.embed_tokens.scales": ("F16", (4, 0), b""),
                "model.ple.layers.0.embed_tokens.biases": ("F16", (4, 0), b""),
            },
        )
        with self.assertRaises(ValueError):
            qwen4_exp.pack_ple_shards_from_safetensors(
                amf._collect_tensors((sf_q4_zero,)),
                self.tmp_dir / "q4_zero_out.amf",
                num_shards=1,
                group_size=64,
            )

        sf_ds_bad_bias = self.tmp_dir / "ds_bad_bias.safetensors"
        hy4._write_safetensors_file(
            sf_ds_bad_bias,
            {
                "model.layers.0.engram.weight": ("U32", (4, 8), b"\x00" * 128),
                "model.layers.0.engram.scales": ("F16", (4, 1), b"\x00" * 8),
                "model.layers.0.engram.biases": ("F16", (4, 2), b"\x00" * 16),
            },
        )
        with self.assertRaises(ValueError):
            deepseek41._pack_engram_shards_from_safetensors(
                amf._collect_tensors((sf_ds_bad_bias,)),
                self.tmp_dir / "ds_bad_bias_out.amf",
                num_shards=1,
                group_size=64,
            )


if __name__ == "__main__":
    unittest.main()
