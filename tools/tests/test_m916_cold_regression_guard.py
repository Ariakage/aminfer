"""Unit tests for M9.16 deterministic fixed-slot cold-expert regression guard (C33)."""

from __future__ import annotations

import ast
import io
import json
import os
import pathlib
import shutil
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from aminfer_tools.cli import main as cli_main
from aminfer_tools.cold_regression import (
    DEFAULT_PROMPT,
    SCHEMA_VERSION,
    derive_model_id,
    parse_cold_slots,
    parse_decode_stdout,
    run_cold_regression_guard,
    validate_extra_decode_args,
    validate_temperature,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _write_fake_aminfer(
    path: pathlib.Path,
    *,
    argv_log_path: pathlib.Path | None = None,
) -> pathlib.Path:
    """Create an executable fake `aminfer` script driven by `FAKE_*` env vars."""
    script = f"""#!/usr/bin/env python3
import json
import os
import pathlib
import sys
import time

args = sys.argv[1:]
argv_log = {str(argv_log_path)!r}
if argv_log != "None":
    pathlib.Path(argv_log).write_text(json.dumps(args), encoding="utf-8")

sleep_s = float(os.environ.get("FAKE_SLEEP_S", "0"))
if sleep_s > 0:
    time.sleep(sleep_s)

rc = int(os.environ.get("FAKE_EXIT_CODE", "0"))
stderr_msg = os.environ.get("FAKE_STDERR", "")
if stderr_msg:
    print(stderr_msg, file=sys.stderr)
if rc != 0:
    sys.exit(rc)

if os.environ.get("FAKE_OMIT_REQUIRED", "0") == "1":
    print("decode.arch                      graph (hybrid_gdn_qsa)")
    print("decode.text                      incomplete")
    sys.exit(0)

cold_slots = os.environ.get("FAKE_COLD_SLOTS", "512")
sync_misses = os.environ.get("FAKE_COLD_SYNC_MISSES", "755")
hit_rate = os.environ.get("FAKE_COLD_HIT_RATE", "0.625")
bytes_read = os.environ.get("FAKE_COLD_BYTES_READ", "4059168768")
swapouts_delta = os.environ.get("FAKE_SWAPOUTS_DELTA", "0")
temperature = os.environ.get("FAKE_TEMPERATURE", "0.00")
seed_source = os.environ.get("FAKE_SEED_SOURCE", "greedy")
token_ids = os.environ.get("FAKE_TOKEN_IDS", "[271, 760, 709, 7620]")
generated_tokens = os.environ.get("FAKE_GENERATED_TOKENS", str(len(json.loads(token_ids))))

print("decode.arch                      graph (hybrid_gdn_qsa, moe_swiglu, gated_4branch, loop=single_pass R=1)")
print(f"decode.temperature               {{temperature}}")
print("decode.seed_used                 0")
print(f"decode.seed_source               {{seed_source}}")
print("decode.wired_mib                 9252")
print("decode.prompt_tokens             27")
print(f"decode.generated_tokens          {{generated_tokens}}")
print("decode.decode_ms_per_tok         126.228")
print("decode.decode_tok_per_s          7.92")
print(f"decode.swapouts_delta            {{swapouts_delta}}")
print(f"decode.cold_slots                {{cold_slots}}")
print("decode.cold_ane_predictor        on (uses_ne=yes, compile_ms=170.3)")
print("decode.cold_hot_hits             13025")
print("decode.cold_cache_hits           877")
print("decode.cold_prefetch_hits        383")
print(f"decode.cold_sync_misses          {{sync_misses}}")
print(f"decode.cold_hit_rate             {{hit_rate}}")
print(f"decode.cold_bytes_read           {{bytes_read}}")
print("decode.cold_evictions            2294")
print("decode.phase.acquire_cold_us     84352.5")
print("decode.phase.acquire_cold_count  40")
print("decode.phase.drain_ane_us        38413.4")
print(f"decode.token_ids                 {{token_ids}}")
print("decode.text                      fn binary_search() {{}}")
print("decode.cold_sync_misses          999999")
print("decode.cold_slots                128")
print("decode.swapouts_delta            99")
print("decode.cold_bytes_read           1")
print("decode.token_ids                 [0]")
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class ColdRegressionGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="aminfer_m916_guard_"))
        self.argv_log = self.tmp_dir / "argv.json"
        self.fake_bin = _write_fake_aminfer(
            self.tmp_dir / "fake_aminfer.py",
            argv_log_path=self.argv_log,
        )
        self.model_dir = self.tmp_dir / "qwen4-35b-a3b"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.amf_path = self.model_dir / "model.amf"
        self.amf_path.write_bytes(b"AMF0")
        self.cold_media_path = self.model_dir / "model.cold.amf"
        self.cold_media_path.write_bytes(b"COLD")
        self.config_path = self.model_dir / "config.json"
        self.config_path.write_text("{}", encoding="utf-8")
        self.tokenizer_path = self.model_dir / "tokenizer.json"
        self.tokenizer_path.write_text("{}", encoding="utf-8")
        self.ple_dir = self.model_dir / "ple"
        self.ple_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _base_cli_args(
        self,
        *,
        mode_flag: str,
        baseline: pathlib.Path,
        extra: list[str] | None = None,
    ) -> list[str]:
        args = [
            "cold-regression-guard",
            mode_flag,
            str(baseline),
            "--aminfer-bin",
            str(self.fake_bin),
            "-m",
            str(self.amf_path),
            "--cold-media",
            str(self.cold_media_path),
        ]
        if extra:
            args.extend(extra)
        return args

    def test_rejects_auto_and_non_positive_cold_slots_and_non_greedy_flags(
        self,
    ) -> None:
        for bad_slots in (
            "auto",
            "AUTO",
            "Auto",
            "0",
            "-1",
            "512.0",
            "abc",
            "",
            0,
            -4,
            True,
        ):
            with self.assertRaises(
                ValueError, msg=f"expected ValueError for {bad_slots!r}"
            ):
                parse_cold_slots(bad_slots)

        for bad_temp in (0.6, -0.1, float("nan"), float("inf"), True, "0.2"):
            with self.assertRaises(
                ValueError, msg=f"expected ValueError for temp={bad_temp!r}"
            ):
                validate_temperature(bad_temp)

        for bad_extra in (
            ["--cold-slots", "128"],
            ["--cold-slots=128"],
            ["--temperature", "0.6"],
            ["--temperature=0.0"],
            ["-t", "0.0"],
            ["-t=0"],
            ["-t0.5"],
            ["--ane-policy", "off"],
            ["--ane-policy=off"],
            ["--cold-slots 128"],
        ):
            with self.assertRaises(
                ValueError, msg=f"expected ValueError for extra={bad_extra!r}"
            ):
                validate_extra_decode_args(bad_extra)

        baseline = self.tmp_dir / "never_written.json"
        for cli_extra in (
            ["--cold-slots", "auto"],
            ["--cold-slots", "AUTO"],
            ["--cold-slots", "0"],
            ["--cold-slots", "-1"],
            ["--temperature", "0.6"],
            ["--extra-decode-arg=--cold-slots=128"],
            ["--extra-decode-arg=-t"],
            ["--extra-decode-arg=--ane-policy=off"],
            ["--sync-misses-tol", "-1"],
            ["--bytes-read-tol", "-1"],
            ["--hit-rate-tol", "-0.1"],
        ):
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = cli_main(
                    self._base_cli_args(
                        mode_flag="--record", baseline=baseline, extra=cli_extra
                    )
                )
            self.assertEqual(
                rc, 2, msg=f"expected exit 2 for {cli_extra}, stderr={err.getvalue()}"
            )
            self.assertFalse(baseline.exists())

    def test_rejects_invalid_and_mismatched_baseline_json_on_verify(self) -> None:
        for bad_slots in ("auto", "AUTO", 0, -8):
            bad_base = self.tmp_dir / f"bad_slots_{bad_slots}.json"
            bad_base.write_text(
                json.dumps(
                    {
                        "schema": SCHEMA_VERSION,
                        "cold_slots": bad_slots,
                        "token_ids": [271, 760],
                        "cold_sync_misses": 10,
                        "cold_bytes_read": 1024,
                        "cold_hit_rate": 0.5,
                    }
                ),
                encoding="utf-8",
            )
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = cli_main(
                    self._base_cli_args(mode_flag="--verify", baseline=bad_base)
                )
            self.assertEqual(rc, 2)

        valid_base = self.tmp_dir / "valid_base.json"
        with redirect_stdout(io.StringIO()):
            rc = cli_main(
                self._base_cli_args(
                    mode_flag="--record",
                    baseline=valid_base,
                    extra=["--cold-slots", "512", "-n", "48", "--ane-policy", "auto"],
                )
            )
        self.assertEqual(rc, 0)

        for mismatch_extra in (
            ["--cold-slots", "1024", "-n", "48"],
            ["--cold-slots", "512", "-n", "64"],
            ["--cold-slots", "512", "-n", "48", "--ane-policy", "off"],
            ["--cold-slots", "512", "-n", "48", "--prompt", "different prompt"],
            ["--cold-slots", "512", "-n", "48", "--reasoning-effort", "none"],
        ):
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = cli_main(
                    self._base_cli_args(
                        mode_flag="--verify", baseline=valid_base, extra=mismatch_extra
                    )
                )
            self.assertEqual(
                rc, 2, msg=f"expected exit 2 for mismatch {mismatch_extra}"
            )

    def test_record_and_verify_roundtrip_stops_at_decode_text_and_writes_report(
        self,
    ) -> None:
        baseline = self.tmp_dir / "baseline.json"
        report_rec = self.tmp_dir / "record_report.json"
        report_ver = self.tmp_dir / "verify_report.json"

        out_rec = io.StringIO()
        with redirect_stdout(out_rec):
            rc_rec = cli_main(
                self._base_cli_args(
                    mode_flag="--record",
                    baseline=baseline,
                    extra=[
                        "-c",
                        str(self.config_path),
                        "-k",
                        str(self.tokenizer_path),
                        "--ple-dir",
                        str(self.ple_dir),
                        "--reasoning-effort",
                        "none",
                        "--extra-decode-arg=-V",
                        "--report-json",
                        str(report_rec),
                    ],
                )
            )
        self.assertEqual(rc_rec, 0, msg=out_rec.getvalue())
        self.assertTrue(baseline.is_file())
        self.assertTrue(report_rec.is_file())
        self.assertFalse((baseline.with_name(baseline.name + ".partial")).exists())
        self.assertFalse((report_rec.with_name(report_rec.name + ".partial")).exists())

        argv_recorded = json.loads(self.argv_log.read_text(encoding="utf-8"))
        self.assertEqual(argv_recorded[0], "decode")
        idx_slots = argv_recorded.index("--cold-slots")
        self.assertEqual(argv_recorded[idx_slots + 1], "512")
        idx_media = argv_recorded.index("--cold-media")
        self.assertEqual(argv_recorded[idx_media + 1], str(self.cold_media_path))
        self.assertIn("-t", argv_recorded)
        self.assertEqual(argv_recorded[argv_recorded.index("-t") + 1], "0")
        self.assertEqual(argv_recorded[argv_recorded.index("--ane-policy") + 1], "auto")
        self.assertEqual(
            argv_recorded[argv_recorded.index("--ple-dir") + 1], str(self.ple_dir)
        )
        self.assertEqual(
            argv_recorded[argv_recorded.index("--reasoning-effort") + 1], "none"
        )
        self.assertIn("-V", argv_recorded)

        base_doc = json.loads(baseline.read_text(encoding="utf-8"))
        self.assertEqual(base_doc["schema"], SCHEMA_VERSION)
        self.assertEqual(base_doc["model_id"], "qwen4-35b-a3b")
        self.assertEqual(base_doc["amf_name"], "model.amf")
        self.assertEqual(base_doc["cold_media_name"], "model.cold.amf")
        self.assertEqual(base_doc["cold_slots"], 512)
        self.assertEqual(base_doc["cold_sync_misses"], 755)
        self.assertEqual(base_doc["cold_bytes_read"], 4059168768)
        self.assertEqual(base_doc["cold_hit_rate"], 0.625)
        self.assertEqual(base_doc["swapouts_delta"], 0)
        self.assertEqual(base_doc["token_ids"], [271, 760, 709, 7620])
        self.assertEqual(base_doc["prompt"], DEFAULT_PROMPT)
        self.assertEqual(base_doc["telemetry"]["cold_prefetch_hits"], 383)
        self.assertEqual(base_doc["telemetry"]["cold_cache_hits"], 877)
        self.assertEqual(base_doc["telemetry"]["cold_hot_hits"], 13025)
        self.assertEqual(base_doc["telemetry"]["cold_evictions"], 2294)
        self.assertEqual(base_doc["telemetry"]["wired_mib"], 9252)
        self.assertEqual(base_doc["telemetry"]["phase"]["acquire_cold_count"], 40)

        volumes_prefix = "/".join(("", "Volumes", ""))
        users_prefix = "/".join(("", "Users", ""))
        base_txt = baseline.read_text(encoding="utf-8")
        self.assertNotIn(volumes_prefix, base_txt)
        self.assertNotIn(users_prefix, base_txt)

        out_ver = io.StringIO()
        with redirect_stdout(out_ver):
            rc_ver = cli_main(
                self._base_cli_args(
                    mode_flag="--verify",
                    baseline=baseline,
                    extra=[
                        "-c",
                        str(self.config_path),
                        "-k",
                        str(self.tokenizer_path),
                        "--ple-dir",
                        str(self.ple_dir),
                        "--reasoning-effort",
                        "none",
                        "--extra-decode-arg=-V",
                        "--report-json",
                        str(report_ver),
                    ],
                )
            )
        self.assertEqual(rc_ver, 0, msg=out_ver.getvalue())
        rep_doc = json.loads(report_ver.read_text(encoding="utf-8"))
        self.assertTrue(rep_doc["passed"])
        self.assertEqual(rep_doc["exit_code"], 0)
        self.assertEqual(rep_doc["observed_cold_slots"], 512)
        self.assertTrue(all(c["passed"] for c in rep_doc["checks"]))

    def test_catches_silent_clamping_swapouts_nonzero_exit_and_bad_stdout(self) -> None:
        baseline = self.tmp_dir / "baseline.json"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                cli_main(self._base_cli_args(mode_flag="--record", baseline=baseline)),
                0,
            )

        # 1. Silent R9 down-clamping (requested 512, runtime observed 128) fails BOTH record & verify.
        unwritten = self.tmp_dir / "clamped_baseline.json"
        clamp_report = self.tmp_dir / "clamp_report.json"
        with mock.patch.dict(os.environ, {"FAKE_COLD_SLOTS": "128"}):
            with redirect_stdout(io.StringIO()):
                rc_rec = cli_main(
                    self._base_cli_args(
                        mode_flag="--record",
                        baseline=unwritten,
                        extra=["--report-json", str(clamp_report)],
                    )
                )
            self.assertEqual(rc_rec, 1)
            self.assertFalse(unwritten.exists())
            self.assertIn("512", json.loads(clamp_report.read_text())["failures"][0])

            with redirect_stdout(io.StringIO()):
                rc_ver = cli_main(
                    self._base_cli_args(mode_flag="--verify", baseline=baseline)
                )
            self.assertEqual(rc_ver, 1)

        # 2. Swapouts delta != 0 fails record and verify.
        with mock.patch.dict(os.environ, {"FAKE_SWAPOUTS_DELTA": "3"}):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(mode_flag="--record", baseline=unwritten)
                    ),
                    1,
                )
                self.assertFalse(unwritten.exists())
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(mode_flag="--verify", baseline=baseline)
                    ),
                    1,
                )

        # 3. Non-zero subprocess exit (e.g. SwapOccurred) fails immediately with stderr snippet.
        fail_report = self.tmp_dir / "swap_err_report.json"
        with mock.patch.dict(
            os.environ,
            {"FAKE_EXIT_CODE": "1", "FAKE_STDERR": "error: SwapOccurred"},
        ):
            with redirect_stdout(io.StringIO()):
                rc_err = cli_main(
                    self._base_cli_args(
                        mode_flag="--verify",
                        baseline=baseline,
                        extra=["--report-json", str(fail_report)],
                    )
                )
            self.assertEqual(rc_err, 1)
            fail_doc = json.loads(fail_report.read_text(encoding="utf-8"))
            self.assertIn("SwapOccurred", fail_doc["stderr_snippet"])
            self.assertIn("SwapOccurred", fail_doc["failures"][0])

        # 4. Non-greedy temperature or seed_source in stdout fails closed.
        with mock.patch.dict(
            os.environ, {"FAKE_TEMPERATURE": "0.60", "FAKE_SEED_SOURCE": "rng"}
        ):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(mode_flag="--verify", baseline=baseline)
                    ),
                    1,
                )

        # 5. Missing required stdout keys fails closed with exit 1.
        with mock.patch.dict(os.environ, {"FAKE_OMIT_REQUIRED": "1"}):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(mode_flag="--verify", baseline=baseline)
                    ),
                    1,
                )

        # 6. Timeout fails closed with exit 1.
        with mock.patch.dict(os.environ, {"FAKE_SLEEP_S": "1.0"}):
            rep = run_cold_regression_guard(
                mode="verify",
                baseline_path=baseline,
                aminfer_bin=self.fake_bin,
                amf_path=self.amf_path,
                cold_media_path=self.cold_media_path,
                timeout_s=0.1,
            )
            self.assertFalse(rep.passed)
            self.assertEqual(rep.exit_code, 1)
            self.assertIn("timed out", rep.failures[0])

    def test_verify_independent_drift_failures_and_tolerances(self) -> None:
        baseline = self.tmp_dir / "baseline.json"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                cli_main(self._base_cli_args(mode_flag="--record", baseline=baseline)),
                0,
            )

        # 1. Single-token diff fails even when all telemetry tolerances are generous.
        with mock.patch.dict(os.environ, {"FAKE_TOKEN_IDS": "[271, 760, 999, 7620]"}):
            rep = run_cold_regression_guard(
                mode="verify",
                baseline_path=baseline,
                aminfer_bin=self.fake_bin,
                amf_path=self.amf_path,
                cold_media_path=self.cold_media_path,
                sync_misses_tol=100,
                bytes_read_tol=10**9,
                hit_rate_tol=0.5,
            )
            self.assertFalse(rep.passed)
            self.assertEqual(rep.exit_code, 1)
            self.assertTrue(any("index 2" in f for f in rep.failures))

        # 2. cold_sync_misses drift fails at tol=0, passes at tol=5.
        with mock.patch.dict(os.environ, {"FAKE_COLD_SYNC_MISSES": "760"}):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(mode_flag="--verify", baseline=baseline)
                    ),
                    1,
                )
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(
                            mode_flag="--verify",
                            baseline=baseline,
                            extra=["--sync-misses-tol", "5"],
                        )
                    ),
                    0,
                )

        # 3. cold_bytes_read drift fails at tol=0, passes within tol.
        with mock.patch.dict(os.environ, {"FAKE_COLD_BYTES_READ": "4059200000"}):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(mode_flag="--verify", baseline=baseline)
                    ),
                    1,
                )
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(
                            mode_flag="--verify",
                            baseline=baseline,
                            extra=["--bytes-read-tol", "31232"],
                        )
                    ),
                    0,
                )

        # 4. cold_hit_rate drift fails at tol=0.0, passes at tol=0.001 (IEEE-754 boundary check).
        with mock.patch.dict(os.environ, {"FAKE_COLD_HIT_RATE": "0.626"}):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(mode_flag="--verify", baseline=baseline)
                    ),
                    1,
                )
                self.assertEqual(
                    cli_main(
                        self._base_cli_args(
                            mode_flag="--verify",
                            baseline=baseline,
                            extra=["--hit-rate-tol", "0.001"],
                        )
                    ),
                    0,
                )

    def test_env_var_fallbacks_and_model_id_derivation(self) -> None:
        models_root = self.tmp_dir / "models_root"
        nested_dir = models_root / "amf" / "qwen4-35b-a3b"
        nested_dir.mkdir(parents=True, exist_ok=True)
        nested_amf = nested_dir / "model.amf"
        nested_amf.write_bytes(b"AMF0")
        baseline = self.tmp_dir / "env_baseline.json"

        fake_env = {
            "AMINFER_BIN": str(self.fake_bin),
            "AMINFER_MODELS_DIR": str(models_root),
            "AMINFER_COLD_MEDIA": str(self.cold_media_path),
            "AMINFER_CONFIG_JSON": str(self.config_path),
            "AMINFER_TOKENIZER_JSON": str(self.tokenizer_path),
            "AMINFER_PLE_DIR": str(self.ple_dir),
        }
        rep = run_cold_regression_guard(
            mode="record",
            baseline_path=baseline,
            env=fake_env,
        )
        self.assertTrue(rep.passed)
        self.assertEqual(rep.model_id, "qwen4-35b-a3b")

        volumes_prefix = "/".join(("", "Volumes", ""))
        users_prefix = "/".join(("", "Users", ""))
        self.assertEqual(
            derive_model_id(pathlib.Path("/tmp/my-custom.amf")), "my-custom"
        )
        with self.assertRaises(ValueError):
            derive_model_id(
                self.amf_path, explicit_model_id=volumes_prefix + "bad/model"
            )
        with self.assertRaises(ValueError):
            derive_model_id(self.amf_path, explicit_model_id=users_prefix + "bad/model")

    def test_parse_decode_stdout_stops_before_multiline_decode_text(self) -> None:
        stdout = "\n".join(
            [
                "decode.temperature               0.00",
                "decode.seed_source               greedy",
                "decode.swapouts_delta            0",
                "decode.cold_slots                512",
                "decode.cold_sync_misses          42",
                "decode.cold_hit_rate             0.812",
                "decode.cold_bytes_read           16777216",
                "decode.token_ids                 [10, 20, 30]",
                "decode.text                      Line 1",
                "decode.cold_sync_misses          999999",
                "decode.token_ids                 [1, 2]",
            ]
        )
        parsed = parse_decode_stdout(stdout)
        self.assertEqual(parsed.cold_sync_misses, 42)
        self.assertEqual(parsed.token_ids, (10, 20, 30))

    def test_source_hygiene_no_shell_exec_pickle_or_host_mount_paths(self) -> None:
        shell_true = "=".join(("shell", "True"))
        pickle_mod = "".join(("pic", "kle"))
        volumes_prefix = "/".join(("", "Volumes", ""))
        users_prefix = "/".join(("", "Users", ""))

        targets = [
            REPO_ROOT / "tools" / "src" / "aminfer_tools" / "cold_regression.py",
            REPO_ROOT / "tools" / "src" / "aminfer_tools" / "cli.py",
            REPO_ROOT / "justfile",
            pathlib.Path(__file__).resolve(),
        ]
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(shell_true, text, msg=f"forbidden {shell_true} in {path}")
            self.assertNotIn(
                volumes_prefix, text, msg=f"forbidden host mount path in {path}"
            )
            self.assertNotIn(
                users_prefix, text, msg=f"forbidden host user path in {path}"
            )
            if path.suffix == ".py":
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotEqual(alias.name, pickle_mod)
                    elif isinstance(node, ast.ImportFrom):
                        self.assertNotEqual(node.module, pickle_mod)
                    elif isinstance(node, ast.Call):
                        for kw in node.keywords:
                            if kw.arg == "shell":
                                self.assertIsInstance(kw.value, ast.Constant)
                                self.assertFalse(kw.value.value)


if __name__ == "__main__":
    unittest.main()
