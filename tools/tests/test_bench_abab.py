"""Unit tests for the portable `A2` `bench-abab` statistical benchmark driver."""

from __future__ import annotations

import ast
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from aminfer_tools import bench_abab, cli


class TestBenchAbab(unittest.TestCase):
    def test_no_shell_true_in_bench_abab(self) -> None:
        src_path = pathlib.Path(bench_abab.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell":
                        self.assertIsInstance(kw.value, ast.Constant)
                        self.assertFalse(kw.value.value)

    def test_summary_math_and_paired_tests(self) -> None:
        s = bench_abab.summarize_samples([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(s.n, 5)
        self.assertAlmostEqual(s.median, 30.0, places=9)
        self.assertAlmostEqual(s.min, 10.0, places=9)
        self.assertAlmostEqual(s.max, 50.0, places=9)
        self.assertAlmostEqual(s.q1, 20.0, places=9)
        self.assertAlmostEqual(s.q3, 40.0, places=9)
        self.assertAlmostEqual(s.iqr, 20.0, places=9)
        self.assertAlmostEqual(s.mean, 30.0, places=9)
        expected_stdev = math.sqrt(250.0)
        self.assertAlmostEqual(s.stdev, expected_stdev, places=9)
        self.assertAlmostEqual(s.cv_pct, (expected_stdev / 30.0) * 100.0, places=9)

        a = [100.0, 102.0, 98.0, 101.0, 99.0]
        b = [120.0, 122.4, 117.6, 121.2, 118.8]
        st = bench_abab.exact_paired_sign_test(a, b, higher_is_better=True)
        self.assertEqual((st.b_better, st.a_better, st.ties, st.n_effective), (5, 0, 0, 5))
        self.assertAlmostEqual(st.p_two_sided, 2.0 / 32.0, places=9)

        wx = bench_abab.wilcoxon_signed_rank(a, b, higher_is_better=True)
        self.assertEqual(wx.method, "exact")
        self.assertEqual(wx.n_nonzero, 5)
        self.assertAlmostEqual(wx.w_plus, 15.0, places=9)
        self.assertAlmostEqual(wx.w_minus, 0.0, places=9)
        self.assertAlmostEqual(wx.w_stat, 0.0, places=9)
        self.assertAlmostEqual(wx.p_two_sided, 2.0 / 32.0, places=9)

        # Six positive pairs -> exact p = 2/64 = 0.03125
        st6 = bench_abab.exact_paired_sign_test(a + [100.0], b + [120.0], higher_is_better=True)
        self.assertAlmostEqual(st6.p_two_sided, 2.0 / 64.0, places=9)

        # Tied differences / equal arms -> p = 1.0
        wx_tie = bench_abab.wilcoxon_signed_rank([10.0, 10.0], [11.0, 9.0], higher_is_better=True)
        self.assertAlmostEqual(wx_tie.p_two_sided, 1.0, places=9)
        wx_zero = bench_abab.wilcoxon_signed_rank([10.0, 10.0], [10.0, 10.0], higher_is_better=True)
        self.assertAlmostEqual(wx_zero.p_two_sided, 1.0, places=9)

        # Large sample fallback (>40) uses normal approximation cleanly
        a_big = [100.0] * 45
        b_big = [110.0 + i * 0.1 for i in range(45)]
        wx_big = bench_abab.wilcoxon_signed_rank(a_big, b_big, higher_is_better=True)
        self.assertEqual(wx_big.method, "normal_approx")
        self.assertLess(wx_big.p_two_sided, 1e-6)

    def test_abab_interleaving_regex_extraction_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            log_file = tmp_dir / "order.log"
            json_out = tmp_dir / "abab_report.json"

            # Pure-Python mock command records arm call order and prints paired tok/s values.
            mock_code = (
                "import pathlib, sys; "
                "arm = sys.argv[1]; base = float(sys.argv[2]); log_p = pathlib.Path(sys.argv[3]); "
                "prev = log_p.read_text(encoding='utf-8').splitlines() if log_p.exists() else []; "
                "idx = sum(1 for line in prev if line == arm); "
                "log_p.write_text('\\n'.join(prev + [arm]) + '\\n', encoding='utf-8'); "
                "print(f'step={idx} metric={base + idx:.2f} tok/s')"
            )
            cmd_a = [sys.executable, "-c", mock_code, "A", "100.0", str(log_file)]
            cmd_b = [sys.executable, "-c", mock_code, "B", "150.0", str(log_file)]

            sleeps: list[float] = []
            report = bench_abab.run_abab(
                cmd_a,
                cmd_b,
                pairs=5,
                warmup=1,
                cooldown_s=0.25,
                metric_regex=r"metric=([0-9.]+)\s+tok/s",
                higher_is_better=True,
                label_a="baseline",
                label_b="candidate",
                sleep_fn=sleeps.append,
            )

            self.assertEqual(report.warnings, ())
            self.assertEqual(len(sleeps), 2 * (1 + 5) - 1)
            self.assertTrue(all(s == 0.25 for s in sleeps))

            # Verify true ABAB interleaving on disk across warmup + 5 measured pairs.
            recorded = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(recorded, ["A", "B"] * 6)
            self.assertEqual(
                report.execution_order,
                (
                    "warmup-0:baseline",
                    "warmup-0:candidate",
                    "measure-0:baseline",
                    "measure-0:candidate",
                    "measure-1:baseline",
                    "measure-1:candidate",
                    "measure-2:baseline",
                    "measure-2:candidate",
                    "measure-3:baseline",
                    "measure-3:candidate",
                    "measure-4:baseline",
                    "measure-4:candidate",
                ),
            )
            # Warmup pair (idx=0) discarded; measured indices 1..5 -> 101..105 vs 151..155
            self.assertEqual(report.values_a, (101.0, 102.0, 103.0, 104.0, 105.0))
            self.assertEqual(report.values_b, (151.0, 152.0, 153.0, 154.0, 155.0))
            self.assertAlmostEqual(report.summary_a.median, 103.0, places=9)
            self.assertAlmostEqual(report.summary_b.median, 153.0, places=9)
            self.assertAlmostEqual(report.ratio_b_over_a.median, 153.0 / 103.0, places=9)
            self.assertEqual(report.sign_test.b_better, 5)
            self.assertAlmostEqual(report.sign_test.p_two_sided, 0.0625, places=9)
            self.assertAlmostEqual(report.wilcoxon.p_two_sided, 0.0625, places=9)

            md = bench_abab.format_markdown(report)
            for token in ("Median", "[Min, Max]", "IQR", "CV%", "Paired ratio", "Exact paired sign test", "Wilcoxon"):
                self.assertIn(token, md)

            # Verify CLI wiring, JSON output, and auto/lower-is-better behavior.
            log_file.unlink()
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = cli.main(
                    [
                        "bench-abab",
                        "--cmd-a",
                        json.dumps(cmd_a),
                        "--cmd-b",
                        json.dumps(cmd_b),
                        "--pairs",
                        "3",
                        "--warmup",
                        "0",
                        "--metric-regex",
                        "auto",
                        "--higher-is-better",
                        "--json-out",
                        str(json_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("WARNING: pairs=3 is below ADR-0032 A2 recommended minimum of 5", err_buf.getvalue())
            self.assertIn("A2 ABAB Benchmark Summary (3 measured pairs", out_buf.getvalue())
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(payload["pairs"], 3)
            self.assertEqual(len(payload["warnings"]), 1)
            self.assertEqual(payload["values_a"], [100.0, 101.0, 102.0])
            self.assertEqual(payload["values_b"], [150.0, 151.0, 152.0])

    def test_wall_clock_fallback_and_cli_double_dash_mode(self) -> None:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = cli.main(
                [
                    "bench-abab",
                    "--pairs",
                    "2",
                    "--warmup",
                    "0",
                    "--lower-is-better",
                    "--",
                    sys.executable,
                    "-c",
                    "print('ok-a')",
                    "--",
                    sys.executable,
                    "-c",
                    "print('ok-b')",
                ]
            )
        self.assertEqual(rc, 0)
        text = out_buf.getvalue()
        self.assertIn("lower is better", text)
        self.assertIn("ms", text)

    def test_help_and_error_handling(self) -> None:
        help_buf = io.StringIO()
        with redirect_stdout(help_buf), self.assertRaises(SystemExit) as ctx:
            cli.main(["bench-abab", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        for flag in ("--cmd-a", "--cmd-b", "--pairs", "--warmup", "--cooldown-s", "--metric-regex", "--json-out"):
            self.assertIn(flag, help_buf.getvalue())

        with self.assertRaises(ValueError):
            bench_abab.run_abab([sys.executable, "-c", "pass"], [sys.executable, "-c", "pass"], pairs=0)

        with self.assertRaises(RuntimeError):
            bench_abab.run_abab(
                [sys.executable, "-c", "import sys; sys.exit(3)"],
                [sys.executable, "-c", "print('1.0 tok/s')"],
                pairs=1,
                warmup=0,
            )

        with self.assertRaises(ValueError):
            bench_abab.run_abab(
                [sys.executable, "-c", "print('no numbers here')"],
                [sys.executable, "-c", "print('10.0 tok/s')"],
                pairs=1,
                warmup=0,
                metric_regex=r"([0-9.]+)\s+tok/s",
            )

        with self.assertRaises(RuntimeError):
            bench_abab.run_abab(
                [sys.executable, "-c", "print('swapouts_delta 1\\n10.0 tok/s')"],
                [sys.executable, "-c", "print('swapouts_delta 0\\n12.0 tok/s')"],
                pairs=1,
                warmup=0,
                metric_regex=r"([0-9.]+)\s+tok/s",
                require_zero_swap=True,
            )


if __name__ == "__main__":
    unittest.main()
