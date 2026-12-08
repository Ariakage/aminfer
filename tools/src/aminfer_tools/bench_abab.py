"""Portable `A2` paired interleaved `ABAB` statistical benchmark driver (`ADR-0032`).

Executes paired `A, B, A, B, ...` command runs without shell invocation (`shell=False`),
extracts a scalar metric from stdout via regex or falls back to wall-clock elapsed
milliseconds, summarizes distribution statistics (`median`, `[min, max]`, `IQR`, `CV%`),
computes per-pair `B/A` ratios, and runs exact paired sign and Wilcoxon signed-rank tests.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shlex
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

MIN_RECOMMENDED_PAIRS = 5
DEFAULT_METRIC_REGEX = (
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:tok/s|ms)\b"
)
_SWAPOUTS_DELTA_RE = re.compile(r"swapouts_delta\s*[:=]?\s*(\d+)")
_TIE_EPS = 1e-12


@dataclass(frozen=True)
class SampleSummary:
    """Distribution summary for one arm or ratio vector."""

    n: int
    median: float
    min: float
    max: float
    q1: float
    q3: float
    iqr: float
    mean: float
    stdev: float
    cv_pct: float


@dataclass(frozen=True)
class SignTestSummary:
    """Exact two-sided paired binomial sign test."""

    b_better: int
    a_better: int
    ties: int
    n_effective: int
    p_two_sided: float


@dataclass(frozen=True)
class WilcoxonSummary:
    """Paired Wilcoxon signed-rank summary (exact DP for n<=40, normal fallback)."""

    n_nonzero: int
    w_plus: float
    w_minus: float
    w_stat: float
    p_two_sided: float
    method: str


@dataclass(frozen=True)
class RunRecord:
    """Single subprocess invocation record."""

    phase: str
    pair_index: int
    arm: str
    value: float
    elapsed_ms: float
    returncode: int
    swapouts_delta: int | None = None


@dataclass(frozen=True)
class AbabReport:
    """Complete `A2` ABAB benchmark report."""

    label_a: str
    label_b: str
    cmd_a: tuple[str, ...]
    cmd_b: tuple[str, ...]
    pairs: int
    warmup: int
    cooldown_s: float
    higher_is_better: bool
    metric_source: str
    metric_regex: str | None
    metric_unit: str
    summary_a: SampleSummary
    summary_b: SampleSummary
    ratio_b_over_a: SampleSummary
    directional_speedup: SampleSummary
    sign_test: SignTestSummary
    wilcoxon: WilcoxonSummary
    values_a: tuple[float, ...]
    values_b: tuple[float, ...]
    pair_ratios_b_over_a: tuple[float, ...]
    execution_order: tuple[str, ...]
    runs: tuple[RunRecord, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "schema_version": "abab-a2-v1",
            "label_a": self.label_a,
            "label_b": self.label_b,
            "cmd_a": list(self.cmd_a),
            "cmd_b": list(self.cmd_b),
            "pairs": self.pairs,
            "warmup": self.warmup,
            "cooldown_s": self.cooldown_s,
            "higher_is_better": self.higher_is_better,
            "metric_source": self.metric_source,
            "metric_regex": self.metric_regex,
            "metric_unit": self.metric_unit,
            "summary_a": asdict(self.summary_a),
            "summary_b": asdict(self.summary_b),
            "ratio_b_over_a": asdict(self.ratio_b_over_a),
            "directional_speedup": asdict(self.directional_speedup),
            "sign_test": asdict(self.sign_test),
            "wilcoxon": asdict(self.wilcoxon),
            "values_a": list(self.values_a),
            "values_b": list(self.values_b),
            "pair_ratios_b_over_a": list(self.pair_ratios_b_over_a),
            "execution_order": list(self.execution_order),
            "runs": [asdict(r) for r in self.runs],
            "warnings": list(self.warnings),
        }


def parse_command_spec(raw: str) -> list[str]:
    """Parse an argv command from either a JSON string list or shell-free `shlex` tokens."""
    stripped = raw.strip()
    if not stripped:
        raise ValueError("command specification cannot be empty")
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON command argv list: {exc}") from exc
        if not isinstance(parsed, list) or not parsed or not all(isinstance(x, str) and x for x in parsed):
            raise ValueError("JSON command argv must be a non-empty list of non-empty strings")
        return list(parsed)
    tokens = shlex.split(stripped)
    if not tokens:
        raise ValueError("command specification produced no tokens")
    return tokens


def compile_metric_regex(pattern: str | None) -> tuple[re.Pattern[str] | None, str | None, str]:
    """Resolve `--metric-regex` (`None` -> wall-clock ms, `'auto'` -> tok/s|ms)."""
    if pattern is None:
        return None, None, "ms"
    resolved = DEFAULT_METRIC_REGEX if pattern.strip().lower() == "auto" else pattern
    try:
        compiled = re.compile(resolved)
    except re.error as exc:
        raise ValueError(f"invalid --metric-regex {resolved!r}: {exc}") from exc
    if compiled.groups > 1:
        raise ValueError(
            f"--metric-regex may contain at most 1 capture group, got {compiled.groups}"
        )
    unit = "metric"
    if "tok/s" in resolved:
        unit = "tok/s"
    elif "ms" in resolved:
        unit = "ms"
    return compiled, resolved, unit


def extract_scalar_metric(
    stdout: str,
    regex: re.Pattern[str] | None,
    elapsed_ms: float,
) -> float:
    """Extract scalar metric from stdout via regex or fall back to wall-clock ms."""
    if regex is None:
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
            raise ValueError(f"invalid wall-clock elapsed_ms: {elapsed_ms!r}")
        return elapsed_ms
    matches = list(regex.finditer(stdout))
    if not matches:
        raise ValueError(f"metric regex {regex.pattern!r} matched no lines in stdout")
    last = matches[-1]
    raw_val = last.group(1) if regex.groups >= 1 else last.group(0)
    try:
        val = float(raw_val)
    except ValueError as exc:
        raise ValueError(f"matched token {raw_val!r} is not a finite float") from exc
    if not math.isfinite(val):
        raise ValueError(f"extracted metric value is non-finite: {val!r}")
    return val


def _percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Compute Type-7 linear-interpolated quantile at `q` in `[0, 1]`."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("cannot compute percentile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_samples(values: Sequence[float]) -> SampleSummary:
    """Compute median, `[min, max]`, IQR (`Q3 - Q1`), mean, stdev, and `CV%`."""
    if not values:
        raise ValueError("cannot summarize empty sample sequence")
    vals = [float(v) for v in values]
    ordered = sorted(vals)
    n = len(ordered)
    med = float(statistics.median(ordered))
    q1 = _percentile_linear(ordered, 0.25)
    q3 = _percentile_linear(ordered, 0.75)
    mean = float(statistics.fmean(ordered))
    stdev = float(statistics.stdev(ordered)) if n >= 2 else 0.0
    if stdev == 0.0:
        cv_pct = 0.0
    elif mean == 0.0:
        cv_pct = math.inf
    else:
        cv_pct = (stdev / abs(mean)) * 100.0
    return SampleSummary(
        n=n,
        median=med,
        min=ordered[0],
        max=ordered[-1],
        q1=q1,
        q3=q3,
        iqr=q3 - q1,
        mean=mean,
        stdev=stdev,
        cv_pct=cv_pct,
    )


def exact_paired_sign_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    higher_is_better: bool,
) -> SignTestSummary:
    """Compute exact two-sided binomial sign test over paired `(a_i, b_i)`."""
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("values_a and values_b must be non-empty and equal length")
    b_better = 0
    a_better = 0
    ties = 0
    for a, b in zip(values_a, values_b, strict=True):
        diff = (b - a) if higher_is_better else (a - b)
        if abs(diff) <= _TIE_EPS:
            ties += 1
        elif diff > 0.0:
            b_better += 1
        else:
            a_better += 1
    n_eff = b_better + a_better
    if n_eff == 0:
        return SignTestSummary(0, 0, ties, 0, 1.0)
    k = min(b_better, a_better)
    tail = sum(math.comb(n_eff, i) for i in range(k + 1))
    p_two = min(1.0, (2.0 * tail) / float(1 << n_eff))
    return SignTestSummary(
        b_better=b_better,
        a_better=a_better,
        ties=ties,
        n_effective=n_eff,
        p_two_sided=p_two,
    )


def wilcoxon_signed_rank(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    higher_is_better: bool,
) -> WilcoxonSummary:
    """Compute paired Wilcoxon signed-rank statistic and two-sided p-value."""
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("values_a and values_b must be non-empty and equal length")
    nonzero: list[tuple[float, float]] = []
    for a, b in zip(values_a, values_b, strict=True):
        d = (b - a) if higher_is_better else (a - b)
        if abs(d) > _TIE_EPS:
            nonzero.append((abs(d), d))
    m = len(nonzero)
    if m == 0:
        return WilcoxonSummary(0, 0.0, 0.0, 0.0, 1.0, "exact")

    nonzero.sort(key=lambda item: item[0])
    ranks: list[float] = [0.0] * m
    tie_counts: list[int] = []
    idx = 0
    while idx < m:
        end = idx + 1
        while end < m and abs(nonzero[end][0] - nonzero[idx][0]) <= _TIE_EPS:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for j in range(idx, end):
            ranks[j] = avg_rank
        if end - idx > 1:
            tie_counts.append(end - idx)
        idx = end

    w_plus = sum(r for (_, d), r in zip(nonzero, ranks, strict=True) if d > 0.0)
    w_minus = sum(r for (_, d), r in zip(nonzero, ranks, strict=True) if d < 0.0)
    w_stat = min(w_plus, w_minus)

    if m <= 40:
        # Exact null distribution over doubled integer ranks (`2 * rank`).
        r2 = [int(round(2.0 * r)) for r in ranks]
        total2 = sum(r2)
        target = int(round(2.0 * w_stat))
        if target * 2 == total2:
            p_two = 1.0
        else:
            dp = [0] * (total2 + 1)
            dp[0] = 1
            for w in r2:
                for s in range(total2, w - 1, -1):
                    dp[s] += dp[s - w]
            tail_count = sum(dp[: target + 1])
            p_two = min(1.0, (2.0 * tail_count) / float(1 << m))
        return WilcoxonSummary(m, w_plus, w_minus, w_stat, p_two, "exact")

    mean_w = m * (m + 1) / 4.0
    tie_corr = sum(t * t * t - t for t in tie_counts) / 48.0
    var_w = (m * (m + 1) * (2 * m + 1)) / 24.0 - tie_corr
    if var_w <= 0.0:
        p_two = 1.0
    else:
        z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
        z = max(0.0, z)
        p_two = min(1.0, math.erfc(z / math.sqrt(2.0)))
    return WilcoxonSummary(m, w_plus, w_minus, w_stat, p_two, "normal_approx")


def _extract_swapouts_delta(text: str) -> int | None:
    matches = _SWAPOUTS_DELTA_RE.findall(text)
    if not matches:
        return None
    return max(int(m) for m in matches)


def run_abab(
    cmd_a: Sequence[str],
    cmd_b: Sequence[str],
    *,
    pairs: int = 5,
    warmup: int = 1,
    cooldown_s: float = 0.0,
    metric_regex: str | None = None,
    higher_is_better: bool | None = None,
    label_a: str = "A",
    label_b: str = "B",
    metric_unit: str | None = None,
    timeout_s: float | None = None,
    require_zero_swap: bool = False,
    cwd: pathlib.Path | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> AbabReport:
    """Execute paired `A, B, A, B, ...` benchmark runs (`shell=False`) and summarize."""
    if not cmd_a or not all(isinstance(x, str) and x for x in cmd_a):
        raise ValueError("cmd_a must be a non-empty sequence of non-empty strings")
    if not cmd_b or not all(isinstance(x, str) and x for x in cmd_b):
        raise ValueError("cmd_b must be a non-empty sequence of non-empty strings")
    if pairs < 1:
        raise ValueError(f"pairs must be >= 1, got {pairs}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if not math.isfinite(cooldown_s) or cooldown_s < 0.0:
        raise ValueError(f"cooldown_s must be finite and >= 0, got {cooldown_s}")
    if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s <= 0.0):
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s}")

    compiled_re, resolved_pattern, inferred_unit = compile_metric_regex(metric_regex)
    if higher_is_better is None:
        if compiled_re is None:
            hib = False
        elif "ms" in (metric_unit or inferred_unit) and "tok/s" not in (metric_unit or inferred_unit):
            hib = False
        else:
            hib = True
    else:
        hib = higher_is_better

    unit = metric_unit or inferred_unit
    metric_source = "stdout_regex" if compiled_re is not None else "wall_clock_ms"

    warnings: list[str] = []
    if pairs < MIN_RECOMMENDED_PAIRS:
        warnings.append(
            f"pairs={pairs} is below ADR-0032 A2 recommended minimum of {MIN_RECOMMENDED_PAIRS} pairs"
        )

    runs: list[RunRecord] = []
    order: list[str] = []
    values_a: list[float] = []
    values_b: list[float] = []

    schedule: list[tuple[str, int, str, Sequence[str]]] = []
    for w_idx in range(warmup):
        schedule.append(("warmup", w_idx, label_a, cmd_a))
        schedule.append(("warmup", w_idx, label_b, cmd_b))
    for p_idx in range(pairs):
        schedule.append(("measure", p_idx, label_a, cmd_a))
        schedule.append(("measure", p_idx, label_b, cmd_b))

    for step_idx, (phase, p_idx, arm, argv) in enumerate(schedule):
        if step_idx > 0 and cooldown_s > 0.0:
            sleep_fn(cooldown_s)
        t0 = time.perf_counter_ns()
        proc = subprocess.run(
            list(argv),
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            cwd=str(cwd) if cwd is not None else None,
        )
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(
                f"{phase} pair {p_idx} arm {arm!r} exited {proc.returncode}: {err_tail}"
            )
        swap_delta = _extract_swapouts_delta(f"{proc.stdout}\n{proc.stderr}")
        if require_zero_swap and swap_delta is not None and swap_delta > 0:
            raise RuntimeError(
                f"{phase} pair {p_idx} arm {arm!r} reported swapouts_delta={swap_delta} (> 0)"
            )
        val = extract_scalar_metric(proc.stdout, compiled_re, elapsed_ms)
        order.append(f"{phase}-{p_idx}:{arm}")
        runs.append(
            RunRecord(
                phase=phase,
                pair_index=p_idx,
                arm=arm,
                value=val,
                elapsed_ms=elapsed_ms,
                returncode=proc.returncode,
                swapouts_delta=swap_delta,
            )
        )
        if phase == "measure":
            if arm == label_a:
                values_a.append(val)
            else:
                values_b.append(val)

    ratios: list[float] = []
    speedups: list[float] = []
    for idx, (a, b) in enumerate(zip(values_a, values_b, strict=True)):
        if a == 0.0 or b == 0.0:
            raise ValueError(
                f"cannot compute paired ratio at pair {idx} when value is 0 (a={a}, b={b})"
            )
        ratios.append(b / a)
        speedups.append((b / a) if hib else (a / b))

    return AbabReport(
        label_a=label_a,
        label_b=label_b,
        cmd_a=tuple(cmd_a),
        cmd_b=tuple(cmd_b),
        pairs=pairs,
        warmup=warmup,
        cooldown_s=cooldown_s,
        higher_is_better=hib,
        metric_source=metric_source,
        metric_regex=resolved_pattern,
        metric_unit=unit,
        summary_a=summarize_samples(values_a),
        summary_b=summarize_samples(values_b),
        ratio_b_over_a=summarize_samples(ratios),
        directional_speedup=summarize_samples(speedups),
        sign_test=exact_paired_sign_test(values_a, values_b, higher_is_better=hib),
        wilcoxon=wilcoxon_signed_rank(values_a, values_b, higher_is_better=hib),
        values_a=tuple(values_a),
        values_b=tuple(values_b),
        pair_ratios_b_over_a=tuple(ratios),
        execution_order=tuple(order),
        runs=tuple(runs),
        warnings=tuple(warnings),
    )


def format_markdown(report: AbabReport) -> str:
    """Format an `AbabReport` as a concise Markdown summary table."""
    direction = "higher is better" if report.higher_is_better else "lower is better"
    lines: list[str] = []
    for warn in report.warnings:
        lines.append(f"> WARNING: {warn}")
    lines.append(
        f"### A2 ABAB Benchmark Summary ({report.pairs} measured pairs, "
        f"{report.warmup} warmup pair(s), {report.metric_unit}, {direction})"
    )
    lines.append("")
    lines.append("| Arm / Ratio | N | Median | [Min, Max] | IQR | CV% |")
    lines.append("| --- | ---: | ---: | --- | ---: | ---: |")
    for name, s in (
        (report.label_a, report.summary_a),
        (report.label_b, report.summary_b),
    ):
        lines.append(
            f"| {name} | {s.n} | {s.median:.4f} | [{s.min:.4f}, {s.max:.4f}] | "
            f"{s.iqr:.4f} | {s.cv_pct:.2f}% |"
        )
    r = report.ratio_b_over_a
    lines.append(
        f"| Paired ratio `{report.label_b}/{report.label_a}` | {r.n} | {r.median:.4f}x | "
        f"[{r.min:.4f}x, {r.max:.4f}x] | {r.iqr:.4f} | {r.cv_pct:.2f}% |"
    )
    sp = report.directional_speedup
    lines.append(
        f"| Directional speedup (`{report.label_b}` vs `{report.label_a}`) | {sp.n} | "
        f"{sp.median:.4f}x | [{sp.min:.4f}x, {sp.max:.4f}x] | {sp.iqr:.4f} | {sp.cv_pct:.2f}% |"
    )
    lines.append("")
    st = report.sign_test
    wx = report.wilcoxon
    lines.append(
        f"- **Exact paired sign test:** `{report.label_b}` better `{st.b_better}/{st.n_effective}` "
        f"(ties={st.ties}), two-sided `p = {st.p_two_sided:.6g}`"
    )
    lines.append(
        f"- **Wilcoxon signed-rank ({wx.method}):** `n_nonzero={wx.n_nonzero}`, "
        f"`W+={wx.w_plus:.1f}`, `W-={wx.w_minus:.1f}`, `W={wx.w_stat:.1f}`, "
        f"two-sided `p = {wx.p_two_sided:.6g}`"
    )
    return "\n".join(lines)


def add_abab_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach `bench-abab` arguments to an ArgumentParser."""
    parser.add_argument(
        "--cmd-a",
        default=None,
        help="Command A (JSON argv array string or shell-quoted string parsed with shlex.split)",
    )
    parser.add_argument(
        "--cmd-b",
        default=None,
        help="Command B (JSON argv array string or shell-quoted string parsed with shlex.split)",
    )
    parser.add_argument("--label-a", default="A", help="Display label for arm A (default: A)")
    parser.add_argument("--label-b", default="B", help="Display label for arm B (default: B)")
    parser.add_argument(
        "--pairs",
        type=int,
        default=MIN_RECOMMENDED_PAIRS,
        help=f"Number of measured A/B pairs (default: {MIN_RECOMMENDED_PAIRS}; warns if < {MIN_RECOMMENDED_PAIRS})",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of discarded warmup A/B pairs before measurement (default: 1)",
    )
    parser.add_argument(
        "--cooldown-s",
        type=float,
        default=0.0,
        help="Thermal cooldown seconds between consecutive runs (default: 0.0)",
    )
    parser.add_argument(
        "--metric-regex",
        default=None,
        help=(
            "Regex with optional group 1 to extract scalar metric from stdout "
            "(or 'auto' for tok/s|ms); omit to measure wall-clock elapsed ms"
        ),
    )
    parser.add_argument(
        "--metric-unit",
        default=None,
        help="Optional metric unit label for Markdown/JSON summary",
    )
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument(
        "--higher-is-better",
        action="store_true",
        help="Interpret higher metric values as better (e.g. tok/s)",
    )
    direction.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Interpret lower metric values as better (e.g. ms)",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help="Optional per-run timeout in seconds",
    )
    parser.add_argument(
        "--require-zero-swap",
        action="store_true",
        help="Fail if command output reports swapouts_delta > 0",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Write complete JSON report to this path",
    )
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="Optional shared trailing args (after `--`) or `<cmd_a...> -- <cmd_b...>` when --cmd-a/--cmd-b are omitted",
    )


def _resolve_cli_commands(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> tuple[list[str], list[str]]:
    extra = list(getattr(args, "extra", []) or [])
    if extra and extra[0] == "--":
        extra = extra[1:]

    if args.cmd_a is not None and args.cmd_b is not None:
        cmd_a = parse_command_spec(args.cmd_a)
        cmd_b = parse_command_spec(args.cmd_b)
        if extra:
            cmd_a.extend(extra)
            cmd_b.extend(extra)
        return cmd_a, cmd_b

    if args.cmd_a is None and args.cmd_b is None and "--" in extra:
        sep = extra.index("--")
        cmd_a = extra[:sep]
        cmd_b = extra[sep + 1 :]
        if cmd_a and cmd_b:
            return cmd_a, cmd_b

    parser.error("must provide both --cmd-a and --cmd-b (or `-- <cmd_a...> -- <cmd_b...>`)")
    raise AssertionError("unreachable")


def run_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Execute `bench-abab` from parsed CLI arguments."""
    cmd_a, cmd_b = _resolve_cli_commands(parser, args)
    if args.higher_is_better:
        hib: bool | None = True
    elif args.lower_is_better:
        hib = False
    else:
        hib = None

    try:
        report = run_abab(
            cmd_a,
            cmd_b,
            pairs=args.pairs,
            warmup=args.warmup,
            cooldown_s=args.cooldown_s,
            metric_regex=args.metric_regex,
            higher_is_better=hib,
            label_a=args.label_a,
            label_b=args.label_b,
            metric_unit=args.metric_unit,
            timeout_s=args.timeout_s,
            require_zero_swap=bool(args.require_zero_swap),
        )
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"bench-abab error: {exc}", file=sys.stderr)
        return 2

    for warn in report.warnings:
        print(f"WARNING: {warn}", file=sys.stderr)

    print(format_markdown(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Portable A2 paired ABAB statistical benchmark driver.")
    add_abab_arguments(parser)
    args = parser.parse_args(argv)
    return run_args(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
