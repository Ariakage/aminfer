"""Deterministic fixed-slot cold-expert regression guard for `aminfer decode` (M9.16, C33).

Pure standard-library Python implementation (ADR-0001). Invokes `aminfer decode`
with `shell=False`, a fixed positive `--cold-slots` pool, and greedy
`--temperature 0` (`-t 0`), parses structured `decode.*` stdout metrics strictly
before `decode.text`, fails closed on clamping / swap / telemetry / token drift,
and persists portable baselines and reports atomically without host mount paths.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import pathlib
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

SCHEMA_VERSION = "cold-regression-v1"
DEFAULT_COLD_SLOTS = 512
DEFAULT_TEMPERATURE = 0.0
DEFAULT_ANE_POLICY = "auto"
VALID_ANE_POLICIES: tuple[str, ...] = ("auto", "always", "off")
DEFAULT_MAX_TOKENS = 64
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_PROMPT = "Write an idiomatic Rust binary search function over a sorted i32 slice with unit tests."

REQUIRED_DECODE_KEYS: tuple[str, ...] = (
    "token_ids",
    "cold_slots",
    "cold_sync_misses",
    "cold_hit_rate",
    "cold_bytes_read",
    "swapouts_delta",
    "temperature",
    "seed_source",
)

_FORBIDDEN_EXTRA_FLAGS: frozenset[str] = frozenset(
    {"--cold-slots", "--temperature", "-t", "--ane-policy"}
)
_FORBIDDEN_HOST_PREFIXES: tuple[str, str] = (
    "/".join(("", "Volumes", "")),
    "/".join(("", "Users", "")),
)
_DECODE_LINE_RE = re.compile(r"^decode\.([A-Za-z0-9_.]+)\s+(.*)$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_GENERIC_MODEL_STEMS: frozenset[str] = frozenset({"model", "weights", "backbone", ""})


@dataclass(frozen=True)
class ParsedDecodeOutput:
    """Structured telemetry parsed from `aminfer decode` lines prior to `decode.text`."""

    token_ids: tuple[int, ...]
    cold_slots: int
    cold_sync_misses: int
    cold_hit_rate: float
    cold_bytes_read: int
    swapouts_delta: int
    temperature: float
    seed_source: str
    cold_prefetch_hits: int | None = None
    cold_cache_hits: int | None = None
    cold_hot_hits: int | None = None
    cold_evictions: int | None = None
    cold_ane_predictor: str | None = None
    wired_mib: int | None = None
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    decode_tok_per_s: float | None = None
    decode_ms_per_tok: float | None = None
    prefill_ms: float | None = None
    cold_prefetch_hit_rate: float | None = None
    cold_prefetch_wait_us: float | None = None
    cold_sync_miss_wait_us: float | None = None
    cold_acquire_wall_us: float | None = None
    phase_timings: dict[str, int | float] = field(default_factory=dict)

    def required_metrics_dict(self) -> dict[str, object]:
        """Return core deterministic regression metrics as JSON-ready dictionary."""
        return {
            "token_ids": list(self.token_ids),
            "cold_slots": self.cold_slots,
            "cold_sync_misses": self.cold_sync_misses,
            "cold_hit_rate": round(self.cold_hit_rate, 6),
            "cold_bytes_read": self.cold_bytes_read,
            "swapouts_delta": self.swapouts_delta,
            "temperature": self.temperature,
            "seed_source": self.seed_source,
        }

    def optional_telemetry_dict(self) -> dict[str, object]:
        """Return optional diagnostic telemetry present in `aminfer decode` stdout."""
        out: dict[str, object] = {}
        optional_fields: tuple[tuple[str, object], ...] = (
            ("cold_prefetch_hits", self.cold_prefetch_hits),
            ("cold_cache_hits", self.cold_cache_hits),
            ("cold_hot_hits", self.cold_hot_hits),
            ("cold_evictions", self.cold_evictions),
            ("cold_ane_predictor", self.cold_ane_predictor),
            ("wired_mib", self.wired_mib),
            ("prompt_tokens", self.prompt_tokens),
            ("generated_tokens", self.generated_tokens),
            ("decode_tok_per_s", self.decode_tok_per_s),
            ("decode_ms_per_tok", self.decode_ms_per_tok),
            ("prefill_ms", self.prefill_ms),
            ("cold_prefetch_hit_rate", self.cold_prefetch_hit_rate),
            ("cold_prefetch_wait_us", self.cold_prefetch_wait_us),
            ("cold_sync_miss_wait_us", self.cold_sync_miss_wait_us),
            ("cold_acquire_wall_us", self.cold_acquire_wall_us),
        )
        for key, value in optional_fields:
            if value is not None:
                out[key] = value
        if self.phase_timings:
            out["phase"] = dict(self.phase_timings)
        return out


@dataclass(frozen=True)
class ResolvedRuntimePaths:
    """Validated filesystem paths for `aminfer decode` invocation."""

    aminfer_bin: pathlib.Path
    amf_path: pathlib.Path
    cold_media_path: pathlib.Path
    config_path: pathlib.Path | None
    tokenizer_path: pathlib.Path | None
    ple_dir: pathlib.Path | None


@dataclass(frozen=True)
class ColdRegressionReport:
    """Machine-readable pass/fail report for record or verify mode."""

    schema: str
    mode: str
    passed: bool
    exit_code: int
    model_id: str
    requested_cold_slots: int
    observed_cold_slots: int | None
    baseline_cold_slots: int | None
    temperature: float
    ane_policy: str
    prompt: str
    max_tokens: int
    reasoning_effort: str | None
    subprocess_returncode: int | None
    elapsed_s: float
    host_swapouts_delta: int | None
    checks: tuple[dict[str, object], ...]
    failures: tuple[str, ...]
    warnings: tuple[str, ...]
    metrics: dict[str, object] | None
    telemetry: dict[str, object] | None
    stderr_snippet: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "schema": self.schema,
            "mode": self.mode,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "model_id": self.model_id,
            "requested_cold_slots": self.requested_cold_slots,
            "observed_cold_slots": self.observed_cold_slots,
            "baseline_cold_slots": self.baseline_cold_slots,
            "temperature": self.temperature,
            "ane_policy": self.ane_policy,
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "subprocess_returncode": self.subprocess_returncode,
            "elapsed_s": round(self.elapsed_s, 4),
            "host_swapouts_delta": self.host_swapouts_delta,
            "checks": list(self.checks),
            "failures": list(self.failures),
            "warnings": list(self.warnings),
            "metrics": self.metrics,
            "telemetry": self.telemetry,
            "stderr_snippet": self.stderr_snippet,
        }


def parse_cold_slots(raw: object) -> int:
    """Parse and strictly validate a fixed positive integer `--cold-slots` value.

    Rejects `'auto'` (case-insensitive), booleans, floats, non-integers, and `<= 0`.
    """
    if isinstance(raw, bool):
        raise ValueError(f"cold_slots must be a positive integer, got bool {raw!r}")
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise ValueError("cold_slots must be a positive integer, got empty string")
        if stripped.lower() == "auto":
            raise ValueError(
                "cold_slots='auto' is forbidden; fixed positive integer slot count is required"
            )
        if _INT_RE.fullmatch(stripped) is None:
            raise ValueError(f"cold_slots must be a positive integer, got {raw!r}")
        value = int(stripped, 10)
    elif isinstance(raw, int):
        value = raw
    else:
        raise ValueError(f"cold_slots must be a positive integer, got {raw!r}")
    if value <= 0:
        raise ValueError(
            f"cold_slots must be > 0 (0 triggers auto sizing), got {value}"
        )
    return value


def validate_temperature(raw: object) -> float:
    """Validate that decode temperature is finite and exactly `0.0` (greedy)."""
    if isinstance(raw, bool):
        raise ValueError(
            f"temperature must be 0.0 for greedy determinism, got bool {raw!r}"
        )
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"temperature must be 0.0 for greedy determinism, got {raw!r}"
        ) from exc
    if not math.isfinite(value) or value != 0.0:
        raise ValueError(f"greedy decode requires temperature == 0.0, got {raw!r}")
    return 0.0


def validate_ane_policy(policy: str) -> str:
    """Validate `--ane-policy` against `('auto', 'always', 'off')`."""
    if policy not in VALID_ANE_POLICIES:
        raise ValueError(
            f"ane_policy must be one of {VALID_ANE_POLICIES}, got {policy!r}"
        )
    return policy


def validate_extra_decode_args(extra_args: Sequence[str] | None) -> tuple[str, ...]:
    """Validate `--extra-decode-arg` tokens and reject guardrail flag overrides."""
    if not extra_args:
        return ()
    validated: list[str] = []
    for raw in extra_args:
        arg = str(raw)
        stripped = arg.strip()
        head = stripped.split(None, 1)[0] if stripped else ""
        for candidate in (stripped, head):
            if candidate in _FORBIDDEN_EXTRA_FLAGS:
                raise ValueError(
                    f"--extra-decode-arg cannot override guardrail flag {candidate!r}"
                )
            if candidate.startswith(
                ("--cold-slots=", "--temperature=", "-t=", "--ane-policy=")
            ):
                raise ValueError(
                    f"--extra-decode-arg cannot override guardrail flag in {arg!r}"
                )
            if candidate.startswith("-t") and len(candidate) > 2:
                raise ValueError(
                    f"--extra-decode-arg cannot override -t temperature flag in {arg!r}"
                )
        validated.append(arg)
    return tuple(validated)


def _validate_positive_int(raw: object, name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return raw


def _validate_non_negative_int(raw: object, name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return raw


def _validate_non_negative_float(raw: object, name: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be a non-negative finite float, got {raw!r}")
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a non-negative finite float, got {raw!r}"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {raw!r}")
    return value


def _assert_no_host_mount_paths(text: str, *, context: str) -> None:
    for prefix in _FORBIDDEN_HOST_PREFIXES:
        if prefix in text:
            raise ValueError(f"{context} must not contain host mount prefix {prefix!r}")


def _sanitize_extra_args_for_baseline(extra_args: Sequence[str]) -> list[str]:
    sanitized: list[str] = []
    for arg in extra_args:
        if any(prefix in arg for prefix in _FORBIDDEN_HOST_PREFIXES):
            sanitized.append(pathlib.Path(arg).name)
        else:
            sanitized.append(arg)
    return sanitized


def derive_model_id(
    amf_path: pathlib.Path, explicit_model_id: str | None = None
) -> str:
    """Derive a portable logical model identifier without host mount paths."""
    if explicit_model_id is not None:
        cleaned = explicit_model_id.strip()
        if not cleaned:
            raise ValueError("model_id must not be empty")
        _assert_no_host_mount_paths(cleaned, context="model_id")
        return cleaned
    stem = amf_path.stem
    if stem not in _GENERIC_MODEL_STEMS:
        candidate = stem
    else:
        candidate = amf_path.parent.name or stem or "unknown-model"
    _assert_no_host_mount_paths(candidate, context="model_id")
    return candidate


def _env_path(env: Mapping[str, str], var_name: str) -> pathlib.Path | None:
    val = env.get(var_name, "").strip()
    return pathlib.Path(val) if val else None


def resolve_runtime_paths(
    *,
    aminfer_bin: pathlib.Path | str | None = None,
    amf_path: pathlib.Path | str | None = None,
    cold_media_path: pathlib.Path | str | None = None,
    config_path: pathlib.Path | str | None = None,
    tokenizer_path: pathlib.Path | str | None = None,
    ple_dir: pathlib.Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> ResolvedRuntimePaths:
    """Resolve binary and artifact paths from CLI args, environment vars, and defaults."""
    environ = os.environ if env is None else env

    if aminfer_bin is not None:
        bin_p = pathlib.Path(aminfer_bin)
    else:
        env_bin = _env_path(environ, "AMINFER_BIN")
        if env_bin is not None:
            bin_p = env_bin
        else:
            cwd_bin = pathlib.Path("zig-out") / "bin" / "aminfer"
            repo_bin = (
                pathlib.Path(__file__).resolve().parents[3]
                / "zig-out"
                / "bin"
                / "aminfer"
            )
            bin_p = (
                cwd_bin
                if cwd_bin.is_file()
                else (repo_bin if repo_bin.is_file() else cwd_bin)
            )
    if not bin_p.is_file() or not os.access(bin_p, os.X_OK):
        raise FileNotFoundError(
            f"aminfer executable not found or not executable: {bin_p} "
            "(pass --aminfer-bin or set AMINFER_BIN)"
        )

    if amf_path is not None:
        amf_p = pathlib.Path(amf_path)
    else:
        env_amf = _env_path(environ, "AMINFER_AMF")
        if env_amf is not None:
            amf_p = env_amf
        else:
            models_dir = _env_path(environ, "AMINFER_MODELS_DIR")
            if models_dir is None:
                raise ValueError(
                    "missing model .amf path: pass -m/--amf, or set AMINFER_AMF / AMINFER_MODELS_DIR"
                )
            amf_sub = models_dir / "amf" / "qwen4-35b-a3b" / "model.amf"
            direct_sub = models_dir / "qwen4-35b-a3b" / "model.amf"
            amf_p = (
                amf_sub
                if amf_sub.is_file()
                else (direct_sub if direct_sub.is_file() else amf_sub)
            )
    if not amf_p.is_file():
        raise FileNotFoundError(f"AMF model file not found: {amf_p}")

    if cold_media_path is not None:
        cold_p = pathlib.Path(cold_media_path)
    else:
        env_cold = _env_path(environ, "AMINFER_COLD_MEDIA")
        if env_cold is None:
            raise ValueError(
                "missing cold-media sidecar path: pass --cold-media or set AMINFER_COLD_MEDIA"
            )
        cold_p = env_cold
    if not cold_p.is_file():
        raise FileNotFoundError(f"cold-media sidecar file not found: {cold_p}")

    cfg_p = (
        pathlib.Path(config_path)
        if config_path is not None
        else _env_path(environ, "AMINFER_CONFIG_JSON")
    )
    if cfg_p is not None and not cfg_p.is_file():
        raise FileNotFoundError(f"config.json override not found: {cfg_p}")

    tok_p = (
        pathlib.Path(tokenizer_path)
        if tokenizer_path is not None
        else _env_path(environ, "AMINFER_TOKENIZER_JSON")
    )
    if tok_p is not None and not tok_p.is_file():
        raise FileNotFoundError(f"tokenizer.json override not found: {tok_p}")

    ple_p = (
        pathlib.Path(ple_dir)
        if ple_dir is not None
        else _env_path(environ, "AMINFER_PLE_DIR")
    )
    if ple_p is not None and not ple_p.is_dir():
        raise FileNotFoundError(f"PLE directory override not found: {ple_p}")

    return ResolvedRuntimePaths(
        aminfer_bin=bin_p,
        amf_path=amf_p,
        cold_media_path=cold_p,
        config_path=cfg_p,
        tokenizer_path=tok_p,
        ple_dir=ple_p,
    )


def parse_vm_stat_swapouts() -> int | None:
    """Query macOS `vm_stat` and return cumulative `Swapouts` page count if available."""
    try:
        proc = subprocess.run(
            ["vm_stat"],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    match = re.search(r"Swapouts:\s+(\d+)\.", proc.stdout)
    return int(match.group(1), 10) if match is not None else None


def _parse_int_strict(raw: str, key: str) -> int:
    s = raw.strip()
    if _INT_RE.fullmatch(s) is None:
        raise ValueError(f"invalid integer for decode.{key}: {raw!r}")
    return int(s, 10)


def _parse_float_strict(raw: str, key: str) -> float:
    s = raw.strip()
    try:
        value = float(s)
    except ValueError as exc:
        raise ValueError(f"invalid float for decode.{key}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite float for decode.{key}: {raw!r}")
    return value


def _parse_token_ids(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not (s.startswith("[") and s.endswith("]")):
        raise ValueError(f"decode.token_ids must be bracketed list, got {raw!r}")
    inner = s[1:-1].strip()
    if not inner:
        return ()
    tokens: list[int] = []
    for part in inner.split(","):
        elem = part.strip()
        if _INT_RE.fullmatch(elem) is None:
            raise ValueError(f"invalid token id {elem!r} in decode.token_ids")
        tok = int(elem, 10)
        if tok < 0:
            raise ValueError(f"negative token id {tok} in decode.token_ids")
        tokens.append(tok)
    return tuple(tokens)


def parse_decode_stdout(stdout: str) -> ParsedDecodeOutput:
    """Parse `aminfer decode` metrics strictly from lines preceding `decode.text`."""
    values: dict[str, object] = {}
    phase_timings: dict[str, int | float] = {}

    for raw_line in stdout.splitlines():
        line = raw_line.rstrip("\r")
        if line == "decode.text" or (
            line.startswith("decode.text") and len(line) > 11 and line[11].isspace()
        ):
            break
        match = _DECODE_LINE_RE.match(line)
        if match is None:
            continue
        key = match.group(1)
        val_raw = match.group(2).strip()
        if key == "token_ids":
            values[key] = _parse_token_ids(val_raw)
        elif key in (
            "cold_slots",
            "cold_sync_misses",
            "cold_bytes_read",
            "swapouts_delta",
            "cold_prefetch_hits",
            "cold_cache_hits",
            "cold_hot_hits",
            "cold_evictions",
            "wired_mib",
            "prompt_tokens",
            "generated_tokens",
        ):
            values[key] = _parse_int_strict(val_raw, key)
        elif key in (
            "cold_hit_rate",
            "temperature",
            "decode_tok_per_s",
            "decode_ms_per_tok",
            "prefill_ms",
            "cold_prefetch_hit_rate",
            "cold_prefetch_wait_us",
            "cold_sync_miss_wait_us",
            "cold_acquire_wall_us",
        ):
            values[key] = _parse_float_strict(val_raw, key)
        elif key in ("seed_source", "cold_ane_predictor"):
            values[key] = val_raw
        elif key.startswith("phase."):
            phase_name = key[6:]
            if _INT_RE.fullmatch(val_raw) is not None:
                phase_timings[phase_name] = int(val_raw, 10)
            else:
                phase_timings[phase_name] = _parse_float_strict(val_raw, key)

    missing = [k for k in REQUIRED_DECODE_KEYS if k not in values]
    if missing:
        raise ValueError(
            "missing required aminfer decode stdout keys before decode.text: "
            + ", ".join(f"decode.{k}" for k in missing)
        )

    return ParsedDecodeOutput(
        token_ids=values["token_ids"],  # type: ignore[arg-type]
        cold_slots=values["cold_slots"],  # type: ignore[arg-type]
        cold_sync_misses=values["cold_sync_misses"],  # type: ignore[arg-type]
        cold_hit_rate=values["cold_hit_rate"],  # type: ignore[arg-type]
        cold_bytes_read=values["cold_bytes_read"],  # type: ignore[arg-type]
        swapouts_delta=values["swapouts_delta"],  # type: ignore[arg-type]
        temperature=values["temperature"],  # type: ignore[arg-type]
        seed_source=values["seed_source"],  # type: ignore[arg-type]
        cold_prefetch_hits=values.get("cold_prefetch_hits"),  # type: ignore[arg-type]
        cold_cache_hits=values.get("cold_cache_hits"),  # type: ignore[arg-type]
        cold_hot_hits=values.get("cold_hot_hits"),  # type: ignore[arg-type]
        cold_evictions=values.get("cold_evictions"),  # type: ignore[arg-type]
        cold_ane_predictor=values.get("cold_ane_predictor"),  # type: ignore[arg-type]
        wired_mib=values.get("wired_mib"),  # type: ignore[arg-type]
        prompt_tokens=values.get("prompt_tokens"),  # type: ignore[arg-type]
        generated_tokens=values.get("generated_tokens"),  # type: ignore[arg-type]
        decode_tok_per_s=values.get("decode_tok_per_s"),  # type: ignore[arg-type]
        decode_ms_per_tok=values.get("decode_ms_per_tok"),  # type: ignore[arg-type]
        prefill_ms=values.get("prefill_ms"),  # type: ignore[arg-type]
        cold_prefetch_hit_rate=values.get("cold_prefetch_hit_rate"),  # type: ignore[arg-type]
        cold_prefetch_wait_us=values.get("cold_prefetch_wait_us"),  # type: ignore[arg-type]
        cold_sync_miss_wait_us=values.get("cold_sync_miss_wait_us"),  # type: ignore[arg-type]
        cold_acquire_wall_us=values.get("cold_acquire_wall_us"),  # type: ignore[arg-type]
        phase_timings=phase_timings,
    )


def atomic_write_json(path: pathlib.Path, payload: Mapping[str, object]) -> str:
    """Atomically write JSON via `<name>.partial` + `os.replace`, returning text."""
    out_p = pathlib.Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    partial = out_p.with_name(out_p.name + ".partial")
    try:
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, out_p)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return text


def load_and_validate_baseline(
    baseline_path: pathlib.Path,
    *,
    requested_cold_slots: int,
    requested_temperature: float,
    requested_ane_policy: str,
    requested_prompt: str,
    requested_max_tokens: int,
    requested_reasoning_effort: str | None,
) -> dict[str, object]:
    """Load baseline JSON and enforce strict fixed-slot, greedy, and config checks."""
    p = pathlib.Path(baseline_path)
    if not p.is_file():
        raise FileNotFoundError(f"baseline JSON not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid baseline JSON in {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"baseline JSON in {p} must be an object")

    if "schema" in raw and raw["schema"] != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported baseline schema {raw['schema']!r} (expected {SCHEMA_VERSION!r})"
        )

    base_slots = parse_cold_slots(raw.get("cold_slots"))
    if base_slots != requested_cold_slots:
        raise ValueError(
            f"baseline cold_slots={base_slots} does not match requested --cold-slots={requested_cold_slots}"
        )

    if "temperature" in raw:
        validate_temperature(raw["temperature"])

    if "ane_policy" in raw and raw["ane_policy"] != requested_ane_policy:
        raise ValueError(
            f"baseline ane_policy={raw['ane_policy']!r} does not match requested --ane-policy={requested_ane_policy!r}"
        )
    if "prompt" in raw and raw["prompt"] != requested_prompt:
        raise ValueError("baseline prompt does not match requested --prompt")
    if "max_tokens" in raw and raw["max_tokens"] != requested_max_tokens:
        raise ValueError(
            f"baseline max_tokens={raw['max_tokens']!r} does not match requested -n/--max-tokens={requested_max_tokens!r}"
        )
    if (
        "reasoning_effort" in raw
        and raw["reasoning_effort"] != requested_reasoning_effort
    ):
        raise ValueError(
            f"baseline reasoning_effort={raw['reasoning_effort']!r} does not match requested --reasoning-effort={requested_reasoning_effort!r}"
        )

    tok_raw = raw.get("token_ids")
    if not isinstance(tok_raw, list):
        raise ValueError("baseline token_ids must be a list of integers")
    token_ids: list[int] = []
    for item in tok_raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"invalid token id {item!r} in baseline token_ids")
        token_ids.append(item)

    sync_misses = _validate_non_negative_int(
        raw.get("cold_sync_misses"), "baseline.cold_sync_misses"
    )
    bytes_read = _validate_non_negative_int(
        raw.get("cold_bytes_read"), "baseline.cold_bytes_read"
    )
    hit_rate = _validate_non_negative_float(
        raw.get("cold_hit_rate"), "baseline.cold_hit_rate"
    )

    normalized = dict(raw)
    normalized["cold_slots"] = base_slots
    normalized["token_ids"] = token_ids
    normalized["cold_sync_misses"] = sync_misses
    normalized["cold_bytes_read"] = bytes_read
    normalized["cold_hit_rate"] = hit_rate
    return normalized


def build_decode_command(
    paths: ResolvedRuntimePaths,
    *,
    cold_slots: int,
    ane_policy: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str | None = None,
    extra_decode_args: Sequence[str] = (),
) -> list[str]:
    """Construct `aminfer decode` argv with separate space-separated guardrail flags."""
    cmd = [
        str(paths.aminfer_bin),
        "decode",
        "-m",
        str(paths.amf_path),
        "--cold-media",
        str(paths.cold_media_path),
        "--cold-slots",
        str(cold_slots),
        "-t",
        "0",
        "--ane-policy",
        ane_policy,
        "-p",
        prompt,
        "-n",
        str(max_tokens),
    ]
    if paths.config_path is not None:
        cmd.extend(["-c", str(paths.config_path)])
    if paths.tokenizer_path is not None:
        cmd.extend(["-k", str(paths.tokenizer_path)])
    if paths.ple_dir is not None:
        cmd.extend(["--ple-dir", str(paths.ple_dir)])
    if reasoning_effort is not None:
        cmd.extend(["--reasoning-effort", reasoning_effort])
    cmd.extend(extra_decode_args)
    return cmd


def _make_check(
    name: str,
    passed: bool,
    *,
    expected: object,
    actual: object,
    detail: str,
) -> dict[str, object]:
    return {
        "name": name,
        "passed": passed,
        "expected": expected,
        "actual": actual,
        "detail": detail,
    }


def _evaluate_runtime_invariants(
    parsed: ParsedDecodeOutput,
    *,
    requested_cold_slots: int,
    host_swapouts_delta: int | None,
    strict_host_swap: bool,
) -> tuple[list[dict[str, object]], list[str], list[str]]:
    checks: list[dict[str, object]] = []
    failures: list[str] = []
    warnings: list[str] = []

    slots_ok = parsed.cold_slots == requested_cold_slots
    slots_detail = (
        f"observed decode.cold_slots={parsed.cold_slots} matches requested {requested_cold_slots}"
        if slots_ok
        else (
            f"decode.cold_slots={parsed.cold_slots} != requested {requested_cold_slots} "
            "(silent R9 down-clamping or mismatched pool size)"
        )
    )
    checks.append(
        _make_check(
            "cold_slots_exact",
            slots_ok,
            expected=requested_cold_slots,
            actual=parsed.cold_slots,
            detail=slots_detail,
        )
    )
    if not slots_ok:
        failures.append(slots_detail)

    swap_ok = parsed.swapouts_delta == 0
    swap_detail = (
        "decode.swapouts_delta == 0"
        if swap_ok
        else f"decode.swapouts_delta={parsed.swapouts_delta} != 0"
    )
    checks.append(
        _make_check(
            "decode_zero_swap",
            swap_ok,
            expected=0,
            actual=parsed.swapouts_delta,
            detail=swap_detail,
        )
    )
    if not swap_ok:
        failures.append(swap_detail)

    if host_swapouts_delta is not None and host_swapouts_delta != 0:
        msg = f"host vm_stat swapouts delta={host_swapouts_delta} != 0 during decode"
        if strict_host_swap:
            checks.append(
                _make_check(
                    "host_zero_swap",
                    False,
                    expected=0,
                    actual=host_swapouts_delta,
                    detail=msg,
                )
            )
            failures.append(msg)
        else:
            warnings.append(msg)

    temp_ok = parsed.temperature == 0.0 and parsed.seed_source == "greedy"
    temp_detail = (
        "greedy decode confirmed (temperature=0.0, seed_source=greedy)"
        if temp_ok
        else f"expected temperature=0.0 and seed_source='greedy', got temperature={parsed.temperature}, seed_source={parsed.seed_source!r}"
    )
    checks.append(
        _make_check(
            "greedy_determinism",
            temp_ok,
            expected={"temperature": 0.0, "seed_source": "greedy"},
            actual={
                "temperature": parsed.temperature,
                "seed_source": parsed.seed_source,
            },
            detail=temp_detail,
        )
    )
    if not temp_ok:
        failures.append(temp_detail)

    if parsed.generated_tokens is not None and parsed.generated_tokens != len(
        parsed.token_ids
    ):
        tok_len_msg = f"decode.generated_tokens={parsed.generated_tokens} != len(decode.token_ids)={len(parsed.token_ids)}"
        checks.append(
            _make_check(
                "token_count_consistent",
                False,
                expected=parsed.generated_tokens,
                actual=len(parsed.token_ids),
                detail=tok_len_msg,
            )
        )
        failures.append(tok_len_msg)

    return checks, failures, warnings


def _evaluate_verify_checks(
    parsed: ParsedDecodeOutput,
    baseline: Mapping[str, object],
    *,
    requested_cold_slots: int,
    sync_misses_tol: int,
    bytes_read_tol: int,
    hit_rate_tol: float,
) -> tuple[list[dict[str, object]], list[str]]:
    checks: list[dict[str, object]] = []
    failures: list[str] = []

    base_tokens = list(baseline["token_ids"])  # type: ignore[arg-type]
    obs_tokens = list(parsed.token_ids)
    tokens_ok = obs_tokens == base_tokens
    if tokens_ok:
        tok_detail = f"100% exact token_ids match ({len(obs_tokens)} tokens)"
    elif len(obs_tokens) != len(base_tokens):
        tok_detail = f"token_ids length mismatch: observed {len(obs_tokens)} vs baseline {len(base_tokens)}"
    else:
        diff_idx = next(
            i for i, (a, b) in enumerate(zip(obs_tokens, base_tokens)) if a != b
        )
        tok_detail = (
            f"token_ids diverged at index {diff_idx}: observed {obs_tokens[diff_idx]} "
            f"vs baseline {base_tokens[diff_idx]}"
        )
    checks.append(
        _make_check(
            "token_ids_exact",
            tokens_ok,
            expected=len(base_tokens),
            actual=len(obs_tokens),
            detail=tok_detail,
        )
    )
    if not tokens_ok:
        failures.append(tok_detail)

    base_slots = int(baseline["cold_slots"])  # type: ignore[arg-type]
    slots_ok = parsed.cold_slots == base_slots == requested_cold_slots
    slots_detail = (
        f"cold_slots={parsed.cold_slots} matches baseline={base_slots} and requested={requested_cold_slots}"
        if slots_ok
        else f"cold_slots mismatch: observed={parsed.cold_slots}, baseline={base_slots}, requested={requested_cold_slots}"
    )
    checks.append(
        _make_check(
            "baseline_cold_slots_exact",
            slots_ok,
            expected=base_slots,
            actual=parsed.cold_slots,
            detail=slots_detail,
        )
    )
    if not slots_ok and slots_detail not in failures:
        failures.append(slots_detail)

    base_misses = int(baseline["cold_sync_misses"])  # type: ignore[arg-type]
    misses_delta = abs(parsed.cold_sync_misses - base_misses)
    misses_ok = misses_delta <= sync_misses_tol
    misses_detail = (
        f"cold_sync_misses={parsed.cold_sync_misses} vs baseline={base_misses} "
        f"(delta={misses_delta}, tol={sync_misses_tol})"
    )
    checks.append(
        _make_check(
            "cold_sync_misses",
            misses_ok,
            expected=f"{base_misses} +/- {sync_misses_tol}",
            actual=parsed.cold_sync_misses,
            detail=misses_detail,
        )
    )
    if not misses_ok:
        failures.append(misses_detail)

    base_bytes = int(baseline["cold_bytes_read"])  # type: ignore[arg-type]
    bytes_delta = abs(parsed.cold_bytes_read - base_bytes)
    bytes_ok = bytes_delta <= bytes_read_tol
    bytes_detail = (
        f"cold_bytes_read={parsed.cold_bytes_read} vs baseline={base_bytes} "
        f"(delta={bytes_delta}, tol={bytes_read_tol})"
    )
    checks.append(
        _make_check(
            "cold_bytes_read",
            bytes_ok,
            expected=f"{base_bytes} +/- {bytes_read_tol}",
            actual=parsed.cold_bytes_read,
            detail=bytes_detail,
        )
    )
    if not bytes_ok:
        failures.append(bytes_detail)

    obs_hr = round(parsed.cold_hit_rate, 3)
    base_hr = round(float(baseline["cold_hit_rate"]), 3)  # type: ignore[arg-type]
    hr_delta = round(abs(obs_hr - base_hr), 9)
    hr_ok = hr_delta <= hit_rate_tol
    hr_detail = (
        f"cold_hit_rate={obs_hr:.3f} vs baseline={base_hr:.3f} "
        f"(delta={hr_delta:.3f}, tol={hit_rate_tol:.3f})"
    )
    checks.append(
        _make_check(
            "cold_hit_rate",
            hr_ok,
            expected=f"{base_hr:.3f} +/- {hit_rate_tol:.3f}",
            actual=obs_hr,
            detail=hr_detail,
        )
    )
    if not hr_ok:
        failures.append(hr_detail)

    return checks, failures


def _build_baseline_payload(
    *,
    model_id: str,
    paths: ResolvedRuntimePaths,
    parsed: ParsedDecodeOutput,
    prompt: str,
    max_tokens: int,
    ane_policy: str,
    reasoning_effort: str | None,
    extra_decode_args: Sequence[str],
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema": SCHEMA_VERSION,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "model_id": model_id,
        "amf_name": paths.amf_path.name,
        "cold_media_name": paths.cold_media_path.name,
        "config_name": paths.config_path.name
        if paths.config_path is not None
        else None,
        "tokenizer_name": paths.tokenizer_path.name
        if paths.tokenizer_path is not None
        else None,
        "ple_dir_name": paths.ple_dir.name if paths.ple_dir is not None else None,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ane_policy": ane_policy,
        "reasoning_effort": reasoning_effort,
        "extra_decode_args": _sanitize_extra_args_for_baseline(extra_decode_args),
        "cold_slots": parsed.cold_slots,
        "token_ids": list(parsed.token_ids),
        "cold_sync_misses": parsed.cold_sync_misses,
        "cold_hit_rate": round(parsed.cold_hit_rate, 3),
        "cold_bytes_read": parsed.cold_bytes_read,
        "swapouts_delta": parsed.swapouts_delta,
        "seed_source": parsed.seed_source,
        "telemetry": parsed.optional_telemetry_dict(),
    }
    serialized = json.dumps(payload, indent=2)
    _assert_no_host_mount_paths(serialized, context="baseline.json")
    return payload


def _finalize_report(
    *,
    mode: str,
    passed: bool,
    model_id: str,
    requested_cold_slots: int,
    observed_cold_slots: int | None,
    baseline_cold_slots: int | None,
    temperature: float,
    ane_policy: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str | None,
    subprocess_returncode: int | None,
    elapsed_s: float,
    host_swapouts_delta: int | None,
    checks: Sequence[dict[str, object]],
    failures: Sequence[str],
    warnings: Sequence[str],
    metrics: dict[str, object] | None,
    telemetry: dict[str, object] | None,
    stderr_snippet: str,
    report_json_path: pathlib.Path | str | None,
) -> ColdRegressionReport:
    report = ColdRegressionReport(
        schema=SCHEMA_VERSION,
        mode=mode,
        passed=passed,
        exit_code=0 if passed else 1,
        model_id=model_id,
        requested_cold_slots=requested_cold_slots,
        observed_cold_slots=observed_cold_slots,
        baseline_cold_slots=baseline_cold_slots,
        temperature=temperature,
        ane_policy=ane_policy,
        prompt=prompt,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        subprocess_returncode=subprocess_returncode,
        elapsed_s=elapsed_s,
        host_swapouts_delta=host_swapouts_delta,
        checks=tuple(checks),
        failures=tuple(failures),
        warnings=tuple(warnings),
        metrics=metrics,
        telemetry=telemetry,
        stderr_snippet=stderr_snippet if not passed else "",
    )
    if report_json_path is not None:
        atomic_write_json(pathlib.Path(report_json_path), report.to_dict())
    return report


def run_cold_regression_guard(
    *,
    mode: str,
    baseline_path: pathlib.Path | str,
    aminfer_bin: pathlib.Path | str | None = None,
    amf_path: pathlib.Path | str | None = None,
    cold_media_path: pathlib.Path | str | None = None,
    config_path: pathlib.Path | str | None = None,
    tokenizer_path: pathlib.Path | str | None = None,
    ple_dir: pathlib.Path | str | None = None,
    model_id: str | None = None,
    cold_slots: object = str(DEFAULT_COLD_SLOTS),
    temperature: object = DEFAULT_TEMPERATURE,
    ane_policy: str = DEFAULT_ANE_POLICY,
    prompt: str = DEFAULT_PROMPT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    reasoning_effort: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    extra_decode_args: Sequence[str] = (),
    sync_misses_tol: int = 0,
    bytes_read_tol: int = 0,
    hit_rate_tol: float = 0.0,
    strict_host_swap: bool = False,
    report_json_path: pathlib.Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> ColdRegressionReport:
    """Execute deterministic fixed-slot cold-expert baseline record or regression verify."""
    if mode not in ("record", "verify"):
        raise ValueError(f"mode must be 'record' or 'verify', got {mode!r}")

    req_cold_slots = parse_cold_slots(cold_slots)
    req_temperature = validate_temperature(temperature)
    req_ane_policy = validate_ane_policy(ane_policy)
    req_max_tokens = _validate_positive_int(max_tokens, "max_tokens")
    req_timeout_s = _validate_non_negative_float(timeout_s, "timeout_s")
    if req_timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")
    req_sync_tol = _validate_non_negative_int(sync_misses_tol, "sync_misses_tol")
    req_bytes_tol = _validate_non_negative_int(bytes_read_tol, "bytes_read_tol")
    req_hr_tol = _validate_non_negative_float(hit_rate_tol, "hit_rate_tol")
    req_extra_args = validate_extra_decode_args(extra_decode_args)

    paths = resolve_runtime_paths(
        aminfer_bin=aminfer_bin,
        amf_path=amf_path,
        cold_media_path=cold_media_path,
        config_path=config_path,
        tokenizer_path=tokenizer_path,
        ple_dir=ple_dir,
        env=env,
    )
    resolved_model_id = derive_model_id(paths.amf_path, model_id)
    baseline_p = pathlib.Path(baseline_path)

    baseline: dict[str, object] | None = None
    if mode == "verify":
        baseline = load_and_validate_baseline(
            baseline_p,
            requested_cold_slots=req_cold_slots,
            requested_temperature=req_temperature,
            requested_ane_policy=req_ane_policy,
            requested_prompt=prompt,
            requested_max_tokens=req_max_tokens,
            requested_reasoning_effort=reasoning_effort,
        )
    baseline_slots = int(baseline["cold_slots"]) if baseline is not None else None  # type: ignore[arg-type]

    cmd = build_decode_command(
        paths,
        cold_slots=req_cold_slots,
        ane_policy=req_ane_policy,
        prompt=prompt,
        max_tokens=req_max_tokens,
        reasoning_effort=reasoning_effort,
        extra_decode_args=req_extra_args,
    )

    warnings: list[str] = []
    if (
        baseline is not None
        and "extra_decode_args" in baseline
        and list(req_extra_args) != list(baseline.get("extra_decode_args") or [])
    ):
        warnings.append(
            "extra_decode_args differ from recorded baseline; ensure ablation flags match"
        )

    common_report_kwargs: dict[str, object] = {
        "mode": mode,
        "model_id": resolved_model_id,
        "requested_cold_slots": req_cold_slots,
        "baseline_cold_slots": baseline_slots,
        "temperature": req_temperature,
        "ane_policy": req_ane_policy,
        "prompt": prompt,
        "max_tokens": req_max_tokens,
        "reasoning_effort": reasoning_effort,
        "warnings": warnings,
        "report_json_path": report_json_path,
    }

    vm_before = parse_vm_stat_swapouts()
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=req_timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_s = time.monotonic() - t0
        vm_after = parse_vm_stat_swapouts()
        host_swap = (
            max(0, vm_after - vm_before)
            if (vm_before is not None and vm_after is not None)
            else None
        )
        stderr_txt = (exc.stderr or "").strip() if isinstance(exc.stderr, str) else ""
        return _finalize_report(
            passed=False,
            observed_cold_slots=None,
            subprocess_returncode=None,
            elapsed_s=elapsed_s,
            host_swapouts_delta=host_swap,
            checks=(),
            failures=(f"aminfer decode timed out after {req_timeout_s:.1f}s",),
            metrics=None,
            telemetry=None,
            stderr_snippet=stderr_txt[-500:],
            **common_report_kwargs,  # type: ignore[arg-type]
        )

    elapsed_s = time.monotonic() - t0
    vm_after = parse_vm_stat_swapouts()
    host_swap = (
        max(0, vm_after - vm_before)
        if (vm_before is not None and vm_after is not None)
        else None
    )
    stderr_snippet = (
        proc.stderr.strip()[-500:]
        if proc.stderr.strip()
        else proc.stdout.strip()[-500:]
    )

    if proc.returncode != 0:
        return _finalize_report(
            passed=False,
            observed_cold_slots=None,
            subprocess_returncode=proc.returncode,
            elapsed_s=elapsed_s,
            host_swapouts_delta=host_swap,
            checks=(),
            failures=(
                f"aminfer decode failed with exit code {proc.returncode}: {stderr_snippet}",
            ),
            metrics=None,
            telemetry=None,
            stderr_snippet=stderr_snippet,
            **common_report_kwargs,  # type: ignore[arg-type]
        )

    try:
        parsed = parse_decode_stdout(proc.stdout)
    except ValueError as exc:
        return _finalize_report(
            passed=False,
            observed_cold_slots=None,
            subprocess_returncode=proc.returncode,
            elapsed_s=elapsed_s,
            host_swapouts_delta=host_swap,
            checks=(),
            failures=(f"failed to parse aminfer decode stdout: {exc}",),
            metrics=None,
            telemetry=None,
            stderr_snippet=stderr_snippet,
            **common_report_kwargs,  # type: ignore[arg-type]
        )

    checks, failures, rt_warnings = _evaluate_runtime_invariants(
        parsed,
        requested_cold_slots=req_cold_slots,
        host_swapouts_delta=host_swap,
        strict_host_swap=strict_host_swap,
    )
    warnings.extend(rt_warnings)

    if mode == "verify":
        assert baseline is not None
        verify_checks, verify_failures = _evaluate_verify_checks(
            parsed,
            baseline,
            requested_cold_slots=req_cold_slots,
            sync_misses_tol=req_sync_tol,
            bytes_read_tol=req_bytes_tol,
            hit_rate_tol=req_hr_tol,
        )
        checks.extend(verify_checks)
        failures.extend(verify_failures)

    passed = len(failures) == 0
    if mode == "record" and passed:
        baseline_payload = _build_baseline_payload(
            model_id=resolved_model_id,
            paths=paths,
            parsed=parsed,
            prompt=prompt,
            max_tokens=req_max_tokens,
            ane_policy=req_ane_policy,
            reasoning_effort=reasoning_effort,
            extra_decode_args=req_extra_args,
        )
        atomic_write_json(baseline_p, baseline_payload)

    return _finalize_report(
        passed=passed,
        observed_cold_slots=parsed.cold_slots,
        subprocess_returncode=proc.returncode,
        elapsed_s=elapsed_s,
        host_swapouts_delta=host_swap,
        checks=checks,
        failures=failures,
        metrics=parsed.required_metrics_dict(),
        telemetry=parsed.optional_telemetry_dict(),
        stderr_snippet=stderr_snippet,
        **common_report_kwargs,  # type: ignore[arg-type]
    )
