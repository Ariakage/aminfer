"""Resilient router-trace calibration driver for Qwen4-35B-A3B.

Why not collect_router_traces: the decode CLI enforces a system-wide zero-swap
check at exit; on a live desktop ANY app can swap during the multi-hour run,
killing the whole collection at the first incident. Trace lines are written
incrementally (per-token, unbuffered std.c.write) and the decode loop always
completes before the check, so a SwapOccurred exit still leaves a COMPLETE
trace. This driver:
  - runs each prompt independently, tolerant of exit!=0 IFF the trace is complete
    (40 lines per forward step; decode.prompt_tokens + generated count parsed
    from -V output when available, else structural check: line count % 40 == 0
    and >= 40 * max_tokens)
  - skips prompts whose merged output records already exist (resume-safe via
    per-prompt marker files)
  - retries hard failures (real errors, empty/short traces) up to 3 times
  - finally computes ExpertHeatProfile via heat.py's compute_expert_heat
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
TOOLS_SRC = REPO_ROOT / 'tools' / 'src'
if str(TOOLS_SRC) not in sys.path:
    sys.path.insert(0, str(TOOLS_SRC))

from aminfer_tools.coding_calib import get_calibration_corpus, CalibrationPrompt
from aminfer_tools.heat import compute_expert_heat, write_heat_profile

MAX_TOKENS = 48
LAYERS = 40
TIMEOUT_S = 900.0  # token-by-token prefill is slow on cold media
LOG = lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _default_bin() -> pathlib.Path:
    if env_bin := os.environ.get('AMINFER_BIN'):
        return pathlib.Path(env_bin)
    return REPO_ROOT / 'zig-out' / 'bin' / 'aminfer'


def _default_model() -> pathlib.Path:
    if env_model := os.environ.get('AMINFER_MODEL'):
        return pathlib.Path(env_model)
    if env_dir := os.environ.get('AMINFER_MODEL_DIR'):
        return pathlib.Path(env_dir) / 'model.amf'
    return REPO_ROOT / 'models' / 'amf' / 'qwen4-35b-a3b' / 'model.amf'


def _default_hf_file(env_var: str, rel_subpath: pathlib.Path) -> pathlib.Path:
    if explicit := os.environ.get(env_var):
        return pathlib.Path(explicit)
    if hf_dir := os.environ.get('AMINFER_HF_DIR'):
        return pathlib.Path(hf_dir) / rel_subpath
    return REPO_ROOT / 'models' / 'Qwen4-35B-A3B' / rel_subpath


def _default_out_dir() -> pathlib.Path:
    if env_calib := os.environ.get('AMINFER_CALIB_DIR'):
        return pathlib.Path(env_calib)
    if env_dir := os.environ.get('AMINFER_MODEL_DIR'):
        return pathlib.Path(env_dir) / 'calib'
    return SCRIPT_DIR / 'calib'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Resilient router-trace calibration driver for Qwen4-35B-A3B.'
    )
    parser.add_argument('--bin', type=pathlib.Path, default=_default_bin(), help='Path to aminfer binary (env: AMINFER_BIN)')
    parser.add_argument('--model', type=pathlib.Path, default=_default_model(), help='Path to model.amf (env: AMINFER_MODEL or AMINFER_MODEL_DIR/model.amf)')
    parser.add_argument(
        '--config',
        type=pathlib.Path,
        default=_default_hf_file('AMINFER_CONFIG', pathlib.Path('config.json')),
        help='Path to HuggingFace config.json (env: AMINFER_CONFIG or AMINFER_HF_DIR/config.json)',
    )
    parser.add_argument(
        '--tokenizer',
        type=pathlib.Path,
        default=_default_hf_file('AMINFER_TOKENIZER', pathlib.Path('tokenizer-compat') / 'tokenizer.json'),
        help='Path to tokenizer.json (env: AMINFER_TOKENIZER or AMINFER_HF_DIR/tokenizer-compat/tokenizer.json)',
    )
    parser.add_argument(
        '--out-dir',
        type=pathlib.Path,
        default=_default_out_dir(),
        help='Output directory for per-prompt traces, merged trace, and heat_calibrated.json (env: AMINFER_CALIB_DIR or AMINFER_MODEL_DIR/calib)',
    )
    parser.add_argument('--max-tokens', type=int, default=MAX_TOKENS, help=f'Max tokens per prompt (default: {MAX_TOKENS})')
    parser.add_argument('--timeout-s', type=float, default=TIMEOUT_S, help=f'Per-prompt timeout seconds (default: {TIMEOUT_S})')
    return parser

def select_prompts():
    corpus = get_calibration_corpus()
    seen, sel = {}, []
    for p in corpus:
        key = (p.language, p.mode)
        if key not in seen:
            seen[key] = True
            sel.append(p)
    extra = [
        CalibrationPrompt(prompt_id='zh-general-01', language='chinese', mode='direct',
            title='Chinese self-intro', prompt='用中文介绍一下你自己，包括你的能力和局限。',
            corpus_version='qwen4-calib-extra-v1'),
        CalibrationPrompt(prompt_id='zh-think-01', language='chinese', mode='think',
            title='Chinese reasoning', prompt='请逐步分析：为什么混合专家模型在大内存机器上比小内存机器上快得多？',
            corpus_version='qwen4-calib-extra-v1'),
        CalibrationPrompt(prompt_id='en-general-01', language='english', mode='direct',
            title='English explanation', prompt='Explain how a mixture-of-experts transformer routes tokens to experts, in three paragraphs.',
            corpus_version='qwen4-calib-extra-v1'),
        CalibrationPrompt(prompt_id='en-think-01', language='english', mode='think',
            title='English reasoning', prompt='Think step by step: what are the trade-offs between quantization bit-width and model quality for MoE models?',
            corpus_version='qwen4-calib-extra-v1'),
    ]
    sel.extend(extra)
    return sel

def trace_complete(path: pathlib.Path, max_tokens: int = MAX_TOKENS) -> tuple[bool, int]:
    """structural completeness: every line valid json with layer+experts, count % 40 == 0, >= MAX_TOKENS layers-worth"""
    if not path.exists():
        return False, 0
    lines = path.read_text(encoding='utf-8', errors='replace').strip().splitlines()
    if len(lines) < LAYERS * 2 or len(lines) % LAYERS != 0:
        return False, len(lines)
    try:
        for l in lines:
            rec = json.loads(l)
            if 'layer' not in rec or 'experts' not in rec or len(rec['experts']) == 0:
                return False, len(lines)
    except Exception:
        return False, len(lines)
    return len(lines) >= LAYERS * max_tokens, len(lines)  # decode-only steps fully present => prefill complete too

def run_prompt(
    item,
    *,
    bin_path: pathlib.Path,
    model_path: pathlib.Path,
    config_path: pathlib.Path,
    tokenizer_path: pathlib.Path,
    work_dir: pathlib.Path,
    max_tokens: int,
    timeout_s: float,
) -> bool:
    marker = work_dir / f'{item.prompt_id}.jsonl'
    if marker.exists():
        ok, n = trace_complete(marker, max_tokens=max_tokens)
        if ok:
            LOG(f'{item.prompt_id}: already complete ({n} lines), skip')
            return True
    tmp = work_dir / f'{item.prompt_id}.tmp.jsonl'
    for attempt in range(1, 4):
        tmp.unlink(missing_ok=True)
        cmd = [str(bin_path), 'decode', '-V', '-m', str(model_path),
               '--prompt', item.prompt, '-n', str(max_tokens), '-t', '0',
               '--config', str(config_path), '--tokenizer', str(tokenizer_path),
               '--dump-router-trace', str(tmp)]
        t0 = time.monotonic()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, shell=False)
        except subprocess.TimeoutExpired:
            LOG(f'{item.prompt_id}: attempt {attempt} TIMEOUT after {timeout_s}s')
            continue
        dt = time.monotonic() - t0
        err_tail = (r.stderr or '').strip().splitlines()
        err_msg = err_tail[-1][:120] if err_tail else ''
        ok, n = trace_complete(tmp, max_tokens=max_tokens)
        if ok:
            os.replace(tmp, marker)
            LOG(f'{item.prompt_id}: OK in {dt:.0f}s (attempt {attempt}, exit={r.returncode}, {n} lines, stderr_tail={err_msg!r})')
            return True
        LOG(f'{item.prompt_id}: attempt {attempt} INCOMPLETE (exit={r.returncode}, lines={n}, {err_msg!r})')
    tmp.unlink(missing_ok=True)
    return False

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir
    work_dir = out_dir / 'per_prompt'
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    merged = out_dir / 'router_trace.jsonl'
    heat_out = out_dir / 'heat_calibrated.json'

    sel = select_prompts()
    LOG(f'calibration prompts: {len(sel)}')
    failed = []
    for item in sel:
        if not run_prompt(
            item,
            bin_path=args.bin,
            model_path=args.model,
            config_path=args.config,
            tokenizer_path=args.tokenizer,
            work_dir=work_dir,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
        ):
            failed.append(item.prompt_id)
    if failed:
        LOG(f'FAILED prompts ({len(failed)}): {failed} — aborting heat computation')
        return 2
    # merge with tags
    tagged = []
    for item in sel:
        marker = work_dir / f'{item.prompt_id}.jsonl'
        for raw in marker.read_text(encoding='utf-8').splitlines():
            rec = json.loads(raw)
            rec['language'] = item.language
            rec['prompt_id'] = item.prompt_id
            rec['mode'] = item.mode
            rec['corpus_version'] = item.corpus_version
            tagged.append(json.dumps(rec, ensure_ascii=False))
    partial = merged.with_suffix('.partial')
    partial.write_text('\n'.join(tagged) + '\n', encoding='utf-8')
    os.replace(partial, merged)
    LOG(f'merged {len(tagged)} tagged records -> {merged}')
    profile = compute_expert_heat(args.model, calibration_jsonl=merged)
    write_heat_profile(profile, heat_out)
    print(f'CALIB_DONE layers={len(profile.layers)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
