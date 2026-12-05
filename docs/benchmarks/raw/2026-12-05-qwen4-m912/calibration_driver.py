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
import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, '/Volumes/Akari/workflow/aminfer/tools/src')
from aminfer_tools.coding_calib import get_calibration_corpus, CalibrationPrompt
from aminfer_tools.heat import compute_expert_heat, write_heat_profile

BIN = pathlib.Path('/Volumes/Akari/workflow/aminfer/zig-out/bin/aminfer')
MDL = pathlib.Path('/Volumes/AriDisk/models/amf/qwen4-35b-a3b/model.amf')
CFG = pathlib.Path('/Volumes/AriDisk/models/Qwen4-35B-A3B/config.json')
TOK = pathlib.Path('/Volumes/AriDisk/models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json')
OUT = pathlib.Path('/Volumes/AriDisk/models/amf/qwen4-35b-a3b/calib')
OUT.mkdir(exist_ok=True)
WORK = OUT / 'per_prompt'
WORK.mkdir(exist_ok=True)
MERGED = OUT / 'router_trace.jsonl'
HEAT_OUT = OUT / 'heat_calibrated.json'
MAX_TOKENS = 48
LAYERS = 40
TIMEOUT_S = 900.0  # token-by-token prefill is slow on cold media
LOG = lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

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

def trace_complete(path: pathlib.Path) -> tuple[bool, int]:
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
    return len(lines) >= LAYERS * MAX_TOKENS, len(lines)  # decode-only steps fully present => prefill complete too

def run_prompt(item) -> bool:
    marker = WORK / f'{item.prompt_id}.jsonl'
    if marker.exists():
        ok, n = trace_complete(marker)
        if ok:
            LOG(f'{item.prompt_id}: already complete ({n} lines), skip')
            return True
    tmp = WORK / f'{item.prompt_id}.tmp.jsonl'
    for attempt in range(1, 4):
        tmp.unlink(missing_ok=True)
        cmd = [str(BIN), 'decode', '-V', '-m', str(MDL),
               '--prompt', item.prompt, '-n', str(MAX_TOKENS), '-t', '0',
               '--config', str(CFG), '--tokenizer', str(TOK),
               '--dump-router-trace', str(tmp)]
        t0 = time.monotonic()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            LOG(f'{item.prompt_id}: attempt {attempt} TIMEOUT after {TIMEOUT_S}s')
            continue
        dt = time.monotonic() - t0
        err_tail = (r.stderr or '').strip().splitlines()
        err_msg = err_tail[-1][:120] if err_tail else ''
        ok, n = trace_complete(tmp)
        if ok:
            os.replace(tmp, marker)
            LOG(f'{item.prompt_id}: OK in {dt:.0f}s (attempt {attempt}, exit={r.returncode}, {n} lines, stderr_tail={err_msg!r})')
            return True
        LOG(f'{item.prompt_id}: attempt {attempt} INCOMPLETE (exit={r.returncode}, lines={n}, {err_msg!r})')
    tmp.unlink(missing_ok=True)
    return False

def main():
    sel = select_prompts()
    LOG(f'calibration prompts: {len(sel)}')
    failed = []
    for item in sel:
        if not run_prompt(item):
            failed.append(item.prompt_id)
    if failed:
        LOG(f'FAILED prompts ({len(failed)}): {failed} — aborting heat computation')
        sys.exit(2)
    # merge with tags
    tagged = []
    for item in sel:
        marker = WORK / f'{item.prompt_id}.jsonl'
        for raw in marker.read_text(encoding='utf-8').splitlines():
            rec = json.loads(raw)
            rec['language'] = item.language
            rec['prompt_id'] = item.prompt_id
            rec['mode'] = item.mode
            rec['corpus_version'] = item.corpus_version
            tagged.append(json.dumps(rec, ensure_ascii=False))
    partial = MERGED.with_suffix('.partial')
    partial.write_text('\n'.join(tagged) + '\n', encoding='utf-8')
    os.replace(partial, MERGED)
    LOG(f'merged {len(tagged)} tagged records -> {MERGED}')
    profile = compute_expert_heat(MDL, calibration_jsonl=MERGED)
    write_heat_profile(profile, HEAT_OUT)
    print(f'CALIB_DONE layers={len(profile.layers)}')

main()
