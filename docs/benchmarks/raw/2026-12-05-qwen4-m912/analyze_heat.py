"""Heat application evaluation (ADR-0030 pending item 1).

Compares the positional-uniform bootstrap split (hot = experts 0..95 per layer,
what the live model.amf + sidecar currently encode) against measured router-trace
heat, using the calibration traces themselves as the evaluation signal:

  1. Per-layer hot-set overlap between bootstrap and calibrated top-96.
  2. Counterfactual hot-hit-rate: fraction of all (step, layer, expert-in-top8)
     activations falling inside the hot set — for bootstrap vs calibrated heat.
     Uniform-random routing expectation is 96/256 = 0.375; the live system
     measured 0.244 end-to-end, evidencing decorrelation.
  3. OUT-OF-SAMPLE honesty: heat computed from odd-indexed prompts only,
     evaluated on even-indexed prompts (and vice versa, averaged) — the
     decision-grade number. In-sample coverage is also reported as the
     optimistic upper bound.
  4. Dead/specialist structure: how many experts never fire, top-8 mass share.

Outputs JSON + human summary; does NOT modify any artifact.
"""
import argparse
import json
import os
import pathlib
import sys
from collections import Counter, defaultdict

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]


def _default_calib_dir() -> pathlib.Path:
    if env_calib := os.environ.get("AMINFER_CALIB_DIR"):
        return pathlib.Path(env_calib)
    if env_model := os.environ.get("AMINFER_MODEL_DIR"):
        return pathlib.Path(env_model) / "calib"
    return SCRIPT_DIR / "calib"


def _default_heat_cur() -> pathlib.Path:
    if env_heat := os.environ.get("AMINFER_HEAT_CUR"):
        return pathlib.Path(env_heat)
    if env_model := os.environ.get("AMINFER_MODEL_DIR"):
        return pathlib.Path(env_model) / "heat.json"
    return SCRIPT_DIR / "heat.json"


def _default_coldmap() -> pathlib.Path:
    if env_coldmap := os.environ.get("AMINFER_COLDMAP"):
        return pathlib.Path(env_coldmap)
    if env_cold := os.environ.get("AMINFER_COLD_DIR"):
        return pathlib.Path(env_cold) / "model.coldmap.json"
    return REPO_ROOT / "amf-cold" / "qwen4-35b-a3b" / "model.coldmap.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate calibrated vs positional-uniform expert heat profiles."
    )
    parser.add_argument(
        "--calib-dir",
        type=pathlib.Path,
        default=_default_calib_dir(),
        help="Calibration directory containing per_prompt/*.jsonl (env: AMINFER_CALIB_DIR or AMINFER_MODEL_DIR/calib)",
    )
    parser.add_argument(
        "--heat-cur",
        type=pathlib.Path,
        default=_default_heat_cur(),
        help="Current positional-uniform heat.json path (env: AMINFER_HEAT_CUR or AMINFER_MODEL_DIR/heat.json)",
    )
    parser.add_argument(
        "--coldmap",
        type=pathlib.Path,
        default=_default_coldmap(),
        help="Artifact model.coldmap.json path (env: AMINFER_COLDMAP or AMINFER_COLD_DIR/model.coldmap.json)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Output evaluation JSON path (default: <calib-dir>/heat_eval.json)",
    )
    return parser

NUM_LAYERS = 40
NUM_EXPERTS = 256
HOT_PER_LAYER = 96
TOPK = 8

def load_trace(calib_dir: pathlib.Path):
    """Per-prompt traces live in calib/per_prompt/<pid>.jsonl (the merged file
    has no step field either — steps are positional: every 40 consecutive
    records = one forward step, strictly cyclic layer order 0..39)."""
    per_prompt = {}
    for f in sorted((calib_dir / 'per_prompt').glob('*.jsonl')):
        pid = f.stem
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        seq = [r['layer'] for r in rows]
        if seq != [i % NUM_LAYERS for i in range(len(seq))]:
            raise ValueError(f'{pid}: layer order not strictly cyclic')
        for i, r in enumerate(rows):
            r['prompt_id'] = pid
            r['step_idx'] = i // NUM_LAYERS
        per_prompt[pid] = rows
    recs = [r for rows in per_prompt.values() for r in rows]
    steps = {}
    for pid, rows in per_prompt.items():
        for i in range(0, len(rows), NUM_LAYERS):
            steps[(pid, i // NUM_LAYERS)] = {r['layer']: r['experts'][:TOPK] for r in rows[i:i+NUM_LAYERS]}
    return recs, steps

def counts_from(recs, pids=None):
    c = defaultdict(Counter)  # layer -> Counter(expert)
    for r in recs:
        if pids is not None and r.get('prompt_id') not in pids:
            continue
        for e in r['experts'][:TOPK]:
            c[r['layer']][e] += 1
    return c

def hot_set(cnt_layer, k=HOT_PER_LAYER):
    # top-k by count; ties broken by lower expert id (deterministic)
    ranked = sorted(range(NUM_EXPERTS), key=lambda e: (-cnt_layer.get(e, 0), e))
    return set(ranked[:k])

def hit_rate(steps, hot):
    tot = hit = 0
    for key, layers in steps.items():
        for l, experts in layers.items():
            for e in experts:
                tot += 1
                if e in hot[l]:
                    hit += 1
    return hit / max(tot, 1)

def main(argv=None):
    args = build_parser().parse_args(argv)
    calib_dir = args.calib_dir
    heat_cur_path = args.heat_cur
    coldmap_path = args.coldmap
    out_path = args.out or (calib_dir / 'heat_eval.json')

    if not (calib_dir / 'per_prompt').exists() or not list((calib_dir / 'per_prompt').glob('*.jsonl')):
        print("no per-prompt traces yet")
        return 1
    recs, steps = load_trace(calib_dir)
    pids = sorted({r.get('prompt_id', '?') for r in recs})
    print(f"trace: {len(recs)} records, {len(steps)} steps, {len(pids)} prompts")

    # The artifact ground truth is the COLD_EXPERT tags in model.amf itself
    # (== coldmap entries), NOT heat.json — heat.json is a positional-uniform
    # placeholder that was never retag-applied (cold 160..255 != artifact's
    # cold 96..255). Verified 2026-12-05: artifact split is strictly positional.
    coldmap = json.loads(coldmap_path.read_text(encoding='utf-8'))
    artifact_cold = defaultdict(set)
    for name in coldmap['entries']:
        p = name.split('.')
        artifact_cold[int(p[1])].add(int(p[4]))
    positional = all(artifact_cold[l] == set(range(HOT_PER_LAYER, NUM_EXPERTS)) for l in range(NUM_LAYERS))
    cur_hot = {l: set(range(NUM_EXPERTS)) - artifact_cold[l] for l in range(NUM_LAYERS)}
    cur = json.loads(heat_cur_path.read_text(encoding='utf-8'))
    heatjson_matches_artifact = all(
        set(cur['layers'][l]['cold_experts']) == artifact_cold[l] for l in range(NUM_LAYERS))

    # full-corpus calibrated counts (same data heat_calibrated.json was built from)
    cnt_full = counts_from(recs)
    new_hot = {l: hot_set(cnt_full[l]) for l in range(NUM_LAYERS)}

    # overlap
    overlaps = [len(cur_hot[l] & new_hot[l]) for l in range(NUM_LAYERS)]
    # dead experts
    dead = {l: sorted(e for e in range(NUM_EXPERTS) if cnt_full[l].get(e, 0) == 0) for l in range(NUM_LAYERS)}
    dead_counts = [len(dead[l]) for l in range(NUM_LAYERS)]

    hr_cur = hit_rate(steps, cur_hot)
    hr_new_insample = hit_rate(steps, new_hot)

    # out-of-sample: split prompts alternately
    pids_a, pids_b = set(pids[::2]), set(pids[1::2])
    def half_eval(train_pids, test_pids):
        cnt_tr = counts_from(recs, train_pids)
        hot_tr = {l: hot_set(cnt_tr[l]) for l in range(NUM_LAYERS)}
        steps_te = {k: v for k, v in steps.items() if k[0] in test_pids}
        return hit_rate(steps_te, hot_tr)
    oos = (half_eval(pids_a, pids_b) + half_eval(pids_b, pids_a)) / 2
    # same-protocol baseline: bootstrap evaluated the same way (split-independent)
    steps_te_all = steps
    hr_cur_same = hr_cur  # positional hot is split-independent

    report = {
        'prompts': len(pids), 'steps': len(steps), 'records': len(recs),
        'artifact_split_is_positional': positional,
        'heatjson_placeholder_matches_artifact': heatjson_matches_artifact,
        'hot_set_overlap_per_layer': {'mean': sum(overlaps)/len(overlaps), 'min': min(overlaps), 'max': max(overlaps)},
        'dead_experts_per_layer': {'mean': sum(dead_counts)/len(dead_counts), 'min': min(dead_counts), 'max': max(dead_counts)},
        'counterfactual_hot_hit_rate': {
            'bootstrap_positional': round(hr_cur, 4),
            'calibrated_in_sample_upper_bound': round(hr_new_insample, 4),
            'calibrated_out_of_sample': round(oos, 4),
            'uniform_random_expectation': round(HOT_PER_LAYER/NUM_EXPERTS, 4),
        },
    }
    # hot-count sweep: wired cost vs hit rate. Per-expert triple ~= 1.72 MiB
    # cold-tier bytes (measured 10.55 GiB / 6400 cold triples); hot tier wired
    # cost ~= k x 40 layers x 1.72 MiB. Out-of-sample uses the same split protocol.
    sweep = {}
    for k in (48, 64, 80, 96, 128, 160):
        hot_in = {l: hot_set(cnt_full[l], k) for l in range(NUM_LAYERS)}
        insample = hit_rate(steps, hot_in)
        def half_eval_k(train_pids, test_pids):
            cnt_tr = counts_from(recs, train_pids)
            hot_tr = {l: hot_set(cnt_tr[l], k) for l in range(NUM_LAYERS)}
            steps_te = {kk: v for kk, v in steps.items() if kk[0] in test_pids}
            return hit_rate(steps_te, hot_tr)
        oos_k = (half_eval_k(pids_a, pids_b) + half_eval_k(pids_b, pids_a)) / 2
        sweep[str(k)] = {
            'in_sample': round(insample, 4),
            'out_of_sample': round(oos_k, 4),
            'wired_expert_gib_approx': round(k * NUM_LAYERS * 1.72 / 1024, 2),
        }
    report['hot_count_sweep'] = sweep

    # per-layer adaptive allocation: hot tags are per-tensor, so the uniform
    # 96-per-layer constraint is a policy choice, not an engine requirement.
    # Given the SAME total budget (96 x 40 = 3840 hot triples), globally
    # greedy top-by-count allocation is coverage-optimal. Quantify the gain.
    budget = HOT_PER_LAYER * NUM_LAYERS
    flat = []
    for l in range(NUM_LAYERS):
        for e in range(NUM_EXPERTS):
            flat.append((cnt_full[l].get(e, 0), l, e))
    flat.sort(key=lambda t: (-t[0], t[1], t[2]))
    adapt_hot = defaultdict(set)
    for c, l, e in flat[:budget]:
        adapt_hot[l].add(e)
    hr_adapt_insample = hit_rate(steps, adapt_hot)
    per_layer_counts = sorted((len(adapt_hot[l]) for l in range(NUM_LAYERS)))
    report['adaptive_allocation_same_budget'] = {
        'in_sample_hit_rate': round(hr_adapt_insample, 4),
        'uniform96_in_sample': round(hr_new_insample, 4),
        'hot_count_per_layer_min_max': [per_layer_counts[0], per_layer_counts[-1]],
        'note': 'out-of-sample for adaptive not computed here (in-sample gap size decides whether it is worth engine-policy discussion)',
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
