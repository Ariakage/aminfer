# Raw run records — Qwen4-35B-A3B M9.12 cold-media, calibration, G18 verdict, calibrated-heat re-measurement

Captured 2026-12-05/06 on the 24 GB M4 desktop (busy-desktop memory regime, auto cold-slot sizing converged to `128` slots), ReleaseFast builds `e9a88f8`…`40dc736`. Summary tables and interpretation live in [`../../results.md`](../../results.md); this directory holds the complete unmodified raw artifacts behind them. File contents are byte-identical copies from the measurement harness output locations.

## M9.12 cold-media A/B (2026-12-05)

| file | content |
| --- | --- |
| `m912_ab_decode_usb_baseline.log` | complete `-V` telemetry, greedy Rust probe `-n 24 -t 0`, positional split, cold reads from USB disk (`1.86 tok/s`) |
| `m912_ab_decode_nvme_sidecar.log` | identical probe with `--cold-media` NVMe sidecar (`3.76 tok/s`, bit-exact `24/24`) |

## Router-trace calibration (2026-12-05, `22/22` prompts)

| file | content |
| --- | --- |
| `router_trace.jsonl` | merged tagged corpus — `87,880` layer-step records (`2,197` forward steps × `40` layers); each line `{"layer":…,"experts":[…8…],"language":…,"prompt_id":…,"mode":…,"corpus_version":…}`; steps are positional (every `40` consecutive lines = one step, strictly cyclic layer order) |
| `heat_calibrated.json` | schema-v1 measured heat profile consumed by the retag step (`ranked_hot_to_cold` + per-expert `counts` per layer) |
| `heat_eval.json` | decision analysis output of `analyze_heat.py` — counterfactual hit rates (in/out-of-sample), hot-count sweep, overlap and dead-expert statistics |
| `analyze_heat.py` | the exact analysis script (reproducibility) |
| `calibration_driver.py` / `calibration_driver.log` | the resilient per-prompt collection driver and its run log (`22/22` completions, timings, swap-tolerant acceptance evidence: several `exit=1` with `error: SwapOccurred` accepted because traces were complete — the swap counter is system-wide) |

## Heat application (2026-12-06)

| file | content |
| --- | --- |
| `apply_heat.log` | full pipeline log: CoW backup → retag (`11,520` hot / `19,200` cold tensors in `0.12 s`, metadata-only) → `verify-amf` (wired bytes unchanged `8,416,870,400`) → re-split (`10.55 GiB` in `43.6 s`) → remap decode proof |

## Calibrated-heat re-measurement (2026-12-06)

| file | content |
| --- | --- |
| `heat_rust24_exact_prompt.log` | **the decision-grade probe**: byte-identical prompt to the M9.12 A/B (`…Explain each step briefly.`), complete `-V` telemetry (`10.75 tok/s`, bit-exact `24/24` vs both baselines) |
| `heat_rust24_variant_prompt.log` | variant prompt (missing the suffix) — root-cause evidence for the initial token-mismatch harness bug; `13.98 tok/s`, diverging tokens explained by prompt text, not numerics |
| `heat_long64_en_probe.log` | `-n 64` English MoE-explanation probe, complete telemetry (`7.85 tok/s`; higher cold traffic/token due to more uniform routing) |
| `heat_gate_positional_vs_calibrated.log` | probe-4 numerics verdict: `quality-gate` positional-tagged backup vs calibrated artifact — `mean_kl=0.000000`, `top1=100%`, `greedy=8/8` |

## G18 fused-group q4-vs-bf16 quality A/B (2026-12-05/06)

| file | content |
| --- | --- |
| `g18_quality_gate.log` | complete quality-gate output: synthetic format ladder + `quality_gate.real` (`mean_kl=0.910`, `top1=57.4%`, teacher-forced alignment) + all 9 `quality_gate.multilang.*` per-language rows + policy line |
| `g18_sem_{cand,ref}_{rust,zh,py}.log` | the six semantic-probe decode logs (complete `-V` telemetry + generated text); note ref rust/py initially failed with system-wide `error: SwapOccurred` under desktop memory pressure and were rerun successfully — these are the rerun artifacts |
| `g18_suite_cand.json` / `g18_suite_ref.json` | full `eval-coding-suite` JSON reports (per-task pass/fail, error text, elapsed, swapouts) — cand `4/10`, ref `3/10` |
| `g18_suite_cand.log` / `g18_suite_ref.log` | identical JSON content (the CLI prints the same report to stdout; both preserved byte-exact for fidelity) |
| `g18_verify_{ref,cand}.log` | preflight `verify-amf` outputs for both artifacts |

## Notes

- `router_trace.jsonl` is `14.9 MB` uncompressed (≈`1.4 MB` gzip — git compresses it efficiently); it is the training input for the pending ANE predictor artifact (ADR-0030 item 2) as well as the heat analysis.
- The per-prompt unmerged traces (`calib/per_prompt/*.jsonl`, `22` files) additionally remain at `/Volumes/AriDisk/models/amf/qwen4-35b-a3b/calib/` outside the repository; the merged file here is the complete superset of their records plus prompt metadata tags.
- Backup artifacts retained outside the repo pending soak: `model.amf.m911-hybrid.bak` + `mtp.amf.bf16.bak` (~21 GiB, G18 rollback), `model.amf.positional-tags.bak` + `model.cold.amf.positional.bak` + `model.coldmap.json.positional.bak` (positional-split rollback).
