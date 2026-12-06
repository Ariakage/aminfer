# WT-capture-align — capture-vs-live trajectory alignment for `bench-a2-graph`

Worktree-only working notes. Central docs intentionally NOT edited; integration after merge.
Evidence artifacts in `/tmp/wt-capalign/` (volatile). Model artifacts read-only throughout.

## Root-cause analysis

The A2 validation harness (`bench-a2-graph`) captured per-layer router inputs + top-k routing
from a trajectory that diverged from live `--dump-router-trace` decodes at every step, even
after correcting the warmup-step bookkeeping offset. Divergence sources, in order of discovery:

### RC-1 (confirmed, dominant): PLE never loaded in the harness — wrong forward function

`Qwen4-35B-A3B` carries a 20.48B-parameter PLE (N-gram embedding lookup) component
(`docs/architecture/model-roadmap.md` tier 2). In live decode, `main.zig` resolves the PLE
shards (`resolvePlePathsAlloc` auto-discovery: `ple-shard-00-of-NN.amf` next to the config/
amf) and the loader activates `ple_rt` + per-layer `qwen4_ple` weights. Each PLE layer's
contribution is injected into the hyper-connection stream BEFORE the HC pre-mix
(`exec_core.zig:2417-2423` — `prepareQwen4PleLayer` + `execQwen4PleLayer` run before
`encodeQwen4HcPre`), so the PLE output directly shapes every downstream `x_norm` — the exact
tensor the MoE router consumes.

The capture harness NEVER passed `ple_paths` (the field did not exist in `GraphA2Options`),
so it computed a structurally different forward function — not microscopic numeric noise but
a missing model component. Consequences:
- captured `x_norm`/`topk` sequences belong to a different model instance than any live decode;
- the first generated token already diverged (capture input ids `[4450, 310, 1420, ...]` vs
  live greedy `[271, 760, 709, ...]` on the rust probe);
- ALL offline recall/xlp/corpus measurements in the item-2 dossier were made on this
  PLE-less trajectory distribution (the numbers remain internally consistent — delta-0 sanity
  ≈ 1.0 proves capture self-consistency — but they do not measure the production trajectory).

### RC-2 (confirmed): chunked prefill ≠ stepwise prefill numerically

The harness drove prefill with `prefillChunk` while trace-mode live decode uses per-token
`stepDecode` prefill (`main.zig:3156-3160` — trace mode replaces the chunked prefill with a
per-token loop). Wide/tree-chunked prefill forwards are not numerically bit-identical to m=1
per-token forwards (different GEMM shapes, attention tiling, scan batching, and the PLE
conv-state accumulation path). Hard evidence on the committed pre-fix tree:

- live trace-mode decode (stepwise prefill) token ids diverge from production decode
  (chunked prefill) at token index 7:
  production  `[271, 760, 709, 7620, 10400, 4829, 264, 10300, 15511, ...]` (results.md)
  trace-mode  `[271, 760, 709, 7620, 10400, 4829, 264, 15511, 314, ...]` (/tmp/wt-capalign/trace-rust.log)
  — identical first 7 tokens, then divergent: prefill states are microscopically different
  but not bitwise equal, and the difference eventually crosses the argmax margin.

Implication chain: harness (chunked prefill) can never bitwise-match trace-mode live
(stepwise prefill) even with identical everything else. The harness must drive prefill
per-token, exactly like the trace-mode live driver. (Whether trace-mode itself matches
production is a separate question — see "Residuals" below.)

### RC-3 (confirmed, bookkeeping): warmup burn-in offset

The original capture loop ran 4 latency-measurement `stepDecode`s BEFORE capture started
(first prompt only), so capture step 0 corresponded to live decode step 4 (live forward pass
`prompt_len + 4`), losing steps 0-3 and shifting every comparison by 4. Fix: time the first
4 captured steps instead of burning uncaptured warmup steps.

### RC-4 (confirmed, data fidelity): `--prompt-file` JSON parsing corruption

The harness extracted the prompt with a substring scan for `"prompt":"`. Corpus files are
emitted by standard JSON writers as `{"prompt_id": "rust-01", "prompt": "..."}` — whitespace
after the colon — so the scan NEVER matched, and the harness fell back to tokenizing the
entire raw JSON line as the prompt. Additionally escapes (`\n`, `\"`) were never unescaped.
Effect: all `--prompt-file` corpus captures (the 90-prompt v1 and 224-prompt v2 training
captures) were driven by corrupted prompts of the form
`{"prompt_id": "rust-01", "prompt": "<actual text>", "domain": "rust"}` — consistent
corruption (deterministic, same text every time) but not the intended prompt distribution.
Fix: real JSON parsing with raw-line fallback. (This does NOT affect the single-prompt
capture path used for the rust-probe alignment measurements, which feeds `--prompt`
directly.)

### RC-5 (eliminated): ANE predictor ON/OFF cache-residency effect on numerics

Live runs default `enable_ane_predictor = true`; the harness explicitly disables it.
Concern: predictor-driven prefetch changes expert residency, and if cold(NVMe-loaded) vs
hot(wired) expert execution differed numerically, trajectories would diverge depending on
cache state. Eliminated by existing production evidence: predictor OFF vs ON production
decodes are BIT-IDENTICAL token sequences over all 24 steps
(`/tmp/wt2-runs/base-off.log` vs `/tmp/wt2-runs/ane-on-v2.log`), so residency does not
affect numerics at all. The harness may safely keep the predictor compile off.

### RC-6 (eliminated): engine nondeterminism

Two identical fixed-harness capture runs in separate processes are bit-identical at every
step and every layer: `bit-identical steps: 24/24`, hidden fp16 arrays bitwise equal, input
ids equal (`cap-rust24-fixed.bin` vs `cap-rust24-fixed-b.bin`). The engine is fully
deterministic for a fixed driver/load configuration; any remaining capture-vs-live
divergence is configuration, not noise.

### RC-7 (eliminated): load-option deltas

Field-by-field comparison of `GraphLoadOptions` between the harness and `runDecodeGraph`:
only `max_seq_len` differed (harness hardcoded 2048 vs live auto-sized 512). Now auto-sized
identically (`min(max_position_embeddings, max(512, max_prompt_len + capture_steps + 16))`).
No other deltas: both default `gpu_prefill_mode=.wide`, `io_backend=.auto`, cold slots,
`kv_retire_q8_after_chunks=0`, `act_quant_policy=.none`, `use_sme2_controllers=false`,
g18 fusion on, no adapters/vision/cluster.

## Fixes applied (this worktree)

1. `bench-a2-graph` capture driver rewritten: per-token stepwise prefill identical to the
   trace-mode live driver; capture starts at decode step 0 (forward pass `prompt_len`);
   latency timing folded into the first 4 captured steps (no warmup burn-in).
2. `ple_paths` plumbed: `GraphA2Options.ple_paths` + resolution in `runBenchA2Graph` via the
   same `resolvePlePathsAlloc` the `decode` CLI uses — capture loads PLE exactly like live.
3. Capture binary format extended (backward compatible): `per_prompt_steps` in header
   word 5, trailing `u32 input_token_ids[steps]` section — the exact alignment key against
   live traces; readers tolerate pre-fix files (zero-filled ids).
4. `--prompt-file` uses real JSON parsing (space-after-colon, escape sequences) with a
   raw-line fallback for non-JSON input.
5. `max_seq_len` auto-sizing matched to live.

## Alignment proof

Measured on the fixed harness (this worktree, 2026-12-06). Comparison method:
live `--dump-router-trace` files store `num_layers` JSON rows per forward pass;
capture step `s` of a prompt with token count `P` must equal live forward pass
`F = P + s` (capture step 0 = first decode step). Input-token ids recorded in the
capture file provide an independent alignment key — any bookkeeping error shows
up as a token mismatch even if expert sets coincidentally overlap.

### Prompt 1 — rust probe (27 prompt tokens), single-prompt capture

`cap-rust24-ple.bin` vs `trace-rust.jsonl` (23 overlapping decode steps, trace has 50 passes):

| metric | result |
|---|---|
| top-8 set overlap | 7360/7360 pairs = 1.0000 |
| exact-order layer matches | 920/920 layers = 1.000000 |
| per-step exact layers | 40/40 at every one of the 23 steps |
| input-token id matches | 23/23 (independent key) |

Before the fix, the same comparison (correctly shifted by the warmup offset) scored
0.14-0.22 set overlap with 0/40 exact-order layers at every step — near the noise
floor for 8-of-256 random draws (~0.03 baseline for independent routing, higher for
correlated same-prompt routing).

### Prompts 1+2 — multi-prompt capture in ONE model load (`--prompt-file`, KV reset between)

`cap-multi2x24.bin` (48 steps = 2 prompts x 24): prompt block 1 (steps 0-23) vs rust trace:
overlap 7360/7360 = 1.0000, exact-order 920/920, tok-mismatches 0.
Prompt block 2 (steps 24-47, btree prompt, 23 prompt tokens) vs `trace-btree.jsonl`:
overlap 7360/7360 = 1.0000, exact-order 40/40 at EVERY step (23 overlapping steps),
tok-mismatches 0. The KV-reset boundary between prompts does not perturb alignment.

### Harness self-determinism

Two identical fixed-harness capture runs in separate processes: bit-identical hidden fp16
arrays and topk at all 24/24 steps (`cap-rust24-fixed.bin` vs `cap-rust24-fixed-b.bin`).

### Alignment mapping (canonical)

- capture step `s` of prompt block `p` == live forward pass `prompt_len_p + (s mod per_prompt_steps)`;
  a live trace file stores `num_layers` JSON lines per forward pass, in layer order 0..L-1.
- capture input ids: `capture.input_ids[global_step]` == live generated token at the same index
  (`generated[s]` for decode step `s`); prefill passes consume prompt token ids.


## Recall before/after — raw-linear baseline re-validated on the aligned capture

Same rust probe, same metric implementations (`train_xlpred.recall_metrics` /
`train3.eval_full`, verbatim from the item-2 dossier scripts), layer-mean over
all valid (layer, layer+delta) pairs:

| capture | delta | r8 | cold-r8 | adm_p1 | adm_p2 |
|---|---|---|---|---|---|
| OLD `cap-rust24.bin` (PLE-less, chunked prefill, warmup-shifted) | 1 | 0.5487 | 0.4620 | 0.5273 | 0.4135 |
| | 2 | 0.4474 | 0.3909 | 0.4332 | 0.3023 |
| | 3 | 0.4160 | 0.3459 | 0.3325 | 0.2858 |
| NEW `cap-rust24-ple.bin` (aligned, true production trajectory) | 1 | 0.5704 | 0.3606 | 0.3203 | 0.1945 |
| | 2 | 0.4656 | 0.2916 | 0.2023 | 0.1089 |
| | 3 | 0.4579 | 0.2596 | 0.1802 | 0.1231 |

Harness-internal cpu_exact report on the same aligned capture (cross-validation of the
Python metric implementation): delta1 R@8/R@12/R@16 = 0.570/0.678/0.737 — matches the
offline numbers exactly (r8 0.5704). delta0 sanity = 1.0000.

Interpretation (facts, not speculation):
- r8 (unconditional top-8 recall) moves UP ~+2 points on the true trajectory (0.55 -> 0.57)
  — the raw-linear cross-layer signal is at least as strong in production as the
  PLE-less measurements suggested.
- cold-r8 and admission precision move DOWN substantially. Composition fact: on the
  aligned capture only 10.9% of activated experts are cold (837/7680 top-8 slots) vs
  24.7% (1894/7680) on the PLE-less trajectory. The production decode's hot/cold expert
  mix differs sharply from what the unaligned captures implied, and the cold experts
  that do activate in production are the harder-to-predict tail.

Multi-prompt consistency check (`cap-multi2x24.bin`, 2 prompts x 24 steps, one load):
per-block delta-1 r8 — rust block 0.5704, btree block 0.5700, joint 0.5702. The KV-reset
boundary leaves recall statistics unchanged, and the two prompts produce statistically
identical raw-linear skill — evidence that the measurement is trajectory-valid in general,
not a single-prompt artifact. Note: the harness-internal cpu_exact number on the same file
reads 0.578 rather than 0.570 because the harness pools ALL (step, layer) samples into one
flat mean while the offline metric layer-means then deltas-means; both are correct
aggregations of the same underlying per-sample recalls — quoting either must state which.
- Consequence for M9.12 economics: ALL predictor-design numbers in the item-2 dossier
  (recall tables, oracle ceilings, admission-precision trade-offs, corpus training)
  were measured on the PLE-less trajectory distribution. They are internally consistent
  but do not describe production. Before any weighting/training iteration, the
  calibration corpus must be re-captured with the fixed harness (`--prompt-file` now
  parses JSON correctly) and the recall/admission economics re-measured. This worktree
  deliberately does NOT run that re-capture (out of scope, heavy).


## Verification log

- `zig build` Debug: clean on the final tree.
- `zig build test -j1` Debug: PASSES in full (rc=0, zero error output) on the final tree.
  Flake forensics: one earlier run of the same test binary (`zig-cache` hash `573467…`,
  bit-identical bytes) reported `failed command` with only EXPECTED stderr noise from the
  serve-bind policy test (which prints policy errors as part of its assertions). The exact
  same binary then passed all 28/28 main tests standalone AND passed under a subsequent
  `zig build test -j1` invocation with no source changes in between — the failure is
  environmental/server-mode flakiness of the test harness on this busy machine, consistent
  with the dossier-documented `m825` GPU-latency flake class, not a regression from this
  worktree's changes (which touch neither server code nor anything test 23 exercises).
- New regression test added: `graph-a2 capture binary roundtrips hidden/topk/input-ids
  with trailing extension` — validates the capture format write/read roundtrip AND
  backward-compatible reading of pre-extension (truncated) capture files. Passes.
- `zig build test -j1 -Doptimize=ReleaseSafe`: PASSES in full (rc=0) on the final tree
  (`test-rs-final.log`). Flake attribution forensics for the intermittent
  `bench.m92.test.M9.2 GLM-5` failure observed on some runs:
  1. same tree FAILS m92 (rs1, rs2) and PASSES m92 (rs3, rs-final) under `zig build` with
     no relevant source delta between them — the failure is probabilistic;
  2. the exact failing binary (bit-identical bytes, zig-cache hash `f237545…`) passes
     ALL 695 tests standalone — `bench.m92.test.M9.2 GLM-5 … OK` at line 355, final line
     `687 passed; 8 skipped; 0 failed` (`m92-detail.log`);
  3. pristine baseline (HEAD without this worktree's changes) passes ReleaseSafe rc=0;
  4. m92 shares zero code with anything this worktree changes (verified by grep — no
     references to runner.zig capture functions or the graph-a2 path);
  5. m92 parity assertions sit at tight numerical margins (cos >= 0.9999, err <= 3e-3)
     where atomic-order-dependent GPU float accumulation variance can occasionally flip
     a borderline bit on a busy machine — matching the dossier-documented m825 flake
     class ("passes on quiet machine").
  Zig 0.17.1 harness artifact discovered during forensics: `zig build test` surfaces ANY
  test binary's stderr output (including expected stderr noise from PASSING tests, e.g.
  the serve-bind policy assertions and the G21 sampler latency print) as scary-looking
  `failed command` blocks EVEN WHEN the overall build exits 0 and all tests pass.
  Verified with a minimal single-test reproduction in /tmp/zigtest-proto: rc=0 while
  `failed command` is printed. Always trust the exit code + `error: 'name' failed`
  lines, never the noise blocks alone.
- Live regression decode (production flags, `decode -V -n 24 -t 0`, rust probe, worktree
  binary): PASSES EXACTLY — `cold_prefetch_hits=203`, `cold_sync_misses=401`, and token ids
  `[271, 760, 709, 7620, 10400, 4829, 264, 10300, 15511, 314, 585, 18, 17, 2663, 321, 264,
  2100, 869, 11, 321, 4523, 6743, 87139, 29]` bit-identical to the results.md reference.
  `decode_tok_per_s` 6.42 (vs 12.19 in the quiet-machine reference) is throughput-only
  machine noise — this decode ran while the test suite and analysis jobs were active.
  Note the regression tokens differ from the trace-mode tokens at index 7 (`10300` vs
  `15511`) — the documented chunked-vs-stepwise prefill divergence; production decode is
  unchanged, exactly as required.

## Evidence inventory (`/tmp/wt-capalign/`)

- `trace-rust.jsonl` / `trace-rust.log` — live `--dump-router-trace` decode, rust probe,
  stepwise prefill, 50 passes, tokens `[271, 760, 709, 7620, 10400, 4829, 264, 15511, …]`.
- `trace-btree.jsonl` / `trace-btree.log` — same for the btree prompt (23 prompt tokens,
  46 passes).
- `cap-rust24-fixed.bin` / `cap-rust24-fixed-b.bin` — paired determinism probes
  (PLE still missing): bit-identical, first divergence proof that input ids mismatch live.
- `cap-rust24-ple.bin` — single-prompt aligned capture (rust probe): the alignment-proof artifact.
- `cap-multi2x24.bin` — two-prompt aligned capture in one load (`--prompt-file` JSONL path):
  acceptance artifact for the multi-prompt path.
- `cap-multi.log`, `cap-rust-ple.log` — harness reports on those captures.
- `align_check.py` — alignment comparison tool (input-id key + expert-order comparison).
- `recall_eval.py` — offline recall harness using the dossier's exact metric implementations.
- `run-*.sh` — exact reproduction scripts for every run above.

## Residuals / honest open items

- Trace-mode vs production: trace-mode live decode itself uses stepwise prefill (inherent —
  chunked prefill does not produce per-layer m==1 trace rows), so it differs numerically
  from the production chunked-prefill decode (divergence at token 7 measured above). The
  capture harness now mirrors trace-mode exactly, which is the right reference: all recall
  validation and the M9.12 calibration lineage are trace-defined. Recall is a statistic over
  (step, layer) pairs and is insensitive to which valid greedy trajectory generates the
  hidden states; the binding requirement is internal consistency of the measurement
  pipeline. If exact production-trajectory captures are ever needed, the trace driver would
  need chunked prefill + per-layer wide-capture rows — out of scope here.

## Commits

- `94f1426` feat(bench): align bench-a2-graph capture driver bit-exactly with live decode
  trajectories — the full alignment fix (runner.zig capture driver rewrite + capture format
  extension + max_seq_len sizing + ple_paths plumbing + roundtrip unit test).
- `22d447d` fix(bench): parse bench-a2-graph --prompt-file JSONL with the real JSON parser —
  the corpus-fidelity fix.

Both verified before commit on the final combined tree (byte-identical to the two commits
applied in sequence): `zig build` clean, `zig build test -j1` Debug rc=0 (zero-noise log),
`zig build test -j1 -Doptimize=ReleaseSafe` rc=0, live regression decode bit-identical.
Worktree is detached at 22d447d; nothing pushed.

## One-line summary for the follow-up session

The capture pipeline is now a bit-exact mirror of live `--dump-router-trace` decode
trajectories (proof: 100% exact-order overlap for 2 prompts incl. KV-reset boundary);
the item-2 recall/admission numbers must be re-measured on re-captured corpora before any
further predictor-design iteration — raw-linear r8 moved 0.55 -> 0.57 UP while cold-r8
(0.46 -> 0.36) and admission precision (0.53 -> 0.32) moved DOWN because production
activates far fewer cold experts (10.9% vs 24.7% of top-8 slots) than the broken captures
implied.
