# ADR-0031: Raw-linear ANE expert prediction (no learned artifact) and macmon-class power telemetry design

- Status: Accepted
- Date: 2026-12-06
- Source: completion of [ADR-0030](0030-m912-cold-expert-media-separation.md)
  pending items 2 and 4 (user direction `2026-12-06` — record all resulting
  decisions in an ADR). Measurements: [benchmarks/results.md](../benchmarks/results.md)
  (sections "ADR-0030 item 2" and "ADR-0030 item 4"); full evidence dossiers in
  `docs/benchmarks/raw/2026-12-06-item2-a2-predictor/` and
  `docs/benchmarks/raw/2026-12-06-item4-telemetry/`.

## Context

ADR-0030 item 2 required training and validating the artifact that activates
the `A2` cross-layer expert prefetch pipeline on `Qwen4-35B-A3B` (the qwen4
graph runtime hardcoded `ane_predictor_active = false`; the pipeline existed
only in the qwen3 engine). ADR-0030 item 4 required macmon-class
thermal/power/frequency telemetry, rootless, for honest benchmark attribution
and ANE operator visibility. Both items shipped on 2026-12-06; this ADR
records the decisions made along the way, several of which are non-obvious
and constrain future work.

## Decision

### 1. `A2` prediction on qwen4 uses RAW router weights — no norm folding (departure from the qwen3 reference)

The qwen3 predictor folds post-attention RMSNorm channel gains into the
router weights and feeds the pre-norm residual, valid because RMSNorm scales
all channels by one scalar irrelevant to top-k selection. On qwen4-family
hyper-connected architectures this transform does not exist in that form:
normalization happens inside `HcPre`, upstream of the captured router input,
so the predictor input is the already-normalized, hyper-connection-mixed
`x_norm` vector and the router weights are used raw (host-dequantized fp16).
Porting qwen3's norm folding would have been mathematically wrong here.
Rationale recorded so future qwen4-family ports do not blindly copy the
qwen3 transform.

### 2. Same-layer submit/drain is the correct prediction protocol (measured, not designed)

Prediction is submitted at the layer's post-RouteTopK `flushFrame` — the
first point where `x_norm` is host-valid — and drained same-layer after the
FFN dispatch encode. An initial implementation draining one layer later was
structurally broken: delta-1 candidates always arrived too late
(`cand.layer <= cur_layer` skip), wasting `3,343/3,533` admissions for a net
regression. The correct protocol is an overlap-timing fact of the serial
cold path, not a stylistic choice.

### 3. Cold-masked rank-2 admission

Prefetch admission filters predicted candidates to cold experts only and
admits at most rank-`2` per layer. Offline cache-replay simulation (128
slots, faithful LRU) measured rank=2 as the optimum (hit% `44.6` vs `40.8`
@rank1, `45.9` @rank3 with +50% more waste). The policy trades bandwidth
(abundant on internal NVMe) for latency hiding (the binding constraint);
`84%` of admitted prefetches going unused is an accepted, measured cost, not
an accident.

### 4. Learned cross-layer predictors are rejected — the artifact family is a documented negative result

Four independent methods (multi-domain MLP, minimum-capacity linear probe,
ridge residual correction, bias-only ablation) were trained on prompt-split
validation captures. All fail transfer decisively: in-domain `cr8`
`0.82–0.87` collapses to `0.233` on unseen same-domain prompts (raw-linear:
`0.387`, domain-invariant); even oracle-peeking layer selection yields only
noise-level gain (`0.418` vs `0.387` at identical admission precision); live
`.xlp` admission is worse than no prediction at all (cache pollution:
`hits=11` vs baseline `sync_misses=594`). Mechanism: next-layer routing is
raw-linear propagation (dominant, transferable) plus prompt-specific
high-frequency detail (thin top-8 margins, relative margin p50 ≈ `0.04`) —
learned corrections compress the residual into per-prompt memorization.
**Decision: no learned artifact ships; raw-linear ANE prediction is the
production answer.** The `.xlp` runtime remains as opt-in infrastructure
(`--xlp`, default off) — it is numerically verified (`xlp_d1_r8 = 0.9704`
artifact-vs-harness parity) and the negative result is empirical, not
structural: future architectures or training methods may revisit it.
Rejected alternative: shipping the in-domain-strong artifact anyway — its
in-domain recall is measurement of memorization, not capability.

### 5. Telemetry power channels: never silent zeros, ever

Every rail/frequency/temperature carries an explicit availability flag;
JSON/CLI/TUI surfaces render unavailable channels as `null`/`--`/absent —
never as `0`. Zero watts WITH `available` is an honest idle reading (ANE at
idle); zero counters WITHOUT availability mean the channel does not exist on
this chip/OS (M4 GPU temperature, AVE/ISP on non-T8152, everything AppleSMC).
This distinction is load-bearing for benchmark attribution: misreading
unavailability as zero consumption would silently corrupt power-efficiency
analysis. Sub-decisions recorded:

- **macOS-27-gated CLPC tables**: counter IDs are macOS-27-specific; the
  classic Energy Model channels are frozen behind the private
  `com.apple.private.pmgr.nrg.reporting` entitlement (verified empirically);
  AppleSMC is rootless-rejected (`kIOReturnBadArgument`, verified). Both are
  documented unavailable rather than worked around.
- **Ascending (non-reversed) frequency mapping**, proven by measurement:
  saturating loads read exactly the table maxima (P-core `4416–4464 MHz`,
  GPU `1470.00 MHz`); a reversed mapping would have reported minima.
- **`/health` power sampling ≤ 1 Hz with cached JSON reuse** — preserving
  the server zero-steady-state-allocation invariant. This throttle is itself
  the fix for a `bench.m92` system-wide-swapout flake root-caused to
  unthrottled per-poll IOHID enumeration in the initial design.

### 6. macOS-26 CLPC support: firmware static analysis is the only valid derivation path; runtime validation is impossible without bare metal (user decision 2026-12-06)

Virtualization cannot validate physical-chip PMU counters: QEMU-HVF and
Apple Virtualization.framework guests (including GitHub-hosted macOS CI
runners, which are themselves such VMs) do not receive the host silicon's
AppleCLPC/PMP channels — a VM can prove code does not crash but can never
prove a counter mapping correct. The correct derivation path is offline
static analysis of the CLPC driver binaries inside Apple IPSW restore images
(the method macmon itself uses to produce its tables), validated as a method
by reproducing the already-hardware-verified macOS-27 table. Tables derived
this way ship labeled `firmware-derived, hardware-unvalidated`, protected by
the never-silent-zero semantics: a wrong table yields "unavailable", never
fabricated data. *(Same-day execution note: the derivation was carried out in
`34a726b` — the method-validation gate passed with the macOS-27.2 IPSW scan
reproducing the shipping table byte-for-byte (`102/102` keys), and the
macOS-26 table (indices `cpu=16 gpu=24 ane=23 ram=25 dcs=26 chip=9`, keys
byte-identical across series) shipped with runtime OS-major selection. New
facts established beyond macmon's published diff: DRAM/DCS indices also shift
with the block, and T6050d/T8152 do not exist anywhere in the 26 series, so
AVE/ISP media reporting is structurally absent on 26. Evidence:
`docs/benchmarks/raw/2026-12-06-item4-telemetry/WT-NOTES-clpc26.md`.)*

### 7. G18 bf16 backups retained long-term (user decision 2026-12-06)

`model.amf.m911-hybrid.bak` + `mtp.amf.bf16.bak` (`~21 GiB`) are kept
permanently as quality-reference artifacts. The calibrated-heat re-measure
plus the full day of A2 predictor validation constitute a substantial soak
of the max-4bit artifact with zero regression evidence; the user elected to
keep the cheap reversal path rather than reclaim disk. Positional-split CoW
clones cost near-zero (shared storage blocks) and are likewise retained.

### 8. Verification methodology: zig caches passing run-steps — repeat `zig build test` is not evidence

Discovered during merge verification: zig's build system caches PASSING
test-run steps keyed by binary content; re-invoking `zig build test` without
source changes is a ~0.3 s no-op. Consequences now binding on all future
verification in this repository: (a) the first run after a source change is
the only meaningful gate run; (b) re-verification of flakiness requires
executing the test binaries directly in terminal mode
(`<binary> --seed=0x…`, no `--listen=-`); (c) the one genuinely flaky test
found (`runM78WithConfig` `g18_canary_passed`, a `350 µs` GPU timing gate)
is a pre-existing timing-sensitive check that passes 3/3 uncached — same
family as the documented `m92`/`m825` system-wide-counter flakiness under
desktop memory pressure. Two further forensics-tooling pitfalls captured the
same day are recorded in the results.md forensics note (pipeline exit-code
trap; terminal-mode seeds must be valid hex) and apply to all future
verification equally.

## Consequences

- `cold_prefetch_hits` is nonzero in production for the first time
  (`0 → 203`, `sync_misses 557 → 401`, `hit_rate 0.468`, bit-exact output) —
  the demand-paging-impossible ceiling-raiser is live, while its recall
  ceiling (`top-8 coverage ~43%` at delta-1) and the bandwidth cost
  (`3x` cold bytes) are now measured facts constraining further tuning.
- Benchmarks can carry power/thermal/frequency context (`aminfer power`,
  `/health`); the ANE predictor's real power draw is observable (`0.771 W`
  under CoreML load).
- Open follow-ups status (same-day resolution): TUI panel integration
  completed (`a048f47`); `bench-a2-graph` capture-vs-live alignment
  completed (`3cefbab` + `23fc3d`) — the capture-land economics numbers
  this ADR's measurements reference (rank-2 hit% ordering, oracle headroom,
  throughput ceiling) were measured on a structurally wrong distribution
  and are registered for re-measurement; every decision in this ADR stands
  because all were taken from live deterministic counters or live
  experiments, never from capture-land economics. Newly binding
  methodological fact: the capture harness had never loaded the PLE shards
  — offline forward-function equivalence with production must be verified,
  not assumed, for any future offline harness.
  macOS-26 table derivation likewise completed same day (item 6 path).
  Remaining open items: aligned-capture recall re-measurement,
  oracle-vs-raw recall headroom (no known method captures it without
  memorization — documented open research problem), and — added from `M9.13`
  (`C32`) live phase profiling ([benchmarks/results.md](../benchmarks/results.md#m913-c32-qwen4-observability-hardening-early-layer-1-async-ple-commit-and-n--256---ane-admit-ranks-sweep-on-24-gb-m4-2026-12-06),
  tracked in [process.md](../process.md#deferred-improvements--temporary-todo-backlog)) —
  eliminating synchronous `drain_ane_us` (`10–18 ms/tok`) or gating ANE
  prefetch bypass by cache hit rate / slot budget, plus a quiet-desktop
  `M9.13` `tok/s` re-baseline once host GPU/swap load is idle.
