# ADR-0030: Cold-expert media separation (hot/cold split storage) for `M9.12`

- Status: Accepted
- Date: 2026-12-05
- Source: user direction (`2026-12-05`) — establish an ADR and milestone for
  hot/cold expert split storage adaptation, after live measurements showed
  cold-expert streaming off the external USB disk is the dominant decode
  throughput bottleneck on the 24 GB M4.

## Context

`Qwen4-35B-A3B` at the max-4-bit policy (ADR-0029) cannot fully reside on a
24 GB machine: all-experts-wired would need `~20 GiB` plus macOS, exceeding
the `18.24 GiB` kernel wire limit. Tiered cold streaming is therefore a
permanent architectural feature of this target, not a transitional artifact.

Measured on 2026-12-05 (see [benchmarks/results.md](../benchmarks/results.md),
ADR-0029 section):

- `decode` throughput is **I/O-bound**: `24` greedy tokens read `2.0 GB` of
  cold expert bytes (`~83 MiB/token`) from the external USB disk
  (`~250–400 MB/s` effective), capping end-to-end speed at `~3–5 tok/s`
  regardless of compute headroom (`A3B` activation is small; the memory
  bandwidth ceiling for fully-resident execution would be `~25–35 tok/s`).
- The cold data volume is modest: `cold_bytes = 10.55 GiB` at the `96/256`
  busy-desktop tier (max-4-bit; `6.79 GiB` at the `160/256` hot tier), while
  the internal NVMe (Apple Fabric, `~3–6 GB/s` sequential, far better random
  latency than USB) has `~30 GiB` free on the system volume. **The cold working set fits on the fast media; it is
  simply stored on the wrong disk.**
- Increasing the hot tier does **not** help under an uncalibrated heat
  profile: `160/256` measured *slower* (`3.30` vs `4.60 tok/s`) than
  `96/256` because it starves the cold cache (`1295 -> 128` slots) without
  reducing the cold working-set entropy (positional-uniform heat gives no
  hot/cold locality). This negative result is evidence that media latency
  and cache entropy dominate, and that wired-capacity tuning cannot
  substitute for either.

The `.amf` format is a single flat file; hot and cold blobs share it. Cold
reads are already per-blob `(file_index, blob_offset, len)` addressing with
`16 KiB` alignment enforced (`NvmeExpert.init`), and the file-index
mechanism already supports multiple backing files (designed for
Thunderbolt peer partitioning, ADR-0003/ADR-0015). Media separation is a
natural extension of existing plumbing rather than a format redesign.

## Decision

### 1. Dense-packed cold sidecar + explicit remap manifest

A new offline tool (`aminfer-tools split-cold-media`) produces two outputs
next to a user-chosen fast-media path:

- `<name>.cold.amf` — a valid standalone `.amf` container holding **only**
  the tensors whose directory kind is `COLD_EXPERT` at split time,
  dense-packed in directory order, each blob re-aligned to `16 KiB`.
  It carries its own header + directory + per-blob CRC32, so the existing
  `verify-amf` logic validates it without format changes.
- `<name>.coldmap.json` — a remap manifest: schema version, source
  `model.amf` identity (header CRC + file bytes), per-tensor
  `(name -> sidecar blob offset/bytes)` entries, creation timestamp, and
  the hot/cold split parameters (`cold_experts_per_layer`) in effect.

Rejected alternative: sparse/padded clone preserving source offsets —
APFS sparse-file semantics are fragile across copy/backup tools, waste
fast-media capacity on holes, and cannot be integrity-verified as cheaply
as a dense CRC'd container.

### 2. Runtime: per-tensor remap with graceful miss fallback

- New optional CLI flag `--cold-media <path>` on `decode`, `chat`,
  `serve`, `spec-decode` (plus C/Python SDK wiring where the cold cache is
  configured).
- At load time the engine reads the sidecar directory and the coldmap,
  then resolves each `COLD_EXPERT` tensor:
  **present in coldmap -> read from the sidecar fd at the remapped offset;
  absent -> read from the base `model.amf` fd exactly as today.**
  Per-tensor fallback (not all-or-nothing) keeps the mechanism correct
  across `retag-cold` changes: retagging more experts cold degrades the
  missing ones back to base-media speed instead of invalidating the
  sidecar.
- **Fail-closed on corruption**: header CRC mismatch, directory CRC
  mismatch, geometry misalignment, or source-identity mismatch (header
  CRC / file bytes in the coldmap not matching the `model.amf` being
  loaded) is a hard startup error naming the remediation (re-run
  `split-cold-media` or drop `--cold-media`). No silent fallback to
  degraded media — consistent with the project's error-handling
  invariants. Per-tensor *absence* is not corruption; mismatch of the
  container itself is.
- The sidecar fd uses the same `F_NOCACHE` direct-I/O discipline as the
  existing cold path; hot-path allocation-free invariants are unchanged
  (remap resolution happens once at load).
- `retag-cold` workflow ordering is documented: **retag first, then
  split** (the split copies whatever is cold at that moment).

### 3. Explicit non-goals

- **PLE shards stay on their source media.** PLE reads are `16` small
  rows/token, latency-bound rather than bandwidth-bound, and the shard
  set is `19.7 GiB` — it does not fit the internal drive alongside the
  cold experts anyway. PLE latency optimization is a separate surface.
- **MTP experts are unchanged** (`mtp.amf` is fully wired post-ADR-0029).
- No changes to quantization, heat tagging, or cache policies — those are
  the separate pending items below.

### 4. Capacity and failure handling in the tool

`split-cold-media` checks destination free space with a `1.1x` margin
before writing, streams blobs in large chunks with per-blob CRC computed
in flight (single pass, no second read), and commits via the
`.partial` + fsync + `os.replace` atomic pattern proven in the `M9.11`
PLE resume incident; interrupted runs resume by validating completed
prefix state. It never modifies the source `model.amf`.

## Expected effect (to be verified, not assumed)

At the `96/256` tier on the 24 GB M4: cold bytes move from
`~250–400 MB/s` USB to `~3–6 GB/s` internal NVMe (`~10x`), with better
random-read latency on top. The `~83 MiB/token` cold volume implies a
media-bound ceiling improvement from `~3–5 tok/s` to potentially
`~15–40 tok/s`; the realized gain will be smaller because compute,
cache-miss distribution (uncalibrated heat), and lack of prefetch overlap
still cost time. **The milestone records honest before/after measurements
in `benchmarks/results.md`; no throughput number is claimed before
measurement.** The mechanism is also media-agnostic: the same sidecar
path serves future TB4/TB5 NVMe enclosures.

## Pending items (`待决事项`, recorded at user direction 2026-12-05)

Tracked here as the committed follow-up queue; none block `M9.12` but all
are prerequisite or adjacent to the throughput roadmap:

1. **Router-trace calibration for `Qwen4-35B-A3B`** — replace the
   positional-uniform bootstrap `heat.json` with real measured routing
   skew (`collect-router-trace` + `heat.py`, tooling since `M9.9`).
   Expected the largest single throughput lever: realistic expert skew
   shrinks the per-token cold working-set entropy, making the existing
   `~1295` cold cache slots effective (measured `0.81` hit rate at
   `96/256` is achieved *despite* uniform heat, purely through session
   promotion churn). Cost: reduced-corpus run `~2–4 h` or full-corpus
   overnight; fully offline/background, no user time. Depends on: nothing.
   *(2026-12-05 update: the collection blocker — `--dump-router-trace`
   being `inkling2`-only — is resolved in the same wave by extending
   per-layer scratch-slot redirection capture to `qwen4` hybrids in
   `GraphModel.execMoeFfn`; calibration itself is still pending.)*
2. **ANE cross-layer expert predictor artifact training** — train and
   validate (recall/lead-time via `bench-a2`) the artifact that activates
   the `A2` cross-layer prefetch pipeline (`cold_prefetch_hits` is `0`
   today). This is the architectural ceiling-raiser that demand-paged
   `mmap` engines (llama.cpp/GGUF) structurally cannot replicate:
   predicted prefetch hides cold latency inside compute instead of
   stalling on it. Depends on: item 1's traces as training data.
   *(2026-12-06 update: **completed** — raw-linear Fate-style prediction
   live in the qwen4 graph runtime: `cold_prefetch_hits 0 -> 203`,
   `sync_misses 557 -> 401` bit-exact on the standard probe; the
   trained-artifact family (MLP/linear/ridge, prompt-split validation)
   is a documented negative result — per-prompt memorization without
   transferable recall — so no learned artifact ships; `.xlp` runtime
   kept as opt-in infrastructure. Evidence in
   [benchmarks/results.md](../benchmarks/results.md) and
   `docs/benchmarks/raw/2026-12-06-item2-a2-predictor/`.)*
3. **`G18` fused `QSA QKV` / `shared_expert` q4-vs-bf16 quality A/B** —
   the one GGUF-comparison risk item not yet excluded: ADR-0029 quantized
   the formerly bf16-pinned fused groups to `q4_affine` (user-accepted
   capacity trade-off), and quality impact beyond short-greedy smoke
   checks is unmeasured. Test plan: `quality-gate --multilang-coding` +
   perplexity/KL probe + manual semantic review, run against the max-4bit
   artifact vs the retained backups (`model.amf.m911-hybrid.bak`,
   `mtp.amf.bf16.bak`); outcome decides keep vs targeted repack, and when
   the `~21 GiB` of backups may be deleted. Depends on: nothing
   (backups already retained).

4. **macmon-style thermal/power/frequency telemetry** (user direction
   2026-12-05) — extend the rootless `C19` telemetry surface
   (`src/platform/telemetry.zig`, currently per-core CPU ticks, IOKit GPU
   utilization, `thermalState`, NVMe bytes) with macmon-class channels:
   per-unit power rails (CPU P/E clusters, GPU, ANE, AMX/tensor units,
   DRAM where the PMU exposes them) and total package power, plus CPU/GPU
   operating frequencies and CPU/GPU temperatures. Reference
   implementation: `vladkens/macmon` — on macOS 27 the classic
   `IOReport` Energy Model channels require the private
   `com.apple.private.pmgr.nrg.reporting` entitlement, so the rootless
   path reads hidden AppleCLPC driver energy reports whose opaque
   counter IDs must be identified and unit-verified per chip (see
   macmon `docs/clpc-discovery.md`; zero CPU/ANE readings mean
   unavailable counters, not zero consumption). Motivation: honest
   benchmark attribution — cold-streaming decode is power/thermal
   sensitive, and `decode_tok_per_s` numbers in `benchmarks/results.md`
   currently carry no thermal/power context; also operator visibility
   into ANE utilization once the predictor pipeline (item 2) is live.
   *(2026-12-06 update: **completed** — `C31`, rootless CLPC/PMP/DVFS/IOHID
   implementation validated on macOS 27.2 M4; classic Energy Model channels
   confirmed frozen without the private entitlement and AppleSMC confirmed
   rootless-rejected, both documented as unavailable; evidence in
   [benchmarks/results.md](../benchmarks/results.md) and the raw dossier
   `docs/benchmarks/raw/2026-12-06-item4-telemetry/`.)*
   Implementation constraints: must stay rootless (no sudo), zero
   dependencies, zero hot-path allocation (sample on a monitor thread),
   expose through the `C19` C ABI + serve monitor endpoint; per-chip
   counter mapping validation on the M4 target first. Depends on:
   nothing.

## Implementation refinements (recorded during M9.12 implementation)

These are faithful refinements of the decision above, not deviations:

1. **Remap granularity is the expert triple, not the individual tensor.**
   The runtime unit of cold I/O is the `(gate, up, down)` `ColdExpertTriple`
   sharing one fd. All three projections of an expert present in the sidecar
   with blob CRCs matching the base directory -> the triple is remapped onto
   the sidecar fd; all absent -> unchanged base-file fallback; a partial hit
   or CRC mismatch is hard `ColdMediaMismatch` corruption, never degraded
   fallback. This preserves the ADR's per-tensor-hit/miss semantics exactly,
   because tensor sets per expert move together through both `retag-cold` and
   `split-cold-media` in practice.
2. **The sidecar's own CRC'd directory is the runtime lookup source.** The
   coldmap manifest is fully validated at load (schema, `tensor_count` vs
   entries cardinality, `total_blob_bytes` vs sidecar file size) and is the
   identity binding, but per-tensor offsets are read from the sidecar
   directory rather than duplicated through JSON. Both encode the same
   offsets by construction; the CRC'd binary copy is authoritative.
3. **Identity binding couples the sidecar to the exact base-file header.**
   `retag-cold` rewrites the base directory and therefore its header CRC, so
   a retag invalidates the binding even when the cold set itself is
   unchanged — by design (fail-closed). The documented workflow stays
   retag-then-split; retagging after a split requires re-running the split.
4. `--cold-media` on a model with no cold experts is a hard `InvalidConfig`
   error rather than a silent no-op, consistent with the fail-closed rule.

## Consequences

- `.amf` gains a companion artifact type but no format-version change:
  the sidecar is a self-contained valid `.amf`; the base file is never
  mutated and remains independently runnable (sidecar is strictly
  optional acceleration).
- The `ExpertSource`/`local_nvme_ssd` semantics are unchanged — the
  sidecar simply becomes another backing file in the existing file-table
  addressing model, consistent with the ADR-0003 union's original intent
  and requiring no scheduler or kernel refactor.
- Fast-media capacity becomes a user-visible budget item: the tool
  enforces it loudly at split time rather than failing mid-decode.
