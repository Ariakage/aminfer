# ADR-0032: Post-M9.20 Performance Optimization Adoption, Rejections, and Accelerated Milestone Schedule (`M9.20.1`–`M9.22`)

- Status: Accepted
- Date: 2026-12-08
- Source: user request (`2026-12-08`) to audit the external `c56c1f3` performance optimization guide against `main` (`34405cd`) and live Apple M4 hardware, followed by explicit user confirmation (`2026-12-08`) on milestone ordering, lossless `fp16` KV defaults, default-on speculative net-gain gating, and recording all accepted decisions with evidence in an ADR. Full item-by-item verification dossier: [../reviews/2026-12-08-perf-guide-audit.md](../reviews/2026-12-08-perf-guide-audit.md).

## Context

On `2026-12-08`, after landing `M9.18.1` (`40271b7`, `255caa5`), `M9.19` (`702935b..3dbf983`), and `M9.20` (`28894ef..34405cd`), the user requested verification of a 20-item external optimization guide authored against the earlier snapshot `c56c1f3` (`19` commits behind `HEAD`). An independent codebase, Zig `0.17.1` standard-library, and live Apple M4 (`Mac16,12`, `10`-core Metal 4 GPU, `24 GiB`) `xcrun metal-tt --arch applegpu_g16g` audit separated the 20 items into:

- **3 items already completed or largely implemented** (`A1`, `A3` in `M9.18.1`; `F1` via `D13` in `src/spec/draft.zig:4576-4688`),
- **9 items confirmed valid and high-value** (with M4 hardware/code corrections and 3 newly uncovered defects in `G30` and `GraphModel` loading),
- **6 items (plus 2 sub-items of `E2`) refuted or conflicting with project invariants** (`B1`, `B4`, `C2`, `C4`, `C5`, `F2`, and `E2`'s pre-CRC direct `kv_dst` read & blind `1 MiB` write chunks).

The user confirmed all three policy questions on `2026-12-08`:
1. **Accelerate performance work ahead of `M9.21` / `M9.22`**: promote the two verified speedup milestones ahead of `M9.21` (Linux CI) and `M9.22` (`R10` disk prefix cache wiring) as **`M9.20.1` -> `M9.20.2` -> `M9.21` -> `M9.22`** (preserving existing `M9.21`/`M9.22` cross-references across ADRs and review logs, matching prior `M9.13.1`/`M9.18.1` numbering).
2. **Preserve strictly lossless `fp16` KV cache by default**: keep `--kv-retire-q8-after-chunks` at `0` (explicit opt-in for lossy `q8` retirement) while tuning `chooseNumSplits` (`D3-splits`) for `10`-core M4.
3. **Enable closed-loop speculative net-gain gating (`B3`) by default**: enable across `spec-decode`, `chat`, and `serve`, paired with an explicit opt-out flag (`--no-spec-gate`) for SSD-wear-reduction and deterministic benchmark runs.

## Decision

### 1. Confirmed Milestone Execution Order (`M9.20.1` -> `M9.20.2` -> `M9.21` -> `M9.22`)

1. **`M9.20.1` (`C34`, `G33` — High-ROI Runtime Fixes, Startup Load I/O & `G30` MoE Prefill)**:
   - **`B2` (`C34`): Zero-alloc `O(V)` `top_p` nucleus selection in `src/spec/sampling.zig`**.
     - Replace the `O(V log V)` full-vocab `sortCandidatesDesc` path (`src/spec/sampling.zig:559-635`) triggered whenever `top_k == 0`, `min_p == 0`, and `top_p < 1.0` (the default OpenAI HTTP request shape in `src/server/http/request_parser.zig:2164-2165` when hitting `serve` CPU fallback or stochastic `SpecEngine`; note `aminfer chat` defaults to `top_k = 40, top_p = 0.95, min_p = 0.05` at `src/main.zig:14446-14448` and only hits this path when `--top-k 0 --min-p 0` is passed).
     - Use a zero-allocation `O(V)` radix/bucket or iterative quickselect-by-cumulative-mass algorithm reusing the pattern of `quickselectTopK` (`src/spec/sampling.zig:407`), preserving deterministic same-seed parity.
   - **`B5` (`C34`): `GraphModel` `-V` fix, `load_ms` phase breakdown, ARMv8 hardware `crc32x`, and parallel/coalesced `F_NOCACHE` `pread`**.
     - Add `verify_crcs: bool = true` to `GraphLoadOptions` (`src/model/graph/model_types.zig:64-180`), plumb `cli.verify_crcs` through all 4 `GraphModel.loadFromFile` CLI call sites (`src/main.zig:4055, 6212, 10365, 12911`), and honor it in `AmfSource.loadIntoArena` (`model_types.zig:1493`) and `loader.zig:5594`.
     - Instrument `loadWired` (`src/format/amf.zig:690-721`) with per-phase timings (`open`/`mlock`/`pread`/`crc`/`repack`) on both internal NVMe and external USB storage before selecting worker concurrency / read coalescing chunk size.
     - Replace Zig `0.17.1`'s pure-software byte-table `std.hash.Crc32` (`lib/zig/std/hash/crc.zig:800-806, 961-978`, IEEE 802.3 ISO-HDLC polynomial `0xEDB88320`) with ARMv8 hardware `crc32x`/`crc32w`/`crc32b` (matching polynomial bit-for-bit) so verified loads approach `-V` speed.
     - Parallelize and/or coalesce `F_NOCACHE` `pread` across wired blobs with concurrent hardware CRC inside reader threads (bounded static worker count, zero hot-path allocation).
   - **`D2` (`G33`): `G30` `applegpu_g16g` `80 B` spill elimination, hetero wiring fix, and cold single-window wide prefill unlock**.
     - Eliminate the newly discovered **`80 B` M4 `applegpu_g16g` stack spill** (`96` GPRs) in `ami_moe_short_suffix_gate_up_mma` across all three affine specializations (`q4_affine`, `q3_affine`, `q2_affine`) in `src/kernels/moe_ffn.metal`, and add all `G30` short-suffix MMA kernels to `tools/src/aminfer_tools/agx_check.py` under the `0 B` spill gate (`applegpu_g16g` + `applegpu_g13g`).
     - Fix the latent 4-argument compile error in `encodeMoEShortSuffixMmaHetero` (`src/gpu/moe.zig:2889` calling 3-arg `encodeRoutingBucketed` at `:3382`) and wire it into `encodeMoELayerHetero` (plus affine-only buckets of `encodeMoELayerMultiFormat`), accelerating heterogeneous `GSQ-RCO` MoE prefill (e.g. `Qwen3-30B-A3B-gsq-rco`).
     - Enable `G30` SRAM-MMA on single-window pinned cold wide prefill (`src/model/graph/exec_wide.zig:2977-3007`, `src/gpu/moe.zig:2586`), where all active routed experts for the layer are already pinned inside unified `expert_weights_buf` (`shard 0`, `src/model/graph/loader.zig:560, 4858`), accelerating `Qwen4-35B-A3B` wide prefill on `24 GB` M4.
   - **`D3-splits` (`G33`): 10-core M4 `chooseNumSplits` tuning with strictly lossless `fp16` KV default**.
     - Sweep and retune `chooseNumSplits` (`src/gpu/attention.zig:1060-1067`) for `10`-core M4 across `seq_len = 512..32K` so split count does not over-partition `partial_o` reductions (`target_tgs = 128` currently launches `32` splits of `64` tokens at `seq_len = 2048, num_kv_heads = 4`).
     - **User-confirmed policy**: keep `--kv-retire-q8-after-chunks` default at `0` (strictly lossless `fp16` KV tiles by default; `R5` `q8` retirement remains explicit opt-in).

2. **`M9.20.2` (`D21`, `G34` — Closed-Loop Speculative Net-Gain Gate & Zero-Spill M4 Kernel Acceleration)**:
   - **`B3` (`D21`): Closed-loop speculative net-gain gate & adaptive L2-draft bypass (ON by default, `--no-spec-gate` opt-out)**.
     - Track per-request EMA of realized speculative throughput (`accepted_tokens / round_ms`) vs periodic plain-decode `verifySingleAndCommit` baseline in `SpecEngine` (`src/spec/engine.zig`).
     - When sustained speculative net throughput falls below plain decode (for example `mixed-3bit` `DMTP`/`DFlash2`/`MTP` on `24 GB` M4, `30B-A3B` `EAGLE-3`, or adverse `D4` prompts), automatically bypass L2 drafting for a bounded cooldown window before re-probing, emitting gate state in telemetry.
     - **User-confirmed default**: **enabled by default** across `spec-decode`, `chat`, and `serve`, with an explicit opt-out flag (`--no-spec-gate` / SDK option) for SSD-wear-reduction runs and deterministic speculative benchmarking.
   - **`C3` (`G34`): Aligned `uint32_t` + `simd_shuffle` Q3 weight loads across `moe_ffn.metal` & `dequant_gemm.metal`**.
     - Replace `3×` unaligned `uchar` loads (`wp[0], wp[1], wp[2]`) with aligned 24-byte-group `uint32_t` loads (`6 × u32` across 8 lanes) + `simd_shuffle` in all hot decode/prefill Q3 kernels with ample M4 GPR headroom: `ami_moe_gate_up_swiglu` (`75/96`), `ami_moe_down_proj` (`62/96`), `ami_moe_shared_gate_up_swiglu` (`78/96`), `ami_moe_shared_down_accum` (`62/96`), `ami_moe_router_proj_q` (`50/96`), `ami_moe_perslot_{gate_up,down}` (`56, 49/96`), `ami_dequant_gemv` (`48/96`), `ami_fused_quad_gemv` (`49/96`), `ami_dequant_gemm_wide` (`52/96`), and `ss_load_affine_row8` (once `G30`'s `80 B` spill is cleared). Zero `.amf` format repack; gated by `just check-agx` `0 B` spill on `applegpu_g16g` & `applegpu_g13g`. Directly accelerates `M9.19` `Qwen4-35B-A3B mixed-3bit` (`30,720` `q3_affine` experts) and `Qwen3-30B-A3B-3bit`.
   - **`C1` (`G34`): M4 zero-spill `ROWS_PER_SG = 1, tile_m = 16` bit-exact `gemv_batch` & `bench-m1` coverage**.
     - Add a `ROWS_PER_SG = 1, tile_m = 16` specialization of `ami_dequant_gemv_batch` (and `ami_fused_quad_gemv_batch`) for `M = 9..16` across both `Qwen3` (`src/model/qwen3/gpu_ane_exec.zig:1035-1137`) and `GraphModel` (`src/model/graph/exec_core.zig:1055-1104`). Holding `16` accumulators while freeing `row1` pointer/scale/weight GPRs keeps register count `<= 96` (`0 B` spill), eliminates the double weight read at `M = 9..16`, and preserves exact `T=0` power-of-2 FMA bit-exactness (`qdot8_q4`).
     - Extend `bench-m1` (`src/bench/runner.zig:130-151`) with `gemv_batch` rows at `M = 2, 4, 8, 12, 16`.
     - Optionally add a `BM=16, BN=32` `simdgroup_half8x8` MMA path for non-bit-exact batched workloads (`ami_dequant_gemm` currently runs at `48/96` GPRs).
   - **`D1-lite` (`G34`, optional & microbench-gated)**:
     - Replace scalar `b_dst[j]` half stores in `ami_dequant_gemm_wide` (`src/kernels/dequant_gemm.metal:1199-1217`, currently `52/96` GPRs, `10,240 B` TG) with vectorized `half4` threadgroup stores.
     - Run a standalone 10-core M4 `simdgroup_half8x8 -> simdgroup_float8x8` / MLX FP16 peak microbenchmark to measure the true hardware compute ceiling before considering single-buffer vs double-buffer (`20 KiB` TG) OR `BK=64` (`18 KiB` TG). **Never combine double-buffering with `BK=64`**: `2 × 2 × 64 × 72 × 2 = 36,864 B` exceeds Metal's `32,768 B` threadgroup memory limit.

3. **`M9.21` (`F11`, `C9` — Enriched with Guide Item `A2`)**:
   - Retains all confirmed `M9.21` scope from [2026-12-07-deep-code-review.md](../reviews/2026-12-07-deep-code-review.md#5-confirmed-disposition--milestone-schedule-2026-12-08) (`M3` Linux CI, `L5` `AMINFER_REQUIRE_BIN=1` skip guards, `M4` portable raw benchmark scripts & `tools/refcheck/uv.lock`).
   - Folds in **`A2`**: a portable multi-run benchmark driver in `tools/` supporting `>= 5` runs, `ABAB` alternation, median / `[min, max]` / `CV%` reporting, configurable thermal cooldown, and pre/post `pmset -g therm`, `aminfer power -1`, and strict `swapouts_delta == 0` gating.

4. **`M9.22` (`R10`, `R8` — Enriched with Guide Item `E1` SARIA Admission & Safe `E2` Sub-items)**:
   - Retains all confirmed `M9.22` scope (`H2` `DiskPrefixCache` runtime wiring into `Qwen3BatchRuntime` & `GraphBatchRuntime`, `L1` staging-buffer CRC-32 validation before touching active `kv_dst`/`gdn_dst`, `L2` PID-qualified `.tmp.{pid}.{seq}` + `O_EXCL` + orphan cleanup + `max_dir_bytes` LRU eviction, `L3` explicit best-effort vs `F_FULLFSYNC` durability policy, `M5` multi-MiB sweep).
   - Folds in **`E1`'s selective admission policy** (informed by `arXiv:2610.31169` *SARIA*): add `hit_count` tracking to `PrefixCache` / `EvictedEntry` (`src/mem/prefix_cache.zig:140-147`) and gate async spill on `hit_count >= 1`, minimum prefix length, `C15` ChatML message-boundary preference, and a configurable daily SSD write budget to protect flash TBW endurance.

### 2. Explicitly Declined / Already-Completed Guide Items (Kept for the Record)

| Guide Item | Disposition | Evidence / Rationale |
| --- | --- | --- |
| **A1** (`init` double-free) | **Already Done (`M9.18.1`)** | Fixed via `stopWorkersAndDestroySync()` + fault-injection tests in `40271b7` / `255caa5` ([process.md](../process.md#current-focus)). |
| **A3** (`rope_scaling` + large-pos RoPE) | **Already Done (`M9.18.1`)** | Fail-closed validation in `qwen3/config_loader.zig:320-354` & `graph/config.zig:1481-1587`, `pos = 4095/32767/131071` `f64` tests, `dflare_gpu.metal` `exp(-log)` fix; M4 Metal 4 default `cos`/`sin` proven `0.000e+00` identical to `precise` up to `1M` rad ([2026-12-07-deep-code-review.md](../reviews/2026-12-07-deep-code-review.md)). |
| **B1** (remove `p.num_splits > 1u` in `kv_attention.metal:557, 1381`) | **Rejected** | Live M4 A/B proved removing this guard breaks `T=0` `decode` vs `tree_verify` bit-exactness at `seq_len <= 128` (`0 -> 3/4096` fp16 bit diffs); `034492f` invariant comment already added in `M9.18.1`. |
| **B4** (`just sysctl-wire-21g` + fixed `--cold-slots 1024–2048`) | **No Engineering Action** | Operational tip already shipped (`justfile:44-47`, `docs/guides/system-tuning.md`); `bigcache-matrix` proved quiet-desktop `auto` converges to `1998` ≈ `2048`, while hard-forcing `2048` on busy desktops risks `SwapOccurred`. |
| **C2** (`q4` GEMV `uint4` + interleaved `scale_bias` repack) | **Rejected** | `ami_dequant_gemv` (`35` GPRs, `0 B` spill) already reaches `98.74 GB/s` (`82.3%` M4 bus); interleaving `scale_bias` breaks zero-copy MLX/HF `.amf` compatibility ([2026-12-07-deep-code-review.md](../reviews/2026-12-07-deep-code-review.md)). |
| **C4** (extra `q8`/`q6` copy of tied `lm_head`) | **Rejected** | `gsq-rco` already quantizes tied `embed_tokens` directly (`0.6B gsq-rco` = `325.8 MB`, `195.76 tok/s`, `encodeEmbedLookupUnified` supports `q2..q8`); duplicating `lm_head` wastes `+155–165 MiB` wired RAM solely for unquantized BF16 reference models. |
| **C5** (2–4 tok/commit greedy decode; RMSNorm in GEMV prologue) | **Declined / Deferred** | `M9.15` (`G31`) already cut `Qwen4` `M=1` dispatches `-39.6%`; `commitAsyncFrame` (`src/model/graph/exec_core.zig:5767-5793`) must bound in-flight frames to `<= 1` for cold-expert pin safety, making multi-token/commit structurally incompatible with cold streaming; on wired `14B` (`86.7 ms/tok`) commit overhead is `< 0.3%`. |
| **E2 (partial)** (pre-CRC direct `kv_dst` `pread`; blind `1 MiB` write chunks) | **Rejected** | Direct `pread` into active `kv_dst` before CRC worsens `L1` active-KV corruption; raising `write_chunk_bytes` `64 KiB -> 1 MiB` degrades `waitWhileColdReadsActive` NVMe preemption `16×` ([2026-12-07-deep-code-review.md](../reviews/2026-12-07-deep-code-review.md)). |
| **F1** (L2-resident `q4` draft `fc` on SME2) | **Already Built (`D13`)** | `evaluateC13BusGate` (`src/cpu/sme.zig:607-638`) and `tryInitSmeProjectionRuntime` (`src/spec/draft.zig:4576-4688`) already pack `f16`/`bf16`/`q4`/`q3`/`q2` draft projections into `<= L2` `sme2_panel64`; `M9.17`/`M9.19`/`M9.20` already ship Q4 MTP & Q4 DMTP. |
| **F2** (opt-in `--load-mode mmap` `MAP_SHARED`) | **Rejected** | Conflicts with [ADR-0006](0006-amf-cold-experts-direct-io.md) & [ADR-0012](0012-wired-memory-budget-headroom.md) zero-implicit-paging / zero-UBC-bloat invariants; `B5` (GraphModel `-V` + ARMv8 HW `crc32x` + parallel `F_NOCACHE` `pread`) accelerates model loading cleanly within charter boundaries. |

## Consequences

- **Immediate M4 speedups land first**: fixing `G30`'s `80 B` spill + cold/hetero MoE prefill wiring, `GraphModel` `-V` + HW `crc32x` loading, `O(V)` `top_p` sampling, closed-loop speculative gating (`B3`), aligned Q3 MoE/GEMV loads (`C3` for `mixed-3bit`), and `M = 9..16` zero-spill `gemv_batch` (`C1`) deliver concrete gains on `Qwen4-35B-A3B`, `Qwen3-30B-A3B`, and `Qwen3-14B` before CI and disk-cache milestones.
- **Zero-regression guarantees preserved**: `fp16` KV remains bit-exact by default, `T=0` `decode` vs `verifyTree` parity is protected (`B1` kept intact, `C1` preserves exact `qdot8_q4` FMA tree), `just check-agx` expands to cover `G30` short-suffix MMA and new `C1`/`C3` kernels at `0 B` spill, and `F_NOCACHE` zero-paging invariants stay unbroken (`F2` declined).
- **Predictable speculative UX**: enabling `B3` by default prevents `spec-decode`, `chat`, and `serve` from silently running slower than plain `decode` on high-throughput regimes (such as `mixed-3bit` `16.3–18.9 tok/s`), while `--no-spec-gate` preserves deterministic benchmark and low-SSD-wear workflows.

## Evidence

1. **Live Apple M4 `applegpu_g16g` Register & Spill Probe (`2026-12-08`, `HEAD 34405cd`)**:
   - `aminfer-tools check-agx-registers --suite all --arch applegpu_g16g`: `27/27 PASS` (`0 B` spill) on existing manifest.
   - Direct `xcrun metal-tt` probe of unmonitored kernels (`report_only=True`):
     - **New `G30` defect**: `ami_moe_short_suffix_gate_up_mma` (`function_constant(8)`): `q4` = `96` GPRs / **`80 B` spill**, `q3` = `96` GPRs / **`80 B` spill**, `q2` = `96` GPRs / **`80 B` spill** (`TG = 11,584 B`); `iq3_xxs` = `91` GPRs / `0 B` spill; `ami_moe_short_suffix_down_mma` (`q4`/`q3`/`q2`/`iq3`) = `78`/`78`/`80`/`51` GPRs / `0 B` spill.
     - **`C1` register pressure**: `dequant_gemv_batch_q4` = `90/96`, `dequant_gemv_batch_q3` = `95/96`, `fused_quad_gemv_batch_q4` = `92/96`, `fused_quad_gemv_batch_q3` = `94/96`, `gemm_32_q4` = `48/96`, `gemm_wide_q4/q3` = `52/96` (`10,240 B` TG).
     - **`C3` Q3 GPR headroom**: `dequant_gemv_q3` = `48/96`, `fused_quad_gemv_q3` = `49/96`, `moe_gate_up_swiglu_q3` = `75/96`, `moe_down_proj_q3` = `62/96`, `moe_shared_gate_up_q3` = `78/96`, `moe_shared_down_q3` = `62/96`, `moe_router_proj_q3` = `50/96`, `moe_perslot_{gu,dn}_q3` = `56/96, 49/96` (all `0 B` spill).
2. **Codebase & Zig `0.17.1` Standard-Library Verification (`HEAD 34405cd`)**:
   - `D2` compile error & cold gate: `src/gpu/moe.zig:2586, 2879-2892, 3382-3387`; `src/model/graph/exec_wide.zig:2977-3007`; `src/model/graph/loader.zig:560, 4858`.
   - `B5` `-V` drop & CRC root cause: `src/model/graph/model_types.zig:64-180, 1493`; `src/model/graph/loader.zig:5594`; `src/main.zig:4055, 6212, 10365, 12911`; Zig `0.17.1` `lib/zig/std/hash/crc.zig:800-806, 961-978` (pure software byte-at-a-time 256-entry lookup table with zero ARMv8 `crc32x` acceleration).
   - `B2` full-vocab sort: `src/spec/sampling.zig:407, 559-635`; `src/server/http/request_parser.zig:2164-2165` (`top_k = 0` default); `src/main.zig:14446-14448` (`chat` default `top_k = 40`).
   - `B3` live M4 evidence: [benchmarks/results.md](../benchmarks/results.md#m920-d20-dmtp-dflash2-hc--2-stage-mtp---dflash2-hc-on-qwen4-35b-a3b-2026-12-08) Stage C2 (`mixed-3bit` `DMTP` `13.10–14.98 tok/s` vs plain `decode` `16.29–18.91 tok/s`, with `13/32` rounds pruned to 1 node after drafting); `M3` (`30B EAGLE-3` `0.54x–0.67x`) and `D4` (`Rust` `0.88x–0.97x`).
   - `C3` Q3 byte-load inventory: `9` kernels in `src/kernels/moe_ffn.metal` + `9` kernels in `src/kernels/dequant_gemm.metal` (`C9` `gemv_q3 4096²` `84.67 GB/s` vs `gemv_q4` `98.74 GB/s`, [results.md](../benchmarks/results.md)).
   - External literature verification: all `11` arXiv citations in the guide (`2610.31479`, `2607.17283`, `2606.12765`, `2610.31169`, `2502.05317`, `2312.11514`, `2408.11743`, `2603.04428`, `2604.16957`, `2607.22785`, `2608.12114`) verified real and accurately cited against `arxiv.org`.

## Open items

1. **Resolved in `M9.20.1` (`549e0eb`)**: captured `ReleaseFast` microbenchmarks at `V = 151,936` and `V = 248,320` (`top_k = 0, min_p = 0, top_p = 0.95, T = 0.80, f16`, `0 B` heap alloc, `100%` same-seed parity) achieving `10.39x–11.88x` quiet peaked (`11.56x–11.65x` paired ABAB) and `2.16x–2.74x` uniform/tied speedups; archived in [benchmarks/results.md](../benchmarks/results.md#m9201-c34-g33-ov-top_p-armv8-hw-crc32x--parallel-f_nocache-load-g30-m4-zero-spill-moe-prefill-and-10-core-m4-kv-split-tuning-2026-12-08).
2. **Resolved in `M9.20.1` (`59c804b`)**: instrumented per-phase `LoadTimings` (`open`/`mlock`/`pread`/`crc`/`setup`) across internal NVMe (`512 MiB` sweep, `4T` `4 MiB` `37.4x` faster) and external USB 10 Gbps SSD (`MiMo-V2.6-Distill-Qwen-9B` `3.07x` at `1.00 GB/s`; `Qwen4-35B-A3B` verified vs `-V` I/O+CRC delta `+8.17 ms / +0.095%`) with `128 MiB` ARMv8 HW `crc32x` (`20.24x`, `10.56 GB/s`); archived in [benchmarks/results.md](../benchmarks/results.md#m9201-c34-g33-ov-top_p-armv8-hw-crc32x--parallel-f_nocache-load-g30-m4-zero-spill-moe-prefill-and-10-core-m4-kv-split-tuning-2026-12-08).
3. **Resolved in `M9.20.1` (`f35637d`)**: rewrote `ami_moe_short_suffix_gate_up_mma` with uniform tile base pointers + 4-row parallel affine loads eliminating the `80 B` `applegpu_g16g` stack spill (`96 -> 76/78/82` GPR, `0 B` spill across `70/70` `check-agx-registers` checks), fixed `encodeMoEShortSuffixMmaHetero` + wired hetero/affine multi-format prefill, and unlocked `execWideColdMoeFfn` Path 5a/5b cold wide prefill — passing `bench-m98` (`cos_sim = 1.000000`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean), live cold-pinned `Qwen4-35B-A3B` `100%` parity, and live hetero `inkling-2-mini-gsq-rco-v2` wide `G30` prefill (`Qwen3-30B-A3B-gsq-rco` not staged locally); archived in [benchmarks/results.md](../benchmarks/results.md#m9201-c34-g33-ov-top_p-armv8-hw-crc32x--parallel-f_nocache-load-g30-m4-zero-spill-moe-prefill-and-10-core-m4-kv-split-tuning-2026-12-08).
4. **Before `M9.20.2` `D1-lite` extension**: run a live 10-core M4 pure `simdgroup_half8x8 -> simdgroup_float8x8` / MLX FP16 peak microbenchmark before considering any TG-enlarging single-buffer vs double-buffer (`20 KiB`) or `BK=64` (`18 KiB`) trade-off beyond `half4` `Bs` stores.
