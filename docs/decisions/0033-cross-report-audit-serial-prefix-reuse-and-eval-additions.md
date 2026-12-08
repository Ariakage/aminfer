# ADR-0033: Cross-Report Optimization Audit — Serial `GraphModel` Prefix Reuse (`M9.23`), Evaluation Additions, and Standalone Spikes (`S10`–`S11`)

- Status: Accepted
- Date: 2026-12-08
- Source: user request (`2026-12-08`) to audit two external `2026-12-07` LLM inference optimization reports (General Edition: `122` repos, `142` arXiv papers, `93` optimization points; Mac / Apple Silicon Edition: `52` repos, `43` papers, `43` points + `8` `aminfer`-specific suggestions authored against old `HEAD 23b36a8`) against local `main` (`3002a8a`, `29` commits ahead) and live Apple M4 hardware, followed by explicit user approval (`2026-12-08`). Full item-by-item verification and deduplication dossier: [../reviews/2026-12-08-cross-report-audit.md](../reviews/2026-12-08-cross-report-audit.md).

## Context

On `2026-12-08`, after accepting [ADR-0032](0032-m920-followup-perf-optimization-and-scheduling.md) (`M9.20.1 -> M9.20.2 -> M9.21 -> M9.22`), the user requested a comprehensive verification of two broad external LLM inference reports (General Edition and Mac / Apple Silicon Edition, including eight `aminfer`-specific recommendations written against `23b36a8` prior to `M9.13`–`M9.20` and `ADR-0032`).

An independent source audit against `HEAD 3002a8a`, Xcode `MacOSX.sdk` Metal headers, preinstalled local baseline tooling (`llama-bench`), and live Apple M4 (`applegpu_g16g`) `xcrun metal-tt` register/spill probes revealed:

1. **A major architectural blind spot on serial `GraphModel` paths (`chat` & serial `serve`):**
   - Although `R8` (`PrefixCache`) is implemented for `Qwen3BatchRuntime` and `GraphBatchRuntime`, **`GraphChatEngineRunner`** (`src/main.zig:12686, 12739`) unconditionally calls `eng.reset()` / `self.model.resetKvCache()` on every turn — recomputing all KV tiles and `30L` GDN recurrent states from token `0` even for monotonic multi-turn text conversations on `Qwen4-35B-A3B`, `Inkling-2-Mini`, and `MiMo-V2.6-Distill-Qwen-9B`.
   - Serial **`ServeRunner`** (`src/main.zig:8710, 10748`) forces `prefix_cache_chunks = 0` and resets KV/GDN on every request — affecting **all** `qwen4_moe` deployments (`--batch-mode serial`), **all** `--vision-sidecar` deployments (`src/main.zig:629`), and speculative `serve` paths. Moreover, `M9.22` (`R10`) only wires `Qwen3BatchRuntime` and `GraphBatchRuntime`, leaving serial paths untouched.
   - Multimodal prefill in `GraphModel.runMultimodalPrefillChunks` (`src/model/graph/multimodal_lora.zig:730-738`) unconditionally resets KV and chunks `[prefix | vision | suffix]` at `chunk_cap = self.max_tree_nodes` (default `16`) instead of `G15` wide prefill (`512`), while `chat` re-opens and re-decodes every historical image from disk on every turn (`src/main.zig:12547`). Caching ViT embeddings alone (`vllm-mlx`, `arXiv:2601.19139`) without serial KV/GDN prefix reuse and wide multimodal chunking would leave LLM prefill as the dominant bottleneck.
2. **Concrete evaluation and low-cost kernel gaps fitting existing `M9.20.2` and `M9.21` milestones:**
   - All `D18`/`D19`/`D20` speculative evaluations currently stop at `-n 128` ([../benchmarks/results.md](../benchmarks/results.md)). In `src/spec/dflare_dfly.zig:1415, 1569`, `max_ctx = @min(max_sw, 2048)` matches `DFlash2`'s native all-5L `2048` SWA window, but **silently truncates `DMTP`'s Layer 4 `full_attention`** (`dflare_dfly.zig:16910`).
   - Both `ami_gdn_tree_verify` (`src/kernels/hybrid_ops.metal:625-709`, `33` GPR / `0 B` spill) and its twin **`ami_kda_tree_verify`** (`src/kernels/hybrid_ops.metal:7112-7270`, `37` GPR / `0 B` spill; serving `GLM-5` `34L` and `Ling-3.1` `63L` KDA) replay pure linear draft chains in `O(M^2)` register steps (`< 0.5%` / `~0.2–0.8 ms` on `M=8` `30L` GDN, larger at `M=16` or `63L` KDA).
   - [../benchmarks/results.md](../benchmarks/results.md) lacks same-machine `24 GB` M4 cold/warm comparisons against `llama-bench` and `mlx-lm`, dual `100` (empirical STREAM) vs `120 GB/s` (nominal) bus-utilization reporting (`src/platform/chip_profile.zig:100, 198-200`), a post-`G18` `Qwen3-0.6B` re-measurement, and a post-`C3` same-model low-bit decode lookup table (`q4_affine` / `q3` / `IQ2` / `NVFP4`).
3. **Documentation caveats and bounded research spikes:**
   - Code already enforces M4 `Apple9` FP8 `matmul2d` emulation avoidance (`src/kernels/nax_tensorops.metal:5-6`, `src/kernels/quant_formats.metal:862-865`) and `C13` L2-only CPU+GPU gating (`src/cpu/sme.zig:607-638`, `src/model/qwen3/gpu_ane_exec.zig:842-844`), but documentation lacked explicit M4 FP8 and `FusionML` scope notes.
   - `MTLIOCommandQueue` has zero Metal 4 counterpart in `MacOSX.sdk`, allocates an autoreleased command buffer per submit (`MTLIOCommandQueue.h:62, 70`), and exposes no `F_NOCACHE` option on `newIOFileHandleWithURL:error:` (`MTLDevice.h:1080`), requiring a strict fail-closed standalone spike rather than hot-path adoption.
   - Offline `SignRound` / `AutoRound` (`arXiv:2309.05516`) block-level output-reconstruction rounding in `tools/src/aminfer_tools/gsq_rco.py` emits standard `q3_affine`/`q4_affine` `.amf` weights with zero runtime/format cost and merits an isolated offline study.

On `2026-12-08`, the user approved all four confirmation items (new `M9.23`, enrichments to `M9.20.2` & `M9.21` + immediate doc clarifications, conditional backlog retention for `ChunkAttention` & opt-in `R5 q4`, and standalone `Spike S10` + `Spike S11`).

## Decision

### 1. Add Milestone `M9.23` (`R11`, `G35`) and Update Confirmed Execution Order

Following the user's acceleration-first directive from [ADR-0032](0032-m920-followup-perf-optimization-and-scheduling.md), schedule **`M9.23`** immediately after `M9.20.2` and ahead of `M9.21` / `M9.22` (keeping existing `M9.21`/`M9.22` milestone IDs stable across all ADRs and review logs):

> **Confirmed execution order:** **`M9.20.1`** -> **`M9.20.2`** -> **`M9.23`** -> **`M9.21`** -> **`M9.22`**

- **`R11` (`M9.23` — Serial `GraphModel` Multi-Turn Prefix Reuse & Visual Content-Hash ViT LRU):**
  1. Reuse `GraphModel.token_history` across `GraphChatEngineRunner` (`src/main.zig:12686, 12739`) and serial `ServeRunner` (`src/main.zig:8710, 10748`) via longest-common-prefix (LCP) matching so monotonic multi-turn text and multimodal continuations skip `resetKvCache()` and incrementally prefill only the new suffix at **`0 B` extra wired RAM** (`0-ULP` bit-exact parity vs full recompute).
  2. Support optional startup-preallocated `1–2` boundary state snapshots (KV metadata, `30L` GDN / `KDA` / `sconv` recurrent states, `HybridKvRing` cursor, and `3D MRoPE` `vision_next_mrope_pos`) for zero-recompute `/retry`, `/edit`, and interleaved serial sessions.
  3. Add a startup-preallocated `16–64 MiB` `WiredArena` fixed-slot visual content-hash LRU keyed by `(SHA-256(media_bytes), grid_plan, norm_params)` caching post-merger `f16` visual embeddings (skipping disk re-read, `ImageIO`/`VideoToolbox` decode, and `23L`/`27L` ViT forward passes; inspired by `vllm-mlx`, `arXiv:2601.19139`).
- **`G35` (`M9.23` — Wide-Chunk Multimodal Prefill):**
  - Lift `GraphModel.runMultimodalPrefillChunks` (`src/model/graph/multimodal_lora.zig:730-738`) off `chunk_cap = self.max_tree_nodes` (default `16`) onto `G15` wide prefill chunks (`512`) while preserving exact `3D MRoPE` coordinates and GPU visual embedding override scatter.
- **First-step measurement gate:** Before modifying `M9.23` code, capture a real `Qwen4-35B-A3B` + `27L` `vision.amf` and `Inkling-2-Mini` + `23L` ViT baseline splitting `image_decode_us`, `vision_encode_us`, and `llm_prefill_us`, and audit the complete state-snapshot set across `Qwen4` and `M82Runtime`.

### 2. Enrich Confirmed Milestones `M9.20.2`, `M9.21`, and `M9.22`

- **`M9.20.2` (`D21`, `G34`):**
  - **`D21` (`B3` acceptance addition — P1):** Add `1K / 2K / 4K` long-output speculative acceptance-decay benchmarks across `DFlash2`, `1207 MTP`, and `DMTP` on `Qwen4-35B-A3B`, specifically isolating whether `max_ctx = @min(max_sw, 2048)` (`src/spec/dflare_dfly.zig:1415, 1569`) degrades **`DMTP` Layer 4 `full_attention`** past `2048` tokens and whether lifting L4 alone to `4096`/`8192` (`+4–12 MiB`) improves long-output `AL`.
  - **`G34` (low-cost lossless cleanup — P2/P3):** Add `0-ULP` `O(M)` linear-chain fast paths (`parent[i] == i - 1`) to **both** `ami_gdn_tree_verify` (`src/kernels/hybrid_ops.metal:625-709`) and twin `ami_kda_tree_verify` (`src/kernels/hybrid_ops.metal:7112-7270`), gated at `0 B` AGX spill via `just check-agx`.
- **`M9.21` (`F11`, `C9`, `A2`):**
  - Add **same-machine `24 GB` M4 cold/warm comparison** against preinstalled `llama-bench` (`-mmp 0 -dio 1 -fa 1`) and `mlx-lm` (via `uvx --from mlx-lm mlx_lm.benchmark`), explicitly documenting cache-warming behavior (including disclosing that `bench-m81` `prefill64` at `src/bench/m81.zig:2504-2571` reuses a single `2–4 MiB` SLC-resident weight buffer vs `M=1` GEMV's `64 MiB` SLC-busting ring).
  - Add **dual `100 GB/s` (empirical M4 GPU STREAM, `arXiv:2502.05317`) vs `120 GB/s` (nominal LPDDR)** bus-utilization reporting in `src/platform/chip_profile.zig:100, 198-200`, re-measure `Qwen3-0.6B` post-`G18`, and publish a **same-model low-bit M4 decode lookup table** (`q4_affine`, `q3_affine`, `IQ2_XXS`, `NVFP4`, `Q2_0`) after `M9.20.2 C3` aligned Q3 loads land.
- **`M9.22` (`R10`, `M5`):** Include `2K / 8K / 32K` prefix-length sweep points alongside `256 KiB / 4 MiB / 64 MiB` chunk sizes inside the already-scheduled `M5` NVMe sweep (Report 2 Suggestion 3; `E1` SARIA selective admission is already accepted in [ADR-0032](0032-m920-followup-perf-optimization-and-scheduling.md)).

### 3. Register Standalone Spikes `S10` and `S11`

- **`Spike S10` (`MTLIOCommandQueue` standalone evaluation — fail-closed, outside hot path):**
  - Benchmark `MTLIOCommandQueue` vs `F_NOCACHE + aio_read + kqueue` (`C3`) on `16 KiB`-aligned cold-expert payloads (`256 KiB`–`4 MiB`) in an isolated standalone harness without modifying the engine hot path.
  - **Hard rejection gates:** Reject immediately if steady-state `malloc_blocks_delta > 0` (due to per-submit autoreleased `MTLIOCommandBuffer` in `MTLIOCommandQueue.h:62, 70`), `swapouts_delta > 0` / UBC bloat (due to missing `F_NOCACHE` on `newIOFileHandleWithURL:error:` in `MTLDevice.h:1080`), or absence of a clear latency / E-core CPU advantage despite `MTLSharedEvent` `signalEvent:` bridging (`MTLIOCommandBuffer.h:139`).
- **`Spike S11` (Offline `tools/gsq_rco.py` `SignRound` / `AutoRound` block-rounding study — `arXiv:2309.05516`):**
  - Run an isolated offline experiment in `tools/` optimizing block-level rounding/clipping via output reconstruction while emitting standard `q3_affine` / `q4_affine` `.amf` blobs (`0` runtime code or `.amf` format change), starting on a single representative layer or `Qwen3-0.6B` before evaluating whether it narrows `Qwen4-35B-A3B mixed-3bit` (`6/10` coding, `0.1959` KL) vs `max-4bit` (`8/10`).

### 4. Immediate Documentation Clarifications (Report 2 Suggestions 7 & 8)

- Update [../architecture/hardware.md](../architecture/hardware.md) and [ADR-0024](0024-quantized-format-parity-and-inkling2-hy4-adaptation.md) to state explicitly that on `Apple9` (`M4`), Metal 4 `fp8` `matmul2d` is shader-emulated (`0.94×` `fp16`, `arXiv:2606.12765` *Rigel*), so `FP8`/`MXFP8` saves memory/bandwidth only while `aminfer` keeps M4 on register dequantization -> `fp16`/`simdgroup_matrix` (`src/kernels/quant_formats.metal:862-865`) and gates `NAX` `matmul2d` to `Apple10+` (`src/kernels/nax_tensorops.metal:5-6`, [ADR-0021](0021-multi-generation-apple-silicon-and-nax-tensorops.md)), and record the empirical M4 GPU STREAM ceiling (`~100 GB/s` vs `120 GB/s` nominal, `arXiv:2502.05317`).
- Update [../status.md](../status.md) (`C13`) to state explicitly that `evaluateC13BusGate` (`src/cpu/sme.zig:607-638`) and `runStepHeterogeneous` (`src/model/qwen3/gpu_ane_exec.zig:842-844`) default-block `> L2` decode CPU+GPU co-execution and admit only L2-resident (`<= 4 MiB`) small ops/prefill (aligned with `FusionML`, `arXiv:2607.22785`).

### 5. Conditional / On-Demand Backlog (`Draft / Deferred`, Not Scheduled Yet)

- **`ChunkAttention` / `Hydragen` (`arXiv:2402.15220` / `arXiv:2402.05099`) shared-prefix split attention:** Both `Qwen3BatchRuntime` (`src/model/qwen3/batch_runtime.zig:2343`) and `GraphBatchRuntime` standard GQA (`src/model/graph/batch_runtime.zig:4516`) currently re-read shared `R8` prefix KV `B` times per step (and `GraphBatchRuntime` `QSA`/`G26`/`SWA` at `:4330-4561` dispatch per slot in `for (0..b_usize)`). Keep deferred until `B >= 4` concurrent `serve` with `2K–4K` shared system prompts becomes priority (`0` speedup at `B = 1`).
- **Opt-in `R5` retired `q4` fused KV attention (`Open-TQ-Metal`, `arXiv:2604.16957`):** Preserves [ADR-0032](0032-m920-followup-perf-optimization-and-scheduling.md)'s strictly lossless `fp16` KV default (`--kv-retire-q8-after-chunks = 0`), extending existing `retired_kv_pool` (`Qwen3`, `GraphModel` GQA/QSA, `Inkling-2`) for `64K–256K` non-MLA long-context demand if needed. (`2-bit SRFT` `arXiv:2611.29092` remains far-term and gated on `W24` + IFEval.)
- **Minor optional backlog notes:** `C21` `PrefillOnly` (`arXiv:2505.07203`) single-layer scratch KV + `rerankSequences` query-prefix reuse (`src/model/qwen3/gpu_ane_exec.zig:1882-1899`); `C15` lower foreground `adaptive_prefill_narrow` floor (`64–128` in `src/runtime/batch_scheduler.zig`) if reducing concurrent `p99` TPOT (`413–673 ms`) becomes priority; offline `FlashMoE` (`arXiv:2601.17063`) trace replay vs `C27`.

### 6. Explicitly Rejected Candidates (Kept for the Record)

| Candidate (Source) | Disposition | Verified Code / Hardware Counter-Evidence |
| --- | --- | --- |
| **Draft `K4V4` KV quantization** (`arXiv:2611.20565`) | **Rejected** | Exact code sizes: `DFlash2` KV = `10.0 MiB` (`5L, kv_dim=256, 2048`, `dflare_dfly.zig:14967-14974`), `DMTP` = `20.0 MiB` (`5L, kv_dim=512, 2048`, `:16899-16912`), `Qwen4 1L MTP` = `4.0 MiB` at `2K` (`64 MiB` at `32K`). `K4V4` saves only `7.5–15 MiB` (`0.03%–0.06%` of `24 GB`). |
| **KV eviction / retrieval-head / cross-layer merge / block blend / sparse offload** (`H2O`, `SnapKV`, `Quest`, `DuoAttention`, `RazorAttention`, `MiniCache`, `KVzip`, `CacheBlend`, `Kitty`, `MInference`, `LServe`, `InfiniGen`, `ShadowKV`, `FreeKV`, `RetrievalAttention`) | **Rejected** | Empirical instruction-following & JSON regressions (`arXiv:2510.00231` IFEval, `arXiv:2604.08426` Text2JSON); conflicts with [ADR-0032](0032-m920-followup-perf-optimization-and-scheduling.md) lossless `fp16` KV default; target architectures already compress KV natively (`3:1` GDN+QSA, SWA, MLA+DSA); `CacheBlend` is mathematically invalid for `Qwen4` GDN recurrent states. |
| **Activation sparsity (`TEAL`/`CATS`/`Deja Vu`) & `metalSPARSE` 2:4** (`arXiv:2408.14690`, `2611.14545`) | **Rejected** | Row-major `group-64` `.amf` weights cannot zero-copy skip input columns to save coalesced DRAM reads, and `40–50%` pruning risks coding quality (`M9.19` already rejected `uniform-3bit`); `2:4` requires fine-tuned sparse weights unavailable on mainstream OSS checkpoints. |
| **`SageAttention` / `SageAttention2`** | **Rejected** | `Apple9` (`M4`) `simdgroup_matrix` supports `FP16`/`BF16` only; no INT8/FP8 matrix speedup (`Rigel` `0.94×`). |
| **`FusionML` row-split prefill (`2607.22785`) & `NPUMoE` (`2604.18788`)** | **Rejected** | Row-split prefill duplicates Metal row-major + `sme2_panel64` weights on `24 GB` RAM (and `M9.20.1 D2` pure-GPU `G30` fix gives higher ROI); `NPUMoE` is already covered by `A1`+`C16`, and `Spike S4` proved concurrent ANE streaming contends for `30.8%` of GPU DRAM bandwidth. |
| **`HOBBIT` (`2411.01433`)** | **Rejected** | Statically covered by `M9.19` `mixed-3bit` + `C27 --cold-expert-min-weight`; dynamic multi-precision cold reads require duplicate NVMe copies. |
| **Full `Sarathi-Serve` / `POD-Attention` & `VTC`/`Andes`/`FastServe`** | **Rejected** | Full mixed-batch kernel rewrite has minimal ROI for single-host low-concurrency and serial `qwen4_moe`; `C15` floor tuning covers `p99` if needed; datacenter multi-tenant schedulers are out of scope. |
| **`FlashDecoding++` unified max scale (`2311.01282`)** | **Rejected** | Breaks `B1` `T=0` bit-exactness; its remaining two techniques (small-`M` flat GEMM, dynamic split heuristic) are already covered by `M9.20.2 C1` and `M9.20.1 D3-splits`. |
| **`Sequoia` / `Online SD` / `MagicDec`** | **Rejected** | Large draft trees regress on `120 GB/s` M4 MoE due to unique-expert explosion ([../benchmarks/results.md](../benchmarks/results.md)); `Online SD` requires runtime backprop violating pure-inference boundaries; `MagicDec` targets large batches with `arXiv:2601.11580` counter-evidence. |
| **`MAP_SHARED` `mmap`, `ExFlow`, CUDA-only & unverified claims** | **Rejected / Deferred** | `MAP_SHARED` already rejected in [ADR-0032](0032-m920-followup-perf-optimization-and-scheduling.md) (`F2`); `ExFlow` (`2401.08383`) deferred until physical multi-Mac TB5 clusters (`X2`/`X3`); `vAttention`, `DistServe`/`Mooncake`/`DeepEP`/`CUDA Graphs`/`Triton`, `MFlashKV`, lossless FP8 KV, ANE decode > GPU, and blind ANE draft placement rejected. |

## Consequences

- **Positive:** Closes the single largest unaddressed user-facing latency gap (`5×–30×` lossless multi-turn text and multimodal TTFT on `Qwen4-35B-A3B`, `Inkling-2-Mini`, and `MiMo-9B` via `M9.23` `R11`/`G35`), strengthens speculative and benchmark credibility (`M9.20.2` `1K–4K` decay + `M9.21` same-machine `llama-bench`/`mlx-lm` + dual `100/120 GB/s` + low-bit lookup table), isolates risky Apple/offline experiments into fail-closed spikes (`S10`, `S11`), and aligns hardware/status docs with verified code invariants.
- **Negative / trade-offs:** Adds one acceleration milestone (`M9.23`) ahead of `M9.21` (Linux CI) and `M9.22` (`R10` disk prefix cache wiring); requires careful state-snapshot verification in `M9.23` across `Qwen4` GDN/QSA/MRoPE and `M82Runtime` `sconv`/`HybridKvRing` to guarantee `0-ULP` parity and `swapouts_delta = 0`.

## Evidence

1. **Serial `GraphModel` & multimodal prefix blind spot (`HEAD 3002a8a`):**
   - `src/main.zig:12686, 12739` (`GraphChatEngineRunner` resets KV/GDN every turn; only `Qwen3ChatEngineRunner` at `:12033` wires `PrefixCache`); `src/main.zig:629, 8703, 8710, 10748` (serial `ServeRunner` sets `prefix_cache_chunks = 0` and resets KV/GDN every request, covering `qwen4_moe`, all `--vision-sidecar`, and speculative `serve`); `src/main.zig:12547, 12570` (`chat` re-reads historical images from disk); `src/model/graph/multimodal_lora.zig:730-738` (`runMultimodalPrefillChunks` calls `resetKvCache()` and chunks at `max_tree_nodes = 16`).
2. **Speculative draft KV exact sizing & `DMTP` L4 truncation (`HEAD 3002a8a`):**
   - `src/spec/dflare_dfly.zig:1415, 1569` (`max_ctx = @min(max_sw, 2048)`), `:14967-14974` (`DFlash2` `5L, kv_dim = 256 -> 10.0 MiB`, all 5L SWA `2048`), `:16899-16912` (`DMTP` `5L, kv_dim = 512 -> 20.0 MiB`, `4× SWA 2048 + 1× L4 full_attention`).
3. **Live Apple M4 `applegpu_g16g` (`xcrun metal-tt`) & `GDN`/`KDA` twin verification (`2026-12-08`):**
   - `ami_gdn_tree_verify` (`src/kernels/hybrid_ops.metal:605-709`, `exec_core.zig:3264`): `d128` = `33` GPR / `0 B` spill / `1,672 B` TG (`d64` `28` GPR, `dyn` `52` GPR); single outer DRAM `state_in` load (`s_init[8]`), `M=8` `30L` redundant register replay `~0.2–0.8 ms` (`< 0.5%` of verify round).
   - Twin `ami_kda_tree_verify` (`src/kernels/hybrid_ops.metal:7112-7270`, `hybrid_families.zig:1929`): `d128` = `37` GPR / `0 B` spill, identical `O(M^2)` replay loop (`:7184-7254`).
4. **Xcode `MacOSX.sdk` Metal IO headers & local baseline tools (`2026-12-08`):**
   - `Metal.framework/Headers/MTLIOCommandQueue.h:62, 70` (autoreleased `MTLIOCommandBuffer` per submit; no `MTL4IOCommandQueue`), `MTLDevice.h:1080` (`newIOFileHandleWithURL:error:` exposes no `F_NOCACHE` option), `MTLIOCommandBuffer.h:139` (`signalEvent:` supports `MTLSharedEvent`).
   - Preinstalled `llama-bench` (`ggml 0.27.0`, `-mmp 0 -dio 1 -fa 1`) prints `tensor API disabled for pre-M5 and pre-A19 devices` (`has tensor = false`), independently corroborating `arXiv:2606.12765` (*Rigel*) and `src/kernels/nax_tensorops.metal:5-6`.
5. **Existing `R5`, `G23`, `C13`, `C15`, `C21`, and `GraphBatchRuntime` inspection (`HEAD 3002a8a`):**
   - `src/bench/m81.zig:2171` (`64 MiB` SLC-busting `M=1` GEMV: `q4_affine_g64` `103.93 us` vs `gguf_iq2_xxs` `122.26 us` `+17.6%`, `nvfp4_g16` `129.84 us` `+24.9%`, `gguf_tq1_0` `168.05 us` `+61.7%`, `gguf_q2_0` `86.19 us` `-17.1%`) vs `:2504-2571` (`prefill64` single `2–4 MiB` SLC-warm weight buffer).
   - `src/platform/chip_profile.zig:100, 198-200` (single `120.0 GB/s` nominal denominator); `src/cpu/sme.zig:607-638` (`evaluateC13BusGate`) & `src/model/qwen3/gpu_ane_exec.zig:842-844` (`runStepHeterogeneous`); `src/model/graph/batch_runtime.zig:4330-4561` (`QSA`/`G26`/`SWA` per-slot loop, standard `GQA` `:4516`); `src/model/qwen3/gpu_ane_exec.zig:1708-1899` (`C21` `rerankSequences`).

## Open items

1. **First step of `M9.23`**: measure real `Qwen4-35B-A3B` + `27L` `vision.amf` and `Inkling-2-Mini` + `23L` ViT `image_decode_us` vs `vision_encode_us` vs `llm_prefill_us`, and enumerate the exact rollback/snapshot state vector across `Qwen4` (`30L` GDN + `10L` QSA + `3D MRoPE`) and `M82Runtime` (`sconv` + `HybridKvRing`).
2. **Resolved in `M9.20.2` (`e0db3f9`)**: measured real `Qwen4-35B-A3B` (`max-4bit`, `--no-spec-gate`, `swapouts_delta = 0`) `1K / 2K / 4K` long-output acceptance decay (`1207 MTP` `AL = 1.891 / 2.016 / 2.179`, `DFlash2` `AL = 1.746 / 2.104 / 2.073`, `DMTP` `AL = 1.804 / 2.070 / 2.237`) and verified that lifting `DMTP` Layer 4 `full_attention` `layerCtxCap` `2048 -> 4096` (`+4 MiB`, keeping sliding Layers 0..3 at `2048`) yields `AL 2.070 -> 2.280` (`+10.1%`), `1.70 -> 2.99 tok/s` (`+75.9%`), and `-2.8 GB` cold reads (`65.80 -> 63.00 GB`) at `swapouts_delta = 0`; archived in [benchmarks/results.md](../benchmarks/results.md#m9202-d21-g34-closed-loop-speculative-net-gain-gate-dmtp-l4-4096-uplift-aligned-q3-loads-tile_m16-gemv_batch-half4-wide-stores--gdnkda-linear-chain-fast-paths-2026-12-08).
3. **Standalone `Spike S10` and `Spike S11`**: tracked in [../process.md](../process.md#spikes).
